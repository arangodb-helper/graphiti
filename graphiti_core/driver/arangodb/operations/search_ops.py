"""
Copyright 2026, ArangoDB GmbH, Cologne

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

ArangoDB search operations.

Design conventions:
- ArangoSearch views (node_name_and_summary, edge_name_and_fact,
  episode_content, community_name) are queried with SEARCH … ANALYZER().
- Vector similarity uses APPROX_NEAR_COSINE() against the vector indexes.
- BFS traversal iterates over RELATES_TO edges from Entity origins.
- All date-valued bind variables are serialised to ISO-8601 strings so that
  lexicographic string comparison works correctly on stored date strings.
- Bind-variable names introduced by filter builders are prefixed with ``sf_``
  to avoid collisions with query-level variables (``@query``, ``@limit``,
  ``@group_ids``, etc.).
"""

import logging
from typing import Any

from graphiti_core.driver.arangodb import (
    COMMUNITY_COLLECTION,
    ENTITY_COLLECTION,
    MENTIONS_COLLECTION,
    RELATES_TO_COLLECTION,
)
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.driver.record_parsers import (
    community_node_from_record,
    entity_edge_from_record,
    entity_node_from_record,
    episodic_node_from_record,
)
from graphiti_core.edges import EntityEdge
from graphiti_core.helpers import validate_group_ids, validate_node_labels
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode
from graphiti_core.search.search_filters import (
    ComparisonOperator,
    DateFilter,
    SearchFilters,
)

logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 128

# ---------------------------------------------------------------------------
# AQL operator map for date comparisons
# ---------------------------------------------------------------------------

_AQL_OP: dict[ComparisonOperator, str] = {
    ComparisonOperator.equals: '==',
    ComparisonOperator.not_equals: '!=',
    ComparisonOperator.greater_than: '>',
    ComparisonOperator.less_than: '<',
    ComparisonOperator.greater_than_equal: '>=',
    ComparisonOperator.less_than_equal: '<=',
}

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _build_filter_block(clauses: list[str]) -> str:
    """Join a list of AQL filter expressions into a single FILTER block."""
    if not clauses:
        return ''
    return '\n  '.join(f'FILTER {c}' for c in clauses)


def _aql_date_filter_clause(
    field: str,
    param_prefix: str,
    filter_groups: list[list[DateFilter]],
    bind_vars: dict[str, Any],
) -> str:
    """Build an AQL boolean expression for a list-of-lists date filter.

    The outer list is OR-ed; the inner list is AND-ed.  Produces a string
    suitable for use in a FILTER clause and populates *bind_vars* in-place.
    """
    or_parts: list[str] = []
    for i, and_group in enumerate(filter_groups):
        and_parts: list[str] = []
        for j, date_filter in enumerate(and_group):
            op = date_filter.comparison_operator
            if op == ComparisonOperator.is_null:
                and_parts.append(f'{field} == null')
            elif op == ComparisonOperator.is_not_null:
                and_parts.append(f'{field} != null')
            else:
                param = f'{param_prefix}_{i}_{j}'
                bind_vars[param] = (
                    date_filter.date.isoformat() if date_filter.date is not None else None
                )
                and_parts.append(f'{field} {_AQL_OP[op]} @{param}')
        if and_parts:
            or_parts.append('(' + ' AND '.join(and_parts) + ')')
    if not or_parts:
        return 'true'
    return '(' + ' OR '.join(or_parts) + ')'


# ---------------------------------------------------------------------------
# Public filter constructors
# ---------------------------------------------------------------------------


def aql_node_search_filter_query_constructor(
    filters: SearchFilters,
) -> tuple[list[str], dict[str, Any]]:
    """Build AQL FILTER clauses and bind variables for node searches.

    The iteration variable for the node document is assumed to be ``n``.
    Bind-variable names are prefixed with ``sf_`` to avoid collisions.

    Returns:
        A ``(filter_clauses, bind_vars)`` tuple where *filter_clauses* is a
        list of AQL boolean expressions (each suitable for a FILTER statement)
        and *bind_vars* is the corresponding dict of bind variables.
    """
    filter_clauses: list[str] = []
    bind_vars: dict[str, Any] = {}

    if filters.node_labels is not None:
        # Defense-in-depth — Pydantic validator already ran but be explicit.
        validate_node_labels(filters.node_labels)
        for idx, label in enumerate(filters.node_labels):
            param = f'sf_node_label_{idx}'
            bind_vars[param] = label
            filter_clauses.append(f'@{param} IN n.labels')

    return filter_clauses, bind_vars


def aql_edge_search_filter_query_constructor(
    filters: SearchFilters,
) -> tuple[list[str], dict[str, Any]]:
    """Build AQL FILTER clauses and bind variables for edge searches.

    The iteration variable for the edge document is assumed to be ``e``.
    Bind-variable names are prefixed with ``sf_`` to avoid collisions.

    Returns:
        A ``(filter_clauses, bind_vars)`` tuple analogous to
        :func:`aql_node_search_filter_query_constructor`.
    """
    filter_clauses: list[str] = []
    bind_vars: dict[str, Any] = {}

    if filters.edge_types is not None:
        bind_vars['sf_edge_types'] = filters.edge_types
        filter_clauses.append('e.name IN @sf_edge_types')

    if filters.edge_uuids is not None:
        bind_vars['sf_edge_uuids'] = filters.edge_uuids
        filter_clauses.append('e.uuid IN @sf_edge_uuids')

    if filters.valid_at is not None:
        clause = _aql_date_filter_clause('e.valid_at', 'sf_valid_at', filters.valid_at, bind_vars)
        filter_clauses.append(clause)

    if filters.invalid_at is not None:
        clause = _aql_date_filter_clause(
            'e.invalid_at', 'sf_invalid_at', filters.invalid_at, bind_vars
        )
        filter_clauses.append(clause)

    if filters.created_at is not None:
        clause = _aql_date_filter_clause(
            'e.created_at', 'sf_created_at', filters.created_at, bind_vars
        )
        filter_clauses.append(clause)

    if filters.expired_at is not None:
        clause = _aql_date_filter_clause(
            'e.expired_at', 'sf_expired_at', filters.expired_at, bind_vars
        )
        filter_clauses.append(clause)

    return filter_clauses, bind_vars


# ---------------------------------------------------------------------------
# AQL RETURN fragments (shared across methods)
# ---------------------------------------------------------------------------

_ENTITY_NODE_RETURN = """
    RETURN {
        uuid:       n.uuid,
        name:       n.name,
        group_id:   n.group_id,
        created_at: n.created_at,
        summary:    n.summary,
        labels:     n.labels,
        attributes: UNSET(n, "_id", "_key", "_rev")
    }"""

_ENTITY_EDGE_RETURN = """
    RETURN {
        uuid:             e.uuid,
        source_node_uuid: e.source_node_uuid,
        target_node_uuid: e.target_node_uuid,
        group_id:         e.group_id,
        name:             e.name,
        fact:             e.fact,
        episodes:         e.episodes,
        created_at:       e.created_at,
        expired_at:       e.expired_at,
        valid_at:         e.valid_at,
        invalid_at:       e.invalid_at,
        reference_time:   e.reference_time,
        attributes:       UNSET(e, "_id", "_key", "_rev", "_from", "_to")
    }"""

_EPISODIC_NODE_RETURN = """
    RETURN {
        uuid:               ep.uuid,
        name:               ep.name,
        group_id:           ep.group_id,
        created_at:         ep.created_at,
        valid_at:           ep.valid_at,
        source:             ep.source,
        source_description: ep.source_description,
        content:            ep.content,
        entity_edges:       ep.entity_edges
    }"""

_COMMUNITY_NODE_RETURN = """
    RETURN {
        uuid:           c.uuid,
        name:           c.name,
        group_id:       c.group_id,
        created_at:     c.created_at,
        name_embedding: c.name_embedding,
        summary:        c.summary
    }"""

# ---------------------------------------------------------------------------
# Search operations class
# ---------------------------------------------------------------------------


class ArangoDBSearchOperations(SearchOperations):
    """ArangoDB implementation of the :class:`SearchOperations` ABC.

    All methods issue AQL queries against either ArangoSearch views (fulltext)
    or regular collections (similarity / BFS).
    """

    # ------------------------------------------------------------------
    # Fulltext query builder
    # ------------------------------------------------------------------

    def build_fulltext_query(
        self,
        query: str,
        group_ids: list[str] | None = None,
        max_query_length: int = MAX_QUERY_LENGTH,
    ) -> str:
        """Validate and sanitise a free-text search string.

        For ArangoDB, the query text is used directly as a bind variable in
        ``PHRASE()`` and ``TOKENS()`` ArangoSearch functions.  Group-ID
        filtering is handled by a ``FILTER`` clause in the calling method,
        not embedded in the query string.

        Returns:
            The stripped query string, or an empty string to signal that the
            search should be skipped.
        """
        validate_group_ids(group_ids)
        stripped = query.strip()
        if not stripped:
            return ''
        if len(stripped.split()) >= max_query_length:
            return ''
        return stripped

    # ------------------------------------------------------------------
    # Node search (fulltext, similarity, BFS)
    # ------------------------------------------------------------------

    async def node_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityNode]:
        ft_query = self.build_fulltext_query(query, group_ids)
        if not ft_query:
            return []

        filter_clauses, bind_vars = aql_node_search_filter_query_constructor(search_filter)

        if group_ids is not None:
            filter_clauses.append('n.group_id IN @group_ids')
            bind_vars['group_ids'] = group_ids

        filter_block = _build_filter_block(filter_clauses)

        aql = f"""
            FOR n IN node_name_and_summary
              SEARCH ANALYZER(
                PHRASE(n.name, @query) OR
                PHRASE(n.summary, @query) OR
                TOKENS(@query, "text_en") ANY IN n.name OR
                TOKENS(@query, "text_en") ANY IN n.summary,
                "text_en"
              )
              {filter_block}
              SORT BM25(n) DESC
              LIMIT @limit
              {_ENTITY_NODE_RETURN}
        """

        records, _, _ = await executor.execute_query(
            aql, query=ft_query, limit=limit, routing_='r', **bind_vars
        )
        return [entity_node_from_record(r) for r in records]

    async def node_similarity_search(
        self,
        executor: QueryExecutor,
        search_vector: list[float],
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.6,
    ) -> list[EntityNode]:
        filter_clauses, bind_vars = aql_node_search_filter_query_constructor(search_filter)

        if group_ids is not None:
            filter_clauses.append('n.group_id IN @group_ids')
            bind_vars['group_ids'] = group_ids

        # All FILTER clauses must come AFTER "SORT score DESC  LIMIT @inner_limit".
        #
        # ArangoDB's query optimizer requires the pattern:
        #   FOR n IN Collection
        #     LET score = APPROX_NEAR_COSINE(...)
        #     SORT score DESC
        #     LIMIT K
        # to recognise and use the vector index.  Any FILTER placed between the
        # LET and SORT nodes prevents the optimizer from selecting the vector-
        # index path (ERR 1554 "Vector search could not be applied").
        #
        # We therefore overfetch with @inner_limit, apply our filters as
        # post-processing, then trim to @limit.  The overfetch factor of 10x
        # ensures we still return @limit results in typical deployments where
        # most documents belong to the requested group(s).
        filter_block = _build_filter_block(filter_clauses)
        inner_limit = min(limit * 10, 1000)

        aql = f"""
            FOR n IN {ENTITY_COLLECTION}
              LET score = APPROX_NEAR_COSINE(n.name_embedding, @search_vector)
              SORT score DESC
              LIMIT @inner_limit
              FILTER score > @min_score
              {filter_block}
              LIMIT @limit
              {_ENTITY_NODE_RETURN}
        """

        records, _, _ = await executor.execute_query(
            aql,
            search_vector=search_vector,
            limit=limit,
            inner_limit=inner_limit,
            min_score=min_score,
            routing_='r',
            **bind_vars,
        )
        return [entity_node_from_record(r) for r in records]

    async def node_bfs_search(
        self,
        executor: QueryExecutor,
        origin_uuids: list[str],
        search_filter: SearchFilters,
        max_depth: int,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityNode]:
        if not origin_uuids or max_depth < 1:
            return []

        filter_clauses, bind_vars = aql_node_search_filter_query_constructor(search_filter)

        if group_ids is not None:
            filter_clauses.append('n.group_id IN @group_ids')
            bind_vars['group_ids'] = group_ids

        filter_block = _build_filter_block(filter_clauses)

        # Collect all traversal results, deduplicate, then apply the global
        # limit.  Variable depth (``1..@max_depth``) is a supported AQL
        # bind-variable in ArangoDB 3.12+.
        aql = f"""
            LET traversed = (
                FOR origin_uuid IN @bfs_origin_node_uuids
                    FOR n IN 1..@max_depth
                      OUTBOUND CONCAT('{ENTITY_COLLECTION}/', origin_uuid)
                      {RELATES_TO_COLLECTION}
                      {filter_block}
                      RETURN n
            )
            FOR n IN UNIQUE(traversed)
              LIMIT @limit
              {_ENTITY_NODE_RETURN}
        """

        records, _, _ = await executor.execute_query(
            aql,
            bfs_origin_node_uuids=origin_uuids,
            max_depth=max_depth,
            limit=limit,
            routing_='r',
            **bind_vars,
        )
        return [entity_node_from_record(r) for r in records]

    # ------------------------------------------------------------------
    # Edge search (fulltext, similarity, BFS)
    # ------------------------------------------------------------------

    async def edge_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityEdge]:
        ft_query = self.build_fulltext_query(query, group_ids)
        if not ft_query:
            return []

        filter_clauses, bind_vars = aql_edge_search_filter_query_constructor(search_filter)

        if group_ids is not None:
            filter_clauses.append('e.group_id IN @group_ids')
            bind_vars['group_ids'] = group_ids

        filter_block = _build_filter_block(filter_clauses)

        aql = f"""
            FOR e IN edge_name_and_fact
              SEARCH ANALYZER(
                PHRASE(e.name, @query) OR
                PHRASE(e.fact, @query) OR
                TOKENS(@query, "text_en") ANY IN e.name OR
                TOKENS(@query, "text_en") ANY IN e.fact,
                "text_en"
              )
              {filter_block}
              SORT BM25(e) DESC
              LIMIT @limit
              {_ENTITY_EDGE_RETURN}
        """

        records, _, _ = await executor.execute_query(
            aql, query=ft_query, limit=limit, routing_='r', **bind_vars
        )
        return [entity_edge_from_record(r) for r in records]

    async def edge_similarity_search(
        self,
        executor: QueryExecutor,
        search_vector: list[float],
        source_node_uuid: str | None,
        target_node_uuid: str | None,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.6,
    ) -> list[EntityEdge]:
        filter_clauses, bind_vars = aql_edge_search_filter_query_constructor(search_filter)

        if group_ids is not None:
            filter_clauses.append('e.group_id IN @group_ids')
            bind_vars['group_ids'] = group_ids

        if source_node_uuid is not None:
            bind_vars['source_uuid'] = source_node_uuid
            filter_clauses.append('e.source_node_uuid == @source_uuid')

        if target_node_uuid is not None:
            bind_vars['target_uuid'] = target_node_uuid
            filter_clauses.append('e.target_node_uuid == @target_uuid')

        # All FILTER clauses must come AFTER "SORT score DESC  LIMIT @inner_limit".
        # See the comment in node_similarity_search for the full explanation.
        # Short summary: any FILTER between LET score = APPROX_NEAR_COSINE() and
        # SORT prevents the optimizer from using the vector index (ERR 1554).
        filter_block = _build_filter_block(filter_clauses)
        inner_limit = min(limit * 10, 1000)

        aql = f"""
            FOR e IN {RELATES_TO_COLLECTION}
              LET score = APPROX_NEAR_COSINE(e.fact_embedding, @search_vector)
              SORT score DESC
              LIMIT @inner_limit
              FILTER score > @min_score
              {filter_block}
              LIMIT @limit
              {_ENTITY_EDGE_RETURN}
        """

        records, _, _ = await executor.execute_query(
            aql,
            search_vector=search_vector,
            limit=limit,
            inner_limit=inner_limit,
            min_score=min_score,
            routing_='r',
            **bind_vars,
        )
        return [entity_edge_from_record(r) for r in records]

    async def edge_bfs_search(
        self,
        executor: QueryExecutor,
        origin_uuids: list[str],
        max_depth: int,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityEdge]:
        if not origin_uuids:
            return []

        filter_clauses, bind_vars = aql_edge_search_filter_query_constructor(search_filter)

        if group_ids is not None:
            filter_clauses.append('e.group_id IN @group_ids')
            bind_vars['group_ids'] = group_ids

        filter_block = _build_filter_block(filter_clauses)

        aql = f"""
            LET traversed = (
                FOR origin_uuid IN @bfs_origin_node_uuids
                    FOR v, e IN 1..@max_depth
                      OUTBOUND CONCAT('{ENTITY_COLLECTION}/', origin_uuid)
                      {RELATES_TO_COLLECTION}
                      {filter_block}
                      RETURN e
            )
            FOR e IN UNIQUE(traversed)
              LIMIT @limit
              {_ENTITY_EDGE_RETURN}
        """

        records, _, _ = await executor.execute_query(
            aql,
            bfs_origin_node_uuids=origin_uuids,
            max_depth=max_depth,
            limit=limit,
            routing_='r',
            **bind_vars,
        )
        return [entity_edge_from_record(r) for r in records]

    # ------------------------------------------------------------------
    # Episode search (fulltext)
    # ------------------------------------------------------------------

    async def episode_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        search_filter: SearchFilters,  # noqa: ARG002
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EpisodicNode]:
        ft_query = self.build_fulltext_query(query, group_ids)
        if not ft_query:
            return []

        bind_vars: dict[str, Any] = {}
        group_filter = ''
        if group_ids is not None:
            group_filter = 'FILTER ep.group_id IN @group_ids'
            bind_vars['group_ids'] = group_ids

        aql = f"""
            FOR ep IN episode_content
              SEARCH ANALYZER(
                PHRASE(ep.content, @query) OR
                TOKENS(@query, "text_en") ANY IN ep.content,
                "text_en"
              )
              {group_filter}
              SORT BM25(ep) DESC
              LIMIT @limit
              {_EPISODIC_NODE_RETURN}
        """

        records, _, _ = await executor.execute_query(
            aql, query=ft_query, limit=limit, routing_='r', **bind_vars
        )
        return [episodic_node_from_record(r) for r in records]

    # ------------------------------------------------------------------
    # Community search (fulltext, similarity)
    # ------------------------------------------------------------------

    async def community_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[CommunityNode]:
        ft_query = self.build_fulltext_query(query, group_ids)
        if not ft_query:
            return []

        bind_vars: dict[str, Any] = {}
        group_filter = ''
        if group_ids is not None:
            group_filter = 'FILTER c.group_id IN @group_ids'
            bind_vars['group_ids'] = group_ids

        aql = f"""
            FOR c IN community_name
              SEARCH ANALYZER(
                PHRASE(c.name, @query) OR
                TOKENS(@query, "text_en") ANY IN c.name,
                "text_en"
              )
              {group_filter}
              SORT BM25(c) DESC
              LIMIT @limit
              {_COMMUNITY_NODE_RETURN}
        """

        records, _, _ = await executor.execute_query(
            aql, query=ft_query, limit=limit, routing_='r', **bind_vars
        )
        return [community_node_from_record(r) for r in records]

    async def community_similarity_search(
        self,
        executor: QueryExecutor,
        search_vector: list[float],
        group_ids: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.6,
    ) -> list[CommunityNode]:
        bind_vars: dict[str, Any] = {}
        group_filter = ''
        if group_ids is not None:
            group_filter = 'FILTER c.group_id IN @group_ids'
            bind_vars['group_ids'] = group_ids

        # All FILTER clauses must come AFTER "SORT score DESC  LIMIT @inner_limit".
        # See the comment in node_similarity_search for the full explanation.
        inner_limit = min(limit * 10, 1000)

        aql = f"""
            FOR c IN {COMMUNITY_COLLECTION}
              LET score = APPROX_NEAR_COSINE(c.name_embedding, @search_vector)
              SORT score DESC
              LIMIT @inner_limit
              FILTER score > @min_score
              {group_filter}
              LIMIT @limit
              {_COMMUNITY_NODE_RETURN}
        """

        records, _, _ = await executor.execute_query(
            aql,
            search_vector=search_vector,
            limit=limit,
            inner_limit=inner_limit,
            min_score=min_score,
            routing_='r',
            **bind_vars,
        )
        return [community_node_from_record(r) for r in records]

    # ------------------------------------------------------------------
    # Rerankers
    # ------------------------------------------------------------------

    async def node_distance_reranker(
        self,
        executor: QueryExecutor,
        node_uuids: list[str],
        center_node_uuid: str,
        min_score: float = 0,
    ) -> list[EntityNode]:
        """Sort *node_uuids* so that nodes adjacent to *center_node_uuid* come
        first, then fetch the ranked :class:`EntityNode` objects.

        Nodes directly connected to the center via RELATES_TO receive score=1;
        all others receive score=∞.  The center itself is prepended with
        score=0.1 if it appears in the input list.
        """
        filtered_uuids = [u for u in node_uuids if u != center_node_uuid]
        scores: dict[str, float] = {center_node_uuid: 0.0}

        if filtered_uuids:
            # Find which of the candidate nodes are adjacent to the center.
            aql = f"""
                FOR node_uuid IN @node_uuids
                    LET connected = FIRST(
                        FOR e IN {RELATES_TO_COLLECTION}
                        FILTER (e._from == CONCAT('{ENTITY_COLLECTION}/', @center_uuid)
                                AND e._to == CONCAT('{ENTITY_COLLECTION}/', node_uuid))
                            OR (e._to == CONCAT('{ENTITY_COLLECTION}/', @center_uuid)
                                AND e._from == CONCAT('{ENTITY_COLLECTION}/', node_uuid))
                        LIMIT 1
                        RETURN 1
                    )
                    RETURN {{ uuid: node_uuid, score: connected }}
            """
            results, _, _ = await executor.execute_query(
                aql,
                node_uuids=filtered_uuids,
                center_uuid=center_node_uuid,
                routing_='r',
            )
            for result in results:
                # connected == 1 when adjacent, null when not adjacent
                scores[result['uuid']] = 1.0 if result['score'] is not None else float('inf')

        for uuid in filtered_uuids:
            if uuid not in scores:
                scores[uuid] = float('inf')

        filtered_uuids.sort(key=lambda u: scores[u])

        if center_node_uuid in node_uuids:
            scores[center_node_uuid] = 0.1
            filtered_uuids = [center_node_uuid] + filtered_uuids

        reranked_uuids = [u for u in filtered_uuids if (1 / scores[u]) >= min_score]

        if not reranked_uuids:
            return []

        get_aql = f"""
            FOR n IN {ENTITY_COLLECTION}
              FILTER n.uuid IN @uuids
              {_ENTITY_NODE_RETURN}
        """
        records, _, _ = await executor.execute_query(get_aql, uuids=reranked_uuids, routing_='r')
        node_map = {r['uuid']: entity_node_from_record(r) for r in records}
        return [node_map[u] for u in reranked_uuids if u in node_map]

    async def episode_mentions_reranker(
        self,
        executor: QueryExecutor,
        node_uuids: list[str],
        min_score: float = 0,
    ) -> list[EntityNode]:
        """Sort *node_uuids* by ascending episode-mention count (nodes with
        fewer mentions come first), then fetch the ranked EntityNode objects.

        Nodes that appear in no MENTIONS edges receive score=∞.
        """
        if not node_uuids:
            return []

        scores: dict[str, float] = {}

        aql = f"""
            FOR node_uuid IN @node_uuids
                LET mention_count = LENGTH(
                    FOR m IN {MENTIONS_COLLECTION}
                    FILTER m._to == CONCAT('{ENTITY_COLLECTION}/', node_uuid)
                    RETURN 1
                )
                RETURN {{ uuid: node_uuid, score: mention_count }}
        """
        results, _, _ = await executor.execute_query(aql, node_uuids=node_uuids, routing_='r')
        for result in results:
            scores[result['uuid']] = float(result['score'])

        for uuid in node_uuids:
            if uuid not in scores:
                scores[uuid] = float('inf')

        sorted_uuids = list(node_uuids)
        sorted_uuids.sort(key=lambda u: scores[u])

        reranked_uuids = [u for u in sorted_uuids if scores[u] >= min_score]

        if not reranked_uuids:
            return []

        get_aql = f"""
            FOR n IN {ENTITY_COLLECTION}
              FILTER n.uuid IN @uuids
              {_ENTITY_NODE_RETURN}
        """
        records, _, _ = await executor.execute_query(get_aql, uuids=reranked_uuids, routing_='r')
        node_map = {r['uuid']: entity_node_from_record(r) for r in records}
        return [node_map[u] for u in reranked_uuids if u in node_map]

    # ------------------------------------------------------------------
    # Filter builders
    # ------------------------------------------------------------------

    def build_node_search_filters(self, search_filters: SearchFilters) -> Any:
        filter_clauses, bind_vars = aql_node_search_filter_query_constructor(search_filters)
        return {'filter_clauses': filter_clauses, 'bind_vars': bind_vars}

    def build_edge_search_filters(self, search_filters: SearchFilters) -> Any:
        filter_clauses, bind_vars = aql_edge_search_filter_query_constructor(search_filters)
        return {'filter_clauses': filter_clauses, 'bind_vars': bind_vars}

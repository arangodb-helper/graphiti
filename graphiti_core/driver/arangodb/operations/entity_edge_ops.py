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

ArangoDB entity edge operations.

Design conventions:
- Edge documents are keyed by ``_key = uuid`` for O(1) primary-key lookups.
- ``_from = "Entity/<source_node_uuid>"``, ``_to = "Entity/<target_node_uuid>"``.
- ``source_node_uuid`` and ``target_node_uuid`` are stored redundantly as
  explicit fields to simplify read queries.
- ``fact_embedding`` is stored in the document but is NOT returned by the
  standard ``get_by_*`` queries — it must be loaded lazily via
  ``load_embeddings`` / ``load_embeddings_bulk``.
- ``attributes`` is returned as ``UNSET(e, "_id", "_key", "_rev", "_from",
  "_to")`` so that ``entity_edge_from_record`` can pop the known core fields
  and leave only extra application-defined attributes.
- Date/time fields are stored as ISO-8601 strings.
- Single-document CRUD (save, delete, get by uuid) uses the ArangoDB documents
  REST API directly, avoiding full AQL parse-and-plan overhead.
  Operations that require full-collection scans (get_by_group_ids,
  get_between_nodes, get_by_node_uuid, get_duplicate_relationships) remain AQL.
"""

import logging
from datetime import datetime
from typing import Any

from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.driver.record_parsers import entity_edge_from_record
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import EdgeNotFoundError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AQL RETURN fragment — used only by get_by_group_ids and related AQL queries
# ---------------------------------------------------------------------------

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
    }
"""

# Internal ArangoDB system + edge routing fields that are stripped when
# building the ``attributes`` dict exposed to record parsers.
_ARANGO_EDGE_INTERNAL = frozenset({'_id', '_key', '_rev', '_from', '_to'})

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dt(dt: datetime | None) -> str | None:
    """Convert a datetime to an ISO-8601 string (or None)."""
    return dt.isoformat() if dt is not None else None


def _entity_edge_doc(edge: EntityEdge) -> dict[str, Any]:
    """Build the ArangoDB document dict for an EntityEdge.

    Includes ``_key``, ``_from``, and ``_to`` so the document can be
    handed directly to the collection insert API.  Extra application-defined
    attributes are merged at the top level (core fields take precedence).
    """
    doc: dict[str, Any] = {
        '_key': edge.uuid,
        '_from': f'Entity/{edge.source_node_uuid}',
        '_to': f'Entity/{edge.target_node_uuid}',
        'uuid': edge.uuid,
        'source_node_uuid': edge.source_node_uuid,
        'target_node_uuid': edge.target_node_uuid,
        'group_id': edge.group_id,
        'name': edge.name,
        'fact': edge.fact,
        'fact_embedding': edge.fact_embedding,
        'episodes': edge.episodes,
        'created_at': _dt(edge.created_at),
        'expired_at': _dt(edge.expired_at),
        'valid_at': _dt(edge.valid_at),
        'invalid_at': _dt(edge.invalid_at),
        'reference_time': _dt(edge.reference_time),
    }
    for k, v in (edge.attributes or {}).items():
        if k not in doc:
            doc[k] = v
    return doc


def _raw_doc_to_record(doc: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw ArangoDB edge document to the format expected by
    ``entity_edge_from_record``.

    The parser expects:
    - Top-level fields for all core edge properties.
    - An ``attributes`` key containing all non-internal fields (the parser
      pops the known core fields and treats the rest as extra attributes).
    - ``fact_embedding`` is intentionally absent from the top level so it is
      lazily loaded via ``load_embeddings`` (mirrors the AQL query behaviour).
    """
    attrs = {k: v for k, v in doc.items() if k not in _ARANGO_EDGE_INTERNAL}
    return {
        'uuid': doc.get('uuid'),
        'source_node_uuid': doc.get('source_node_uuid'),
        'target_node_uuid': doc.get('target_node_uuid'),
        'group_id': doc.get('group_id'),
        'name': doc.get('name'),
        'fact': doc.get('fact'),
        'episodes': doc.get('episodes'),
        'created_at': doc.get('created_at'),
        'expired_at': doc.get('expired_at'),
        'valid_at': doc.get('valid_at'),
        'invalid_at': doc.get('invalid_at'),
        'reference_time': doc.get('reference_time'),
        # fact_embedding NOT exposed at top level (lazy-load contract)
        'attributes': attrs,
    }


# ---------------------------------------------------------------------------
# Operations class
# ---------------------------------------------------------------------------


class ArangoDBEntityEdgeOperations(EntityEdgeOperations):
    """ArangoDB implementation of :class:`EntityEdgeOperations`."""

    async def save(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
        tx: Transaction | None = None,
    ) -> None:
        doc = _entity_edge_doc(edge)
        col = await (tx if tx is not None else executor).get_collection('RELATES_TO')
        await col.insert(doc, overwrite_mode='update', silent=True)
        logger.debug(f'Saved EntityEdge to Graph: {edge.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EntityEdge],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        if not edges:
            return
        docs = [_entity_edge_doc(e) for e in edges]
        col = await (tx if tx is not None else executor).get_collection('RELATES_TO')
        await col.insert_many(docs, overwrite_mode='update', silent=True)

    async def delete(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
        tx: Transaction | None = None,
    ) -> None:
        col = await (tx if tx is not None else executor).get_collection('RELATES_TO')
        await col.delete({'_key': edge.uuid}, ignore_missing=True)
        logger.debug(f'Deleted EntityEdge: {edge.uuid}')

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
    ) -> None:
        if not uuids:
            return
        col = await (tx if tx is not None else executor).get_collection('RELATES_TO')
        await col.delete_many([{'_key': k} for k in uuids])

    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
    ) -> EntityEdge:
        col = await executor.get_collection('RELATES_TO')
        doc = await col.get({'_key': uuid})
        if doc is None:
            raise EdgeNotFoundError(uuid)
        return entity_edge_from_record(_raw_doc_to_record(doc))

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
    ) -> list[EntityEdge]:
        if not uuids:
            return []
        col = await executor.get_collection('RELATES_TO')
        docs = await col.get_many([{'_key': k} for k in uuids])
        return [entity_edge_from_record(_raw_doc_to_record(d)) for d in docs]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EntityEdge]:
        parts = ['FOR e IN RELATES_TO', 'FILTER e.group_id IN @group_ids']
        bind_vars: dict[str, Any] = {'group_ids': group_ids}

        if uuid_cursor:
            parts.append('FILTER e._key < @uuid_cursor')
            bind_vars['uuid_cursor'] = uuid_cursor

        parts.append('SORT e._key DESC')

        if limit is not None:
            parts.append('LIMIT @limit')
            bind_vars['limit'] = limit

        query = ' '.join(parts) + _ENTITY_EDGE_RETURN
        records, _, _ = await executor.execute_query(query, routing_='r', **bind_vars)
        return [entity_edge_from_record(r) for r in records]

    async def get_between_nodes(
        self,
        executor: QueryExecutor,
        source_node_uuid: str,
        target_node_uuid: str,
    ) -> list[EntityEdge]:
        query = (
            """
            FOR e IN RELATES_TO
            FILTER e._from == CONCAT('Entity/', @source_node_uuid)
               AND e._to   == CONCAT('Entity/', @target_node_uuid)
        """
            + _ENTITY_EDGE_RETURN
        )
        records, _, _ = await executor.execute_query(
            query,
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
            routing_='r',
        )
        return [entity_edge_from_record(r) for r in records]

    async def get_by_node_uuid(
        self,
        executor: QueryExecutor,
        node_uuid: str,
    ) -> list[EntityEdge]:
        query = (
            """
            FOR e IN RELATES_TO
            FILTER e._from == CONCAT('Entity/', @node_uuid)
                OR e._to   == CONCAT('Entity/', @node_uuid)
        """
            + _ENTITY_EDGE_RETURN
        )
        records, _, _ = await executor.execute_query(query, node_uuid=node_uuid, routing_='r')
        return [entity_edge_from_record(r) for r in records]

    async def load_embeddings(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
    ) -> None:
        col = await executor.get_collection('RELATES_TO')
        doc = await col.get({'_key': edge.uuid})
        if doc is None:
            raise EdgeNotFoundError(edge.uuid)
        edge.fact_embedding = doc.get('fact_embedding')

    async def load_embeddings_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EntityEdge],
        batch_size: int = 100,
    ) -> None:
        if not edges:
            return
        col = await executor.get_collection('RELATES_TO')
        docs = await col.get_many([e.uuid for e in edges])
        embedding_map = {d['uuid']: d.get('fact_embedding') for d in docs}
        for edge in edges:
            if edge.uuid in embedding_map:
                edge.fact_embedding = embedding_map[edge.uuid]

    async def get_duplicate_relationships(
        self,
        executor: QueryExecutor,
        source_target_pairs: list[tuple[str, str]],
    ) -> list[tuple[str, str]]:
        if not source_target_pairs:
            return []
        query = """
            FOR pair IN @pairs
                FOR e IN RELATES_TO
                FILTER e._from == CONCAT('Entity/', pair[0])
                   AND e._to   == CONCAT('Entity/', pair[1])
                   AND e.name  == 'IS_DUPLICATE_OF'
                RETURN DISTINCT { source_uuid: pair[0], target_uuid: pair[1] }
        """
        records, _, _ = await executor.execute_query(
            query,
            pairs=list(source_target_pairs),
            routing_='r',
        )
        return [(r['source_uuid'], r['target_uuid']) for r in records]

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

ArangoDB episode node operations.

Design conventions:
- Documents are keyed by ``_key = uuid``.
- ``entity_edges`` is stored as a native JSON array of strings.
- ``source`` is stored as the string value of the :class:`EpisodeType` enum.
- Date/time fields are stored as ISO-8601 strings.
- Single-document CRUD uses the ArangoDB documents REST API directly for
  efficiency.  Complex operations (group-scoped deletes, retrieve_episodes
  with saga-traversal) remain as AQL.
- ``retrieve_episodes`` with a saga filter traverses ``HAS_EPISODE`` edges
  directly (not via named-graph traversal) so that Saga nodes — which are
  not part of the Entity → Episodic named-graph edge definition — work
  correctly.
"""

import logging
from datetime import datetime
from typing import Any

from graphiti_core.driver.arangodb import (
    HAS_EPISODE_COLLECTION,
    MENTIONS_COLLECTION,
    NEXT_EPISODE_COLLECTION,
)
from graphiti_core.driver.operations.episode_node_ops import EpisodeNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.driver.record_parsers import episodic_node_from_record
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EpisodicNode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AQL RETURN fragment — used only by get_by_group_ids / retrieve_episodes
# ---------------------------------------------------------------------------

_EPISODIC_NODE_RETURN = """
    RETURN {
        uuid:               e.uuid,
        name:               e.name,
        group_id:           e.group_id,
        created_at:         e.created_at,
        valid_at:           e.valid_at,
        source:             e.source,
        source_description: e.source_description,
        content:            e.content,
        entity_edges:       e.entity_edges
    }
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dt(dt: datetime | None) -> str | None:
    """Convert a datetime to an ISO-8601 string (or None)."""
    return dt.isoformat() if dt is not None else None


def _episode_doc(node: EpisodicNode) -> dict[str, Any]:
    """Build the ArangoDB document dict for an EpisodicNode.

    Includes ``_key`` so the document can be handed directly to the
    collection insert API.
    """
    return {
        '_key': node.uuid,
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'source_description': node.source_description,
        'content': node.content,
        'entity_edges': node.entity_edges,
        'created_at': _dt(node.created_at),
        'valid_at': _dt(node.valid_at),
        'source': node.source.value,
    }


# ---------------------------------------------------------------------------
# Operations class
# ---------------------------------------------------------------------------


class ArangoDBEpisodeNodeOperations(EpisodeNodeOperations):
    """ArangoDB implementation of :class:`EpisodeNodeOperations`."""

    async def save(
        self,
        executor: QueryExecutor,
        node: EpisodicNode,
        tx: Transaction | None = None,
    ) -> None:
        doc = _episode_doc(node)
        col = await (tx if tx is not None else executor).get_collection('Episodic')
        await col.insert(doc, overwrite_mode='update', silent=True)
        logger.debug(f'Saved Episode to Graph: {node.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EpisodicNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        if not nodes:
            return
        docs = [_episode_doc(n) for n in nodes]
        col = await (tx if tx is not None else executor).get_collection('Episodic')
        await col.insert_many(docs, overwrite_mode='update', silent=True)

    async def delete(
        self,
        executor: QueryExecutor,
        node: EpisodicNode,
        tx: Transaction | None = None,
    ) -> None:
        """Remove an episode node and all its incident edges."""
        query = f"""
            LET episode_id = CONCAT('Episodic/', @uuid)
            LET _r1 = (
                FOR e IN {MENTIONS_COLLECTION}
                FILTER e._from == episode_id
                REMOVE e IN {MENTIONS_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r2 = (
                FOR e IN {NEXT_EPISODE_COLLECTION}
                FILTER e._from == episode_id OR e._to == episode_id
                REMOVE e IN {NEXT_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r3 = (
                FOR e IN {HAS_EPISODE_COLLECTION}
                FILTER e._to == episode_id
                REMOVE e IN {HAS_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE {{ _key: @uuid }} IN Episodic OPTIONS {{ ignoreErrors: true }}
            RETURN true
        """
        if tx is not None:
            await tx.run(query, uuid=node.uuid)
        else:
            await executor.execute_query(query, uuid=node.uuid)
        logger.debug(f'Deleted Episode: {node.uuid}')

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        """Remove all episode nodes (and their incident edges) for a group."""
        query = f"""
            FOR n IN Episodic
            FILTER n.group_id == @group_id
            LET episode_id = CONCAT('Episodic/', n._key)
            LET _r1 = (
                FOR e IN {MENTIONS_COLLECTION}
                FILTER e._from == episode_id
                REMOVE e IN {MENTIONS_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r2 = (
                FOR e IN {NEXT_EPISODE_COLLECTION}
                FILTER e._from == episode_id OR e._to == episode_id
                REMOVE e IN {NEXT_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r3 = (
                FOR e IN {HAS_EPISODE_COLLECTION}
                FILTER e._to == episode_id
                REMOVE e IN {HAS_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE n IN Episodic
            RETURN true
        """
        if tx is not None:
            await tx.run(query, group_id=group_id)
        else:
            await executor.execute_query(query, group_id=group_id)

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        """Remove episode nodes (and their incident edges) by UUID list."""
        if not uuids:
            return
        query = f"""
            FOR n IN Episodic
            FILTER n._key IN @uuids
            LET episode_id = CONCAT('Episodic/', n._key)
            LET _r1 = (
                FOR e IN {MENTIONS_COLLECTION}
                FILTER e._from == episode_id
                REMOVE e IN {MENTIONS_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r2 = (
                FOR e IN {NEXT_EPISODE_COLLECTION}
                FILTER e._from == episode_id OR e._to == episode_id
                REMOVE e IN {NEXT_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r3 = (
                FOR e IN {HAS_EPISODE_COLLECTION}
                FILTER e._to == episode_id
                REMOVE e IN {HAS_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE n IN Episodic OPTIONS {{ ignoreErrors: true }}
            RETURN true
        """
        if tx is not None:
            await tx.run(query, uuids=uuids)
        else:
            await executor.execute_query(query, uuids=uuids)

    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
    ) -> EpisodicNode:
        col = await executor.get_collection('Episodic')
        doc = await col.get({'_key': uuid})
        if doc is None:
            raise NodeNotFoundError(uuid)
        return episodic_node_from_record(doc)

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
    ) -> list[EpisodicNode]:
        if not uuids:
            return []
        col = await executor.get_collection('Episodic')
        docs = await col.get_many([{'_key': k} for k in uuids])
        return [episodic_node_from_record(d) for d in docs]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EpisodicNode]:
        parts = ['FOR e IN Episodic', 'FILTER e.group_id IN @group_ids']
        bind_vars: dict[str, Any] = {'group_ids': group_ids}

        if uuid_cursor:
            parts.append('FILTER e._key < @uuid_cursor')
            bind_vars['uuid_cursor'] = uuid_cursor

        parts.append('SORT e._key DESC')

        if limit is not None:
            parts.append('LIMIT @limit')
            bind_vars['limit'] = limit

        # Build aliased RETURN inline (variable is 'e' not 'n')
        return_clause = """
            RETURN DISTINCT {
                uuid:               e.uuid,
                name:               e.name,
                group_id:           e.group_id,
                created_at:         e.created_at,
                valid_at:           e.valid_at,
                source:             e.source,
                source_description: e.source_description,
                content:            e.content,
                entity_edges:       e.entity_edges
            }
        """
        query = ' '.join(parts) + return_clause
        records, _, _ = await executor.execute_query(query, routing_='r', **bind_vars)
        return [episodic_node_from_record(r) for r in records]

    async def get_by_entity_node_uuid(
        self,
        executor: QueryExecutor,
        entity_node_uuid: str,
    ) -> list[EpisodicNode]:
        """Return all episodes that mention the given entity node."""
        query = f"""
            FOR m IN {MENTIONS_COLLECTION}
            FILTER m._to == CONCAT('Entity/', @entity_node_uuid)
                LET e = DOCUMENT(m._from)
                FILTER e != null
                RETURN DISTINCT {{
                    uuid:               e.uuid,
                    name:               e.name,
                    group_id:           e.group_id,
                    created_at:         e.created_at,
                    valid_at:           e.valid_at,
                    source:             e.source,
                    source_description: e.source_description,
                    content:            e.content,
                    entity_edges:       e.entity_edges
                }}
        """
        records, _, _ = await executor.execute_query(
            query, entity_node_uuid=entity_node_uuid, routing_='r'
        )
        return [episodic_node_from_record(r) for r in records]

    async def retrieve_episodes(
        self,
        executor: QueryExecutor,
        reference_time: datetime,
        last_n: int = 3,
        group_ids: list[str] | None = None,
        source: str | None = None,
        saga: str | None = None,
    ) -> list[EpisodicNode]:
        """Retrieve the most recent episodes up to *reference_time*.

        When *saga* is specified and *group_ids* is provided, the query
        traverses ``HAS_EPISODE`` edges outbound from matching ``Saga``
        documents (regardless of named-graph edge definitions).
        """
        reference_time_str = _dt(reference_time)

        if saga is not None and group_ids:
            # Saga-scoped query: traverse HAS_EPISODE from the matching Saga node.
            bind_vars: dict[str, Any] = {
                'saga_name': saga,
                'group_id': group_ids[0],
                'reference_time': reference_time_str,
                'num_episodes': last_n,
            }
            source_clause = 'FILTER e.source == @source' if source else ''
            if source:
                bind_vars['source'] = source

            query = f"""
                LET saga_doc = FIRST(
                    FOR s IN Saga
                    FILTER s.name == @saga_name AND s.group_id == @group_id
                    RETURN s
                )
                FOR he IN {HAS_EPISODE_COLLECTION}
                FILTER he._from == CONCAT('Saga/', saga_doc._key)
                    LET e = DOCUMENT(he._to)
                    FILTER e != null AND e.valid_at <= @reference_time
                    {source_clause}
                    SORT e.valid_at DESC
                    LIMIT @num_episodes
                    RETURN {{
                        uuid:               e.uuid,
                        name:               e.name,
                        group_id:           e.group_id,
                        created_at:         e.created_at,
                        valid_at:           e.valid_at,
                        source:             e.source,
                        source_description: e.source_description,
                        content:            e.content,
                        entity_edges:       e.entity_edges
                    }}
            """
        else:
            # General query across all (or filtered) groups.
            bind_vars = {
                'reference_time': reference_time_str,
                'num_episodes': last_n,
            }
            source_clause = 'FILTER e.source == @source' if source else ''
            group_clause = 'FILTER e.group_id IN @group_ids' if group_ids else ''
            if source:
                bind_vars['source'] = source
            if group_ids:
                bind_vars['group_ids'] = group_ids

            query = f"""
                FOR e IN Episodic
                FILTER e.valid_at <= @reference_time
                {group_clause}
                {source_clause}
                SORT e.valid_at DESC
                LIMIT @num_episodes
                RETURN {{
                    uuid:               e.uuid,
                    name:               e.name,
                    group_id:           e.group_id,
                    created_at:         e.created_at,
                    valid_at:           e.valid_at,
                    source:             e.source,
                    source_description: e.source_description,
                    content:            e.content,
                    entity_edges:       e.entity_edges
                }}
            """

        records, _, _ = await executor.execute_query(query, routing_='r', **bind_vars)
        return [episodic_node_from_record(r) for r in records]

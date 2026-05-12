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

ArangoDB saga node operations.

Design conventions:
- Documents are keyed by ``_key = uuid``.
- Date/time fields (``created_at``, ``last_summarized_at``) are stored as
  ISO-8601 strings (or null when not set).
- Parsed records are forwarded to ``get_saga_node_from_record`` from
  ``graphiti_core.nodes`` for full SagaNode construction including optional
  fields (``summary``, ``first_episode_uuid``, ``last_episode_uuid``,
  ``last_summarized_at``).
- Single-document CRUD uses the ArangoDB documents REST API directly for
  efficiency.  Complex operations (group-scoped deletes, name-and-group
  lookups) remain as AQL.
"""

import logging
from datetime import datetime
from typing import Any

from graphiti_core.driver.arangodb import HAS_EPISODE_COLLECTION
from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import SagaNode, get_saga_node_from_record

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AQL RETURN fragment — used only by get_by_group_ids / get_by_name_and_group
# ---------------------------------------------------------------------------

_SAGA_NODE_RETURN = """
    RETURN {
        uuid:               s.uuid,
        name:               s.name,
        group_id:           s.group_id,
        created_at:         s.created_at,
        summary:            s.summary,
        first_episode_uuid: s.first_episode_uuid,
        last_episode_uuid:  s.last_episode_uuid,
        last_summarized_at: s.last_summarized_at
    }
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dt(dt: datetime | None) -> str | None:
    """Convert a datetime to an ISO-8601 string (or None)."""
    return dt.isoformat() if dt is not None else None


def _saga_doc(node: SagaNode) -> dict[str, Any]:
    """Build the ArangoDB document dict for a SagaNode.

    Includes ``_key`` so the document can be handed directly to the
    collection insert API.
    """
    return {
        '_key': node.uuid,
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'created_at': _dt(node.created_at),
        'summary': node.summary,
        'first_episode_uuid': node.first_episode_uuid,
        'last_episode_uuid': node.last_episode_uuid,
        'last_summarized_at': _dt(node.last_summarized_at),
    }


# ---------------------------------------------------------------------------
# Operations class
# ---------------------------------------------------------------------------


class ArangoDBSagaNodeOperations(SagaNodeOperations):
    """ArangoDB implementation of :class:`SagaNodeOperations`."""

    async def save(
        self,
        executor: QueryExecutor,
        node: SagaNode,
        tx: Transaction | None = None,
    ) -> None:
        doc = _saga_doc(node)
        col = await (tx if tx is not None else executor).get_collection('Saga')
        await col.insert(doc, overwrite_mode='update', silent=True)
        logger.debug(f'Saved Saga Node to Graph: {node.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[SagaNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        if not nodes:
            return
        docs = [_saga_doc(n) for n in nodes]
        col = await (tx if tx is not None else executor).get_collection('Saga')
        await col.insert_many(docs, overwrite_mode='update', silent=True)

    async def delete(
        self,
        executor: QueryExecutor,
        node: SagaNode,
        tx: Transaction | None = None,
    ) -> None:
        """Remove a saga node and its outbound HAS_EPISODE edges."""
        query = f"""
            LET saga_id = CONCAT('Saga/', @uuid)
            LET _r1 = (
                FOR e IN {HAS_EPISODE_COLLECTION}
                FILTER e._from == saga_id
                REMOVE e IN {HAS_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE {{ _key: @uuid }} IN Saga OPTIONS {{ ignoreErrors: true }}
            RETURN true
        """
        if tx is not None:
            await tx.run(query, uuid=node.uuid)
        else:
            await executor.execute_query(query, uuid=node.uuid)
        logger.debug(f'Deleted Saga Node: {node.uuid}')

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        """Remove all saga nodes (and HAS_EPISODE edges) for a group."""
        query = f"""
            FOR s IN Saga
            FILTER s.group_id == @group_id
            LET saga_id = CONCAT('Saga/', s._key)
            LET _r1 = (
                FOR e IN {HAS_EPISODE_COLLECTION}
                FILTER e._from == saga_id
                REMOVE e IN {HAS_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE s IN Saga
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
        """Remove saga nodes (and HAS_EPISODE edges) by UUID list."""
        if not uuids:
            return
        query = f"""
            FOR s IN Saga
            FILTER s._key IN @uuids
            LET saga_id = CONCAT('Saga/', s._key)
            LET _r1 = (
                FOR e IN {HAS_EPISODE_COLLECTION}
                FILTER e._from == saga_id
                REMOVE e IN {HAS_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE s IN Saga OPTIONS {{ ignoreErrors: true }}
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
    ) -> SagaNode:
        col = await executor.get_collection('Saga')
        doc = await col.get({'_key': uuid})
        if doc is None:
            raise NodeNotFoundError(uuid)
        return get_saga_node_from_record(doc)

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
    ) -> list[SagaNode]:
        if not uuids:
            return []
        col = await executor.get_collection('Saga')
        docs = await col.get_many([{'_key': k} for k in uuids])
        return [get_saga_node_from_record(d) for d in docs]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[SagaNode]:
        parts = ['FOR s IN Saga', 'FILTER s.group_id IN @group_ids']
        bind_vars: dict[str, Any] = {'group_ids': group_ids}

        if uuid_cursor:
            parts.append('FILTER s._key < @uuid_cursor')
            bind_vars['uuid_cursor'] = uuid_cursor

        parts.append('SORT s._key DESC')

        if limit is not None:
            parts.append('LIMIT @limit')
            bind_vars['limit'] = limit

        return_clause = """
            RETURN {
                uuid:               s.uuid,
                name:               s.name,
                group_id:           s.group_id,
                created_at:         s.created_at,
                summary:            s.summary,
                first_episode_uuid: s.first_episode_uuid,
                last_episode_uuid:  s.last_episode_uuid,
                last_summarized_at: s.last_summarized_at
            }
        """
        query = ' '.join(parts) + return_clause
        records, _, _ = await executor.execute_query(query, routing_='r', **bind_vars)
        return [get_saga_node_from_record(r) for r in records]

    async def get_by_name_and_group(
        self,
        executor: QueryExecutor,
        name: str,
        group_id: str,
    ) -> SagaNode | None:
        """Return the saga with the given name in the given group, or None."""
        query = """
            FOR s IN Saga
            FILTER s.name == @name AND s.group_id == @group_id
            RETURN {
                uuid:               s.uuid,
                name:               s.name,
                group_id:           s.group_id,
                created_at:         s.created_at,
                summary:            s.summary,
                first_episode_uuid: s.first_episode_uuid,
                last_episode_uuid:  s.last_episode_uuid,
                last_summarized_at: s.last_summarized_at
            }
        """
        records, _, _ = await executor.execute_query(
            query, name=name, group_id=group_id, routing_='r'
        )
        if not records:
            return None
        return get_saga_node_from_record(records[0])

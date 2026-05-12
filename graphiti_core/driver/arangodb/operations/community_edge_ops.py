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

ArangoDB community edge (HAS_MEMBER) operations.

Design conventions:
- Edge documents are keyed by ``_key = uuid``.
- ``_from = "Community/<source_node_uuid>"``, ``_to = "Entity/<target_node_uuid>"``.
- ``source_node_uuid`` and ``target_node_uuid`` are stored redundantly for easy reads.
- Date/time fields are stored as ISO-8601 strings.
- Single-document CRUD uses the ArangoDB documents REST API directly.
  ``get_by_group_ids`` (pagination) remains as AQL.
"""

import logging
from datetime import datetime
from typing import Any

from graphiti_core.driver.operations.community_edge_ops import CommunityEdgeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.edges import CommunityEdge
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.helpers import parse_db_date

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AQL RETURN fragment — used only by get_by_group_ids
# ---------------------------------------------------------------------------

_COMMUNITY_EDGE_RETURN = """
    RETURN {
        uuid:             e.uuid,
        source_node_uuid: e.source_node_uuid,
        target_node_uuid: e.target_node_uuid,
        group_id:         e.group_id,
        created_at:       e.created_at
    }
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dt(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _community_edge_from_record(record: Any) -> CommunityEdge:
    return CommunityEdge(
        uuid=record['uuid'],
        group_id=record['group_id'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        created_at=parse_db_date(record['created_at']),  # type: ignore[arg-type]
    )


def _community_edge_doc(edge: CommunityEdge) -> dict[str, Any]:
    """Build the ArangoDB document dict for a HAS_MEMBER edge.

    Includes ``_key``, ``_from``, and ``_to`` so the document can be handed
    directly to the collection insert API.
    """
    return {
        '_key': edge.uuid,
        '_from': f'Community/{edge.source_node_uuid}',
        '_to': f'Entity/{edge.target_node_uuid}',
        'uuid': edge.uuid,
        'source_node_uuid': edge.source_node_uuid,
        'target_node_uuid': edge.target_node_uuid,
        'group_id': edge.group_id,
        'created_at': _dt(edge.created_at),
    }


# ---------------------------------------------------------------------------
# Operations class
# ---------------------------------------------------------------------------


class ArangoDBCommunityEdgeOperations(CommunityEdgeOperations):
    """ArangoDB implementation of :class:`CommunityEdgeOperations`."""

    async def save(
        self,
        executor: QueryExecutor,
        edge: CommunityEdge,
        tx: Transaction | None = None,
    ) -> None:
        doc = _community_edge_doc(edge)
        col = await (tx if tx is not None else executor).get_collection('HAS_MEMBER')
        await col.insert(doc, overwrite_mode='update', silent=True)
        logger.debug(f'Saved CommunityEdge to Graph: {edge.uuid}')

    async def delete(
        self,
        executor: QueryExecutor,
        edge: CommunityEdge,
        tx: Transaction | None = None,
    ) -> None:
        col = await (tx if tx is not None else executor).get_collection('HAS_MEMBER')
        await col.delete({'_key': edge.uuid}, ignore_missing=True)
        logger.debug(f'Deleted CommunityEdge: {edge.uuid}')

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
    ) -> None:
        if not uuids:
            return
        col = await (tx if tx is not None else executor).get_collection('HAS_MEMBER')
        await col.delete_many([{'_key': k} for k in uuids])

    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
    ) -> CommunityEdge:
        col = await executor.get_collection('HAS_MEMBER')
        doc = await col.get({'_key': uuid})
        if doc is None:
            raise EdgeNotFoundError(uuid)
        return _community_edge_from_record(doc)

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
    ) -> list[CommunityEdge]:
        if not uuids:
            return []
        col = await executor.get_collection('HAS_MEMBER')
        docs = await col.get_many([{'_key': k} for k in uuids])
        return [_community_edge_from_record(d) for d in docs]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[CommunityEdge]:
        parts = ['FOR e IN HAS_MEMBER', 'FILTER e.group_id IN @group_ids']
        bind_vars: dict[str, Any] = {'group_ids': group_ids}

        if uuid_cursor:
            parts.append('FILTER e._key < @uuid_cursor')
            bind_vars['uuid_cursor'] = uuid_cursor

        parts.append('SORT e._key DESC')

        if limit is not None:
            parts.append('LIMIT @limit')
            bind_vars['limit'] = limit

        query = ' '.join(parts) + _COMMUNITY_EDGE_RETURN
        records, _, _ = await executor.execute_query(query, routing_='r', **bind_vars)
        return [_community_edge_from_record(r) for r in records]

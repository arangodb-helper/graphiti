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

ArangoDB community node operations.

Design conventions:
- Documents are keyed by ``_key = uuid``.
- ``name_embedding`` is stored as a native float array and IS returned in the
  standard ``get_by_*`` queries (unlike entity nodes, community nodes always
  carry their embedding in read responses).
- Date/time fields are stored as ISO-8601 strings.
- Single-document CRUD uses the ArangoDB documents REST API directly for
  efficiency.  Complex operations (group-scoped deletes, pagination) remain
  as AQL.
"""

import logging
from datetime import datetime
from typing import Any

from graphiti_core.driver.arangodb import HAS_MEMBER_COLLECTION
from graphiti_core.driver.operations.community_node_ops import CommunityNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.driver.record_parsers import community_node_from_record
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import CommunityNode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AQL RETURN fragment — used only by get_by_group_ids (full-scan + filter)
# ---------------------------------------------------------------------------

_COMMUNITY_NODE_RETURN = """
    RETURN {
        uuid:           c.uuid,
        name:           c.name,
        group_id:       c.group_id,
        created_at:     c.created_at,
        name_embedding: c.name_embedding,
        summary:        c.summary
    }
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dt(dt: datetime | None) -> str | None:
    """Convert a datetime to an ISO-8601 string (or None)."""
    return dt.isoformat() if dt is not None else None


def _community_doc(node: CommunityNode) -> dict[str, Any]:
    """Build the ArangoDB document dict for a CommunityNode.

    Includes ``_key`` so the document can be handed directly to the
    collection insert API.
    """
    return {
        '_key': node.uuid,
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'summary': node.summary,
        'name_embedding': node.name_embedding,
        'created_at': _dt(node.created_at),
    }


# ---------------------------------------------------------------------------
# Operations class
# ---------------------------------------------------------------------------


class ArangoDBCommunityNodeOperations(CommunityNodeOperations):
    """ArangoDB implementation of :class:`CommunityNodeOperations`."""

    async def save(
        self,
        executor: QueryExecutor,
        node: CommunityNode,
        tx: Transaction | None = None,
    ) -> None:
        doc = _community_doc(node)
        col = await (tx if tx is not None else executor).get_collection('Community')
        await col.insert(doc, overwrite_mode='update', silent=True)
        logger.debug(f'Saved Community Node to Graph: {node.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[CommunityNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        if not nodes:
            return
        docs = [_community_doc(n) for n in nodes]
        col = await (tx if tx is not None else executor).get_collection('Community')
        await col.insert_many(docs, overwrite_mode='update', silent=True)

    async def delete(
        self,
        executor: QueryExecutor,
        node: CommunityNode,
        tx: Transaction | None = None,
    ) -> None:
        """Remove a community node and all of its outbound HAS_MEMBER edges."""
        query = f"""
            LET community_id = CONCAT('Community/', @uuid)
            LET _r1 = (
                FOR e IN {HAS_MEMBER_COLLECTION}
                FILTER e._from == community_id
                REMOVE e IN {HAS_MEMBER_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE {{ _key: @uuid }} IN Community OPTIONS {{ ignoreErrors: true }}
            RETURN true
        """
        if tx is not None:
            await tx.run(query, uuid=node.uuid)
        else:
            await executor.execute_query(query, uuid=node.uuid)
        logger.debug(f'Deleted Community Node: {node.uuid}')

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        """Remove all community nodes (and HAS_MEMBER edges) for a group."""
        query = f"""
            FOR c IN Community
            FILTER c.group_id == @group_id
            LET community_id = CONCAT('Community/', c._key)
            LET _r1 = (
                FOR e IN {HAS_MEMBER_COLLECTION}
                FILTER e._from == community_id
                REMOVE e IN {HAS_MEMBER_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE c IN Community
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
        """Remove community nodes (and HAS_MEMBER edges) by UUID list."""
        if not uuids:
            return
        query = f"""
            FOR c IN Community
            FILTER c._key IN @uuids
            LET community_id = CONCAT('Community/', c._key)
            LET _r1 = (
                FOR e IN {HAS_MEMBER_COLLECTION}
                FILTER e._from == community_id
                REMOVE e IN {HAS_MEMBER_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE c IN Community OPTIONS {{ ignoreErrors: true }}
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
    ) -> CommunityNode:
        col = await executor.get_collection('Community')
        doc = await col.get({'_key': uuid})
        if doc is None:
            raise NodeNotFoundError(uuid)
        return community_node_from_record(doc)

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
    ) -> list[CommunityNode]:
        if not uuids:
            return []
        col = await executor.get_collection('Community')
        docs = await col.get_many([{'_key': k} for k in uuids])
        return [community_node_from_record(d) for d in docs]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[CommunityNode]:
        parts = ['FOR c IN Community', 'FILTER c.group_id IN @group_ids']
        bind_vars: dict[str, Any] = {'group_ids': group_ids}

        if uuid_cursor:
            parts.append('FILTER c._key < @uuid_cursor')
            bind_vars['uuid_cursor'] = uuid_cursor

        parts.append('SORT c._key DESC')

        if limit is not None:
            parts.append('LIMIT @limit')
            bind_vars['limit'] = limit

        return_clause = """
            RETURN {
                uuid:           c.uuid,
                name:           c.name,
                group_id:       c.group_id,
                created_at:     c.created_at,
                name_embedding: c.name_embedding,
                summary:        c.summary
            }
        """
        query = ' '.join(parts) + return_clause
        records, _, _ = await executor.execute_query(query, routing_='r', **bind_vars)
        return [community_node_from_record(r) for r in records]

    async def load_name_embedding(
        self,
        executor: QueryExecutor,
        node: CommunityNode,
    ) -> None:
        col = await executor.get_collection('Community')
        doc = await col.get({'_key': node.uuid})
        if doc is None:
            raise NodeNotFoundError(node.uuid)
        node.name_embedding = doc.get('name_embedding')

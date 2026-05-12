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

ArangoDB entity node operations.

Design conventions:
- Documents are keyed by ``_key = uuid`` for O(1) primary-key lookups.
- ``labels`` is stored as a ``list[str]`` field on the document.
- ``name_embedding`` is stored as a native float array.  It is NOT returned by
  the standard ``get_by_*`` queries (lazy-loaded via ``load_embeddings`` /
  ``load_embeddings_bulk``) so callers are not surprised by large payloads.
- ``attributes`` is passed through the shared ``entity_node_from_record``
  parser which pops the known core fields and keeps only extra application
  attributes.
- Date/time fields are stored as ISO-8601 strings.  ``parse_db_date`` in
  ``graphiti_core.helpers`` handles both ``neo4j_time.DateTime`` and str.
- Single-document CRUD uses the ArangoDB documents REST API directly
  (``collection.insert``, ``collection.get``, ``collection.delete``) which
  avoids full AQL parse-and-plan overhead for simple key-based operations.
  Complex operations that require full-collection scans or multi-collection
  cascades still use AQL.
"""

import logging
from datetime import datetime
from typing import Any

from graphiti_core.driver.arangodb import (
    HAS_EPISODE_COLLECTION,
    HAS_MEMBER_COLLECTION,
    MENTIONS_COLLECTION,
    RELATES_TO_COLLECTION,
)
from graphiti_core.driver.operations.entity_node_ops import EntityNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.driver.record_parsers import entity_node_from_record
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EntityNode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AQL RETURN fragment — used only by get_by_group_ids (full-scan + filter)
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
    }
"""

# Internal ArangoDB system fields that should not appear in the logical
# document or in the ``attributes`` dict exposed to record parsers.
_ARANGO_INTERNAL = frozenset({'_id', '_key', '_rev'})

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dt(dt: datetime | None) -> str | None:
    """Convert a datetime to an ISO-8601 string (or None)."""
    return dt.isoformat() if dt is not None else None


def _entity_doc(node: EntityNode) -> dict[str, Any]:
    """Build the ArangoDB document dict for an EntityNode.

    Includes ``_key`` so the document can be handed directly to the
    collection insert/replace API.  Extra application-defined attributes
    are merged at the top level (core fields take precedence).
    """
    doc: dict[str, Any] = {
        '_key': node.uuid,
        'uuid': node.uuid,
        'name': node.name,
        'name_embedding': node.name_embedding,
        'group_id': node.group_id,
        'summary': node.summary,
        'created_at': _dt(node.created_at),
        'labels': list(set(node.labels + ['Entity'])),
    }
    # Merge extra attributes flat (skip keys already present)
    for k, v in (node.attributes or {}).items():
        if k not in doc:
            doc[k] = v
    return doc


def _raw_doc_to_record(doc: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw ArangoDB document to the format expected by
    ``entity_node_from_record``.

    The parser expects:
    - Top-level fields: ``uuid``, ``name``, ``group_id``, ``created_at``,
      ``summary``, ``labels``  (``name_embedding`` intentionally absent so it
      is lazily loaded via ``load_embeddings``).
    - An ``attributes`` key containing all non-internal fields (the parser
      pops the known core fields and treats the rest as extra attributes).
    """
    attrs = {k: v for k, v in doc.items() if k not in _ARANGO_INTERNAL}
    return {
        'uuid': doc.get('uuid'),
        'name': doc.get('name'),
        'group_id': doc.get('group_id'),
        'created_at': doc.get('created_at'),
        'summary': doc.get('summary'),
        'labels': doc.get('labels', []),
        # name_embedding is NOT exposed at the top level so that
        # entity_node_from_record sets it to None (lazy-load contract).
        'attributes': attrs,
    }


# ---------------------------------------------------------------------------
# Operations class
# ---------------------------------------------------------------------------


class ArangoDBEntityNodeOperations(EntityNodeOperations):
    """ArangoDB implementation of :class:`EntityNodeOperations`."""

    async def save(
        self,
        executor: QueryExecutor,
        node: EntityNode,
        tx: Transaction | None = None,
    ) -> None:
        doc = _entity_doc(node)
        col = await (tx if tx is not None else executor).get_collection('Entity')
        await col.insert(doc, overwrite_mode='update', silent=True)
        logger.debug(f'Saved Entity to Graph: {node.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EntityNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        if not nodes:
            return
        docs = [_entity_doc(n) for n in nodes]
        col = await (tx if tx is not None else executor).get_collection('Entity')
        await col.insert_many(docs, overwrite_mode='update', silent=True)

    async def delete(
        self,
        executor: QueryExecutor,
        node: EntityNode,
        tx: Transaction | None = None,
    ) -> None:
        """Remove an entity node and all of its incident edges.

        The cascade to incident edge collections must be expressed in AQL
        because the documents API has no multi-collection cascade support.
        The final REMOVE of the entity document itself also stays in AQL so
        that the whole operation is a single round-trip when inside a
        transaction.
        """
        query = f"""
            LET entity_id = CONCAT('Entity/', @uuid)
            LET _r1 = (
                FOR e IN {RELATES_TO_COLLECTION}
                FILTER e._from == entity_id OR e._to == entity_id
                REMOVE e IN {RELATES_TO_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r2 = (
                FOR e IN {MENTIONS_COLLECTION}
                FILTER e._to == entity_id
                REMOVE e IN {MENTIONS_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r3 = (
                FOR e IN {HAS_MEMBER_COLLECTION}
                FILTER e._to == entity_id
                REMOVE e IN {HAS_MEMBER_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r4 = (
                FOR e IN {HAS_EPISODE_COLLECTION}
                FILTER e._from == entity_id
                REMOVE e IN {HAS_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE {{ _key: @uuid }} IN Entity OPTIONS {{ ignoreErrors: true }}
            RETURN true
        """
        if tx is not None:
            await tx.run(query, uuid=node.uuid)
        else:
            await executor.execute_query(query, uuid=node.uuid)
        logger.debug(f'Deleted Entity: {node.uuid}')

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        """Remove all entity nodes (and their incident edges) for a group."""
        query = f"""
            FOR n IN Entity
            FILTER n.group_id == @group_id
            LET entity_id = CONCAT('Entity/', n._key)
            LET _r1 = (
                FOR e IN {RELATES_TO_COLLECTION}
                FILTER e._from == entity_id OR e._to == entity_id
                REMOVE e IN {RELATES_TO_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r2 = (
                FOR e IN {MENTIONS_COLLECTION}
                FILTER e._to == entity_id
                REMOVE e IN {MENTIONS_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r3 = (
                FOR e IN {HAS_MEMBER_COLLECTION}
                FILTER e._to == entity_id
                REMOVE e IN {HAS_MEMBER_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r4 = (
                FOR e IN {HAS_EPISODE_COLLECTION}
                FILTER e._from == entity_id
                REMOVE e IN {HAS_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE n IN Entity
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
        """Remove entity nodes (and their incident edges) by UUID list."""
        if not uuids:
            return
        query = f"""
            FOR n IN Entity
            FILTER n._key IN @uuids
            LET entity_id = CONCAT('Entity/', n._key)
            LET _r1 = (
                FOR e IN {RELATES_TO_COLLECTION}
                FILTER e._from == entity_id OR e._to == entity_id
                REMOVE e IN {RELATES_TO_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r2 = (
                FOR e IN {MENTIONS_COLLECTION}
                FILTER e._to == entity_id
                REMOVE e IN {MENTIONS_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r3 = (
                FOR e IN {HAS_MEMBER_COLLECTION}
                FILTER e._to == entity_id
                REMOVE e IN {HAS_MEMBER_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            LET _r4 = (
                FOR e IN {HAS_EPISODE_COLLECTION}
                FILTER e._from == entity_id
                REMOVE e IN {HAS_EPISODE_COLLECTION} OPTIONS {{ ignoreErrors: true }}
                RETURN 1
            )
            REMOVE n IN Entity OPTIONS {{ ignoreErrors: true }}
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
    ) -> EntityNode:
        col = await executor.get_collection('Entity')
        doc = await col.get({'_key': uuid})
        if doc is None:
            raise NodeNotFoundError(uuid)
        return entity_node_from_record(_raw_doc_to_record(doc))

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
    ) -> list[EntityNode]:
        if not uuids:
            return []
        col = await executor.get_collection('Entity')
        docs = await col.get_many([{'_key': k} for k in uuids])
        return [entity_node_from_record(_raw_doc_to_record(d)) for d in docs]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EntityNode]:
        parts = ['FOR n IN Entity', 'FILTER n.group_id IN @group_ids']
        bind_vars: dict[str, Any] = {'group_ids': group_ids}

        if uuid_cursor:
            parts.append('FILTER n._key < @uuid_cursor')
            bind_vars['uuid_cursor'] = uuid_cursor

        parts.append('SORT n._key DESC')

        if limit is not None:
            parts.append('LIMIT @limit')
            bind_vars['limit'] = limit

        query = ' '.join(parts) + _ENTITY_NODE_RETURN
        records, _, _ = await executor.execute_query(query, routing_='r', **bind_vars)
        return [entity_node_from_record(r) for r in records]

    async def load_embeddings(
        self,
        executor: QueryExecutor,
        node: EntityNode,
    ) -> None:
        col = await executor.get_collection('Entity')
        doc = await col.get({'_key': node.uuid})
        if doc is None:
            raise NodeNotFoundError(node.uuid)
        node.name_embedding = doc.get('name_embedding')

    async def load_embeddings_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EntityNode],
        batch_size: int = 100,
    ) -> None:
        if not nodes:
            return
        col = await executor.get_collection('Entity')
        docs = await col.get_many([n.uuid for n in nodes])
        embedding_map = {d['uuid']: d.get('name_embedding') for d in docs}
        for node in nodes:
            if node.uuid in embedding_map:
                node.name_embedding = embedding_map[node.uuid]

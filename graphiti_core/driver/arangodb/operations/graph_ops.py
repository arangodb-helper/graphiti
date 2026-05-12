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

ArangoDB graph maintenance operations.

- ``build_indices_and_constraints``: creates vertex/edge collections, the named
  graph ``"graphiti"``, persistent range indexes, ArangoSearch views, and vector
  indexes (ArangoDB 3.12+).
- ``delete_all_indexes``: drops all non-primary indexes and the four ArangoSearch
  views.
"""

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from graphiti_core.driver.arangodb import (
    ALL_COLLECTIONS,
    ALL_EDGE_COLLECTIONS,
    ALL_VERTEX_COLLECTIONS,
    ARANGO_GRAPH_NAME,
    COMMUNITY_COLLECTION,
    ENTITY_COLLECTION,
    EPISODIC_COLLECTION,
    HAS_EPISODE_COLLECTION,
    HAS_MEMBER_COLLECTION,
    MENTIONS_COLLECTION,
    NEXT_EPISODE_COLLECTION,
    RELATES_TO_COLLECTION,
    SAGA_COLLECTION,
)
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.operations.graph_utils import Neighbor, label_propagation
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.driver.record_parsers import community_node_from_record, entity_node_from_record
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Named graph: edge definitions declare which collections belong to each
# edge type and which vertex collections are on either end.
# ---------------------------------------------------------------------------

_GRAPH_EDGE_DEFINITIONS: list[dict[str, Any]] = [
    {
        'collection': RELATES_TO_COLLECTION,
        'from': [ENTITY_COLLECTION],
        'to': [ENTITY_COLLECTION],
    },
    {
        'collection': MENTIONS_COLLECTION,
        'from': [EPISODIC_COLLECTION],
        'to': [ENTITY_COLLECTION],
    },
    {
        'collection': HAS_MEMBER_COLLECTION,
        'from': [COMMUNITY_COLLECTION],
        'to': [ENTITY_COLLECTION],
    },
    {
        'collection': HAS_EPISODE_COLLECTION,
        'from': [ENTITY_COLLECTION],
        'to': [EPISODIC_COLLECTION],
    },
    {
        'collection': NEXT_EPISODE_COLLECTION,
        'from': [EPISODIC_COLLECTION],
        'to': [EPISODIC_COLLECTION],
    },
]

# ---------------------------------------------------------------------------
# Persistent (range) index specifications
# Each entry is (field_name, unique).
# ---------------------------------------------------------------------------

_PERSISTENT_INDEXES: dict[str, list[tuple[str, bool]]] = {
    ENTITY_COLLECTION: [
        ('uuid', True),
        ('group_id', False),
        ('name', False),
        ('created_at', False),
    ],
    EPISODIC_COLLECTION: [
        ('uuid', True),
        ('group_id', False),
        ('created_at', False),
        ('valid_at', False),
    ],
    COMMUNITY_COLLECTION: [
        ('uuid', True),
        ('group_id', False),
        ('name', False),
    ],
    SAGA_COLLECTION: [
        ('uuid', True),
        ('group_id', False),
        ('name', False),
    ],
    RELATES_TO_COLLECTION: [
        ('uuid', True),
        ('group_id', False),
        ('name', False),
        ('created_at', False),
        ('expired_at', False),
        ('valid_at', False),
        ('invalid_at', False),
    ],
    MENTIONS_COLLECTION: [
        ('uuid', True),
        ('group_id', False),
    ],
    HAS_MEMBER_COLLECTION: [
        ('uuid', True),
    ],
    HAS_EPISODE_COLLECTION: [
        ('uuid', True),
        ('group_id', False),
    ],
    NEXT_EPISODE_COLLECTION: [
        ('uuid', True),
        ('group_id', False),
    ],
}

# ---------------------------------------------------------------------------
# ArangoSearch view definitions
# View name -> ArangoSearch link properties dict.
# ---------------------------------------------------------------------------

_ARANGOSEARCH_VIEWS: dict[str, dict[str, Any]] = {
    'episode_content': {
        'links': {
            EPISODIC_COLLECTION: {
                'analyzers': ['text_en'],
                'fields': {
                    'content': {},
                    'source': {},
                    'source_description': {},
                    'group_id': {},
                },
                'includeAllFields': False,
            }
        }
    },
    'node_name_and_summary': {
        'links': {
            ENTITY_COLLECTION: {
                'analyzers': ['text_en'],
                'fields': {
                    'name': {},
                    'summary': {},
                    'group_id': {},
                },
                'includeAllFields': False,
            }
        }
    },
    'community_name': {
        'links': {
            COMMUNITY_COLLECTION: {
                'analyzers': ['text_en'],
                'fields': {
                    'name': {},
                    'group_id': {},
                },
                'includeAllFields': False,
            }
        }
    },
    'edge_name_and_fact': {
        'links': {
            RELATES_TO_COLLECTION: {
                'analyzers': ['text_en'],
                'fields': {
                    'name': {},
                    'fact': {},
                    'group_id': {},
                },
                'includeAllFields': False,
            }
        }
    },
}

# Collections that carry vector embeddings: (collection_name, field_name).
_VECTOR_INDEX_SPECS: list[tuple[str, str]] = [
    (ENTITY_COLLECTION, 'name_embedding'),
    (RELATES_TO_COLLECTION, 'fact_embedding'),
]

# Minimum ArangoDB version required for native vector index support.
_MIN_ARANGO_MAJOR = 3
_MIN_ARANGO_MINOR = 12


class ArangoDBGraphMaintenanceOperations(GraphMaintenanceOperations):
    """GraphMaintenanceOperations implementation for ArangoDB.

    We provide schema-setup methods (``build_indices_and_constraints`` and
    ``delete_all_indexes``).
    Args:
        get_db: An async callable that returns the connected ``StandardDatabase``
            handle (typically ``ArangoDBDriver._get_db``).
        vector_dimensions: Number of dimensions in embedding vectors.  Used when
            creating the vector index.  Defaults to 1536 (OpenAI
            text-embedding-3-small / ada-002).
    """

    def __init__(
        self,
        get_db: Callable[[], Awaitable[Any]],
        vector_dimensions: int = 1536,
    ) -> None:
        self._get_db = get_db
        self._vector_dimensions = vector_dimensions

    # ------------------------------------------------------------------
    # build_indices_and_constraints
    # ------------------------------------------------------------------

    async def build_indices_and_constraints(
        self,
        executor: QueryExecutor,
        delete_existing: bool = False,
    ) -> None:
        """Set up the full ArangoDB schema.

        Creates:
        - Vertex collections: ``Entity``, ``Episodic``, ``Community``, ``Saga``
        - Edge collections: ``RELATES_TO``, ``MENTIONS``, ``HAS_MEMBER``,
          ``HAS_EPISODE``, ``NEXT_EPISODE``
        - Named graph ``"graphiti"``
        - Persistent range indexes on all collections
        - Four ArangoSearch views for fulltext search
        - Vector indexes on ``Entity.name_embedding`` and
          ``RELATES_TO.fact_embedding`` (requires ArangoDB 3.12+)

        All creation calls are idempotent.
        """
        if delete_existing:
            await self.delete_all_indexes(executor)

        db = await self._get_db()

        await self._setup_collections_and_graph(db)
        await self._setup_persistent_indexes(db)
        await self._setup_arangosearch_views(db)
        await self._setup_vector_indexes(db)

        logger.info('ArangoDB: schema setup complete')

    # ------------------------------------------------------------------
    # Collections and named graph
    # ------------------------------------------------------------------

    async def _setup_collections_and_graph(self, db: Any) -> None:
        """Create vertex/edge collections and the named graph (idempotent).

        The ``has_collection`` → ``create_collection`` sequence is inherently
        racy when multiple coroutines run ``build_indices_and_constraints``
        concurrently (e.g. the background task created in ``__init__`` and an
        explicit call from a test fixture).  Duplicate-name errors (HTTP 409 /
        ArangoDB error 1207) are therefore silently ignored.
        """
        # Import here so that importing this module does not require
        # python-arango-async to be installed (the driver guards that).
        from arangoasync.typings import CollectionType

        def _is_duplicate(exc: Exception) -> bool:
            s = str(exc).lower()
            return any(tok in s for tok in ('duplicate', '1207', '409'))

        for name in ALL_VERTEX_COLLECTIONS:
            if not await db.has_collection(name):
                try:
                    await db.create_collection(name, col_type=CollectionType.DOCUMENT)
                    logger.debug('ArangoDB: created vertex collection %r', name)
                except Exception as exc:
                    if _is_duplicate(exc):
                        logger.debug(
                            'ArangoDB: vertex collection %r already exists (tolerated race)', name
                        )
                    else:
                        raise
            else:
                logger.debug('ArangoDB: vertex collection %r already exists', name)

        for name in ALL_EDGE_COLLECTIONS:
            if not await db.has_collection(name):
                try:
                    await db.create_collection(name, col_type=CollectionType.EDGE)
                    logger.debug('ArangoDB: created edge collection %r', name)
                except Exception as exc:
                    if _is_duplicate(exc):
                        logger.debug(
                            'ArangoDB: edge collection %r already exists (tolerated race)', name
                        )
                    else:
                        raise
            else:
                logger.debug('ArangoDB: edge collection %r already exists', name)

        if not await db.has_graph(ARANGO_GRAPH_NAME):
            try:
                await db.create_graph(
                    ARANGO_GRAPH_NAME,
                    edge_definitions=_GRAPH_EDGE_DEFINITIONS,
                )
                logger.debug('ArangoDB: created named graph %r', ARANGO_GRAPH_NAME)
            except Exception as exc:
                if _is_duplicate(exc):
                    logger.debug(
                        'ArangoDB: named graph %r already exists (tolerated race)',
                        ARANGO_GRAPH_NAME,
                    )
                else:
                    raise
        else:
            logger.debug('ArangoDB: named graph %r already exists', ARANGO_GRAPH_NAME)

    # ------------------------------------------------------------------
    # Persistent range indexes
    # ------------------------------------------------------------------

    async def _setup_persistent_indexes(self, db: Any) -> None:
        """Create persistent range indexes on every collection (idempotent).

        ArangoDB is idempotent for persistent index creation: when an index with
        identical fields already exists it is returned rather than duplicated.
        The duplicate-suppression block below handles edge cases where older
        ArangoDB versions raise an error instead.
        """
        for coll_name, specs in _PERSISTENT_INDEXES.items():
            coll = db.collection(coll_name)
            for field, unique in specs:
                try:
                    await coll.add_index(
                        type='persistent',
                        fields=[field],
                        options={'unique': unique, 'sparse': False},
                    )
                    logger.debug(
                        'ArangoDB: persistent index on %s.%s (unique=%s)',
                        coll_name,
                        field,
                        unique,
                    )
                except Exception as exc:
                    err_str = str(exc).lower()
                    if any(tok in err_str for tok in ('duplicate', 'already exists', '409')):
                        logger.debug(
                            'ArangoDB: persistent index on %s.%s already exists (skipped)',
                            coll_name,
                            field,
                        )
                    else:
                        raise

    # ------------------------------------------------------------------
    # ArangoSearch views
    # ------------------------------------------------------------------

    async def _setup_arangosearch_views(self, db: Any) -> None:
        """Create the four ArangoSearch views for fulltext search (idempotent).

        The ``has_view`` → ``create_view`` check is inherently racy when two
        coroutines run ``build_indices_and_constraints`` concurrently.  A
        duplicate-name error (HTTP 409 / ArangoDB error 1207) is therefore
        silently ignored here.
        """
        existing_views: set[str] = {v.get('name', '') for v in (await db.views() or [])}
        for view_name, properties in _ARANGOSEARCH_VIEWS.items():
            if view_name in existing_views:
                logger.debug('ArangoDB: ArangoSearch view %r already exists', view_name)
                continue
            try:
                await db.create_view(
                    name=view_name,
                    view_type='arangosearch',
                    properties=properties,
                )
                logger.debug('ArangoDB: created ArangoSearch view %r', view_name)
            except Exception as exc:
                err_str = str(exc).lower()
                if any(tok in err_str for tok in ('duplicate', '1207', '409')):
                    logger.debug(
                        'ArangoDB: ArangoSearch view %r already exists (tolerated race)',
                        view_name,
                    )
                else:
                    raise

    # ------------------------------------------------------------------
    # Vector indexes (requires ArangoDB 3.12+)
    # ------------------------------------------------------------------

    async def _check_server_version(self, db: Any) -> None:
        """Raise RuntimeError if the ArangoDB server is older than 3.12."""
        version_info = await db.version()
        version_str = version_info.get('version', '')
        try:
            parts = version_str.split('.')
            major, minor = int(parts[0]), int(parts[1])
        except (IndexError, ValueError) as exc:
            raise RuntimeError(
                f'ArangoDB: unable to parse server version string {version_str!r}.  '
                'Cannot verify vector index support.'
            ) from exc

        if (major, minor) < (_MIN_ARANGO_MAJOR, _MIN_ARANGO_MINOR):
            raise RuntimeError(
                f'ArangoDB {_MIN_ARANGO_MAJOR}.{_MIN_ARANGO_MINOR}+ is required for '
                f'native vector index support.  Server version: {version_str}.  '
                'Upgrade ArangoDB to enable similarity search via APPROX_NEAR_COSINE().'
            )
        logger.debug('ArangoDB: server version %r satisfies the 3.12+ requirement', version_str)

    async def _setup_vector_indexes(self, db: Any) -> None:
        """Create cosine-similarity vector indexes (requires ArangoDB 3.12+).

        Two vector indexes are created:
        - ``Entity.name_embedding``  — used by node similarity search
        - ``RELATES_TO.fact_embedding`` — used by edge similarity search

        The ``dimension`` parameter must match the output size of the configured
        embedding model.  The default of 1536 matches OpenAI's
        ``text-embedding-3-small`` and ``ada-002`` models.

        ArangoDB IVF vector indexes require at least ``nLists * 39`` training
        vectors to build the clustering centroids.  If the collection holds
        insufficient data at creation time, ArangoDB returns ERR 1555 and the
        index is left in an ``"unusable"`` state — it will NOT automatically
        retrain as new documents are inserted.

        To recover, callers should re-invoke ``build_indices_and_constraints``
        after inserting enough documents.  This method detects any existing
        ``"unusable"`` vector index, drops it, and attempts a fresh creation.
        If there is still not enough training data the new attempt will also
        fail with ERR 1555, which is silently ignored again.
        """
        await self._check_server_version(db)

        for coll_name, field in _VECTOR_INDEX_SPECS:
            coll = db.collection(coll_name)

            # Inspect existing indexes: if a vector index on this field already
            # exists and is "ready", skip creation.  If it is "unusable" (was
            # created before enough training data was present), drop it so we
            # can attempt a fresh creation below.
            should_skip = False
            existing_indexes = await coll.indexes() or []
            for idx in existing_indexes:
                if idx.type == 'vector' and idx.fields == [field]:
                    if idx.training_state == 'ready':
                        logger.debug(
                            'ArangoDB: vector index on %s.%s already ready (skipped)',
                            coll_name,
                            field,
                        )
                        should_skip = True
                    elif idx.training_state == 'unusable':
                        # The index was created when the collection lacked
                        # sufficient training data.  Drop it so we can
                        # recreate it with the data that is now present.
                        logger.info(
                            'ArangoDB: dropping unusable vector index on %s.%s '
                            'for recreation with current training data.',
                            coll_name,
                            field,
                        )
                        await coll.delete_index(idx.id, ignore_missing=True)
                    break  # only one vector index per field expected

            if should_skip:
                continue

            try:
                await coll.add_index(
                    type='vector',
                    fields=[field],
                    options={
                        'params': {
                            'metric': 'cosine',
                            'dimension': self._vector_dimensions,
                            'nLists': 10,
                        },
                        'inBackground': False,
                    },
                )
                logger.debug(
                    'ArangoDB: vector index on %s.%s (dimensions=%d, metric=cosine)',
                    coll_name,
                    field,
                    self._vector_dimensions,
                )
            except Exception as exc:
                err_str = str(exc).lower()
                if any(tok in err_str for tok in ('duplicate', 'already exists', '409')):
                    logger.debug(
                        'ArangoDB: vector index on %s.%s already exists (skipped)',
                        coll_name,
                        field,
                    )
                elif '1555' in err_str or 'not ready' in err_str:
                    # ArangoDB requires at least nLists * 39 training vectors
                    # before it can build the IVF index internals.  When the
                    # collection has insufficient data, creation fails with
                    # ERR 1555 and the index is left in an "unusable" state.
                    # It will NOT retrain automatically — re-invoke
                    # build_indices_and_constraints() after inserting enough
                    # documents to recover.
                    logger.info(
                        'ArangoDB: vector index on %s.%s deferred — not enough '
                        'training data (ERR 1555). Re-run build_indices_and_'
                        'constraints() after inserting >= nLists*39 documents.',
                        coll_name,
                        field,
                    )
                else:
                    raise

    # ------------------------------------------------------------------
    # delete_all_indexes
    # ------------------------------------------------------------------

    async def delete_all_indexes(
        self,
        executor: QueryExecutor,
    ) -> None:
        """Drop all non-primary indexes from every collection and all ArangoSearch views.

        The named graph and the collections themselves are left intact.
        """
        db = await self._get_db()

        for coll_name in ALL_COLLECTIONS:
            if not await db.has_collection(coll_name):
                continue
            coll = db.collection(coll_name)
            indexes = await coll.indexes() or []
            for idx in indexes:
                if idx.type == 'primary':
                    continue
                try:
                    await coll.delete_index(idx.id, ignore_missing=True)
                    logger.debug(
                        'ArangoDB: deleted index %r (type=%s) from %r',
                        idx.id,
                        idx.type,
                        coll_name,
                    )
                except Exception:
                    logger.warning(
                        'ArangoDB: failed to delete index %r from %r',
                        idx.id,
                        coll_name,
                        exc_info=True,
                    )

        for view_name in _ARANGOSEARCH_VIEWS:
            await db.delete_view(view_name, ignore_missing=True)
            logger.debug('ArangoDB: deleted ArangoSearch view %r', view_name)

    # ------------------------------------------------------------------
    # Remaining GraphMaintenanceOperations methods
    # ------------------------------------------------------------------

    async def clear_data(
        self,
        executor: QueryExecutor,
        group_ids: list[str] | None = None,
    ) -> None:
        """Delete graph data, optionally scoped to specific group IDs.

        If *group_ids* is ``None``, all documents in every collection are
        removed (TRUNCATE).  Otherwise only documents whose ``group_id`` is in
        the provided list are deleted from vertex and edge collections.
        """
        db = await self._get_db()

        if group_ids is None:
            # Full wipe — truncate every collection in one shot.
            for coll_name in ALL_COLLECTIONS:
                if await db.has_collection(coll_name):
                    coll = db.collection(coll_name)
                    await coll.truncate()
                    logger.debug('ArangoDB: truncated collection %r', coll_name)
        else:
            # Scoped delete: remove edges first, then vertex documents.
            # All edge collections carry a group_id field.
            for edge_coll in ALL_EDGE_COLLECTIONS:
                await executor.execute_query(
                    f'FOR e IN {edge_coll} FILTER e.group_id IN @group_ids REMOVE e IN {edge_coll}',
                    group_ids=group_ids,
                )
            # Vertex collections (Saga nodes don't carry group_id-linked edges
            # in the same way, but their documents are still scoped).
            for vertex_coll in ALL_VERTEX_COLLECTIONS:
                await executor.execute_query(
                    f'FOR n IN {vertex_coll} FILTER n.group_id IN @group_ids REMOVE n IN {vertex_coll}',
                    group_ids=group_ids,
                )

    async def get_community_clusters(
        self,
        executor: QueryExecutor,
        group_ids: list[str] | None = None,
    ) -> list[Any]:
        """Compute entity community clusters via label propagation.

        For each group ID, builds a neighbor-adjacency projection over
        ``RELATES_TO`` edges, runs :func:`label_propagation`, and returns the
        resulting clusters as lists of :class:`EntityNode` objects.

        Returns:
            A ``list[list[EntityNode]]`` where each inner list is one cluster.
        """
        community_clusters: list[list[EntityNode]] = []

        if group_ids is None:
            # Discover all distinct group IDs from the Entity collection.
            records, _, _ = await executor.execute_query(
                f"""
                FOR n IN {ENTITY_COLLECTION}
                  FILTER n.group_id != null
                  COLLECT g = n.group_id
                  RETURN g
                """,
                routing_='r',
            )
            group_ids = [r for r in records]

        resolved_group_ids: list[str] = group_ids or []
        for group_id in resolved_group_ids:
            projection: dict[str, list[Neighbor]] = {}

            # Fetch all Entity nodes for this group.
            node_records, _, _ = await executor.execute_query(
                f"""
                FOR n IN {ENTITY_COLLECTION}
                  FILTER n.group_id IN @group_ids
                  RETURN {{
                    uuid:       n.uuid,
                    name:       n.name,
                    group_id:   n.group_id,
                    created_at: n.created_at,
                    summary:    n.summary,
                    labels:     n.labels,
                    attributes: UNSET(n, "_id", "_key", "_rev")
                  }}
                """,
                group_ids=[group_id],
                routing_='r',
            )
            nodes = [entity_node_from_record(r) for r in node_records]

            # For each node, fetch neighbor UUIDs and edge counts within
            # the same group.  A single AQL query returns the entire
            # adjacency list for the group to avoid N+1 queries.
            adjacency_records, _, _ = await executor.execute_query(
                f"""
                FOR e IN {RELATES_TO_COLLECTION}
                  FILTER e.group_id IN @group_ids
                  COLLECT src = e.source_node_uuid, dst = e.target_node_uuid
                    WITH COUNT INTO cnt
                  RETURN {{ src: src, dst: dst, count: cnt }}
                """,
                group_ids=[group_id],
                routing_='r',
            )

            # Build bidirectional adjacency projection.
            node_uuids: set[str] = {n.uuid for n in nodes}
            for rec in adjacency_records:
                src, dst, cnt = rec['src'], rec['dst'], rec['count']
                if src in node_uuids:
                    projection.setdefault(src, []).append(Neighbor(node_uuid=dst, edge_count=cnt))
                if dst in node_uuids:
                    projection.setdefault(dst, []).append(Neighbor(node_uuid=src, edge_count=cnt))

            # Ensure every node appears in the projection even if isolated.
            for node in nodes:
                projection.setdefault(node.uuid, [])

            cluster_uuids = label_propagation(projection)

            # Fetch full node objects for each cluster.
            for cluster in cluster_uuids:
                if not cluster:
                    continue
                cluster_records, _, _ = await executor.execute_query(
                    f"""
                    FOR n IN {ENTITY_COLLECTION}
                      FILTER n.uuid IN @uuids
                      RETURN {{
                        uuid:       n.uuid,
                        name:       n.name,
                        group_id:   n.group_id,
                        created_at: n.created_at,
                        summary:    n.summary,
                        labels:     n.labels,
                        attributes: UNSET(n, "_id", "_key", "_rev")
                      }}
                    """,
                    uuids=cluster,
                    routing_='r',
                )
                community_clusters.append([entity_node_from_record(r) for r in cluster_records])

        return community_clusters

    async def remove_communities(
        self,
        executor: QueryExecutor,
    ) -> None:
        """Delete all Community nodes and their HAS_MEMBER edges."""
        await executor.execute_query(
            f'FOR e IN {HAS_MEMBER_COLLECTION} REMOVE e IN {HAS_MEMBER_COLLECTION}'
        )
        await executor.execute_query(
            f'FOR c IN {COMMUNITY_COLLECTION} REMOVE c IN {COMMUNITY_COLLECTION}'
        )

    async def determine_entity_community(
        self,
        executor: QueryExecutor,
        entity: EntityNode,
    ) -> None:
        """Check whether *entity* already belongs to a community.

        This method mirrors the Neo4j/FalkorDB behaviour: it runs the
        membership check queries but returns ``None``.  The higher-level
        ``community_operations.determine_entity_community`` function uses the
        legacy ``graph_operations_interface`` path for the full
        ``(CommunityNode | None, bool)`` return value.
        """
        # Check existing membership.
        records, _, _ = await executor.execute_query(
            f"""
            FOR e IN {HAS_MEMBER_COLLECTION}
              FILTER e._to == CONCAT('{ENTITY_COLLECTION}/', @entity_uuid)
              FOR c IN {COMMUNITY_COLLECTION}
                FILTER c._key == SPLIT(e._from, '/')[1]
                RETURN {{
                  uuid:           c.uuid,
                  name:           c.name,
                  group_id:       c.group_id,
                  created_at:     c.created_at,
                  name_embedding: c.name_embedding,
                  summary:        c.summary
                }}
            """,
            entity_uuid=entity.uuid,
        )
        if records:
            return

        # If the node has no community, find communities of its neighbors.
        await executor.execute_query(
            f"""
            FOR rel IN {RELATES_TO_COLLECTION}
              FILTER rel.source_node_uuid == @entity_uuid
                  OR rel.target_node_uuid == @entity_uuid
              LET neighbor_uuid = rel.source_node_uuid == @entity_uuid
                  ? rel.target_node_uuid : rel.source_node_uuid
              FOR mem IN {HAS_MEMBER_COLLECTION}
                FILTER mem._to == CONCAT('{ENTITY_COLLECTION}/', neighbor_uuid)
                FOR c IN {COMMUNITY_COLLECTION}
                  FILTER c._key == SPLIT(mem._from, '/')[1]
                  RETURN DISTINCT {{
                    uuid:           c.uuid,
                    name:           c.name,
                    group_id:       c.group_id,
                    created_at:     c.created_at,
                    name_embedding: c.name_embedding,
                    summary:        c.summary
                  }}
            """,
            entity_uuid=entity.uuid,
        )

    async def get_mentioned_nodes(
        self,
        executor: QueryExecutor,
        episodes: list[EpisodicNode],
    ) -> list[EntityNode]:
        """Return all Entity nodes mentioned by the given episodes.

        Traverses ``MENTIONS`` edges outbound from each episode's document ID
        and returns distinct :class:`EntityNode` objects.
        """
        episode_uuids = [ep.uuid for ep in episodes]
        if not episode_uuids:
            return []

        records, _, _ = await executor.execute_query(
            f"""
            FOR m IN {MENTIONS_COLLECTION}
              FILTER m.source_node_uuid IN @uuids
              FOR n IN {ENTITY_COLLECTION}
                FILTER n._id == m._to
                RETURN DISTINCT {{
                  uuid:       n.uuid,
                  name:       n.name,
                  group_id:   n.group_id,
                  created_at: n.created_at,
                  summary:    n.summary,
                  labels:     n.labels,
                  attributes: UNSET(n, "_id", "_key", "_rev")
                }}
            """,
            uuids=episode_uuids,
            routing_='r',
        )
        return [entity_node_from_record(r) for r in records]

    async def get_communities_by_nodes(
        self,
        executor: QueryExecutor,
        nodes: list[EntityNode],
    ) -> list[CommunityNode]:
        """Return all Community nodes that contain any of the given entities.

        Traverses ``HAS_MEMBER`` edges inbound to the entity documents and
        returns distinct :class:`CommunityNode` objects.
        """
        node_uuids = [node.uuid for node in nodes]
        if not node_uuids:
            return []

        records, _, _ = await executor.execute_query(
            f"""
            FOR mem IN {HAS_MEMBER_COLLECTION}
              FILTER mem._to IN (FOR uuid IN @uuids RETURN CONCAT('{ENTITY_COLLECTION}/', uuid))
              FOR c IN {COMMUNITY_COLLECTION}
                FILTER c._id == mem._from
                RETURN DISTINCT {{
                  uuid:           c.uuid,
                  name:           c.name,
                  group_id:       c.group_id,
                  created_at:     c.created_at,
                  name_embedding: c.name_embedding,
                  summary:        c.summary
                }}
            """,
            uuids=node_uuids,
            routing_='r',
        )
        return [community_node_from_record(r) for r in records]

    async def count_entity_mentions(
        self,
        executor: QueryExecutor,
        entity_uuid: str,
    ) -> int:
        """Return the number of Episodic nodes that mention the given entity."""
        records, _, _ = await executor.execute_query(
            f"""
            RETURN LENGTH(
                FOR m IN {MENTIONS_COLLECTION}
                  FILTER m._to == CONCAT('{ENTITY_COLLECTION}/', @uuid)
                  RETURN 1
            )
            """,
            uuid=entity_uuid,
            routing_='r',
        )
        return int(records[0]) if records else 0

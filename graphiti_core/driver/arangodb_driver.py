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
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from arangoasync import ArangoClient
    from arangoasync.auth import Auth
    from arangoasync.database import StandardDatabase, TransactionDatabase
else:
    try:
        from arangoasync import ArangoClient
        from arangoasync.auth import Auth
        from arangoasync.database import StandardDatabase, TransactionDatabase
    except ImportError:
        raise ImportError(
            'python-arango-async is required for ArangoDBDriver. '
            'Install it with: pip install graphiti-core[arangodb]'
        ) from None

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
from graphiti_core.driver.arangodb.operations.community_edge_ops import (
    ArangoDBCommunityEdgeOperations,
)
from graphiti_core.driver.arangodb.operations.community_node_ops import (
    ArangoDBCommunityNodeOperations,
)
from graphiti_core.driver.arangodb.operations.entity_edge_ops import ArangoDBEntityEdgeOperations
from graphiti_core.driver.arangodb.operations.entity_node_ops import ArangoDBEntityNodeOperations
from graphiti_core.driver.arangodb.operations.episode_node_ops import (
    ArangoDBEpisodeNodeOperations,
)
from graphiti_core.driver.arangodb.operations.episodic_edge_ops import (
    ArangoDBEpisodicEdgeOperations,
)
from graphiti_core.driver.arangodb.operations.graph_ops import ArangoDBGraphMaintenanceOperations
from graphiti_core.driver.arangodb.operations.has_episode_edge_ops import (
    ArangoDBHasEpisodeEdgeOperations,
)
from graphiti_core.driver.arangodb.operations.next_episode_edge_ops import (
    ArangoDBNextEpisodeEdgeOperations,
)
from graphiti_core.driver.arangodb.operations.saga_node_ops import ArangoDBSagaNodeOperations
from graphiti_core.driver.arangodb.operations.search_ops import ArangoDBSearchOperations
from graphiti_core.driver.driver import GraphDriver, GraphDriverSession, GraphProvider
from graphiti_core.driver.operations.community_edge_ops import CommunityEdgeOperations
from graphiti_core.driver.operations.community_node_ops import CommunityNodeOperations
from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
from graphiti_core.driver.operations.entity_node_ops import EntityNodeOperations
from graphiti_core.driver.operations.episode_node_ops import EpisodeNodeOperations
from graphiti_core.driver.operations.episodic_edge_ops import EpisodicEdgeOperations
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.operations.has_episode_edge_ops import HasEpisodeEdgeOperations
from graphiti_core.driver.operations.next_episode_edge_ops import NextEpisodeEdgeOperations
from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.driver.query_executor import Transaction

logger = logging.getLogger(__name__)

# Re-export the collection constants so existing code that imports them from
# this module keeps working without breaking changes.
__all__ = [
    'ALL_COLLECTIONS',
    'ALL_EDGE_COLLECTIONS',
    'ALL_VERTEX_COLLECTIONS',
    'ARANGO_GRAPH_NAME',
    'COMMUNITY_COLLECTION',
    'ENTITY_COLLECTION',
    'EPISODIC_COLLECTION',
    'HAS_EPISODE_COLLECTION',
    'HAS_MEMBER_COLLECTION',
    'MENTIONS_COLLECTION',
    'NEXT_EPISODE_COLLECTION',
    'RELATES_TO_COLLECTION',
    'SAGA_COLLECTION',
    'ArangoDBDriver',
    'ArangoDBDriverSession',
    'to_arango_id',
    'from_arango_id',
]


# ---------------------------------------------------------------------------
# Helper functions for ArangoDB document ID translation
# ---------------------------------------------------------------------------


def to_arango_id(collection: str, uuid: str) -> str:
    """Build an ArangoDB document ID string.

    Args:
        collection: The collection name (e.g. "Entity").
        uuid: The document UUID / key.

    Returns:
        A string of the form ``"Collection/uuid"``.
    """
    return f'{collection}/{uuid}'


def from_arango_id(arango_id: str) -> tuple[str, str]:
    """Split an ArangoDB document ID into its collection and key parts.

    Args:
        arango_id: A string of the form ``"Collection/uuid"``.

    Returns:
        A ``(collection, uuid)`` tuple.

    Raises:
        ValueError: If *arango_id* does not contain a ``/`` separator.
    """
    parts = arango_id.split('/', 1)
    if len(parts) != 2:
        raise ValueError(f'Invalid ArangoDB document ID: {arango_id!r}')
    return parts[0], parts[1]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def _extract_bind_vars(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return a bind-variable dict from execute_query kwargs.

    ArangoDB uses named bind variables (``@param_name``).  The driver's
    ``execute_query`` receives arbitrary kwargs, some of which are control
    parameters used by the Neo4j driver (e.g. ``routing_='r'``,
    ``database_=...``).  Any kwarg whose name ends with a trailing underscore
    is treated as a control parameter and stripped; the rest are forwarded as
    AQL bind variables.
    """
    return {k: v for k, v in kwargs.items() if not k.endswith('_')}


async def _cursor_to_list(cursor: Any) -> list[dict[str, Any]]:
    """Drain an async ArangoDB cursor into a plain list of dicts."""
    records: list[dict[str, Any]] = []
    async with cursor:
        async for doc in cursor:
            records.append(doc)
    return records


# ---------------------------------------------------------------------------
# Transaction wrapper
# ---------------------------------------------------------------------------


class _ArangoDBTransaction(Transaction):
    """Wraps a ``TransactionDatabase`` for the ``Transaction`` ABC.

    ArangoDB stream transactions must declare their collections upfront.
    Queries within a transaction are executed via the transaction-scoped AQL
    engine, which internally carries the transaction ID on every request.
    """

    def __init__(self, tx_db: 'TransactionDatabase') -> None:
        self._tx_db = tx_db

    async def run(self, query: str, **kwargs: Any) -> Any:
        bind_vars = _extract_bind_vars(kwargs)
        cursor = await self._tx_db.aql.execute(query, bind_vars=bind_vars or None)
        return await _cursor_to_list(cursor)

    async def get_collection(self, name: str) -> Any:
        """Return a collection handle that participates in this transaction."""
        return self._tx_db.collection(name)


# ---------------------------------------------------------------------------
# Session wrapper
# ---------------------------------------------------------------------------


class ArangoDBDriverSession(GraphDriverSession):
    """Session wrapper that delegates to a ``StandardDatabase`` handle.

    ArangoDB does not have a stateful session concept comparable to Neo4j's.
    This class satisfies the ``GraphDriverSession`` ABC by delegating AQL
    execution directly to the database object.
    """

    provider = GraphProvider.ARANGODB

    def __init__(self, db: 'StandardDatabase') -> None:
        self._db = db

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # No per-session connection to close for ArangoDB
        pass

    async def close(self) -> None:
        pass

    async def execute_write(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        """Call *func* with this session as the first argument."""
        return await func(self, *args, **kwargs)

    async def run(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        bind_vars = _extract_bind_vars(kwargs)
        cursor = await self._db.aql.execute(query, bind_vars=bind_vars or None)
        return await _cursor_to_list(cursor)


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


class ArangoDBDriver(GraphDriver):
    """ArangoDB graph driver for Graphiti.

    Implements the full ``GraphDriver`` ABC using AQL instead of Cypher.
    All operation classes are wired in :meth:`__init__`.

    Args:
        url: ArangoDB server URL (default ``http://localhost:8529``).
        username: Database username (default ``root``).
        password: Database password (default empty string).
        database: Target database name (default ``graphiti``).
            The database is created automatically if it does not exist.
    """

    provider = GraphProvider.ARANGODB

    def __init__(
        self,
        url: str = 'http://localhost:8529',
        username: str = 'root',
        password: str = '',
        database: str = 'graphiti',
    ) -> None:
        super().__init__()

        self._url = url
        self._username = username
        self._password = password
        self._database = database

        # ArangoClient requires a running event loop (for aiohttp TCPConnector)
        # so it is created lazily inside _get_db() on the first async call.
        self._client: ArangoClient | None = None
        self._db: StandardDatabase | None = None
        # Lock that serialises concurrent _get_db() calls so that only one
        # coroutine initialises the connection and creates the database.
        self._db_init_lock = asyncio.Lock()
        # Lock that serialises concurrent build_indices_and_constraints() calls.
        # The background task launched below and any explicit caller (e.g. a
        # test fixture) must not interleave their multi-step index setup.
        self._schema_setup_lock = asyncio.Lock()

        # ----------------------------------------------------------------
        # Graph-maintenance operations
        # ----------------------------------------------------------------
        self._graph_ops_instance = ArangoDBGraphMaintenanceOperations(self._get_db)

        # Wire up graph_operations_interface so that shared utilities such as
        # graphiti_core.utils.maintenance.graph_data_operations.clear_data can
        # dispatch to the AQL-based implementation instead of falling back to
        # the Cypher-based Neo4j code path.
        #
        # cast: ArangoDBGraphMaintenanceOperations extends GraphMaintenanceOperations
        # (ABC), not GraphOperationsInterface (Pydantic BaseModel), but the two
        # interfaces are duck-type-compatible for the methods actually dispatched
        # through graph_operations_interface at runtime (clear_data, etc.).
        from graphiti_core.driver.graph_operations.graph_operations import (  # noqa: PLC0415
            GraphOperationsInterface,
        )

        self.graph_operations_interface = cast(GraphOperationsInterface, self._graph_ops_instance)

        # ----------------------------------------------------------------
        # Node operation instances
        # ----------------------------------------------------------------
        self._entity_node_ops_instance = ArangoDBEntityNodeOperations()
        self._episode_node_ops_instance = ArangoDBEpisodeNodeOperations()
        self._community_node_ops_instance = ArangoDBCommunityNodeOperations()
        self._saga_node_ops_instance = ArangoDBSagaNodeOperations()

        # ----------------------------------------------------------------
        # Edge operation instances
        # ----------------------------------------------------------------
        self._entity_edge_ops_instance = ArangoDBEntityEdgeOperations()
        self._episodic_edge_ops_instance = ArangoDBEpisodicEdgeOperations()
        self._community_edge_ops_instance = ArangoDBCommunityEdgeOperations()
        self._has_episode_edge_ops_instance = ArangoDBHasEpisodeEdgeOperations()
        self._next_episode_edge_ops_instance = ArangoDBNextEpisodeEdgeOperations()

        # ----------------------------------------------------------------
        # Search operation instances
        # ----------------------------------------------------------------
        self._search_ops_instance = ArangoDBSearchOperations()

        # Schedule index/schema setup as a background task (same pattern as
        # Neo4jDriver and FalkorDriver).
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.build_indices_and_constraints())
        except RuntimeError:
            # No running event loop (e.g. during import-time testing)
            pass

    # ------------------------------------------------------------------
    # Internal: lazy database connection
    # ------------------------------------------------------------------

    async def _get_db(self) -> 'StandardDatabase':
        """Return (and lazily initialise) the connected ``StandardDatabase``.

        On the first call, creates the ``ArangoClient`` (requires a running
        event loop), connects to the ``_system`` database, creates the target
        database if it does not already exist, then returns a handle to the
        target database.  Subsequent calls return the cached handle.

        A per-instance asyncio.Lock prevents the TOCTOU race that arises when
        the background task (scheduled in ``__init__``) and an explicit
        ``await build_indices_and_constraints()`` call both enter this method
        concurrently before ``self._db`` is set.
        """
        # Fast path — already connected.
        if self._db is not None:
            return self._db

        async with self._db_init_lock:
            # Re-check inside the lock: another coroutine may have finished
            # the initialisation while we were waiting.
            if self._db is not None:
                return self._db

            # Create the client here — inside an async context — so that
            # aiohttp's TCPConnector can find the running event loop.
            if self._client is None:
                self._client = ArangoClient(hosts=self._url)

            auth = Auth(username=self._username, password=self._password)

            # Connect to _system to check/create the target database.
            sys_db: StandardDatabase = await self._client.db('_system', auth=auth)
            if not await sys_db.has_database(self._database):
                logger.info(f'ArangoDB: creating database {self._database!r}')
                try:
                    await sys_db.create_database(self._database)
                except Exception as exc:
                    # Tolerate a 409/duplicate error in case a concurrent
                    # process created the database between our check and the
                    # create call.
                    err_str = str(exc).lower()
                    if any(tok in err_str for tok in ('duplicate', '1207', '409')):
                        logger.debug(
                            'ArangoDB: database %r already exists (tolerated race)',
                            self._database,
                        )
                    else:
                        raise

            self._db = await self._client.db(self._database, auth=auth)
            logger.debug(f'ArangoDB: connected to database {self._database!r}')
            return self._db

    # ------------------------------------------------------------------
    # QueryExecutor implementation
    # ------------------------------------------------------------------

    async def get_collection(self, name: str) -> Any:  # type: ignore[override]
        """Return a ``StandardCollection`` handle for *name*.

        Awaits :meth:`_get_db` on the first call so that the connection is
        guaranteed to be established before the caller uses the collection.
        """
        db = await self._get_db()
        return db.collection(name)

    async def execute_query(  # type: ignore[override]
        self, aql_query: str, **kwargs: Any
    ) -> tuple[list[dict[str, Any]], None, None]:
        """Execute an AQL query and return results in graphiti's standard format.

        Control kwargs that end with a trailing underscore (e.g. ``routing_``,
        ``database_``) are stripped before the query is executed; the rest are
        forwarded to ArangoDB as bind variables.

        Returns:
            A ``(records, None, None)`` tuple so existing operation
            implementations can unpack it as ``records, _, _``.
        """
        db = await self._get_db()
        bind_vars = _extract_bind_vars(kwargs)

        try:
            cursor = await db.aql.execute(aql_query, bind_vars=bind_vars or None)
        except Exception:
            logger.exception('Error executing AQL query:\n%s\nbind_vars: %s', aql_query, bind_vars)
            raise

        records = await _cursor_to_list(cursor)
        return records, None, None

    # ------------------------------------------------------------------
    # Session
    # ------------------------------------------------------------------

    def session(self, database: str | None = None) -> ArangoDBDriverSession:  # type: ignore[override]
        """Return an ``ArangoDBDriverSession`` for the given database.

        Note: Because connecting to the database is async, the session wraps
        ``self._db`` if already initialised, otherwise it wraps an unconnected
        placeholder.  Callers that need a guaranteed connection should
        ``await`` :meth:`_get_db` first.
        """
        if self._db is not None:
            return ArangoDBDriverSession(self._db)
        raise RuntimeError(
            'ArangoDBDriver.session() called before the database connection was '
            'established.  Await _get_db() or wait for build_indices_and_constraints().'
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:  # type: ignore[override]
        """Close the underlying ArangoDB HTTP client."""
        if self._client is not None:
            await self._client.close()

    def delete_all_indexes(self) -> Any:  # type: ignore[override]
        """Drop all non-primary indexes and ArangoSearch views.

        Delegates to ``ArangoDBGraphMaintenanceOperations.delete_all_indexes``.
        """
        return self._graph_ops_instance.delete_all_indexes(self)

    # ------------------------------------------------------------------
    # Schema / index setup
    # ------------------------------------------------------------------

    async def build_indices_and_constraints(self, delete_existing: bool = False) -> None:
        """Set up the ArangoDB schema: collections, named graph, indexes, views.

        Delegates to
        ``ArangoDBGraphMaintenanceOperations.build_indices_and_constraints``.

        A per-instance lock prevents two concurrent callers (e.g. the
        background task created in ``__init__`` and an explicit fixture call)
        from interleaving their multi-step vector-index drop/recreate logic.
        """
        async with self._schema_setup_lock:
            await self._graph_ops_instance.build_indices_and_constraints(self, delete_existing)

    # ------------------------------------------------------------------
    # Transaction context manager
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Transaction]:  # type: ignore[override]
        """ArangoDB stream transaction with commit/abort semantics.

        All graphiti collections are declared as *write* collections so that
        any combination of node/edge writes can occur inside a single
        transaction without triggering a "collection not declared" error.
        """
        db = await self._get_db()
        tx_db: TransactionDatabase = await db.begin_transaction(
            write=ALL_COLLECTIONS,
            allow_implicit=False,
        )
        try:
            yield _ArangoDBTransaction(tx_db)
            await tx_db.commit_transaction()
        except BaseException:
            await tx_db.abort_transaction()
            raise

    # ------------------------------------------------------------------
    # Fulltext query builder
    # ------------------------------------------------------------------

    def build_fulltext_query(
        self,
        query: str,
        group_ids: list[str] | None = None,
        max_query_length: int = 128,
    ) -> str:
        """Build an ArangoSearch-compatible SEARCH clause body.

        The returned string is intended to be embedded inside an AQL
        ``SEARCH … OPTIONS {collections: […]}`` block. 

        Args:
            query: Free-text search string.
            group_ids: Optional list of group IDs to restrict results to.
            max_query_length: Maximum character length of the search string
                (truncates *query* if needed).

        Returns:
            An AQL SEARCH expression fragment (string).
        """
        parts: list[str] = [
            'ANALYZER(PHRASE(doc.name, @_ft_query) OR TOKENS(@_ft_query, "text_en") ANY IN doc.name, "text_en")'
        ]
        if group_ids:
            parts.append('doc.group_id IN @_ft_group_ids')
        return ' AND '.join(parts)

    # ------------------------------------------------------------------
    # Operation properties
    # ------------------------------------------------------------------

    @property
    def entity_node_ops(self) -> EntityNodeOperations:
        return self._entity_node_ops_instance

    @property
    def episode_node_ops(self) -> EpisodeNodeOperations:
        return self._episode_node_ops_instance

    @property
    def community_node_ops(self) -> CommunityNodeOperations:
        return self._community_node_ops_instance

    @property
    def saga_node_ops(self) -> SagaNodeOperations:
        return self._saga_node_ops_instance

    @property
    def entity_edge_ops(self) -> EntityEdgeOperations:
        return self._entity_edge_ops_instance

    @property
    def episodic_edge_ops(self) -> EpisodicEdgeOperations:
        return self._episodic_edge_ops_instance

    @property
    def community_edge_ops(self) -> CommunityEdgeOperations:
        return self._community_edge_ops_instance

    @property
    def has_episode_edge_ops(self) -> HasEpisodeEdgeOperations:
        return self._has_episode_edge_ops_instance

    @property
    def next_episode_edge_ops(self) -> NextEpisodeEdgeOperations:
        return self._next_episode_edge_ops_instance

    @property
    def search_ops(self) -> SearchOperations | None:
        return self._search_ops_instance

    @property
    def graph_ops(self) -> GraphMaintenanceOperations:
        return self._graph_ops_instance

"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Unit tests for the ArangoDB driver helper functions and operations.

These tests are pure (no live ArangoDB instance required) and cover:
- ``to_arango_id`` / ``from_arango_id`` round-trip correctness.
- ``ArangoDBDriver.build_fulltext_query`` output for various inputs.
- ``ArangoDBSearchOperations.build_fulltext_query`` output.
- ``aql_node_search_filter_query_constructor`` for each filter dimension.
- ``aql_edge_search_filter_query_constructor`` for each filter dimension.
- ``ArangoDBDriver`` initialization with a mocked ``python-arango-async`` client.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

try:
    from graphiti_core.driver.arangodb.operations.search_ops import (
        ArangoDBSearchOperations,
        aql_edge_search_filter_query_constructor,
        aql_node_search_filter_query_constructor,
    )
    from graphiti_core.driver.arangodb_driver import (
        ArangoDBDriver,
        ArangoDBDriverSession,
        from_arango_id,
        to_arango_id,
    )
    from graphiti_core.driver.driver import GraphProvider

    HAS_ARANGODB = True
except ImportError:
    HAS_ARANGODB = False


# ---------------------------------------------------------------------------
# to_arango_id / from_arango_id tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ARANGODB, reason='python-arango-async not installed')
class TestArangoIdHelpers:
    """Tests for the ArangoDB document ID helper functions."""

    def test_to_arango_id_basic(self):
        result = to_arango_id('Entity', 'abc-123')
        assert result == 'Entity/abc-123'

    def test_to_arango_id_uuid(self):
        uuid = '550e8400-e29b-41d4-a716-446655440000'
        result = to_arango_id('RELATES_TO', uuid)
        assert result == f'RELATES_TO/{uuid}'

    def test_to_arango_id_empty_uuid(self):
        result = to_arango_id('Community', '')
        assert result == 'Community/'

    def test_from_arango_id_basic(self):
        collection, uuid = from_arango_id('Entity/abc-123')
        assert collection == 'Entity'
        assert uuid == 'abc-123'

    def test_from_arango_id_uuid(self):
        full_uuid = '550e8400-e29b-41d4-a716-446655440000'
        collection, uuid = from_arango_id(f'RELATES_TO/{full_uuid}')
        assert collection == 'RELATES_TO'
        assert uuid == full_uuid

    def test_from_arango_id_extra_slashes(self):
        """Only the first slash should be used as the separator."""
        collection, uuid = from_arango_id('Entity/some/nested/key')
        assert collection == 'Entity'
        assert uuid == 'some/nested/key'

    def test_from_arango_id_invalid_raises(self):
        with pytest.raises(ValueError, match='Invalid ArangoDB document ID'):
            from_arango_id('no-slash-here')

    def test_round_trip(self):
        """to_arango_id and from_arango_id must be inverse operations."""
        collection = 'Community'
        uuid = 'deadbeef-dead-beef-dead-beefdeadbeef'
        arango_id = to_arango_id(collection, uuid)
        recovered_collection, recovered_uuid = from_arango_id(arango_id)
        assert recovered_collection == collection
        assert recovered_uuid == uuid

    def test_round_trip_all_collections(self):
        from graphiti_core.driver.arangodb import ALL_COLLECTIONS

        uuid = 'test-uuid-1234'
        for collection in ALL_COLLECTIONS:
            arango_id = to_arango_id(collection, uuid)
            c, u = from_arango_id(arango_id)
            assert c == collection
            assert u == uuid


# ---------------------------------------------------------------------------
# ArangoDBDriver.build_fulltext_query tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ARANGODB, reason='python-arango-async not installed')
class TestDriverBuildFulltextQuery:
    """Tests for ``ArangoDBDriver.build_fulltext_query`` (SEARCH fragment builder)."""

    def _make_driver(self):
        """Create an ArangoDBDriver with all async side-effects patched out."""
        with (
            patch('graphiti_core.driver.arangodb_driver.ArangoClient'),
            patch.object(ArangoDBDriver, 'build_indices_and_constraints', new=AsyncMock()),
        ):
            driver = ArangoDBDriver.__new__(ArangoDBDriver)
            # Bypass __init__ side effects; set only the fields we need.
            driver._url = 'http://localhost:8529'
            driver._username = 'root'
            driver._password = ''
            driver._database = 'graphiti'
            driver._client = None
            driver._db = None
            return driver

    def test_no_group_ids_returns_search_fragment(self):
        driver = self._make_driver()
        result = driver.build_fulltext_query('hello world')
        # Should produce an ANALYZER/PHRASE fragment but NO group_ids clause
        assert 'PHRASE' in result or 'TOKENS' in result
        assert 'group_ids' not in result

    def test_with_group_ids_includes_group_filter(self):
        driver = self._make_driver()
        result = driver.build_fulltext_query('hello', group_ids=['g1', 'g2'])
        assert 'group_ids' in result or 'group_id' in result

    def test_empty_query_still_returns_string(self):
        driver = self._make_driver()
        # An empty/whitespace query should return some string (possibly empty fragment)
        result = driver.build_fulltext_query('  ')
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# ArangoDBSearchOperations.build_fulltext_query tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ARANGODB, reason='python-arango-async not installed')
class TestSearchOpsBuildFulltextQuery:
    """Tests for ``ArangoDBSearchOperations.build_fulltext_query``."""

    def setup_method(self):
        self.ops = ArangoDBSearchOperations()

    def test_valid_query_returned(self):
        result = self.ops.build_fulltext_query('hello world')
        assert result == 'hello world'

    def test_leading_trailing_whitespace_stripped(self):
        result = self.ops.build_fulltext_query('  hello  ')
        assert result == 'hello'

    def test_empty_query_returns_empty_string(self):
        result = self.ops.build_fulltext_query('')
        assert result == ''

    def test_whitespace_only_returns_empty_string(self):
        result = self.ops.build_fulltext_query('   ')
        assert result == ''

    def test_very_long_query_returns_empty_string(self):
        # A query with more tokens than max_query_length should be rejected.
        long_query = ' '.join(['word'] * 200)
        result = self.ops.build_fulltext_query(long_query, max_query_length=128)
        assert result == ''

    def test_group_ids_accepted(self):
        result = self.ops.build_fulltext_query('test', group_ids=['g1'])
        assert result == 'test'

    def test_none_group_ids_accepted(self):
        result = self.ops.build_fulltext_query('test', group_ids=None)
        assert result == 'test'


# ---------------------------------------------------------------------------
# aql_node_search_filter_query_constructor tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ARANGODB, reason='python-arango-async not installed')
class TestAqlNodeSearchFilterQueryConstructor:
    """Tests for ``aql_node_search_filter_query_constructor``."""

    def _make_filters(self, **kwargs):
        from graphiti_core.search.search_filters import SearchFilters

        return SearchFilters(**kwargs)

    def test_empty_filters_return_empty(self):
        filters = self._make_filters()
        clauses, bind_vars = aql_node_search_filter_query_constructor(filters)
        assert clauses == []
        assert bind_vars == {}

    def test_single_node_label(self):
        filters = self._make_filters(node_labels=['Person'])
        clauses, bind_vars = aql_node_search_filter_query_constructor(filters)
        assert len(clauses) == 1
        assert '@sf_node_label_0 IN n.labels' in clauses[0]
        assert bind_vars['sf_node_label_0'] == 'Person'

    def test_multiple_node_labels(self):
        filters = self._make_filters(node_labels=['Person', 'Employee'])
        clauses, bind_vars = aql_node_search_filter_query_constructor(filters)
        assert len(clauses) == 2
        assert bind_vars['sf_node_label_0'] == 'Person'
        assert bind_vars['sf_node_label_1'] == 'Employee'

    def test_none_node_labels_skipped(self):
        filters = self._make_filters(node_labels=None)
        clauses, bind_vars = aql_node_search_filter_query_constructor(filters)
        assert clauses == []
        assert bind_vars == {}


# ---------------------------------------------------------------------------
# aql_edge_search_filter_query_constructor tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ARANGODB, reason='python-arango-async not installed')
class TestAqlEdgeSearchFilterQueryConstructor:
    """Tests for ``aql_edge_search_filter_query_constructor``."""

    def _make_filters(self, **kwargs):
        from graphiti_core.search.search_filters import SearchFilters

        return SearchFilters(**kwargs)

    def test_empty_filters_return_empty(self):
        filters = self._make_filters()
        clauses, bind_vars = aql_edge_search_filter_query_constructor(filters)
        assert clauses == []
        assert bind_vars == {}

    def test_edge_types(self):
        filters = self._make_filters(edge_types=['KNOWS', 'LIKES'])
        clauses, bind_vars = aql_edge_search_filter_query_constructor(filters)
        assert any('e.name IN @sf_edge_types' in c for c in clauses)
        assert bind_vars['sf_edge_types'] == ['KNOWS', 'LIKES']

    def test_edge_uuids(self):
        uuids = ['uuid-1', 'uuid-2']
        filters = self._make_filters(edge_uuids=uuids)
        clauses, bind_vars = aql_edge_search_filter_query_constructor(filters)
        assert any('e.uuid IN @sf_edge_uuids' in c for c in clauses)
        assert bind_vars['sf_edge_uuids'] == uuids

    def test_valid_at_equals(self):
        from graphiti_core.search.search_filters import ComparisonOperator, DateFilter

        dt = datetime(2024, 1, 15, tzinfo=timezone.utc)
        filters = self._make_filters(
            valid_at=[[DateFilter(date=dt, comparison_operator=ComparisonOperator.equals)]]
        )
        clauses, bind_vars = aql_edge_search_filter_query_constructor(filters)
        # Should produce one clause referencing e.valid_at
        assert any('e.valid_at' in c for c in clauses)
        # At least one bind variable for the date
        date_bind_vars = {k: v for k, v in bind_vars.items() if 'valid_at' in k}
        assert date_bind_vars

    def test_invalid_at(self):
        from graphiti_core.search.search_filters import ComparisonOperator, DateFilter

        dt = datetime(2024, 6, 1, tzinfo=timezone.utc)
        filters = self._make_filters(
            invalid_at=[[DateFilter(date=dt, comparison_operator=ComparisonOperator.less_than)]]
        )
        clauses, bind_vars = aql_edge_search_filter_query_constructor(filters)
        assert any('e.invalid_at' in c for c in clauses)

    def test_created_at(self):
        from graphiti_core.search.search_filters import ComparisonOperator, DateFilter

        dt = datetime(2024, 3, 1, tzinfo=timezone.utc)
        filters = self._make_filters(
            created_at=[[DateFilter(date=dt, comparison_operator=ComparisonOperator.greater_than)]]
        )
        clauses, bind_vars = aql_edge_search_filter_query_constructor(filters)
        assert any('e.created_at' in c for c in clauses)

    def test_expired_at(self):
        from graphiti_core.search.search_filters import ComparisonOperator, DateFilter

        filters = self._make_filters(
            expired_at=[
                [
                    DateFilter(
                        date=None,
                        comparison_operator=ComparisonOperator.is_null,
                    )
                ]
            ]
        )
        clauses, bind_vars = aql_edge_search_filter_query_constructor(filters)
        assert any('e.expired_at' in c for c in clauses)

    def test_multiple_filters_combined(self):
        from graphiti_core.search.search_filters import ComparisonOperator, DateFilter

        dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        filters = self._make_filters(
            edge_types=['KNOWS'],
            edge_uuids=['u1'],
            valid_at=[[DateFilter(date=dt, comparison_operator=ComparisonOperator.greater_than)]],
        )
        clauses, bind_vars = aql_edge_search_filter_query_constructor(filters)
        # All three dimensions should generate clauses
        assert len(clauses) >= 3
        assert 'sf_edge_types' in bind_vars
        assert 'sf_edge_uuids' in bind_vars
        assert any('valid_at' in k for k in bind_vars)

    def test_is_not_null_produces_no_bind_var(self):
        from graphiti_core.search.search_filters import ComparisonOperator, DateFilter

        filters = self._make_filters(
            expired_at=[[DateFilter(date=None, comparison_operator=ComparisonOperator.is_not_null)]]
        )
        clauses, bind_vars = aql_edge_search_filter_query_constructor(filters)
        # IS NOT NULL should not add any date bind variable
        date_bind_vars = {k: v for k, v in bind_vars.items() if 'expired_at' in k}
        assert not date_bind_vars
        assert any('e.expired_at' in c for c in clauses)


# ---------------------------------------------------------------------------
# ArangoDBDriver initialization tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ARANGODB, reason='python-arango-async not installed')
class TestArangoDBDriverInit:
    """Tests for ``ArangoDBDriver`` initialization."""

    def _make_driver_patched(self, **kwargs):
        """
        Create an ArangoDBDriver with the heavy async/network parts patched out.

        The background task scheduling tries to get a running event loop and
        then schedule ``build_indices_and_constraints``.  We patch that out so
        plain (non-async) test methods can instantiate the driver.
        """
        with (
            patch('graphiti_core.driver.arangodb_driver.ArangoClient'),
            patch('graphiti_core.driver.arangodb_driver.asyncio') as mock_asyncio,
        ):
            # Simulate no running event loop so the background task is skipped.
            mock_asyncio.get_running_loop.side_effect = RuntimeError('no loop')
            driver = ArangoDBDriver(**kwargs)
        return driver

    def test_provider_attribute(self):
        driver = self._make_driver_patched()
        assert driver.provider == GraphProvider.ARANGODB

    def test_default_connection_params(self):
        driver = self._make_driver_patched()
        assert driver._url == 'http://localhost:8529'
        assert driver._username == 'root'
        assert driver._database == 'graphiti'

    def test_custom_connection_params(self):
        driver = self._make_driver_patched(
            url='http://myhost:8530',
            username='admin',
            password='secret',
            database='mydb',
        )
        assert driver._url == 'http://myhost:8530'
        assert driver._username == 'admin'
        assert driver._database == 'mydb'

    def test_all_operation_properties_exist(self):
        driver = self._make_driver_patched()
        assert driver.entity_node_ops is not None
        assert driver.episode_node_ops is not None
        assert driver.community_node_ops is not None
        assert driver.saga_node_ops is not None
        assert driver.entity_edge_ops is not None
        assert driver.episodic_edge_ops is not None
        assert driver.community_edge_ops is not None
        assert driver.has_episode_edge_ops is not None
        assert driver.next_episode_edge_ops is not None
        assert driver.search_ops is not None
        assert driver.graph_ops is not None

    def test_operation_types(self):
        from graphiti_core.driver.arangodb.operations import (
            ArangoDBCommunityEdgeOperations,
            ArangoDBCommunityNodeOperations,
            ArangoDBEntityEdgeOperations,
            ArangoDBEntityNodeOperations,
            ArangoDBEpisodeNodeOperations,
            ArangoDBEpisodicEdgeOperations,
            ArangoDBGraphMaintenanceOperations,
            ArangoDBHasEpisodeEdgeOperations,
            ArangoDBNextEpisodeEdgeOperations,
            ArangoDBSagaNodeOperations,
            ArangoDBSearchOperations,
        )

        driver = self._make_driver_patched()
        assert isinstance(driver.entity_node_ops, ArangoDBEntityNodeOperations)
        assert isinstance(driver.episode_node_ops, ArangoDBEpisodeNodeOperations)
        assert isinstance(driver.community_node_ops, ArangoDBCommunityNodeOperations)
        assert isinstance(driver.saga_node_ops, ArangoDBSagaNodeOperations)
        assert isinstance(driver.entity_edge_ops, ArangoDBEntityEdgeOperations)
        assert isinstance(driver.episodic_edge_ops, ArangoDBEpisodicEdgeOperations)
        assert isinstance(driver.community_edge_ops, ArangoDBCommunityEdgeOperations)
        assert isinstance(driver.has_episode_edge_ops, ArangoDBHasEpisodeEdgeOperations)
        assert isinstance(driver.next_episode_edge_ops, ArangoDBNextEpisodeEdgeOperations)
        assert isinstance(driver.search_ops, ArangoDBSearchOperations)
        assert isinstance(driver.graph_ops, ArangoDBGraphMaintenanceOperations)

    async def test_close_with_no_client(self):
        driver = self._make_driver_patched()
        driver._client = None
        # Should not raise even when there is nothing to close.
        await driver.close()

    async def test_close_with_mock_client(self):
        driver = self._make_driver_patched()
        mock_client = AsyncMock()
        driver._client = mock_client
        await driver.close()
        mock_client.close.assert_awaited_once()

    def test_session_raises_before_connection(self):
        driver = self._make_driver_patched()
        driver._db = None
        with pytest.raises(RuntimeError, match='session\\(\\) called before'):
            driver.session()

    def test_session_returns_session_when_connected(self):
        driver = self._make_driver_patched()
        mock_db = MagicMock()
        driver._db = mock_db
        session = driver.session()
        assert isinstance(session, ArangoDBDriverSession)


# ---------------------------------------------------------------------------
# ArangoDBSearchOperations filter builder wrappers (Task 6.6) tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ARANGODB, reason='python-arango-async not installed')
class TestSearchOpsFilterBuilderWrappers:
    """Tests for the ``build_node_search_filters`` / ``build_edge_search_filters`` wrappers."""

    def setup_method(self):
        self.ops = ArangoDBSearchOperations()

    def _make_filters(self, **kwargs):
        from graphiti_core.search.search_filters import SearchFilters

        return SearchFilters(**kwargs)

    def test_build_node_search_filters_returns_dict(self):
        filters = self._make_filters(node_labels=['Person'])
        result = self.ops.build_node_search_filters(filters)
        assert 'filter_clauses' in result
        assert 'bind_vars' in result

    def test_build_node_search_filters_empty(self):
        filters = self._make_filters()
        result = self.ops.build_node_search_filters(filters)
        assert result['filter_clauses'] == []
        assert result['bind_vars'] == {}

    def test_build_edge_search_filters_returns_dict(self):
        filters = self._make_filters(edge_types=['KNOWS'])
        result = self.ops.build_edge_search_filters(filters)
        assert 'filter_clauses' in result
        assert 'bind_vars' in result

    def test_build_edge_search_filters_empty(self):
        filters = self._make_filters()
        result = self.ops.build_edge_search_filters(filters)
        assert result['filter_clauses'] == []
        assert result['bind_vars'] == {}


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

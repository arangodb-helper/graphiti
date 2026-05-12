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

Integration tests for the ArangoDB driver.

These tests require a running ArangoDB 3.12+ instance.  Start one with:

    docker-compose -f docker-compose.test.yml up arangodb

All tests are marked with ``@pytest.mark.integration`` and are excluded from
the default ``make test`` / ``runtests.fish`` runs.  Execute them with:

    uv run pytest -m integration tests/test_arangodb_driver_int.py
"""

from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pytest

from graphiti_core.driver.arangodb import (
    ALL_EDGE_COLLECTIONS,
    ALL_VERTEX_COLLECTIONS,
    ARANGO_GRAPH_NAME,
)
from graphiti_core.edges import CommunityEdge, EntityEdge, EpisodicEdge, HasEpisodeEdge
from graphiti_core.nodes import (
    CommunityNode,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    SagaNode,
)
from graphiti_core.search.search_filters import SearchFilters
from tests.helpers_test import group_id, group_id_2

pytestmark = pytest.mark.integration

# ---------------------------------------------------------------------------
# Shared test constants
# ---------------------------------------------------------------------------

NOW = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

# Small embedding dimensionality used in tests.  The driver uses 1536 as the
# default for index creation; the test instance uses the same default.
EMBEDDING_DIM = 1536

# ArangoDB IVF index training threshold: nLists * 39 documents minimum.
# The vector indexes are created with nLists=10, so 10*39=390 vectors are
# needed before APPROX_NEAR_COSINE() becomes usable.  We add a small buffer.
_VECTOR_TRAINING_THRESHOLD = 400


def _rand_embedding(dim: int = EMBEDDING_DIM) -> list[float]:
    """Return a normalised random vector so cosine scores are well-defined."""
    v = np.random.randn(dim).astype(float)
    v /= np.linalg.norm(v) + 1e-9
    return v.tolist()


# ---------------------------------------------------------------------------
# Schema setup
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_build_indices_and_constraints_creates_schema(arangodb_driver):
    """build_indices_and_constraints must create all required collections,
    the named graph, ArangoSearch views, and indexes without error."""
    # A fresh call should be idempotent (already called by the fixture).
    await arangodb_driver.build_indices_and_constraints()

    db = await arangodb_driver._get_db()

    # Vertex collections
    for coll in ALL_VERTEX_COLLECTIONS:
        assert await db.has_collection(coll), f'Missing vertex collection: {coll}'

    # Edge collections
    for coll in ALL_EDGE_COLLECTIONS:
        assert await db.has_collection(coll), f'Missing edge collection: {coll}'

    # Named graph
    assert await db.has_graph(ARANGO_GRAPH_NAME), f'Missing named graph: {ARANGO_GRAPH_NAME}'

    # ArangoSearch views
    views = await db.views()
    view_names = {v.get('name', '') for v in (views or [])}
    for expected_view in [
        'episode_content',
        'node_name_and_summary',
        'community_name',
        'edge_name_and_fact',
    ]:
        assert expected_view in view_names, f'Missing ArangoSearch view: {expected_view}'


# ---------------------------------------------------------------------------
# Entity node round-trip
# ---------------------------------------------------------------------------


@pytest.fixture
def entity_node():
    return EntityNode(
        uuid=str(uuid4()),
        name='Alice Smith',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=NOW,
        name_embedding=_rand_embedding(),
        summary='Software engineer based in New York.',
        attributes={'age': 30, 'location': 'New York'},
    )


@pytest.mark.integration
async def test_entity_node_save_and_get_by_uuid(arangodb_driver, entity_node):
    await arangodb_driver.entity_node_ops.save(arangodb_driver, entity_node)
    retrieved = await arangodb_driver.entity_node_ops.get_by_uuid(arangodb_driver, entity_node.uuid)
    assert retrieved.uuid == entity_node.uuid
    assert retrieved.name == entity_node.name
    assert retrieved.group_id == entity_node.group_id
    assert retrieved.summary == entity_node.summary
    assert 'Person' in retrieved.labels


@pytest.mark.integration
async def test_entity_node_save_bulk_and_get_by_uuids(arangodb_driver):
    nodes = [
        EntityNode(
            uuid=str(uuid4()),
            name=f'Entity {i}',
            group_id=group_id,
            labels=['Entity'],
            created_at=NOW,
            name_embedding=_rand_embedding(),
            summary=f'Summary {i}',
        )
        for i in range(3)
    ]
    await arangodb_driver.entity_node_ops.save_bulk(arangodb_driver, nodes)
    uuids = [n.uuid for n in nodes]
    retrieved = await arangodb_driver.entity_node_ops.get_by_uuids(arangodb_driver, uuids)
    retrieved_uuids = {n.uuid for n in retrieved}
    assert retrieved_uuids == set(uuids)


@pytest.mark.integration
async def test_entity_node_load_embeddings(arangodb_driver, entity_node):
    # Clear the in-memory embedding so we can verify it is reloaded from the DB.
    original_embedding = entity_node.name_embedding[:]
    await arangodb_driver.entity_node_ops.save(arangodb_driver, entity_node)
    entity_node.name_embedding = None  # wipe so we can confirm the reload
    await arangodb_driver.entity_node_ops.load_embeddings(arangodb_driver, entity_node)
    assert entity_node.name_embedding is not None
    assert np.allclose(entity_node.name_embedding, original_embedding, atol=1e-5)


@pytest.mark.integration
async def test_entity_node_delete(arangodb_driver, entity_node):
    await arangodb_driver.entity_node_ops.save(arangodb_driver, entity_node)
    await arangodb_driver.entity_node_ops.delete(arangodb_driver, entity_node)
    from graphiti_core.errors import NodeNotFoundError

    with pytest.raises(NodeNotFoundError):
        await arangodb_driver.entity_node_ops.get_by_uuid(arangodb_driver, entity_node.uuid)


@pytest.mark.integration
async def test_entity_node_get_by_group_ids(arangodb_driver, entity_node):
    await arangodb_driver.entity_node_ops.save(arangodb_driver, entity_node)
    nodes = await arangodb_driver.entity_node_ops.get_by_group_ids(arangodb_driver, [group_id])
    assert any(n.uuid == entity_node.uuid for n in nodes)


# ---------------------------------------------------------------------------
# Episodic node round-trip
# ---------------------------------------------------------------------------


@pytest.fixture
def episodic_node():
    return EpisodicNode(
        uuid=str(uuid4()),
        name='Episode 1',
        group_id=group_id,
        created_at=NOW,
        valid_at=NOW,
        source=EpisodeType.text,
        source_description='Integration test episode',
        content='Alice met Bob at the conference in New York.',
        entity_edges=[],
    )


@pytest.mark.integration
async def test_episodic_node_save_and_get_by_uuid(arangodb_driver, episodic_node):
    await arangodb_driver.episode_node_ops.save(arangodb_driver, episodic_node)
    retrieved = await arangodb_driver.episode_node_ops.get_by_uuid(
        arangodb_driver, episodic_node.uuid
    )
    assert retrieved.uuid == episodic_node.uuid
    assert retrieved.name == episodic_node.name
    assert retrieved.content == episodic_node.content
    assert retrieved.source == episodic_node.source


@pytest.mark.integration
async def test_episodic_node_save_bulk_and_get_by_uuids(arangodb_driver):
    nodes = [
        EpisodicNode(
            uuid=str(uuid4()),
            name=f'Episode {i}',
            group_id=group_id,
            created_at=NOW,
            valid_at=NOW,
            source=EpisodeType.text,
            source_description='bulk test',
            content=f'Content {i}',
            entity_edges=[],
        )
        for i in range(3)
    ]
    await arangodb_driver.episode_node_ops.save_bulk(arangodb_driver, nodes)
    uuids = [n.uuid for n in nodes]
    retrieved = await arangodb_driver.episode_node_ops.get_by_uuids(arangodb_driver, uuids)
    assert {n.uuid for n in retrieved} == set(uuids)


@pytest.mark.integration
async def test_episodic_node_delete(arangodb_driver, episodic_node):
    await arangodb_driver.episode_node_ops.save(arangodb_driver, episodic_node)
    await arangodb_driver.episode_node_ops.delete(arangodb_driver, episodic_node)
    from graphiti_core.errors import NodeNotFoundError

    with pytest.raises(NodeNotFoundError):
        await arangodb_driver.episode_node_ops.get_by_uuid(arangodb_driver, episodic_node.uuid)


# ---------------------------------------------------------------------------
# Community node round-trip
# ---------------------------------------------------------------------------


@pytest.fixture
def community_node():
    return CommunityNode(
        uuid=str(uuid4()),
        name='Tech Community',
        group_id=group_id,
        created_at=NOW,
        name_embedding=_rand_embedding(),
        summary='A community of technology professionals.',
    )


@pytest.mark.integration
async def test_community_node_save_and_get_by_uuid(arangodb_driver, community_node):
    await arangodb_driver.community_node_ops.save(arangodb_driver, community_node)
    retrieved = await arangodb_driver.community_node_ops.get_by_uuid(
        arangodb_driver, community_node.uuid
    )
    assert retrieved.uuid == community_node.uuid
    assert retrieved.name == community_node.name
    assert retrieved.summary == community_node.summary


@pytest.mark.integration
async def test_community_node_load_name_embedding(arangodb_driver, community_node):
    # Clear the in-memory embedding so we can verify it is reloaded from the DB.
    original_embedding = community_node.name_embedding[:]
    await arangodb_driver.community_node_ops.save(arangodb_driver, community_node)
    community_node.name_embedding = None  # wipe so we can confirm the reload
    await arangodb_driver.community_node_ops.load_name_embedding(arangodb_driver, community_node)
    assert community_node.name_embedding is not None
    assert np.allclose(community_node.name_embedding, original_embedding, atol=1e-5)


# ---------------------------------------------------------------------------
# Saga node round-trip
# ---------------------------------------------------------------------------


@pytest.fixture
def saga_node():
    return SagaNode(
        uuid=str(uuid4()),
        name='Project Alpha',
        group_id=group_id,
        created_at=NOW,
        summary='An integration test saga.',
    )


@pytest.mark.integration
async def test_saga_node_save_and_get_by_uuid(arangodb_driver, saga_node):
    await arangodb_driver.saga_node_ops.save(arangodb_driver, saga_node)
    retrieved = await arangodb_driver.saga_node_ops.get_by_uuid(arangodb_driver, saga_node.uuid)
    assert retrieved.uuid == saga_node.uuid
    assert retrieved.name == saga_node.name
    assert retrieved.summary == saga_node.summary


@pytest.mark.integration
async def test_saga_node_get_by_name_and_group(arangodb_driver, saga_node):
    await arangodb_driver.saga_node_ops.save(arangodb_driver, saga_node)
    retrieved = await arangodb_driver.saga_node_ops.get_by_name_and_group(
        arangodb_driver, saga_node.name, saga_node.group_id
    )
    assert retrieved is not None
    assert retrieved.uuid == saga_node.uuid


# ---------------------------------------------------------------------------
# Entity edge (RELATES_TO) round-trip
# ---------------------------------------------------------------------------


@pytest.fixture
async def two_entity_nodes(arangodb_driver):
    node_a = EntityNode(
        uuid=str(uuid4()),
        name='Alice',
        group_id=group_id,
        labels=['Entity'],
        created_at=NOW,
        name_embedding=_rand_embedding(),
        summary='Alice summary',
    )
    node_b = EntityNode(
        uuid=str(uuid4()),
        name='Bob',
        group_id=group_id,
        labels=['Entity'],
        created_at=NOW,
        name_embedding=_rand_embedding(),
        summary='Bob summary',
    )
    await arangodb_driver.entity_node_ops.save_bulk(arangodb_driver, [node_a, node_b])
    return node_a, node_b


@pytest.fixture
async def entity_edge(two_entity_nodes):
    node_a, node_b = two_entity_nodes
    return EntityEdge(
        uuid=str(uuid4()),
        group_id=group_id,
        source_node_uuid=node_a.uuid,
        target_node_uuid=node_b.uuid,
        name='KNOWS',
        fact='Alice knows Bob',
        fact_embedding=_rand_embedding(),
        created_at=NOW,
        valid_at=NOW,
        episodes=[],
    )


@pytest.mark.integration
async def test_entity_edge_save_and_get_by_uuid(arangodb_driver, entity_edge):
    await arangodb_driver.entity_edge_ops.save(arangodb_driver, entity_edge)
    retrieved = await arangodb_driver.entity_edge_ops.get_by_uuid(arangodb_driver, entity_edge.uuid)
    assert retrieved.uuid == entity_edge.uuid
    assert retrieved.name == entity_edge.name
    assert retrieved.fact == entity_edge.fact
    assert retrieved.source_node_uuid == entity_edge.source_node_uuid
    assert retrieved.target_node_uuid == entity_edge.target_node_uuid


@pytest.mark.integration
async def test_entity_edge_load_embeddings(arangodb_driver, entity_edge):
    # Clear the in-memory embedding so we can verify it is reloaded from the DB.
    original_embedding = entity_edge.fact_embedding[:]
    await arangodb_driver.entity_edge_ops.save(arangodb_driver, entity_edge)
    entity_edge.fact_embedding = None  # wipe so we can confirm the reload
    await arangodb_driver.entity_edge_ops.load_embeddings(arangodb_driver, entity_edge)
    assert entity_edge.fact_embedding is not None
    assert np.allclose(entity_edge.fact_embedding, original_embedding, atol=1e-5)


@pytest.mark.integration
async def test_entity_edge_get_between_nodes(arangodb_driver, entity_edge, two_entity_nodes):
    node_a, node_b = two_entity_nodes
    await arangodb_driver.entity_edge_ops.save(arangodb_driver, entity_edge)
    edges = await arangodb_driver.entity_edge_ops.get_between_nodes(
        arangodb_driver, node_a.uuid, node_b.uuid
    )
    assert any(e.uuid == entity_edge.uuid for e in edges)


@pytest.mark.integration
async def test_entity_edge_delete(arangodb_driver, entity_edge):
    await arangodb_driver.entity_edge_ops.save(arangodb_driver, entity_edge)
    await arangodb_driver.entity_edge_ops.delete(arangodb_driver, entity_edge)
    from graphiti_core.errors import EdgeNotFoundError

    with pytest.raises(EdgeNotFoundError):
        await arangodb_driver.entity_edge_ops.get_by_uuid(arangodb_driver, entity_edge.uuid)


# ---------------------------------------------------------------------------
# Episodic edge (MENTIONS) round-trip
# ---------------------------------------------------------------------------


@pytest.fixture
async def episodic_edge(arangodb_driver, two_entity_nodes, episodic_node):
    node_a, _ = two_entity_nodes
    await arangodb_driver.episode_node_ops.save(arangodb_driver, episodic_node)
    return EpisodicEdge(
        uuid=str(uuid4()),
        group_id=group_id,
        source_node_uuid=episodic_node.uuid,
        target_node_uuid=node_a.uuid,
        created_at=NOW,
    )


@pytest.mark.integration
async def test_episodic_edge_save_and_get_by_uuid(arangodb_driver, episodic_edge):
    await arangodb_driver.episodic_edge_ops.save(arangodb_driver, episodic_edge)
    retrieved = await arangodb_driver.episodic_edge_ops.get_by_uuid(
        arangodb_driver, episodic_edge.uuid
    )
    assert retrieved.uuid == episodic_edge.uuid
    assert retrieved.source_node_uuid == episodic_edge.source_node_uuid
    assert retrieved.target_node_uuid == episodic_edge.target_node_uuid


# ---------------------------------------------------------------------------
# Community edge (HAS_MEMBER) round-trip
# ---------------------------------------------------------------------------


@pytest.fixture
async def community_edge(arangodb_driver, community_node, two_entity_nodes):
    node_a, _ = two_entity_nodes
    await arangodb_driver.community_node_ops.save(arangodb_driver, community_node)
    return CommunityEdge(
        uuid=str(uuid4()),
        group_id=group_id,
        source_node_uuid=community_node.uuid,
        target_node_uuid=node_a.uuid,
        created_at=NOW,
    )


@pytest.mark.integration
async def test_community_edge_save_and_get_by_uuid(arangodb_driver, community_edge):
    await arangodb_driver.community_edge_ops.save(arangodb_driver, community_edge)
    retrieved = await arangodb_driver.community_edge_ops.get_by_uuid(
        arangodb_driver, community_edge.uuid
    )
    assert retrieved.uuid == community_edge.uuid
    assert retrieved.source_node_uuid == community_edge.source_node_uuid
    assert retrieved.target_node_uuid == community_edge.target_node_uuid


# ---------------------------------------------------------------------------
# HasEpisode edge round-trip
# ---------------------------------------------------------------------------


@pytest.fixture
async def has_episode_edge(arangodb_driver, two_entity_nodes, episodic_node):
    node_a, _ = two_entity_nodes
    await arangodb_driver.episode_node_ops.save(arangodb_driver, episodic_node)
    return HasEpisodeEdge(
        uuid=str(uuid4()),
        group_id=group_id,
        source_node_uuid=node_a.uuid,
        target_node_uuid=episodic_node.uuid,
        created_at=NOW,
    )


@pytest.mark.integration
async def test_has_episode_edge_save_and_get_by_uuid(arangodb_driver, has_episode_edge):
    await arangodb_driver.has_episode_edge_ops.save(arangodb_driver, has_episode_edge)
    retrieved = await arangodb_driver.has_episode_edge_ops.get_by_uuid(
        arangodb_driver, has_episode_edge.uuid
    )
    assert retrieved.uuid == has_episode_edge.uuid
    assert retrieved.source_node_uuid == has_episode_edge.source_node_uuid
    assert retrieved.target_node_uuid == has_episode_edge.target_node_uuid


# ---------------------------------------------------------------------------
# clear_data
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_clear_data_removes_group_scoped_data(arangodb_driver):
    """clear_data(group_ids=[group_id]) should remove all data for that group."""
    node = EntityNode(
        uuid=str(uuid4()),
        name='TempEntity',
        group_id=group_id,
        labels=['Entity'],
        created_at=NOW,
        name_embedding=_rand_embedding(),
        summary='Temporary entity for clear_data test',
    )
    node2 = EntityNode(
        uuid=str(uuid4()),
        name='OtherEntity',
        group_id=group_id_2,
        labels=['Entity'],
        created_at=NOW,
        name_embedding=_rand_embedding(),
        summary='Entity in a different group',
    )
    await arangodb_driver.entity_node_ops.save_bulk(arangodb_driver, [node, node2])

    # Clear only group_id, not group_id_2
    from graphiti_core.utils.maintenance.graph_data_operations import (
        clear_data as util_clear_data,
    )

    await util_clear_data(arangodb_driver, [group_id])

    from graphiti_core.errors import NodeNotFoundError

    with pytest.raises(NodeNotFoundError):
        await arangodb_driver.entity_node_ops.get_by_uuid(arangodb_driver, node.uuid)

    # node2 in group_id_2 should still exist
    remaining = await arangodb_driver.entity_node_ops.get_by_uuid(arangodb_driver, node2.uuid)
    assert remaining.uuid == node2.uuid


# ---------------------------------------------------------------------------
# Fulltext search
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_node_fulltext_search(arangodb_driver):
    """node_fulltext_search should return entities whose name/summary matches."""
    node = EntityNode(
        uuid=str(uuid4()),
        name='UniqueFulltextAlpha2024',
        group_id=group_id,
        labels=['Entity'],
        created_at=NOW,
        name_embedding=_rand_embedding(),
        summary='A unique test entity for fulltext search.',
    )
    await arangodb_driver.entity_node_ops.save(arangodb_driver, node)

    # ArangoSearch views are eventually consistent; we retry a few times.
    import asyncio

    results: list[EntityNode] = []
    for _ in range(6):
        results = await arangodb_driver.search_ops.node_fulltext_search(
            arangodb_driver,
            query='UniqueFulltextAlpha2024',
            search_filter=SearchFilters(),
            group_ids=[group_id],
            limit=5,
        )
        if any(r.uuid == node.uuid for r in results):
            break
        await asyncio.sleep(1)

    assert any(r.uuid == node.uuid for r in results), (
        'node_fulltext_search did not find the inserted entity'
    )


@pytest.mark.integration
async def test_edge_fulltext_search(arangodb_driver, two_entity_nodes):
    """edge_fulltext_search should return edges whose name/fact matches."""
    node_a, node_b = two_entity_nodes
    unique_fact = 'ZypherEdgeFulltext9999 — integration test fact'
    edge = EntityEdge(
        uuid=str(uuid4()),
        group_id=group_id,
        source_node_uuid=node_a.uuid,
        target_node_uuid=node_b.uuid,
        name='INTEGRATION_TEST_EDGE',
        fact=unique_fact,
        fact_embedding=_rand_embedding(),
        created_at=NOW,
        valid_at=NOW,
        episodes=[],
    )
    await arangodb_driver.entity_edge_ops.save(arangodb_driver, edge)

    import asyncio

    results: list[EntityEdge] = []
    for _ in range(6):
        results = await arangodb_driver.search_ops.edge_fulltext_search(
            arangodb_driver,
            query='ZypherEdgeFulltext9999',
            search_filter=SearchFilters(),
            group_ids=[group_id],
            limit=5,
        )
        if any(r.uuid == edge.uuid for r in results):
            break
        await asyncio.sleep(1)

    assert any(r.uuid == edge.uuid for r in results), (
        'edge_fulltext_search did not find the inserted edge'
    )


# ---------------------------------------------------------------------------
# Similarity search
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_node_similarity_search_returns_close_vector(arangodb_driver):
    """node_similarity_search should return entities whose name_embedding is
    similar to the query vector.

    ArangoDB's IVF vector index requires at least nLists*39 training documents
    before APPROX_NEAR_COSINE() becomes available.  We therefore insert
    _VECTOR_TRAINING_THRESHOLD random nodes first so the index trains
    automatically, then retry the search with backoff until ERR 1555 stops.
    """
    target_embedding = _rand_embedding()

    # The target node is included in the bulk batch so it counts toward the
    # training threshold.
    target_node = EntityNode(
        uuid=str(uuid4()),
        name='SimilarityTestNode',
        group_id=group_id,
        labels=['Entity'],
        created_at=NOW,
        name_embedding=target_embedding,
        summary='Node for similarity search test',
    )
    padding_nodes = [
        EntityNode(
            uuid=str(uuid4()),
            name=f'PaddingNode_{i}',
            group_id=group_id,
            labels=['Entity'],
            created_at=NOW,
            name_embedding=_rand_embedding(),
            summary=f'Padding node {i} for IVF training',
        )
        for i in range(_VECTOR_TRAINING_THRESHOLD - 1)
    ]
    all_nodes = [target_node, *padding_nodes]
    await arangodb_driver.entity_node_ops.save_bulk(arangodb_driver, all_nodes)

    # Now that enough training data is present, rebuild the vector index.
    # The initial index (created on an empty collection) is in "unusable" state;
    # build_indices_and_constraints() detects this, drops the unusable index,
    # and recreates it with the 400 documents now available for training.
    await arangodb_driver.build_indices_and_constraints()

    results = await arangodb_driver.search_ops.node_similarity_search(
        arangodb_driver,
        search_vector=target_embedding,
        search_filter=SearchFilters(),
        group_ids=[group_id],
        limit=5,
        min_score=0.99,  # Exact same vector → cosine ~1.0
    )
    assert any(r.uuid == target_node.uuid for r in results), (
        'node_similarity_search did not return the node with an identical embedding'
    )


@pytest.mark.integration
async def test_edge_similarity_search_returns_close_vector(arangodb_driver, two_entity_nodes):
    """edge_similarity_search should return edges whose fact_embedding is similar.

    Like the node test, we bulk-insert _VECTOR_TRAINING_THRESHOLD edges so that
    ArangoDB trains the IVF index on RELATES_TO.fact_embedding automatically,
    then retry the search with backoff until ERR 1555 stops.
    """
    node_a, node_b = two_entity_nodes
    target_embedding = _rand_embedding()

    # The target edge is included in the bulk batch so it counts toward
    # the training threshold.
    target_edge = EntityEdge(
        uuid=str(uuid4()),
        group_id=group_id,
        source_node_uuid=node_a.uuid,
        target_node_uuid=node_b.uuid,
        name='SIM_EDGE',
        fact='Similarity edge for test',
        fact_embedding=target_embedding,
        created_at=NOW,
        valid_at=NOW,
        episodes=[],
    )
    padding_edges = [
        EntityEdge(
            uuid=str(uuid4()),
            group_id=group_id,
            source_node_uuid=node_a.uuid,
            target_node_uuid=node_b.uuid,
            name=f'PAD_EDGE_{i}',
            fact=f'Padding edge {i} for IVF training',
            fact_embedding=_rand_embedding(),
            created_at=NOW,
            valid_at=NOW,
            episodes=[],
        )
        for i in range(_VECTOR_TRAINING_THRESHOLD - 1)
    ]
    all_edges = [target_edge, *padding_edges]
    await arangodb_driver.entity_edge_ops.save_bulk(arangodb_driver, all_edges)

    # Now that enough training data is present, rebuild the vector index.
    # The initial index (created on an empty collection) is in "unusable" state;
    # build_indices_and_constraints() detects this, drops the unusable index,
    # and recreates it with the 400 edge documents now available for training.
    await arangodb_driver.build_indices_and_constraints()

    results = await arangodb_driver.search_ops.edge_similarity_search(
        arangodb_driver,
        search_vector=target_embedding,
        source_node_uuid=None,
        target_node_uuid=None,
        search_filter=SearchFilters(),
        group_ids=[group_id],
        limit=5,
        min_score=0.99,
    )
    assert any(r.uuid == target_edge.uuid for r in results), (
        'edge_similarity_search did not return the edge with an identical embedding'
    )


# ---------------------------------------------------------------------------
# BFS traversal
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_node_bfs_search(arangodb_driver, two_entity_nodes, entity_edge):
    """node_bfs_search should traverse RELATES_TO edges and return neighbours."""
    node_a, node_b = two_entity_nodes
    await arangodb_driver.entity_edge_ops.save(arangodb_driver, entity_edge)

    results = await arangodb_driver.search_ops.node_bfs_search(
        arangodb_driver,
        origin_uuids=[node_a.uuid],
        search_filter=SearchFilters(),
        max_depth=1,
        group_ids=[group_id],
        limit=10,
    )
    result_uuids = {r.uuid for r in results}
    assert node_b.uuid in result_uuids, (
        f'node_bfs_search did not traverse to {node_b.uuid}; got {result_uuids}'
    )


@pytest.mark.integration
async def test_edge_bfs_search(arangodb_driver, two_entity_nodes, entity_edge):
    """edge_bfs_search should traverse RELATES_TO edges and return edge documents."""
    node_a, _ = two_entity_nodes
    await arangodb_driver.entity_edge_ops.save(arangodb_driver, entity_edge)

    results = await arangodb_driver.search_ops.edge_bfs_search(
        arangodb_driver,
        origin_uuids=[node_a.uuid],
        max_depth=1,
        search_filter=SearchFilters(),
        group_ids=[group_id],
        limit=10,
    )
    result_uuids = {r.uuid for r in results}
    assert entity_edge.uuid in result_uuids, (
        f'edge_bfs_search did not return edge {entity_edge.uuid}; got {result_uuids}'
    )


# ---------------------------------------------------------------------------
# get_community_clusters
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_get_community_clusters(arangodb_driver):
    """get_community_clusters should return at least one cluster when the graph
    contains connected entity nodes."""
    # Create two connected nodes.
    n1 = EntityNode(
        uuid=str(uuid4()),
        name='ClusterNode1',
        group_id=group_id,
        labels=['Entity'],
        created_at=NOW,
        name_embedding=_rand_embedding(),
        summary='Cluster node 1',
    )
    n2 = EntityNode(
        uuid=str(uuid4()),
        name='ClusterNode2',
        group_id=group_id,
        labels=['Entity'],
        created_at=NOW,
        name_embedding=_rand_embedding(),
        summary='Cluster node 2',
    )
    await arangodb_driver.entity_node_ops.save_bulk(arangodb_driver, [n1, n2])

    edge = EntityEdge(
        uuid=str(uuid4()),
        group_id=group_id,
        source_node_uuid=n1.uuid,
        target_node_uuid=n2.uuid,
        name='CLUSTER_LINK',
        fact='n1 links to n2',
        fact_embedding=_rand_embedding(),
        created_at=NOW,
        valid_at=NOW,
        episodes=[],
    )
    await arangodb_driver.entity_edge_ops.save(arangodb_driver, edge)

    clusters = await arangodb_driver.graph_ops.get_community_clusters(
        arangodb_driver, group_ids=[group_id]
    )
    assert isinstance(clusters, list), 'get_community_clusters must return a list'
    assert len(clusters) >= 1, 'Expected at least one cluster'
    # Each cluster is itself a list of EntityNode objects.
    all_uuids = {node.uuid for cluster in clusters for node in cluster}
    assert n1.uuid in all_uuids or n2.uuid in all_uuids, (
        'Neither cluster node was found in any community cluster'
    )


# ---------------------------------------------------------------------------
# count_entity_mentions
# ---------------------------------------------------------------------------


@pytest.mark.integration
async def test_count_entity_mentions(arangodb_driver, two_entity_nodes, episodic_node):
    """count_entity_mentions should count the number of MENTIONS edges pointing
    to the given entity."""
    node_a, _ = two_entity_nodes
    await arangodb_driver.episode_node_ops.save(arangodb_driver, episodic_node)
    mention_edge = EpisodicEdge(
        uuid=str(uuid4()),
        group_id=group_id,
        source_node_uuid=episodic_node.uuid,
        target_node_uuid=node_a.uuid,
        created_at=NOW,
    )
    await arangodb_driver.episodic_edge_ops.save(arangodb_driver, mention_edge)

    count = await arangodb_driver.graph_ops.count_entity_mentions(arangodb_driver, node_a.uuid)
    assert count >= 1, f'Expected at least 1 mention, got {count}'

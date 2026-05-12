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

# ---------------------------------------------------------------------------
# ArangoDB collection / graph constants — single source of truth
#
# Both ``arangodb_driver.py`` and the operations modules import from here
# to avoid any future circular imports.
# ---------------------------------------------------------------------------

ENTITY_COLLECTION = 'Entity'
EPISODIC_COLLECTION = 'Episodic'
COMMUNITY_COLLECTION = 'Community'
SAGA_COLLECTION = 'Saga'

RELATES_TO_COLLECTION = 'RELATES_TO'
MENTIONS_COLLECTION = 'MENTIONS'
HAS_MEMBER_COLLECTION = 'HAS_MEMBER'
HAS_EPISODE_COLLECTION = 'HAS_EPISODE'
NEXT_EPISODE_COLLECTION = 'NEXT_EPISODE'

ALL_VERTEX_COLLECTIONS: list[str] = [
    ENTITY_COLLECTION,
    EPISODIC_COLLECTION,
    COMMUNITY_COLLECTION,
    SAGA_COLLECTION,
]

ALL_EDGE_COLLECTIONS: list[str] = [
    RELATES_TO_COLLECTION,
    MENTIONS_COLLECTION,
    HAS_MEMBER_COLLECTION,
    HAS_EPISODE_COLLECTION,
    NEXT_EPISODE_COLLECTION,
]

ALL_COLLECTIONS: list[str] = ALL_VERTEX_COLLECTIONS + ALL_EDGE_COLLECTIONS

ARANGO_GRAPH_NAME = 'graphiti'

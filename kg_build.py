
# Load packages to generate the knowledge graph
from akgentic.core import ActorSystem, Orchestrator
from akgentic.tool.knowledge_graph.kg_actor import KnowledgeGraphActor, KnowledgeGraphConfig
from akgentic.tool.knowledge_graph.models import (
    ManageGraph, EntityCreate, RelationCreate, GetGraphQuery, SearchQuery,
)

# Start the system of the team
system = ActorSystem()

addr = system.createActor(
    KnowledgeGraphActor,
    config=KnowledgeGraphConfig(name="#KG", role="KG", vector_store=None),  # no embeddings
)
kg = system.proxy_ask(addr, KnowledgeGraphActor)

team_entity_description = ""
kg.update_graph(ManageGraph(
    create_entities=[
        EntityCreate(name="Liverpool", entity_type="Team", description="...", is_root=True),
        EntityCreate(name="2024-25", entity_type="Season", description="...", is_root=True)
        ],
    create_relations=[
        RelationCreate(from_entity="Liverpool", to_entity="2024-25",
                                     relation_type="finished_in", description="...")
        RelationCreate(from_entity="Liverpool", to_entity="2024-25",
                                     relation_type="won_championship_in", description="...")
        RelationCreate(from_entity="Liverpool", to_entity="2024-25",
                                     relation_type="qualified_for_CL_in", description="...")
        RelationCreate(from_entity="Liverpool", to_entity="2024-25",
                                     relation_type="relegated_in", description="...")
        ],
))
view = kg.get_graph(GetGraphQuery())          # view.entities, view.relations
print(kg.search(SearchQuery(query="Liverpool", mode="keyword")))
print(kg.search(SearchQuery(query="Liverpool", mode="keyword", include_neighbors=True, find_paths=True)))
system.shutdown()


# Load packages to generate the knowledge graph
from akgentic.core import ActorSystem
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

kg.update_graph(ManageGraph(
    create_entities=[EntityCreate(name="Arsenal", entity_type="Team", description="...")],
    create_entities=[EntityCreate(name="2024-2025", entity_type="Season", description="...")],
    create_relations=[RelationCreate(from_entity="Arsenal", to_entity="2024-25",
                                     relation_type="finished_in", description="...")],
))
view = kg.get_graph(GetGraphQuery())          # view.entities, view.relations
print(kg.search(SearchQuery(query="Arsenal", mode="keyword")))
system.shutdown()

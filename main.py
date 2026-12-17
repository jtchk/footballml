
# load necessary akgentic modules
from akgentic.core import ActorSystem, Orchestrator, BaseConfig
from akgentic.agent import BaseAgent, HumanProxy
from akgentic.agent.messages import AgentMessage
from akgentic.tool.knowledge_graph.kg_actor import (
    KnowledgeGraphActor,
    KnowledgeGraphConfig,
    KG_ACTOR_NAME,
    KG_ACTOR_ROLE,
)
from akgentic.tool.knowledge_graph.models import ManageGraph, GetGraphQuery

# load the functions giving the list of entities and relations from the CSV files
import kg_build
import pandas as pd

# load the custom knwoledge graph tool card for the agent
from kg_agent import knowledge_graph_actor_card

# load csv files of football games by year
data_dict = {}
years_range = range(2017, 2027)
for year in years_range:
    data_file = f'football_data_uk/premier_league_results_{year}.csv'
    data_dict[str(year)] = pd.read_csv(data_file)


# keep only relevant informations from dataframes (remove betting odds)
rel_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'HTHG',
       'HTAG', 'HTR', 'Referee', 'HS', 'AS', 'HST', 'AST', 'HF', 'AF', 'HC',
       'AC', 'HY', 'AY', 'HR', 'AR']

# define entities and relations
all_entities, all_relations = kg_build.get_entities_from_csv(data_dict, rel_cols)

# Start the system of the team
system = ActorSystem()

try:
    # create the orchestrator and use its proxy to create children (agent and actors)
    orchestrator_addr = system.createActor(
        Orchestrator, config=BaseConfig(name="@Orchestrator", role="Orchestrator"),
    )
    orchestrator_proxy = system.proxy_ask(orchestrator_addr, Orchestrator)

    # create the knowledge graph agent
    # by using the tool card, KnowledgeGraphTool.observer() runs
    # a KnowledgeGraphActor is created automatically by the orchestrator via getChildrenOrCreate()
    kgAkgent_addr = orchestrator_proxy.createActor(
        BaseAgent, config=knowledge_graph_actor_card.get_config_copy()
    )
    kgAkgent_proxy = system.proxy_ask(kgAkgent_addr, BaseAgent)

    # get access to the knowledge graph actor created above by its name
    kgActor_addr = orchestrator_proxy.getChildrenOrCreate(
        KnowledgeGraphActor,
        config=KnowledgeGraphConfig(name=KG_ACTOR_NAME, role=KG_ACTOR_ROLE, vector_store=None),
    )
    kgActor_proxy = system.proxy_ask(kgActor_addr, KnowledgeGraphActor)

    # create the human proxy to ask for user queries to submit to the knowledge graph agent
    human_addr = orchestrator_proxy.createActor(
        HumanProxy, config=BaseConfig(name="@Human", role="Human")
    )
    human_proxy = system.proxy_ask(human_addr, HumanProxy)

    # update the knowledge graph with generated entities and relations via the actor
    kgActor_proxy.update_graph(ManageGraph(
        create_entities=all_entities,
        create_relations=all_relations,
    ))

    # view the updated knowledge graph
    view = kgActor_proxy.get_graph(GetGraphQuery())          # view.entities, view.relations

    # raise errors if the number of entities and relations do not match
    if len(view.entities) != len(all_entities):
        raise RuntimeError(f"entities: sent {len(all_entities)}, graph holds {len(view.entities)}")
    if len(view.relations) != len(all_relations):
        raise RuntimeError(f"relations: sent {len(all_relations)}, graph holds {len(view.relations)}")
    print(f"graph ready: {len(view.entities)} entities, {len(view.relations)} relations.\n")

    # ask the agent, in words, until a blank line
    print("Ask about the Premier League, 2017-18 to 2026-27. Blank line to quit.\n")
    while True:
        try:
            question = input("your question > ").strip()
        except EOFError:          # piped input ran out
            break
        if not question:
            break

        message = AgentMessage(
            content=question,
            sender=human_addr,
            recipient=kgAkgent_addr,
            type="request",
        )
        try:
            print(f"\n@KnowledgeGrapher > {kgAkgent_proxy.act(message, str)}")
        except Exception as exc:
            # a model error or a usage limit should not cost you the graph
            print(f"\n[error] {type(exc).__name__}: {exc}")

finally:
    system.shutdown()


from akgentic.core import ActorSystem, Orchestrator, BaseConfig
from akgentic.agent import BaseAgent
from akgentic.tool.knowledge_graph.models import (
    ManageGraph,
    GetGraphQuery,
    SearchQuery,
)

import kg_build
import pandas as pd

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
    # create the knwoledge graph actor proxy
    orchestrator_addr = system.createActor(
        Orchestrator, config=BaseConfig(name="@Orchestrator", role="Orchestrator"),
    )
    orchestrator_proxy = system.proxy_ask(orchestrator_addr, Orchestrator)

    orchestrator_proxy.register_agent_profiles([knowledge_graph_actor_card])

    kgAkgent_addr = orchestrator_proxy.createActor(BaseAgent, config=knowledge_graph_actor_card.get_config_copy())
    kgAkgent_proxy = system.proxy_ask(kgAkgent_addr, BaseAgent)

    # update the knowledge graph with generated entities and relations
    kgAkgent_proxy.update_graph(ManageGraph(
        create_entities=all_entities,
        create_relations=all_relations,
    ))

    # view the updated knowledge graph
    view = kgAkgent_proxy.get_graph(GetGraphQuery())          # view.entities, view.relations

    # raise errors if the number of entities and relations do not match
    if len(view.entities) != len(all_entities):
        raise RuntimeError(f"entities: sent {len(all_entities)}, graph holds {len(view.entities)}")
    if len(view.relations) != len(all_relations):
        raise RuntimeError(f"relations: sent {len(all_relations)}, graph holds {len(view.relations)}")

    print(kgAkgent_proxy.search(SearchQuery(query="Liverpool", mode="keyword")))
    print(kgAkgent_proxy.search(SearchQuery(query="Liverpool", mode="keyword", include_neighbors=True, find_paths=True)))

finally:
    system.shutdown()

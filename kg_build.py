
# Load packages to generate the knowledge graph
from akgentic.core import ActorSystem, Orchestrator
from akgentic.tool.knowledge_graph.kg_actor import KnowledgeGraphActor, KnowledgeGraphConfig
from akgentic.tool.knowledge_graph.models import (
    ManageGraph,
    EntityCreate,
    RelationCreate,
    GetGraphQuery,
    SearchQuery,
)

# load packages to load data and create usable dataframe
import pandas as pd
from datetime import datetime


# load csv files of football games by year
data_dict = {}
df_pl_2017 = pd.read_csv('football_data_uk/premier_league_results_2017.csv')
data_dict['2017']=df_pl_2017
df_pl_2018 = pd.read_csv('football_data_uk/premier_league_results_2018.csv')
data_dict['2018']=df_pl_2018
df_pl_2019 = pd.read_csv('football_data_uk/premier_league_results_2019.csv')
data_dict['2019']=df_pl_2019
df_pl_2020 = pd.read_csv('football_data_uk/premier_league_results_2020.csv')
data_dict['2020']=df_pl_2020
df_pl_2021 = pd.read_csv('football_data_uk/premier_league_results_2021.csv')
data_dict['2021']=df_pl_2021
df_pl_2022 = pd.read_csv('football_data_uk/premier_league_results_2022.csv')
data_dict['2022']=df_pl_2022
df_pl_2023 = pd.read_csv('football_data_uk/premier_league_results_2023.csv')
data_dict['2023']=df_pl_2023
df_pl_2024 = pd.read_csv('football_data_uk/premier_league_results_2024.csv')
data_dict['2024']=df_pl_2024
df_pl_2025 = pd.read_csv('football_data_uk/premier_league_results_2025.csv')
data_dict['2025']=df_pl_2025
df_pl_2026 = pd.read_csv('football_data_uk/premier_league_results_2026.csv')
data_dict['2026']=df_pl_2026


# keep only relevant informations from dataframes (remove betting odds)
rel_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'HTHG',
       'HTAG', 'HTR', 'Referee', 'HS', 'AS', 'HST', 'AST', 'HF', 'AF', 'HC',
       'AC', 'HY', 'AY', 'HR', 'AR']

data_dict_short = {}
for year, df in data_dict.items():
    data_dict_short[year] = df.loc[:, rel_cols]

total_df = pd.concat(data_dict_short.values())

# dates + order + id to merge back
total_df['Date'] = pd.to_datetime(total_df['Date'], dayfirst=True)
total_df = total_df.sort_values('Date').reset_index(drop=True)
total_df['match_id'] = total_df.index


# add empty season column
total_df['Season'] = ""

# fill the season column depending on the month and year of the match
def get_season(row):
    year = row.Date.year
    month = row.Date.month
    # if game takes place before August then it is the previous season
    # else it is the next season
    if month < 8:
        prev_year = year-1
        row.Season = str(prev_year)+"-"+str(year)[-2:]
    else:
        next_year = year+1
        row.Season = str(year)+"-"+str(next_year)[-2:]
    return row

total_df = total_df.apply(get_season, axis='columns')


# one row per team per match (home view + away view), neutral gf/ga schema
def side(df, team, opp, season, gf, ga, shots, sot, venue, pts_map):
    s = df.rename(columns={team:'team', opp:'opponent', season:'season', gf:'gf', ga:'ga',
                           shots:'shots', sot:'sot'})[
        ['match_id','Date','team','season','gf','ga','shots','sot','FTR']].copy()
    s['points'] = s['FTR'].map(pts_map)
    s['venue'] = venue
    return s

home = side(total_df, 'HomeTeam','AwayTeam','Season','FTHG','FTAG','HS','HST','H', {'H':3,'D':1,'A':0})
away = side(total_df, 'AwayTeam','HomeTeam','Season','FTAG','FTHG','AS','AST','A', {'A':3,'D':1,'H':0})
long = pd.concat([home, away]).sort_values(['team','Date'])


# now we have access to the points per game, the end-of-season standing is calculated
long_added_points = long.groupby(['season', 'team']).agg({'match_id':[len], 'points':[sum], 'gf':[sum], 'ga':[sum]})
print(long_added_points.to_string())
#long_added_points_df = long_added_points.to_frame().reset_index()
#print(long_added_points_df.to_string())
#end_of_season = long_added_points_df.sort_values('points')
#end_of_season['rank'] = [0]*len(end_of_season['points'])
#
#print(end_of_season.to_string())
#
#ranks = {}
#def get_rank(row):
#    if row.season not in ranks.items():
#        ranks[row.season] = 20
#    print(ranks)
#    row.rank = ranks[row.season]
#    ranks[row.season] -= 1
#    return row
#
#end_of_season = end_of_season.apply(get_rank, axis='columns')
#print(end_of_season.to_string())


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
        EntityCreate(name="Arsenal", entity_type="Team", description="..."),
        EntityCreate(name="Aston Villa", entity_type="Team", description="..."),
        EntityCreate(name="Bournemouth", entity_type="Team", description="..."),
        EntityCreate(name="Brentford", entity_type="Team", description="..."),
        EntityCreate(name="Brighton", entity_type="Team", description="..."),
        EntityCreate(name="Burnley", entity_type="Team", description="..."),
        EntityCreate(name="Cardiff", entity_type="Team", description="..."),
        EntityCreate(name="Chelsea", entity_type="Team", description="..."),
        EntityCreate(name="Coventry", entity_type="Team", description="..."),
        EntityCreate(name="Crystal Palace", entity_type="Team", description="..."),
        EntityCreate(name="Everton", entity_type="Team", description="..."),
        EntityCreate(name="Fulham", entity_type="Team", description="..."),
        EntityCreate(name="Huddersfield", entity_type="Team", description="..."),
        EntityCreate(name="Hull", entity_type="Team", description="..."),
        EntityCreate(name="Ipswich", entity_type="Team", description="..."),
        EntityCreate(name="Leeds", entity_type="Team", description="..."),
        EntityCreate(name="Leicester", entity_type="Team", description="..."),
        EntityCreate(name="Liverpool", entity_type="Team", description="..."),
        EntityCreate(name="Luton", entity_type="Team", description="..."),
        EntityCreate(name="Man City", entity_type="Team", description="..."),
        EntityCreate(name="Man United", entity_type="Team", description="..."),
        EntityCreate(name="Newcastle", entity_type="Team", description="..."),
        EntityCreate(name="Norwich", entity_type="Team", description="..."),
        EntityCreate(name="Nott'm Forest", entity_type="Team", description="..."),
        EntityCreate(name="Sheffield United", entity_type="Team", description="..."),
        EntityCreate(name="Southampton", entity_type="Team", description="..."),
        EntityCreate(name="Stoke", entity_type="Team", description="..."),
        EntityCreate(name="Sunderland", entity_type="Team", description="..."),
        EntityCreate(name="Swansea", entity_type="Team", description="..."),
        EntityCreate(name="Tottenham", entity_type="Team", description="..."),
        EntityCreate(name="Watford", entity_type="Team", description="..."),
        EntityCreate(name="West Brom", entity_type="Team", description="..."),
        EntityCreate(name="West Ham", entity_type="Team", description="..."),
        EntityCreate(name="Wolves", entity_type="Team", description="..."),
        EntityCreate(name="2017-18", entity_type="Season", description="...", is_root=True),
        EntityCreate(name="2018-19", entity_type="Season", description="...", is_root=True),
        EntityCreate(name="2019-20", entity_type="Season", description="...", is_root=True),
        EntityCreate(name="2020-21", entity_type="Season", description="...", is_root=True),
        EntityCreate(name="2021-22", entity_type="Season", description="...", is_root=True),
        EntityCreate(name="2022-23", entity_type="Season", description="...", is_root=True),
        EntityCreate(name="2023-24", entity_type="Season", description="...", is_root=True),
        EntityCreate(name="2024-25", entity_type="Season", description="...", is_root=True),
        EntityCreate(name="2025-26", entity_type="Season", description="...", is_root=True),
        EntityCreate(name="2026-27", entity_type="Season", description="...", is_root=True),
        ],
    create_relations=[
        RelationCreate(from_entity="Liverpool", to_entity="2024-25",
                                     relation_type="finished_in", description="..."),
        RelationCreate(from_entity="Liverpool", to_entity="2024-25",
                                     relation_type="won_championship_in", description="..."),
        RelationCreate(from_entity="Liverpool", to_entity="2024-25",
                                     relation_type="qualified_for_CL_in", description="..."),
        RelationCreate(from_entity="Liverpool", to_entity="2024-25",
                                     relation_type="relegated_in", description="...")
        ],
))
view = kg.get_graph(GetGraphQuery())          # view.entities, view.relations
print(kg.search(SearchQuery(query="Liverpool", mode="keyword")))
print(kg.search(SearchQuery(query="Liverpool", mode="keyword", include_neighbors=True, find_paths=True)))
system.shutdown()

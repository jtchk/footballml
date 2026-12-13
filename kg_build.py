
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
long_added_points = (long.groupby(['season', 'team'], as_index=False).agg(played=('match_id', 'size'), points=('points', 'sum'), gf=('gf', 'sum'), ga=('ga', 'sum')))
long_added_points['gd'] = long_added_points.gf - long_added_points.ga
end_of_seasons = long_added_points.sort_values(['season', 'points', 'gd', 'gf'], ascending=[True, False, False, False])
end_of_seasons['rank'] = end_of_seasons.groupby('season').cumcount() + 1


team_entities = [EntityCreate(name=team, entity_type="Team", description=f"Premier League team {team}") for team in end_of_seasons['team'].unique()]

seasons = end_of_seasons['season'].unique()
season_entities = []
for season in seasons:
    end_of_season = end_of_seasons.loc[end_of_seasons['season']==season]

    win_team = end_of_season.loc[end_of_season['rank']==1].team.iloc[0]
    relegated_teams = end_of_season.loc[end_of_season['rank']>=18]
    relegated_teams = ', '.join(relegated_teams.team)

    if season == '2026-27':
        matches = int(end_of_season.loc[end_of_season['rank']==1].played.iloc[0])
        season_entities.append(EntityCreate(name=season, entity_type="Season", description=f"Premier League season {season} when {win_team} is currently in 1st place and the three teams in the relegation places are {relegated_teams} after {matches} of 38 matches played.", is_root=True))
    else:
        season_entities.append(EntityCreate(name=season, entity_type="Season", description=f"Premier League season {season} when {win_team} won the title and the three relegated teams were {relegated_teams}.", is_root=True))

winners = end_of_seasons.loc[end_of_seasons['rank'] == 1]
win_relations = [RelationCreate(from_entity=team, to_entity=season,
    relation_type="champions_in", description=f"{team} won the Premier League title of the {season} season !") for team, season in list(zip(winners.team, winners.season)) if season != '2026-27']

relegates = end_of_seasons.loc[end_of_seasons['rank'] >= 18]
relegation_relations = [RelationCreate(from_entity=team, to_entity=season,
    relation_type="relegated_in", description=f"{team} was relegated in the Premier League season {season} (finished 18th or below).") for team, season in list(zip(relegates.team, relegates.season)) if season != '2026-27']

#cl_qualifiers = end_of_seasons.loc[end_of_seasons['rank'] <= 4]
#cl_qual_relations = [RelationCreate(from_entity=team, to_entity=season,
#    relation_type="qualified_for_CL_in", description=f"{team} qualified automatically for the Champions League next season (finished 4th or above).") for team, season in list(zip(cl_qualifiers.team, cl_qualifiers.season)) if season != '2026-27']


finish_relations = [RelationCreate(from_entity=team, to_entity=season,
    relation_type="finished_in", description=f"{team} finished the {season} season in the position {rank} out of 20 with {points} points (goal diff.={gd}, goals for={gf}, goals ag.={ga}).") for team, season, rank, points, gd, gf, ga in zip(list(end_of_seasons.team), list(end_of_seasons.season), list(end_of_seasons['rank']), list(end_of_seasons.points), list(end_of_seasons.gd), list(end_of_seasons.gf), list(end_of_seasons.ga)) if season != '2026-27']

current_relations = [RelationCreate(from_entity=team, to_entity=season,
    relation_type="currently_in", description=f"{team} is currently in position {rank} out of 20 with {points} points (goal diff.={gd}, goals for={gf}, goals ag.={ga}) for the current {season} season.") for team, season, rank, points, gd, gf, ga in zip(list(end_of_seasons.team), list(end_of_seasons.season), list(end_of_seasons['rank']), list(end_of_seasons.points), list(end_of_seasons.gd), list(end_of_seasons.gf), list(end_of_seasons.ga)) if season == '2026-27']

all_entities = team_entities+season_entities
all_relations = win_relations+relegation_relations+finish_relations+current_relations
#all_relations = win_relations+relegation_relations+finish_relations+current_relations+cl_qual_relations


# Start the system of the team
system = ActorSystem()

try:
    addr = system.createActor(
        KnowledgeGraphActor,
        config=KnowledgeGraphConfig(name="#KG", role="KG", vector_store=None),  # no embeddings
    )
    kg = system.proxy_ask(addr, KnowledgeGraphActor)

    kg.update_graph(ManageGraph(
        create_entities=all_entities,
        create_relations=all_relations,
    ))

    view = kg.get_graph(GetGraphQuery())          # view.entities, view.relations
    if len(view.entities) != len(all_entities):
        raise RuntimeError(f"entities: sent {len(all_entities)}, graph holds {len(view.entities)}")
    if len(view.relations) != len(all_relations):
        raise RuntimeError(f"relations: sent {len(all_relations)}, graph holds {len(view.relations)}")

    print(kg.search(SearchQuery(query="Liverpool", mode="keyword")))
    print(kg.search(SearchQuery(query="Liverpool", mode="keyword", include_neighbors=True, find_paths=True)))

finally:
    system.shutdown()

"""Deterministic checks for the football knowledge graph.

No API key, no network, no model. Two layers:

  1. graph construction, asserted against what the Premier League actually did;
  2. retrieval, asserting the three behaviours that misled the agent during
     development, so that a change in any of them is noticed.

Run with `pytest test_kg_build.py`, or with `python test_kg_build.py` if pytest
is not installed.
"""

from collections import Counter, defaultdict
from pathlib import Path

import kg_build

DATA_DIR = Path(__file__).parent / "football_data"

KEEP_COLS = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'HTHG',
             'HTAG', 'HTR', 'Referee', 'HS', 'AS', 'HST', 'AST', 'HF', 'AF',
             'HC', 'AC', 'HY', 'AY', 'HR', 'AR']

# Real results, not values copied from this code's output.
CHAMPIONS = {
    '2017-18': 'Man City',
    '2018-19': 'Man City',
    '2019-20': 'Liverpool',
    '2020-21': 'Man City',
    '2021-22': 'Man City',
    '2022-23': 'Man City',
    '2023-24': 'Man City',
    '2024-25': 'Liverpool',
    '2025-26': 'Arsenal',
}

COMPLETE_SEASON_MATCHES = 380
knowledge_graph_drawn = None



def season_counts_from_csv():
    """(completed, current) counted from the files, not from the graph."""
    rows = [sum(1 for _ in data_file.open()) - 1 for data_file in DATA_DIR.glob('*.csv')]
    return (sum(n == COMPLETE_SEASON_MATCHES for n in rows),
            sum(0 < n < COMPLETE_SEASON_MATCHES for n in rows))


def graph():
    """Entities and relations, built once for the whole run."""
    global knowledge_graph_drawn
    if knowledge_graph_drawn is None:
        knowledge_graph_drawn = kg_build.get_entities_from_csv(
                kg_build.load_data(DATA_DIR),
                KEEP_COLS
                )
    return knowledge_graph_drawn


# --- layer 1: graph construction -------------------------------------------

def test_totals():
    entities, relations = graph()
    # for each past season there are 20 relations due to the presence of a team in the league,
    # 3 relations for relegated teams and one relation for the team that won that season
    # in the current season there are only 20 relations for the current position of each team
    nb_completed_seasons, nb_incomplete_seasons = season_counts_from_csv()
    assert len(relations) == 24 * nb_completed_seasons + 20 * nb_incomplete_seasons


def test_relation_types():
    # The totals alone do not catch a season moving between types: 180 + 20 is
    # also 200. Assert the breakdown.
    _, relations = graph()
    nb_completed_seasons, nb_incomplete_seasons = season_counts_from_csv()
    assert Counter(relation.relation_type for relation in relations) == Counter(
        finished_in=20*nb_completed_seasons, currently_in=20*nb_incomplete_seasons,
        relegated_in=3*nb_completed_seasons, champions_in=nb_completed_seasons)



def test_entity_types_and_roots():
    entities, _ = graph()
    nb_completed_seasons, nb_incomplete_seasons = season_counts_from_csv()
    nb_season_entities = len([entity for entity in entities if entity.entity_type=='Season'])
    assert nb_season_entities == nb_completed_seasons + nb_incomplete_seasons
    assert all(entity.is_root for entity in entities if entity.entity_type == 'Season')
    assert not any(entity.is_root for entity in entities if entity.entity_type == 'Team')


def test_no_orphans_and_no_dangling_references():
    entities, relations = graph()
    named = {e.name for e in entities}
    used = {r.from_entity for r in relations} | {r.to_entity for r in relations}
    assert named - used == set(), 'entity in no relation'
    assert used - named == set(), 'relation referring to an unknown entity'


def test_champions_match_reality():
    _, relations = graph()
    won = {r.to_entity: r.from_entity for r in relations
           if r.relation_type == 'champions_in'}
    completed = {r.to_entity: r.from_entity for r in relations
           if r.relation_type == 'finished_in'}
    assert CHAMPIONS.items() <= won.items() and len(won) == len(completed)


def test_each_completed_season_is_complete():
    _, relations = graph()
    each_season = defaultdict(Counter)
    for relation in relations:
        each_season[relation.to_entity][relation.relation_type] += 1
    for season in CHAMPIONS:
        # loop over the seasons of the CHAMPIONS dictionary
        # check whether the league has 20 teams, 3 relegated teams and 1 winning team
        assert each_season[season] == Counter(finished_in=20, relegated_in=3,
                champions_in=1), season


def test_current_season_claims_nothing_it_cannot_know():
    _, relations = graph()
    _, nb_incomplete_seasons = season_counts_from_csv()
    season_in_progress = {relation.to_entity for relation in relations
            if relation.relation_type == 'currently_in'}
    assert len(season_in_progress) == nb_incomplete_seasons
    for relation in relations:
        if relation.to_entity in season_in_progress:
            assert relation.relation_type == 'currently_in', f'{relation.relation_type} on {relation.to_entity}'


def test_points_are_possible():
    entities, relations = graph()
    season_entities = [entity for entity in entities if entity.entity_type=='Season']
    for relation in relations:
        for season in season_entities:
            nb_teams = len([entity for entity in entities if entity.entity_type=='Team' and relation.to_entity==season.name])
            if nb_teams == 0:
                continue
            elif relation.relation_type == 'finished_in':
                points = int(relation.description.split(' points')[0].split()[-1])
                assert points <= 6*(nb_teams-1), relation.description   # 38 matches at 3 points
            #elif relation.relation_type == 'currently_in':
            #    points = int(relation.description.split(' points')[0].split()[-1])
            #    nb_matches = int(relation.description.split(' points')[0].split()[-1])
            #    assert points <= 3*nb_matches, relation.description   # 3 points per match played


# --- layer 2: retrieval ------------------------------------------------------

def test_retrieval_behaviour():
    """The three behaviours that made the agent report missing data."""
    from akgentic.core import ActorSystem
    from akgentic.tool.knowledge_graph import KnowledgeGraphTool
    from akgentic.tool.knowledge_graph.kg_actor import (
        KnowledgeGraphActor, KnowledgeGraphConfig,
    )
    from akgentic.tool.knowledge_graph.models import ManageGraph, SearchQuery

    entities, relations = graph()
    system = ActorSystem()
    try:
        addr = system.createActor(
            KnowledgeGraphActor,
            config=KnowledgeGraphConfig(name='#KGTest', role='KG', vector_store=None),
        )
        kg = system.proxy_ask(addr, KnowledgeGraphActor)
        kg.update_graph(ManageGraph(create_entities=entities, create_relations=relations))

        # 1. Keyword search matches the whole phrase, so a sentence finds nothing.
        #    This is why the agent prompt insists on single entity names.
        assert kg.search(SearchQuery(query='Liverpool points this season',
                                     mode='keyword')).hits == []
        assert kg.search(SearchQuery(query='Liverpool', mode='keyword')).hits

        # 2. search_top_k must exceed a club's relation count or answers truncate.
        liverpool = [r for r in relations if r.from_entity == 'Liverpool']
        assert len(liverpool) >= 12
        deep = kg.search(SearchQuery(query='Liverpool', mode='keyword', top_k=40))
        assert len(deep.hits) > len(liverpool)+1

        # 3. The formatter prints relation shapes and drops their descriptions,
        #    which is why get_graph is exposed on TOOL_CALL. When this assertion
        #    starts failing, akgentic has fixed it and the workaround can go.
        text = KnowledgeGraphTool._format_search_result(deep)
        assert 'Liverpool' in text
        assert '99 points' not in text
    finally:
        system.shutdown()


if __name__ == '__main__':
    failed = 0
    for name, case in sorted(globals().items()):
        if name.startswith('test_') and callable(case):
            try:
                case()
                print(f'pass  {name}')
            except Exception as exc:
            #except AssertionError as exc:
                failed += 1
                print(f'FAIL  {name}: {exc}')
    raise SystemExit(failed)

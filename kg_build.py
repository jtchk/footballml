
# load packages to load data and create usable dataframe
from akgentic.tool.knowledge_graph.models import EntityCreate, RelationCreate
import pandas as pd

# load the csv files in the football_data/ directory
# the csv file name must match the format <championship>_results_<year>.csv
def load_data(directory):
    """Read every `<championship>_results_<year>.csv` in `directory`.

    Returns a dict keyed by (championship, year), in filename order, mapping to
    the raw DataFrame of that file. The year is the one in the filename, which is
    the season's starting year; season labels themselves come from the dates.
    """
    import re
    from pathlib import Path

    data_file_template = re.compile(r"^(?P<championship>.+)_results_(?P<year>\d{4})\.csv$")
    data = {}
    for path in sorted(Path(directory).glob("*.csv")):
        match = data_file_template.match(path.name)
        if match is None:
            raise ValueError(f"{path.name} is not <championship>_results_<year>.csv")
        data[(match["championship"], int(match["year"]))] = pd.read_csv(path)
    if not data:
        raise ValueError(f"no <championship>_results_<year>.csv files in {directory}")
    return data


# one row per team per match (home view + away view), neutral gf/ga schema
def side(df, team, opp, season, gf, ga, shots, sot, venue, pts_map):
    s = df.rename(columns={team:'team', opp:'opponent', season:'season', gf:'gf', ga:'ga',
                           shots:'shots', sot:'sot'})[
        ['match_id','Date','team','season','gf','ga','shots','sot','FTR']].copy()
    s['points'] = s['FTR'].map(pts_map)
    s['venue'] = venue
    return s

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


def get_entities_from_csv(dict_csv, keep_cols):


    # keep only the relevant columns of each dataframe
    data_dict_short = {}
    for year, df in dict_csv.items():
        data_dict_short[year] = df.loc[:, keep_cols]

    total_df = pd.concat(data_dict_short.values())

    # dates + order + id to merge back
    total_df['Date'] = pd.to_datetime(total_df['Date'], dayfirst=True)
    total_df = total_df.sort_values('Date').reset_index(drop=True)
    total_df['match_id'] = total_df.index


    # add empty season column
    total_df['Season'] = ""
    total_df = total_df.apply(get_season, axis='columns')


    home = side(total_df, 'HomeTeam','AwayTeam','Season','FTHG','FTAG','HS','HST','H', {'H':3,'D':1,'A':0})
    away = side(total_df, 'AwayTeam','HomeTeam','Season','FTAG','FTHG','AS','AST','A', {'A':3,'D':1,'H':0})
    long = pd.concat([home, away]).sort_values(['team','Date'])


    # now we have access to the points per game, the end-of-season standing is calculated
    # the goal difference is also computed
    long_added_points = (long.groupby(['season', 'team'], as_index=False).agg(played=('match_id', 'size'), points=('points', 'sum'), gf=('gf', 'sum'), ga=('ga', 'sum')))
    long_added_points['gd'] = long_added_points.gf - long_added_points.ga
    end_of_seasons = long_added_points.sort_values(['season', 'points', 'gd', 'gf'], ascending=[True, False, False, False])
    end_of_seasons['rank'] = end_of_seasons.groupby('season').cumcount() + 1

    matches_played = end_of_seasons.groupby('season').agg(n_teams=('team', 'size'), played=('played', 'max'))
    incomplete_seasons = matches_played.index[matches_played.played < 2 * (matches_played.n_teams - 1)].values

    # create team entities from the dataframe
    team_entities = [EntityCreate(name=team, entity_type="Team", description=f"Premier League team {team}") for team in end_of_seasons['team'].unique()]

    # create season entities from the dataframe
    # that includes the winner and the relegated teams for past season
    # or the current team in 1st place and the three teams at the bottom of the league
    seasons = end_of_seasons['season'].unique()
    season_entities = []
    for season in seasons:
        end_of_season = end_of_seasons.loc[end_of_seasons['season']==season]

        win_team = end_of_season.loc[end_of_season['rank']==1].team.iloc[0]
        relegated_teams = end_of_season.loc[end_of_season['rank']>=18]
        relegated_teams = ', '.join(relegated_teams.team)

        if season in incomplete_seasons:
            matches = int(end_of_season.loc[end_of_season['rank']==1].played.iloc[0])
            season_entities.append(EntityCreate(name=season, entity_type="Season", description=f"Premier League season {season} when {win_team} is currently in 1st place and the three teams in the relegation places are {relegated_teams} after {matches} of 38 matches played.", is_root=True))
        else:
            season_entities.append(EntityCreate(name=season, entity_type="Season", description=f"Premier League season {season} when {win_team} won the title and the three relegated teams were {relegated_teams}.", is_root=True))

    # create winning team relations for each season
    winners = end_of_seasons.loc[end_of_seasons['rank'] == 1]
    win_relations = [RelationCreate(from_entity=team, to_entity=season,
        relation_type="champions_in", description=f"{team} won the Premier League title of the {season} season !") for team, season in list(zip(winners.team, winners.season)) if season not in incomplete_seasons]

    # create relegated teams relations for each season
    relegates = end_of_seasons.loc[end_of_seasons['rank'] >= 18]
    relegation_relations = [RelationCreate(from_entity=team, to_entity=season,
        relation_type="relegated_in", description=f"{team} was relegated in the Premier League season {season} (finished 18th or below).") for team, season in list(zip(relegates.team, relegates.season)) if season not in incomplete_seasons]

    # create Champions League qualified teams relations for each season
    #cl_qualifiers = end_of_seasons.loc[end_of_seasons['rank'] <= 4]
    #cl_qual_relations = [RelationCreate(from_entity=team, to_entity=season,
    #    relation_type="qualified_for_CL_in", description=f"{team} qualified automatically for the Champions League next season (finished 4th or above).") for team, season in list(zip(cl_qualifiers.team, cl_qualifiers.season)) if season not in incomplete_seasons]


    # create team ranking relations for past seasons
    # it includes final points, goals scored, goals against and goal difference for past seasons
    finish_relations = [RelationCreate(from_entity=team, to_entity=season,
        relation_type="finished_in", description=f"{team} finished the {season} season in the position {rank} out of 20 with {points} points (goal diff.={gd}, goals for={gf}, goals ag.={ga}).") for team, season, rank, points, gd, gf, ga in zip(list(end_of_seasons.team), list(end_of_seasons.season), list(end_of_seasons['rank']), list(end_of_seasons.points), list(end_of_seasons.gd), list(end_of_seasons.gf), list(end_of_seasons.ga)) if season not in
        incomplete_seasons]

    # create team ranking relations for current season
    # it includes current points, goals scored, goals against and goal difference for current season
    current_relations = [RelationCreate(from_entity=team, to_entity=season,
        relation_type="currently_in", description=f"{team} is currently in position {rank} out of 20 with {points} points (goal diff.={gd}, goals for={gf}, goals ag.={ga}) for the current {season} season.") for team, season, rank, points, gd, gf, ga in zip(list(end_of_seasons.team), list(end_of_seasons.season), list(end_of_seasons['rank']), list(end_of_seasons.points), list(end_of_seasons.gd), list(end_of_seasons.gf), list(end_of_seasons.ga)) if season in
        incomplete_seasons]

    all_entities = team_entities+season_entities
    all_relations = win_relations+relegation_relations+finish_relations+current_relations
    #all_relations = win_relations+relegation_relations+finish_relations+current_relations+cl_qual_relations

    # return the list of entities and relations
    return all_entities, all_relations

# ----------------------------------------------------------------------
# Drawing readable slices of the graph as Graphviz DOT (and SVG if `dot` exists)
# ----------------------------------------------------------------------

season_colour = "#1f3a5f"
team_colour = "#4a7ba7"
edge_colour = "#888888"
highlight_colour = "#b03030"


def _esc(text):
    return text.replace('"', '\\"')


def _rank_from(description):
    """Pull the rank out of a finished_in / currently_in description, else None."""
    for marker in ("the position ", "position "):
        if marker in description:
            tail = description.split(marker, 1)[1].split()[0]
            if tail.isdigit():
                return int(tail)
    return None


def _write_dot(lines, name, out_dir):
    """Render the DOT source to <out_dir>/<name>.png, keeping no .dot behind.

    Falls back to leaving the .dot in place if the `dot` binary is unavailable.
    """
    import os
    import shutil
    import subprocess
    import tempfile

    os.makedirs(out_dir, exist_ok=True)
    source = "\n".join(lines) + "\n"

    if not shutil.which("dot"):
        fallback = os.path.join(out_dir, f"{name}.dot")
        with open(fallback, "w", encoding="utf-8") as handle:
            handle.write(source)
        print(f"wrote {fallback} (install graphviz to render it to PNG)")
        return

    png = os.path.join(out_dir, f"{name}.png")
    with tempfile.NamedTemporaryFile("w", suffix=".dot", delete=False,
                                     encoding="utf-8") as handle:
        handle.write(source)
        tmp = handle.name
    try:
        subprocess.run(["dot", "-Tpng", "-Gdpi=150", tmp, "-o", png], check=True)
    finally:
        os.unlink(tmp)
    print(f"wrote {png}")



def draw_season(relations, season, out_dir, name=None):
    """One season: its twenty clubs, ordered by finishing position."""
    name = name or f"season_{season}"
    edges = [r for r in relations
             if r.to_entity == season
             and r.relation_type in ("finished_in", "currently_in")]
    if not edges:
        raise ValueError(f"no relations found for season {season!r}")

    titles = {r.from_entity for r in relations
              if r.to_entity == season and r.relation_type == "champions_in"}
    relegated = {r.from_entity for r in relations
                 if r.to_entity == season and r.relation_type == "relegated_in"}

    lines = [
        "digraph season {",
        "  rankdir=LR;",
        '  bgcolor="white";',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
        '  edge [fontname="Helvetica", fontsize=8];',
        f'  "{_esc(season)}" [shape=ellipse, fillcolor="{season_colour}", '
        f'fontcolor="white", fontsize=14];',
    ]
    for r in sorted(edges, key=lambda r: _rank_from(r.description or "") or 99):
        rank = _rank_from(r.description or "")
        label = f"{rank}. {r.from_entity}" if rank else r.from_entity
        if r.from_entity in titles:
            fill, font = highlight_colour, "white"
        elif r.from_entity in relegated:
            fill, font = "#d8d8d8", "black"
        else:
            fill, font = team_colour, "white"
        lines.append(f'  "{_esc(r.from_entity)}" [label="{_esc(label)}", '
                     f'fillcolor="{fill}", fontcolor="{font}"];')
        lines.append(f'  "{_esc(r.from_entity)}" -> "{_esc(season)}" '
                     f'[color="{edge_colour}"];')
    lines.append("}")
    _write_dot(lines, name, out_dir)


def draw_club(relations, club, out_dir, name=None):
    """One club across every season it appears in, with its position each time."""
    name = name or f"club_{club.lower().replace(' ', '_')}"
    edges = [r for r in relations if r.from_entity == club]
    if not edges:
        raise ValueError(f"no relations found for club {club!r}")

    lines = [
        "digraph club {",
        "  rankdir=LR;",
        '  bgcolor="white";',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
        '  edge [fontname="Helvetica", fontsize=9];',
        f'  "{_esc(club)}" [shape=ellipse, fillcolor="{season_colour}", '
        f'fontcolor="white", fontsize=14];',
    ]
    for r in sorted(edges, key=lambda r: r.to_entity):
        rank = _rank_from(r.description or "")
        if r.relation_type == "champions_in":
            label, colour = "champions", highlight_colour
        elif r.relation_type == "relegated_in":
            label, colour = "relegated", "#707070"
        elif rank:
            label, colour = f"{rank} of 20", edge_colour
        else:
            label, colour = r.relation_type, edge_colour
        lines.append(f'  "{_esc(r.to_entity)}" [fillcolor="{team_colour}", fontcolor="white"];')
        lines.append(f'  "{_esc(club)}" -> "{_esc(r.to_entity)}" '
                     f'[label="{_esc(label)}", color="{colour}", fontcolor="{colour}"];')
    lines.append("}")
    _write_dot(lines, name, out_dir)



def draw_interactive(entities, relations, out_dir, name="graph"):
    """Write <out_dir>/<name>.html: the whole graph, explorable in a browser.

    The static slices answer "what did this season look like"; this answers
    "what is in the graph at all". Node and edge descriptions are both on hover,
    which also makes visible the asymmetry search has: entity descriptions carry
    facts the model reads, relation descriptions carry facts it only sees via
    get_graph.
    """
    import json
    import os

    champions = {r.from_entity for r in relations if r.relation_type == "champions_in"}
    in_progress = {r.to_entity for r in relations if r.relation_type == "currently_in"}

    nodes = []
    for entity in entities:
        if entity.entity_type == "Season":
            colour = highlight_colour if entity.name in in_progress else season_colour
            shape, size = "ellipse", 22
        else:
            colour = highlight_colour if entity.name in champions else team_colour
            shape, size = "dot", 14
        nodes.append({"id": entity.name, "label": entity.name, "shape": shape,
                      "size": size, "color": colour, "group": entity.entity_type,
                      "title": entity.description})

    edges = [{"from": r.from_entity, "to": r.to_entity, "label": r.relation_type,
              "group": r.relation_type, "title": r.description,
              "color": highlight_colour if r.relation_type == "champions_in" else edge_colour}
             for r in relations]

    payload = json.dumps({"nodes": nodes, "edges": edges}).replace("<", "\\u003c")
    types = sorted({r.relation_type for r in relations})
    boxes = "".join(
        f'<label><input type="checkbox" class="rel" value="{t}" checked> {t}</label>'
        for t in types)

    html = f"""<!DOCTYPE html>
<meta charset="utf-8"><title>footballml knowledge graph</title>
<script src="https://cdn.jsdelivr.net/npm/vis-network@9.1.9/dist/vis-network.min.js"></script>
<style>
 body {{ margin:0; font:14px Helvetica, Arial, sans-serif; color:#222; }}
 #bar {{ padding:8px 12px; background:{season_colour}; color:#fff; display:flex;
        gap:16px; align-items:center; flex-wrap:wrap; }}
 #bar label {{ font-size:12px; }}
 #bar input[type=text] {{ padding:3px 6px; border:0; border-radius:3px; }}
 #net {{ height:calc(100vh - 150px); }}
 #info {{ height:70px; padding:8px 12px; background:#f4f4f4; overflow:auto;
         border-top:1px solid #ddd; font-size:13px; }}
</style>
<div id="bar">
  <strong>footballml</strong>
  <span>{len(nodes)} entities, {len(edges)} relations</span>
  {boxes}
  <input type="text" id="find" placeholder="filter by name">
  <label><input type="checkbox" id="freeze"> freeze layout</label>
</div>
<div id="net"></div>
<div id="info">Click a node or an edge to read its description.</div>
<script>
const data = {payload};
const allNodes = new vis.DataSet(data.nodes);
const allEdges = new vis.DataSet(data.edges);
const network = new vis.Network(document.getElementById("net"),
  {{nodes: allNodes, edges: allEdges}},
  {{
    edges: {{font: {{size: 9, color: "#666", strokeWidth: 3}},
             arrows: {{to: {{enabled: true, scaleFactor: 0.6}}}},
             smooth: {{type: "continuous"}}}},
    nodes: {{font: {{size: 12, color: "#222"}}}},
    physics: {{barnesHut: {{gravitationalConstant: -8000, springLength: 150}},
               stabilization: {{iterations: 300}}}},
    interaction: {{hover: true, tooltipDelay: 120}}
  }});

function apply() {{
  const keep = new Set([...document.querySelectorAll(".rel:checked")].map(b => b.value));
  const text = document.getElementById("find").value.toLowerCase();
  allEdges.forEach(e => allEdges.update({{id: e.id, hidden: !keep.has(e.group)}}));
  allNodes.forEach(n => allNodes.update({{
    id: n.id, hidden: text !== "" && !n.id.toLowerCase().includes(text)
  }}));
}}
document.querySelectorAll(".rel").forEach(b => b.addEventListener("change", apply));
document.getElementById("find").addEventListener("input", apply);
document.getElementById("freeze").addEventListener("change", e =>
  network.setOptions({{physics: {{enabled: !e.target.checked}}}}));

const info = document.getElementById("info");
network.on("click", params => {{
  if (params.nodes.length) {{
    const n = allNodes.get(params.nodes[0]);
    info.textContent = n.title;
  }} else if (params.edges.length) {{
    const e = allEdges.get(params.edges[0]);
    info.textContent = e.title || "(this relation has no description)";
  }} else {{
    info.textContent = "Click a node or an edge to read its description.";
  }}
}});
</script>
"""

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.html")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(html)
    print(f"wrote {path}")
    return path




if __name__ == '__main__':

    # Load packages to generate the knowledge graph
    from akgentic.core import ActorSystem, Orchestrator, BaseConfig
    from akgentic.tool.knowledge_graph.kg_actor import KnowledgeGraphActor, KnowledgeGraphConfig
    from akgentic.tool.knowledge_graph.models import (
        ManageGraph,
        GetGraphQuery,
        SearchQuery,
    )

    # load csv files of football games by year
    data_dict = {}
    years_range = range(2017, 2027)
    for year in years_range:
        data_file = f'football_data/premier_league_results_{year}.csv'
        data_dict[str(year)] = pd.read_csv(data_file)


    # keep only relevant informations from dataframes (remove betting odds)
    rel_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'HTHG',
           'HTAG', 'HTR', 'Referee', 'HS', 'AS', 'HST', 'AST', 'HF', 'AF', 'HC',
           'AC', 'HY', 'AY', 'HR', 'AR']

    # define entities and relations
    all_entities, all_relations = get_entities_from_csv(data_dict, rel_cols)

    # Start the system of the team
    system = ActorSystem()

    try:
        # create the orchestrator
        orchestrator_addr = system.createActor(
            Orchestrator, config=BaseConfig(name="@Orchestrator", role="Orchestrator"),
        )
        orchestrator_proxy = system.proxy_ask(orchestrator_addr, Orchestrator)

        # create the knwoledge graph actor proxy
        kg_actor_addr = orchestrator_proxy.createActor(
            KnowledgeGraphActor,
            config=KnowledgeGraphConfig(name="#KG", role="KG", vector_store=None),  # no embeddings
        )
        kg_actor_proxy = system.proxy_ask(kg_actor_addr, KnowledgeGraphActor)

        # update the knowledge graph with generated entities and relations
        kg_actor_proxy.update_graph(ManageGraph(
            create_entities=all_entities,
            create_relations=all_relations,
        ))

        # view the updated knowledge graph
        view = kg_actor_proxy.get_graph(GetGraphQuery())          # view.entities, view.relations

        # raise errors if the number of entities and relations do not match
        if len(view.entities) != len(all_entities):
            raise RuntimeError(f"entities: sent {len(all_entities)}, graph holds {len(view.entities)}")
        if len(view.relations) != len(all_relations):
            raise RuntimeError(f"relations: sent {len(all_relations)}, graph holds {len(view.relations)}")

        # display graph about the 2024-25 season and about Liverpool
        print('Raw output of a \'2024-25\' season and a \'Liverpool\' keyword search: \n')
        print(kg_actor_proxy.search(SearchQuery(query="2024-25", mode="keyword")))
        print(kg_actor_proxy.search(SearchQuery(query="Liverpool", mode="keyword")))

        # draw two readable slices of the graph that was just built
        graph_dir = "graph_pictures"
        print(f'\nDraw the graphs of the two searches in {graph_dir} directory.')
        draw_interactive(view.entities, view.relations, graph_dir)
        draw_season(view.relations, "2024-25", graph_dir)
        draw_club(view.relations, "Liverpool", graph_dir)

    finally:
        system.shutdown()

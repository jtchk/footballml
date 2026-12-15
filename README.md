# footballml

A knowledge graph of ten Premier League seasons, queried by an LLM agent.

The data is public match results from football-data.co.uk, 2017-18 to 2026-27. The graph is built
deterministically from those files; the agent answers questions from the graph rather than from
what the model happens to remember about football.

## What is here

| File | What it does |
|---|---|
| `kg_build.py` | Builds the graph from the CSVs, draws two slices of it, and runs two searches against it. Standalone, no API key needed. |
| `kg_agent.py` | The `AgentCard`: the agent's name, role, prompt, model and tools. |
| `main.py` | Builds the graph, creates the agent, and asks it questions from the command line. Needs an Anthropic key. |
| `footballml.ipynb` | Data exploration notebook, the origin of the project. |
| `graph_pictures/` | Generated slices of the graph, written by `kg_build.py`. Gitignored. |
| `football_data_uk/` | Ten season files, one per season, 3,520 matches. |

## The graph

44 entities and 236 relations, all derived from the data rather than hardcoded:

- **34 Team entities**, every club appearing in any of the ten seasons.
- **10 Season entities**, 2017-18 to 2026-27, flagged `is_root=True` as the graph's entry points.
- **200 `finished_in` relations**, one per team per completed season, each carrying rank, points,
  goal difference, goals for and goals against in its description.
- **27 `relegated_in`** and **9 `champions_in`** relations, emitted from the standings.

The season in progress is handled separately: 2026-27 carries only `currently_in` relations, whose
descriptions say the position is current after N of 38 matches rather than final. No champion and
no relegations are asserted for a season that is still being played.

Searches run in keyword mode with the vector store switched off, so the graph needs no embedding
model, no OpenAI key and no network access.

## Pictures

`kg_build.py` draws two slices of the graph it has just built, into `graph_pictures/`:

- **A season**, its twenty clubs ordered by finishing position, champions in red and the relegated
  three in grey.
- **A club**, across every season it appears in, each edge labelled with that season's position.

Both read from `view.relations`, the graph read back out of the actor rather than the lists that
were sent to it, so a picture shows what the graph actually holds. A dropped relation would show up
as a missing edge.

Only slices are drawn, never the whole thing: 44 nodes and 236 edges in one picture is an
unreadable hairball. The functions take any season or club, so `draw_season(view.relations,
"2026-27", "graph_pictures")` gives the season in progress with its current positions.

## Architecture

Three objects, each knowing only the next:

- **`#KnowledgeGraphTool`**, a `KnowledgeGraphActor`, holds the graph. No LLM. It exposes
  `update_graph`, `get_graph` and `search_graph`, and is created as a child of the orchestrator
  under a fixed name so that every agent on the team shares one graph rather than a copy each.
- **`KnowledgeGraphTool`**, the tool card, holds a proxy to that actor and turns it into callable
  functions. What the model sees is a function name, a signature and a docstring.
- **`@KnowledgeGrapher`**, a `BaseAgent`, holds those functions. It has no football data at all.

The graph is the ground truth and the agent is the interface to it. Nothing is persisted: the graph
lives in memory for the lifetime of the process, so `main.py` rebuilds it on each run.

## Running it

```
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "akgentic-framework[all-extras]==2.17.0"
export ANTHROPIC_API_KEY="sk-ant-..."     # or put it in .env, which is gitignored
python kg_build.py                        # build, draw, search; no key needed
python main.py                            # build, then ask questions interactively
```

## Checks

`kg_build.py` asserts the graph it built against what it sent, 44 entities and 236 relations, and
raises rather than printing on a mismatch. The season labels are cross-checked against the label
each file implies, which is what caught two earlier bugs: August fixtures falling through a month
comparison, and the 2019-20 season running to July 2020 after the pandemic suspension.

Figures worth verifying any rebuild against: Man City champions in 2017-18 with 100 points,
Liverpool 2019-20 with 99, Liverpool 2024-25 with 84, Arsenal 2025-26 with 85. Every completed
season has exactly 380 matches and 20 teams, and every team 38 matches.

## Next steps

**A predictor actor.** The graph answers what happened; it says nothing about what will happen. Two
models belong behind one actor: a win/draw/loss classifier and a score regressor. The actor would
hold the fitted model in its own memory, loaded in `on_start`, never in serialisable state, since an
estimator cannot be serialised into an actor's published state. A `PredictorTool(ToolCard)` would
expose `predict_match(home_team, away_team)` to the model, with the actor proxy captured in the
closure, exactly as the knowledge-graph card does.

The agent would then hold two tools and route between them by question type: results questions to
the graph, prediction questions to the predictor. Keeping the predictor as a separate actor means
its model can be retrained and swapped without touching the agent.

The modelling itself has to be done properly before any of that is worth wiring up: a temporal
split rather than a random one, rolling form features computed with `shift(1)` before the rolling
window so no future information leaks into a match's own features, and comparison against two
baselines, always predicting a home win, which lands around 43 to 46 percent, and the odds-implied
probabilities in the source files. A classifier that cannot beat those is not a model, it is a
restatement of the base rate.

**Read-only by configuration.** The agent currently receives `update_graph` among its tools and
should not. `KnowledgeGraphTool(read_only=True)` gates writing while leaving reading intact, which
both protects a verified graph from a wrong tool call and removes a schema from the context window
on every turn.

**Structured answers.** `act()` returns whatever type it is given, and `main.py` asks for `str`.
A small pydantic model with the answer and the seasons it drew on would make grounding checkable
rather than asserted.

**Persistence.** Rebuilding the graph on every run costs about twenty seconds. A store backend, or
a dump and reload, would make startup instant and let the graph outlive the process.

**More of the data.** The CSVs carry shots, shots on target, fouls, corners and cards, which the
`long` frame already computes per team per match. None of it is in the graph yet.

**More competitions.** football-data.co.uk publishes the same column format for the rest of the
English pyramid, the Championship, League One, League Two and the National League, and for the other
major European leagues. Two things make that more than a bulk import. Promotion and relegation link
the English divisions, so a club's `finished_in` relations would span competitions and the graph
could answer where a team went after going down, which a single-division graph cannot. And once
several leagues are in, competition becomes an entity in its own right rather than an assumption
baked into every relation, which is the point at which the schema has to be designed rather than
inferred. Season labels and tie-break rules also differ between countries, so the file-derived
labelling would need checking per competition rather than being reused.

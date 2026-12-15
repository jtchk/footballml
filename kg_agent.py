
# Load packages to generate the knowledge graph actor
from akgentic.core import AgentCard
from akgentic.llm import ModelConfig, PromptTemplate
from akgentic.llm.config import RuntimeConfig, RunUsageLimits
from akgentic.agent import AgentConfig
from akgentic.tool.knowledge_graph import KnowledgeGraphTool
# packages needed
from akgentic.tool.core.channels import Channels
from akgentic.tool.knowledge_graph.kg_tool import GetGraph

knowledge_graph_actor_card = AgentCard(
        description = "Knowledge graph generator",
        #skills="",
        agent_class="akgentic.agent.BaseAgent",
        config=AgentConfig(
            name="@KnowledgeGrapher",
            role="KnowledgeGrapher",
            prompt=PromptTemplate(
                template="You are an helpful parser of knowledge graphs. Answer user queries using the knowledge graph generated from ten Premier League seasons. Search with a single entity name, a club such as Liverpool or a season such as 2026-27, never a sentence or a combination, because keyword search matches the whole phrase. For any question about points, goal difference or exact standing, call get_graph rather than search_graph, because search returns only the shape of relations and not their content.",
            ),
            model_cfg=ModelConfig(provider="anthropic", model="claude-sonnet-5"),
            run_usage_limits=RunUsageLimits(run_request_limit=20, total_token_limit=200000),
            runtime_cfg=RuntimeConfig(),
            tools=[KnowledgeGraphTool(vector_store=False, read_only=True, search_top_k=40,
                get_graph=GetGraph(expose={Channels.COMMAND, Channels.TOOL_CALL},
                    instructions=(
                    "Return the whole graph, entity and relation descriptions included. "
                    "Use this for any question about points, goal difference, goals scored "
                    "or exact position: search_graph returns only relation shapes, not their "
                    "content.")),
                    )],

        ),
)


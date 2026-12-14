
# Load packages to generate the knowledge graph actor
from akgentic.core import AgentConfig
from akgentic.agent import AgentCard
from akgentic.llm import ModelConfig, PromptTemplate
from akgentic.llm.config import RuntimeConfig, RunUsageLimits
from akgentic.tool.knowledge_graph import KnowledgeGraphTool

knowledge_graph_actor_card = AgentCard(
        description = "Knowledge graph generator",
        #skills="",
        agent_class="akgentic.agent.BaseAgent",
        config=AgentConfig(
            name="@KnowledgeGrapher",
            role="KnowledgeGrapher",
            prompt=PromptTemplate(
                template="You are an helpful generator of knowledge graphs. Draw the knowledge graph with entities and relations given as input.",
            ),
            model_config=ModelConfig(provider="anthropic", model="claude-sonnet-5"),
            run_usage_limits=RunUsageLimits(run_request_limit=20, total_token_limit=200000),
            runtime_cfg=RuntimeConfig(),
            tools=KnowledgeGraphTool,
        ),
)


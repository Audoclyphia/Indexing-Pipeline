from mcp.server.fastmcp import FastMCP
import sys

mcp = FastMCP("Indexing Pipeline MCP")

# Pre-load expensive resources to avoid first-call timeout
# print("Pre-loading embedding model...", file=sys.stderr)?
from mcp_test.config import MCPTestConfig
MCPTestConfig.get_embedding_model()
# print("Embedding model loaded.", file=sys.stderr)

# Register tools
from mcp_test.tools.embedding_tools import register as register_embedding_tools
# from mcp_test.tools.semantic_tools import register as register_semantic_tools
from mcp_test.tools.kg_tools import register as register_kg_tools
from mcp_test.tools.cluster_tools import register as register_cluster_tools
# from mcp_test.tools.pipeline_tools import register as register_pipeline_tools

register_embedding_tools(mcp)
# register_semantic_tools(mcp)
register_kg_tools(mcp)
register_cluster_tools(mcp)
# register_pipeline_tools(mcp)

# Register resources
from mcp_test.resources.shema_resources import register as register_resources
register_resources(mcp)

# Register prompts
from mcp_test.prompts.prompts import register as register_prompts
register_prompts(mcp) 
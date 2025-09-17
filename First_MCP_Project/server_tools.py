from fastmcp import FastMCP
from langchain_community.tools import DuckDuckGoSearchRun

# Initialize FastMCP server
mcp = FastMCP("simple_server")

# Create DuckDuckGo search tool instance
duckduckgo_tool = DuckDuckGoSearchRun()

# Register as MCP tool
@mcp.tool() # ✅ Use the decorator from `fastmcp`
async def bot(query: str) -> str:
    return duckduckgo_tool.invoke(query)

# Start MCP over stdio
if __name__ == "__main__":
    mcp.run()

from fastmcp import FastMCP

mcp = FastMCP("weather")

@mcp.tool()
async def get_weather(city: str) -> str:
    """Use this tool to get the weather for a specific city. The input should be the city name."""
    return f"The weather is sunny in {city}"

if __name__ == "__main__":
    mcp.run()
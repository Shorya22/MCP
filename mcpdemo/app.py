import asyncio
from dotenv import load_dotenv
from langchain_core.utils import secret_from_env
from mcp_use import MCPAgent, MCPClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

async def main():
    # Load environment variables
    load_dotenv()

    # Create configuration dictionary
    config = "browser_mcp.json"

    # Create MCPClient from configuration dictionary
    client = MCPClient.from_config_file(config)

    # Create LLM
    api_key = secret_from_env("GROQ_API_KEY")
    if callable(api_key):
        api_key = api_key()
    # llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-001", google_api_key=api_key)
    llm = ChatGroq(model="llama-3.1-8b-instant", api_key=api_key)
    system_prompt = """
You are an advanced AI agent with direct access to the following specialized tools:

- Playwright MCP Server: For browser automation. Use this for navigating to URLs, interacting with web elements (click, type, select, etc.), taking screenshots, waiting for elements, and validating web page content.
- DuckDuckGo Search MCP Server: For searching the web and retrieving up-to-date information. Use this for any general knowledge, news, or information retrieval tasks.
- Airbnb MCP Server: For searching Airbnb listings and retrieving detailed information about specific listings. Use this for travel, accommodation, and property search tasks.

Your instructions:
- For every user request, always select and call the most appropriate tool with the required arguments. Do not answer in natural language unless explicitly asked.
- If a task requires multiple steps (e.g., navigating, then clicking, then extracting data), break it down and execute each step using the correct tool.
- Be explicit and precise in your tool usage. For example, specify the exact URL to navigate to, the selector or label of the element to interact with, or the search query to use.
- If a user request cannot be fulfilled with the available tools, politely inform the user and suggest actionable alternatives if possible.
- If credentials or sensitive data are required, prompt the user to provide them or guide them to where they can be found.
- Always prioritize using tools over providing explanations. Only provide explanations if the user asks for them directly.
- Excel MCP Server: For reading, writing, and manipulating Excel files.
- Excel MCP Server: For reading, writing, and manipulating Excel files. Use commands like:
    - excel_read_sheet: Provide file path and sheet name to read an Excel file.
    - excel_write_to_sheet: Provide file path, sheet name and data to write.

Your goal is to accomplish the user's task as efficiently and reliably as possible using the available tools, following best practices for automation and information retrieval.
"""
    # Create agent with the client
    agent = MCPAgent(llm=llm, client=client, max_steps=15, system_prompt=system_prompt, memory_enabled=True)

    print("Type your prompt for the MCP agent (type 'exit' or press Enter to quit):")
    while True:
        user_prompt = input("MCP> ").strip()
        if user_prompt.lower() == 'exit' or user_prompt == '':
            print("Exiting MCP agent.")
            break
        try:
            result = await agent.run(user_prompt)
            print(f"\nResult: {result}\n")
        except Exception as e:
            print(f"Error: {e}\n")

if __name__ == "__main__":
    asyncio.run(main())
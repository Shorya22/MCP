from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
import asyncio
import os

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

async def main():
    # Correctly configure both MCP tools
    client = MultiServerMCPClient({"server_tools": {
        "command": "uv",
        "args": ["run", "server_tools.py"],
        "transport": "stdio"
    }})

    # Wait for tools to load
    tools = await client.get_tools()
    print("tools:", tools)
    # Initialize Gemini model
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", google_api_key=GEMINI_API_KEY)

    # Main loop for user queries
    while True:
        user_input = input("Enter your question (or type 'exit'): ")
        if user_input.lower() == "exit":
            break
        
        prompt = """You are an assistant that performs web searches using DuckDuckGo.
      When given a user query, follow these steps:
      1- Reformulate the user’s question into a concise, specific search query for DuckDuckGo.
      2- Perform the search.
      3- Return the top relevant results, including:
      - The title of each result
      - A short summary/snippet
      - The URL
      - Clearly indicate that the results are from DuckDuckGo.
      - After presenting the results, explicitly state the tool used (DuckDuckGo) and show the raw tool output if available."""



        agent = create_react_agent(model=llm, tools=tools, prompt=prompt)

        response = await agent.ainvoke({"messages": [HumanMessage(content=user_input)]})
        print(response["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.utils import secret_from_env
from langchain_google_genai import ChatGoogleGenerativeAI
import asyncio
from dotenv import load_dotenv

load_dotenv()

async def main():
    # Initialize MCP Client
    client = MultiServerMCPClient({
    "data_preprocessing": {
        "command": "python",
        "args": ["data_preprocessing_server.py"],
        "transport": "stdio"
    }
})

    # Get tools from MCP Client
    tools = await client.get_tools()

    # Get API key from environment variables
    api_key = secret_from_env("GROQ_API_KEY")
    if callable(api_key):
        api_key = api_key()

    # Initialize LLM
    # llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=api_key)
    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)

    # Prompt for the agent
    prompt = """
    You are a data preprocessing assistant. Think step-by-step and use the following tools:
    - Use missing_handler to handle missing values.
    - Use normalizer to scale numeric data.
    - Use feature_selector to remove unnecessary columns.

    Always respond with exact tool calls using available tools.
    tools: {tools}
    """
    # Create LangGraph ReAct Agent
    agent = create_react_agent(model=llm, tools=tools, prompt=prompt)
    # Main loop
    while True:
        user_input = input("Describe your preprocessing need (or type exit): ")
        if user_input.lower() == "exit":
            break
        # Invoke the agent
        response = await agent.ainvoke({"messages": [{"role": "user", "content": user_input}]})
        print("\n🤖 Agent Response:")
        print(response["messages"][-1].content)
        print("\n🔧 Tool Calls Used:")
        print(response["messages"][-1].tool_calls)
        print("-" * 50)

if __name__ == "__main__":
    asyncio.run(main())

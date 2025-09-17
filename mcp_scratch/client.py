from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.utils import secret_from_env
import asyncio
from dotenv import load_dotenv

load_dotenv()

async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": ["mathserver.py"],
                "transport": "stdio",
            },
            "weather": {
                "command": "python",
                "args": ["weather.py"],
                "transport": "stdio",
            },
        }
    )

    tools = await client.get_tools()

    # Create LLM
    api_key = secret_from_env("GROQ_API_KEY")
    if callable(api_key):
        api_key = api_key()
    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)

    prompt = """
    You are a helpful assistant so think step by step and mandatory use the following tools to answer questions:
    You can use the tools to get the weather or to do math.
    tools: {tools}
    """

    agent = create_react_agent(model=llm, tools=tools, prompt=prompt)

    while True:
        user_input = input("Enter your question: ")
        resp = await agent.ainvoke({"messages": [{"role": "user", "content": user_input}]})
        print(resp["messages"][-1].content)
        print("--------------------------------")
        print(resp["messages"][-1].tool_calls)

        if user_input.lower() == "exit":
            break

if __name__ == "__main__":
    asyncio.run(main())
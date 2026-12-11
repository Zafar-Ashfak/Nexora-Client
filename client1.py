from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
import asyncio

from rich import print

SERVERS = {
    "math": {
        "transport": "stdio",
        "command": "/Users/zafaraftab/.local/bin/uv",
        "args": [
            "run",
            "--project",
            "/Users/zafaraftab/GenAI/MCP-SERVER",
            "fastmcp",
            "run",
            "/Users/zafaraftab/GenAI/MCP-SERVER/math_server.py"
        ]
    }
}

def get_llm():
    return ChatOllama(
        model="qwen3:4b",
        temperature=0
    )


async def main():
    client = MultiServerMCPClient(SERVERS)
    mcp_tools = await client.get_tools()

    named_tools = {
        tool.name : tool for tool in mcp_tools
    }

    llm = get_llm()

    llm_with_tools = llm.bind_tools(mcp_tools)

    print("Ask me anything?")
    prompt = input("You : ")

    response = await llm_with_tools.ainvoke(prompt)

    if not response.tool_calls:
        print(f"LLM Reply: {response.content}")


    tool_call = response.tool_calls[0]
    print(tool_call)


if __name__ == '__main__':
    asyncio.run(main())

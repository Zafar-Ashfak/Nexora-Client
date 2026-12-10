from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
import asyncio

SERVERS = {
    "math" : {
        "transport" : "stdio",
        "command" : "/Users/zafaraftab/.local/bin/uv",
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

    named_tools = {}

    for tool in mcp_tools:
        named_tools[tool.name] = tool

    llm = get_llm()

    llm_with_tools = llm.bind_tools(mcp_tools)

    prompt = "What is the product of 10 and 5"

    response = await llm_with_tools.ainvoke(prompt)
    print(response)



if __name__ == '__main__':
    asyncio.run(main())
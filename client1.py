from langchain_core.messages import HumanMessage, ToolMessage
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
        tool.name: tool for tool in mcp_tools
    }

    llm = get_llm()

    llm_with_tools = llm.bind_tools(mcp_tools)

    print("Ask me anything?")
    prompt = input("You : ")

    response = await llm_with_tools.ainvoke(prompt)

    if not response.tool_calls:
        print(f"LLM Reply: {response.content}")
        return

    messages = [
        HumanMessage(content=prompt),
        response
    ]

    for tool_call in response.tool_calls:
        selected_tool = tool_call["name"]
        selected_tool_args = tool_call["args"]
        selected_tool_id = tool_call["id"]

        tool_result = await named_tools[selected_tool].ainvoke(selected_tool_args)

        # print(f"[green]Tool:[/green] {selected_tool}")
        # print(f"[yellow]Result:[/yellow] {tool_result}")

        tool_message = ToolMessage(content=str(tool_result), tool_call_id=selected_tool_id)

        messages.append(tool_message)

    final_response = await llm.ainvoke(messages)

    print(f"[bold green]LLM Reply:[/bold green] {final_response.content}")


if __name__ == '__main__':
    asyncio.run(main())

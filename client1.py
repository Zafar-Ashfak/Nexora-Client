import asyncio

from fastmcp.client.auth import OAuth
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from rich import print

# OAuth configuration for remote Nexora server
nexora_auth = OAuth(
    mcp_url="https://nexora.fastmcp.app/mcp",
    additional_client_metadata={
        "token_endpoint_auth_method": "none"
    }
)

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
    },

    "nexora": {
        "transport": "streamable_http",
        "url": "https://nexora.fastmcp.app/mcp",
        "auth": nexora_auth
    }
}


def get_llm():
    return ChatOllama(
        model="qwen3:4b",
        temperature=0
    )


async def main():
    client = MultiServerMCPClient(SERVERS)

    # Discover tools from both MCP servers
    mcp_tools = await client.get_tools()

    print("\n[bold green]Connected MCP Tools:[/bold green]")

    for tool in mcp_tools:
        print(f"- {tool.name}")

    named_tools = {
        tool.name: tool for tool in mcp_tools
    }

    llm = get_llm()
    llm_with_tools = llm.bind_tools(mcp_tools)

    print("\n[bold cyan]Ask me anything![/bold cyan]")
    prompt = input("You: ")

    response = await llm_with_tools.ainvoke(prompt)

    if not response.tool_calls:
        print(f"\nLLM Reply: {response.content}")
        return

    messages = [
        HumanMessage(content=prompt),
        response
    ]

    # Execute all requested tool calls
    for tool_call in response.tool_calls:
        selected_tool = tool_call["name"]
        selected_tool_args = tool_call["args"]
        selected_tool_id = tool_call["id"]

        print(f"\n[bold yellow]Calling Tool:[/bold yellow] {selected_tool}")

        tool_result = await named_tools[selected_tool].ainvoke(
            selected_tool_args
        )

        print(f"[bold green]Tool Result:[/bold green] {tool_result}")

        tool_message = ToolMessage(
            content=str(tool_result),
            tool_call_id=selected_tool_id
        )

        messages.append(tool_message)

    # Get the final LLM response after all tools finish
    final_response = await llm.ainvoke(messages)

    print(f"\n[bold cyan]LLM Reply:[/bold cyan] {final_response.content}")


if __name__ == "__main__":
    asyncio.run(main())

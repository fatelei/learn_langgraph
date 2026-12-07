import os
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Optional: uncomment if not set in terminal environment
os.environ["DEEPSEEK_API_KEY"] = "sk-7b2fd92edb284e17aaee000168f640be"

# 1. Define a Custom Tool (Docstring is required—DeepSeek reads it!)
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers together."""
    return a * b

@tool
def get_word_length(word: str) -> int:
    """Return the exact number of characters in a word."""
    return len(word)

@tool
def get_shipping_cost(weight_kg: float) -> float:
    """Calculate shipping cost in USD based on package weight in kg."""
    return weight_kg * 5.0 + 10.0

tools = [multiply, get_word_length, get_shipping_cost]

# 2. Initialize DeepSeek and bind the tools
llm = ChatDeepSeek(model="deepseek-chat", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# 3. Define State
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

# 4. Define Nodes
def call_deepseek(state: AgentState) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# ToolNode is a built-in LangGraph node that automatically executes tool calls
tool_node = ToolNode(tools)

# 5. Build Graph
builder = StateGraph(AgentState)

builder.add_node("agent", call_deepseek)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
# Built-in router: goes to "tools" if llm requested a tool, otherwise goes to END
builder.add_conditional_edges("agent", tools_condition)
# After tools run, ALWAYS loop back to the agent so it can read the tool output
builder.add_edge("tools", "agent")

graph = builder.compile()

# 6. Run the Agent!
result = graph.invoke({
    "messages": [HumanMessage(content="一个包裹重 4 公斤，先帮我算一下它的运费是多少？然后再算一下如果发 3 个这样一模一样的包裹，总运费是多少？")]
})

for msg in result["messages"]:
    print(f"\n--- {msg.type.upper()} ---")
    print(msg.content or msg.tool_calls)

import os
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Load from terminal: export DEEPSEEK_API_KEY="your-new-key"
llm = ChatDeepSeek(model="deepseek-chat", temperature=0)

@tool
def get_shipping_cost(weight_kg: float) -> float:
    """Calculate shipping cost in USD based on package weight in kg."""
    return weight_kg * 5.0 + 10.0

tools = [get_shipping_cost]
llm_with_tools = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def call_deepseek(state: AgentState) -> dict:
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

builder = StateGraph(AgentState)
builder.add_node("agent", call_deepseek)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

# 1. Initialize Checkpointer and pass it into compile()
memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

# 2. Define a session config with a unique thread_id
config = {"configurable": {"thread_id": "order-session-1"}}

# Turn 1: Introduce context and calculate shipping
res1 = graph.invoke(
    {"messages": [HumanMessage(content="Hi, I'm Alex. How much to ship a 6kg box?")]},
    config=config
)
print("Turn 1 AI:", res1["messages"][-1].content)

# Turn 2: Ask a follow-up WITHOUT repeating your name or the weight!
res2 = graph.invoke(
    {"messages": [HumanMessage(content="What's my name, and what if I double the weight?")]},
    config=config
)
print("Turn 2 AI:", res2["messages"][-1].content)


config = {"configurable": {"thread_id": "order-session-2"}}
res2 = graph.invoke(
    {"messages": [HumanMessage(content="What's my name")]},
    config=config
)
print("Turn 3 AI:", res2["messages"][-1].content)
print(graph.get_state(config).values)

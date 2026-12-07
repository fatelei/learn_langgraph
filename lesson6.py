from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

llm = ChatDeepSeek(model="deepseek-chat", temperature=0)

# 1. Define a sensitive tool that pauses for human approval
@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Issue a financial refund for an order."""
    # Pause execution here and send details to the human operator
    human_response = interrupt({
        "action": "issue_refund",
        "order_id": order_id,
        "amount": amount,
        "question": f"Approve ${amount} refund for order {order_id}? (yes/no)"
    })

    # Execution resumes here once Command(resume=...) is called!
    if str(human_response).strip().lower() == "yes":
        return f"SUCCESS: Refunded ${amount} for order {order_id}."
    return f"CANCELLED: Human operator rejected the refund for {order_id}."

tools = [issue_refund]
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

graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "refund-ticket-99"}}

# 2. Start the agent (it will pause when it hits interrupt() inside the tool)
result = graph.invoke(
    {"messages": [HumanMessage(content="Please refund $120 for order ORD-555.")]},
    config=config
)

# 3. Inspect the interrupt payload
if "__interrupt__" in result:
    interrupt_info = result["__interrupt__"][0].value
    print("\n⏸️  AGENT PAUSED FOR APPROVAL:")
    print(interrupt_info)

    # 4. Ask the human in the terminal and resume the graph!
    decision = input("\nType 'yes' to approve or 'no' to reject: ")
    final_result = graph.invoke(Command(resume=decision), config=config)
    print("\n✅ FINAL AI RESPONSE:")
    print(final_result["messages"][-1].content)

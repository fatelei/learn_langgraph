from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# 1. Define State with a Reducer (add_messages)
class ChatState(TypedDict):
    # Whenever a node returns {"messages": [...]}, it APPENDS to this list
    messages: Annotated[list[AnyMessage], add_messages]

# 2. Define Chatbot Node (mock LLM response for now)
def mock_bot(state: ChatState) -> dict:
    last_user_msg = state["messages"][-1].content
    reply = AIMessage(content=f"Echoing you ({len(state['messages'])} msgs in history): {last_user_msg}")
    return {"messages": [reply]}


def translator_bot(state: ChatState) -> dict:
    for message in state["messages"]:
        print(message)
    return {}

# 3. Build Graph
builder = StateGraph(ChatState)
builder.add_node("bot", mock_bot)
builder.add_node("translator", translator_bot)
builder.add_edge(START, "bot")
builder.add_edge("bot", "translator")
builder.add_edge("bot", END)

graph = builder.compile()

# 4. Run with a starting message
result = graph.invoke({
    "messages": [HumanMessage(content="Hello LangGraph!")]
})

for msg in result["messages"]:
    print(f"{msg.type.upper()}: {msg.content}")

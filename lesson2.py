import random
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END

# 1. Define State
class RetryState(TypedDict):
    attempts: int
    success: bool
    log: str

# 2. Define Nodes
def try_task(state: RetryState) -> dict:
    current_attempt = state["attempts"] + 1
    # Simulate a 40% chance of success
    is_success = random.random() < 0.4
    return {
        "attempts": current_attempt,
        "success": is_success,
        "log": f"Attempt {current_attempt}: {'Success' if is_success else 'Failed'}"
    }

def report_failure(state: RetryState) -> dict:
    return {"log": f"Stopped after {state['attempts']} failed attempts."}

# 3. Define Routing Function (decides the next step)
def should_retry(state: RetryState) -> Literal["try_task", "report_failure", "__end__", "celebrate"]:
    if state["success"]:
        return "celebrate"
    if state["attempts"] >= 3:
        return "report_failure"
    return "try_task"  # Loop back!


def celebrate(state: RetryState):
    return {"log": f"Won in {state['attempts']} tries!"}

# 4. Build Graph
builder = StateGraph(RetryState)

builder.add_node("try_task", try_task)
builder.add_node("celebrate", celebrate)
builder.add_node("report_failure", report_failure)

builder.add_edge(START, "try_task")
# Conditional edge replaces a static add_edge
builder.add_conditional_edges("try_task", should_retry)
builder.add_edge("celebrate", END)
builder.add_edge("report_failure", END)

# 5. Compile & Run
graph = builder.compile()
result = graph.invoke({"attempts": 0, "success": False, "log": ""})
print(result)

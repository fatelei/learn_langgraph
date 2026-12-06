from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. Define the State
class OrderState(TypedDict):
    item: str
    quantity: int
    total_price: float
    status: str

# 2. Define Nodes (each returns only the keys it modifies)
def calculate_price(state: OrderState) -> dict:
    unit_price = 15.0
    total = state["quantity"] * unit_price
    return {"total_price": total}

def confirm_order(state: OrderState) -> dict:
    if state["total_price"] > 0:
        return {"status": f"Confirmed: {state['quantity']}x {state['item']}"}
    return {"status": "Invalid order"}

def apply_discount(state: OrderState) -> dict:
    quantity = state["quantity"]
    total_price = state["total_price"]
    if quantity >= 3:
        total_price -= 5
    return {"total_price": total_price}

# 3. Build the Graph
builder = StateGraph(OrderState)

builder.add_node("calculate", calculate_price)
builder.add_node("discount", apply_discount)
builder.add_node("confirm", confirm_order)

builder.add_edge(START, "calculate")
builder.add_edge("calculate", "discount")
builder.add_edge("discount", "confirm")
builder.add_edge("confirm", END)

# 4. Compile and Run
graph = builder.compile()
result = graph.invoke({"item": "Coffee Beans", "quantity": 3})

print(result)


from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

llm = ChatDeepSeek(model="deepseek-chat", temperature=0)

# 1. 定义共享状态：除了对话历史，还记录主管指定的下一位执行者
class TeamState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next_worker: str

# 2. 定义主管的结构化决策格式（强制 DeepSeek 只能选这三个值之一）
class RouteDecision(BaseModel):
    next_worker: Literal["tech_expert", "billing_expert", "FINISH"]

supervisor_llm = llm.with_structured_output(RouteDecision)

# 3. 定义主管节点（负责看当前进度并派单）
def supervisor_node(state: TeamState) -> dict:
    system_prompt = SystemMessage(content=(
        "你是一个客服团队主管。根据用户的最新问题和团队已有的回复，决定下一步交给谁：\n"
        "- 涉及代码、报错、API配置 -> 交给 'tech_expert'\n"
        "- 涉及退款、账单、运费价格 -> 交给 'billing_expert'\n"
        "- 如果专家已经完整回答了用户问题 -> 选择 'FINISH'"
    ))
    decision = supervisor_llm.invoke([system_prompt] + state["messages"])
    print(f"🧭 [Supervisor 决策]: 转交给 -> {decision.next_worker}")
    return {"next_worker": decision.next_worker}

# 4. 定义两个专家节点
def tech_expert_node(state: TeamState) -> dict:
    prompt = SystemMessage(content="你是高级Python技术专家，只用简短专业的语言解决技术问题。")
    reply = llm.invoke([prompt] + state["messages"])
    return {"messages": [reply]}

def billing_expert_node(state: TeamState) -> dict:
    prompt = SystemMessage(content="你是财务与物流专员，只负责解答费用、账单和运费规则。")
    reply = llm.invoke([prompt] + state["messages"])
    return {"messages": [reply]}

# 5. 路由函数：根据主管写入 state 的 next_worker 进行跳转
def route_to_worker(state: TeamState) -> Literal["tech_expert", "billing_expert", "__end__"]:
    if state["next_worker"] == "FINISH":
        return END
    return state["next_worker"]

# 6. 组装多智能体星型拓扑图
builder = StateGraph(TeamState)

builder.add_node("supervisor", supervisor_node)
builder.add_node("tech_expert", tech_expert_node)
builder.add_node("billing_expert", billing_expert_node)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", route_to_worker)
# 关键点：任何专家干完活后，都必须向主管汇报（闭环回流）！
builder.add_edge("tech_expert", "supervisor")
builder.add_edge("billing_expert", "supervisor")

graph = builder.compile()

# 7. 测试一个同时包含技术和财务的复合问题！
result = graph.invoke({
    "messages": [HumanMessage(content="我的 Python 脚本报错 KeyError 怎么修？另外顺便问下你们发海外包裹怎么收费？")]
})

print("\n=== 最终完整对话记录 ===")
for msg in result["messages"]:
    print(f"\n[{msg.type.upper()}]: {msg.content}")

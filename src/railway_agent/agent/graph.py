"""Граф агента на LangGraph: цикл «модель -> інструменти -> модель» до фінальної відповіді.

    START -> agent --(є tool_calls)--> tools -> agent -> ... --(немає)--> END

Стан графа — MessagesState: список повідомлень (користувач, модель, результати
інструментів). Кожен вузол повертає НОВІ повідомлення, а LangGraph дописує їх у стан.

Написано вручну, а не через готовий create_react_agent: так видно кожен перехід,
і сюди природно лягають наступні кроки (підтвердження покупки, пам'ять, guardrails).
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from railway_agent.agent.context import AgentContext
from railway_agent.agent.prompts import build_system_prompt
from railway_agent.agent.tools import TOOLS

AGENT_NODE = "agent"
TOOLS_NODE = "tools"

# Скільки кроків графа дозволено за один запит. Кожен виклик моделі й кожен виклик
# інструментів — окремий крок, тож 12 ~ 5-6 звернень до інструментів. Захист від
# зациклення (і від рахунку за нескінченні виклики моделі).
RECURSION_LIMIT = 12


def build_agent_graph(model: BaseChatModel) -> CompiledStateGraph:
    """Компілюється один раз; контекст запиту передається в ainvoke(..., context=...)."""
    # bind_tools додає до кожного запиту в API схеми інструментів:
    # модель бачить, які інструменти є, і може попросити їх викликати
    model_with_tools = model.bind_tools(TOOLS)

    async def call_model(state: MessagesState) -> dict:
        # Системний промпт не зберігаємо в стані, а додаємо щоразу: у ньому сьогоднішня дата
        messages = [SystemMessage(build_system_prompt()), *state["messages"]]
        response = await model_with_tools.ainvoke(messages)
        return {"messages": [response]}

    def route_after_model(state: MessagesState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return TOOLS_NODE  # модель попросила виклик інструмента
        return END  # модель дала фінальну відповідь

    graph = StateGraph(MessagesState, context_schema=AgentContext)
    graph.add_node(AGENT_NODE, call_model)
    # ToolNode виконує всі tool_calls з останнього повідомлення моделі (паралельно,
    # якщо їх кілька), підставляє runtime.context і повертає ToolMessage на кожен виклик
    graph.add_node(TOOLS_NODE, ToolNode(TOOLS))

    graph.add_edge(START, AGENT_NODE)
    graph.add_conditional_edges(AGENT_NODE, route_after_model, [TOOLS_NODE, END])
    graph.add_edge(TOOLS_NODE, AGENT_NODE)
    return graph.compile()

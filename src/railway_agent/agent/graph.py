"""Граф агента на LangGraph: цикл «модель -> інструменти -> модель» до фінальної відповіді.

    START -> agent --(є tool_calls)--> tools -> agent -> ... --(немає)--> END

Стан графа — MessagesState: список повідомлень (користувач, модель, результати
інструментів). Кожен вузол повертає НОВІ повідомлення, а LangGraph дописує їх у стан.

Пам'ять розмови: граф компілюється з checkpointer'ом. Після кожного кроку LangGraph
зберігає стан під thread_id (передається в config). Наступний запит з тим самим
thread_id продовжує той самий стан: клієнт надсилає лише нове повідомлення, а модель
бачить і попередні репліки, і результати інструментів (тож не шукає повторно).

Написано вручну, а не через готовий create_react_agent: так видно кожен перехід,
і сюди природно лягають наступні кроки (підтвердження покупки, guardrails).
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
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

# Скільки останніх повідомлень стану бачить модель. Стан зберігається повністю,
# а моделі йде лише «вікно»: інакше з кожною реплікою росла б ціна запиту.
# 40 повідомлень ~ 8-10 обмінів з пошуками (кожен пошук = 3-4 повідомлення).
HISTORY_WINDOW = 40


def _drop_dangling_tool_calls(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Прибирає виклики інструментів, на які в історії немає результату.

    Так буває, якщо користувач зупинив відповідь між рішенням моделі викликати інструмент
    і результатом. OpenAI відхиляє історію, де після tool_calls немає відповідних
    ToolMessage, — і розмова «ламалась» би назавжди.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    cleaned: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, AIMessage) and any(
            call["id"] not in answered for call in message.tool_calls
        ):
            if message.text:  # текст лишаємо, незавершені виклики — ні
                cleaned.append(AIMessage(message.text))
            continue
        cleaned.append(message)
    return cleaned


def history_for_model(
    messages: list[BaseMessage], window: int = HISTORY_WINDOW
) -> list[BaseMessage]:
    """Що з усього стану розмови надіслати моделі: останнє «вікно» без зламаних шматків."""
    recent = _drop_dangling_tool_calls(messages)[-window:]
    # Вікно має починатися з репліки користувача: якщо обрізали посеред кроку,
    # ToolMessage без свого AIMessage з tool_calls модель не прийме
    for index, message in enumerate(recent):
        if isinstance(message, HumanMessage):
            return recent[index:]
    return recent


def build_agent_graph(
    model: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """Компілюється один раз; контекст запиту передається в ainvoke(..., context=...).

    checkpointer=None — граф без пам'яті (кожен запуск з нуля), зручно для тестів.
    """
    # bind_tools додає до кожного запиту в API схеми інструментів:
    # модель бачить, які інструменти є, і може попросити їх викликати
    model_with_tools = model.bind_tools(TOOLS)

    async def call_model(state: MessagesState) -> dict:
        # Системний промпт не зберігаємо в стані, а додаємо щоразу: у ньому сьогоднішня дата
        messages = [SystemMessage(build_system_prompt()), *history_for_model(state["messages"])]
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
    return graph.compile(checkpointer=checkpointer)

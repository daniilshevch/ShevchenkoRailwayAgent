"""Граф агента на LangGraph: цикл «модель -> інструменти -> модель» до фінальної відповіді.

    START -> agent --(є tool_calls)--> tools -> agent -> ... --(немає)--> END

Купівля квитків зупиняє граф усередині tools (interrupt, див. agent/purchase.py): стан
чекає в checkpointer'і, поки людина не натисне кнопку в картці, і граф іде далі з цього місця.

Стан графа — MessagesState: список повідомлень (користувач, модель, результати
інструментів). Кожен вузол повертає НОВІ повідомлення, а LangGraph дописує їх у стан.

Пам'ять розмови: граф компілюється з checkpointer'ом. Після кожного кроку LangGraph
зберігає стан під thread_id (передається в config). Наступний запит з тим самим
thread_id продовжує той самий стан: клієнт надсилає лише нове повідомлення, а модель
бачить і попередні репліки, і результати інструментів (тож не шукає повторно).

Написано вручну, а не через готовий create_react_agent: так видно кожен перехід,
і сюди природно лягають наступні кроки (guardrails, моніторинг).
"""

import json
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.types import Send

from railway_agent.agent.context import AgentContext
from railway_agent.agent.prompts import build_system_prompt
from railway_agent.agent.purchase import describe_cart_seat
from railway_agent.agent.reply_text import clean_reply
from railway_agent.agent.tools import TOOLS

logger = logging.getLogger(__name__)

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


def _log_model_call(
    model_name: str, system: str, history: list[BaseMessage], tools_chars: int, response: AIMessage
) -> None:
    """Куди йдуть токени: склад контексту (у символах) + реальні токени від провайдера.

    Символи — не токени (кирилиця «дорожча» за латиницю), але пропорції показують,
    що саме роздуває запит. Тексти повідомлень у лог не пишемо — лише розміри.
    """
    tool_chars = sum(len(str(m.content)) for m in history if isinstance(m, ToolMessage))
    other_chars = sum(len(str(m.content)) for m in history if not isinstance(m, ToolMessage))
    usage = response.usage_metadata or {}
    cached = (usage.get("input_token_details") or {}).get("cache_read", 0)
    logger.info(
        "LLM %s: %d повідомл. | символи: промпт %d, схеми інструментів %d, "
        "результати інструментів %d, решта історії %d | токени: вхід %s (кеш %s), вихід %s | "
        "виклики: %s",
        model_name,
        len(history),
        len(system),
        tools_chars,
        tool_chars,
        other_chars,
        usage.get("input_tokens", "?"),
        cached,
        usage.get("output_tokens", "?"),
        ", ".join(call["name"] for call in response.tool_calls) or "—",
    )


def build_agent_graph(
    model: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """Компілюється один раз; контекст запиту передається в ainvoke(..., context=...).

    checkpointer=None — граф без пам'яті (кожен запуск з нуля), зручно для тестів.
    """
    # bind_tools додає до кожного запиту в API схеми інструментів:
    # модель бачить, які інструменти є, і може попросити їх викликати
    model_with_tools = model.bind_tools(TOOLS)
    model_name = getattr(model, "model_name", None) or type(model).__name__
    # Схеми інструментів (описи + аргументи) йдуть у КОЖЕН запит — рахуємо їх розмір один раз
    tools_chars = sum(len(json.dumps(convert_to_openai_tool(t), ensure_ascii=False)) for t in TOOLS)

    async def call_model(state: MessagesState, runtime: Runtime[AgentContext]) -> dict:
        # Системний промпт не зберігаємо в стані, а додаємо щоразу: у ньому сьогоднішня дата
        # сторінка, на якій зараз користувач, і його кошик
        system = build_system_prompt()
        if ctx := runtime.context:
            seats = [
                describe_cart_seat(s.train_race_id, s.carriage, s.place, s.ticket, ctx.stations)
                for s in ctx.cart.seats
            ]
            system = build_system_prompt(page=ctx.page, cart=[seat for seat in seats if seat])
        history = history_for_model(state["messages"])
        response = await model_with_tools.ainvoke([SystemMessage(system), *history])
        if isinstance(response, AIMessage):
            _log_model_call(model_name, system, history, tools_chars, response)
            if isinstance(response.content, str):
                cleaned = clean_reply(response.content)
                if cleaned != response.content:
                    logger.warning("Модель почала відповідь з JSON — прибрано")
                    response = response.model_copy(update={"content": cleaned})
        return {"messages": [response]}

    def route_after_model(state: MessagesState) -> str | list[Send]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            # Кожен виклик — окрема задача (Send), усі йдуть паралельно. Після interrupt
            # LangGraph виконує перервану задачу з початку; якби виклики були однією задачею,
            # підтвердження покупки вдруге забронювало б місце із сусіднього виклику
            return [Send(TOOLS_NODE, [{**call, "type": "tool_call"}]) for call in last.tool_calls]
        return END  # модель дала фінальну відповідь

    graph = StateGraph(MessagesState, context_schema=AgentContext)
    graph.add_node(AGENT_NODE, call_model)
    # ToolNode виконує виклик, підставляє runtime.context і повертає ToolMessage
    graph.add_node(TOOLS_NODE, ToolNode(TOOLS))

    graph.add_edge(START, AGENT_NODE)
    graph.add_conditional_edges(AGENT_NODE, route_after_model, [TOOLS_NODE, END])
    graph.add_edge(TOOLS_NODE, AGENT_NODE)
    return graph.compile(checkpointer=checkpointer)

import re

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
# from agent.tools.middleware import monitor_tool, log_before_model, report_prompt_switch
from agent.tools.middleware import monitor_tool, log_before_model
from agent.tools.agent_tools import (
    rag_summarize,
    get_weather,
    # get_user_location,
    # get_user_id,
    # get_current_month,
    # fetch_external_data,
    # fill_context_for_report,
    save_user_memory,
    recall_user_memory,
)
from model.factory import chat_model
from utils.prompt_loader import load_system_prompt
from utils.config_handler import memory_conf

MAX_TOOL_CALLS = 5
_RAG_MARKERS = (
    "尺码", "身高", "体重", "推荐", "冲锋", "防晒", "参数", "洗护",
    "售后", "发货", "物流", "搭配", "质保", "防水", "透气", "保养", "退换",
)
_LIMIT_REPLY = "本轮查询已经达到上限，请换个说法再问一次。"


def required_tools_for(text: str) -> set[str]:
    """需要店铺资料或天气时，答案必须来自本轮真实执行过的工具。"""
    if not text:
        return set()
    needs_rag = any(marker in text for marker in _RAG_MARKERS) or bool(
        re.search(r"\d+\s*(cm|厘米|kg|公斤|千克|斤)", text, re.IGNORECASE)
    )
    if not needs_rag:
        return set()
    required = {"rag_summarize"}
    if any(marker in text for marker in ("天气", "气温", "下雨", "降雨", "紫外线")):
        required.add("get_weather")
        return required
    if re.search(r"[，,]", text):
        head = re.split(r"[，,]", text, maxsplit=1)[0].strip()
        if re.fullmatch(r"[\u4e00-\u9fff]{2,8}", head):
            required.add("get_weather")
    return required


def _missing_tool_reply(required: set[str], executed: set[str]) -> str:
    missing = required - executed
    if missing == {"get_weather"}:
        return "这次没有查到实时天气，我不能按天气推荐，请再说一次。"
    if "rag_summarize" in missing and "get_weather" in missing:
        return "这次没有查到天气和商品资料，我不能直接判断，请再说一次。"
    return "这次没有查到尺码和商品资料，我不能直接按身高体重判断，请再说一次。"


class ReactAgent(object):
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompt(),
            tools=[
                rag_summarize,
                get_weather,
                # get_user_location,
                # get_user_id,
                # get_current_month,
                # fetch_external_data,
                # fill_context_for_report,
                save_user_memory,
                recall_user_memory,
            ],
            # middleware=[monitor_tool, log_before_model, report_prompt_switch],
            middleware=[
                monitor_tool,
                log_before_model,
                ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="end"),
            ],
        )
        self.max_history = int(memory_conf.get("max_history_messages", 20))

    def execute_stream(self, messages, user_id: str = "1001"):
        """Yield 模型 token 增量。messages: [{"role": "user"|"assistant", "content": "..."}, ...]"""
        # 只把 user/assistant 文本消息交给模型，并截断过长历史
        kept = []
        for item in messages:
            role = item.get("role")
            content = item.get("content") if isinstance(item.get("content"), str) else ""
            description = item.get("imageDescription") if isinstance(item.get("imageDescription"), str) else ""
            spoken = content.strip()
            description = description.strip()
            if role not in ("user", "assistant") or not (spoken or description):
                continue
            model_content = spoken
            if role == "user" and description:
                model_content = f"{spoken}\n\n这张图片里看到的内容：\n{description}".strip()
            kept.append(({"role": role, "content": model_content}, spoken if role == "user" else None))
        if self.max_history > 0:
            kept = kept[-self.max_history:]
        cleaned = [message for message, _spoken in kept]
        user_text = ""
        for message, spoken in reversed(kept):
            if message["role"] == "user":
                user_text = spoken or ""
                break
        required = required_tools_for(user_text)
        executed: list[str] = []
        context = {"report": False, "user_id": str(user_id), "executed_tools": executed}
        pending: list[str] = []
        limit_hit = False

        for token, metadata in self.agent.stream(
            {"messages": cleaned},
            stream_mode="messages",
            context=context,
        ):
            # 工具节点里的 RAG 摘要不展示。工具一旦真正执行，丢掉工具调用前模型抢先写出的文字。
            if metadata.get("langgraph_node") == "tools":
                pending.clear()
                continue
            if getattr(token, "type", None) not in ("ai", "AIMessageChunk"):
                continue
            text = token.text
            if not text:
                continue
            if "call limit reached" in text:
                limit_hit = True
                pending.clear()
                continue
            if required and not required.issubset(set(executed)):
                pending.append(text)
                continue
            if pending:
                yield "".join(pending)
                pending.clear()
            yield text

        if limit_hit:
            yield _LIMIT_REPLY
            return
        if required and not required.issubset(set(executed)):
            yield _missing_tool_reply(required, set(executed))
            return
        if pending:
            yield "".join(pending)


if __name__ == "__main__":
    from model.factory import get_chat_model, get_embed_model
    from agent.tools.agent_tools import init_knowledge, sync_documents

    get_chat_model()
    get_embed_model()
    init_knowledge()
    sync_documents()
    agent = ReactAgent()
    demo_messages = [
        {"role": "user", "content": "上海，身高170体重65，推荐一件。"},
    ]
    for chunk in agent.execute_stream(demo_messages, user_id="default"):
        print(chunk, end="", flush=True)

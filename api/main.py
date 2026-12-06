import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.loader import _ReadyAgent, build_agent, start_document_sync
from api.session_store import (
    attach_rules_document,
    create_session,
    delete_session,
    ensure_message_document_columns,
    get_session,
    list_sessions,
    save_messages,
)
from api.speech import SpeechError, iter_audio, prepare
from agent.tools.agent_tools import sync_documents
from utils.config_handler import chroma_conf
from utils.logger_handler import logger
from utils.path_tools import get_abs_path

_agent = None
_error: BaseException | None = None
_sync_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent, _error
    try:
        ensure_message_document_columns()
    except Exception as exc:
        logger.warning(f"[session] 文档字段初始化失败: {exc}")
    try:
        _agent = _ReadyAgent(build_agent())
        start_document_sync()
    except Exception as exc:
        _error = exc
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    user_id: str = "default"
    session_id: str | None = None
    messages: list[dict]


class SessionCreate(BaseModel):
    user_id: str = "default"
    messages: list[dict] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str
    k: int = Field(default=8, ge=1, le=20)


class SpeechRequest(BaseModel):
    text: str


class AfterSalesRulesRequest(BaseModel):
    question: str


class RulesDocumentAttach(BaseModel):
    content: str
    title: str = ""
    markdown: str
    message_index: int = Field(ge=0)


RULES_QUERY = "售后退换 七天无理由 十五天质量问题 运费 质保"
RULES_CONTEXT_LIMIT = 6000


def require_agent():
    if _error is not None:
        raise HTTPException(status_code=503, detail=str(_error))
    if _agent is None:
        raise HTTPException(status_code=503, detail="客服还没有组装完成")
    return _agent


@app.get("/health")
def health():
    return {"ready": _agent is not None and _error is None, "error": None if _error is None else str(_error)}


def _remember(session_id: str | None, user_id: str, messages: list) -> None:
    if not session_id:
        return
    try:
        save_messages(session_id, user_id, messages)
    except Exception as exc:
        logger.warning(f"[session] 写入 MySQL 失败: {exc}")


def event_stream(agent, messages, user_id: str, session_id: str | None):
    _remember(session_id, user_id, messages)
    parts: list[str] = []
    try:
        for text in agent.execute_stream(messages, user_id=user_id):
            parts.append(text)
            yield f"event: token\ndata: {json.dumps({'text': text}, ensure_ascii=False)}\n\n"
    finally:
        full = "".join(parts).strip()
        if full:
            _remember(session_id, user_id, [*messages, {"role": "assistant", "content": full}])
    yield f"event: done\ndata: {json.dumps({'text': ''.join(parts)}, ensure_ascii=False)}\n\n"


@app.post("/chat")
def chat(body: ChatRequest):
    agent = require_agent()
    return StreamingResponse(
        event_stream(agent, body.messages, body.user_id, body.session_id),
        media_type="text/event-stream",
    )


@app.get("/sessions")
def sessions(user_id: str = "default"):
    try:
        return list_sessions(user_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="数据库暂时不可用") from exc


@app.post("/sessions")
def new_session(body: SessionCreate):
    try:
        return create_session(body.user_id, body.messages)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="数据库暂时不可用") from exc


@app.get("/sessions/{session_id}")
def read_session(session_id: str):
    try:
        data = get_session(session_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="数据库暂时不可用") from exc
    if data is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return data


@app.post("/sessions/{session_id}/rules-document")
def save_rules_document(session_id: str, body: RulesDocumentAttach):
    content = body.content.strip()
    markdown = body.markdown.strip()
    if not content or not markdown:
        raise HTTPException(status_code=400, detail="说明内容不能为空")
    try:
        data = attach_rules_document(session_id, content, body.title, markdown, body.message_index)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="数据库暂时不可用") from exc
    if data is None:
        raise HTTPException(status_code=404, detail="没有找到要挂上说明的回复")
    return data


@app.delete("/sessions/{session_id}")
def remove_session(session_id: str):
    try:
        deleted = delete_session(session_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="数据库暂时不可用") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"session_id": session_id}


@app.post("/speech")
async def speech(body: SpeechRequest):
    try:
        text = prepare(body.text)
    except SpeechError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return StreamingResponse(
        iter_audio(text),
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _rules_context(docs) -> tuple[str, list[str]]:
    parts: list[str] = []
    sources: list[str] = []
    total = 0
    for doc in docs:
        name = Path(str((doc.metadata or {}).get("source") or "")).name
        if name and name not in sources:
            sources.append(name)
        piece = (doc.page_content or "").strip()
        if not piece or total >= RULES_CONTEXT_LIMIT:
            continue
        clipped = piece[: RULES_CONTEXT_LIMIT - total]
        parts.append(f"【{name or '资料'}】{clipped}")
        total += len(clipped)
    return "\n".join(parts), sources


def _document_title(markdown: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip() or "售后退换说明"
    return "售后退换说明"


@app.post("/documents/after-sales-rules")
def after_sales_rules(body: AfterSalesRulesRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    require_agent()
    from agent.tools import agent_tools
    from model.factory import get_chat_model

    store = agent_tools.vector_store
    if store is None:
        raise HTTPException(status_code=503, detail="向量库还没有打开")
    docs = store.vector_store.similarity_search(RULES_QUERY, k=12)
    context, sources = _rules_context(docs)
    if not context:
        raise HTTPException(status_code=400, detail="知识库里没有售后退换规则")
    template = Path(get_abs_path("prompts/after_sales_document_prompt.txt")).read_text(encoding="utf-8")
    prompt = template.replace("{question}", question).replace("{context}", context)
    try:
        result = get_chat_model().invoke(prompt)
    except Exception as exc:
        logger.warning(f"[document] 售后退换说明生成失败: {exc}")
        raise HTTPException(status_code=502, detail="售后退换说明暂时生成不了") from exc
    content = getattr(result, "content", "")
    if isinstance(content, list):
        content = "".join(str(part) for part in content)
    markdown = str(content).strip()
    if not markdown:
        raise HTTPException(status_code=502, detail="售后退换说明暂时生成不了")
    return {"title": _document_title(markdown), "markdown": markdown, "sources": sources}


@app.post("/knowledge/search")
def search(body: SearchRequest):
    require_agent()
    from agent.tools import agent_tools

    store = agent_tools.vector_store
    if store is None:
        raise HTTPException(status_code=503, detail="向量库还没有打开")
    docs = store.vector_store.similarity_search(body.query, k=body.k)
    return [{"content": doc.page_content, "metadata": doc.metadata} for doc in docs]


@app.post("/knowledge/files")
async def upload(file: UploadFile = File(...)):
    require_agent()
    allowed = {ext.lower() for ext in chroma_conf["allow_knowledge_file_type"]}
    name = Path(file.filename or "").name
    suffix = Path(name).suffix.lower().lstrip(".")
    if not name or suffix not in allowed:
        raise HTTPException(status_code=400, detail="只接受 txt、pdf、csv")
    dest = Path(get_abs_path(chroma_conf["data_path"])) / name
    dest.write_bytes(await file.read())
    with _sync_lock:
        sync_documents()
    return {"filename": name}
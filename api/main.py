import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from agent.loader import _ReadyAgent, build_agent, start_document_sync
from api.speech import SpeechError, synthesize
from agent.tools.agent_tools import sync_documents
from utils.config_handler import chroma_conf
from utils.path_tools import get_abs_path

_agent = None
_error: BaseException | None = None
_sync_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent, _error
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
    messages: list[dict]


class SearchRequest(BaseModel):
    query: str
    k: int = Field(default=8, ge=1, le=20)


class SpeechRequest(BaseModel):
    text: str


def require_agent():
    if _error is not None:
        raise HTTPException(status_code=503, detail=str(_error))
    if _agent is None:
        raise HTTPException(status_code=503, detail="客服还没有组装完成")
    return _agent


@app.get("/health")
def health():
    return {"ready": _agent is not None and _error is None, "error": None if _error is None else str(_error)}


def event_stream(agent, messages, user_id: str):
    parts: list[str] = []
    for text in agent.execute_stream(messages, user_id=user_id):
        parts.append(text)
        yield f"event: token\ndata: {json.dumps({'text': text}, ensure_ascii=False)}\n\n"
    yield f"event: done\ndata: {json.dumps({'text': ''.join(parts)}, ensure_ascii=False)}\n\n"


@app.post("/chat")
def chat(body: ChatRequest):
    agent = require_agent()
    return StreamingResponse(
        event_stream(agent, body.messages, body.user_id),
        media_type="text/event-stream",
    )


@app.post("/speech")
async def speech(body: SpeechRequest):
    try:
        audio = await synthesize(body.text)
    except SpeechError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return Response(content=audio, media_type="audio/mpeg")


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
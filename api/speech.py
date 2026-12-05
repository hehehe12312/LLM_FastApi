from collections import OrderedDict

import aiohttp
import edge_tts

from utils.logger_handler import logger

VOICE = "zh-CN-XiaoxiaoNeural"
MAX_TEXT_LENGTH = 5000
_CACHE_LIMIT = 16

_cache: OrderedDict[str, bytes] = OrderedDict()
_connector: aiohttp.TCPConnector | None = None


class SpeechError(Exception):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def prepare(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        raise SpeechError("朗读文本不能为空", 400)
    if len(cleaned) > MAX_TEXT_LENGTH:
        raise SpeechError(f"朗读文本不能超过 {MAX_TEXT_LENGTH} 字", 400)
    return cleaned


def _connector_for_request() -> aiohttp.TCPConnector:
    global _connector
    if _connector is None or _connector.closed:
        _connector = aiohttp.TCPConnector(limit=8, ttl_dns_cache=300)
    return _connector


def _remember(text: str, audio: bytes) -> None:
    _cache[text] = audio
    _cache.move_to_end(text)
    while len(_cache) > _CACHE_LIMIT:
        _cache.popitem(last=False)


async def iter_audio(text: str):
    cached = _cache.get(text)
    if cached is not None:
        _cache.move_to_end(text)
        yield cached
        return

    communicate = edge_tts.Communicate(text, VOICE, connector=_connector_for_request())
    parts = bytearray()
    try:
        async for chunk in communicate.stream():
            data = chunk.get("data") if chunk["type"] == "audio" else b""
            if not data:
                continue
            parts.extend(data)
            yield data
    except edge_tts.exceptions.NoAudioReceived as exc:
        logger.warning(f"[speech] Edge TTS 没有返回音频: {exc}")
        raise SpeechError("语音合成没有返回音频") from exc
    except Exception as exc:
        logger.warning(f"[speech] Edge TTS 失败: {exc}")
        raise SpeechError("语音合成服务暂时不可用") from exc
    if not parts:
        raise SpeechError("语音合成没有返回音频")
    _remember(text, bytes(parts))

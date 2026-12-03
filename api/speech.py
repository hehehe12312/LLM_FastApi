import edge_tts

from utils.logger_handler import logger

VOICE = "zh-CN-XiaoxiaoNeural"
MAX_TEXT_LENGTH = 5000


class SpeechError(Exception):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


async def synthesize(text: str) -> bytes:
    cleaned = (text or "").strip()
    if not cleaned:
        raise SpeechError("朗读文本不能为空", 400)
    if len(cleaned) > MAX_TEXT_LENGTH:
        raise SpeechError(f"朗读文本不能超过 {MAX_TEXT_LENGTH} 字", 400)

    communicate = edge_tts.Communicate(cleaned, VOICE)
    audio = bytearray()
    try:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
    except edge_tts.exceptions.NoAudioReceived as exc:
        logger.warning(f"[speech] Edge TTS 没有返回音频: {exc}")
        raise SpeechError("语音合成没有返回音频") from exc
    except Exception as exc:
        logger.warning(f"[speech] Edge TTS 失败: {exc}")
        raise SpeechError("语音合成服务暂时不可用") from exc
    if not audio:
        raise SpeechError("语音合成没有返回音频")
    return bytes(audio)

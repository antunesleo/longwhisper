import logging
import os
import tempfile
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from openai import OpenAI

from longwhisper.audio_chunker import MAX_CHUNK_MINUTES, Chunk, chunkize_audio
from longwhisper.config import get_openai_api_key
from longwhisper.progress import Progress, ProgressCallback
from longwhisper.result import Transcription, join_transcriptions


logger = logging.getLogger(__name__)

WHISPER_MODEL = "whisper-1"
WHISPER_MAX_FILE_SIZE_BYTES = 25 * 1000 * 1000
WHISPER_FORMATS = {".flac", ".m4a", ".mp3", ".mp4", ".mpeg", ".mpga", ".ogg", ".wav", ".webm"}

PARAMS_SET_BY_LONGWHISPER = {"file", "response_format", "stream"}

DEFAULT_WORKERS = 4

MAX_RETRIES = 6


class WhisperOptions(TypedDict, total=False):
    language: str
    prompt: str
    temperature: float
    extra_body: dict[str, Any]


def transcribe(
    audio_file_path: str | os.PathLike[str],
    *,
    workers: int = DEFAULT_WORKERS,
    chunk_minutes: float | None = None,
    language: str | None = None,
    prompt: str | None = None,
    temperature: float | None = None,
    whisper: Mapping[str, Any] | None = None,
    client: OpenAI | None = None,
    on_progress: ProgressCallback = lambda progress: None,
) -> Transcription:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if chunk_minutes is not None and not 1 <= chunk_minutes <= MAX_CHUNK_MINUTES:
        raise ValueError(f"chunk_minutes must be between 1 and {MAX_CHUNK_MINUTES}")

    if reserved := PARAMS_SET_BY_LONGWHISPER & set(whisper or {}):
        raise ValueError(f"longwhisper sets these parameters itself: {', '.join(sorted(reserved))}")

    audio_file_path = os.fspath(audio_file_path)
    can_send_as_is = _is_supported_by_whisper(audio_file_path)

    if client is None:
        client = OpenAI(api_key=get_openai_api_key(), max_retries=MAX_RETRIES)

    options = WhisperOptions()
    if language is not None:
        options["language"] = language
    if prompt is not None:
        options["prompt"] = prompt
    if temperature is not None:
        options["temperature"] = temperature
    if whisper:
        options["extra_body"] = dict(whisper)

    if can_send_as_is:
        on_progress(Progress("transcribing"))
        return _transcribe_file(client, audio_file_path, options)

    with tempfile.TemporaryDirectory(prefix="longwhisper_") as chunks_dir:
        chunks = chunkize_audio(
            audio_file_path,
            output_dir=chunks_dir,
            max_file_size_bytes=WHISPER_MAX_FILE_SIZE_BYTES,
            target_duration_minutes=chunk_minutes,
            on_progress=on_progress,
        )
        logger.info("Transcribing %d chunks with %d workers", len(chunks), workers)
        on_progress(Progress("transcribing", total=len(chunks)))
        done = 0
        lock = threading.Lock()

        def transcribe_chunk(chunk: Chunk) -> Transcription:
            nonlocal done
            transcription = _transcribe_file(client, chunk.path, options)
            with lock:
                done += 1
                on_progress(Progress("transcribing", done=done, total=len(chunks)))
            return transcription

        with ThreadPoolExecutor(max_workers=workers) as executor:
            transcriptions = list(executor.map(transcribe_chunk, chunks))

    return join_transcriptions(transcriptions, offsets=[chunk.start_seconds for chunk in chunks])


def _is_supported_by_whisper(audio_file_path: str) -> bool:
    extension = os.path.splitext(audio_file_path)[1].lower()
    return os.path.getsize(audio_file_path) <= WHISPER_MAX_FILE_SIZE_BYTES and extension in WHISPER_FORMATS


def _transcribe_file(client: OpenAI, audio_file_path: str, options: WhisperOptions) -> Transcription:
    file_name = os.path.basename(audio_file_path)
    logger.info("Transcribing: %s", file_name)
    with open(audio_file_path, "rb") as audio_file:
        result = client.audio.transcriptions.create(
            model=WHISPER_MODEL, file=audio_file, response_format="verbose_json", **options
        )
    logger.info("Transcribed: %s", file_name)
    return Transcription(
        text=result.text.strip(),
        language=result.language,
        duration=float(result.duration),
        segments=[segment.model_dump() for segment in result.segments or []],
        words=[word.model_dump() for word in getattr(result, "words", None) or []],
    )

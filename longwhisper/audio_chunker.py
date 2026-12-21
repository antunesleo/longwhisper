import logging
import math
import os
import subprocess
import warnings
from dataclasses import dataclass


with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*invalid escape sequence", category=SyntaxWarning)
    from pydub import AudioSegment
    from pydub.exceptions import CouldntDecodeError

from longwhisper.progress import Progress, ProgressCallback


logger = logging.getLogger(__name__)

WHISPER_SAMPLE_RATE = 16_000
CHUNK_FORMAT = "mp3"
CHUNK_BITRATE = "64k"

MINUTE_MS = 60 * 1000
SEARCH_WINDOW_MINUTES = 2

MAX_CHUNK_MINUTES = 45
MIN_AUTO_CHUNK_MINUTES = 5

SILENCE_WINDOW_MS = 500
SILENCE_STEP_MS = 100


@dataclass
class Chunk:
    path: str
    start_seconds: float


def chunkize_audio(
    audio_file_path: str,
    output_dir: str,
    max_file_size_bytes: int,
    target_duration_minutes: float | None = None,
    on_progress: ProgressCallback = lambda progress: None,
) -> list[Chunk]:
    on_progress(Progress("reading"))
    audio = _decode_downsampled(audio_file_path)
    logger.info("Audio duration: %.2f minutes", len(audio) / MINUTE_MS)

    if target_duration_minutes is None:
        target_duration_minutes = _calculate_chunk_minutes(
            file_size_bytes=os.path.getsize(audio_file_path),
            max_file_size_bytes=max_file_size_bytes,
            duration_minutes=len(audio) / MINUTE_MS,
        )
    logger.info("Target chunk duration: %.2f minutes", target_duration_minutes)

    on_progress(Progress("splitting"))
    boundaries = _find_chunk_boundaries(
        audio,
        target_duration_ms=round(target_duration_minutes * MINUTE_MS),
        search_window_ms=SEARCH_WINDOW_MINUTES * MINUTE_MS,
    )

    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(audio_file_path))[0]

    on_progress(Progress("splitting", total=len(boundaries)))
    chunks = []
    for i, (start, end) in enumerate(boundaries, start=1):
        chunk_path = os.path.join(output_dir, f"{base_name}_chunk_{i:03d}.{CHUNK_FORMAT}")
        audio[start:end].export(chunk_path, format=CHUNK_FORMAT, bitrate=CHUNK_BITRATE).close()
        chunks.append(Chunk(path=chunk_path, start_seconds=start / 1000))
        logger.info("Saved chunk %d/%d (%.2f minutes)", i, len(boundaries), (end - start) / MINUTE_MS)
        on_progress(Progress("splitting", done=i, total=len(boundaries)))

    return chunks


def _calculate_chunk_minutes(file_size_bytes: int, max_file_size_bytes: int, duration_minutes: float) -> float:
    chunk_count = max(1, math.ceil(file_size_bytes / max_file_size_bytes))
    chunk_minutes = duration_minutes / chunk_count
    return min(max(chunk_minutes, MIN_AUTO_CHUNK_MINUTES), MAX_CHUNK_MINUTES)


def _decode_downsampled(audio_file_path: str) -> AudioSegment:
    logger.info("Loading audio file: %s", audio_file_path)
    input_url = f"file:{audio_file_path}"
    mono_16_bit_pcm = ["-vn", "-ac", "1", "-ar", str(WHISPER_SAMPLE_RATE), "-f", "s16le"]
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", input_url, *mono_16_bit_pcm, "-"]
    try:
        result = subprocess.run(command, capture_output=True)
    except FileNotFoundError as error:
        raise RuntimeError("ffmpeg is required to split audio files, please install it") from error
    if result.returncode != 0 or not result.stdout:
        details = result.stderr.decode(errors="replace").strip()
        raise CouldntDecodeError(f"Could not decode {audio_file_path}: {details}")

    return AudioSegment(data=result.stdout, sample_width=2, frame_rate=WHISPER_SAMPLE_RATE, channels=1)


def _find_chunk_boundaries(
    audio: AudioSegment,
    target_duration_ms: int,
    search_window_ms: int,
) -> list[tuple[int, int]]:
    search_window_ms = min(search_window_ms, target_duration_ms // 2)
    max_duration_ms = target_duration_ms + search_window_ms

    boundaries = []
    start = 0
    while len(audio) - start > max_duration_ms:
        split_point = _find_quietest_position(audio, start + target_duration_ms, search_window_ms)
        boundaries.append((start, split_point))
        start = split_point

    boundaries.append((start, len(audio)))
    return boundaries


def _find_quietest_position(
    audio: AudioSegment,
    target_position: int,
    search_window_ms: int,
) -> int:
    search_start = max(0, target_position - search_window_ms)
    search_end = min(len(audio), target_position + search_window_ms)

    quietest_position = target_position
    min_volume = float("inf")

    for position in range(search_start, search_end - SILENCE_WINDOW_MS + 1, SILENCE_STEP_MS):
        volume = audio[position : position + SILENCE_WINDOW_MS].dBFS
        if volume < min_volume:
            min_volume = volume
            quietest_position = position + SILENCE_WINDOW_MS // 2

    return quietest_position

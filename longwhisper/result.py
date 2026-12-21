from collections import Counter
from dataclasses import asdict, dataclass, field


SEEK_FRAMES_PER_SECOND = 100


@dataclass
class Transcription:
    text: str
    language: str
    duration: float
    segments: list[dict] = field(default_factory=list)
    words: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        result = asdict(self)
        if not self.words:
            del result["words"]
        return result


def join_transcriptions(transcriptions: list[Transcription], offsets: list[float]) -> Transcription:
    segments = []
    words = []
    for transcription, offset in zip(transcriptions, offsets, strict=True):
        for segment in transcription.segments:
            segments.append(
                {
                    **segment,
                    "id": len(segments),
                    "seek": segment["seek"] + round(offset * SEEK_FRAMES_PER_SECOND),
                    "start": round(segment["start"] + offset, 3),
                    "end": round(segment["end"] + offset, 3),
                }
            )

        for word in transcription.words:
            words.append(
                {
                    **word,
                    "start": round(word["start"] + offset, 3),
                    "end": round(word["end"] + offset, 3),
                }
            )

    languages = Counter(transcription.language for transcription in transcriptions)
    return Transcription(
        text=" ".join(t.text for t in transcriptions if t.text),
        language=languages.most_common(1)[0][0],
        duration=round(offsets[-1] + transcriptions[-1].duration, 3),
        segments=segments,
        words=words,
    )

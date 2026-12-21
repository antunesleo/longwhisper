from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


Stage = Literal["reading", "splitting", "transcribing"]


@dataclass(frozen=True)
class Progress:
    stage: Stage
    done: int = 0
    total: int | None = None


ProgressCallback = Callable[[Progress], None]

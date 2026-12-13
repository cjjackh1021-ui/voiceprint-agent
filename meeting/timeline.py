"""Append-only transcript. Edits, render receipts and aliases live separately."""

import time
from dataclasses import asdict, dataclass, replace

from .speakers import UNKNOWN


def wall_ms():
    return time.time_ns() // 1_000_000


@dataclass(frozen=True)
class Segment:
    start_ms: int
    end_ms: int
    text: str
    speaker: str = UNKNOWN
    flags: tuple[str, ...] = ()
    turn: int = 0
    seq_id: int = 0
    first_render_wall_ms: int | None = None
    locked_wall_ms: int | None = None


class Timeline:
    def __init__(self, locked=()):
        self._locked: list[Segment] = list(locked)
        if any(w.seq_id != i for i, w in enumerate(self._locked, 1)):
            raise ValueError("草稿序号不连续")
        self.provisional_tail: dict[int, Segment] = {}
        self.receipts: dict[int, int] = {}
        self.now = 0

    @property
    def locked_segments(self) -> tuple[Segment, ...]:
        return tuple(self._locked)

    def update(self, segment):
        if segment.seq_id or (
            self._locked and segment.start_ms < self._locked[-1].end_ms
        ):
            raise AssertionError("已锁定内容禁止回写")
        if segment.end_ms <= segment.start_ms or not segment.text.strip():
            raise ValueError("无效词")
        self.provisional_tail[segment.start_ms] = segment

    def advance(self, now, final=False):
        if now < self.now:
            raise ValueError("音频时钟回退")
        self.now = now
        added = []
        for key in sorted(self.provisional_tail):
            word = self.provisional_tail[key]
            if not final and word.end_ms > now - 3000:
                break
            locked = replace(
                word,
                seq_id=len(self._locked) + 1,
                first_render_wall_ms=self.receipts.get(key),
                locked_wall_ms=wall_ms(),
            )
            self._locked.append(locked)
            added.append(locked)
            del self.provisional_tail[key]
        return added

    def delta(self, last_seq_id):
        if not 0 <= last_seq_id <= len(self._locked):
            raise ValueError("无效游标")
        events = self._locked[last_seq_id : last_seq_id + 200]
        tail = sorted(self.provisional_tail.values(), key=lambda w: w.start_ms)
        if any(w.seq_id != i for i, w in enumerate(events, last_seq_id + 1)) or any(
            w.seq_id or (self._locked and w.start_ms < self._locked[-1].end_ms)
            for w in tail
        ):
            raise AssertionError("禁止下发已锁定序号的更新")
        return {
            "locked": [asdict(w) for w in events],
            "tail": [asdict(w) for w in tail],
        }

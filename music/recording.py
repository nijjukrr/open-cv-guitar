"""Loop recording and playback state machine with zero-drift monotonic timing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class LoopEvent:
    """Immutable recorded musical event."""

    t: float
    event_type: str  # "note" | "drum"
    vel: float = 1.0
    midi: int = 60
    inst: str = "GUITAR"
    pan: float = 0.0
    pt: Tuple[int, int] = (0, 0)
    string_id: int = -1
    drum_key: str = ""


class LoopEngine:
    """Deterministic IDLE -> REC -> LOOP -> STOP loop recorder/scheduler."""

    def __init__(self, max_events: int = 2000, min_duration_s: float = 0.6) -> None:
        self.max_events = max(1, int(max_events))
        self.min_duration_s = max(0.1, float(min_duration_s))
        self.state: str = "IDLE"  # "IDLE" | "REC" | "LOOP" | "STOP"
        self.events: List[LoopEvent] = []
        self.start_time: float = 0.0
        self.duration_s: float = 0.0
        self._cursor: int = 0
        self.dropped_events: int = 0

    @property
    def is_recording(self) -> bool:
        return self.state == "REC"

    @property
    def is_looping(self) -> bool:
        return self.state == "LOOP"

    def clear(self) -> None:
        self.events.clear()
        self.state = "IDLE"
        self.start_time = 0.0
        self.duration_s = 0.0
        self._cursor = 0
        self.dropped_events = 0

    def cycle(self, now: float) -> str:
        """Advance state machine: IDLE/empty -> REC -> LOOP -> STOP -> LOOP."""
        if self.state in ("IDLE", "STOP") and not self.events:
            self.events.clear()
            self.dropped_events = 0
            self.start_time = now
            self.duration_s = 0.0
            self._cursor = 0
            self.state = "REC"
            return "REC ●  PLAY YOUR PHRASE"

        if self.state == "REC":
            self.duration_s = max(self.min_duration_s, now - self.start_time)
            if self.events:
                self.events.sort(key=lambda e: e.t)
                self.state = "LOOP"
                self.start_time = now
                self._cursor = 0
                return f"LOOPING {self.duration_s:.1f}s ({len(self.events)} hits)"
            self.state = "IDLE"
            self.duration_s = 0.0
            return "LOOP EMPTY - NOTHING RECORDED"

        if self.state == "LOOP":
            self.state = "STOP"
            return "LOOP PAUSED  (R=RESUME, X=CLEAR)"

        # STOP with recorded events -> resume LOOP
        self.state = "LOOP"
        self.start_time = now
        self._cursor = 0
        return f"LOOPING {self.duration_s:.1f}s ({len(self.events)} hits)"

    def record_note(
        self,
        now: float,
        midi: int,
        inst: str,
        vel: float,
        pt: Tuple[int, int],
        string_id: int,
        pan: float = 0.0,
    ) -> bool:
        if self.state != "REC":
            return False
        if len(self.events) >= self.max_events:
            self.dropped_events += 1
            return False
        self.events.append(
            LoopEvent(
                t=max(0.0, now - self.start_time),
                event_type="note",
                vel=float(vel),
                midi=int(midi),
                inst=inst,
                pan=float(pan),
                pt=(int(pt[0]), int(pt[1])),
                string_id=int(string_id),
            )
        )
        return True

    def record_drum(self, now: float, drum_key: str, vel: float = 1.0) -> bool:
        if self.state != "REC":
            return False
        if len(self.events) >= self.max_events:
            self.dropped_events += 1
            return False
        self.events.append(
            LoopEvent(
                t=max(0.0, now - self.start_time),
                event_type="drum",
                vel=float(vel),
                drum_key=drum_key,
            )
        )
        return True

    def poll_due(self, now: float) -> Tuple[List[LoopEvent], float]:
        """Return events due up to `now` and current normalized loop progress [0, 1]."""
        if self.state != "LOOP" or self.duration_s <= 0.0 or not self.events:
            return [], 0.0

        elapsed = max(0.0, now - self.start_time)
        due: List[LoopEvent] = []

        # Zero-drift wrap-around across one or more loop cycles
        while elapsed >= self.duration_s:
            while self._cursor < len(self.events):
                due.append(self.events[self._cursor])
                self._cursor += 1
            self.start_time += self.duration_s
            elapsed -= self.duration_s
            self._cursor = 0

        while self._cursor < len(self.events) and self.events[self._cursor].t <= elapsed:
            due.append(self.events[self._cursor])
            self._cursor += 1

        progress = min(1.0, max(0.0, elapsed / self.duration_s))
        return due, progress

    def label_and_duration(self, now: float) -> Optional[str]:
        if self.state == "IDLE":
            return None
        if self.state == "REC":
            return f"REC ● {max(0.0, now - self.start_time):.1f}s ({len(self.events)})"
        return f"{self.state} {self.duration_s:.1f}s ({len(self.events)} hits)"

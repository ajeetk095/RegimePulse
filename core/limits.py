"""Rate limits for the actions that spend the owner's quota on a public deployment.

Each hosted AI reply costs the owner's API credits and each contact message uses the
owner's mailbox. Every action therefore has two sliding windows: one per browser
session and one shared by all visitors of this server process. The session window is
easy to reset (reload the page); the shared window is the one that actually caps
spending. Both live in memory, so they reset when the app restarts.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, MutableMapping

from .config import secret


class SlidingWindow:
    """Allow at most `limit` hits in any `window` seconds. A limit of 0 blocks everything."""

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self._clock = limit, window, clock
        self._hits: deque[float] = deque()

    def retry_after(self) -> float:
        """Seconds until the next hit is allowed (0 when it is allowed now)."""
        now = self._clock()
        while self._hits and now - self._hits[0] >= self.window:
            self._hits.popleft()
        if len(self._hits) < self.limit:
            return 0.0
        return self.window - (now - self._hits[0]) if self._hits else self.window

    def record(self) -> None:
        self._hits.append(self._clock())


# action -> (per-session limit, per-session window, shared limit setting, shared default, shared window)
RULES = {
    "chat": (10, 600, "CHAT_HOURLY_LIMIT", 100, 3600),
    "contact": (3, 600, "CONTACT_HOURLY_LIMIT", 20, 3600),
}

_shared: dict[str, SlidingWindow] = {}
_lock = threading.Lock()


def _shared_limit(setting: str, default: int) -> int:
    try:
        return max(0, int(secret(setting, str(default))))
    except (TypeError, ValueError):
        return default


def acquire(action: str, session: MutableMapping) -> int:
    """Try to use one unit of `action`.

    `session` is `st.session_state` (any mutable mapping works). Returns 0 when the
    action may go ahead, otherwise the number of seconds to wait. A refused attempt
    is not counted against either window.
    """
    per_session, session_window, setting, default, shared_window = RULES[action]
    with _lock:
        mine = session.get(f"_limit_{action}")
        if mine is None:
            mine = session[f"_limit_{action}"] = SlidingWindow(per_session, session_window)
        everyone = _shared.get(action)
        if everyone is None:
            everyone = _shared[action] = SlidingWindow(0, shared_window)
        everyone.limit = _shared_limit(setting, default)
        wait = max(mine.retry_after(), everyone.retry_after())
        if wait > 0:
            return int(wait) + 1
        mine.record()
        everyone.record()
        return 0


def reset() -> None:
    """Forget the shared counters (used by tests)."""
    with _lock:
        _shared.clear()


def human_wait(seconds: int) -> str:
    return f"{seconds} s" if seconds < 90 else f"{round(seconds / 60)} min"

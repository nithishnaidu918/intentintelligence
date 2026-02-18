from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass
class _SessionMemory:
    messages: deque[str]


class InMemoryIntentMemory:
    def __init__(self, max_messages: int = 8) -> None:
        self.max_messages = max_messages
        self._store: dict[str, _SessionMemory] = defaultdict(
            lambda: _SessionMemory(deque(maxlen=self.max_messages))
        )

    def get_messages(self, session_id: str, query_text: str | None = None) -> list[str]:
        return list(self._store[session_id].messages)

    def add_message(self, session_id: str, text: str) -> None:
        self._store[session_id].messages.append(text)


def build_memory() -> InMemoryIntentMemory:
    return InMemoryIntentMemory()

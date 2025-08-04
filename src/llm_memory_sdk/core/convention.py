from abc import ABC, abstractmethod
from collections.abc import Sequence

from .entities import MemoryRetrieveResult, Message, ShortTermMemory


class LongTermMemory(ABC):
    @abstractmethod
    def retrieve(self, short_term_memory: ShortTermMemory) -> str:
        raise NotImplementedError

    @abstractmethod
    def update(self, short_term_memory: ShortTermMemory) -> None:
        raise NotImplementedError


class MemorySession(ABC):
    @abstractmethod
    def update(self, messages: Sequence[Message]) -> None:
        raise NotImplementedError

    @abstractmethod
    def retrieve(self) -> MemoryRetrieveResult:
        raise NotImplementedError

class LlmGenerator(ABC):
    @abstractmethod
    async def generate(self, messages: Sequence[Message]) -> str:
        raise NotImplementedError
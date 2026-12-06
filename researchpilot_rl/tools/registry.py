import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class QueryArgs(Arguments):
    query: str = Field(min_length=1, max_length=2000)


class ReadArgs(Arguments):
    chunk_id: str = Field(min_length=1, max_length=100)


class EmptyArgs(Arguments):
    pass


SCHEMAS = {
    "Search": QueryArgs,
    "ReadChunk": ReadArgs,
    "RewriteQuery": QueryArgs,
    "Rerank": EmptyArgs,
    "Finish": EmptyArgs,
}
EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="researchpilot-tool")


@dataclass
class ToolResult:
    ok: bool
    observation: object
    error: str | None
    attempts: int
    seconds: float


class Registry:
    def __init__(self, timeout=2.0):
        self.timeout = timeout
        self.handlers = {}

    def register(self, name, handler):
        if name not in SCHEMAS:
            raise ValueError("Unknown tool")
        self.handlers[name] = handler

    def execute(self, name, arguments, retries=0, budget=1):
        if budget < 1:
            raise ValueError("No remaining tool budget")
        t0 = time.perf_counter()
        try:
            if name not in self.handlers:
                raise ValueError("Unknown tool")
            validated = SCHEMAS[name].model_validate(arguments).model_dump()
        except (ValueError, ValidationError, TypeError):
            return ToolResult(
                False, {}, "invalid_arguments", 1, time.perf_counter() - t0
            )
        attempts = 0
        for _ in range(min(1 + retries, budget)):
            attempts += 1
            future = EXECUTOR.submit(self.handlers[name], **validated)
            try:
                value = future.result(timeout=self.timeout)
                return ToolResult(True, value, None, attempts, time.perf_counter() - t0)
            except TimeoutError:
                future.cancel()
                error = "timeout"
            except KeyError:
                error = "unknown_chunk"
                break
            except Exception:
                # Do not serialize raw exception strings: handlers may contain secrets.
                error = "tool_error"
        return ToolResult(False, {}, error, attempts, time.perf_counter() - t0)

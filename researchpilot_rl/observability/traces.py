import collections
import re
import threading
import uuid

from researchpilot_rl.io import write_json

SECRET = re.compile(
    r"(?i)(?:sk-[a-z0-9_-]{8,}|(?:api[_-]?key|authorization|password|token)\s*[:=]\s*[^\s,;]+|bearer\s+[^\s,;]+)"
)


def redact(value):
    if isinstance(value, str):
        return SECRET.sub("[REDACTED]", value)
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, dict):
        return {
            key: "[REDACTED]"
            if key.casefold() in {"password", "api_key", "authorization", "token"}
            else redact(item)
            for key, item in value.items()
        }
    return value


class TraceStore:
    def __init__(self, capacity=256, directory=None):
        self.capacity, self.directory = capacity, directory
        self.records, self.lock = collections.OrderedDict(), threading.Lock()

    def put(self, record):
        request_id = uuid.uuid4().hex
        safe = redact({**record, "request_id": request_id})
        with self.lock:
            self.records[request_id] = safe
            while len(self.records) > self.capacity:
                self.records.popitem(last=False)
        if self.directory:
            from pathlib import Path

            write_json(Path(self.directory) / f"{request_id}.json", safe)
        return request_id

    def get(self, request_id):
        if not re.fullmatch(r"[0-9a-f]{32}", request_id):
            return None
        with self.lock:
            return self.records.get(request_id)

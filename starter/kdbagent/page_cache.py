"""Bound and cache page extraction for ordinary single-paper and batch callers."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from pydantic_ai import UsageLimits


class PageExtractor:
    def __init__(self, agent, output_type, cache, identity):
        self.agent = agent
        self.output_type = output_type
        self.cache = cache
        self.identity = identity

    def run_sync(self, prompt, *, deps):
        page, = deps.pages
        signature = json.dumps([self.identity, prompt], sort_keys=True, default=str)
        key = sha256(signature.encode()).hexdigest()
        path = self.cache / f"{page}-{key}.json"
        if path.is_file():
            output = self.output_type.model_validate_json(path.read_bytes())
            print(f"Reusing saved extraction for page {page}", flush=True)
            return SimpleNamespace(output=output)
        response = self.agent.run_sync(prompt, deps=deps, usage_limits=UsageLimits(request_limit=4))
        self.cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.cache, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(response.output.model_dump_json().encode())
            except BaseException:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return response

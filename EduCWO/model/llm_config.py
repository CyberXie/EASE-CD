"""Private local LLM credentials; never put resolved keys in logged config."""
import json
import os
import re
from pathlib import Path


def parse_keys(value):
    if isinstance(value, str):
        value = re.split(r"[,;\s]+", value)
    if not isinstance(value, (list, tuple)) or any(not isinstance(k, str) for k in value):
        raise ValueError("api_keys must be a string or a list of strings")
    return list(dict.fromkeys(k.strip() for k in value if k.strip()))


def load_llm_config(path, fallback_keys=None, fallback_workers=16):
    data = {}
    path = Path(path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("LLM credentials file must contain a JSON object")
    keys = parse_keys(data.get("api_keys", []))
    if not keys:
        keys = parse_keys(fallback_keys or os.getenv("ZHIPUAI_API_KEYS", "") or os.getenv("ZHIPUAI_API_KEY", ""))
    workers = data.get("max_workers", fallback_workers)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("max_workers must be a positive integer")
    return keys, workers

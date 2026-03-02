from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ApiConfig:
    api_key: str
    base_url: str
    model: str = "gpt-5.2"
    temperature: float = 0.1
    timeout_seconds: int = 120
    reasoning_effort: str = "medium"
    enable_web_search: bool = True


def load_api_config(path: Path) -> ApiConfig:
    if not path.exists():
        raise FileNotFoundError(f"API config file not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    api_key = str(payload.get("api_key", "")).strip()
    base_url = str(payload.get("base_url", "")).strip()
    model = str(payload.get("model", "gpt-5.2")).strip() or "gpt-5.2"

    if not api_key:
        raise ValueError("api_key is empty in API config")
    if not base_url:
        raise ValueError("base_url is empty in API config")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("base_url must start with http:// or https://")
    base_url = base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"

    temperature = float(payload.get("temperature", 0.1))
    timeout_seconds = int(payload.get("timeout_seconds", 120))
    reasoning_effort = str(payload.get("reasoning_effort", "medium")).strip() or "medium"
    enable_web_search = bool(payload.get("enable_web_search", True))

    return ApiConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        reasoning_effort=reasoning_effort,
        enable_web_search=enable_web_search,
    )

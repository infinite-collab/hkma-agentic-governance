from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from openai import OpenAI

from .config import ApiConfig


class LLMClient:
    def __init__(self, config: ApiConfig):
        self.config = config
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
        )
        self.stats: Dict[str, Any] = {
            "responses_calls": 0,
            "responses_success": 0,
            "responses_failures": 0,
            "last_error": "",
        }

    @staticmethod
    def _extract_json_blob(text: str) -> Optional[Dict[str, Any]]:
        candidate = text.strip()
        if not candidate:
            return None

        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
            candidate = re.sub(r"\s*```$", "", candidate)
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
            return {"data": parsed}
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", candidate, flags=re.S)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
            return {"data": parsed}
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _response_to_text(response: Any) -> str:
        if isinstance(response, str):
            return response

        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text

        payload: Dict[str, Any] | None = None
        if hasattr(response, "model_dump"):
            payload = response.model_dump()
        elif hasattr(response, "to_dict"):
            payload = response.to_dict()
        elif isinstance(response, dict):
            payload = response

        if not payload:
            return ""

        if isinstance(payload.get("output_text"), str):
            return payload["output_text"]

        chunks = []
        for item in payload.get("output", []):
            content = item.get("content", [])
            if not isinstance(content, list):
                continue
            for c in content:
                text_value = c.get("text")
                if isinstance(text_value, str):
                    chunks.append(text_value)
        return "\n".join(chunks).strip()

    def _responses_create(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        use_web_search: bool,
    ) -> Any:
        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "reasoning": {"effort": self.config.reasoning_effort},
            "max_output_tokens": max_tokens,
        }

        tool_variants = [None]
        if use_web_search and self.config.enable_web_search:
            tool_variants = [
                [{"type": "web_search"}],
                [{"type": "web_search_preview"}],
            ]

        last_error: Exception | None = None
        for tools in tool_variants:
            trial_kwargs = dict(kwargs)
            if tools is not None:
                trial_kwargs["tools"] = tools
            try:
                self.stats["responses_calls"] += 1
                response = self.client.responses.create(**trial_kwargs)
                self.stats["responses_success"] += 1
                return response
            except Exception as exc:  # noqa: PERF203
                last_error = exc
                self.stats["responses_failures"] += 1
                self.stats["last_error"] = str(exc)
                continue

        if last_error is not None:
            raise last_error
        raise RuntimeError("Unknown failure in responses.create")

    def get_stats(self) -> Dict[str, Any]:
        return dict(self.stats)

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1200,
        use_web_search: bool = False,
    ) -> str:
        response = self._responses_create(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            use_web_search=use_web_search,
        )
        return self._response_to_text(response)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        fallback: Dict[str, Any],
        max_tokens: int = 1200,
        use_web_search: bool = False,
    ) -> Dict[str, Any]:
        try:
            text = self.complete_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt + "\n\nReturn valid JSON only.",
                max_tokens=max_tokens,
                use_web_search=use_web_search,
            )
            parsed = self._extract_json_blob(text)
            if parsed is not None:
                return parsed
        except Exception:
            pass

        return fallback

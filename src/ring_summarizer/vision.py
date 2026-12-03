"""Frame-only vision fallback describers and anti-identification sanitizer (§4.2B.3 & §5.2)."""

from __future__ import annotations

import base64
import re
from typing import Protocol

import httpx

VISION_SYSTEM_PROMPT = (
    "You describe residential security camera still frames in exactly ONE short, factual, "
    "present-tense sentence (maximum 22 words) stating only the main subject, physical action, "
    "and salient objects "
    "(e.g., 'A person is walking up the front steps carrying a cardboard box.'). "
    "STRICT PRIVACY RULES: Never name or identify any person, never guess who someone is, "
    "never describe facial features, race, ethnicity, gender identity, or age, and never speculate "
    "about intent, motive, or suspiciousness."
)

_FORBIDDEN_OUTPUT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(identified as|looks like [A-Z][a-z]+|named [A-Z][a-z]+)\b"),
    re.compile(r"\b(face recognition|facial features|biometric)\b", re.I),
    re.compile(r"\b(suspiciously|casing the house|stealing|prowler|burglar|intruder)\b", re.I),
)


class VisionGuardrailRejectedError(ValueError):
    """Raised when VLM output violates §5.2 anti-identification or speculation guardrails."""


def sanitize_vision_sentence(raw_text: str) -> str:
    collapsed = " ".join(raw_text.strip().split())
    if not collapsed:
        raise VisionGuardrailRejectedError("Empty vision output.")

    first_sentence = re.split(r"(?<=[.!?])\s+", collapsed, maxsplit=1)[0].strip()
    if not first_sentence.endswith((".", "!", "?")):
        first_sentence = f"{first_sentence}."

    for pattern in _FORBIDDEN_OUTPUT_PATTERNS:
        if pattern.search(first_sentence):
            raise VisionGuardrailRejectedError(
                "Vision output rejected by anti-identification / anti-speculation guardrail."
            )
    return first_sentence


class VisionDescriber(Protocol):
    def describe_frames(self, jpeg_frames: list[bytes], *, camera_name: str) -> str | None:
        ...


class DisabledVisionDescriber:
    def describe_frames(self, jpeg_frames: list[bytes], *, camera_name: str) -> str | None:
        return None


class OllamaVisionDescriber:
    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5-vl:7b",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_seconds

    def describe_frames(self, jpeg_frames: list[bytes], *, camera_name: str) -> str | None:
        if not jpeg_frames:
            return None
        encoded_images = [base64.b64encode(frame).decode("ascii") for frame in jpeg_frames[:3]]
        payload = {
            "model": self._model,
            "system": VISION_SYSTEM_PROMPT,
            "prompt": (
                f"Camera location label: {camera_name}. Describe the visible action in one "
                "factual present-tense sentence without identifying anyone."
            ),
            "images": encoded_images,
            "stream": False,
            "options": {"temperature": 0.1},
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(f"{self._base_url}/api/generate", json=payload)
            resp.raise_for_status()
            body = resp.json()
        raw_response = str(body.get("response", ""))
        return sanitize_vision_sentence(raw_response)


class OpenAICompatibleVisionDescriber:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        allow_cloud_vision: bool,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not allow_cloud_vision:
            raise PermissionError(
                "Cloud vision provider requires explicit ALLOW_CLOUD_VISION=true."
            )
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds

    def describe_frames(self, jpeg_frames: list[bytes], *, camera_name: str) -> str | None:
        if not jpeg_frames:
            return None
        content: list[dict[str, object]] = [
            {
                "type": "text",
                "text": (
                    f"Camera location label: {camera_name}. Describe the visible action in one "
                    "short factual present-tense sentence without identifying anyone."
                ),
            }
        ]
        for frame in jpeg_frames[:3]:
            b64 = base64.b64encode(frame).decode("ascii")
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            )

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": VISION_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "temperature": 0.1,
            "max_tokens": 60,
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(
                f"{self._base_url}/chat/completions", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        raw_text = str(choices[0].get("message", {}).get("content", ""))
        return sanitize_vision_sentence(raw_text)


class SyntheticDemoVisionDescriber:
    def describe_frames(self, jpeg_frames: list[bytes], *, camera_name: str) -> str | None:
        if not jpeg_frames:
            return None
        return sanitize_vision_sentence(
            f"A delivery van is stopped near {camera_name} and a person is setting down a parcel."
        )

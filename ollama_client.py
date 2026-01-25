"""
Minimal stdlib-only client for Ollama's local HTTP API.

Implements the /api/chat endpoint:
https://github.com/ollama/ollama/blob/main/docs/api.md (see "Chat")
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, Iterator, List, Optional


DEFAULT_HOST = "http://localhost:11434"


class OllamaError(RuntimeError):
    """Raised when an Ollama HTTP request fails or returns an unexpected payload."""


def _post_json(url: str, payload: Dict[str, Any], timeout_s: float) -> urllib.response.addinfourl:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=data,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        return urllib.request.urlopen(req, timeout=timeout_s)  # noqa: S310 (expected local HTTP)
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")
        except Exception:
            body = ""
        raise OllamaError(f"Ollama HTTP {e.code} calling {url}. Body: {body}".strip()) from e
    except (urllib.error.URLError, socket.timeout) as e:
        raise OllamaError(
            f"Failed to reach Ollama at {url}. Is Ollama running on {DEFAULT_HOST} (or your configured host)?"
        ) from e


def _iter_jsonl_lines(resp: urllib.response.addinfourl) -> Iterator[Dict[str, Any]]:
    """
    Ollama streaming endpoints respond with JSON objects separated by newlines.
    """
    # resp is a file-like object; iterating yields bytes lines.
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise OllamaError(f"Invalid JSON line from Ollama: {line[:200]}") from e
        yield obj


def chat(
    model: str,
    messages: List[Dict[str, str]],
    host: str = DEFAULT_HOST,
    stream: bool = False,
    options: Optional[Dict[str, Any]] = None,
    timeout_s: float = 120.0,
) -> str | Iterator[str]:
    """
    Call Ollama's /api/chat.

    - If stream=False, returns the full assistant message content as a string.
    - If stream=True, returns an iterator yielding incremental content chunks.

    Args:
        model: Ollama model name (e.g. "mistral", "llama3.2", ...).
        messages: List of {role, content} messages (roles: system/user/assistant).
        host: Ollama host, default http://localhost:11434.
        stream: Whether to stream the response.
        options: Optional generation options passed through to Ollama.
        timeout_s: Socket timeout for the HTTP request.
    """
    url = host.rstrip("/") + "/api/chat"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": bool(stream),
    }
    if options is not None:
        payload["options"] = options

    resp = _post_json(url, payload, timeout_s=timeout_s)

    if not stream:
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise OllamaError(f"Invalid JSON from Ollama: {raw[:500]}") from e
        try:
            return data["message"]["content"]
        except Exception as e:
            raise OllamaError(f"Unexpected /api/chat response shape: {data}") from e

    def _chunk_iter() -> Iterator[str]:
        for event in _iter_jsonl_lines(resp):
            # Typical event has {"message": {"role":"assistant","content":"..."}, "done": false, ...}
            msg = event.get("message") or {}
            content = msg.get("content")
            if content:
                yield content
            if event.get("done") is True:
                break

    return _chunk_iter()


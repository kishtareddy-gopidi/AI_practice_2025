from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import ollama_client


Message = Dict[str, str]


@dataclass
class ChatBot:
    """
    Simple chatbot wrapper that maintains conversation history.

    History format matches Ollama's /api/chat:
      {"role": "user"|"assistant"|"system", "content": "..."}
    """

    model: str = "mistral"
    host: str = ollama_client.DEFAULT_HOST
    system_prompt: Optional[str] = None
    options: Optional[Dict[str, Any]] = None
    history: List[Message] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.system_prompt:
            # Ensure system prompt is always first.
            self.history.append({"role": "system", "content": self.system_prompt})

    def reset(self) -> None:
        self.history.clear()
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def ask(self, text: str) -> str:
        """
        Add a user message, call Ollama, append assistant reply, and return it.
        """
        user_text = (text or "").strip()
        if not user_text:
            return ""

        self.history.append({"role": "user", "content": user_text})
        reply = ollama_client.chat(
            model=self.model,
            messages=self.history,
            host=self.host,
            stream=False,
            options=self.options,
        )
        # chat(stream=False) returns a str
        assert isinstance(reply, str)
        self.history.append({"role": "assistant", "content": reply})
        return reply


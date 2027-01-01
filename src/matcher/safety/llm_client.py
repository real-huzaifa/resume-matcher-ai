"""Optional LLM client. The project works fully without it.

Groq and Gemini both accept the OpenAI chat format, so one small client covers either:

    LLM_API_KEY   your key. Leave it unset to stay offline.
    LLM_MODEL     a model name from your provider
    LLM_API_URL   default: Groq. For Gemini use
                  https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
TIMEOUT_SECONDS = 10
MAX_RESPONSE_BYTES = 100_000


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects, so the API key is never forwarded to another server."""

    def redirect_request(self, *args, **kwargs):
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def llm_from_env(env: Mapping[str, str] = os.environ) -> Callable[[str], str] | None:
    """Return a prompt -> text function, or None when no usable LLM is configured."""
    key = env.get("LLM_API_KEY", "").strip()
    model = env.get("LLM_MODEL", "").strip()
    url = env.get("LLM_API_URL", "").strip() or GROQ_URL
    if not key:
        return None
    if not model or not url.startswith("https://"):
        logger.warning("LLM is off: set LLM_MODEL and use an https LLM_API_URL")
        return None

    def ask(prompt: str) -> str:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with _opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            reply = json.loads(response.read(MAX_RESPONSE_BYTES))
        return reply["choices"][0]["message"]["content"]

    return ask

import json
import os
from threading import Lock

DEFAULT_MODEL = "gpt-5.5"  # override with the NUTRILENS_LLM_MODEL environment variable
TIMEOUT_SECONDS = 60

_client = None
_client_lock = Lock()


class MissingOpenAIKey(RuntimeError):
    """The server has no configured OpenAI API key."""


def _api_key() -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()

    if not api_key:
        try:
            from . import config
        except ModuleNotFoundError as error:
            if error.name != f"{__package__}.config":
                raise
        else:
            api_key = str(
                getattr(config, "OPENAI_API_KEY", "") or ""
            ).strip()

    return api_key


def _get_client():
    global _client
    with _client_lock:
        if _client is None:
            api_key = _api_key()
            if not api_key:
                raise MissingOpenAIKey("Set OPENAI_API_KEY before starting Flask.")
            from openai import OpenAI

            _client = OpenAI(api_key=api_key, timeout=TIMEOUT_SECONDS, max_retries=2)
        return _client


def generate_response(prompt):
    response = _get_client().responses.create(
        model=os.environ.get("NUTRILENS_LLM_MODEL", DEFAULT_MODEL), input=prompt
    )
    return response.output_text


def parse_json_reply(text: str):
    """json.loads that tolerates a ```json ... ``` fence around the reply."""
    text = text.strip()
    if text.startswith("```"):
        text = text.partition("\n")[2].rsplit("```", 1)[0]
    return json.loads(text)


if __name__ == "__main__":
    print(generate_response("What foods are high in protein?"))

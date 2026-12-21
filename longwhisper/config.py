import os
from pathlib import Path

from dotenv import dotenv_values


API_KEY_VARIABLE = "LW_OPENAI_API_KEY"
SAVED_API_KEY_VARIABLE = "OPENAI_API_KEY"
UTF8_WITH_OPTIONAL_BOM = "utf-8-sig"
USER_ENV_FILE = Path.home() / ".longwhisper" / ".env"


def get_openai_api_key() -> str:
    api_key = os.getenv(API_KEY_VARIABLE)
    if not api_key:
        api_key = dotenv_values(USER_ENV_FILE, encoding=UTF8_WITH_OPTIONAL_BOM).get(SAVED_API_KEY_VARIABLE)
    if not api_key:
        raise ValueError(
            "You must have an OpenAI API key to use the Whisper API! "
            f"Run `longwhisper configure` to save it, or set the {API_KEY_VARIABLE} envvar"
        )
    return api_key


def save_openai_api_key(api_key: str) -> Path:
    api_key = api_key.strip()
    if not _looks_like_an_api_key(api_key):
        raise ValueError("That is not a valid API key, nothing was saved. Try pasting with a right-click")

    USER_ENV_FILE.parent.mkdir(mode=0o700, exist_ok=True)
    USER_ENV_FILE.touch(mode=0o600)
    USER_ENV_FILE.write_text(f"{SAVED_API_KEY_VARIABLE}='{api_key}'\n", encoding="utf-8")
    return USER_ENV_FILE


def _looks_like_an_api_key(text: str) -> bool:
    has_forbidden_characters = bool(set(text) & set(" '\"\\"))
    return text != "" and text.isascii() and text.isprintable() and not has_forbidden_characters

import os
import sys

import pytest

from longwhisper.config import get_openai_api_key, save_openai_api_key


@pytest.fixture(autouse=True)
def clean_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", {})
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"], ids=["without BOM", "with the BOM of Windows editors"])
def test_reads_a_file_edited_by_hand(user_env_file, encoding):
    user_env_file.parent.mkdir()
    user_env_file.write_text("OPENAI_API_KEY=sk-edited", encoding=encoding)

    assert get_openai_api_key() == "sk-edited"


def test_dotenv_in_the_working_directory_is_ignored(tmp_path):
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-dotenv")

    with pytest.raises(ValueError, match="longwhisper configure"):
        get_openai_api_key()


def test_reads_the_saved_key():
    save_openai_api_key(" sk-saved\n")

    assert get_openai_api_key() == "sk-saved"


def test_environment_wins_over_the_saved_key():
    save_openai_api_key("sk-saved")
    os.environ["LW_OPENAI_API_KEY"] = "from-env"

    assert get_openai_api_key() == "from-env"


def test_regular_openai_variable_is_ignored():
    os.environ["OPENAI_API_KEY"] = "from-another-program"

    with pytest.raises(ValueError, match="LW_OPENAI_API_KEY"):
        get_openai_api_key()


def test_empty_environment_variable_is_ignored():
    save_openai_api_key("sk-saved")
    os.environ["LW_OPENAI_API_KEY"] = ""

    assert get_openai_api_key() == "sk-saved"


def test_saving_again_replaces_the_key():
    save_openai_api_key("sk-old")
    save_openai_api_key("sk-new")

    assert get_openai_api_key() == "sk-new"


@pytest.mark.parametrize(
    "api_key",
    [
        pytest.param("", id="empty"),
        pytest.param("  ", id="only spaces"),
        pytest.param("\x16", id="ctrl+v typed as a control character"),
        pytest.param("sk-a b", id="space in the middle"),
        pytest.param("sk-'a", id="quote"),
        pytest.param("sk-á", id="not ascii"),
    ],
)
def test_invalid_keys_are_not_saved(user_env_file, api_key):
    with pytest.raises(ValueError):
        save_openai_api_key(api_key)

    assert not user_env_file.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX permissions")
def test_saved_key_is_only_readable_by_the_user(user_env_file):
    save_openai_api_key("sk-saved")

    assert user_env_file.stat().st_mode & 0o777 == 0o600

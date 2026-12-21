import pytest

from longwhisper import config


@pytest.fixture(autouse=True)
def user_env_file(tmp_path_factory, monkeypatch):
    path = tmp_path_factory.mktemp("home") / ".longwhisper" / ".env"
    monkeypatch.setattr(config, "USER_ENV_FILE", path)
    return path

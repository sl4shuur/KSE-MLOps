import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from cryptosignal.config import PROJECT_ROOT, Config, DataConfig, LoggingConfig, load_config

# Required sections are taken from the real file, so the tests follow config.yaml.
REAL_CONFIG = (PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")
REQUIRED_SECTIONS = REAL_CONFIG[REAL_CONFIG.index("warehouse:") :]


@pytest.fixture
def yaml_file(tmp_path: Path, monkeypatch) -> Path:
    for name in list(os.environ):
        if name.startswith("CSS_"):
            monkeypatch.delenv(name)
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text(
        "logging:\n  level: WARNING\n  directory: custom-logs\ndata:\n  directory: custom-data\n"
        f"{REQUIRED_SECTIONS}",
        encoding="utf-8",
    )
    monkeypatch.setitem(Config.model_config, "yaml_file", yaml_file)
    monkeypatch.setitem(Config.model_config, "env_file", tmp_path / ".env")
    return yaml_file


def test_yaml_settings_load_from_another_directory(
    yaml_file: Path, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config.logging.level == "WARNING"
    assert config.logging.directory == PROJECT_ROOT / "custom-logs"
    assert config.data.directory == PROJECT_ROOT / "custom-data"


def test_source_priority_and_nested_overrides(yaml_file: Path, monkeypatch) -> None:
    yaml_file.with_name(".env").write_text("CSS_LOGGING__LEVEL=ERROR\n", encoding="utf-8")
    assert load_config().logging.level == "ERROR"

    monkeypatch.setenv("CSS_LOGGING__LEVEL", "DEBUG")
    config = load_config()
    assert config.logging.level == "DEBUG"
    assert config.logging.directory == PROJECT_ROOT / "custom-logs"
    assert load_config(logging=LoggingConfig(level="CRITICAL")).logging.level == "CRITICAL"


def test_unknown_yaml_setting_is_rejected(yaml_file: Path) -> None:
    yaml_file.write_text(f"logging:\n  colour: true\n{REQUIRED_SECTIONS}", encoding="utf-8")
    with pytest.raises(ValidationError, match="colour"):
        load_config()


def test_absolute_path_is_kept() -> None:
    assert DataConfig(directory=Path("/tmp/raw")).directory == Path("/tmp/raw")


def test_missing_yaml_fails_on_required_sections(yaml_file: Path) -> None:
    yaml_file.unlink()
    with pytest.raises(ValidationError, match="strategies"):
        load_config()

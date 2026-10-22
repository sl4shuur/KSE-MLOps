"""Central typed settings: class defaults < config.yaml < .env < environment < constructor."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, ClassVar

from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)
from rich.console import Console
from rich.table import Table
from rich.text import Text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ProjectPath = Annotated[Path, AfterValidator(lambda p: p if p.is_absolute() else PROJECT_ROOT / p)]


class ConfigModel(BaseModel):
    """Configuration sections share one console presentation."""

    # A renamed or moved setting must fail loudly instead of being ignored.
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    def show(self) -> None:
        table = Table(title=type(self).__name__, header_style="bold cyan", border_style="dim")
        table.add_column("Setting", style="cyan", no_wrap=True)
        table.add_column("Value")
        for name, value in self.model_dump().items():
            _add_config_rows(table, name, value)
        Console().print(table)


def _add_config_rows(table: Table, name: str, value: object) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            _add_config_rows(table, f"{name}.{key}", nested)
    else:
        # Text keeps paths and strings from being read as Rich markup.
        table.add_row(name, Text(str(value)))


class LoggingConfig(ConfigModel):
    directory: ProjectPath = Field(default=Path("logs"), validate_default=True)
    level: str = "INFO"
    # Loguru time tokens: https://loguru.readthedocs.io/en/stable/api/logger.html
    date_format: str = "DD-MM-YYYY HH:mm:ss"


class DataConfig(ConfigModel):
    directory: ProjectPath = Field(default=Path("data/raw"), validate_default=True)


class Config(BaseSettings, ConfigModel):
    # Source priority: https://pydantic.dev/docs/validation/latest/concepts/pydantic_settings/#customise-settings-sources
    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="CSS_",
        env_nested_delimiter="__",
        yaml_file=PROJECT_ROOT / "config.yaml",
        yaml_file_encoding="utf-8",
        extra="ignore",
    )

    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    data: DataConfig = Field(default_factory=DataConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


@lru_cache
def get_config() -> Config:
    return Config()


if __name__ == "__main__":
    print(f"{PROJECT_ROOT=}")
    get_config().show()

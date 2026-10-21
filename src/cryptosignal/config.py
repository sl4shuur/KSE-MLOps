"""Application settings and runtime preparation helpers."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from pprint import pprint

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class LoggingFormatter(StrEnum):
    COLORED = "ColoredFormatter"
    CONTEXTUAL = "ContextualColorFormatter"


class LoggingConfig(BaseModel):
    directory: Path = Field(default=Path("logs"), validate_default=True)
    level: str = "INFO"
    formatter: LoggingFormatter = LoggingFormatter.COLORED
    date_format: str = "%d-%m-%Y %H:%M:%S"
    full_color: bool = True
    include_function: bool = True
    success_level: int = Field(default=69, ge=1)

    @field_validator("directory")
    @classmethod
    def _under_project_root(cls, directory: Path) -> Path:
        return PROJECT_ROOT / directory


class DataConfig(BaseModel):
    directory: Path = Field(default=Path("data/raw"), validate_default=True)

    @field_validator("directory")
    @classmethod
    def _under_project_root(cls, directory: Path) -> Path:
        return PROJECT_ROOT / directory


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="CSS_",
        env_nested_delimiter="__",
        env_file_encoding="utf-8",
        yaml_file=PROJECT_ROOT / "config.yaml",
        yaml_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "crypto-signal-classification"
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
    pprint(get_config())

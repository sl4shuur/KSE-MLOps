"""Central typed settings: class defaults < config.yaml < .env < environment < constructor."""

from datetime import timedelta
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, ClassVar

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)
from rich.console import Console
from rich.table import Table
from rich.text import Text

from cryptosignal.core.models import CANDLE_INTERVAL

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ProjectPath = Annotated[Path, AfterValidator(lambda p: p if p.is_absolute() else PROJECT_ROOT / p)]


class ConfigModel(BaseModel):
    """Configuration sections share one console presentation."""

    # A renamed or moved setting must fail loudly instead of being ignored.
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    def show(self) -> None:
        table = Table(title=type(self).__name__, header_style="bold cyan", border_style="dim")
        table.add_column("Setting", style="cyan", no_wrap=True)
        table.add_column("Value", overflow="fold")
        values = self.model_dump()
        for index, (name, value) in enumerate(values.items()):
            _add_config_rows(table, name, value)
            if isinstance(value, dict) and index < len(values) - 1:
                table.add_section()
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


class StrategyName(StrEnum):
    EMA_RULE = "ema_rule"
    LOGISTIC_REGRESSION = "logistic_regression"


class StrategyConfig(ConfigModel):
    # ISO 8601 durations such as PT15M or P7D: https://pydantic.dev/docs/validation/latest/api/pydantic/standard_library_types/#timedeltas
    timeframe: timedelta
    lookback: timedelta

    @model_validator(mode="after")
    def _check_durations(self) -> "StrategyConfig":
        if self.timeframe < CANDLE_INTERVAL or self.timeframe % CANDLE_INTERVAL:
            raise ValueError(f"timeframe must be a multiple of the {CANDLE_INTERVAL} base candle")
        if self.lookback < self.timeframe or self.lookback % self.timeframe:
            raise ValueError("lookback must be a multiple of the timeframe")
        return self


class LabelConfig(ConfigModel):
    take_profit_pct: float = Field(gt=0)
    # Research stop level; the stricter adverse filter always rejects an entry first.
    stop_loss_pct: float = Field(gt=0)
    max_adverse_pct: float = Field(gt=0)

    @model_validator(mode="after")
    def _check_levels(self) -> "LabelConfig":
        if not self.max_adverse_pct <= self.stop_loss_pct < self.take_profit_pct:
            raise ValueError("Expected max_adverse_pct <= stop_loss_pct < take_profit_pct")
        return self


class SplitConfig(ConfigModel):
    train_start: AwareDatetime
    validation_start: AwareDatetime
    test_start: AwareDatetime
    end: AwareDatetime

    @model_validator(mode="after")
    def _check_order(self) -> "SplitConfig":
        if not self.train_start < self.validation_start < self.test_start < self.end:
            raise ValueError("Split bounds must increase")
        return self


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
    strategies: dict[StrategyName, StrategyConfig]
    labels: LabelConfig
    split: SplitConfig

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

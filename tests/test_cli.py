from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from cryptosignal.cli_common import parse_datetime
from cryptosignal.config import DataConfig, load_config
from cryptosignal.core.models import CandleBatch, IngestResult, Symbol
from cryptosignal.ingest import cli

ARGUMENTS = (
    "--symbol",
    "BTCUSDT",
    "--start",
    "2025-01-01T00:00:00Z",
    "--end",
    "2025-01-01T01:00:00Z",
)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"),
        ("2025-01-01", "01.01.2025 01:00:00"),
        ("2025-01-01T02:00:00+02:00", "2025-01-01 03:00:00+02:00"),
    ],
)
def test_direct_ingestion_passes_typed_interval(
    tmp_path: Path, monkeypatch, start: str, end: str
) -> None:
    config = load_config(data=DataConfig(directory=tmp_path))
    monkeypatch.setattr(cli, "get_config", lambda: config)

    def ingest(batch: CandleBatch, directory: Path) -> IngestResult:
        assert batch.symbol is Symbol.BTCUSDT
        assert batch.start == datetime(2025, 1, 1, tzinfo=UTC)
        assert batch.end == datetime(2025, 1, 1, 1, tzinfo=UTC)
        assert directory == tmp_path
        return IngestResult(path=directory / "candles.parquet", row_count=60)

    monkeypatch.setattr(cli.bybit, "ingest", ingest)
    result = CliRunner().invoke(cli.ingest, ("--symbol", "BTCUSDT", "--start", start, "--end", end))
    assert result.exit_code == 0
    assert f"Saved 60 candles to {tmp_path / 'candles.parquet'}" in result.output


@pytest.mark.parametrize(
    ("arguments", "expected_exit"),
    [
        (("--help",), 0),
        (("-h",), 0),
        ((), 2),
        (("--symbol", "BTCUSDT", "--start", "bad-date", "--end", "2025-01-01T01:00:00Z"), 1),
        (("--symbol", "BTCUSDT", "--start", "01.01.2025 00:00:01", "--end", "2025-01-02"), 1),
    ],
)
def test_help_and_invalid_arguments_never_download(arguments, expected_exit, monkeypatch) -> None:
    def no_download(*args, **kwargs):
        pytest.fail("CLI must not download data")

    monkeypatch.setattr(cli.bybit, "ingest", no_download)
    result = CliRunner().invoke(cli.ingest, arguments)
    assert result.exit_code == expected_exit
    assert result.output
    if expected_exit == 0:
        for symbol in Symbol:
            assert symbol.value in result.output


def test_ingestion_error_is_readable(monkeypatch) -> None:
    def ingest(batch: CandleBatch, directory: Path) -> IngestResult:
        raise OSError("Disk write failed")

    monkeypatch.setattr(cli.bybit, "ingest", ingest)
    result = CliRunner().invoke(cli.ingest, ARGUMENTS)
    assert result.exit_code == 1
    assert "Disk write failed" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "value",
    [
        "2025-01-01",
        "2025-01-01T00:00:00",
        "2025-01-01 00:00:00",
        "01.01.2025",
        "01.01.2025 00:00:00",
        "01.01.2025 00:00",
        " 01.01.2025 ",
        "2025-01-01T00:00:00Z",
        "2025-01-01T02:00:00+02:00",
        "2024-12-31T19:00:00-05:00",
    ],
)
def test_parse_datetime_normalizes_to_utc(value: str) -> None:
    parsed = parse_datetime(value)
    assert parsed == datetime(2025, 1, 1, tzinfo=UTC)
    assert parsed.tzinfo is UTC


@pytest.mark.parametrize("value", ["", "not-a-date", "31.02.2025", "2025-02-29"])
def test_parse_datetime_rejects_invalid_values(value: str) -> None:
    with pytest.raises(ValueError, match="Unrecognised date/time value"):
        parse_datetime(value)

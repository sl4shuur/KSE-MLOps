"""Code and data versions of a training run, and candles read at exactly that data version."""

import subprocess
from dataclasses import dataclass
from typing import BinaryIO, cast

import pandas as pd
import yaml

# Read DVC-tracked files at a Git revision: https://doc.dvc.org/api-reference/dvcfilesystem
from dvc.api import DVCFileSystem

from cryptosignal.config import PROJECT_ROOT, Config
from cryptosignal.core.models import Symbol


@dataclass(frozen=True)
class Lineage:
    commit: str
    dirty: bool
    data_hash: str


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def resolve_lineage(config: Config, revision: str) -> Lineage:
    """Commit of `revision` and the DVC hash of the raw data recorded in that commit."""
    commit = _git("rev-parse", revision)
    dvc_file = f"{config.data.directory.relative_to(PROJECT_ROOT)}.dvc"
    outs = yaml.safe_load(_git("show", f"{commit}:{dvc_file}"))["outs"]
    return Lineage(
        commit=commit, dirty=bool(_git("status", "--porcelain")), data_hash=outs[0]["md5"]
    )


def read_candles(config: Config, commit: str) -> dict[Symbol, pd.DataFrame]:
    """Candles of every symbol as tracked by DVC at `commit`, fetched from cache or remote."""
    fs = DVCFileSystem(str(PROJECT_ROOT), rev=commit)
    root = f"/{config.data.directory.relative_to(PROJECT_ROOT)}"
    candles = {}
    for symbol in Symbol:
        paths = sorted(fs.find(f"{root}/{symbol}", detail=False, dvc_only=True))
        if not paths:
            raise ValueError(f"No DVC-tracked candles for {symbol} at {commit[:8]}")
        frames = []
        for path in paths:
            with fs.open(path, mode="rb") as file:
                frames.append(pd.read_parquet(cast(BinaryIO, file)))
        merged = pd.concat(frames, ignore_index=True)
        candles[symbol] = merged.drop_duplicates("timestamp").sort_values("timestamp")
    return candles

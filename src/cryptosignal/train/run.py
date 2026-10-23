"""Compare the majority class, the EMA rule, and logistic regression; track the run in MLflow."""

from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.sklearn import log_model
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cryptosignal.config import Config, StrategyName
from cryptosignal.core.custom_logger import get_custom_logger
from cryptosignal.core.models import Signal, Symbol
from cryptosignal.dataset.features import FEATURE_COLUMNS, FEATURE_VERSION, build_features
from cryptosignal.dataset.labels import build_labels
from cryptosignal.dataset.split import Split, assign_splits
from cryptosignal.train.lineage import read_candles, resolve_lineage

logger = get_custom_logger(__name__)

LABELS = [signal.value for signal in Signal]
INPUT_COLUMNS = [*FEATURE_COLUMNS, "symbol"]
EVALUATED_SPLITS = (Split.VALIDATION, Split.TEST)


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    validation_macro_f1: float
    model_version: str | None


def build_rows(
    config: Config, candles: dict[Symbol, pd.DataFrame], strategy: StrategyName
) -> pd.DataFrame:
    """Labeled feature rows of every symbol, each kept only inside its own split."""
    settings = config.strategies[strategy]
    frames = []
    for symbol, frame in candles.items():
        features = build_features(frame, settings)
        labels = build_labels(frame, features.loc[:, "decision_time"], config.labels)
        frames.append(features.merge(labels, on="decision_time").assign(symbol=symbol.value))
    return assign_splits(pd.concat(frames, ignore_index=True), config.split)


def rule_signals(rows: pd.DataFrame, margin_pct: float) -> np.ndarray:
    """EMA rule: (EMA12 - EMA26) / close equals ema_12 - ema_26 in the feature table."""
    gap = rows["ema_12"].to_numpy() - rows["ema_26"].to_numpy()
    margin = margin_pct / 100
    return np.where(
        gap > margin,
        Signal.LONG.value,
        np.where(gap < -margin, Signal.SHORT.value, Signal.NONE.value),
    )


def make_model(config: Config) -> Pipeline:
    # https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html
    # Unknown coins encode as all zeros: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
    inputs = ColumnTransformer(
        [
            ("scale", StandardScaler(), list(FEATURE_COLUMNS)),
            ("coin", OneHotEncoder(handle_unknown="ignore"), ["symbol"]),
        ]
    )

    # Balanced weights use train labels only: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
    classifier = LogisticRegression(
        class_weight="balanced", max_iter=config.train.max_iter, random_state=config.train.seed
    )

    # https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html
    return make_pipeline(inputs, classifier)


def macro_f1(true: pd.Series, predicted: np.ndarray) -> float:
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
    # zero_division accepts 0.0 per the docs; pyright infers `str` from the unannotated default.
    score = f1_score(
        true,
        predicted,
        labels=LABELS,
        average="macro",
        zero_division=0.0,  # pyright: ignore[reportArgumentType]
    )
    return float(score)


def train(
    config: Config,
    revision: str = "HEAD",
    alias: str | None = None,
    reproduces: str | None = None,
) -> TrainResult:
    """Train on the data version of `revision`; register the model unless this is a reproduction."""
    lineage = resolve_lineage(config, revision)
    if lineage.dirty:
        logger.warning("The working tree has uncommitted changes; the run records HEAD anyway")

    candles = read_candles(config, lineage.commit)
    model_rows = build_rows(config, candles, StrategyName.LOGISTIC_REGRESSION)
    rule_rows = build_rows(config, candles, StrategyName.EMA_RULE)

    train_rows = model_rows.loc[model_rows["split"].eq(Split.TRAIN.value)]
    model = make_model(config).fit(train_rows[INPUT_COLUMNS], train_rows["label"])
    majority = str(train_rows["label"].mode().iloc[0])

    metrics = {"train_rows": float(len(train_rows))}
    for split in EVALUATED_SPLITS:
        rows = model_rows.loc[model_rows["split"].eq(split.value)]
        predicted = model.predict(rows[INPUT_COLUMNS])
        metrics[f"{split}_rows"] = float(len(rows))
        metrics[f"{split}_macro_f1"] = macro_f1(rows["label"], predicted)
        metrics[f"majority_{split}_macro_f1"] = macro_f1(
            rows["label"], np.full(len(rows), majority)
        )
        for symbol in Symbol:
            coin = rows["symbol"].eq(symbol.value).to_numpy()
            metrics[f"{split}_macro_f1_{symbol}"] = macro_f1(
                rows["label"].loc[coin], predicted[coin]
            )
        rule = rule_rows.loc[rule_rows["split"].eq(split.value)]
        metrics[f"rule_{split}_macro_f1"] = macro_f1(
            rule["label"], rule_signals(rule, config.train.rule_margin_pct)
        )

    # The feature settings travel with the model, so serving can refuse a different setup.
    spec = {
        "feature_version": FEATURE_VERSION,
        "feature_columns": INPUT_COLUMNS,
        "strategy": config.strategies[StrategyName.LOGISTIC_REGRESSION].model_dump(mode="json"),
        "labels": config.labels.model_dump(mode="json"),
    }
    params = {
        "feature_version": FEATURE_VERSION,
        **{f"strategy_{k}": v for k, v in spec["strategy"].items()},
        **{
            f"rule_{k}": v
            for k, v in config.strategies[StrategyName.EMA_RULE].model_dump(mode="json").items()
        },
        **{f"labels_{k}": v for k, v in spec["labels"].items()},
        **{f"split_{k}": v for k, v in config.split.model_dump(mode="json").items()},
        "seed": config.train.seed,
        "max_iter": config.train.max_iter,
        "rule_margin_pct": config.train.rule_margin_pct,
        "majority_class": majority,
    }
    tags = {
        "git_commit": lineage.commit,
        "git_dirty": str(lineage.dirty),
        "dvc_data_hash": lineage.data_hash,
    }
    if reproduces:
        tags["reproduces"] = reproduces

    client = connect_mlflow(config)

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html#mlflow.start_run
    with mlflow.start_run() as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.sklearn.html#mlflow.sklearn.log_model
        info = log_model(
            model,
            name="model",
            registered_model_name=None if reproduces else config.train.model_name,
            metadata=spec,
        )
    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.models.html#mlflow.models.model.ModelInfo.registered_model_version
    version = info.registered_model_version
    if version is not None:
        # Lineage on the version itself: https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html#mlflow.client.MlflowClient.set_model_version_tag
        for key, value in tags.items():
            client.set_model_version_tag(config.train.model_name, str(version), key, value)
        if alias:
            # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html#mlflow.client.MlflowClient.set_registered_model_alias
            client.set_registered_model_alias(config.train.model_name, alias, str(version))
    logger.success(
        f"Run {run.info.run_id}: validation macro-F1 {metrics['validation_macro_f1']:.4f}, "
        f"rule {metrics['rule_validation_macro_f1']:.4f}, "
        f"majority {metrics['majority_validation_macro_f1']:.4f}"
    )
    return TrainResult(
        run_id=run.info.run_id,
        validation_macro_f1=metrics["validation_macro_f1"],
        model_version=None if version is None else str(version),
    )


def reproduce(config: Config, run_id: str) -> TrainResult:
    """Retrain a logged run from its commit and data version and check its validation score."""
    client = connect_mlflow(config)

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html#mlflow.client.MlflowClient.get_run
    original = client.get_run(run_id)
    commit = original.data.tags["git_commit"]
    current = resolve_lineage(config, "HEAD")
    if current.commit != commit or current.dirty:
        raise ValueError(f"Check out the run's code with a clean tree first: git checkout {commit}")
    result = train(config, revision=commit, reproduces=run_id)
    expected = original.data.metrics["validation_macro_f1"]
    difference = abs(result.validation_macro_f1 - expected)
    if difference > config.train.reproduce_tolerance:
        raise ValueError(
            f"Validation macro-F1 {result.validation_macro_f1:.6f} differs from {expected:.6f} "
            f"by {difference:.6f}, above {config.train.reproduce_tolerance}"
        )
    logger.success(f"Reproduced {run_id} as {result.run_id}: difference {difference:.6f}")
    return result


def connect_mlflow(config: Config) -> MlflowClient:
    """Point MLflow at the tracking server and experiment from config and return a client."""

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html#mlflow.set_tracking_uri
    mlflow.set_tracking_uri(config.train.tracking_uri)

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html#mlflow.set_experiment
    mlflow.set_experiment(config.train.experiment)
    return MlflowClient()

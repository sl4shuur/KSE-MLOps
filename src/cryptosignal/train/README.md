# Training and MLflow

`crypto-train` trains on the raw candles that DVC tracks in the current commit. It compares three models on a time split: the majority class from train, the EMA rule, and logistic regression for all coins with balanced class weights.

Every run logs parameters (strategy settings, label settings, split bounds, feature version, seed), macro-F1 per split and per coin, and the lineage tags `git_commit` and `dvc_data_hash`. The model is registered as `signal-classifier` with the same tags on the version and its feature settings in the model metadata.

Commit the code and data version first, then train and move the `champion` alias to the new version:

```bash
make train ALIAS=champion
```

Reproduce a logged run. The command reads the run's commit and data version from MLflow, requires that commit checked out with a clean tree, reads that data version through DVC, retrains, and fails if validation macro-F1 differs by more than `train.reproduce_tolerance` (0.0001):

```bash
make reproduce RUN=<run_id>
```

## Results

| Model | Validation macro-F1 | Test macro-F1 |
| --- | --- | --- |
| Majority class (NONE) | 0.278 | 0.284 |
| EMA rule | 0.296 | 0.329 |
| Logistic regression | 0.199 | 0.182 |

The EMA rule beats the model. With a 3% take profit, LONG and SHORT are rare, and balanced class weights push the model to predict them too often.

> [!NOTE]
> The registered run ID and the reproduction result will be added after training from a clean tree.

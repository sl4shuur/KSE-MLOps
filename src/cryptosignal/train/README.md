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

Later commits move HEAD away from the run's commit, so check that commit out first and return afterwards. For the registered champion:

```bash
git checkout d1d15aa2f48ef66b862ebdbce5fab5d963ccdef4
```

```bash
make reproduce RUN=90825b1776a94c8f8db51eb88fd89975
```

```bash
git checkout stage-2
```

## Results

| Model | Validation macro-F1 | Test macro-F1 |
| --- | --- | --- |
| Majority class (NONE) | 0.278 | 0.284 |
| EMA rule | 0.296 | 0.329 |
| Logistic regression | 0.199 | 0.182 |

The EMA rule beats the model. With a 3% take profit, LONG and SHORT are rare, and balanced class weights push the model to predict them too often.

## Registered model

| Item | Value |
| --- | --- |
| Model | `signal-classifier` version 2, alias `champion` |
| Run | `90825b1776a94c8f8db51eb88fd89975` |
| `git_commit` | `d1d15aa2f48ef66b862ebdbce5fab5d963ccdef4` (clean tree) |
| `dvc_data_hash` | `a8ad6d30a579693a1d0852f9e6a20e12.dir` |
| Reproduction | `make reproduce RUN=90825b1776a94c8f8db51eb88fd89975` logged run `2372a2da19fa4ef6be6081db4e6a3606` with validation macro-F1 0.1990, difference 0.000000 |

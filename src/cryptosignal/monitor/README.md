# Drift monitoring

A Kubernetes CronJob runs `crypto-monitor drift` every 5 minutes. It compares the requests the ML service received in the last `monitor.window_minutes` (10) with the training reference of the same model version, skips versions with fewer than `monitor.min_rows` (100) rows, pushes the results to the Pushgateway, and Prometheus and Grafana take it from there.

| File | Contents |
| --- | --- |
| `drift.py` | Reference building, the window query, Evidently drift scores, macro-F1 on matured labels, and the Pushgateway push |
| `cli.py` | `crypto-monitor reference` and `crypto-monitor drift` |

## Reference and windows

`make reference` (also run by `make promote`) stores 5,000 rows of a model version's own training split, rebuilt from the DVC data version recorded on its run, with that model's predictions, in the warehouse table `drift_reference`. Each window is split by model version and compared only with that version's reference; a served version without one is pushed as `drift_reference_missing` and skipped, so predictions of one model are never compared with another's.

Each run computes:

| Metric | Meaning |
| --- | --- |
| `drift_feature_score{feature}` | Evidently `DataDriftPreset` score per feature; normed Wasserstein distance, since the reference has more than 1,000 rows |
| `drift_feature_share` | Share of features Evidently marks as drifted |
| `drift_prediction_score` | Jensen-Shannon distance between the predicted class frequencies |
| `drift_macro_f1` | Macro-F1 once at least `monitor.min_labels` (100) labels in the window have matured; labels are joined on `(symbol, strategy, feature_version, decision_time)` |
| `drift_window_rows`, `drift_window_rows_total` | Rows per version and in total; an empty window is reported, not skipped |
| `drift_last_success_timestamp_seconds` | When the job last finished |

Grafana-managed alert rules in `infra/k8s/monitoring/grafana-alerting.yaml` email the owner when `relative_volume` drifts above 0.2, when the job has not finished for 15 minutes, and when no request was logged for an hour. Design section 6.6 explains the threshold.

> [!WARNING]
> Evidently 0.7.23 fails to import with pandas 3 ([issue #1974](https://github.com/evidentlyai/evidently/issues/1974)). `drift_scores` restores the one removed pandas helper before importing Evidently; drop it once a fixed Evidently is released.

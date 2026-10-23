# Features, labels, and splits

These functions are shared by the ETL pipeline, training, and later serving. Inputs are validated 5-minute candles of one symbol.

- `features.py` builds bars of each strategy's `timeframe` and one feature row per decision time from closed bars inside its `lookback`. A gap anywhere in the window drops the row.
- `labels.py` checks the following candles until TP or the adverse limit resolves each side. Unresolved rows are left out, not marked NONE, and every row keeps `label_end_time`.
- `split.py` keeps a row in a split only if its decision time and `label_end_time` both fall inside that split.

Strategies, label settings, and split bounds are in `config.yaml`; durations use ISO 8601, for example `PT15M` or `P7D`. The rules are in design sections 5.1 to 5.4.

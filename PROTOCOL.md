# Raw traces versus temporal differences

**Status: active experimental protocol, not a results page.**

## Question

Adjacent time samples share slow changes in intensity. Temporal differencing may suppress drift and expose short impulses, but it may also amplify noise or remove useful slow motion. Hold the classifier and training split fixed, then measure both outcomes instead of assuming that either representation is universally better.

## Data audit and split

1. Audit file readability, class labels, finite values, shape (10,000 time points × 12 spatial positions) and duplicates. Log exclusions before training.
2. Treat the filename stem before `_single_data_` as a dependent acquisition cluster. This is an audit assumption from the public filenames, not proven collection metadata.
3. Preserve the published test partition. Do not train on it and do not use it to choose checkpoints or preprocessing.
4. Split the training partition once by those clusters. The current frozen split has 9,868 fit rows in 355 clusters and 2,467 validation rows in 85 clusters, with zero file, prefix or byte-identical overlap. Its JSON SHA-256 is `05942795941789907cf1b898d6d58724f37a45f14de32004f233635aa206da3f`.
5. Clustered validation is stronger than random row splitting, but it is still benchmark validation rather than independent field evidence. Report that boundary explicitly.

## Fixed training factors

- two-layer CNN matching the prior student implementation: 7,421 parameters;
- cross-entropy loss;
- Adam, learning rate 0.0001, weight decay 0.00001;
- batch size 100;
- 50 epochs;
- first factorial pass at seed 17, with additional seeds required before claiming stable effects;
- validation macro-F1 recorded after every epoch;
- final-epoch validation metrics are the least selection-biased summary; best-validation epoch is secondary and must be labelled as validation-selected.

The first preprocessing arm follows the prior implementation's per-sample global min–max scaling to integer values 0–255. That is a deliberate compatibility baseline, not a claim that this scaling is optimal.

## Transform and normalization arms

For the temporal-difference arms, cast to floating point before subtracting:

`d[t, s] = x[t, s] - x[t - 1, s]` for `t >= 1`, with `d[0, s] = 0`.

Never difference across spatial positions. The factorial arms are:

| Arm | Temporal transform | Per-sample normalization | Purpose |
|---|---|---|---|
| raw-round | none | min–max, round to integer 0–255 | compatibility baseline |
| diff-round | first temporal difference | same | controlled effect under compatibility preprocessing |
| raw-cont | none | min–max, continuous 0–255 | isolate rounding/quantization |
| diff-cont | first temporal difference | continuous 0–255 | transform × quantization interaction |
| raw-z | none | z-score, population standard deviation | normalization sensitivity |
| diff-z | first temporal difference | z-score | closer to recent literature preprocessing while keeping the old 2D CNN fixed |

Constant inputs are mapped to zeros for min–max arms and protected by a small epsilon for z-score.

## Paired readout

Freeze the split, hyperparameters and arms before final scoring. Save per-sample validation IDs and predictions locally. Use `evaluate.py` for row-level metrics and `compare_grouped.py` for cluster-aware paired comparison.

Primary comparison: final-epoch macro-F1. Secondary endpoints: accuracy, FNR, NAR, best-validation macro-F1, fixed/broken transitions, per-class F1 and per-cluster regressions. Bootstrap the 85 validation clusters, not the 2,467 rows as if they were independent.

If macro-F1 improves but more events are missed, report the trade-off. If results vary in sign by seed, do not claim a consistent gain. Do not infer field alarm rates from the class frequencies of this benchmark.

## Exploratory cascade boundary

If the raw and difference representations show complementary behaviour, an inference-only cascade may be examined as a diagnostic: use the difference model as an event-presence gate and the raw model to choose the event class. This is not a newly trained end-to-end architecture. If its component checkpoints were selected on the same validation split, describe it only as validation-selected proof-of-concept evidence until replicated with frozen final checkpoints and additional seeds.

## Literature boundary

Zhuang et al. (2026) report first-order difference preprocessing with a lightweight **1D** CNN and z-score normalization on this dataset family. The present experiment keeps an older **2D** CNN fixed. A negative or positive difference result here is therefore not a direct confirmation or refutation of that paper; it measures what happens under this particular baseline and validation design.

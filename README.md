# otdr-lab

Does a classifier need the full vibration trace, or just the changes between consecutive samples? This project compares those two representations for six-class φ-OTDR event classification. A wrong event label and a missed alarm have different consequences, so the evaluator reports both.

**Available now:** a dependency-free Python evaluator, a NumPy-based clustered comparison tool and [the planned experiment](PROTOCOL.md). No training pipeline or new benchmark results are included in this release.

## Evaluate predictions

Use Python 3.10 or newer. Each CSV must have a unique sample ID per row and integer labels. This is a **format example**, not measured data:

```csv
id,true,pred
sample-a,0,0
sample-b,1,0
sample-c,2,1
```

```sh
python3 -m unittest -v
python3 evaluate.py raw.csv
python3 evaluate.py raw.csv difference.csv
```

The second form with two files pairs rows by ID, not order. It rejects missing IDs, duplicates and conflicting ground truth. `fixed` counts previously wrong predictions that became correct; `broken` counts the reverse. A wrong-to-wrong change is neither.

## Compare clustered validation rows

Adjacent windows exported from one acquisition are not independent rows. `compare_grouped.py` treats the filename stem before `_single_data_` as a dependent cluster, reports per-cluster changes and bootstraps clusters rather than individual rows:

```sh
python3 compare_grouped.py raw.csv difference.csv --boots 10000
```

The prefix rule is an audit assumption from the public filenames, not proof of the original recording-session boundary. The JSON output includes fixed/broken counts, per-cluster accuracy deltas, and bootstrap percentile intervals for accuracy, macro-F1, FNR and NAR. It requires NumPy; `evaluate.py` itself remains dependency-free.

Labels in order: **0** background, **1** digging, **2** knocking, **3** watering, **4** shaking, **5** walking. Verify label order against your data release. Confusion matrix rows are true classes and columns are predictions. `pairs` counts both directions of a mix-up.

- **Macro-F1:** unweighted mean of six class F1 scores; `null` if any true class is missing.
- **NAR:** background predicted as an event / all predicted events. This is not the false-positive rate over all background samples.
- **FNR:** events predicted as background / all true events. A swap between two event types is not a missed alarm.

Ratios are fractions, not percentages. Undefined ratios are `null`. The evaluator does not check whether a split is independent or whether a prediction came from the claimed model.

## Source and scope

Cao, Su, Jin & Yu (2023), *An open dataset of φ-OTDR events with two classification models as baselines*, Results in Optics, 100372. See the [authors’ data access instructions and reference implementation](https://github.com/BJTUSensor/Phi-OTDR_dataset_and_codes/tree/7f43bd2c09b7229c62d6bc2b0d089bba7980ab02). Respect their non-commercial research terms and citation requirements. No upstream code, traces, model weights or per-sample predictions are redistributed here.

The initial evaluator, tests and protocol were drafted with AI assistance.

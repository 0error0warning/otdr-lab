# Reproduction guide

[Overview](README.md) · [中文说明](README.zh-CN.md) · [Results](RESULTS.md) · [Aggregate plots](results/charts.png)

## What can be reproduced from this release?

| Goal | Inputs | What is checked |
| --- | --- | --- |
| Audit the published tables | Python 3.10+, repository files | Count identities, all seven table bodies, confusion-matrix metrics and point estimates |
| Check the split | Upstream training labels only | Exact sorted fit and validation manifests, including the order of the validation rows |
| Exercise the code | Python environment below; generated fixtures | MAT parsing, optimization, checkpoint reload, paired decisions and CSV scoring |
| Re-run the experiment | Upstream training partition | Fresh weights, validation probabilities, paired evaluation and new clustered intervals |

The data in `results/` describe the original experiments. The public training program is a refactoring of the experimental runner, not the original machine-specific launcher. A new run does not replace those measurements. No equality of GPU training trajectories across machines is assumed.

## 1. Recount and inspect

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/0error0warning/otdr-lab.git
cd otdr-lab
python recount.py --check
python recount.py --all
```

The standard-library scorer uses the same definition for a matrix and for an ID-keyed CSV. `results/validation.json` contains:

- `split`: supports and group counts. `runs`: five pairs of final and validation-selected 6 × 6 matrices. Rows are true labels; columns are predictions. The selected epoch is secondary and uses the same validation set.
- `paired`: control matrices, type-only hits, two saved confidence intervals, a leave-one-group-out diagnostic, and joint counts for each pair with surviving final probabilities. No per-window output or private group list is included.
- `joint[t][a][b]`: number of windows with truth `t`, direct raw decision `a` and cascade decision `b`. Its two marginals must equal the corresponding matrices. Two separate confusion matrices would not tell us how many new misses replaced old ones.
- `mean_iqr`: class means of within-window interquartile ranges after global min–max scaling to 0–255 and before rounding. The diagnostic used the first 20 sorted validation windows in each class, covering just eight prefixes. These means and the interval endpoints are stored summaries; `recount.py` does not regenerate them from signals.

## 2. Environment and quick code check

Use a fresh Python 3.12 environment. In a POSIX shell:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python train.py --smoke --device cpu --out smoke
python cascade.py smoke/round-29
```

On Windows, use `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. The example wheel is for CPU checks on Linux or Windows. For CUDA 12.6, replace the wheel index suffix `cpu` with `cu126` **instead of** installing the CPU wheel. Use a build compatible with your system. The original runs used PyTorch 2.8.0+cu126 on an RTX 4060 Laptop GPU. The replay and small pipeline checks used a CPU build. No GPU is needed for the saved-count audit.

`--smoke` creates short-lived synthetic MAT fixtures at the real input dimensions. Each branch runs for two epochs. These checks yield no benchmark evidence. Use fresh output directories; commands refuse to overwrite old results.

## 3. Obtain the training partition

Follow the [authors’ data access instructions](https://github.com/BJTUSensor/Phi-OTDR_dataset_and_codes/tree/7f43bd2c09b7229c62d6bc2b0d089bba7980ab02) for the release associated with Cao et al.[1][2] Use the data for non-commercial research and acknowledge the article and the authors’ GitHub repository.[2] Only `train/` is required. The public code does not fetch the dataset or use the official test partition.

Replace `DATA` below with the directory containing `train/label.txt` and the six training folders. Each listed MAT file supplies `data`, a 10,000 × 12 unsigned 16-bit intensity array (time × adjacent positions).[2] The class order is:

| ID | Label | Folder |
| ---: | --- | --- |
| 0 | Background | `01_background` |
| 1 | Digging | `02_dig` |
| 2 | Knocking | `03_knock` |
| 3 | Watering | `04_water` |
| 4 | Shaking | `05_shake` |
| 5 | Walking | `06_walk` |

```sh
python split.py DATA/train/label.txt
```

- Labels SHA-256: `8c9342a2a8bdf7548d8e11d974c5117c2a869a63ec3e7ecb80db2084e2da184d`.
- Partition SHA-256: `05942795941789907cf1b898d6d58724f37a45f14de32004f233635aa206da3f` (UTF-8 JSON, indent 1, no trailing newline).
- The byte-level label hash is diagnostic, since line endings can vary. The canonical partition digest is mandatory. Folder and label must agree for every row.

The prefix before `_single_data_`, including its class directory, is a proxy for shared acquisition conditions, not a verified session ID. The first pilot touched 16 prefixes. Their within-class ranks are excluded from validation before shuffling. `split.py` sorts prefixes, applies one seeded shuffle stream (42) across classes and uses a subset sum to match each class target with whole groups. The result is **9,868 fit windows in 355 prefixes** and **2,467 validation windows in 85 prefixes**. Fitting and validation share no prefix or path. The original audit found no byte-identical file across them. This runner also rejects identical decoded signals across the two folds.

The experiment used a training-internal split because many official train and test filenames shared prefixes. That observation alone does not prove duplication. A previous official-test diagnostic was separate: no official-test results are used to estimate the cascade effect here.

## 4. Train matched pairs

For one pair, or all five pairs in a separate output directory:

```sh
python train.py --data DATA --pair round-29 --out runs
python train.py --data DATA --pair all --out full
```

Each pair starts two new networks. Omit `--device` for automatic selection, or require `--device cuda`. The full split is read into memory once per invocation (about 2.76 GiB for the uint16 array alone). Allow headroom for the framework and minibatches. Use an output directory **outside** the dataset. All checkpoints, IDs, probabilities and local CSVs should remain private.

| Pair | Normalization | Seed | Archive coverage at epoch 50 |
| --- | --- | ---: | --- |
| `round-17` | Rounded min–max | 17 | Direct matrices only |
| `cont-17` | Continuous min–max | 17 | Direct and paired analysis |
| `z-17` | Per-window z-score | 17 | Direct and paired analysis |
| `round-29` | Rounded min–max | 29 | Direct and paired analysis |
| `round-43` | Rounded min–max | 43 | Direct and paired analysis |

The measured comparison is **epoch 50**, not the best epoch. Rounded seed 17 lacks the original final per-window outputs. Its selected checkpoints are not substitutes. A new run saves both checkpoints and both final probability matrices, including for `round-17`; any new cascade estimates belong to that new run.

### Signal and network

The raw branch uses the intensity array. The difference branch casts to float32 first, then takes the **signed** difference `x[t,s] - x[t-1,s]`, with a zero first row. It never differences across space. Normalize the whole time-by-space matrix per window:

- `round`: min–max to 0–255, then round to nearest with ties to even.
- `cont`: same scale, no rounding. A constant matrix maps to zero in both min–max arms.
- `z`: subtract the mean and divide by the population standard deviation plus `1e-6`.

Each CNN has two convolutions (5 channels, 200 × 3, stride 50 × 1; then 10 channels, 20 × 2, stride 4 × 1). Both use padding 1, ReLU and 2 × 2 max pooling; only the first pool pads by 1. A 400-to-6 linear layer yields logits. This is an independent implementation of the baseline architecture associated with the dataset.[1][2]

Both branches use cross-entropy, Adam (learning rate `1e-4`, weight decay `1e-5`), batches of 100, no augmentation and the same initialization seed. The training program reseeds before each branch and checks the sequence of minibatch ID digests after training. The selected checkpoint is the earliest best validation macro-F1 within a tolerance of `1e-12`.

## 5. Replay or infer locally

```sh
python cascade.py runs/round-29 --out replay
python evaluate.py replay/R.csv replay/DR.csv
python compare_grouped.py replay/R.csv replay/DR.csv --boots 10000 --seed 7
```

For a single local window, replace `WINDOW.mat` with the path to a compatible non-test sample and run `python model.py runs/round-29 WINDOW.mat`. It loads the two **final** local weight files on CPU. Use only trusted checkpoints. `run.json` binds the outputs of the pair, including checksums. Local analysis outputs can contain filenames; do not publish them.

To evaluate other predictions, supply UTF-8 CSVs with header `id,true,pred`, one unique ID per row, and integer class IDs 0–5. Rows are joined by ID, rejecting different ID sets or conflicting labels. Use the original prefix-based naming convention for cluster inference. IDs without `_single_data_` fall back to their filename stem; this fallback does not establish independence.

### Decision rules and count definitions

- `R` and `D`: six-way argmax of raw or difference probabilities. `M`: argmax after averaging the two probability vectors.
- `RR`, `RD`, `DD`, `DR` and `MM`: first letter supplies a detector, second supplies the type scores. Output background if the first vector's background probability is **at least 0.5**. Otherwise take the argmax among the five event classes of the second vector. `DR` is the fixed cascade. A six-way background win is not the same rule as a 0.5 cutoff.
- A miss is an event called background. A false alarm is background called an event. A wrong type is a detected event assigned another event label. Their sum is the six-way error count.
- FNR divides misses by true events. NAR divides false alarms by **all alerts**, not by the number of background windows.[2] Undefined ratios are `null`. Macro-F1 is the mean of all six class F1 scores, undefined when a true class is missing.
- `fixed` and `broken` refer to exact six-way correctness. Switching between two wrong answers counts as neither. The digging queue counts every predicted digging alert; digging recall conditions on the true class instead.

Resample the 85 prefixes with replacement 10,000 times, reusing each draw for both methods. Recompute metrics on pooled windows in the drawn prefixes, then take the 2.5th and 97.5th percentiles of paired differences, skipping undefined draws and reporting the usable count. These intervals are conditional on the trained models and validation design. They do not account for seed variation or exploratory analysis. Several cutoffs were examined during development; **0.5** is the common reporting rule, not a field-calibrated threshold. Role swaps and equal-weight controls are post hoc.

## 6. Figures

```sh
python figures.py --out plots
```

This produces `tradeoff.svg` and a XeLaTeX gallery (`plots.tex`) of Figures 3–6: confusion matrices, within-window spread, event-only type accuracy and paired intervals. Figure 5 suppresses the background score on **every true event**, not just detected ones. The four plots are computed from released matrices and summaries, not a new training run.

For the PNG preview, install XeLaTeX with TikZ, xeCJK, Fandol, TeX Gyre Termes and Latin Modern Math, then run:

```sh
python -m pip install pypdfium2==5.14.0
python figures.py --out rendered --render
```

To add the two private examples, use `python figures.py --out local-plots --data DATA --case-run runs/round-29`, then compile `plots.tex` inside `local-plots` with XeLaTeX. The two options can also be used separately. Figure 1 takes the upper median by raw background score among true knocks both direct models got wrong but DR corrected. A rerun can yield a different example or none. Figure 2 uses separate upstream windows and the same scale within each column. The published repository contains neither the example scores nor the underlying traces.

## Interpret the comparisons

The gate recovered mostly knocks in the rounded repeats. It did not change any true digging decision. Threshold changes cannot fix an event-type ranking by themselves. Differences in slow components or signal range are possible explanations, not demonstrated causes. Both seeds use the same validation set. Window counts cannot establish field detection distance, alarm volume per hour, review time or performance on unseen disturbances.

## Sources

[1] https://www.sciencedirect.com/science/article/pii/S266695012300024X — Cao X, Su Y, Jin Z, Yu K. An open dataset of φ-OTDR events with two classification models as baselines. Results in Optics, 2023, 10: 100372. DOI: 10.1016/j.rio.2023.100372.

[2] https://github.com/BJTUSensor/Phi-OTDR_dataset_and_codes/tree/7f43bd2c09b7229c62d6bc2b0d089bba7980ab02 — BJTUSensor. Phi-OTDR_dataset_and_codes. Dataset access, reference implementations and use conditions, revision 7f43bd2.

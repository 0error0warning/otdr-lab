# φ-OTDR: detecting a disturbance and identifying it

[中文说明与复核步骤](README.zh-CN.md) · [Validation tables](RESULTS.md) · [Figures](results/charts.png) · [Reproduction guide](PROTOCOL.md)

A knock labeled as digging and a knock labeled as background both count as classification errors. If every non-background prediction triggers an alarm, only the second error leaves the system silent.

At seed 17, taking the first temporal difference cut six-way accuracy from **92.54% to 75.56%**, yet the model missed **2 events instead of 32**. Errors between event types rose from 142 to 598. That suggested using the difference model to decide **when to alert** and the raw model to decide **what happened**.

![Missed events and wrong event types for the two paired reruns](results/tradeoff.svg)

The cascade is a decision rule on two independently trained, 7,421-parameter CNNs. It needs no third model:

```python
def classify(raw, diff):          # six Softmax scores from each model
    if diff[0] >= 0.5:           # background probability
        return 0
    return 1 + raw[1:].argmax()  # five event types only
```

The difference gate alone gives the same alarms. The raw model supplies the event label.

## Check the numbers without installing packages

[Download the v1.0.0 source ZIP](https://github.com/0error0warning/otdr-lab/archive/refs/tags/v1.0.0.zip) or clone the tag. In the extracted directory, with Python 3.10 or newer:

```sh
python recount.py
python recount.py --check
```

The first command recomputes the headline comparisons. The second checks [all seven tables and the appendix](RESULTS.md) against [aggregate counts](results/validation.json). `--all` prints Markdown; `--json` exports the seven table bodies. No network access or GPU is needed for the recount. It verifies arithmetic, not training or the origin of individual predictions.

## What changed on the same windows?

| Rounded input | Misses, raw vs cascade | False alarms | Wrong event type | Correct digging labels |
| --- | ---: | ---: | ---: | ---: |
| Seed 29 | 28 vs 4 | 8 vs 1 | 182 vs 183 | 364 vs 364 |
| Seed 43 | 21 vs 3 | 16 vs 2 | 179 vs 180 | 384 vs 384 |

At seed 29, the net reduction hides 27 recovered events and 3 new misses. At seed 43, all 9 background windows previously labeled as digging left the review queue. The remaining false digging alert came from a **different** window. Neither run changed a single decision on the 402 true digging windows. Separating digging from walking calls for a better type classifier, not just a new threshold.

**The cascade did not minimize misses.** Applying both decisions to the mean probability vector missed just 1 window per seed, but raised 6 and 3 false alarms instead of 1 and 2. [Table 7](RESULTS.md) makes this trade-off explicit.

Both seeds reuse the same 2,467 training-internal validation windows in 85 filename-prefix groups. The 95% paired group-bootstrap interval for the change in miss rate at seed 29 spans zero (-3.322 to +0.111 percentage points). These are exploratory validation results, not independent field trials or a claim that the cascade wins every metric.

## Run the models

The [guide](PROTOCOL.md) covers the data layout, exact partition fingerprint, six preprocessing arms, all 10 training runs and inference. Once the dependencies are installed, `python train.py --smoke --device cpu --out smoke` runs two short branches on generated fixtures. For measured data, start with `python train.py --data DATA --pair round-29 --out runs` using a new output directory.

- [Split construction](split.py) · [Model and preprocessing](model.py) · [Paired training](train.py)
- [Cascade and controls](cascade.py) · [Scoring](evaluate.py) · [Grouped comparison](compare_grouped.py) · [Figure generator](figures.py)

## Data and attribution

The data come from Cao et al. and BJTUSensor.[1][2] Obtain the data from the authors for non-commercial research and cite both sources.[2] This repository contains an independent implementation and aggregate results, not the upstream source code, recordings, record-level predictions or pretrained weights. Training creates checkpoints locally.

I focused on reducing missed events without losing the ability to identify them. AI tools assisted with literature search, implementation, experiment execution, checks, plots and drafting.

## Sources

[1] https://www.sciencedirect.com/science/article/pii/S266695012300024X — Cao X, Su Y, Jin Z, Yu K. An open dataset of φ-OTDR events with two classification models as baselines. Results in Optics, 2023, 10: 100372. DOI: 10.1016/j.rio.2023.100372.

[2] https://github.com/BJTUSensor/Phi-OTDR_dataset_and_codes/tree/7f43bd2c09b7229c62d6bc2b0d089bba7980ab02 — BJTUSensor. Phi-OTDR_dataset_and_codes. Dataset access, reference implementations and use conditions, revision 7f43bd2.

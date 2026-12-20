# Raw traces versus temporal differences

**Status: proposed comparison, not a results page.**

## Question

Adjacent time samples share slow changes in intensity. Differencing may suppress that drift and expose short impulses, but it may also amplify noise or remove useful slow motion. Hold model capacity fixed and measure both outcomes.

## Inputs and controls

1. Audit file readability, class labels, finite values, shape (10,000 time points × 12 spatial positions) and duplicates. Log exclusions before training. Check for acquisition identifiers; keep related windows together when possible. If group identities are unavailable, disclose that sample-level scores cannot establish cross-session generalization.
2. Preserve the published test partition. Split the training partition once into training and validation sets (target 80:20, stratified where feasible; seed 42). Freeze IDs and verify disjointness. A previously inspected test set is a retrospective benchmark, not unseen confirmation.
3. **A:** original trace. **B:** cast to float before subtracting; use `d[t, s] = x[t, s] - x[t-1, s]` for `t >= 1`, with `d[0, s] = 0`. Never difference across spatial positions. For both arms apply the same per-sample min–max scaling to [0, 1] after transformation; flag constant inputs and map them to zeros. This is a new paired baseline, not a bit-exact replication of earlier preprocessing.
4. Use the same two-layer CNN, cross-entropy, Adam (learning rate 0.0001, weight decay 0.00001), batch size 100 and 50 epochs. Pair initial weights and minibatch order within each seed (17, 29, 43). Select each checkpoint by highest validation macro-F1, breaking ties in favor of the earliest epoch. Do not tune on test predictions.

## Readout

Freeze both arms before final scoring. Save predictions locally for every seed. Run `evaluate.py` on each matched pair. Report all paired changes in macro-F1 (primary), FNR, NAR and accuracy, plus their means and ranges. Keep the number of newly broken cases alongside fixes. Examine watering vs shaking and walking vs knocking in both directions, including cases displaced into a third class. These pairs were identified retrospectively; they are diagnostic, not independent endpoints.

If macro-F1 improves but more events are missed, report the trade-off. If results vary in sign by seed, do not claim a consistent gain. Do not infer field alarm rates from the class frequencies of this benchmark.

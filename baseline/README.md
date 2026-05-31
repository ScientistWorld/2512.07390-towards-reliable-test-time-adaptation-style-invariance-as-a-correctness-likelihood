# Baselines

The benchmark evaluator scores all confidence streams present in a prediction
artifact. The reproduced artifacts include reference confidence streams next to
the proposed confidence stream so every method is judged on the same labels,
predictions, and online target order.

Use `scripts/baseline.sh` to regenerate and score the available reference
streams through the same artifact-based evaluator used for submitted methods.

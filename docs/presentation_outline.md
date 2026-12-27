# CycleSight study presentation

1. **How early can we estimate lifetime?** Show one demo cell at cycles 10 and 100. Distinguish total life from remaining cycles.
2. **What stayed hidden during training?** Show the 41 training cells and the two held-out batches. Explain why all observations of one cell stay together.
3. **Which models transferred between batches?** Compare Ridge, Gaussian process regression and LightGBM in the [model table](../artifacts/report.md). Explain the change in ranking.
4. **What did neural training add?** Show the five-seed results and the stack weights. Explain the zero weights on neural models and the distinction between seed averages and ensemble predictions.
5. **Where did Ridge fail?** Show the [primary parity plot](../artifacts/paper/figures/parity_primary_best_tier1.pdf). Trace the largest overestimate and the prediction below the observed cutoff.
6. **How much uncertainty remains?** Compare empirical coverage and width using the [calibration plot](../artifacts/paper/figures/reliability_matr.pdf). Explain when labels become available in the adaptive audit.
7. **What changes under a new protocol?** Show CLO, CALCE and HUST errors with the labeled support counts. End with the need for an independent validation batch.

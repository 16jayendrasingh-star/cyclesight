# CycleSight model card

**Intended use.** The interactive demo estimates total cycle life from early discharge measurements. For an observed cutoff of K cycles, remaining life is estimated as the predicted lifetime minus K, floored at zero. The serving bundles cover 10, 20, 30, 50, 75 and 100 cycles.

**Training and selection.** Ridge was selected on training folds of MATR batch 1. The [machine-readable card](../artifacts/model_card.json) records the 100-cycle evaluation. The neural explanations and weighted ensemble are offline experiments. The displayed health trajectory and knee are illustrative.

**Measured limitations.** The 100-cycle Ridge model had RMSE of 257.0 and 324.1 cycles on batches 2 and 3. The nominal 90% CV+ interval covered 46.5% of batch 2. The pooled Ridge interval covered 24 of 43 cells (55.8%) at the same nominal level. See the [interval audit](../artifacts/interval_audit.json) and [study](report.md) for the evaluation settings.

**Scope.** Use the estimates for research comparisons. Chemistry, protocol and batch changes affect errors. Additional measurements are needed for RWTH and Battery Archive. The transfer results use a separate capacity-only model and cannot establish coverage for the demo.

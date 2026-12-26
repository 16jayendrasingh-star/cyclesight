# How well do 100 cycles predict battery lifetime?

The [results and cell-level errors](../artifacts/report.md) show substantial variation across batches. We used 41 cells from the first MATR batch for model development. We held out 43 and 40 cells from the other batches. Each cell contributes a single prediction per model to the 100-cycle comparison, with neural outputs averaged across seeds.

## Model selection and batch shift

Training-fold error selected Ridge. The Gaussian process gave the smallest primary RMSE (161.5 cycles), while LightGBM gave the smallest secondary RMSE (192.6 cycles) among the models in the stack comparison. Choosing a winner separately after observing each test batch would give an optimistic estimate of future performance.

The stack reduced RMSE relative to Ridge by 52.2 and 35.6 cycles. Paired resampling of cells put both 95% intervals below zero for stack minus Ridge. The same two batches were used to compare several models. These comparisons are exploratory. A further independent batch would be needed to evaluate a revised serving choice.

## Error analysis

The [ten largest primary Ridge errors](../artifacts/worst_cells.csv) fall into three groups.

| Pattern | Cells | Interpretation |
|---|---|---|
| Overestimates above 500 cycles | c025, c023, c003, c021 | Actual lives ranged from 335 to 527 cycles. These four errors dominate squared loss. |
| Smaller overestimates | c020, c045 | Estimates exceeded recorded life by 293 and 232 cycles. |
| Underestimates | c017, c010, c036, c001 | The most extreme relative failure was c001. Its estimate of 7.8 cycles falls below the 100 cycles already observed. |

These are descriptive groups. The residuals alone cannot identify a chemical cause. For the primary batch, 90% nominal CV+ intervals covered 20 of 43 outcomes. Adaptive calibration reached 39 of 43 with a mean width of about 2,965 cycles, assuming earlier outcomes were available in cell ID order. This assumption limits interpretation for simultaneous forecasts.

## Transfer

The Colab CPU rerun used a capacity-only Ridge model. Without labeled target cells, RMSE was 177.8 cycles on CLO, 499.0 on CALCE and 768.4 on HUST. All 77 HUST archive identifiers were present in the extracted feature table. Ten CALCE cells passed the evaluation filters. Each support size uses one sampled subset. Those scores are sensitive to the choice of cells, particularly on CALCE.

The [model card](model_card.md) describes serving limits. [Benchmark figures and tables](../artifacts/paper/) accompany the measurements.

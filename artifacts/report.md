# Drona battery lifetime study

The lowest training-fold RMSE selected ridge. The model uses the first 100 cycles.

Primary RMSE was 257.0 cycles. Secondary RMSE was 324.1 cycles.

## Largest primary errors

Positive residuals overestimate life. Negative residuals underestimate life.

| cell_id          |   actual |   predicted |   residual |   absolute_error |
|:-----------------|---------:|------------:|-----------:|-----------------:|
| MATR_batch2_c025 |    461.0 |      1464.3 |     1003.3 |           1003.3 |
| MATR_batch2_c023 |    527.0 |      1299.2 |      772.2 |            772.2 |
| MATR_batch2_c003 |    335.0 |      1044.9 |      709.9 |            709.9 |
| MATR_batch2_c021 |    489.0 |       990.6 |      501.6 |            501.6 |
| MATR_batch2_c020 |    502.0 |       794.5 |      292.5 |            292.5 |
| MATR_batch2_c017 |    494.0 |       221.4 |     -272.6 |            272.6 |
| MATR_batch2_c045 |    487.0 |       718.8 |      231.8 |            231.8 |
| MATR_batch2_c010 |    561.0 |       362.5 |     -198.5 |            198.5 |
| MATR_batch2_c036 |    535.0 |       364.0 |     -171.0 |            171.0 |
| MATR_batch2_c001 |    148.0 |         7.8 |     -140.2 |            140.2 |

## Calibration

The deployed interval uses pooled training-fold errors. Model selection shares these folds. Coverage is empirical. The adaptive audit reveals one lifetime after each prediction in cell ID order.

| method              |   nominal |   coverage |   mean_width |
|:--------------------|----------:|-----------:|-------------:|
| CV+                 |     0.800 |      0.349 |      206.880 |
| ACI (cell ID order) |     0.800 |      0.767 |     1357.415 |
| CV+                 |     0.900 |      0.465 |      262.185 |
| ACI (cell ID order) |     0.900 |      0.907 |     2964.947 |
| CV+                 |     0.950 |      0.581 |      362.222 |
| ACI (cell ID order) |     0.950 |      0.953 |     5846.905 |
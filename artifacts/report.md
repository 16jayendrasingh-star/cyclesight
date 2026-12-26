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

## Predictions after 100 cycles

RMSE in cycles on 43 primary and 40 secondary cells. Each neural prediction averages five seeds. The table compares models on the held-out batches. The deployed model was selected using training folds only.

| model      |   primary_test |   secondary_test |
|:-----------|---------------:|-----------------:|
| cnn        |          291.4 |            472.8 |
| gpr        |          161.5 |            266.4 |
| hybrid     |          365.8 |            365.2 |
| lightgbm   |          213.3 |            192.6 |
| no_fusion  |          287.9 |            414.5 |
| no_physics |          457.4 |            323.2 |
| ridge      |          257.0 |            324.1 |
| ssl        |          356.5 |            370.5 |
| stack      |          204.8 |            288.5 |

The stack uses normalized nonnegative weights fitted on out-of-fold predictions from the training cells (ridge 72.4%, lightgbm 7.4%, gpr 20.2%).

### Stack versus ridge

Negative values favor the stack. Intervals use 10,000 paired bootstrap samples of cells within each test batch, holding fitted models fixed. These intervals omit training variability and shifts to new batches.

| split          |   RMSE change |   lower 95% |   upper 95% |
|:---------------|--------------:|------------:|------------:|
| primary_test   |         -52.2 |       -77.9 |       -19.5 |
| secondary_test |         -35.6 |       -45.0 |       -28.1 |

## Transfer after 100 cycles

A capacity-only Ridge model uses the MATR training batch and the listed number of labeled target cells (support). Errors are in cycles. Each support size changes the test subset, so the scores cannot isolate the effect of adding labels.

| dataset   |   support |   test |   rmse |   mae |
|:----------|----------:|-------:|-------:|------:|
| CALCE     |         0 |     10 |  499.0 | 342.7 |
| CALCE     |         1 |      9 |  284.3 | 219.1 |
| CALCE     |         2 |      8 |  366.0 | 235.2 |
| CLO       |         0 |     45 |  177.8 | 144.2 |
| CLO       |         4 |     41 |  209.9 | 175.0 |
| CLO       |         9 |     36 |  192.7 | 162.6 |
| HUST      |         0 |     77 |  768.4 | 643.8 |
| HUST      |         7 |     70 |  393.9 | 303.8 |
| HUST      |        15 |     62 |  301.0 | 231.2 |
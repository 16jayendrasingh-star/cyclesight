# CycleSight battery lifetime study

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
| CV+                 |     0.800 |      0.349 |      208.368 |
| ACI (cell ID order) |     0.800 |      0.767 |     1357.415 |
| CV+                 |     0.900 |      0.488 |      269.791 |
| ACI (cell ID order) |     0.900 |      0.907 |     2964.947 |
| CV+                 |     0.950 |      0.674 |      363.900 |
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

## Training with limited lifetime labels

Ten epochs of masked pretraining used the 41 training curves. Fine-tuning and scratch runs used identical labeled subsets of four or eight cells. The table gives mean RMSE in cycles and sample standard deviation across five paired seeds.

| split          |   labels | model   |   rmse_mean |   rmse_sd |
|:---------------|---------:|:--------|------------:|----------:|
| primary_test   |        4 | scratch |       412.9 |    140.7  |
| primary_test   |        4 | ssl     |       335.8 |    108    |
| primary_test   |        8 | scratch |       507.2 |    132.6  |
| primary_test   |        8 | ssl     |       469.2 |    120.9  |
| secondary_test |        4 | scratch |       362.6 |     40.9  |
| secondary_test |        4 | ssl     |       392.5 |     56.59 |
| secondary_test |        8 | scratch |       331.7 |     28.78 |
| secondary_test |        8 | ssl     |       335.4 |     47.46 |

## Health trajectories and knee timing

The 20 held-out transformer checkpoints were evaluated after 100 cycles. Health RMSE is measured at 64 positions aligned by observed lifetime. Knee MAE is in cycles. The monotone output head enforces the direction of change.

| model      | split          |   seeds |   soh_rmse |   knee_mae |   increases |   transitions |
|:-----------|:---------------|--------:|-----------:|-----------:|------------:|--------------:|
| hybrid     | primary_test   |       5 |    0.02066 |     242.7  |           0 |         13545 |
| hybrid     | secondary_test |       5 |    0.01374 |     253.9  |           0 |         12600 |
| no_fusion  | primary_test   |       5 |    0.02079 |     178.6  |           0 |         13545 |
| no_fusion  | secondary_test |       5 |    0.01376 |     294.7  |           0 |         12600 |
| no_physics | primary_test   |       5 |    0.09083 |      66.27 |           0 |         13545 |
| no_physics | secondary_test |       5 |    0.08898 |     433.3  |           0 |         12600 |
| ssl        | primary_test   |       5 |    0.02071 |     238.1  |           0 |         13545 |
| ssl        | secondary_test |       5 |    0.01376 |     254.1  |           0 |         12600 |

## Feature removal

Ridge RMSE in cycles when one group of inputs is excluded. These held-out comparisons are exploratory.

| removed     |   features |   primary_test |   secondary_test |
|:------------|-----------:|---------------:|-----------------:|
| none        |         39 |          257   |            324.1 |
| capacity    |         29 |          217   |            217.8 |
| resistance  |         35 |          150.9 |            277.1 |
| charge      |         36 |          150.3 |            259.4 |
| thermal     |         35 |          169.7 |            218.9 |
| curve       |         29 |          156.4 |            396   |
| derivatives |         31 |          146.4 |            290.5 |

## Uncertainty across datasets

Nominal coverage is 90%. Only shared capacity features are used. GPR and normalized conformal use 26 fitting and 15 calibration-source cells, with calibration labels used only for normalized conformal. Ridge uses all 41 source cells. Adaptive calibration observes prior outcomes in cell ID order. Width and Winkler scores are in cycles, Gaussian CRPS is in log10 cycles. The worst group is the less covered side of each dataset's lifetime median.

| domain         | method        |   n |   coverage |        width |     winkler |   worst_group |   crps_log10 |
|:---------------|:--------------|----:|-----------:|-------------:|------------:|--------------:|-------------:|
| primary_test   | GPR           |  43 |     0.4651 | 1096         | 3397        |        0.4545 |      0.2172  |
| primary_test   | Normalized CP |  43 |     0.4884 | 1256         | 3124        |        0.4545 |     --       |
| primary_test   | Ridge CV+     |  43 |     0.9767 | 1499         | 1551        |        0.9545 |     --       |
| primary_test   | Ridge ACI     |  43 |     0.8837 | 1407         | 1514        |        0.8182 |     --       |
| secondary_test | GPR           |  40 |     0.875  | 1003         | 2159        |        0.75   |      0.1052  |
| secondary_test | Normalized CP |  40 |     0.925  | 1154         | 2155        |        0.85   |     --       |
| secondary_test | Ridge CV+     |  40 |     0.9    | 1456         | 1590        |        0.85   |     --       |
| secondary_test | Ridge ACI     |  40 |     0.9    | 1174         | 1927        |        0.8    |     --       |
| CALCE          | GPR           |  10 |     0      | 1452         | 6277        |        0      |      0.5891  |
| CALCE          | Normalized CP |  10 |     0      | 1679         | 5732        |        0      |     --       |
| CALCE          | Ridge CV+     |  10 |     0.6    |    1.272e+04 |    1.39e+04 |        0.4    |     --       |
| CALCE          | Ridge ACI     |  10 |     0.8    | 5118         | 5503        |        0.6    |     --       |
| CLO            | GPR           |  45 |     1      | 1344         | 1344        |        1      |      0.07092 |
| CLO            | Normalized CP |  45 |     1      | 1553         | 1553        |        1      |     --       |
| CLO            | Ridge CV+     |  45 |     1      | 1477         | 1477        |        1      |     --       |
| CLO            | Ridge ACI     |  45 |     0.9333 |  775.4       |  825.1      |        0.8696 |     --       |
| HUST           | GPR           |  77 |     0.7143 | 1452         | 2686        |        0.4054 |      0.1815  |
| HUST           | Normalized CP |  77 |     0.8442 | 1679         | 2059        |        0.6757 |     --       |
| HUST           | Ridge CV+     |  77 |     0.6753 | 5836         | 7943        |        0.5946 |     --       |
| HUST           | Ridge ACI     |  77 |     0.9091 | 3750         | 4238        |        0.8108 |     --       |

## Leave one dataset out

The models pool MATR training cells with the other available external sources. The target contributes no training labels. Different protocols and chemistries vary together.

| dataset   |   training_cells |   test_cells |   rmse |   mae |   bias |
|:----------|-----------------:|-------------:|-------:|------:|-------:|
| CALCE     |              163 |           10 |  750.6 | 685.3 |  685.3 |
| CLO       |              128 |           45 |  249   | 205.9 | -170.5 |
| HUST      |               96 |           77 |  828.4 | 761.5 | -761.5 |

## Paired model comparisons

RMSE changes are relative to Ridge, in cycles. Bounds use 10,000 paired bootstrap samples. Wilcoxon tests compare absolute errors with Holm adjustment across both batches.

| split          | model      |   delta_rmse |      low |   high |         p |    holm_p |
|:---------------|:-----------|-------------:|---------:|-------:|----------:|----------:|
| primary_test   | cnn        |       34.42  |  -87.04  | 172.8  | 0.0001376 | 0.001376  |
| primary_test   | hybrid     |      108.8   |    2.271 | 231.3  | 1.074e-06 | 1.504e-05 |
| primary_test   | no_fusion  |       30.92  |  -76.18  | 153.7  | 6.351e-05 | 0.0006986 |
| primary_test   | no_physics |      200.4   |   94.18  | 322.9  | 3.969e-08 | 5.954e-07 |
| primary_test   | ssl        |       99.51  |   -7.08  | 222.1  | 1.378e-06 | 1.791e-05 |
| primary_test   | lightgbm   |      -43.65  | -151.2   |  79.97 | 0.0006871 | 0.005746  |
| primary_test   | gpr        |      -95.51  | -216     |  35.04 | 0.1276    | 0.511     |
| primary_test   | stack      |      -52.19  |  -77.94  | -19.53 | 0.1022    | 0.511     |
| secondary_test | cnn        |      148.7   |   68.49  | 228.5  | 0.001682  | 0.01178   |
| secondary_test | hybrid     |       41.04  |  -36.16  | 113.4  | 0.1058    | 0.511     |
| secondary_test | no_fusion  |       90.38  |   11.96  | 166.3  | 0.3269    | 0.511     |
| secondary_test | no_physics |       -0.897 |  -71.02  |  64.72 | 0.03097   | 0.1858    |
| secondary_test | ssl        |       46.32  |  -30.93  | 119.2  | 0.1281    | 0.511     |
| secondary_test | lightgbm   |     -131.5   | -200.7   | -53.87 | 0.0006385 | 0.005746  |
| secondary_test | gpr        |      -57.74  |  -92.99  | -25.81 | 5.371e-06 | 6.445e-05 |
| secondary_test | stack      |      -35.62  |  -44.98  | -28.14 | 3.163e-09 | 5.061e-08 |

## Serving coverage at each observation horizon

Each row evaluates the exported prediction path against the same 43 primary cells.

|   cutoff |   nominal |      n |   covered |   coverage |   mean_width |
|---------:|----------:|-------:|----------:|-----------:|-------------:|
|   10.000 |     0.800 | 43.000 |     5.000 |      0.116 |      497.444 |
|   10.000 |     0.900 | 43.000 |     7.000 |      0.163 |      644.474 |
|   10.000 |     0.950 | 43.000 |    20.000 |      0.465 |     1222.060 |
|   20.000 |     0.800 | 43.000 |     7.000 |      0.163 |      266.681 |
|   20.000 |     0.900 | 43.000 |    10.000 |      0.233 |      420.002 |
|   20.000 |     0.950 | 43.000 |    14.000 |      0.326 |      584.095 |
|   30.000 |     0.800 | 43.000 |    13.000 |      0.302 |      362.116 |
|   30.000 |     0.900 | 43.000 |    40.000 |      0.930 |      867.065 |
|   30.000 |     0.950 | 43.000 |    43.000 |      1.000 |     3214.133 |
|   50.000 |     0.800 | 43.000 |    18.000 |      0.419 |      186.798 |
|   50.000 |     0.900 | 43.000 |    26.000 |      0.605 |      261.649 |
|   50.000 |     0.950 | 43.000 |    28.000 |      0.651 |      285.426 |
|   75.000 |     0.800 | 43.000 |    12.000 |      0.279 |      220.135 |
|   75.000 |     0.900 | 43.000 |    19.000 |      0.442 |      297.467 |
|   75.000 |     0.950 | 43.000 |    28.000 |      0.651 |      361.467 |
|  100.000 |     0.800 | 43.000 |    22.000 |      0.512 |      178.849 |
|  100.000 |     0.900 | 43.000 |    24.000 |      0.558 |      212.002 |
|  100.000 |     0.950 | 43.000 |    31.000 |      0.721 |      314.326 |

## Fixed target cells for each support budget

Mean RMSE and sample standard deviation in cycles over five seeds. Each repetition sets aside the largest support pool and tests every model on the same remaining cells. The very large CALCE errors remain in the analysis.

| dataset   |   support |   test |     mean |      std |
|:----------|----------:|-------:|---------:|---------:|
| CALCE     |         0 |      8 |   440.29 |   136.75 |
| CALCE     |         1 |      8 | 24366.11 | 32247.83 |
| CALCE     |         2 |      8 |  2229.60 |  4038.32 |
| CLO       |         0 |     36 |   180.17 |     6.95 |
| CLO       |         4 |     36 |   193.48 |    12.97 |
| CLO       |         9 |     36 |   190.62 |     7.12 |
| HUST      |         0 |     62 |   763.90 |    34.42 |
| HUST      |         7 |     62 |   328.31 |    98.07 |
| HUST      |        15 |     62 |   334.52 |    81.08 |

## Interpretation

Masked pretraining reduced mean RMSE for both small training budgets in the primary batch. The secondary batch favored training from scratch at both budgets. Errors vary substantially across seeds.

All evaluated trajectory heads produced nonincreasing curves. The architecture constrains the shape even when the physics penalties are disabled. Monotonicity alone cannot establish accurate lifetime or knee forecasts.

The interval widths and calibration gaps vary sharply across domains. Capacity-only transfer and leave-one-dataset-out results mix protocol, laboratory and chemistry differences. Additional datasets are needed for a controlled chemistry comparison.
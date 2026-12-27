# CycleSight explained

CycleSight investigates whether the first 10–100 charge and discharge cycles of a battery cell can help predict its eventual lifetime. It includes data processing, model comparisons, uncertainty estimates, experiments on other datasets, and an interactive demo. This guide explains the ideas and the results in plain language.

## The question

A battery lifetime test repeatedly charges and discharges a cell until it reaches a chosen end-of-life threshold. That can take a long time. CycleSight asks whether measurements from the beginning of that test can estimate its eventual lifetime.

If a model predicts a total lifetime of 800 cycles after 100 observed cycles, the estimated remaining useful life (RUL) is 700 cycles. CycleSight supports cutoffs of 10, 20, 30, 50, 75 and 100 cycles. Later cutoffs give the model more observations but require waiting longer.

## Battery concepts

A **cell** is an individual battery unit. A pack can contain many cells. The experiments here evaluate individual cells.

A **cycle** is a unit of charge and discharge under a defined testing protocol. Exact cycle definitions depend on the experiment.

**Capacity**, measured in ampere-hours (Ah), describes how much electrical charge a cell delivers under specified conditions. It generally declines with use, although measured values depend on temperature, current, voltage limits and other test conditions.

**State of health** (SOH) describes condition relative to a reference. In this capacity-based setting, think of it approximately as measured capacity divided by reference capacity. A cell delivering 0.9 Ah against a 1.0 Ah reference has an SOH of approximately 90%.

The main task defines **end of life** using an 80% SOH threshold. A cell reaching that threshold has not necessarily stopped working. Whether a cell should be replaced depends on its application and other measurements.

**Remaining useful life** is the predicted time or cycles left before the selected threshold. CycleSight subtracts observed cycles from predicted total lifetime and floors the result at zero. If the estimated lifetime falls below cycles already observed, the dashboard flags the contradiction.

## Early measurements and features

The model receives numerical summaries called **features**. They describe early measurements, including capacity at selected cycles, capacity trends, internal resistance summaries, charging-time measures, discharge curves and, in some comparisons, temperature. These may contain signals associated with later degradation.

A discharge curve describes behavior across the discharge process, including voltage and delivered capacity. Comparing curves from two cycles can reveal changes that a single capacity number misses. The change in capacity at corresponding voltages is often written **ΔQ(V)**. Features derived from **dQ/dV**, the change in capacity with voltage, summarize the curve's shape and peaks.

A feature's association with predicted lifetime does not establish a physical cause. Features can be correlated with one another and with test conditions. New cells require measurements processed into the format expected by the project. The demo currently uses included sample cells.

## Datasets and splits

The main MATR evaluation uses 124 cells split by batch.

| Group | Cells | Purpose |
|---|---:|---|
| Batch 1 | 41 | Training and model development |
| Batch 2 | 43 | Primary held-out test |
| Batch 3 | 40 | Secondary held-out test |

The project also reports transfer evaluations using 45 CLO cells, 77 HUST cells and 10 eligible CALCE cells. RWTH and additional Battery Archive evaluations await source files.

A held-out test uses cells not fitted during training to estimate performance on unseen cells. Splitting **by cell** matters because a cell contributes many measurements. Allowing measurements from the same cell into training and testing could create data leakage and an overly optimistic score.

The training batch also uses five-fold cross-validation. The training cells are divided into five groups. Each group is predicted by a model fitted on the other four, producing out-of-fold predictions. This supports model comparison using development data, though 41 cells still leave substantial uncertainty.

## Models and design choices

**Ridge regression** combines features using learned weights and penalizes large coefficients. It is fast, interpretable and useful as a baseline for a small dataset. Training-fold performance selected Ridge for the demo.

**Gaussian process regression** can represent nonlinear relationships and supplies model-based uncertainty. Its uncertainty still needs empirical evaluation.

**LightGBM** combines decision trees and can capture nonlinear patterns and interactions in tabular features.

The project also trained convolutional and transformer-based **neural models**. These can learn from richer sequences or curves, but increased model complexity does not guarantee improved accuracy, especially with few labeled training cells.

An **ensemble** combines predictions. The project's stack learned weights from out-of-fold training predictions. Its positive weights went to Ridge, LightGBM and Gaussian process regression. The neural models received zero weight. The stack is an offline comparison, while the dashboard serves Ridge.

## Main 100-cycle results

| Model | Primary RMSE | Secondary RMSE |
|---|---:|---:|
| Ridge, served in the demo | 257.0 cycles | 324.1 cycles |
| Gaussian process regression | 161.5 cycles | 266.4 cycles |
| LightGBM | 213.3 cycles | 192.6 cycles |
| Stack | 204.8 cycles | 288.5 cycles |

**Root mean squared error** (RMSE) summarizes prediction errors and gives larger errors more influence. An RMSE of 257 cycles does not mean every prediction misses by 257 cycles. Individual mistakes vary.

The lowest RMSE among these models changed between the two test batches. The stack improved on Ridge in both comparisons, but did not outperform every individual model on both batches. The test batches were inspected for several comparisons. A new independent batch would be needed to evaluate a model choice made after inspecting those results.

One visible failure is cell MATR_batch2_c001. After 100 observed cycles, Ridge estimates a total lifetime of 7.8 cycles. The dashboard flags this inconsistency and hides its illustrative trajectory.

See the [study report](report.md), [benchmark results](../artifacts/benchmarks.json), [stack results](../artifacts/ensemble.json), and [largest errors](../artifacts/worst_cells.csv).

## Prediction intervals and uncertainty

A point estimate gives one predicted lifetime. A prediction interval gives a range. A nominal 90% interval aims to cover outcomes at that rate under its method's assumptions. Actual **coverage** is the fraction of observed outcomes inside the interval, and **width** is the interval's size.

At 100 cycles, the served Ridge model's nominal 90% interval contained 24 of 43 primary test lifetimes, or 55.8%. This is substantially below its nominal level on that batch. Wide intervals can cover more outcomes while offering less precise guidance. Narrow intervals can look precise while missing outcomes.

**Conformal prediction** uses calibration errors to construct intervals. The project compares several methods, including CV+ and normalized conformal prediction. Coverage depends on assumptions about calibration and future examples. Differences between batches can weaken the observed coverage.

**Adaptive calibration** updates as outcomes become available. The reported adaptive experiment assumes earlier outcomes arrive one at a time in cell ID order. That setting differs from forecasting a whole batch before any outcomes are known. The [serving audit](../artifacts/serving_audit.json) evaluates the exported dashboard models, while the [interval audit](../artifacts/interval_audit.json) considers other methods.

## Transfer and few-shot learning

**Dataset shift** occurs when new data differ from training data. Chemistry, charge and discharge protocols, temperature, equipment, and data processing can all affect battery measurements.

A separate capacity-only Ridge model produced zero-shot RMSE of 177.8 cycles on CLO, 499.0 on CALCE and 768.4 on HUST. Zero-shot means no labeled target cells were used for adaptation. These scores belong to that transfer setup and do not establish coverage for the dashboard model. Several conditions can change between datasets, so the results do not identify a single cause.

**Few-shot learning** examines whether a small number of labeled examples can help. The project includes target-support experiments and a separate neural label-budget study. The [transfer results](../artifacts/transfer.json) and [support study](../artifacts/support_study.json) describe the former.

## Self-supervised pretraining

Lifetime labels require cells to finish long tests. Self-supervised pretraining learns from observations without using the eventual lifetime label for the pretraining task. Here, a model learns to reconstruct masked portions of early-cycle curves before supervised lifetime training.

In the four-label experiment, mean primary RMSE improved from 412.9 to 335.8 cycles with masked pretraining. Secondary RMSE worsened from 362.6 to 392.5 cycles. The paired runs used the same labeled subsets and update schedule. These mixed results do not establish consistent improvement on new populations. See the [label-budget summary](../artifacts/label_summary.json).

## Health curves and knee points

A state-of-health trajectory describes health over time. A **knee point** is a change in degradation pattern, often associated with a faster decline. Estimating it is difficult when curves are noisy or vary between cells.

The dashboard combines distinct outputs. Ridge provides the served lifetime estimate. Its fan chart illustrates an assumed fade shape based on that estimate and interval. Transformer diagnostics come from a separate neural checkpoint. The fan chart is not a measured future health curve.

A monotonic declining trajectory never increases between adjacent points. The neural output architecture constrains this behavior. The audit found no increases across 104,580 adjacent comparisons. Satisfying the constraint does not prove the trajectories or knee estimates are accurate. The [trajectory summary](../artifacts/trajectory_summary.json) reports errors separately.

## Explaining a prediction

Ridge contributions indicate how features move the model output relative to its reference. The dashboard also displays Shapley values for the 100-cycle Ridge model. Both explain model behavior under their respective assumptions. Neither establishes that changing a feature alone would physically cause longer battery life.

Transformer attention and sensitivity visualizations identify where that model responds or assigns attention. These are diagnostic signals, not proof of physical causes or reliability.

## Ablations and statistics

An **ablation** removes or changes a component and measures the resulting difference. CycleSight examines feature groups and neural-model components. Overlapping features and other conditions can complicate interpretation.

Neural training uses five random seeds in several experiments. The mean summarizes those runs, and the standard deviation describes variation between them. This does not eliminate uncertainty about new datasets.

Paired comparisons evaluate models on the same cells. Bootstrap resampling estimates uncertainty in differences such as RMSE changes. The project also uses statistical tests and Holm correction for multiple comparisons. These methods quantify aspects of the observed comparisons rather than guaranteeing performance on every battery type.

## Software and use

The data layer loads and organizes battery observations and derives features. Experiment scripts train models, compare results and save artifacts. A FastAPI service loads portable Ridge exports and serves predictions and study data. A Next.js dashboard presents sample predictions, features, benchmarks and uncertainty.

To run the demo, follow the commands in the [README](../README.md). Choose a sample cell, an observation cutoff and a coverage level, then explore the four dashboard views. The heavy neural training ran on Google Colab. The included demo runs locally on CPU. Raw data and large checkpoints are stored outside the repository, so reproducing every experiment requires the matching run files.

## What the project establishes

CycleSight demonstrates an end-to-end approach to early battery lifetime prediction and measures how much results vary across models, batches and external datasets. It also exposes meaningful failure cases. In particular, the served Ridge model has substantial error and its 90% nominal interval covered only 55.8% of the primary batch at 100 cycles.

The demo is suitable for exploring the research and its limitations. Its results do not establish reliability for operational battery replacement decisions or for a new chemistry or protocol. See the [model card](model_card.md), [study report](report.md), and [data guide](dataset_guide.md) for the project-specific details.

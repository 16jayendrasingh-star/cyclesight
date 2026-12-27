# CycleSight project context

CycleSight studies battery lifetime prediction using early-cycle observations. The completed run trained and evaluated models on MATR and examined transfer to CLO, HUST and CALCE. The dashboard serves Ridge models at six observation cutoffs and displays saved research results.

- [Project explanation](docs/project_explained.md)
- [Study and limitations](docs/report.md)
- [Model card](docs/model_card.md)
- [Data sources and attribution](docs/data_sources.md)
- [Colab recovery and saved run](RESUME.md)
- [Repository](https://github.com/16jayendrasingh-star/cyclesight)

The main Colab training run completed. Keep the processed tables, partitions and checkpoints from that run together when reproducing results. The original Google Drive folder is named `Drona-Battery-RUL`. Use Colab for neural training and CPU for local work. Check the Drive state before starting a trainer.

Ridge's nominal 90% interval covered 24 of 43 primary test lifetimes at the 100-cycle cutoff. The demo is for exploratory research. RWTH and additional Battery Archive evaluations remain pending data access. The source datasets and data-derived artifacts have separate licensing considerations.

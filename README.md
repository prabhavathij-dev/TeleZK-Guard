# TeleZK-Guard

Code, notebooks, per-run results and lattice benchmarks for the manuscript
**"TeleZK-Guard: Post-Quantum Masked, Byzantine-Resilient Aggregation of Quantized Federated Learning for Telehealth"**
(P. Jayaraman and R. Delhibabu, Vellore Institute of Technology).

## Contents

| Path | What it is |
|---|---|
| `telezk_guard/` | Python package: data loading and Dirichlet partitioning (`data.py`), models (`models.py`), INT8 quantization (`quant.py`), attacks (`attacks.py`), aggregation rules including Q-MKCM (`aggregators.py`), federated simulation (`fl.py`), experiment grids (`grid.py`), lattice masking/commitment cost benchmarks (`crypto.py`, `crypto_q65537.py`), gradient-inversion study (`inversion.py`, `inversion2.py`) |
| `notebooks/` | Kaggle notebooks used to run the experiments (outputs stripped) |
| `make_notebook.py` | Regenerates the notebooks from the package |
| `revision/` | Lattice-estimator check (`lattice_estimator_check.py`, needs SageMath) and the script that turns run outputs into table values (`summarize_revision.py`) |
| `results/` | Per-run results (`notebookB_all_runs.csv`, `rev2/all_runs_rev2_grid.csv`), cryptographic benchmarks (`crypto_bench_*.json`), masked/plaintext parity test (`parity_test.json`), lattice-estimator log (`rev2/lattice_estimator_log_v2.txt`) and a summary of the main simulations (`RESULTS.md`) |

## Data

The datasets are not redistributed here. Obtain them from the original sources under their data use agreements:

* PTB-XL 1.0.1 — https://physionet.org/content/ptb-xl/1.0.1/
* CheXpert-v1.0-small — https://stanfordmlgroup.github.io/competitions/chexpert/

`telezk_guard/data.py` expects them under the Kaggle input paths listed at the top of that file; a `synthetic` dataset is included for smoke tests.

## Running

```bash
pip install -r requirements.txt
python -m telezk_guard.grid --help          # experiment grids used in the paper
python revision/summarize_revision.py results/   # table values from per-run outputs
```

The experiments were run on Kaggle GPU notebooks (`notebooks/`). Setting: K = 20 clients, Dirichlet alpha = 0.5,
8 of 20 Byzantine clients, INT8 per-layer post-training quantization, 50 local AdamW steps per round; mean ± s.d. over seeds.

## License

MIT (see `LICENSE`).

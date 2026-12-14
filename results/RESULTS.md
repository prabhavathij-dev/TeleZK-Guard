# TeleZK-Guard results

Setting: K=20 clients, Dirichlet α=0.5, 8/20 Byzantine (40%), INT8 per-layer PTQ, 50 fixed local steps (AdamW),
macro AUROC, mean ± sd over seeds. Q-MKCM = capped norm gate + two-sided closeness + reputation.

## PTB-XL main (50 rounds, 3 seeds) (105 runs)

| Method | none | label_flip | sign_flip | krum_adaptive | qbackdoor | backdoor ASR % |
|---|---|---|---|---|---|---|
| TeleZK-Guard | 0.866±0.002 | 0.831±0.024 | 0.864±0.005 | 0.856±0.008 | 0.864±0.005 | 0.4 |
| FLTrust | 0.856±0.008 | 0.833±0.033 | 0.835±0.030 | 0.857±0.010 | 0.846±0.007 | 0.8 |
| Multi-Krum | 0.861±0.009 | 0.838±0.021 | 0.865±0.007 | 0.502±0.040 | 0.865±0.007 | 0.4 |
| FedShield-style | 0.848±0.017 | 0.834±0.042 | 0.852±0.009 | 0.431±0.082 | 0.866±0.005 | 6.2 |
| DOS | 0.862±0.008 | 0.794±0.011 | 0.747±0.104 | 0.516±0.014 | 0.834±0.025 | 97.1 |
| TeleZK-FL (INT8 FedAvg) | 0.859±0.005 | 0.721±0.071 | 0.500±0.000 | 0.521±0.035 | 0.844±0.018 | 66.0 |
| FedAvg FP32 | 0.860±0.006 | 0.683±0.114 | 0.500±0.000 | 0.508±0.055 | 0.847±0.019 | 98.2 |

Trigger false-positive baseline (attack = none): 0.2–0.6 % for all methods.

TeleZK-Guard detection (Byzantine accepted / honest rejected / honest-data coverage):
krum_adaptive 0.05 / 0.03 / 0.96; label_flip 0.32 / 0.22 / 0.79; qbackdoor 0.00 / 0.00 / 1.00; sign_flip 0.00 / 0.00 / 1.00.
Multi-Krum under krum_adaptive: 1.00 / 0.67 / 0.32.

## Masked configuration (shared per-layer scale, unweighted bucket means; per-run data: `rev2/all_runs_rev2_grid.csv`)

| Method | none | label_flip | sign_flip | krum_adaptive | qbackdoor | backdoor ASR % | avg 4 attacks |
|---|---|---|---|---|---|---|---|
| TeleZK-Guard, masked | 0.862±0.007 | 0.634±0.255 | 0.864±0.007 | 0.734±0.233 | 0.866±0.006 | 0.4 | 0.774 |

DOS under krum_adaptive by non-IID strength: α=0.1 0.523±0.014, α=1.0 0.665±0.177 (2 seeds).

## Defense-aware attack (krum_spread, PTB-XL, 3 seeds)

| Method | AUROC | Byz accepted |
|---|---|---|
| FLTrust | 0.848±0.005 | – |
| Multi-Krum | 0.737±0.203 | 0.29 |
| DOS | 0.622±0.062 | – |
| TeleZK-Guard | 0.606±0.163 | 0.63 |

## Ablation (PTB-XL, 2 seeds)

| Variant | krum_adaptive | label_flip | qbackdoor |
|---|---|---|---|
| guard_v1 (original Q-MKCM, strict gate) | 0.506±0.005 | 0.801±0.076 | 0.859±0.016 |
| no closeness check | 0.573±0.107 | 0.826±0.040 | 0.868±0.007 |
| no reputation | 0.845±0.029 | 0.818±0.048 | 0.861±0.007 |
| no norm gate | 0.859±0.009 | 0.823±0.025 | 0.849±0.004 |
| no bucketing | 0.860±0.014 | 0.841±0.035 | 0.853±0.004 |
| full (main table) | 0.856±0.008 | 0.831±0.024 | 0.864±0.005 |

The ablation also shows that the strict per-layer L∞ gate rejected about 75% of honest clients under flat sign-vector attacks. The capped gate (majority of layers, honest-median quantile, at most f rejections) fixes this.

## Byzantine fraction, sketch dimension and non-IID strength (per-run data: `notebookB_all_runs.csv`)

### Byzantine fraction (PTB-XL, 50 rounds). Fraction 0 = 'none' and 0.4 come from the main table.

| Method / attack | 0.2 | 0.3 | 0.4 (main) |
|---|---|---|---|
| TeleZK-Guard / krum_adaptive | 0.859±0.003 (byz acc 0.00) | 0.848±0.009 (0.03) | 0.856±0.008 (0.05) |
| TeleZK-Guard / sign_flip | 0.848±0.006 | 0.865±0.001 | 0.864±0.005 |
| TeleZK-Guard / qbackdoor (ASR) | 0.848±0.006 (0.3%) | 0.865±0.001 (0.4%) | 0.864±0.005 (0.4%) |
| Multi-Krum / krum_adaptive | 0.828±0.004 (byz acc 1.00) | 0.563±0.023 | 0.502±0.040 |
| Multi-Krum / sign_flip | 0.858±0.006 | 0.853±0.000 | 0.865±0.007 |
| FLTrust / krum_adaptive | 0.838±0.023 | 0.837±0.023 | 0.857±0.010 |
| FLTrust / sign_flip | 0.839±0.014 | 0.836±0.011 | 0.835±0.030 |
| FLTrust / qbackdoor (ASR) | 0.849±0.008 (0.9%) | 0.848±0.004 (0.5%) | 0.846±0.007 (0.8%) |
| FedAvg / krum_adaptive | 0.787±0.042 | 0.803±0.008 | 0.508±0.055 |
| FedAvg / sign_flip | 0.557±0.113 | 0.487±0.019 | 0.500 |
| FedAvg / qbackdoor (ASR) | 0.861±0.012 (97.5%) | 0.858±0.003 (97.8%) | 0.847±0.019 (98.2%) |

(2 seeds per cell.)

### Sketch dimension d_sk (krum_adaptive, 40% Byzantine, 2 seeds; 64 from the main table, 3 seeds)

| d_sk | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| AUROC | 0.852±0.011 | 0.860±0.006 | 0.856±0.008 | 0.837±0.039 |
| Byz accepted | 0.18 | 0.10 | 0.05 | 0.16 |

### Non-IID strength alpha (krum_adaptive, 40% Byzantine, 2 seeds; 0.5 from the main table)

| Method | α=0.1 (extreme) | α=0.5 | α=1.0 |
|---|---|---|---|
| TeleZK-Guard | 0.499±0.020 (byz acc 0.75) | 0.856±0.008 | 0.865±0.005 (byz acc 0.01) |
| FLTrust | 0.697±0.152 | 0.857±0.010 | 0.816±0.057 |
| Multi-Krum | 0.413±0.123 | 0.502±0.040 | 0.511±0.015 |

Limitation: at α=0.1, honest clients are so dissimilar that the colluding cluster looks typical, and TeleZK-Guard fails.

## CheXpert (75 runs, 3 seeds, 128 px, 10k images, 30 rounds)

| Method | none | label_flip | sign_flip | krum_adaptive | qbackdoor | ASR % | avg 4 attacks |
|---|---|---|---|---|---|---|---|
| TeleZK-Guard | 0.682±0.009 | 0.630±0.026 | 0.676±0.005 | 0.673±0.006 | 0.676±0.005 | 3.2 | 0.664 |
| FLTrust | 0.676±0.015 | 0.649±0.024 | 0.665±0.007 | 0.674±0.016 | 0.650±0.023 | 98.5 | 0.660 |
| DOS | 0.686±0.009 | 0.604±0.016 | 0.568±0.040 | 0.524±0.039 | 0.647±0.011 | 99.8 | 0.586 |
| INT8 FedAvg (TeleZK-FL) | 0.700±0.011 | 0.610±0.028 | 0.500±0.000 | 0.558±0.084 | 0.667±0.004 | 99.9 | 0.584 |
| FedAvg FP32 | 0.698±0.012 | 0.603±0.034 | 0.500±0.000 | 0.559±0.085 | 0.673±0.006 | 99.9 | 0.584 |

Trigger false-positive rate (attack = none): 0.5–0.9%. TeleZK-Guard's ASR of 3.2% equals its value in the sign-flip run, so it is the trigger's false-positive rate, not backdoor learning.
TeleZK-Guard detection rates: krum 0.05 byz acc / 0.03 honest rej; label flip 0.43 / 0.29; backdoor 0 / 0; sign flip 0 / 0.

## Gradient inversion
Probe = small sigmoid CNN (22,901 params at 64x64 CheXpert; 18,065 on PTB-XL), 10 targets. Clinical = ResNet-18 / 1-D ResNet-18, 3 targets.
Calibration chose lr 0.1 / TV 1e-3 (CheXpert probe), lr 0.03 / TV 1e-3 (PTB-XL probe), lr 0.1 / TV 1e-2 (CheXpert clinical), lr 0.1 / TV 1e-3 (PTB-XL clinical).

| View | CheXpert SSIM | PSNR | PTB-XL cos | SNR |
|---|---|---|---|---|
| FP32 | 0.766±0.044 | 22.6 | 0.615±0.092 | 1.9 |
| INT8 | 0.693±0.031 | 20.8 | 0.447±0.093 | -0.9 |
| noise 1e-2 | 0.187±0.031 | 11.1 | 0.023±0.019 | -11.2 |
| noise 1e-1 | 0.020±0.012 | 6.9 | 0.001±0.011 | -15.0 |
| top-10% | 0.007±0.006 | 5.4 | 0.007±0.012 | -17.1 |
| sketch | 0.033±0.034 | 8.1 | 0.010±0.012 | -7.1 |
| bucket4 | 0.008±0.005 | 5.6 | 0.117±0.147 | -10.2 |
| unrelated (floor) | 0.236±0.134 | 11.7 | -0.023±0.021 | -4.0 |
| clinical FP32 | 0.561±0.077 | 19.6 | 0.142±0.132 | -9.4 |
| clinical floor | 0.293±0.040 | 12.0 | 0.040±0.071 | -4.4 |

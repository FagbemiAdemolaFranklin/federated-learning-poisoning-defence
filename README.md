# Attacking and Defending Federated Learning

Poisoning clients and robust aggregation on MNIST, built from scratch in PyTorch.
Course project for *Security in Computer Networks*, Master's in Electrical and Computer Engineering, University of Coimbra.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FagbemiAdemolaFranklin/federated-learning-poisoning-defence/blob/main/notebooks/03_robust_defences.ipynb)

## What this project does

Federated learning (FL) trains a shared model without moving the clients' data, but the server still has to trust the updates it receives. This project implements the full pipeline in three stages:

1. **Honest federated averaging (FedAvg).** Ten simulated clients, an MLP (784-128-10) and MNIST, with no FL framework.
2. **Poisoning attacks.** *Label shift* (a data poisoning attack) and *sign flip* with scale -1 or -5 (a model poisoning attack), for 0 to 6 malicious clients out of 10.
3. **Robust aggregation.** Trimmed mean, coordinate-wise median, norm clipping and Krum, plus a tolerance analysis: how many attackers each rule survives.

## Main results

| Rule | Strict tolerance (within 2 points) | Usable tolerance (within 5 points) | No-attack accuracy |
|---|---|---|---|
| Plain average | 2 / 2 / 0 | 3 / 3 / 1 | 96.37% |
| Trimmed mean (b=3) | 3 / 3 / 3 | 4 / 4 / 3 | 96.42% |
| Median | 4 / 3 / 3 | 4 / 4 / 4 | 96.40% |
| Norm clipping | 4 / 2 / 2 | 4 / 4 / 4 | 96.33% |
| Krum (f=3) | 4 / 4 / 4 | 4 / 4 / 5 | 94.48% |

Entries are the largest number of attackers tolerated, listed as label shift / sign flip (-1) / sign flip (-5), out of 10 clients.

- Honest FedAvg reaches 97.82% after 20 rounds, against 98.05% for centralised training.
- Under plain averaging, two sign-flip (-5) attackers reduce accuracy to 0.6%.
- Trimmed mean and median fail at the limits predicted by theory. Krum costs 1.9 points even without attackers.
- Every rule fails once half of the clients are malicious, and on skewed (non-IID) data the robust rules gave no consistent advantage.

![Accuracy of every rule against every attack](report/figs/fig_defences.png)

## Repository structure

```
notebooks/
  01_fedavg_baseline.ipynb     Stage 1: honest FedAvg (outputs included)
  02_poisoning_attacks.ipynb   Stages 1+2: adds the attacks (outputs included)
  03_robust_defences.ipynb     Stages 1-3: adds the defences (outputs included)
analysis/                      Rebuilds tables and figures from the notebook logs
results/                       Per-run accuracies (CSV) and parsed logs
report/                        LaTeX source of the IEEE-style report and its figures
```

## How to run

Open `notebooks/03_robust_defences.ipynb` in Google Colab and choose *Runtime > Run all* on the default CPU runtime (no GPU needed). MNIST is downloaded automatically. The notebook is commented step by step and also explains the ideas in plain language.

To rebuild the results tables and figures from the logged outputs in the notebook (needs `pandas` and `matplotlib`), run from the repository root:

```
python analysis/parse_logs.py
python analysis/analyse.py
python analysis/make_figs.py
```

## Report

`report/report.tex` is the source of the report (IEEE two-column format, built with `IEEEtran`). The student number on the cover is replaced by a placeholder in this repository. The report compares the results with Yin et al. (ICML 2018) and Blanchard et al. (NeurIPS 2017) and discusses how realistic the attacks and defences are.

## Limitations

The attackers do not adapt to the defence, the setup is small (MNIST, one model, ten clients), and most robust-rule results are single runs, with extra seeds only for results near a threshold. See the report for the full discussion.

## License

MIT, see `LICENSE`.

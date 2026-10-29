# Spectral Embedded Clustering on Optdigits

Partial reproduction of Nie, Zeng, Tsang, Xu, and Zhang, “Spectral Embedded Clustering: A Framework for In-Sample and Out-of-Sample Spectral Clustering,” IEEE Transactions on Neural Networks, 2011.

The code in `sec.py` and `run_optdigits.py` was written from the paper. It does not wrap an existing SEC implementation. Scikit-learn is used only for nearest neighbors and K-means.

## What is reproduced

One dataset from the paper: UCI Optdigits, 5,620 points, 64 features, 10 digits. The UCI train and test files are pooled. Each run draws a fresh 60/40 seen–unseen split and centers both parts with the seen-set mean. Feature values stay on the original 0–16 scale.

Methods:

- K-means on the raw features. Unseen points are assigned to the nearest center.
- Spectral clustering: 5-nearest-neighbor graph, self-tuning Gaussian weights (Zelnik-Manor and Perona), normalized Laplacian, smallest 10 eigenvectors, spectral rotation (Yu and Shi).
- SEC/SC: same Laplacian plus the global linearity term, with the paper’s Optdigits weight μ = 10⁻⁶.
- SEC/LR: local-regression Laplacian plus the same global term, with μ = 10⁻³.

Unseen points for the three spectral methods use the paper’s linear map y = Wᵀx + b and the rotation learned on the seen embedding. γ_l = γ_g = 1.

The local neighborhood has size k = 5 and includes the point itself (the point plus its 4 nearest neighbors). Using only the 5 other neighbors leaves 167 points out of every block. L_l then has a 168-dimensional kernel, and its smallest eigenvectors are not a clustering embedding. Including the point makes that kernel one-dimensional.

Not reproduced: the other seven datasets, discriminative K-means, local learning, CLGR, Nyström, the full μ grid through 10¹⁵, and the paper’s protocol of 20 splits with 50 restarts.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_optdigits.py
```

`optdigits.tra` and `optdigits.tes` must be in the working directory. The script reads those files, not `optdigits_*_cleaned`. The cleaned copies only confirmed that the UCI files have no missing values and no duplicate rows.

Useful flags: `--splits`, `--seed`, `--rotation-inits`, `--skip-sweep`, `--check-only`.

## Results

Five splits, seeds 0–4, 20 spectral-rotation restarts, best rotation residual. Accuracy is the fraction of points correct after the optimal cluster-to-digit matching. Entries are mean ± sample standard deviation, in percent.

| Method | Seen, ours | Seen, paper (Table II) | Unseen, ours | Unseen, paper (Table III) |
|---|---:|---:|---:|---:|
| K-means | 78.9 ± 0.6 | 85.3 ± 0.8 | 79.3 ± 0.3 | 85.4 ± 0.5 |
| Spectral clustering | 85.5 ± 3.5 | 86.4 ± 2.8 | 80.9 ± 2.6 | 85.8 ± 2.8 |
| SEC/SC (μ = 10⁻⁶) | 85.5 ± 3.5 | 86.6 ± 2.9 | 80.9 ± 2.6 | 86.0 ± 2.7 |
| SEC/LR (μ = 10⁻³) | 91.2 ± 0.4 | 90.5 ± 1.8 | 86.2 ± 0.7 | 90.0 ± 1.8 |

The unseen spectral-clustering number in the paper column is Table III’s SEC/SC (μ → 0). Plain spectral clustering has no out-of-sample rule; the linear map is the paper’s extension of it.

SEC/LR on the seen digits matches the paper (91.2 versus 90.5) and is the best of the four methods, which is the Optdigits claim in Table II. SEC/SC at μ = 10⁻⁶ is the same as spectral clustering on every split. The paper’s own gap is 0.2 points (86.6 versus 86.4), so that match is expected: on this dataset the published weight barely turns on the linearity term.

The μ sweep on the first split (below) repeats the shape of Figure 1(f). Small μ is best. SEC/LR peaks at 10⁻³, the Table IV setting. Large μ falls to about 78%, the same level as K-means, which is the limit proved in Section IV-C.

![Seen and unseen accuracy against the paper](results/optdigits_comparison.png)

![Seen accuracy as mu varies](results/optdigits_mu_sweep.png)

Per-split rows are in `results/optdigits_splits.csv`. The sweep is in `results/optdigits_mu_sweep.csv`.

## Discrepancies

K-means sits about six points below the paper on both the seen and unseen digits, and the five splits agree with each other (standard deviation under 1 point). Extra restarts do not close the gap: 50 k-means++ restarts on the first split stay at 78%. Rescaling every feature by 1/16 does not change K-means. The paper reports the best of 50 random initializations over 20 splits. That protocol can move the number, but it is unlikely to explain a six-point shift that is stable across splits. The SEC comparisons above are unaffected, because they use spectral rotation rather than this K-means baseline.

Unseen SEC/LR is 86.2 ± 0.7 against the paper’s 90.0 ± 1.8. Seen SEC/LR matches. The out-of-sample map, the rotation, and the decision to keep every eigenvector, including the near-constant one, follow Section V. The remaining gap is consistent with using 5 splits and 20 rotation restarts instead of 20 splits and 50, and with the neighborhood convention above.

The self-tuning graph uses σ_i equal to the distance to the 5th neighbor and averages the two directed weights. The paper cites Zelnik-Manor and Perona for σ but does not spell out that average. Spectral clustering’s seen accuracy (85.5 ± 3.5 versus 86.4 ± 2.8) is inside the paper’s variation, so this choice is not the main discrepancy.

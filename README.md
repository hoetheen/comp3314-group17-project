# Spectral Embedded Clustering (partial reproduction)

Partial reproduction of Nie, Zeng, Tsang, Xu, and Zhang, “Spectral Embedded Clustering: A Framework for In-Sample and Out-of-Sample Spectral Clustering,” IEEE Transactions on Neural Networks, 2011.

The code in `sec.py` and the `run_*.py` scripts was written from the paper. It does not wrap an existing SEC implementation. Scikit-learn is used only for nearest neighbors and K-means.

## What is reproduced

| Dataset | Points | Features | Classes | Runner |
|---|---:|---:|---:|---|
| Optdigits | 5,620 | 64 | 10 | `run_optdigits.py` |
| COIL-20 | 1,440 | 16,384 | 20 | `run_coil20.py` |
| Yale-B (Cropped) | 2,414 | 1,024 | 38 | `run_yaleb.py` |

Each run draws a fresh 60/40 seen–unseen split and centers both parts with the seen-set mean. Methods: K-means, spectral clustering, SEC/SC, and SEC/LR. Unseen spectral labels use y = Wᵀx + b. γ_l = γ_g = 1. Neighborhood size k = 5 includes the point itself.

Not reproduced: AR, CMU PIE, MPEG7, USPS, MNIST, discriminative K-means, local learning, CLGR, Nyström, and the paper’s full 20×50 protocol.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_optdigits.py
python run_coil20.py --data-dir /path/to/coil-20-proc
python run_yaleb.py --data-dir /path/to/CroppedYale
```

## Optdigits results

Feature scale: original 0–16 counts. μ from Table IV: SEC/SC = 10⁻⁶, SEC/LR = 10⁻³.

| Method | Seen, ours | Seen, paper | Unseen, ours | Unseen, paper |
|---|---:|---:|---:|---:|
| K-means | 78.9 ± 0.6 | 85.3 ± 0.8 | 79.3 ± 0.3 | 85.4 ± 0.5 |
| Spectral clustering | 85.5 ± 3.5 | 86.4 ± 2.8 | 80.9 ± 2.6 | 85.8 ± 2.8 |
| SEC/SC | 85.5 ± 3.5 | 86.6 ± 2.9 | 80.9 ± 2.6 | 86.0 ± 2.7 |
| SEC/LR | 91.2 ± 0.4 | 90.5 ± 1.8 | 86.2 ± 0.7 | 90.0 ± 1.8 |

![Optdigits comparison bar chart](results/optdigits_comparison.png)

![Optdigits mu sweep](results/optdigits_mu_sweep.png)

## COIL-20 results

Processed 128×128 images, scaled to [0, 1]. Defaults μ = 10⁻⁹ for SEC/SC and SEC/LR (Table IV’s 10⁶ for SEC/SC is not transferable at this scale).

| Method | Seen, ours | Seen, paper | Unseen, ours | Unseen, paper |
|---|---:|---:|---:|---:|
| K-means | 68.8 ± 3.3 | 68.0 | 68.9 ± 2.4 | 61.6 |
| Spectral clustering | 79.8 ± 2.6 | 77.5 | 78.8 ± 3.7 | 68.9 |
| SEC/SC | 79.8 ± 2.6 | 79.0 | 78.8 ± 3.7 | 78.4 |
| SEC/LR | 79.8 ± 2.0 | 78.0 | 79.0 ± 2.6 | 77.2 |

![COIL-20 comparison bar chart](results/coil20_comparison.png)

![COIL-20 mu sweep](results/coil20_mu_sweep.png)

## Yale-B results

Cropped Extended Yale-B: 38 subjects (`yaleB14` absent), frontal `P00` only, Ambient dropped, resized to 32×32 (1,024 dims), scaled to [0, 1]. μ from Table IV: SEC/SC = SEC/LR = 10⁹. Five splits, 20 rotation restarts.

| Method | Seen, ours | Seen, paper | Unseen, ours | Unseen, paper |
|---|---:|---:|---:|---:|
| K-means | 11.9 ± 0.5 | 14.1 | 12.0 ± 0.3 | 13.0 |
| Spectral clustering | 24.3 ± 0.9 | 34.5 | 30.6 ± 1.1 | 35.9 |
| SEC/SC | 31.6 ± 1.1 | 47.5 | 30.4 ± 1.2 | 42.5 |
| SEC/LR | 31.8 ± 0.6 | 48.6 | 30.4 ± 1.2 | 42.8 |

The **ranking** matches the paper: SEC > spectral clustering > K-means, and the μ sweep prefers large μ (Figure 1(b) style). Absolute accuracies sit about 15 points below Tables II/III. Our large-μ ceiling is essentially spectral K-means on L_g (~31–34% on split 0); the paper’s KM-r / SEC numbers are near 47–49%. Changing resize (bilinear vs bicubic), trying 48×42, L2 image norms, or more rotation restarts did not close that gap. K-means itself is close to the paper (12% vs 14%).

![Yale-B comparison bar chart](results/yaleb_comparison.png)

![Yale-B mu sweep](results/yaleb_mu_sweep.png)

Per-split rows: `results/yaleb_splits.csv`. Summary: `results/yaleb_summary.json`.

## Notes shared across datasets

The local neighborhood includes each point plus its k−1 nearest neighbors. Leaving the point out isolates samples that never appear in other neighborhoods and breaks L_l.

For high-dimensional COIL-20, L_g and W use the Woodbury / n×n form so the solve is over the seen sample size, not 16,384.

## Team and report

COMP3314 Group 17, Department of Computer Science, The University of Hong Kong: Koh Hoe Theen, Navya Gupta, Ethan Guillen, Arin Tashfiq.

These results accompany our written report, *Spectral Embedded Clustering: Paper Analysis and Reproduction*. All paper numbers quoted above come from Nie et al. (2011), Tables I–IV; every "ours" number was produced by the code in this repository.

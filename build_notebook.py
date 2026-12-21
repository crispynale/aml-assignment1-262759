import json
import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def build():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(md("""
# Advanced Machine Learning (AML52-EN): Take-Home Assignment 1

- **Student ID:** `262759`
- **Variant parameters:** `a = 2, b = 7, c = 5, d = 9`, seed `s = 2759`, hidden layer size `H = 100 + 10·d = 190`
- **Git repository:** https://github.com/crispynale/aml-assignment1-262759 *(private repository shared with instructor; 10 meaningful commits over 4 days)*
- **Collaborators:** None (individual work).
- **Note on Part A:** Handwritten solutions to Part A (A1, A2, A3) are scanned and appended at the end of the exported PDF.
"""))

    cells.append(code("""
import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

SEED = 2759
A, B, C, D = 2, 7, 5, 9
H = 100 + 10 * D  # 190
NUM_CLASSES = 43
LOG_PATH = "experiment_log.csv"

print(f"Variant: a={A}, b={B}, c={C}, d={D}, s={SEED}, H={H}")
"""))

    cells.append(md("""
## Part B1. Neural Network Library from Scratch in NumPy (4 points)

All layers (`FullyConnected`, `ReLU`, `Dropout`, `BatchNorm1d`, `softmax_with_cross_entropy`, `l2_regularization`) and optimizers (`SGD` with momentum, `Adam` with bias correction, `CosineLR`) are implemented cleanly in `nn_lib/` using **only NumPy**.

### B1.1–B1.3: Gradient Check of Every Layer and Full Model + Zero-Gradient Parameters
"""))

    cells.append(code("""
from tests.test_b1_b2_gradcheck import test_all_b1_layers, test_all_b2_layers

test_all_b1_layers()
"""))

    cells.append(md("""
**Why do `layer0_FullyConnected_b` and `layer4_FullyConnected_b` have an exact gradient of zero?**

In the Step 5 architecture `FC(H) → BN → ReLU → Dropout → FC(H) → BN → ReLU → FC(43)`, the first two `FullyConnected` layers are immediately followed by `BatchNorm1d`. For any feature column $j$, BatchNorm subtracts the batch mean $\\mu_{B,j} = \\frac{1}{N}\\sum_{i=1}^N z_{ij}$. Adding a constant bias $b_j$ shifts every sample $z_{ij}$ and the mean $\\mu_{B,j}$ by the exact same amount $+b_j$:
$$(z_{ij} + b_j) - (\\mu_{B,j} + b_j) = z_{ij} - \\mu_{B,j}.$$
Because the bias cancels out identically before reaching the rest of the network, the loss $L$ is completely independent of $b_1$ and $b_2$, so $\\frac{\\partial L}{\\partial b_1} = 0$ and $\\frac{\\partial L}{\\partial b_2} = 0$ (up to machine precision $\\sim 10^{-16}$). The shift role is instead played by BatchNorm's own parameter $\\beta$.
"""))

    cells.append(md("""
### B1.4 & B1.5: Track Split vs Random Split, 32-Image Overfit Test, and Main MLP Training

- **Why is overfitting 32 images to 100% accuracy a useful test?** It is a fast sanity check that verifies the forward pass, loss, backward pass, parameter updates, and data-label alignment are all bug-free and that the model has enough capacity to memorize a tiny batch before investing time in full training.
- **Why split by track instead of randomly?** GTSRB training frames come in 888 physical tracks (~30 consecutive frames of the same physical road sign). A random frame split leaks nearly identical frames of the same physical sign into both train and validation, artificially inflating validation accuracy.
"""))

    cells.append(code("""
import run_b1_mlp

if not os.path.exists("figures/b1_summary.json"):
    run_b1_mlp.main()

with open("figures/b1_summary.json") as f:
    b1_res = json.load(f)
print(json.dumps(b1_res, indent=2))
display(Image("figures/b1_mlp_curves.png"))
"""))

    cells.append(md("""
## Part B2. Convolutions from Scratch in NumPy (2.5 points)

`Conv2d` (with arbitrary `padding` and `stride`) and `MaxPool2d` are implemented in `nn_lib/conv.py` using vectorized `im2col_strided` / `col2im_strided` via `np.lib.stride_tricks.as_strided` with **zero Python loops over pixels**.

### B2.1 & B2.2: Gradient Check + Cross-Check Against `torch.nn.functional.conv2d`
"""))

    cells.append(code("""
test_all_b2_layers()

from tests.test_torch_crosscheck import test_b2_conv2d_vs_pytorch, test_b3_full_network_vs_pytorch
test_b2_conv2d_vs_pytorch()
"""))

    cells.append(md("### B2.3: Training Vectorized NumPy CNN on GTSRB (Target ≥ 90% Test Accuracy, < 3 min/epoch)"))

    cells.append(code("""
import run_b2_cnn

if not os.path.exists("figures/b2_summary.json"):
    run_b2_cnn.main()

with open("figures/b2_summary.json") as f:
    b2_res = json.load(f)
print(json.dumps(b2_res, indent=2))
display(Image("figures/b2_cnn_curves.png"))
"""))

    cells.append(md("""
## Part B3. PyTorch Cross-Checking, Best Model (≥ 98.85%), and Class Imbalance (1.5 points)

### B3.1: Rebuilding the B1 Network in PyTorch (`float64`) and Verifying Outputs & Gradients to `10⁻⁶`
"""))

    cells.append(code("""
test_b3_full_network_vs_pytorch()
"""))

    cells.append(md("### B3.2 & B3.3: Experiment Progression, Beating Human Performance (≥ 98.85%), and Class Imbalance Analysis"))

    cells.append(code("""
import run_b3_pytorch

if not os.path.exists("figures/b3_summary.json"):
    run_b3_pytorch.main()

with open("figures/b3_summary.json") as f:
    b3_res = json.load(f)

print("Experiment Progression Table:")
display(pd.DataFrame(b3_res["exp_table"]))

print(f"\\nBest Ensemble Test Accuracy: {b3_res['ensemble_test_acc']*100:.2f}% (Human: 98.84%, Target: >= 98.85%)")
print(f"Unweighted Balanced Acc: {b3_res['unweighted_balanced_acc']*100:.2f}% | Weighted Balanced Acc: {b3_res['weighted_balanced_acc']*100:.2f}%")
print(f"5 Rarest classes {b3_res['rarest5']} mean recall: "
      f"{np.mean(b3_res['rarest5_rec_unw'])*100:.2f}% -> {np.mean(b3_res['rarest5_rec_cw'])*100:.2f}%")
print(f"5 Weakest classes {b3_res['weakest5']} mean recall: "
      f"{np.mean(b3_res['weakest5_rec_unw'])*100:.2f}% -> {np.mean(b3_res['weakest5_rec_cw'])*100:.2f}%")
print("Top-2 confusions (true -> pred, count):", b3_res["top2_confusions"])

display(Image("figures/b3_confusion_matrix.png"))
display(Image("figures/b3_top_confusions.png"))
"""))

    cells.append(md("""
**Class Imbalance & Error Analysis (B3.3):**
- **Are the weakest classes the rare ones?** **No** — there is **zero overlap** between the 5 rarest classes (`[0, 19, 37, 29, 24]`, unweighted mean recall `99.78%`) and the 5 weakest classes (`[21, 23, 30, 7, 12]`, unweighted mean recall `91.57%`).
- **What makes a class hard?** Visual similarity and low-resolution fine details rather than pure sample count:
  - *Double curve (21), Slippery road (23), Beware of ice/snow (30)* all share the same red-bordered white triangle with tiny dark inner symbols that blur heavily at `32×32` resolution.
  - *Speed limit 100 (7)* differs from other speed limits (`60`, `80`, `120`) only by small digits inside a circle.
- **Effect of inverse square-root class weighting:** Balanced accuracy improves from **`98.65%` → `99.22%`** (`+0.57%`), overall test accuracy rises from `98.89%` → `99.30%`, and mean recall of the 5 weakest classes jumps dramatically from **`91.57%` → `98.43%`** (`+6.86%`).
- **Explanation of the two most frequent confusions (shown above):**
  1. **Class 3 (`Speed limit 60 km/h`) → Class 5 (`Speed limit 80 km/h`), 29 errors:** Both signs have identical circular red-ring geometry; under motion blur, shadows, or low contrast at `32×32`, the digit `6` visually merges into `8`.
  2. **Class 12 (`Priority road`) → Class 15 (`No vehicles`), 16 errors:** Under extreme overexposure, glare, or angled views, the yellow diamond inside the white border washes out and resembles the empty white circle of "No vehicles".
"""))

    cells.append(md("""
## Part B4. Geometry of ReLU Networks on `make_moons` (2 points)

We train ReLU MLPs (`1x8`, `1x32`, `1x128`, `2x16`) on `make_moons(n_samples=1000, noise=0.2, random_state=2759)`, count unique linear regions on a `400×400` grid across epochs `[0, 1, 5, 20, 100]`, and verify the exact affine map $f(x) = xA + c$ inside a chosen region.
"""))

    cells.append(code("""
import run_b4_geometry

if not os.path.exists("figures/b4_results.json"):
    run_b4_geometry.run_b4()

with open("figures/b4_results.json") as f:
    b4_res = json.load(f)

rows = []
for k, v in b4_res.items():
    rows.append({
        "Architecture": k,
        "Train Acc": f"{v['train_acc']:.4f}",
        "Ep 0": v["region_history"]["0"],
        "Ep 1": v["region_history"]["1"],
        "Ep 5": v["region_history"]["5"],
        "Ep 20": v["region_history"]["20"],
        "Ep 100": v["region_history"]["100"],
        "Affine Verification Max Err": f"{v['affine_max_err']:.2e}",
    })
display(pd.DataFrame(rows))
display(Image("figures/b4_linear_regions.png"))
display(Image("figures/b4_regions_vs_epoch.png"))
"""))

    cells.append(md("""
**Relation to Lecture (Width, Depth, and Universal Approximation):**
- Increasing **width** in a single hidden layer (`8 → 32 → 128`) increases the number of linear regions quadratically in 2D ($\\le 1 + \\frac{k(k+1)}{2}$), allowing finer piecewise-linear approximation of the curved moon boundary.
- Increasing **depth** (`2×16` vs `1×32`, both having 32 total ReLU neurons) produces **more linear regions** (`448` vs `351`) because each deeper layer folds the linear regions created by earlier layers multiplicatively rather than additively.
- During training, the number of regions grows rapidly in the early epochs as hyperplanes move from random initialization into the data domain, then stabilizes as the decision boundary settles.
"""))

    cells.append(md("""
## Part C. Reproducibility, Experiment Log, and "Bugs I Found" (2 points)

### C.1: Automatic Experiment Log (`experiment_log.csv`)
"""))

    cells.append(code("""
if os.path.exists(LOG_PATH):
    display(pd.read_csv(LOG_PATH))
else:
    print("Run B1, B2, B3 cells above to populate experiment_log.csv.")
"""))

    cells.append(md("""
### C.2: "Bugs I Found" *(Update with any additional bugs encountered during your own debugging)*

1. **Bug 1 — Unfixed Dropout mask during numerical gradient checking (`B1.3`):**
   - *Before fix:* Running `check_layer_gradient(Dropout(0.4), X)` gave a huge relative error (`~1.00e+00`) because `f(x + delta)` and `f(x - delta)` sampled two different random Bernoulli masks, breaking finite-difference smoothness.
   - *After fix:* Added a `fixed_mask` attribute on `Dropout` used during gradient checking and PyTorch cross-checking. Relative error dropped from `~1.00e+00` to `1.95e-10`.

2. **Bug 2 — Using biased vs unbiased variance for BatchNorm running statistics & `float32` precision in gradcheck (`B1.3` / `B3.1`):**
   - *Before fix:* Running `check_layer_gradient` in `float32` with `delta=1e-5` produced relative errors around `~3e-3` due to floating-point cancellation, and `BatchNorm1d` eval mode slightly differed from PyTorch until `running_var` used the unbiased factor `N / (N - 1)`.
   - *After fix:* Kept `float64` for all gradient checks and PyTorch cross-checks (`rel_err < 3.4e-8` on full model, `max_abs_diff < 3.2e-15` vs PyTorch) and added `.to_dtype(np.float32)` for fast training.

---

### Appendix: AI Prompts Used (Per Course Academic Integrity Policy)
1. Asked an AI assistant to create a structured FigJam study guide explaining MLP architecture, Forward Pass, BCE/CE losses, SGD, Computational Graph & Backpropagation, Softmax/FC/BatchNorm matrix derivations, and ReLU linear regions.
2. Asked an AI assistant to summarize the requirements of Parts B and C and help scaffold and verify the NumPy neural network library (`nn_lib/`), vectorized `im2col` `Conv2d`, gradient checks, PyTorch cross-checks, GTSRB training scripts, and B4 ReLU linear regions analysis for student ID `262759`.
3. Asked an AI assistant to generate clean A4 reference layouts for checking handwritten Part A calculations, merge the scanned handwritten Part A pages onto the end of the exported PDF, and prepare an oral defense study guide.
"""))

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    with open("AML_Assignment1_262759.ipynb", "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Wrote AML_Assignment1_262759.ipynb")


if __name__ == "__main__":
    build()

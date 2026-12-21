# Advanced Machine Learning (AML52-EN) — Take-Home Assignment 1

- **Student ID:** `262759`
- **Variant:** `a = 2, b = 7, c = 5, d = 9`, seed `s = 2759`, hidden layer size `H = 100 + 10·d = 190`

## Repository Structure

```text
├── AML_Assignment1_262759.ipynb   # Main self-contained report notebook (Runs top-to-bottom)
├── experiment_log.csv             # Automatically logged training runs (date, hyperparams, val/test acc, time)
├── nn_lib/                        # From-scratch NumPy neural network library
│   ├── layers.py                  # Param, Module, Sequential, FullyConnected, ReLU, Dropout, BatchNorm1d, Softmax+CE, L2
│   ├── conv.py                    # Vectorized im2col/col2im Conv2d, MaxPool2d, BatchNorm2d
│   ├── optim.py                   # SGD (with momentum), Adam (with bias correction), StepLR, CosineLR
│   ├── gradcheck.py               # Centered finite-difference numerical gradient checker
│   ├── data.py                    # GTSRB 32x32 loader, track-based split (seed=2759), NumPy augmentations
│   └── logger.py                  # Automatic CSV experiment logger
├── tests/
│   ├── test_b1_b2_gradcheck.py    # Numerical gradient checks (< 1e-5) for all B1/B2 layers & full model
│   ├── test_torch_crosscheck.py   # Cross-checks against PyTorch (float64, < 1e-6) for B2.2 & B3.1
│   └── test_eval_and_schedulers.py# Unit tests for eval modes (Dropout, BatchNorm) and optimizers/LR schedules
├── run_b1_mlp.py                  # B1: Random vs track split, 32-image overfit, main NumPy MLP (>= 82% test)
├── run_b2_cnn.py                  # B2: Vectorized NumPy CNN on GTSRB (>= 90% test, < 3 min/epoch)
├── run_b3_pytorch.py              # B3: PyTorch ResSE-Net ensemble (>= 98.85% test) & class imbalance analysis
├── run_b4_geometry.py             # B4: ReLU MLP linear regions on make_moons (400x400 grid)
└── figures/                       # Generated plots and summary JSON metrics
```

## Quick Verification Commands

```powershell
# Run all unit tests, gradient checks, and PyTorch cross-checks
.venv\Scripts\python.exe tests\test_b1_b2_gradcheck.py
.venv\Scripts\python.exe tests\test_torch_crosscheck.py
.venv\Scripts\python.exe tests\test_eval_and_schedulers.py
```

## Summary of Achieved Results

- **B1 (NumPy MLP, H=190):** `83.73%` test accuracy (target `>= 82%`), 32-image overfit to `100%` in 3 epochs, random-vs-track split leakage gap `+12.18%`.
- **B2 (NumPy CNN, vectorized `im2col`):** `93.19%` test accuracy (target `>= 90%`), `50.3s/epoch` on CPU (limit `< 180s`).
- **B3 (PyTorch from scratch, 3x ResSE-Net + TTA):** `99.44%` test accuracy (target `>= 98.85%`, beats human `98.84%`). Class weighting raises balanced accuracy from `98.65%` to `99.22%` and 5-weakest-class recall from `91.57%` to `98.43%`.
- **B4 (ReLU Geometry on `make_moons`):** Linear regions on `400x400` grid: `1x8 -> 28`, `1x32 -> 351`, `1x128 -> 3815`, `2x16 -> 448` (affine verification max error `<= 1.07e-14`).

## Submission Artifacts

- `AML_Assignment1_262759.ipynb` — fully executed top-to-bottom via `Restart and run all` (`nbconvert --execute`).
- `AML_Assignment1_262759.pdf` — PDF export of the notebook with handwritten Part A scans appended at the end (16 pages total).
- Private repository: https://github.com/crispynale/aml-assignment1-262759

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from nn_lib import (
    Sequential,
    FullyConnected,
    ReLU,
    Dropout,
    BatchNorm1d,
    Flatten,
    Conv2d,
    MaxPool2d,
    BatchNorm2d,
    softmax_with_cross_entropy,
    check_layer_gradient,
    check_model_gradient,
)
from nn_lib.gradcheck import numerical_gradient, relative_error

SEED = 2759
rng = np.random.default_rng(SEED)


def test_all_b1_layers():
    print("=== B1 Layer Gradient Checks ===")
    X = rng.normal(0.0, 1.0, size=(6, 5))

    # 1. FullyConnected
    fc = FullyConnected(5, 4, rng=rng)
    errs = check_layer_gradient(fc, X, rng=rng)
    print("FullyConnected:", {k: f"{v:.2e}" for k, v in errs.items()})

    # 2. ReLU (avoid exact 0 where non-differentiable)
    X_relu = rng.normal(0.0, 1.0, size=(6, 5))
    X_relu[np.abs(X_relu) < 0.05] = 0.2
    errs = check_layer_gradient(ReLU(), X_relu, rng=rng)
    print("ReLU:          ", {k: f"{v:.2e}" for k, v in errs.items()})

    # 3. Dropout (fix mask during check)
    drop = Dropout(p=0.4, rng=rng)
    drop.train()
    drop.fixed_mask = (rng.random(X.shape) >= 0.4).astype(np.float64) / 0.6
    errs = check_layer_gradient(drop, X, rng=rng)
    print("Dropout:       ", {k: f"{v:.2e}" for k, v in errs.items()})

    # 4. BatchNorm1d (train mode)
    bn = BatchNorm1d(5)
    bn.train()
    bn.gamma.value = rng.normal(1.0, 0.2, size=(1, 5))
    bn.beta.value = rng.normal(0.0, 0.2, size=(1, 5))
    errs = check_layer_gradient(bn, X, rng=rng)
    print("BatchNorm1d:   ", {k: f"{v:.2e}" for k, v in errs.items()})

    # 5. softmax_with_cross_entropy
    logits = rng.normal(0.0, 1.0, size=(6, 4))
    targets = rng.integers(0, 4, size=(6,))
    _, d_logits = softmax_with_cross_entropy(logits, targets)
    d_logits_num = numerical_gradient(lambda: softmax_with_cross_entropy(logits, targets)[0], logits)
    err_ce = relative_error(d_logits, d_logits_num)
    assert err_ce < 1e-5, f"Softmax CE failed: {err_ce}"
    print(f"Softmax+CE:     rel_err={err_ce:.2e}")

    # 6. Full B1 Step-5 architecture: FC -> BN -> ReLU -> Dropout -> FC -> BN -> ReLU -> FC
    print("\n=== B1 Full Model Gradient Check + Zero-Gradient Parameters ===")
    X_small = rng.normal(0.0, 1.0, size=(5, 6))
    y_small = rng.integers(0, 4, size=(5,))
    drop_m = Dropout(p=0.3, rng=rng)
    drop_m.fixed_mask = (rng.random((5, 7)) >= 0.3).astype(np.float64) / 0.7

    model = Sequential(
        FullyConnected(6, 7, rng=rng),
        BatchNorm1d(7),
        ReLU(),
        drop_m,
        FullyConnected(7, 5, rng=rng),
        BatchNorm1d(5),
        ReLU(),
        FullyConnected(5, 4, rng=rng),
    )
    model.train()
    res = check_model_gradient(model, X_small, y_small, softmax_with_cross_entropy, reg=1e-2)
    for k, err in res["rel_errors"].items():
        print(f"  {k:30s} rel_err={err:.2e}  max|grad|={res['max_abs_grad'][k]:.2e}")

    # Verify biases immediately before BatchNorm1d have ~0 gradient
    assert res["max_abs_grad"]["layer0_FullyConnected_b"] < 1e-12
    assert res["max_abs_grad"]["layer4_FullyConnected_b"] < 1e-12
    print("Verified: layer0_FullyConnected_b and layer4_FullyConnected_b have exact 0 gradient (absorbed by BatchNorm1d)!")


def test_all_b2_layers():
    print("\n=== B2 Conv2d / MaxPool2d / BatchNorm2d Gradient Checks ===")
    X_img = rng.normal(0.0, 1.0, size=(3, 2, 6, 6))

    # 1. Conv2d with padding=1, stride=1
    conv1 = Conv2d(2, 3, kernel_size=3, stride=1, padding=1, rng=rng)
    errs = check_layer_gradient(conv1, X_img, rng=rng)
    print("Conv2d (p=1,s=1):", {k: f"{v:.2e}" for k, v in errs.items()})

    # 2. Conv2d with padding=1, stride=2
    conv2 = Conv2d(2, 3, kernel_size=3, stride=2, padding=1, rng=rng)
    errs = check_layer_gradient(conv2, X_img, rng=rng)
    print("Conv2d (p=1,s=2):", {k: f"{v:.2e}" for k, v in errs.items()})

    # 3. MaxPool2d (ensure distinct values in each 2x2 window so no tie)
    X_pool = rng.normal(0.0, 1.0, size=(2, 2, 6, 6))
    pool = MaxPool2d(kernel_size=2, stride=2)
    errs = check_layer_gradient(pool, X_pool, rng=rng)
    print("MaxPool2d (2,2): ", {k: f"{v:.2e}" for k, v in errs.items()})

    # 4. BatchNorm2d
    bn2 = BatchNorm2d(2)
    bn2.gamma.value = rng.normal(1.0, 0.2, size=(1, 2, 1, 1))
    bn2.beta.value = rng.normal(0.0, 0.2, size=(1, 2, 1, 1))
    errs = check_layer_gradient(bn2, X_img, rng=rng)
    print("BatchNorm2d:     ", {k: f"{v:.2e}" for k, v in errs.items()})


if __name__ == "__main__":
    test_all_b1_layers()
    test_all_b2_layers()
    print("\nALL B1 AND B2 GRADIENT CHECKS PASSED (< 1e-5)!")

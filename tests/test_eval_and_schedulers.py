import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from nn_lib import (
    Param,
    Dropout,
    BatchNorm1d,
    BatchNorm2d,
    SGD,
    Adam,
    StepLR,
    CosineLR,
)

SEED = 2759


def test_dropout_train_vs_eval():
    rng = np.random.default_rng(SEED)
    X = rng.normal(2.0, 1.0, size=(2000, 64))
    drop = Dropout(p=0.4, rng=rng)

    drop.train()
    out_train = drop.forward(X)
    # Inverted dropout preserves expected activation mean
    assert abs(out_train.mean() - X.mean()) < 0.05, f"Mean drift in inverted dropout: {out_train.mean()} vs {X.mean()}"
    # Approximately 40% zeros
    zero_frac = np.mean(out_train == 0.0)
    assert 0.36 < zero_frac < 0.44, f"Unexpected zero fraction: {zero_frac}"

    drop.eval()
    out_eval = drop.forward(X)
    assert np.array_equal(out_eval, X), "Dropout in eval mode must be identity!"
    print(f"Dropout test passed (zero_frac={zero_frac:.3f}, eval=identity)")


def test_batchnorm_eval_running_stats():
    rng = np.random.default_rng(SEED)
    bn1 = BatchNorm1d(8, momentum=0.2)
    bn1.train()
    for _ in range(30):
        X = rng.normal(3.0, 2.0, size=(256, 8))
        _ = bn1.forward(X)

    # Running mean should be close to 3.0 and running var close to 4.0
    assert np.allclose(bn1.running_mean, 3.0, atol=0.35), f"Unexpected running_mean: {bn1.running_mean}"
    assert np.allclose(bn1.running_var, 4.0, atol=0.7), f"Unexpected running_var: {bn1.running_var}"

    # Eval mode must work with batch size = 1 without NaN
    bn1.eval()
    x_single = rng.normal(3.0, 2.0, size=(1, 8))
    out_single = bn1.forward(x_single)
    assert out_single.shape == (1, 8) and np.all(np.isfinite(out_single))

    # Same check for BatchNorm2d
    bn2 = BatchNorm2d(4, momentum=0.2)
    bn2.train()
    for _ in range(15):
        X_img = rng.normal(-1.5, 0.5, size=(16, 4, 8, 8))
        _ = bn2.forward(X_img)
    bn2.eval()
    out_img = bn2.forward(rng.normal(-1.5, 0.5, size=(1, 4, 8, 8)))
    assert out_img.shape == (1, 4, 8, 8) and np.all(np.isfinite(out_img))
    print("BatchNorm1d & BatchNorm2d eval/running-stats tests passed")


def test_optimizers_and_schedulers():
    # Minimize f(w) = 0.5 * ||w - target||^2
    target = np.array([1.5, -2.0, 0.75], dtype=np.float64)

    for opt_name, make_opt in [
        ("SGD+momentum", lambda p: SGD(p, lr=0.1, momentum=0.8)),
        ("Adam", lambda p: Adam(p, lr=0.1)),
    ]:
        w = Param(np.zeros(3, dtype=np.float64), name="W")
        opt = make_opt({"W": w})
        init_loss = 0.5 * np.sum((w.value - target) ** 2)
        for _ in range(100):
            opt.zero_grad()
            w.grad += w.value - target
            opt.step()
        final_loss = 0.5 * np.sum((w.value - target) ** 2)
        assert final_loss < 1e-4 * init_loss, f"{opt_name} failed to converge: {final_loss}"
        print(f"{opt_name:14s} converged: {init_loss:.4f} -> {final_loss:.2e}")

    # Test StepLR and CosineLR
    w_dummy = {"W": Param(np.zeros(2))}
    opt_s = SGD(w_dummy, lr=0.1)
    step_sched = StepLR(opt_s, step_size=5, gamma=0.5)
    assert np.isclose(step_sched.step(0), 0.1)
    assert np.isclose(step_sched.step(5), 0.05)
    assert np.isclose(step_sched.step(10), 0.025)

    opt_c = Adam(w_dummy, lr=0.01)
    cos_sched = CosineLR(opt_c, total_epochs=10, min_lr=1e-4)
    assert np.isclose(cos_sched.step(0), 0.01)
    assert np.isclose(cos_sched.step(10), 1e-4)
    print("StepLR & CosineLR tests passed")


if __name__ == "__main__":
    test_dropout_train_vs_eval()
    test_batchnorm_eval_running_stats()
    test_optimizers_and_schedulers()
    print("\nALL EVAL, OPTIMIZER, AND SCHEDULER TESTS PASSED!")

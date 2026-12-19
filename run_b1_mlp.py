import os
import time
import json
import numpy as np
import matplotlib.pyplot as plt

from nn_lib import (
    Sequential,
    FullyConnected,
    ReLU,
    Dropout,
    BatchNorm1d,
    Adam,
    CosineLR,
    softmax_with_cross_entropy,
    l2_regularization,
)
from nn_lib.data import load_gtsrb_32x32, split_by_track, split_random
from nn_lib.logger import log_experiment

SEED = 2759
H = 100 + 10 * 9  # 190
NUM_CLASSES = 43
LOG_PATH = "experiment_log.csv"
os.makedirs("figures", exist_ok=True)


def build_b1_mlp(n_in: int, h: int, n_classes: int, dropout_p: float, rng: np.random.Generator):
    return Sequential(
        FullyConnected(n_in, h, rng=rng),
        BatchNorm1d(h),
        ReLU(),
        Dropout(p=dropout_p, rng=rng),
        FullyConnected(h, h, rng=rng),
        BatchNorm1d(h),
        ReLU(),
        FullyConnected(h, n_classes, rng=rng),
    ).to_dtype(np.float32)


def evaluate(model: Sequential, X: np.ndarray, y: np.ndarray, batch_size: int = 512):
    model.eval()
    correct = 0
    total_loss = 0.0
    N = len(X)
    for i in range(0, N, batch_size):
        xb = X[i : i + batch_size]
        yb = y[i : i + batch_size]
        logits = model.forward(xb)
        loss, _ = softmax_with_cross_entropy(logits, yb)
        total_loss += loss * len(xb)
        correct += int(np.sum(np.argmax(logits, axis=1) == yb))
    return total_loss / N, correct / N


def train_mlp(X_tr, y_tr, X_val, y_val, epochs=30, batch_size=128, lr=3e-3, reg=1e-4, dropout_p=0.2, seed=SEED):
    rng = np.random.default_rng(seed)
    model = build_b1_mlp(X_tr.shape[1], H, NUM_CLASSES, dropout_p=dropout_p, rng=rng)
    opt = Adam(model.params(), lr=lr)
    sched = CosineLR(opt, total_epochs=epochs, min_lr=1e-5)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(X_tr))
        ep_loss = 0.0
        ep_correct = 0
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i : i + batch_size]
            xb = X_tr[idx]
            yb = y_tr[idx]
            model.zero_grad()
            logits = model.forward(xb)
            loss, d_logits = softmax_with_cross_entropy(logits, yb)
            model.backward(d_logits)
            loss += l2_regularization(model.params(), reg)
            opt.step()
            ep_loss += loss * len(xb)
            ep_correct += int(np.sum(np.argmax(logits, axis=1) == yb))
        sched.step(ep)

        tr_loss = ep_loss / len(X_tr)
        tr_acc = ep_correct / len(X_tr)
        val_loss, val_acc = evaluate(model, X_val, y_val)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = {k: p.value.copy() for k, p in model.params().items()}
            best_bn = [
                (l.running_mean.copy(), l.running_var.copy())
                for l in model.layers
                if isinstance(l, BatchNorm1d)
            ]
        if ep in (1, 5, 10, 20, epochs):
            print(f"  Epoch {ep:2d}/{epochs} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    elapsed = time.time() - t0
    # Restore best checkpoint
    for k, p in model.params().items():
        p.value = best_weights[k]
    bn_idx = 0
    for l in model.layers:
        if isinstance(l, BatchNorm1d):
            l.running_mean, l.running_var = best_bn[bn_idx]
            bn_idx += 1
    return model, history, best_val_acc, elapsed


def main():
    print("Loading GTSRB 32x32 RGB...")
    X_raw, y_all, track_ids, X_test_raw, y_test = load_gtsrb_32x32()
    print(f"Loaded train={X_raw.shape} ({len(np.unique(track_ids))} tracks), test={X_test_raw.shape}")

    # Flatten and normalize using training-set statistics
    X_all = X_raw.reshape(len(X_raw), -1).astype(np.float32) / 255.0
    X_test = X_test_raw.reshape(len(X_test_raw), -1).astype(np.float32) / 255.0

    # 1. Track split vs Random split comparison
    tr_idx, val_idx = split_by_track(y_all, track_ids, seed=SEED, val_fraction=0.2)
    r_tr_idx, r_val_idx = split_random(len(y_all), seed=SEED, val_fraction=0.2)

    mean_tr = X_all[tr_idx].mean(axis=0, keepdims=True)
    std_tr = X_all[tr_idx].std(axis=0, keepdims=True) + 1e-6
    X_tr = (X_all[tr_idx] - mean_tr) / std_tr
    X_val = (X_all[val_idx] - mean_tr) / std_tr
    X_test_norm = (X_test - mean_tr) / std_tr

    # 2. B1.4: Overfit 32 images to 100% training accuracy in <= 20 epochs
    print("\n=== B1.4: Overfitting 32 images ===")
    rng32 = np.random.default_rng(SEED)
    X_32, y_32 = X_tr[:32], y_all[tr_idx][:32]
    m32 = build_b1_mlp(X_32.shape[1], H, NUM_CLASSES, dropout_p=0.0, rng=rng32)
    opt32 = Adam(m32.params(), lr=1e-2)
    overfit_accs = []
    for ep in range(1, 21):
        m32.train()
        m32.zero_grad()
        logits = m32.forward(X_32)
        loss, d_logits = softmax_with_cross_entropy(logits, y_32)
        m32.backward(d_logits)
        opt32.step()
        acc = float(np.mean(np.argmax(logits, axis=1) == y_32))
        overfit_accs.append(acc)
        if ep in (1, 5, 10, 15, 20) or acc == 1.0:
            print(f"  Overfit epoch {ep:2d} | loss={loss:.4f} | acc={acc:.4f}")
        if acc == 1.0:
            break
    assert max(overfit_accs) == 1.0, "Failed to overfit 32 images to 100%!"

    # 3. Random split baseline (to show optimistic leakage gap)
    print("\n=== Split Comparison: Random Split (15 epochs) ===")
    mean_r = X_all[r_tr_idx].mean(axis=0, keepdims=True)
    std_r = X_all[r_tr_idx].std(axis=0, keepdims=True) + 1e-6
    _, _, rand_val_acc, rand_time = train_mlp(
        (X_all[r_tr_idx] - mean_r) / std_r, y_all[r_tr_idx],
        (X_all[r_val_idx] - mean_r) / std_r, y_all[r_val_idx],
        epochs=15, batch_size=128, lr=3e-3, reg=1e-4, dropout_p=0.2, seed=SEED
    )
    log_experiment(
        LOG_PATH, "Split comparison (random)", f"NumPy MLP H={H}", "random",
        "epochs=15, bs=128, Adam lr=3e-3, reg=1e-4, drop=0.2", rand_val_acc, rand_time,
        notes="Leaky random split for gap demonstration"
    )

    # 4. B1.5: Main Track-Split MLP training (>= 82% test accuracy)
    print("\n=== B1.5: Main NumPy MLP on Track Split (40 epochs) ===")
    model, hist, val_acc, elapsed = train_mlp(
        X_tr, y_all[tr_idx], X_val, y_all[val_idx],
        epochs=40, batch_size=128, lr=3e-3, reg=2e-4, dropout_p=0.2, seed=SEED
    )
    test_loss, test_acc = evaluate(model, X_test_norm, y_test)
    print(f"\n>>> B1 Track-Split Val Acc: {val_acc*100:.2f}% | Random-Split Val Acc: {rand_val_acc*100:.2f}% (gap = {(rand_val_acc - val_acc)*100:+.2f}%)")
    print(f">>> B1 FINAL TEST ACCURACY: {test_acc*100:.2f}% (target >= 82.00%) in {elapsed:.1f}s")

    log_experiment(
        LOG_PATH, "B1.5 Main NumPy MLP", f"FC({H})-BN-ReLU-Drop-FC({H})-BN-ReLU-FC(43)", "track",
        "epochs=40, bs=128, Adam lr=3e-3, CosineLR, reg=2e-4, drop=0.2", val_acc, elapsed,
        test_accuracy=test_acc, notes=f"H={H}, seed={SEED}"
    )

    # Plot B1 curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    eps = range(1, len(hist["train_loss"]) + 1)
    ax1.plot(eps, hist["train_loss"], label="Train Loss", lw=2)
    ax1.plot(eps, hist["val_loss"], label="Val Loss (Track Split)", lw=2)
    ax1.set_title("B1 NumPy MLP: Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(eps, [a * 100 for a in hist["train_acc"]], label="Train Acc", lw=2)
    ax2.plot(eps, [a * 100 for a in hist["val_acc"]], label="Val Acc (Track Split)", lw=2)
    ax2.axhline(test_acc * 100, color="green", ls="--", lw=1.8, label=f"Final Test Acc ({test_acc*100:.2f}%)")
    ax2.axhline(82.0, color="red", ls=":", lw=1.5, label="Target (82%)")
    ax2.set_title("B1 NumPy MLP: Accuracy Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("figures/b1_mlp_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    with open("figures/b1_summary.json", "w") as f:
        json.dump({
            "overfit_epochs_to_100": len(overfit_accs),
            "random_split_val_acc": rand_val_acc,
            "track_split_val_acc": val_acc,
            "test_acc": test_acc,
            "elapsed_sec": elapsed,
        }, f, indent=2)


if __name__ == "__main__":
    main()

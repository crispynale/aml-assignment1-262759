import os
import time
import json
import numpy as np
import matplotlib.pyplot as plt

from nn_lib import (
    Sequential,
    Conv2d,
    BatchNorm2d,
    MaxPool2d,
    Flatten,
    FullyConnected,
    BatchNorm1d,
    ReLU,
    Dropout,
    Adam,
    CosineLR,
    softmax_with_cross_entropy,
    l2_regularization,
)
from nn_lib.data import load_gtsrb_32x32, split_by_track, augment_batch_numpy
from nn_lib.logger import log_experiment

SEED = 2759
NUM_CLASSES = 43
LOG_PATH = "experiment_log.csv"
os.makedirs("figures", exist_ok=True)


def build_numpy_cnn(rng: np.random.Generator):
    return Sequential(
        Conv2d(3, 16, kernel_size=3, stride=1, padding=1, rng=rng),
        BatchNorm2d(16),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),  # 16 x 16 x 16
        Conv2d(16, 32, kernel_size=3, stride=1, padding=1, rng=rng),
        BatchNorm2d(32),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),  # 32 x 8 x 8
        Conv2d(32, 48, kernel_size=3, stride=1, padding=1, rng=rng),
        BatchNorm2d(48),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),  # 48 x 4 x 4 = 768
        Flatten(),
        FullyConnected(48 * 4 * 4, 128, rng=rng),
        BatchNorm1d(128),
        ReLU(),
        Dropout(p=0.25, rng=rng),
        FullyConnected(128, NUM_CLASSES, rng=rng),
    ).to_dtype(np.float32)


def evaluate(model: Sequential, X: np.ndarray, y: np.ndarray, batch_size: int = 256):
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


def main():
    X_raw, y_all, track_ids, X_test_raw, y_test = load_gtsrb_32x32()
    # Convert to NCHW float32 in [0, 1]
    X_all = X_raw.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    X_test = X_test_raw.transpose(0, 3, 1, 2).astype(np.float32) / 255.0

    tr_idx, val_idx = split_by_track(y_all, track_ids, seed=SEED, val_fraction=0.2)
    mean_c = X_all[tr_idx].mean(axis=(0, 2, 3), keepdims=True)
    std_c = X_all[tr_idx].std(axis=(0, 2, 3), keepdims=True) + 1e-6

    X_tr = (X_all[tr_idx] - mean_c) / std_c
    y_tr = y_all[tr_idx]
    X_val = (X_all[val_idx] - mean_c) / std_c
    y_val = y_all[val_idx]
    X_test_norm = (X_test - mean_c) / std_c

    rng = np.random.default_rng(SEED)
    model = build_numpy_cnn(rng)
    epochs = 16
    batch_size = 128
    reg = 1e-4
    opt = Adam(model.params(), lr=3e-3)
    sched = CosineLR(opt, total_epochs=epochs, min_lr=5e-5)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epoch_sec": []}
    best_val_acc = 0.0
    best_weights = None
    best_bn = None

    print("=== B2.3: Training Vectorized NumPy CNN on Track Split ===")
    t_total = time.time()
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(len(X_tr))
        ep_loss = 0.0
        ep_correct = 0

        for i in range(0, len(X_tr), batch_size):
            idx = perm[i : i + batch_size]
            xb = augment_batch_numpy(X_tr[idx], rng)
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
        ep_sec = time.time() - t_ep

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)
        history["epoch_sec"].append(ep_sec)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = {k: p.value.copy() for k, p in model.params().items()}
            best_bn = [
                (l.running_mean.copy(), l.running_var.copy())
                for l in model.layers
                if isinstance(l, (BatchNorm1d, BatchNorm2d))
            ]

        print(
            f"  Epoch {ep:2d}/{epochs} ({ep_sec:5.1f}s) | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )

    total_sec = time.time() - t_total
    # Restore best checkpoint
    for k, p in model.params().items():
        p.value = best_weights[k]
    bn_idx = 0
    for l in model.layers:
        if isinstance(l, (BatchNorm1d, BatchNorm2d)):
            l.running_mean, l.running_var = best_bn[bn_idx]
            bn_idx += 1

    test_loss, test_acc = evaluate(model, X_test_norm, y_test)
    avg_ep_sec = float(np.mean(history["epoch_sec"]))
    print(f"\n>>> B2 NumPy CNN Best Val Acc: {best_val_acc*100:.2f}% | Avg epoch: {avg_ep_sec:.1f}s (< 180s)")
    print(f">>> B2 FINAL TEST ACCURACY: {test_acc*100:.2f}% (target >= 90.00%) in {total_sec:.1f}s")

    log_experiment(
        LOG_PATH,
        "B2.3 NumPy CNN",
        "Conv(16)-BN-MP-Conv(32)-BN-MP-Conv(48)-BN-MP-FC(128)-FC(43)",
        "track",
        "epochs=16, bs=128, Adam lr=3e-3, CosineLR, reg=1e-4, NumPy shift+jitter aug",
        best_val_acc,
        total_sec,
        test_accuracy=test_acc,
        notes=f"avg_epoch={avg_ep_sec:.1f}s, seed={SEED}",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    eps = range(1, epochs + 1)
    ax1.plot(eps, history["train_loss"], label="Train Loss", lw=2)
    ax1.plot(eps, history["val_loss"], label="Val Loss", lw=2)
    ax1.set_title("B2 NumPy CNN: Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(eps, [a * 100 for a in history["train_acc"]], label="Train Acc", lw=2)
    ax2.plot(eps, [a * 100 for a in history["val_acc"]], label="Val Acc", lw=2)
    ax2.axhline(test_acc * 100, color="green", ls="--", lw=1.8, label=f"Test Acc ({test_acc*100:.2f}%)")
    ax2.axhline(90.0, color="red", ls=":", lw=1.5, label="Target (90%)")
    ax2.set_title("B2 NumPy CNN: Accuracy Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("figures/b2_cnn_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    with open("figures/b2_summary.json", "w") as f:
        json.dump(
            {
                "best_val_acc": best_val_acc,
                "test_acc": test_acc,
                "avg_epoch_sec": avg_ep_sec,
                "total_sec": total_sec,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

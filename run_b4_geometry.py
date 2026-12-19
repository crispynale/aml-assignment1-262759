import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from nn_lib import Sequential, FullyConnected, ReLU, Adam, softmax_with_cross_entropy

SEED = 2759
os.makedirs("figures", exist_ok=True)


def build_relu_mlp(hidden_dims, seed=SEED):
    rng = np.random.default_rng(seed)
    layers = []
    in_dim = 2
    for h in hidden_dims:
        layers.append(FullyConnected(in_dim, h, rng=rng))
        layers.append(ReLU())
        in_dim = h
    layers.append(FullyConnected(in_dim, 2, rng=rng))
    return Sequential(*layers)


def get_activation_patterns(model: Sequential, X_grid: np.ndarray) -> np.ndarray:
    """Returns binary activation pattern array (N_grid, total_hidden_neurons) as uint8."""
    patterns = []
    out = X_grid
    for layer in model.layers:
        out = layer.forward(out)
        if isinstance(layer, ReLU):
            patterns.append((out > 0).astype(np.uint8))
    return np.concatenate(patterns, axis=1)


def count_and_label_regions(model: Sequential, X_grid: np.ndarray):
    """Counts unique activation patterns on the grid and assigns each point a region ID."""
    pats = get_activation_patterns(model, X_grid)
    # Pack bits or view bytes for ultra-fast unique row lookup
    packed = np.packbits(pats, axis=1)
    row_view = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1])))
    _, inverse = np.unique(row_view, return_inverse=True)
    n_regions = int(inverse.max()) + 1
    return n_regions, inverse.ravel(), pats


def compute_affine_map_from_pattern(model: Sequential, pattern: np.ndarray):
    """Computes exact affine map f(x) = x @ A + c for a fixed binary ReLU activation pattern."""
    A = np.eye(2, dtype=np.float64)
    c = np.zeros((1, 2), dtype=np.float64)
    offset = 0
    for layer in model.layers:
        if isinstance(layer, FullyConnected):
            A = A @ layer.W.value
            c = c @ layer.W.value + layer.b.value
        elif isinstance(layer, ReLU):
            width = A.shape[1]
            mask = pattern[offset : offset + width].astype(np.float64)
            offset += width
            A = A * mask[None, :]
            c = c * mask[None, :]
    return A, c


def run_b4():
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=SEED)
    X = X.astype(np.float64)

    # 400 x 400 grid covering the data domain
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))
    X_grid = np.c_[xx.ravel(), yy.ravel()]

    configs = [
        ("1x8", [8]),
        ("1x32", [32]),
        ("1x128", [128]),
        ("2x16", [16, 16]),
    ]
    total_epochs = 100
    track_epochs = [0, 1, 5, 20, total_epochs]
    results = {}

    fig_regions, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=150)
    axes = axes.ravel()

    for idx, (label, dims) in enumerate(configs):
        model = build_relu_mlp(dims, seed=SEED)
        opt = Adam(model.params(), lr=0.02)
        rng = np.random.default_rng(SEED)
        region_history = {}

        # Epoch 0 (before training)
        n_reg, _, _ = count_and_label_regions(model, X_grid)
        region_history[0] = n_reg

        batch_size = 64
        for ep in range(1, total_epochs + 1):
            perm = rng.permutation(len(X))
            for i in range(0, len(X), batch_size):
                xb = X[perm[i : i + batch_size]]
                yb = y[perm[i : i + batch_size]]
                model.zero_grad()
                logits = model.forward(xb)
                loss, d_logits = softmax_with_cross_entropy(logits, yb)
                model.backward(d_logits)
                opt.step()

            if ep in track_epochs:
                n_reg, reg_ids, pats = count_and_label_regions(model, X_grid)
                region_history[ep] = n_reg

        logits_all = model.forward(X)
        acc = float(np.mean(np.argmax(logits_all, axis=1) == y))
        n_reg, reg_ids, pats = count_and_label_regions(model, X_grid)

        # Verify affine map on the largest region
        counts = np.bincount(reg_ids)
        chosen_reg = int(np.argmax(counts))
        pts_in_reg = np.where(reg_ids == chosen_reg)[0]
        pat_chosen = pats[pts_in_reg[0]]
        A, c = compute_affine_map_from_pattern(model, pat_chosen)
        sample_pts = X_grid[pts_in_reg[:100]]
        out_net = model.forward(sample_pts)
        out_aff = sample_pts @ A + c
        max_aff_err = float(np.max(np.abs(out_net - out_aff)))
        assert max_aff_err < 1e-10, f"Affine verification failed: {max_aff_err}"

        results[label] = {
            "hidden_dims": dims,
            "train_acc": acc,
            "region_history": region_history,
            "final_regions": n_reg,
            "affine_max_err": max_aff_err,
            "chosen_region_size": int(counts[chosen_reg]),
            "chosen_A": A.tolist(),
            "chosen_c": c.tolist(),
        }
        print(f"Config {label:5s} | acc={acc:.4f} | regions(ep 0,1,5,20,100)={list(region_history.values())} | affine_err={max_aff_err:.2e}")

        # Plot linear regions colored by region ID + decision boundary + points
        ax = axes[idx]
        # Random hash of region IDs for visual contrast between adjacent regions
        color_rng = np.random.default_rng(42)
        lut = color_rng.uniform(0.15, 0.95, size=(n_reg, 3))
        img_rgb = lut[reg_ids].reshape(400, 400, 3)
        ax.imshow(img_rgb, origin="lower", extent=[x_min, x_max, y_min, y_max], aspect="auto", alpha=0.85)
        ax.scatter(X[y == 0, 0], X[y == 0, 1], c="#1D4ED8", s=8, edgecolors="white", linewidths=0.3, label="Class 0")
        ax.scatter(X[y == 1, 0], X[y == 1, 1], c="#DC2626", s=8, edgecolors="white", linewidths=0.3, label="Class 1")
        ax.set_title(f"MLP {label} — {n_reg} linear regions (acc={acc:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig("figures/b4_linear_regions.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot region count vs epoch
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for label, _ in configs:
        hist = results[label]["region_history"]
        eps = sorted(hist.keys())
        vals = [hist[e] for e in eps]
        ax.plot(eps, vals, marker="o", lw=2.2, label=f"MLP {label} (final={vals[-1]})")
    ax.set_title("Number of Linear Regions on 400x400 Grid During Training", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Number of Linear Regions")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("figures/b4_regions_vs_epoch.png", dpi=150, bbox_inches="tight")
    plt.close()

    with open("figures/b4_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved figures/b4_linear_regions.png, figures/b4_regions_vs_epoch.png, figures/b4_results.json")


if __name__ == "__main__":
    run_b4()

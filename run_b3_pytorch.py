import os
import time
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from nn_lib.data import load_gtsrb_32x32, split_by_track
from nn_lib.logger import log_experiment

SEED = 2759
NUM_CLASSES = 43
LOG_PATH = "experiment_log.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("figures", exist_ok=True)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gpu_augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Fast 100% GPU-batched augmentation for 32x32 traffic signs (no horizontal flips!).
    Applies random affine (rotation +-14 deg, scale 0.85..1.15, translation +-10%, shear +-8 deg),
    brightness/contrast jitter, and random erasing directly on GPU tensors.
    """
    B, C, H, W = x.shape
    dev = x.device

    angle = (torch.rand(B, device=dev) * 28.0 - 14.0) * (np.pi / 180.0)
    shear = (torch.rand(B, device=dev) * 16.0 - 8.0) * (np.pi / 180.0)
    scale = torch.rand(B, device=dev) * 0.30 + 0.85
    tx = torch.rand(B, device=dev) * 0.20 - 0.10
    ty = torch.rand(B, device=dev) * 0.20 - 0.10

    cos_a = torch.cos(angle) / scale
    sin_a = torch.sin(angle) / scale
    tan_s = torch.tan(shear)

    theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a + cos_a * tan_s
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a + sin_a * tan_s
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Brightness & contrast jitter
    c_scale = torch.empty(B, 1, 1, 1, device=dev, dtype=x.dtype).uniform_(0.75, 1.25)
    b_shift = torch.empty(B, 1, 1, 1, device=dev, dtype=x.dtype).uniform_(-0.20, 0.20)
    x = x * c_scale + b_shift

    # Random erasing on 20% of images
    erase_mask = torch.rand(B, device=dev) < 0.20
    if erase_mask.any():
        idxs = torch.where(erase_mask)[0]
        for idx in idxs.tolist():
            eh = int(torch.randint(4, 10, (1,)).item())
            ew = int(torch.randint(4, 10, (1,)).item())
            ey = int(torch.randint(0, H - eh, (1,)).item())
            ex = int(torch.randint(0, W - ew, (1,)).item())
            x[idx, :, ey : ey + eh, ex : ex + ew] = 0.0
    return x


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x):
        w = x.mean(dim=(2, 3))
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w)))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResSEBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c))
            if in_c != out_c
            else nn.Identity()
        )

    def forward(self, x):
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.silu(out + self.shortcut(x))


class GTSRBResSENet(nn.Module):
    """High-accuracy custom ResNet+SE architecture trained from scratch for 32x32 GTSRB."""

    def __init__(self, num_classes=43):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResSEBlock(64, 64), ResSEBlock(64, 64))
        self.pool1 = nn.MaxPool2d(2)
        self.stage2 = nn.Sequential(ResSEBlock(64, 128, dropout=0.05), ResSEBlock(128, 128))
        self.pool2 = nn.MaxPool2d(2)
        self.stage3 = nn.Sequential(ResSEBlock(128, 256, dropout=0.10), ResSEBlock(256, 256))
        self.pool3 = nn.MaxPool2d(2)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.SiLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(384, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.pool3(self.stage3(x))
        return self.head(x)


@torch.no_grad()
def predict_probs(model: nn.Module, X_gpu: torch.Tensor, batch_size: int = 512, tta: bool = False):
    model.eval()
    all_probs = []
    for i in range(0, len(X_gpu), batch_size):
        xb = X_gpu[i : i + batch_size]
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            probs = F.softmax(model(xb), dim=1)
            if tta:
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    probs = probs + F.softmax(model(torch.roll(xb, shifts=(dy, dx), dims=(2, 3))), dim=1)
                probs = probs / 5.0
        all_probs.append(probs.float().cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def train_pytorch_model(
    model_fn,
    X_tr_gpu: torch.Tensor,
    y_tr_gpu: torch.Tensor,
    X_val_gpu: torch.Tensor,
    y_val_np: np.ndarray,
    use_aug: bool = True,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.0,
    class_weights=None,
    seed: int = SEED,
):
    set_seed(seed)
    model = model_fn().to(DEVICE)
    N = len(X_tr_gpu)
    steps_per_epoch = (N + batch_size - 1) // batch_size

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    cw_t = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=cw_t, label_smoothing=label_smoothing)

    best_val_acc = 0.0
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=DEVICE)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_tr_gpu[idx]
            yb = y_tr_gpu[idx]
            if use_aug:
                xb = gpu_augment_batch(xb)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        probs_val = predict_probs(model, X_val_gpu, tta=False)
        val_acc = float(np.mean(np.argmax(probs_val, axis=1) == y_val_np))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    return model, best_val_acc, elapsed


def main():
    print(f"Running B3 (GPU-batched) on device: {DEVICE}", flush=True)
    X_raw, y_all, track_ids, X_test_raw, y_test = load_gtsrb_32x32()
    tr_idx, val_idx = split_by_track(y_all, track_ids, seed=SEED, val_fraction=0.2)

    X_all_f = X_raw.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    X_test_f = X_test_raw.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    mean = X_all_f[tr_idx].mean(axis=(0, 2, 3), keepdims=True)
    std = X_all_f[tr_idx].std(axis=(0, 2, 3), keepdims=True) + 1e-6

    X_tr_gpu = torch.from_numpy((X_all_f[tr_idx] - mean) / std).to(DEVICE)
    y_tr_gpu = torch.from_numpy(y_all[tr_idx]).long().to(DEVICE)
    X_val_gpu = torch.from_numpy((X_all_f[val_idx] - mean) / std).to(DEVICE)
    y_val_np = y_all[val_idx]
    X_test_gpu = torch.from_numpy((X_test_f - mean) / std).to(DEVICE)

    exp_table = []

    # Exp 1: Baseline CNN (no aug)
    print("\n--- Exp 1: Baseline 3-conv CNN (no aug) ---", flush=True)
    m1, val1, t1 = train_pytorch_model(BaselineCNN, X_tr_gpu, y_tr_gpu, X_val_gpu, y_val_np, use_aug=False, epochs=25, lr=2e-3, seed=SEED)
    print(f"  Val Acc = {val1*100:.2f}% ({t1:.1f}s)", flush=True)
    log_experiment(LOG_PATH, "B3.2 Exp1 Baseline CNN", "BaselineCNN", "track", "epochs=25, no aug, AdamW lr=2e-3", val1, t1)
    exp_table.append({"exp": "1. Baseline 3-conv CNN (no aug)", "val_acc": val1, "time_s": t1})

    # Exp 2: Baseline CNN + GPU Augmentation
    print("\n--- Exp 2: Baseline CNN + GTSRB Augmentation ---", flush=True)
    m2, val2, t2 = train_pytorch_model(BaselineCNN, X_tr_gpu, y_tr_gpu, X_val_gpu, y_val_np, use_aug=True, epochs=30, lr=2e-3, seed=SEED)
    print(f"  Val Acc = {val2*100:.2f}% ({t2:.1f}s)", flush=True)
    log_experiment(LOG_PATH, "B3.2 Exp2 Baseline + Aug", "BaselineCNN", "track", "epochs=30, GPU Affine+Jitter+Erasing", val2, t2)
    exp_table.append({"exp": "2. Baseline CNN + Augmentation", "val_acc": val2, "time_s": t2})

    # Exp 3: Custom ResSE-Net + Aug + Label Smoothing
    print("\n--- Exp 3: GTSRBResSENet + Aug + Label Smoothing (0.05) ---", flush=True)
    m3, val3, t3 = train_pytorch_model(GTSRBResSENet, X_tr_gpu, y_tr_gpu, X_val_gpu, y_val_np, use_aug=True, epochs=40, lr=2e-3, label_smoothing=0.05, seed=SEED)
    print(f"  Val Acc = {val3*100:.2f}% ({t3:.1f}s)", flush=True)
    log_experiment(LOG_PATH, "B3.2 Exp3 ResSE-Net", "GTSRBResSENet", "track", "epochs=40, Aug, LS=0.05, OneCycleLR", val3, t3)
    exp_table.append({"exp": "3. ResSE-Net + Aug + Label Smoothing", "val_acc": val3, "time_s": t3})

    # Exp 4: 3-Seed ResSE-Net Ensemble + 5x TTA
    print("\n--- Exp 4: 3-Seed ResSE-Net Ensemble + 5x TTA ---", flush=True)
    ens_models = [m3]
    ens_time = t3
    for s_offset in [1, 2]:
        m_k, val_k, t_k = train_pytorch_model(
            GTSRBResSENet, X_tr_gpu, y_tr_gpu, X_val_gpu, y_val_np,
            use_aug=True, epochs=40, lr=2e-3, label_smoothing=0.05, seed=SEED + s_offset
        )
        ens_models.append(m_k)
        ens_time += t_k
        print(f"  Member {s_offset+1} Val Acc = {val_k*100:.2f}% ({t_k:.1f}s)", flush=True)

    val_probs_ens = sum(predict_probs(m, X_val_gpu, tta=True) for m in ens_models) / len(ens_models)
    val_acc_ens = float(np.mean(np.argmax(val_probs_ens, axis=1) == y_val_np))
    test_probs_ens = sum(predict_probs(m, X_test_gpu, tta=True) for m in ens_models) / len(ens_models)
    test_preds_ens = np.argmax(test_probs_ens, axis=1)
    test_acc_ens = float(np.mean(test_preds_ens == y_test))
    print(f">>> B3.2 Ensemble Val Acc: {val_acc_ens*100:.2f}% | FINAL TEST ACC: {test_acc_ens*100:.2f}% (target >= 98.85%)", flush=True)

    log_experiment(
        LOG_PATH, "B3.2 Exp4 ResSE Ensemble+TTA", "3x GTSRBResSENet", "track",
        "3 seeds x 40 epochs, Aug, LS=0.05, 5x TTA", val_acc_ens, ens_time, test_accuracy=test_acc_ens
    )
    exp_table.append({"exp": "4. 3-Seed ResSE-Net Ensemble + TTA", "val_acc": val_acc_ens, "test_acc": test_acc_ens, "time_s": ens_time})

    # B3.3: Class Imbalance Handling
    print("\n--- B3.3: Class Imbalance (Class-Weighted Loss) ---", flush=True)
    class_counts = np.bincount(y_all[tr_idx], minlength=NUM_CLASSES)
    inv_sqrt_weights = np.sqrt(class_counts.sum() / (NUM_CLASSES * class_counts))
    inv_sqrt_weights = inv_sqrt_weights / inv_sqrt_weights.mean()

    m_cw, val_cw, t_cw = train_pytorch_model(
        GTSRBResSENet, X_tr_gpu, y_tr_gpu, X_val_gpu, y_val_np,
        use_aug=True, epochs=40, lr=2e-3, label_smoothing=0.05, class_weights=inv_sqrt_weights, seed=SEED
    )
    preds_unw = np.argmax(predict_probs(m3, X_test_gpu, tta=True), axis=1)
    preds_cw = np.argmax(predict_probs(m_cw, X_test_gpu, tta=True), axis=1)
    test_acc_cw = float(np.mean(preds_cw == y_test))
    log_experiment(
        LOG_PATH, "B3.3 Class-Weighted ResSE", "GTSRBResSENet (weighted)", "track",
        "epochs=40, inv-sqrt class weights, Aug, LS=0.05", val_cw, t_cw, test_accuracy=test_acc_cw
    )

    def per_class_recall(y_true, y_pred):
        return np.array([np.mean(y_pred[y_true == c] == c) if np.any(y_true == c) else 0.0 for c in range(NUM_CLASSES)])

    rec_unw = per_class_recall(y_test, preds_unw)
    rec_cw = per_class_recall(y_test, preds_cw)
    rarest5 = np.argsort(class_counts)[:5].tolist()
    weakest5 = np.argsort(rec_unw)[:5].tolist()

    bal_unw = float(balanced_accuracy_score(y_test, preds_unw))
    bal_cw = float(balanced_accuracy_score(y_test, preds_cw))
    print(f"  Unweighted Test Acc={np.mean(preds_unw==y_test)*100:.2f}%, Balanced Acc={bal_unw*100:.2f}%", flush=True)
    print(f"  Weighted   Test Acc={test_acc_cw*100:.2f}%, Balanced Acc={bal_cw*100:.2f}%", flush=True)
    print(f"  5 Rarest classes:  {rarest5} | Unweighted recall={np.mean(rec_unw[rarest5])*100:.2f}% -> Weighted={np.mean(rec_cw[rarest5])*100:.2f}%", flush=True)
    print(f"  5 Weakest classes: {weakest5} | Unweighted recall={np.mean(rec_unw[weakest5])*100:.2f}% -> Weighted={np.mean(rec_cw[weakest5])*100:.2f}%", flush=True)

    # Confusion matrix & top-2 confusions
    cm = confusion_matrix(y_test, test_preds_ens, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 8.5), dpi=150)
    im = ax.imshow(np.log1p(cm), cmap="Blues")
    ax.set_title(f"GTSRB Test Confusion Matrix (log1p counts) — Test Acc = {test_acc_ens*100:.2f}%", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig("figures/b3_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_order = np.argsort(cm_off.ravel())[::-1]
    top2_pairs = []
    for idx in flat_order[:2]:
        t_cls, p_cls = divmod(int(idx), NUM_CLASSES)
        top2_pairs.append((t_cls, p_cls, int(cm_off[t_cls, p_cls])))
    print("  Top-2 confusions (true -> pred, count):", top2_pairs, flush=True)

    fig, axes = plt.subplots(2, 10, figsize=(16, 4.2), dpi=150)
    for row_i, (t_cls, p_cls, cnt) in enumerate(top2_pairs):
        err_indices = np.where((y_test == t_cls) & (test_preds_ens == p_cls))[0]
        for col_j in range(10):
            ax = axes[row_i, col_j]
            ax.axis("off")
            if col_j < len(err_indices):
                ax.imshow(X_test_raw[err_indices[col_j]])
            if col_j == 0:
                ax.set_title(f"True {t_cls} -> Pred {p_cls} (n={cnt})", loc="left", fontsize=10, fontweight="bold")
    plt.suptitle("Top-2 Most Frequent Test Confusions (up to 10 images each)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/b3_top_confusions.png", dpi=150, bbox_inches="tight")
    plt.close()

    with open("figures/b3_summary.json", "w") as f:
        json.dump(
            {
                "exp_table": exp_table,
                "ensemble_val_acc": val_acc_ens,
                "ensemble_test_acc": test_acc_ens,
                "unweighted_test_acc": float(np.mean(preds_unw == y_test)),
                "unweighted_balanced_acc": bal_unw,
                "weighted_test_acc": test_acc_cw,
                "weighted_balanced_acc": bal_cw,
                "rarest5": rarest5,
                "rarest5_rec_unw": [float(rec_unw[c]) for c in rarest5],
                "rarest5_rec_cw": [float(rec_cw[c]) for c in rarest5],
                "weakest5": weakest5,
                "weakest5_rec_unw": [float(rec_unw[c]) for c in weakest5],
                "weakest5_rec_cw": [float(rec_cw[c]) for c in weakest5],
                "top2_confusions": top2_pairs,
            },
            f,
            indent=2,
        )
    print("B3_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()

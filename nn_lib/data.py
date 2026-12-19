import os
import numpy as np
from PIL import Image


def load_gtsrb_32x32(data_dir: str = "data", cache_path: str = "data/gtsrb_32x32.npz"):
    """Loads GTSRB via torchvision, resizes all images to 32x32 RGB, extracts track IDs, and caches to .npz."""
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return (
            d["X_train"],
            d["y_train"],
            d["track_ids"],
            d["X_test"],
            d["y_test"],
        )

    import torchvision

    os.makedirs(data_dir, exist_ok=True)
    train_ds = torchvision.datasets.GTSRB(root=data_dir, split="train", download=True)
    test_ds = torchvision.datasets.GTSRB(root=data_dir, split="test", download=True)

    N_train = len(train_ds)
    X_train = np.empty((N_train, 32, 32, 3), dtype=np.uint8)
    y_train = np.empty((N_train,), dtype=np.int64)
    track_ids = np.empty((N_train,), dtype=np.int64)

    # Track ID is uniquely identified by (class_id, filename_prefix)
    track_map = {}
    for i, (img_path, label) in enumerate(train_ds._samples):
        with Image.open(img_path) as im:
            im = im.convert("RGB").resize((32, 32), Image.BILINEAR)
            X_train[i] = np.asarray(im, dtype=np.uint8)
        y_train[i] = label
        fname = os.path.basename(img_path)  # e.g. 00000_00012.ppm
        track_key = (label, fname.split("_")[0])
        if track_key not in track_map:
            track_map[track_key] = len(track_map)
        track_ids[i] = track_map[track_key]

    N_test = len(test_ds)
    X_test = np.empty((N_test, 32, 32, 3), dtype=np.uint8)
    y_test = np.empty((N_test,), dtype=np.int64)
    for i, (img_path, label) in enumerate(test_ds._samples):
        with Image.open(img_path) as im:
            im = im.convert("RGB").resize((32, 32), Image.BILINEAR)
            X_test[i] = np.asarray(im, dtype=np.uint8)
        y_test[i] = label

    np.savez_compressed(
        cache_path,
        X_train=X_train,
        y_train=y_train,
        track_ids=track_ids,
        X_test=X_test,
        y_test=y_test,
    )
    return X_train, y_train, track_ids, X_test, y_test


def split_by_track(y: np.ndarray, track_ids: np.ndarray, seed: int = 2759, val_fraction: float = 0.2):
    """Splits indices by physical sign track using np.random.default_rng(seed), stratified by class."""
    rng = np.random.default_rng(seed)
    unique_tracks = np.unique(track_ids)

    # Group tracks by class so every class is represented in both train and val
    class_to_tracks = {}
    for tr in unique_tracks:
        cls = int(y[track_ids == tr][0])
        class_to_tracks.setdefault(cls, []).append(tr)

    val_tracks = set()
    for cls in sorted(class_to_tracks.keys()):
        tracks = np.array(class_to_tracks[cls])
        rng.shuffle(tracks)
        n_val = max(1, int(round(len(tracks) * val_fraction)))
        if n_val >= len(tracks):
            n_val = len(tracks) - 1
        val_tracks.update(tracks[:n_val].tolist())

    is_val = np.isin(track_ids, list(val_tracks))
    val_idx = np.where(is_val)[0]
    train_idx = np.where(~is_val)[0]
    return train_idx, val_idx


def split_random(n_samples: int, seed: int = 2759, val_fraction: float = 0.2):
    """Naive random frame-level split (leaks frames of the same physical sign across train/val)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_val = int(round(n_samples * val_fraction))
    return perm[n_val:], perm[:n_val]


def augment_batch_numpy(X_nchw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast vectorized NumPy image augmentation for 32x32 RGB batches (N, C, H, W):
    - Random shift / crop with reflect padding (+-2 pixels)
    - Random brightness & contrast jitter
    (Note: NO horizontal flips because traffic signs like Turn Left / Turn Right are asymmetric!)
    """
    N, C, H, W = X_nchw.shape
    pad = 2
    padded = np.pad(X_nchw, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="edge")
    out = np.empty_like(X_nchw)

    dy = rng.integers(0, 2 * pad + 1, size=N)
    dx = rng.integers(0, 2 * pad + 1, size=N)
    for i in range(N):
        out[i] = padded[i, :, dy[i] : dy[i] + H, dx[i] : dx[i] + W]

    # Random brightness/contrast scaling per image
    scale = rng.uniform(0.85, 1.15, size=(N, 1, 1, 1)).astype(X_nchw.dtype)
    shift = rng.uniform(-0.15, 0.15, size=(N, 1, 1, 1)).astype(X_nchw.dtype)
    return out * scale + shift

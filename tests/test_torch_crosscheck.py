import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_lib import (
    Sequential,
    FullyConnected,
    ReLU,
    Dropout,
    BatchNorm1d,
    Conv2d,
    softmax_with_cross_entropy,
)

SEED = 2759
H = 100 + 10 * 9  # 190


def test_b2_conv2d_vs_pytorch():
    print("=== B2.2: NumPy Conv2d vs torch.nn.functional.conv2d ===")
    rng = np.random.default_rng(SEED)
    for stride, padding in [(1, 1), (2, 1), (1, 0)]:
        X_np = rng.normal(0.0, 1.0, size=(4, 3, 12, 12)).astype(np.float64)
        conv = Conv2d(3, 6, kernel_size=3, stride=stride, padding=padding, rng=rng)

        # NumPy forward & backward
        out_np = conv.forward(X_np)
        d_out_np = rng.normal(0.0, 1.0, size=out_np.shape).astype(np.float64)
        d_X_np = conv.backward(d_out_np)

        # PyTorch forward & backward (float64)
        X_t = torch.tensor(X_np, dtype=torch.float64, requires_grad=True)
        W_t = torch.tensor(conv.W.value, dtype=torch.float64, requires_grad=True)
        b_t = torch.tensor(conv.b.value, dtype=torch.float64, requires_grad=True)
        out_t = F.conv2d(X_t, W_t, b_t, stride=stride, padding=padding)
        out_t.backward(torch.tensor(d_out_np, dtype=torch.float64))

        diff_out = np.max(np.abs(out_np - out_t.detach().numpy()))
        diff_dX = np.max(np.abs(d_X_np - X_t.grad.numpy()))
        diff_dW = np.max(np.abs(conv.W.grad - W_t.grad.numpy()))
        diff_db = np.max(np.abs(conv.b.grad - b_t.grad.numpy()))

        print(f"  stride={stride}, pad={padding} | out={diff_out:.2e}, dX={diff_dX:.2e}, dW={diff_dW:.2e}, db={diff_db:.2e}")
        assert max(diff_out, diff_dX, diff_dW, diff_db) < 1e-6


def test_b3_full_network_vs_pytorch():
    print("\n=== B3.1: Full B1 Network NumPy vs PyTorch (float64) ===")
    rng = np.random.default_rng(SEED)
    N, D, C = 16, 32 * 32 * 3, 43
    X_np = rng.normal(0.0, 1.0, size=(N, D)).astype(np.float64)
    y_np = rng.integers(0, C, size=(N,))

    # Build NumPy network: FC(H) -> BN -> ReLU -> Dropout -> FC(H) -> BN -> ReLU -> FC(43)
    fc1 = FullyConnected(D, H, rng=rng)
    bn1 = BatchNorm1d(H, eps=1e-5)
    relu1 = ReLU()
    drop = Dropout(p=0.3, rng=rng)
    fc2 = FullyConnected(H, H, rng=rng)
    bn2 = BatchNorm1d(H, eps=1e-5)
    relu2 = ReLU()
    fc3 = FullyConnected(H, C, rng=rng)

    # Fix dropout mask so both NumPy and PyTorch apply the exact same inverted mask
    mask_np = (rng.random((N, H)) >= 0.3).astype(np.float64) / 0.7
    drop.fixed_mask = mask_np

    model_np = Sequential(fc1, bn1, relu1, drop, fc2, bn2, relu2, fc3)
    model_np.train()
    model_np.zero_grad()

    logits_np = model_np.forward(X_np)
    loss_np, d_logits_np = softmax_with_cross_entropy(logits_np, y_np)
    model_np.backward(d_logits_np)

    # Build identical PyTorch network in float64 and copy weights
    t_fc1 = nn.Linear(D, H).double()
    t_bn1 = nn.BatchNorm1d(H, eps=1e-5).double()
    t_fc2 = nn.Linear(H, H).double()
    t_bn2 = nn.BatchNorm1d(H, eps=1e-5).double()
    t_fc3 = nn.Linear(H, C).double()

    with torch.no_grad():
        t_fc1.weight.copy_(torch.from_numpy(fc1.W.value.T))
        t_fc1.bias.copy_(torch.from_numpy(fc1.b.value.squeeze(0)))
        t_bn1.weight.copy_(torch.from_numpy(bn1.gamma.value.squeeze(0)))
        t_bn1.bias.copy_(torch.from_numpy(bn1.beta.value.squeeze(0)))
        t_fc2.weight.copy_(torch.from_numpy(fc2.W.value.T))
        t_fc2.bias.copy_(torch.from_numpy(fc2.b.value.squeeze(0)))
        t_bn2.weight.copy_(torch.from_numpy(bn2.gamma.value.squeeze(0)))
        t_bn2.bias.copy_(torch.from_numpy(bn2.beta.value.squeeze(0)))
        t_fc3.weight.copy_(torch.from_numpy(fc3.W.value.T))
        t_fc3.bias.copy_(torch.from_numpy(fc3.b.value.squeeze(0)))

    X_t = torch.tensor(X_np, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.long)
    mask_t = torch.tensor(mask_np, dtype=torch.float64)

    z = F.relu(t_bn1(t_fc1(X_t)))
    z = z * mask_t
    z = F.relu(t_bn2(t_fc2(z)))
    logits_t = t_fc3(z)
    loss_t = F.cross_entropy(logits_t, y_t)
    loss_t.backward()

    checks = {
        "logits": np.max(np.abs(logits_np - logits_t.detach().numpy())),
        "loss": abs(loss_np - loss_t.item()),
        "fc1.W": np.max(np.abs(fc1.W.grad - t_fc1.weight.grad.numpy().T)),
        "fc1.b": np.max(np.abs(fc1.b.grad.squeeze(0) - t_fc1.bias.grad.numpy())),
        "bn1.gamma": np.max(np.abs(bn1.gamma.grad.squeeze(0) - t_bn1.weight.grad.numpy())),
        "bn1.beta": np.max(np.abs(bn1.beta.grad.squeeze(0) - t_bn1.bias.grad.numpy())),
        "fc2.W": np.max(np.abs(fc2.W.grad - t_fc2.weight.grad.numpy().T)),
        "fc2.b": np.max(np.abs(fc2.b.grad.squeeze(0) - t_fc2.bias.grad.numpy())),
        "bn2.gamma": np.max(np.abs(bn2.gamma.grad.squeeze(0) - t_bn2.weight.grad.numpy())),
        "bn2.beta": np.max(np.abs(bn2.beta.grad.squeeze(0) - t_bn2.bias.grad.numpy())),
        "fc3.W": np.max(np.abs(fc3.W.grad - t_fc3.weight.grad.numpy().T)),
        "fc3.b": np.max(np.abs(fc3.b.grad.squeeze(0) - t_fc3.bias.grad.numpy())),
    }
    for name, diff in checks.items():
        print(f"  {name:12s} max_abs_diff = {diff:.2e}")
        assert diff < 1e-6, f"Mismatch in {name}: {diff}"
    print("ALL B2.2 AND B3.1 PYTORCH CROSS-CHECKS PASSED (< 1e-6)!")


if __name__ == "__main__":
    test_b2_conv2d_vs_pytorch()
    test_b3_full_network_vs_pytorch()

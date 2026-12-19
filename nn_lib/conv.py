import numpy as np
from .layers import Module, Param


def im2col_strided(X_padded: np.ndarray, kH: int, kW: int, stride: int, out_H: int, out_W: int) -> np.ndarray:
    """Vectorized im2col using numpy stride tricks (zero Python loops over pixels)."""
    N, C, H, W = X_padded.shape
    sN, sC, sH, sW = X_padded.strides
    shape = (N, C, kH, kW, out_H, out_W)
    strides = (sN, sC, sH, sW, stride * sH, stride * sW)
    cols = np.lib.stride_tricks.as_strided(X_padded, shape=shape, strides=strides)
    # Reshape to (N * out_H * out_W, C * kH * kW)
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_H * out_W, C * kH * kW)


def col2im_strided(d_cols: np.ndarray, X_shape: tuple, kH: int, kW: int, stride: int, padding: int, out_H: int, out_W: int) -> np.ndarray:
    """Vectorized col2im inverse of im2col_strided (loops only over small kernel kH x kW, never pixels)."""
    N, C, H, W = X_shape
    H_pad = H + 2 * padding
    W_pad = W + 2 * padding
    d_X_padded = np.zeros((N, C, H_pad, W_pad), dtype=d_cols.dtype)
    d_cols_6d = d_cols.reshape(N, out_H, out_W, C, kH, kW).transpose(0, 3, 4, 5, 1, 2)
    # Only loops over kernel size (e.g. 3x3 = 9 iterations), fully vectorized over N, C, out_H, out_W
    for i in range(kH):
        i_max = i + stride * out_H
        for j in range(kW):
            j_max = j + stride * out_W
            d_X_padded[:, :, i:i_max:stride, j:j_max:stride] += d_cols_6d[:, :, i, j, :, :]
    if padding > 0:
        return d_X_padded[:, :, padding:-padding, padding:-padding]
    return d_X_padded


class Conv2d(Module):
    """2D Convolution layer implemented with vectorized im2col / col2im."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        rng: np.random.Generator = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kH = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.kW = kernel_size if isinstance(kernel_size, int) else kernel_size[1]
        self.stride = stride
        self.padding = padding

        if rng is None:
            rng = np.random.default_rng()
        fan_in = in_channels * self.kH * self.kW
        scale = np.sqrt(2.0 / fan_in)
        self.W = Param(rng.normal(0.0, scale, size=(out_channels, in_channels, self.kH, self.kW)), name="W")
        self.b = Param(np.zeros((out_channels,), dtype=np.float64), name="b")
        self._cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        N, C, H, W = X.shape
        out_H = (H + 2 * self.padding - self.kH) // self.stride + 1
        out_W = (W + 2 * self.padding - self.kW) // self.stride + 1

        if self.padding > 0:
            X_padded = np.pad(X, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)), mode="constant")
        else:
            X_padded = X

        cols = im2col_strided(X_padded, self.kH, self.kW, self.stride, out_H, out_W)  # (N*out_H*out_W, C*kH*kW)
        W_col = self.W.value.reshape(self.out_channels, -1).T  # (C*kH*kW, out_C)
        out = cols @ W_col + self.b.value  # (N*out_H*out_W, out_C)
        out = out.reshape(N, out_H, out_W, self.out_channels).transpose(0, 3, 1, 2)

        self._cache = (X.shape, cols, out_H, out_W)
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        X_shape, cols, out_H, out_W = self._cache
        # (N, out_C, out_H, out_W) -> (N*out_H*out_W, out_C)
        d_out_2d = d_out.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)

        self.b.grad += np.sum(d_out_2d, axis=0)
        d_W_col = cols.T @ d_out_2d  # (C*kH*kW, out_C)
        self.W.grad += d_W_col.T.reshape(self.W.value.shape)

        W_col = self.W.value.reshape(self.out_channels, -1)  # (out_C, C*kH*kW)
        d_cols = d_out_2d @ W_col  # (N*out_H*out_W, C*kH*kW)
        return col2im_strided(d_cols, X_shape, self.kH, self.kW, self.stride, self.padding, out_H, out_W)

    def params(self) -> dict:
        return {"W": self.W, "b": self.b}


class MaxPool2d(Module):
    """Vectorized 2D Max Pooling layer (no Python loops over pixels)."""

    def __init__(self, kernel_size: int = 2, stride: int = None):
        super().__init__()
        self.k = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self._cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        N, C, H, W = X.shape
        out_H = (H - self.k) // self.stride + 1
        out_W = (W - self.k) // self.stride + 1

        # Fast path when non-overlapping and divisible
        if self.stride == self.k and H % self.k == 0 and W % self.k == 0:
            X_reshaped = X.reshape(N, C, out_H, self.k, out_W, self.k)
            X_blocks = X_reshaped.transpose(0, 1, 2, 4, 3, 5).reshape(N, C, out_H, out_W, self.k * self.k)
            argmax = np.argmax(X_blocks, axis=-1)
            out = np.max(X_blocks, axis=-1)
            self._cache = ("fast", X.shape, argmax, out_H, out_W)
            return out

        # General strided path via im2col
        cols = im2col_strided(X, self.k, self.k, self.stride, out_H, out_W)
        cols = cols.reshape(N, out_H, out_W, C, self.k * self.k)
        argmax = np.argmax(cols, axis=-1)
        out = np.max(cols, axis=-1).transpose(0, 3, 1, 2)
        self._cache = ("general", X.shape, argmax, out_H, out_W)
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        mode, X_shape, argmax, out_H, out_W = self._cache
        N, C, H, W = X_shape
        if mode == "fast":
            d_blocks = np.zeros((N, C, out_H, out_W, self.k * self.k), dtype=d_out.dtype)
            # Scatter gradient to argmax positions
            np.put_along_axis(d_blocks, argmax[..., None], d_out[..., None], axis=-1)
            return d_blocks.reshape(N, C, out_H, out_W, self.k, self.k).transpose(0, 1, 2, 4, 3, 5).reshape(X_shape)

        d_cols = np.zeros((N, out_H, out_W, C, self.k * self.k), dtype=d_out.dtype)
        np.put_along_axis(d_cols, argmax[..., None], d_out.transpose(0, 2, 3, 1)[..., None], axis=-1)
        d_cols_2d = d_cols.reshape(N * out_H * out_W, C * self.k * self.k)
        return col2im_strided(d_cols_2d, X_shape, self.k, self.k, self.stride, 0, out_H, out_W)


class BatchNorm2d(Module):
    """2D Batch Normalization over (N, H, W) per channel for CNNs."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.gamma = Param(np.ones((1, num_features, 1, 1), dtype=np.float64), name="gamma")
        self.beta = Param(np.zeros((1, num_features, 1, 1), dtype=np.float64), name="beta")
        self.running_mean = np.zeros((1, num_features, 1, 1), dtype=np.float64)
        self.running_var = np.ones((1, num_features, 1, 1), dtype=np.float64)
        self._cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        if self.training:
            mu = np.mean(X, axis=(0, 2, 3), keepdims=True)
            var = np.var(X, axis=(0, 2, 3), keepdims=True)
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = (X - mu) * inv_std
            out = self.gamma.value * x_hat + self.beta.value

            M = X.shape[0] * X.shape[2] * X.shape[3]
            unbiased_var = var * (M / max(M - 1, 1))
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * unbiased_var

            self._cache = (x_hat, inv_std, M)
            return out
        else:
            x_hat = (X - self.running_mean) / np.sqrt(self.running_var + self.eps)
            return self.gamma.value * x_hat + self.beta.value

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        x_hat, inv_std, M = self._cache
        self.gamma.grad += np.sum(d_out * x_hat, axis=(0, 2, 3), keepdims=True)
        self.beta.grad += np.sum(d_out, axis=(0, 2, 3), keepdims=True)
        sum_g = np.sum(d_out, axis=(0, 2, 3), keepdims=True)
        sum_g_xhat = np.sum(d_out * x_hat, axis=(0, 2, 3), keepdims=True)
        return (self.gamma.value * inv_std / M) * (M * d_out - sum_g - x_hat * sum_g_xhat)

    def params(self) -> dict:
        return {"gamma": self.gamma, "beta": self.beta}

import numpy as np


class Param:
    """Holds a trainable parameter tensor and its accumulated gradient."""

    def __init__(self, value: np.ndarray, name: str = ""):
        self.value = value.astype(np.float64, copy=False)
        self.grad = np.zeros_like(self.value)
        self.name = name

    def zero_grad(self):
        self.grad.fill(0.0)


class Module:
    """Base class for all neural network layers."""

    def __init__(self):
        self.training = True

    def forward(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params(self) -> dict:
        return {}

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)


class Sequential(Module):
    """Chains a list of Module layers in order."""

    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, X: np.ndarray) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        grad = d_out
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def params(self) -> dict:
        result = {}
        for idx, layer in enumerate(self.layers):
            for k, v in layer.params().items():
                result[f"layer{idx}_{layer.__class__.__name__}_{k}"] = v
        return result

    def zero_grad(self):
        for p in self.params().values():
            p.zero_grad()

    def train(self):
        self.training = True
        for layer in self.layers:
            layer.train()

    def eval(self):
        self.training = False
        for layer in self.layers:
            layer.eval()

    def to_dtype(self, dtype):
        for p in self.params().values():
            p.value = p.value.astype(dtype)
            p.grad = p.grad.astype(dtype)
        for layer in self.layers:
            if hasattr(layer, "running_mean"):
                layer.running_mean = layer.running_mean.astype(dtype)
                layer.running_var = layer.running_var.astype(dtype)
        return self


class FullyConnected(Module):
    """Fully connected (affine) layer: Z = X @ W + b."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator = None):
        super().__init__()
        if rng is None:
            rng = np.random.default_rng()
        # He / Kaiming initialization (well-suited for ReLU networks)
        scale = np.sqrt(2.0 / n_in)
        self.W = Param(rng.normal(0.0, scale, size=(n_in, n_out)), name="W")
        self.b = Param(np.zeros((1, n_out), dtype=np.float64), name="b")
        self._X = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self._X = X
        return X @ self.W.value + self.b.value

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        # dL/dW = X^T @ G, dL/db = sum_i G_i, dL/dX = G @ W^T
        self.W.grad += self._X.T @ d_out
        self.b.grad += np.sum(d_out, axis=0, keepdims=True)
        return d_out @ self.W.value.T

    def params(self) -> dict:
        return {"W": self.W, "b": self.b}


class ReLU(Module):
    """Element-wise Rectified Linear Unit: max(0, X)."""

    def __init__(self):
        super().__init__()
        self._mask = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self._mask = X > 0
        return np.where(self._mask, X, 0.0)

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return d_out * self._mask


class Dropout(Module):
    """Inverted Dropout layer with train and eval modes."""

    def __init__(self, p: float = 0.5, rng: np.random.Generator = None):
        super().__init__()
        assert 0.0 <= p < 1.0, "Dropout probability p must be in [0, 1)."
        self.p = p
        self.rng = rng if rng is not None else np.random.default_rng()
        self._mask = None
        self.fixed_mask = None  # Used for deterministic gradient check / PyTorch cross-check

    def forward(self, X: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            return X
        if self.fixed_mask is not None:
            self._mask = self.fixed_mask
        else:
            keep_prob = 1.0 - self.p
            self._mask = (self.rng.random(X.shape) < keep_prob).astype(X.dtype) / keep_prob
        return X * self._mask

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            return d_out
        return d_out * self._mask


class BatchNorm1d(Module):
    """1D Batch Normalization with batch stats in train mode and running stats in eval mode."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.gamma = Param(np.ones((1, num_features), dtype=np.float64), name="gamma")
        self.beta = Param(np.zeros((1, num_features), dtype=np.float64), name="beta")
        self.running_mean = np.zeros((1, num_features), dtype=np.float64)
        self.running_var = np.ones((1, num_features), dtype=np.float64)
        self._cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        if self.training:
            mu = np.mean(X, axis=0, keepdims=True)
            var = np.var(X, axis=0, keepdims=True)  # Biased variance (1/N), matches PyTorch
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = (X - mu) * inv_std
            out = self.gamma.value * x_hat + self.beta.value

            # Update running statistics (using unbiased variance for running_var like PyTorch)
            N = X.shape[0]
            unbiased_var = var * (N / max(N - 1, 1))
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * unbiased_var

            self._cache = (x_hat, inv_std)
            return out
        else:
            x_hat = (X - self.running_mean) / np.sqrt(self.running_var + self.eps)
            return self.gamma.value * x_hat + self.beta.value

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        x_hat, inv_std = self._cache
        N = d_out.shape[0]

        self.gamma.grad += np.sum(d_out * x_hat, axis=0, keepdims=True)
        self.beta.grad += np.sum(d_out, axis=0, keepdims=True)

        # Vectorized BatchNorm input gradient (derived in Part A2.3):
        # dL/dx = (gamma / (N * sqrt(var + eps))) * (N*g - sum(g) - x_hat * sum(g * x_hat))
        sum_g = np.sum(d_out, axis=0, keepdims=True)
        sum_g_xhat = np.sum(d_out * x_hat, axis=0, keepdims=True)
        d_X = (self.gamma.value * inv_std / N) * (N * d_out - sum_g - x_hat * sum_g_xhat)
        return d_X

    def params(self) -> dict:
        return {"gamma": self.gamma, "beta": self.beta}


class Flatten(Module):
    """Flattens (N, C, H, W) tensor to (N, C*H*W)."""

    def __init__(self):
        super().__init__()
        self._shape = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self._shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return d_out.reshape(self._shape)


def softmax_with_cross_entropy(logits: np.ndarray, targets: np.ndarray):
    """Numerically stable Softmax + Cross-Entropy loss and gradient w.r.t. logits.

    Args:
        logits: shape (N, C)
        targets: integer class indices, shape (N,)
    Returns:
        loss (float): mean cross-entropy loss over batch
        d_logits (np.ndarray): gradient dL/d(logits), shape (N, C)
    """
    N = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    # Mean negative log-likelihood
    log_probs = shifted - np.log(np.sum(exp_scores, axis=1, keepdims=True))
    loss = -np.mean(log_probs[np.arange(N), targets])

    # dL/dz = (p - e_y) / N
    d_logits = probs.copy()
    d_logits[np.arange(N), targets] -= 1.0
    d_logits /= N
    return float(loss), d_logits


def l2_regularization(params: dict, reg_strength: float) -> float:
    """Adds L2 penalty 0.5 * reg * ||W||^2 to loss and reg * W to W.grad (weights only)."""
    if reg_strength <= 0.0:
        return 0.0
    reg_loss = 0.0
    for name, param in params.items():
        # Apply L2 regularization to weights (not biases or BatchNorm params)
        if param.name == "W":
            reg_loss += 0.5 * reg_strength * np.sum(param.value ** 2)
            param.grad += reg_strength * param.value
    return float(reg_loss)

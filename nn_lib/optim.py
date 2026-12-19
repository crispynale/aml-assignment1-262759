import numpy as np


class SGD:
    """Stochastic Gradient Descent with momentum."""

    def __init__(self, params: dict, lr: float = 1e-2, momentum: float = 0.9):
        self.params = params
        self.lr = lr
        self.momentum = momentum
        self.velocities = {k: np.zeros_like(p.value) for k, p in params.items()}

    def step(self):
        for k, p in self.params.items():
            v = self.velocities[k]
            v = self.momentum * v - self.lr * p.grad
            self.velocities[k] = v
            p.value += v

    def zero_grad(self):
        for p in self.params.values():
            p.zero_grad()


class Adam:
    """Adam optimizer with bias correction."""

    def __init__(self, params: dict, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(p.value) for k, p in params.items()}
        self.v = {k: np.zeros_like(p.value) for k, p in params.items()}

    def step(self):
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for k, p in self.params.items():
            g = p.grad
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            p.value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.params.values():
            p.zero_grad()


class StepLR:
    """Decays optimizer learning rate by gamma every step_size epochs."""

    def __init__(self, optimizer, step_size: int = 10, gamma: float = 0.5):
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.step_size = step_size
        self.gamma = gamma

    def step(self, epoch: int):
        self.optimizer.lr = self.base_lr * (self.gamma ** (epoch // self.step_size))
        return self.optimizer.lr


class CosineLR:
    """Cosine annealing learning rate schedule."""

    def __init__(self, optimizer, total_epochs: int, min_lr: float = 1e-5):
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.total_epochs = total_epochs
        self.min_lr = min_lr

    def step(self, epoch: int):
        progress = min(epoch / max(self.total_epochs, 1), 1.0)
        self.optimizer.lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + np.cos(np.pi * progress))
        return self.optimizer.lr

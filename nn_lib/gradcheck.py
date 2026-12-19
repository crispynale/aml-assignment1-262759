import numpy as np


def relative_error(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Max relative error over entries that are not close to zero."""
    denom = np.maximum(np.abs(a) + np.abs(b), eps)
    mask = (np.abs(a) > 1e-7) | (np.abs(b) > 1e-7)
    if not np.any(mask):
        return float(np.max(np.abs(a - b)))
    return float(np.max(np.abs(a[mask] - b[mask]) / denom[mask]))


def numerical_gradient(f, x: np.ndarray, delta: float = 1e-5) -> np.ndarray:
    """Centered finite-difference gradient of scalar function f at tensor x."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(x[idx])
        x[idx] = orig + delta
        f_plus = f()
        x[idx] = orig - delta
        f_minus = f()
        x[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2.0 * delta)
        it.iternext()
    return grad


def check_layer_gradient(layer, X: np.ndarray, delta: float = 1e-5, tol: float = 1e-5, rng=None) -> dict:
    """Gradient-checks a single layer's input gradient and all parameter gradients."""
    if rng is None:
        rng = np.random.default_rng(42)
    X_copy = X.astype(np.float64).copy()
    for p in layer.params().values():
        p.zero_grad()

    out = layer.forward(X_copy)
    d_out = rng.normal(0.0, 1.0, size=out.shape)
    d_X_analytic = layer.backward(d_out)

    def scalar_loss():
        return float(np.sum(layer.forward(X_copy) * d_out))

    d_X_num = numerical_gradient(scalar_loss, X_copy, delta=delta)
    errors = {"input": relative_error(d_X_analytic, d_X_num)}

    for name, p in layer.params().items():
        g_analytic = p.grad.copy()
        g_num = numerical_gradient(scalar_loss, p.value, delta=delta)
        errors[name] = relative_error(g_analytic, g_num)

    for k, err in errors.items():
        assert err < tol, f"{layer.__class__.__name__} gradcheck failed for {k}: rel_err={err:.2e} >= {tol}"
    return errors


def check_model_gradient(model, X: np.ndarray, targets: np.ndarray, loss_fn, reg: float = 0.0, delta: float = 1e-5, tol: float = 1e-5) -> dict:
    """Gradient-checks every parameter of a full model (with optional L2 regularization)."""
    from .layers import l2_regularization

    model.zero_grad()
    logits = model.forward(X)
    loss, d_logits = loss_fn(logits, targets)
    model.backward(d_logits)
    loss += l2_regularization(model.params(), reg)

    analytic_grads = {k: p.grad.copy() for k, p in model.params().items()}
    errors = {}
    max_abs = {}

    def eval_loss():
        out = model.forward(X)
        l, _ = loss_fn(out, targets)
        if reg > 0.0:
            for p in model.params().values():
                if p.name == "W":
                    l += 0.5 * reg * np.sum(p.value ** 2)
        return float(l)

    for k, p in model.params().items():
        g_num = numerical_gradient(eval_loss, p.value, delta=delta)
        errors[k] = relative_error(analytic_grads[k], g_num)
        max_abs[k] = float(np.max(np.abs(analytic_grads[k])))
        assert errors[k] < tol, f"Model gradcheck failed for {k}: rel_err={errors[k]:.2e} >= {tol}"

    return {"rel_errors": errors, "max_abs_grad": max_abs}

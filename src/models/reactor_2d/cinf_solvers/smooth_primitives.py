"""
C-infinity smooth primitives for fixed-topology AlgoNet-style reactor solvers.

The design mirrors the paper's idea: data-dependent choices are replaced by
smooth gates or by evaluating a fixed bank of candidate paths and mixing them.
Python loops in these solvers are fixed unrolls that define the network topology;
they are not data-dependent WHILE/IF exits.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence, TypeVar, Union

import numpy as np

ArrayLike = Union[np.ndarray, float]
T = TypeVar("T")


def asarray(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return np.nan_to_num(arr, nan=0.0, posinf=1.0e150, neginf=-1.0e150)


def sigmoid(x: ArrayLike, steepness: float = 1.0) -> np.ndarray:
    """C-infinity logistic gate sigma(s*x), replacing a Heaviside step."""
    return 0.5 * (1.0 + np.tanh(0.5 * float(steepness) * asarray(x)))


def smooth_if(condition_score: ArrayLike, then_value: ArrayLike, else_value: ArrayLike, *, steepness: float = 1.0):
    """C-infinity replacement of `if condition_score > 0: then else: else`."""
    gate = sigmoid(condition_score, steepness=steepness)
    return gate * then_value + (1.0 - gate) * else_value


def smooth_blend(weight: ArrayLike, a: ArrayLike, b: ArrayLike):
    """Probability-gated assignment: weight*a + (1-weight)*b."""
    w = asarray(weight)
    return w * a + (1.0 - w) * b


def softplus(x: ArrayLike, beta: float = 20.0) -> np.ndarray:
    """Beta-softplus, C-infinity and close to max(x, 0)."""
    beta_value = float(beta)
    return np.logaddexp(0.0, beta_value * asarray(x)) / beta_value


def smooth_floor(x: ArrayLike, floor: float, beta: float = 50.0) -> np.ndarray:
    """C-infinity lower floor: floor + softplus(x-floor)."""
    return float(floor) + softplus(asarray(x) - float(floor), beta=beta)


def smooth_abs(x: ArrayLike, eps: float = 1.0e-12) -> np.ndarray:
    """C-infinity absolute-value surrogate sqrt(x^2+eps^2)."""
    x_arr = np.clip(asarray(x), -1.0e150, 1.0e150)
    return np.sqrt(x_arr ** 2 + float(eps) ** 2)


def smooth_max2(a: ArrayLike, b: ArrayLike, beta: float = 20.0) -> np.ndarray:
    """C-infinity max(a,b) via softplus/log-sum-exp without hard max."""
    a_arr = asarray(a)
    b_arr = asarray(b)
    beta_value = float(beta)
    return b_arr + np.logaddexp(0.0, beta_value * (a_arr - b_arr)) / beta_value


def smooth_min2(a: ArrayLike, b: ArrayLike, beta: float = 20.0) -> np.ndarray:
    """C-infinity min(a,b)."""
    return -smooth_max2(-asarray(a), -asarray(b), beta=beta)


def smooth_clip(x: ArrayLike, lo: float, hi: float, beta: float = 20.0) -> np.ndarray:
    """C-infinity approximation of clipping to [lo, hi]."""
    return smooth_min2(smooth_max2(x, lo, beta=beta), hi, beta=beta)


def safe_smooth_divide(num: ArrayLike, den: ArrayLike, floor: float = 1.0e-30, beta: float = 50.0) -> np.ndarray:
    """Smoothly protected division with a C-infinity magnitude floor."""
    den_mag = smooth_floor(smooth_abs(den, eps=floor), floor, beta=beta)
    return asarray(num) / den_mag


def sech(x: ArrayLike) -> np.ndarray:
    """Hyperbolic secant used by Petersen-style smooth WHILE semantics."""
    return 1.0 / np.cosh(asarray(x))


def phi_inf(x: ArrayLike, steepness: float = 1.0) -> np.ndarray:
    """Petersen-style C-infinity WHILE execution probability phi_inf=1-sech(s*x)."""
    return 1.0 - sech(float(steepness) * asarray(x))


def probability_gated_assignment(old: ArrayLike, new: ArrayLike, p: ArrayLike):
    """Smooth assignment old := p*new + (1-p)*old."""
    return smooth_blend(p, new, old)


def smooth_while_unroll(
    state: T,
    body: Callable[[T, float], T],
    condition_measure: Callable[[T], ArrayLike],
    *,
    max_iterations: int,
    steepness: float = 1.0,
    initial_probability: float = 1.0,
) -> T:
    """Fixed unroll of a WHILE loop with smooth execution probability.

    There is deliberately no `break`: `max_iterations` is static topology.
    The body receives p and must use probability-gated assignments internally.
    """
    probability = float(initial_probability)
    out = state
    for _ in range(int(max_iterations)):
        probability = probability * float(np.mean(phi_inf(condition_measure(out), steepness=steepness)))
        out = body(out, probability)
    return out


def softmax(logits: ArrayLike, axis: int = -1) -> np.ndarray:
    """Smooth normalized exponential weights, centered by mean instead of hard max."""
    z = asarray(logits)
    centered = z - np.mean(z, axis=axis, keepdims=True)
    exp_values = np.exp(centered)
    return exp_values / np.sum(exp_values, axis=axis, keepdims=True)


def soft_integer_weights(
    continuous_value: ArrayLike,
    choices: Union[Sequence[int], np.ndarray],
    *,
    steepness: float = 4.0,
) -> np.ndarray:
    """Smooth weights over a fixed bank of integer candidate paths."""
    choices_array = asarray(choices)
    value = asarray(continuous_value)
    logits = -float(steepness) * (choices_array - value) ** 2
    return softmax(logits, axis=0)


def smooth_active_mask(indices: ArrayLike, active_count: ArrayLike, *, steepness: float = 8.0) -> np.ndarray:
    """Smoothly activate first `active_count` entries of a fixed maximum grid."""
    i = asarray(indices)
    return sigmoid(asarray(active_count) - (i + 0.5), steepness=steepness)


def weighted_sum(values: Iterable[ArrayLike], weights: ArrayLike):
    """Weighted sum of a finite list of same-shaped arrays."""
    vals = list(values)
    w = asarray(weights).reshape((-1,) + (1,) * np.ndim(vals[0]))
    stacked = np.stack([asarray(v) for v in vals], axis=0)
    return np.sum(w * stacked, axis=0)


def smooth_substep_desire(rate_ratio: float, threshold: float, max_inner: int, *, beta: float = 8.0) -> float:
    """Continuous analogue of `1 if ratio<=thr else ceil(log2(ratio))`.

    The output is approximately in [1, max_inner] and is converted to a smooth
    mixture over candidate integer paths by `soft_integer_weights`.
    """
    rate_ratio_s = smooth_floor(rate_ratio, 1.0e-30, beta=50.0)
    threshold_s = smooth_floor(threshold, 1.0e-30, beta=50.0)
    log2_ratio = np.log(rate_ratio_s / threshold_s) / np.log(2.0)
    excess = softplus(log2_ratio, beta=beta)
    return float(smooth_clip(1.0 + excess, 1.0, float(max_inner), beta=beta))


__all__ = [
    "sigmoid",
    "smooth_if",
    "smooth_blend",
    "softplus",
    "smooth_floor",
    "smooth_abs",
    "smooth_max2",
    "smooth_min2",
    "smooth_clip",
    "safe_smooth_divide",
    "phi_inf",
    "probability_gated_assignment",
    "smooth_while_unroll",
    "softmax",
    "soft_integer_weights",
    "smooth_active_mask",
    "weighted_sum",
    "smooth_substep_desire",
]

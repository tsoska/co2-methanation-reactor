"""
C-infinity smooth primitives used by the reactor AlgoNet demo.

The intent is to avoid data-dependent branches, hard max/min, hard clipping,
integer-like choices, or convergence-dependent loops.  All functions below are
C-infinity on their stated domains and are compatible with JAX automatic
differentiation.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..differentiation.backend import jnn, jnp


@dataclass(frozen=True)
class SmoothAlgoNetConfig:
    default_gate_steepness: float = 20.0
    default_while_steepness: float = 5.0
    default_tau: float = 1.0
    default_beta: float = 1.0
    default_eps: float = 1e-30


class SmoothAlgoNetOps:
    """
    Reusable C-infinity operators for AlgoNet-style control-flow smoothing.

    This class centralizes smooth approximations for if/while/max/floor style
    patterns so the same block is reusable across modules and algorithms.
    It is for smoothing the algorithmic map itself (branches, guards, floors,
    denominator protection), not for choosing a PDE discretisation.
    """

    def __init__(self, config: SmoothAlgoNetConfig | None = None):
        self.config = config or SmoothAlgoNetConfig()

    def logistic_gate(self, x, steepness: float | None = None):
        slope = self.config.default_gate_steepness if steepness is None else steepness
        return jnn.sigmoid(slope * x)

    def smooth_if(self, condition_value, then_value, else_value, steepness: float | None = None):
        w = self.logistic_gate(condition_value, steepness=steepness)
        return w * then_value + (1.0 - w) * else_value

    def smooth_max(self, left, right, beta: float | None = None):
        beta_value = self.config.default_beta if beta is None else beta
        return right + jnn.softplus(beta_value * (left - right)) / beta_value

    def smooth_min(self, left, right, beta: float | None = None):
        return -self.smooth_max(-left, -right, beta=beta)

    def smooth_clip(self, values, lower=None, upper=None, beta: float | None = None):
        result = values
        if lower is not None:
            result = self.smooth_max(result, lower, beta=beta)
        if upper is not None:
            result = self.smooth_min(result, upper, beta=beta)
        return result

    def sech(self, x):
        return 1.0 / jnp.cosh(x)

    def phi_cinf_while(self, x, steepness: float | None = None):
        slope = self.config.default_while_steepness if steepness is None else steepness
        return 1.0 - self.sech(slope * x)

    def positive_softplus(self, raw, floor: float = 0.0, beta: float | None = None):
        beta_value = self.config.default_beta if beta is None else beta
        return floor + jnn.softplus(beta_value * raw) / beta_value

    def inv_positive_softplus(self, y, floor: float = 0.0, beta: float | None = None):
        beta_value = self.config.default_beta if beta is None else beta
        yy = beta_value * (y - floor)
        return (yy + jnp.log1p(-jnp.exp(-yy))) / beta_value

    def smooth_normalized_exp_weights(self, values, tau: float | None = None):
        tau_value = self.config.default_tau if tau is None else tau
        scaled = values / tau_value
        center = jnp.mean(scaled)
        e = jnp.exp(scaled - center)
        return e / jnp.sum(e)

    def smooth_peak(self, values, tau: float | None = None):
        w = self.smooth_normalized_exp_weights(values.reshape(-1), tau=tau)
        return jnp.sum(w * values.reshape(-1))

    def weighted_softmax(self, values, weights, tau: float | None = None, eps: float | None = None):
        tau_value = self.config.default_tau if tau is None else tau
        eps_value = self.config.default_eps if eps is None else eps
        logits = values / tau_value + jnp.log(weights + eps_value)
        center = jnp.mean(logits)
        e = jnp.exp(logits - center)
        return e / jnp.sum(e)

    def weighted_softmin(self, values, weights, tau: float | None = None, eps: float | None = None):
        return self.weighted_softmax(-values, weights, tau=tau, eps=eps)

    def smooth_floor(self, y, floor: float = 0.0, beta: float | None = None):
        beta_value = self.config.default_beta if beta is None else beta
        return floor + jnn.softplus(beta_value * (y - floor)) / beta_value

    def safe_denominator(self, denominator, floor: float | None = None, beta: float | None = None):
        floor_value = self.config.default_eps if floor is None else floor
        return self.smooth_floor(denominator, floor=floor_value, beta=beta)

    def safe_divide(self, numerator, denominator, floor: float | None = None, beta: float | None = None):
        return numerator / self.safe_denominator(denominator, floor=floor, beta=beta)


class HardAlgoNetOps(SmoothAlgoNetOps):
    """Hard/discrete counterparts with the same API as SmoothAlgoNetOps."""

    def logistic_gate(self, x, steepness: float | None = None):
        return (x > 0).astype(float) if hasattr(x, "astype") else float(x > 0)

    def smooth_if(self, condition_value, then_value, else_value, steepness: float | None = None):
        return jnp.where(condition_value > 0, then_value, else_value)

    def phi_cinf_while(self, x, steepness: float | None = None):
        return (x != 0).astype(float) if hasattr(x, "astype") else float(x != 0)

    def smooth_max(self, left, right, beta: float | None = None):
        return jnp.maximum(left, right)

    def smooth_min(self, left, right, beta: float | None = None):
        return jnp.minimum(left, right)

    def smooth_clip(self, values, lower=None, upper=None, beta: float | None = None):
        result = values
        if lower is not None:
            result = jnp.maximum(result, lower)
        if upper is not None:
            result = jnp.minimum(result, upper)
        return result

    def smooth_floor(self, y, floor: float = 0.0, beta: float | None = None):
        return jnp.maximum(y, floor)

    def safe_denominator(self, denominator, floor: float | None = None, beta: float | None = None):
        floor_value = self.config.default_eps if floor is None else floor
        return jnp.maximum(denominator, floor_value)


DEFAULT_SMOOTH_OPS = SmoothAlgoNetOps()
DEFAULT_HARD_OPS = HardAlgoNetOps()


def algonet_ops(mode: str, config: SmoothAlgoNetConfig | None = None):
    """Return the operator family matching a smoothing mode."""
    if mode == "cinf":
        return SmoothAlgoNetOps(config)
    if mode == "hard":
        return HardAlgoNetOps(config)
    raise ValueError("mode must be 'cinf' or 'hard'")


def logistic_gate(x, steepness: float = 20.0):
    """C-infinity replacement for a Heaviside/if gate."""
    return DEFAULT_SMOOTH_OPS.logistic_gate(x, steepness=steepness)


def smooth_if(condition_value, then_value, else_value, steepness: float = 20.0):
    """
    Smooth replacement for:
        if condition_value > 0: then_value else: else_value
    using a sigmoid-weighted convex blend.
    """
    return DEFAULT_SMOOTH_OPS.smooth_if(condition_value, then_value, else_value, steepness=steepness)


def sech(x):
    """Numerically simple hyperbolic secant."""
    return DEFAULT_SMOOTH_OPS.sech(x)


def phi_cinf_while(x, steepness: float = 5.0):
    """
    Petersen et al.'s C-infinity WHILE execution probability shape:
        phi_infty(x) = 1 - sech(s*x)
    It is smooth and maps R -> [0, 1).  It is useful for smoothing loop-exit
    probability, although this reactor demo uses fixed-count recurrent loops.
    """
    return DEFAULT_SMOOTH_OPS.phi_cinf_while(x, steepness=steepness)


def positive_softplus(raw, floor: float = 0.0, beta: float = 1.0):
    """C-infinity map from R to (floor, infinity)."""
    return DEFAULT_SMOOTH_OPS.positive_softplus(raw, floor=floor, beta=beta)


def inv_positive_softplus(y, floor: float = 0.0, beta: float = 1.0):
    """
    Inverse of positive_softplus for y > floor.
    Uses y + log(1-exp(-y)) form for stability.
    """
    return DEFAULT_SMOOTH_OPS.inv_positive_softplus(y, floor=floor, beta=beta)


def smooth_normalized_exp_weights(values, tau: float):
    """
    Smooth softmax weights without subtracting a hard max.

    Subtracting max(values) is numerically common but introduces a nonsmooth
    primitive in the computation graph.  Here we subtract mean(values), which is
    smooth and keeps the exponentials centered well enough for the temperatures
    in this example.
    """
    return DEFAULT_SMOOTH_OPS.smooth_normalized_exp_weights(values, tau=tau)


def smooth_peak(values, tau: float):
    """Softmax-weighted C-infinity approximation to max(values)."""
    return DEFAULT_SMOOTH_OPS.smooth_peak(values, tau=tau)


def weighted_softmax(values, weights, tau: float = 1.0, eps: float = 1e-30):
    """
    Weighted SoftMax: SoftMax(values/tau + log(weights)).
    weights must be positive; eps is a fixed constant, not a data-dependent clip.
    """
    return DEFAULT_SMOOTH_OPS.weighted_softmax(values, weights, tau=tau, eps=eps)


def weighted_softmin(values, weights, tau: float = 1.0, eps: float = 1e-30):
    """Weighted SoftMin implemented via weighted SoftMax(-values)."""
    return DEFAULT_SMOOTH_OPS.weighted_softmin(values, weights, tau=tau, eps=eps)


def smooth_floor(y, floor: float = 0.0, beta: float = 1.0):
    """C-infinity soft lower floor: approximately max(y, floor), but smooth."""
    return DEFAULT_SMOOTH_OPS.smooth_floor(y, floor=floor, beta=beta)


def smooth_max(left, right, beta: float = 1.0):
    """C-infinity soft maximum of two values."""
    return DEFAULT_SMOOTH_OPS.smooth_max(left, right, beta=beta)


def smooth_min(left, right, beta: float = 1.0):
    """C-infinity soft minimum of two values."""
    return DEFAULT_SMOOTH_OPS.smooth_min(left, right, beta=beta)


def smooth_clip(values, lower=None, upper=None, beta: float = 1.0):
    """C-infinity soft lower/upper clipping."""
    return DEFAULT_SMOOTH_OPS.smooth_clip(values, lower=lower, upper=upper, beta=beta)


def safe_divide(numerator, denominator, floor: float = 1e-30, beta: float = 1.0):
    """C-infinity guarded division using a smooth denominator floor."""
    return DEFAULT_SMOOTH_OPS.safe_divide(numerator, denominator, floor=floor, beta=beta)

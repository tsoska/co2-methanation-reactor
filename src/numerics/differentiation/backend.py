from __future__ import annotations

try:
    import jax as _jax
    import jax.nn as _jnn
    import jax.numpy as _jnp

    JAX_AVAILABLE = True
    jax = _jax
    jnn = _jnn
    jnp = _jnp
except Exception:
    import numpy as _jnp

    JAX_AVAILABLE = False
    jnp = _jnp

    class _DummyConfig:
        @staticmethod
        def update(*_args, **_kwargs):
            return None

    class _DummyJax:
        config = _DummyConfig()

        @staticmethod
        def block_until_ready(value):
            return value

        @staticmethod
        def jacfwd(_fun):
            raise RuntimeError(
                "Automatic differentiation requires `jax` and `jaxlib`, which are not available in this global Python installation."
            )

    class _DummyNN:
        @staticmethod
        def sigmoid(x):
            return 1.0 / (1.0 + jnp.exp(-x))

        @staticmethod
        def softplus(x):
            return jnp.logaddexp(0.0, x)

    jax = _DummyJax()
    jnn = _DummyNN()

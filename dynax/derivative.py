"""Various functions for computing Lie derivatives."""

from __future__ import annotations  # delayed evaluation of annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.experimental.jet import jet

from .custom_types import Scalar, ScalarFunc, VectorFunc


def lie_derivative(f: VectorFunc, h: ScalarFunc, n: int = 1) -> ScalarFunc:
    r"""Return the Lie (or directional) derivative of `h` along `f`.

    The Lie derivative of order `n` is recursively defined as

    .. math::

        L_f^0 h(x) &= h(x) \\
        L_f^n h(x) &= (\nabla_x L_f^{n-1} h)(x)^T f(x)

    Args:
        f: Function from :math:`\mathbb{R}^n` to :math:`\mathbb{R}^n`.
        h: Function from :math:`\mathbb{R}^n` to :math:`\mathbb{R}`.
        n: Order of the Lie derivative.

    Returns:
        The `n`-th order Lie derivative (a function from :math:`\mathbb{R}^n` to
        :math:`\mathbb{R}`).

    """
    if n < 0:
        raise ValueError(f"n must be non-negative but is {n}")
    if n == 0:
        return h
    else:
        lie_der = lie_derivative(f, h, n=n - 1)
        return lambda x: jax.jvp(
            lie_der,
            (x,),
            (f(x),),
        )[1]


def lie_derivative_jet(f: VectorFunc, h: ScalarFunc, n: int = 1) -> ScalarFunc:
    """Compute the n-th order Lie derivative of `h` along `f` using Taylor-mode AD.

    Takes the same arguments as :py:func:`lie_derivative` and returns the same type,
    but uses Taylor-mode differentiation via :py:func:`lie_derivatives_jet` internally.
    Unlike :py:func:`lie_derivatives_jet`, only the n-th order derivative is returned.

    """

    def liefun(x: Array) -> Scalar:
        return lie_derivatives_jet(f, h, n)(x)[-1]

    return liefun


def lie_derivatives_jet(
    f: VectorFunc, h: ScalarFunc | VectorFunc, n: int = 1
) -> VectorFunc:
    """Return all Lie derivatives up to order `n` using Taylor-mode differentiation.

    Uses :py:func:`jax.experimental.jet.jet`, which currently does not compose
    with :py:func:`jax.grad`, but with :py:func:`jax.jacfwd`. If `h` returns an
    array, the result has shape `(n + 1, *h(x).shape)`.

    See :cite:p:`robenackComputationLieDerivatives2005`.

    """

    def liefun(x: Array) -> Array:
        # Series of x(t) = ϕₜ(x_0). The series of `jet` hold derivatives, not
        # normalized Taylor coefficients.
        x_primals = [x]
        x_series = [jnp.zeros_like(x) for _ in range(n)]
        for k in range(n):
            # Series of z(t) = f(x(t))
            z_primals, z_series = jet(f, x_primals, (x_series,))
            z = [z_primals] + z_series
            # ẋ(t) = z(t), so the (k+1)-th derivative of x is the k-th of z.
            x_series[k] = z[k]
        # Series of y(t) = h(x(t)) = h(ϕₜ(x_0)), whose derivatives are Lᶠᵏh(x_0)
        y_primals, y_series = jet(h, x_primals, (x_series,))
        return jnp.array((y_primals, *y_series))

    return liefun

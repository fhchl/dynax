"""Structural and practical identifiability of the free parameters of a model.

Both functions return a mask that is `True` for the identifiable parameters, and a
basis of the directions in parameter space along which the output does not change to
first order, with columns of unit length. Parameters are in the order of
:py:func:`dynax.estimation.ravel_and_bounds`, i.e. of the `key_paths` returned by
:py:func:`dynax.estimation.fit_least_squares`. Evaluate them at generic parameters,
initial state and input: at special points, such as an equilibrium with zero input,
identifiable parameters can seem unidentifiable.
"""

from typing import Any, Optional

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .custom_types import ArrayLike
from .derivative import lie_derivatives_jet
from .estimation import (
    _jacfwd,
    _nonzero_std,
    _pinv_and_null_space,
    _simulate,
    ravel_and_bounds,
)
from .evolution import AbstractEvolution, Flow
from .util import dim2shape


def structural_identifiability(
    model: Flow, t: float = 0.0, u: Optional[ArrayLike] = None
) -> tuple[np.ndarray, np.ndarray]:
    r"""Find the parameters that are locally structurally identifiable.

    The parameters :math:`p` are treated as constant states and the Jacobians of the
    Lie derivatives :math:`L_f^k h`, :math:`k = 0, …, n_x + n_p - 1`, of the output
    with respect to the state :math:`x` and :math:`p` are stacked into the
    generalized observability-identifiability matrix
    :cite:p:`villaverdeStructuralIdentifiabilityDynamic2016`. A parameter is
    identifiable if no change of it can be compensated by the other parameters and
    the initial state, which is unknown. Floating point makes the rank decision
    unreliable for high orders.

    The input and its derivatives are treated as further states
    :cite:p:`karlssonEfficientMethodStructural2012`. Derivatives of the input above
    those given in `u` are assumed to be zero, i.e. the result holds for an input that
    is polynomial in time. With too few nonzero derivatives, parameters that are
    identifiable with a richer input can seem unidentifiable.

    Args:
        model: Model, whose system is evaluated at its initial state.
        t: Time at which the system is evaluated.
        u: Input and its time derivatives at `t`, with the order of the derivative along
            the first axis. Defaults to zero input.

    Returns:
        A mask of the identifiable parameters and a basis of the null space.

    """
    x0 = jnp.asarray(model.system.initial_state, dtype=float)
    p0, _, unravel = ravel_and_bounds(model)
    if u is None:
        u = jnp.zeros((1, *dim2shape(model.system.n_inputs)))
    u = jnp.asarray(u, dtype=float)
    n_x, n_p, x_shape, u_shape = x0.size, p0.size, x0.shape, u.shape

    # Augmented state z = [x, p, t, u, u', …]
    z0 = jnp.concatenate((x0.ravel(), p0, jnp.array([t]), u.ravel()))

    def split(z):
        x = z[:n_x].reshape(x_shape)
        sys = unravel(z[n_x : n_x + n_p]).system
        u = z[n_x + n_p + 1 :].reshape(u_shape)
        return x, sys, z[n_x + n_p], u

    def f(z):
        x, sys, t, u = split(z)
        dx = sys.vector_field(x, u[0], t)
        du = jnp.concatenate((u[1:], jnp.zeros_like(u[:1])))
        return jnp.concatenate((dx.ravel(), jnp.zeros(n_p), jnp.ones(1), du.ravel()))

    def h(z):
        x, sys, t, u = split(z)
        return sys.output(x, u[0], t)

    # Compiling is faster than running the many small operations eagerly.
    jac = jax.jit(jax.jacfwd(lie_derivatives_jet(f, h, n_x + n_p - 1)))(z0)
    jac_x, jac_p = np.split(
        np.asarray(jac.reshape(-1, z0.size)[:, : n_x + n_p]), [n_x], axis=1
    )
    # Derivative of the initial state with respect to the parameters, if it is free.
    dx0_dp = jax.jacfwd(lambda p: jnp.ravel(unravel(p).system.initial_state))(p0)
    if np.any(dx0_dp):
        jac, n_nuisance = jac_p + jac_x @ np.asarray(dx0_dp), 0
    else:
        jac, n_nuisance = np.hstack((jac_x, jac_p)), n_x
    _, unidentifiable, null = _pinv_and_null_space(jac, n_nuisance)
    return ~unidentifiable, null


def practical_identifiability(
    model: AbstractEvolution, t: ArrayLike, u: Optional[ArrayLike] = None
) -> tuple[np.ndarray, np.ndarray]:
    """Find the parameters that are locally identifiable from an experiment.

    A parameter is identifiable if no change of it can be compensated by the other
    parameters, i.e. if it does not contribute to the null space of the Jacobian of
    the simulated output. Unlike :py:func:`structural_identifiability`, the result
    depends on the input and the time span, and the initial state is known unless it
    is a free parameter. Measurement noise is not taken into account.

    Args:
        model: Model, which is simulated from its initial state.
        t: Times of the experiment.
        u: Optional input signal with time along the first axis.

    Returns:
        A mask of the identifiable parameters and a basis of the null space.

    """
    t = jnp.asarray(t)
    uin: Any = None  # input as passed to _simulate
    if u is not None:
        uin = jnp.asarray(u)
        if isinstance(model, Flow):
            uin = dfx.backward_hermite_coefficients(t, uin)
    params, _, unravel = ravel_and_bounds(model)

    def output(params):
        return _simulate(unravel(params), t, uin)[1]

    # Normalize outputs like fit_least_squares, so that their units don't matter.
    weight = 1 / _nonzero_std(output(params), axis=0)
    residuals = lambda params: (output(params) * weight).reshape(-1)
    jac = eqx.filter_jit(lambda p: _jacfwd(residuals, p))(np.asarray(params))
    _, unidentifiable, null = _pinv_and_null_space(np.asarray(jac))
    return ~unidentifiable, null

"""Functions for estimating parameters of dynamical systems.

Trainable parameters, and their bounds, are declared with
:py:func:`dynax.system.trainable`.

Compiled code is reused by later fits of models of the same type to data of the same
shape. As with any function transformed by :py:func:`jax.jit`, arrays are traced and
all other values in a model are compile-time constants. Functions are compared by
identity, so global variables and other state they read are only read during
compilation. Use fields of the system instead.
"""

from __future__ import annotations  # delayed evaluation of annotations

import warnings
from collections.abc import Sequence
from typing import Any, Callable, cast, Literal, Optional

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import scipy.signal as sig
from jax.flatten_util import ravel_pytree
from scipy.optimize import least_squares, OptimizeResult

# Private scipy API, see the docs of least_squares for the semantics.
from scipy.optimize._lsq.least_squares import construct_loss_function

from .custom_types import Array, ArrayLike
from .evolution import AbstractEvolution, Flow, Map
from .system import _trainable, AbstractSystem, partition
from .util import broadcast_right, dim2shape, mse, nmse, nrmse


def _key_paths(tree: Any, root: str = "tree") -> list[str]:
    """List key_paths to the trainable parameters, including elements of arrays."""
    params, _ = partition(tree)
    params = jtu.tree_map(lambda x: np.asarray(x).tolist(), params)
    flattened, _ = jtu.tree_flatten_with_path(params)
    return [f"{root}{jtu.keystr(kp)}" for kp, _ in flattened]


def _pinv_and_null_space(
    jac: np.ndarray, n_nuisance: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a generalized inverse of `JᵀJ` and the null space of the Jacobian `J`.

    The generalized inverse is the inverse if `J` has full column rank. The parameters
    that contribute to the null space are not identifiable. The first
    `n_nuisance` parameters are unknown, but not of interest: the null space and the
    mask of unidentifiable parameters only cover the others.

    Returns:
        The generalized inverse, a mask of the unidentifiable parameters, and a basis of
        the null space with columns of unit length.

    """
    rsize, xsize = jac.shape
    # Zero rows don't change the result, but give a singular value for every parameter.
    jac = np.pad(jac, ((0, max(xsize - rsize, 0)), (0, 0)))
    # Normalize columns, so that the rank does not depend on the units of the
    # parameters. The threshold for the rank is the same as in scipy's curve_fit.
    scale = np.linalg.norm(jac, axis=0)
    scale = np.where(scale > 0, scale, 1)
    _, sv, vt = np.linalg.svd(jac / scale, full_matrices=False)
    in_null = sv <= np.finfo(float).eps * max(rsize, xsize) * sv[0]
    basis = vt[~in_null].T / sv[~in_null]
    pinv = (basis @ basis.T) / np.outer(scale, scale)

    # Project the null space onto the parameters of interest. The tolerance ignores
    # round-off errors in the singular vectors.
    tol = 1e-6
    u, s, _ = np.linalg.svd(vt[in_null, n_nuisance:].T, full_matrices=False)
    null = u[:, s > tol]
    unidentifiable = np.any(np.abs(null) > tol, axis=1)
    null[~unidentifiable] = 0
    null = null / scale[n_nuisance:, None]
    null = null / np.linalg.norm(null, axis=0)
    return pinv, unidentifiable, null


def _compute_covariance(
    jac,
    cost,
    absolute_sigma: bool,
    prior_sqrt_precision: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute covariance matrix from least-squares result.

    The rows and columns of parameters that are not identifiable are infinite. With a
    prior, `prior_sqrt_precision` is a matrix `R` with `R^T R = Σₚ⁻¹`. It may be
    singular.
    """
    rsize, xsize = jac.shape
    jac = np.asarray(jac)
    if prior_sqrt_precision is not None:
        # pcov = inv(J^T J + Σₚ⁻¹) = inv(J'^T J') with J' = [J; R]
        jac = np.concatenate((jac, prior_sqrt_precision))

    s_sq = 1.0
    has_dof = True
    if not absolute_sigma:
        has_dof = rsize > xsize
        if has_dof:
            s_sq = 2 * cost / (rsize - xsize)  # cost is half the sum of squares

    if not has_dof or not np.isfinite(jac).all():
        warnings.warn(
            "Covariance of the parameters could not be estimated", stacklevel=2
        )
        return np.full((xsize, xsize), np.inf)

    pinv, unidentifiable, _ = _pinv_and_null_space(jac)
    pcov = s_sq * pinv
    if unidentifiable.any():
        pcov[unidentifiable, :] = np.inf
        pcov[:, unidentifiable] = np.inf
        warnings.warn(
            "Covariance could not be estimated for the unidentifiable parameters with "
            f"indices {np.flatnonzero(unidentifiable).tolist()}",
            stacklevel=2,
        )

    return pcov


def _jacfwd(fun: Callable[[Array], Array], x: Array) -> Array:
    """Forward-mode Jacobian, with the columns computed in parallel on all devices.

    `x` must not be committed to a single device, as `least_squares` ensures by passing
    NumPy arrays.
    """
    mesh = jax.sharding.Mesh(np.array(jax.local_devices()), ("columns",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("columns"))
    basis = jax.lax.with_sharding_constraint(jnp.eye(x.size, dtype=x.dtype), sharding)
    return jax.vmap(lambda v: jax.jvp(fun, (x,), (v,))[1], out_axes=1)(basis)


def _scaled_residuals(
    x: Array,
    fun: Callable[[Array], Array],
    reg_term: Optional[Callable[[Array], Array]],
    norm: ArrayLike,
    scaling: ArrayLike,
) -> Array:
    """Compute regularized and scaled residuals for scaled parameters `x`."""
    params = x * norm
    res = fun(params)
    if reg_term is not None:
        res = jnp.concatenate((res, reg_term(params)))
    return res * scaling


def _scaled_jacobian(x: Array, *args: Any) -> Array:
    return _jacfwd(lambda x: _scaled_residuals(x, *args), x)


# `jax.jit` caches by the identity of the function. All fits share these, so that only
# the first of several similar fits needs to compile.
_scaled_residuals_jit = eqx.filter_jit(_scaled_residuals)
_scaled_jacobian_jit = eqx.filter_jit(_scaled_jacobian)


def _least_squares(
    fun_: Callable[[Array], Array],
    init_params: Array,
    bounds: tuple[np.ndarray, np.ndarray],
    reg_term: Optional[Callable[[Array], Array]] = None,
    x_scale: bool = True,
    verbose_mse: bool = True,
    **kwargs: Any,
) -> OptimizeResult:
    """Least-squares with jit, autodiff, parameter scaling and regularization.

    To reuse compiled code between calls, `fun_` and `reg_term` must be an
    :py:class:`equinox.Partial` of a module-level function, with the model and the data
    as arguments.
    """

    if np.size(init_params) == 0:
        raise ValueError(
            "The model has no trainable parameters. Declare them with dynax.trainable: "
            "arrays in other fields are fixed."
        )

    loss, f_scale = kwargs.get("loss", "linear"), kwargs.get("f_scale", 1.0)

    mse_scaling = 1.0
    if verbose_mse:
        # Scale cost to mean-squared error
        size = eqx.filter_eval_shape(
            _scaled_residuals, init_params, fun_, reg_term, 1.0, 1.0
        ).size
        mse_scaling = np.sqrt(2 / size)
        # Robust loss functions depend on the size of the residuals relative to f_scale
        kwargs["f_scale"] = kwargs.get("f_scale", 1.0) * mse_scaling

    norm = np.ones(np.shape(init_params))
    if x_scale:
        # Scale parameters and bounds by initial values
        norm = np.where(np.asarray(init_params) != 0, np.abs(init_params), 1)
        init_params = init_params / norm
        bounds = (bounds[0] / norm, bounds[1] / norm)

    args = (fun_, reg_term, norm, np.asarray(mse_scaling))
    # Put the data on the device once, not in every evaluation. Going through NumPy
    # uncommits arrays from their device, see `_jacfwd`.
    is_numeric = lambda x: (
        eqx.is_array(x) and not jnp.issubdtype(x.dtype, jax.dtypes.prng_key)
    )
    args = jtu.tree_map(
        lambda x: jnp.asarray(np.asarray(x)) if is_numeric(x) else x, args
    )
    # The Jacobian is much more expensive than the residuals and only needed for
    # accepted steps, so don't compute it together with the residuals.
    fun = lambda x: _scaled_residuals_jit(x, *args)
    jac = lambda x: _scaled_jacobian_jit(x, *args)
    try:
        res = least_squares(
            fun,
            init_params,
            bounds=bounds,
            jac=jac,  # type: ignore[arg-type]
            x_scale="jac",
            **kwargs,
        )
    except ValueError as e:
        if "initial point" not in str(e):
            raise
        raise ValueError(
            "Residuals are not finite for the initial parameters. Check the data and "
            "weights for non-finite values and zeros. Otherwise, the model may diverge "
            "or the solver may fail, e.g. by reaching max_steps or because observer "
            "gains are too large for the step size."
        ) from e

    if x_scale:
        # Unscale parameters and Jacobian
        res.x = res.x * norm
        res.jac = res.jac / norm

    if verbose_mse:
        # Rescale to Least Squares cost
        res.fun = res.fun / mse_scaling
        res.jac = res.jac / mse_scaling
        res.cost = res.cost / mse_scaling**2

    if reg_term is not None:
        # Remove regularization from residuals and Jacobian and cost
        res.fun = res.fun[: -len(init_params)]
        res.jac = res.jac[: -len(init_params)]
        loss_function = construct_loss_function(res.fun.size, loss, f_scale)
        if loss_function is None:
            res.cost = np.sum(res.fun**2) / 2
        else:
            res.cost = loss_function(res.fun, cost_only=True)

    return res


def _simulate(
    model: AbstractEvolution,
    t: Array,
    u: Optional[Array],
    initial_state: Optional[Array] = None,
    throw: bool = True,
) -> tuple[Array, Array]:
    """Simulate model. For a `Flow`, `u` holds the spline coefficients of the input."""
    if isinstance(model, Flow):
        ucoeffs = cast(Any, u)
        # The fits differentiate the solution in forward mode.
        return model(
            t,
            ucoeffs=ucoeffs,
            initial_state=initial_state,
            throw=throw,
            adjoint=dfx.ForwardMode(),
        )
    return model(t, u, initial_state)


def _check_output_shape(y: Array, pred_y: Array) -> None:
    """Raise if shapes differ, as residuals would otherwise broadcast silently."""
    if y.shape != pred_y.shape:
        raise ValueError(
            f"y has shape {y.shape}, but the model output has shape {pred_y.shape}."
        )


def _with_params(model: Any, params_flat: Array) -> Any:
    """Return `model` with its trainable parameters replaced by `params_flat`."""
    params, rest = partition(model)
    return eqx.combine(ravel_pytree(params)[1](params_flat), rest)


def ravel_and_bounds(pytree):
    """Flatten the trainable parameters of a model into a vector.

    See :py:func:`dynax.system.trainable` and :py:func:`dynax.system.partition` for
    which parameters are trainable.

    Returns:
        The vector of free parameters, their lower and upper bounds, and a function
        that maps such a vector back to a model.

    """
    params_flat, _ = ravel_pytree(partition(pytree)[0])
    lower, upper = [], []
    for x, declaration in zip(jtu.tree_leaves(pytree), _trainable(pytree), strict=True):
        if declaration is not None:
            lb, ub = declaration.get("bounds", (-np.inf, np.inf))
            lower += [lb] * x.size
            upper += [ub] * x.size
    bounds = (np.array(lower), np.array(upper))

    def unravel(params_flat: np.ndarray):
        return _with_params(pytree, jnp.asarray(params_flat))

    return params_flat, bounds, unravel


class _ObservedSystem(AbstractSystem):
    """System with a Luenberger observer.

    In continuous time, `x' = f(x, u, t) + L (y - h(x, u, t))`. In discrete time, the
    state is corrected before each step, `x[k+1] = f(x[k] + L e[k], u[k], t[k])` with
    `e[k] = y[k] - h(x[k], u[k], t[k])`. Either way, the output `h(x, u, t)` of a state
    never depends on the measurement at the same time.

    The input is the concatenation of the flattened inputs `u` and measured outputs `y`.
    """

    system: AbstractSystem
    gain: np.ndarray
    discrete: bool = eqx.field(static=True, default=False)

    # Delegate, so that the trainable parameters are exactly those of `system`.
    @property
    def initial_state(self):
        return self.system.initial_state

    @property
    def n_inputs(self):
        return self._size_u + self.gain.shape[1]

    @property
    def _size_u(self) -> int:
        return int(np.prod(dim2shape(self.system.n_inputs)))

    def _split(self, uy: Array) -> tuple[Array, Array]:
        u, y = uy[: self._size_u], uy[self._size_u :]
        return u.reshape(dim2shape(self.system.n_inputs)), y

    def vector_field(self, x, u=None, t=None):
        assert u is not None
        u, y = self._split(u)
        error = y - self.system.output(x, u, t).reshape(-1)
        correction = (self.gain @ error).reshape(jnp.shape(x))
        if self.discrete:
            return self.system.vector_field(x + correction, u, t)
        return self.system.vector_field(x, u, t) + correction

    def output(self, x, u=None, t=None):
        assert u is not None
        u, _ = self._split(u)
        return self.system.output(x, u, t)


def _observer_gain(system: AbstractSystem, gain: ArrayLike, t0: Array) -> np.ndarray:
    """Return observer gain as a matrix of shape (n_states, n_outputs)."""
    x0 = jnp.asarray(system.initial_state, dtype=float)
    u0 = jnp.zeros(dim2shape(system.n_inputs))
    C = np.asarray(jax.jacfwd(system.output)(x0, u0, t0)).reshape(-1, x0.size)
    gain = np.asarray(gain, dtype=float)
    if gain.ndim == 0:
        # Correct all outputs by the same amount, whatever their units.
        scale = np.linalg.norm(C, axis=1, keepdims=True)
        scale = np.where(scale > 0, scale, 1)
        return gain * np.linalg.pinv(C / scale, rcond=1e-10) / scale.T
    if gain.shape != C.T.shape:
        raise ValueError(
            f"Observer gains must be scalars or have shape {C.T.shape}, but got shape "
            f"{gain.shape}."
        )
    return gain


def _output_residuals(
    model: AbstractEvolution,
    t: Array,
    y: Array,
    u: Any,
    weight: Array,
    batched: bool,
    throw: bool,
    params_flat: Array,
) -> Array:
    """Compute the weighted output error of `model` with parameters `params_flat`."""
    model = _with_params(model, params_flat)
    simulate = lambda t, u: _simulate(model, t, u, throw=throw)
    if batched:
        # this can use pmap, if batch size is smaller than CPU cores
        simulate = jax.vmap(simulate)
    _, pred_y = simulate(t, u)
    _check_output_shape(y, pred_y)
    res = (y - pred_y) * weight
    return res.reshape(-1)


def _l2_penalty(weight: Array, bias: Array, params: Array) -> Array:
    return weight * (params - bias)


def fit_least_squares(
    model: AbstractEvolution,
    t: ArrayLike,
    y: ArrayLike,
    u: Optional[ArrayLike] = None,
    batched: bool = False,
    sigma: Optional[ArrayLike] = None,
    absolute_sigma: bool = False,
    reg_val: float = 0,
    reg_bias: Optional[Literal["initial"]] = None,
    verbose_mse: bool = True,
    observer_gains: Sequence[ArrayLike] = (),
    **kwargs,
) -> OptimizeResult:
    """Fit evolution model with regularized, box-constrained nonlinear least-squares.

    For an example, see :ref:`example-fit-ode`.

    If the fit gets stuck in local minima, e.g. because the system oscillates or is
    unstable, try `observer_gains`, see :ref:`example-fit-observer`, or
    :py:func:`fit_multiple_shooting`.

    The columns of the Jacobian are computed in parallel on all JAX devices. On CPU,
    JAX uses a single device by default; to use e.g. 4 cores, set the environment
    variable `XLA_FLAGS=--xla_force_host_platform_device_count=4` before JAX starts.

    Args:
        model: A concrete evolution object.
        t: Times signal.
        y: Output signal with time dimension along the first axis.
        u: Optional input signal with time along the first axis.
        batched: Whether `t`, `y`, and `u` have an additional first axis of equal
            length holding several trajectories. The loss is then computed over all
            trajectories.
        sigma: The measurement standard deviation which is broadcasted
            against `y`. If `None`, it is assumed that the outputs have equal
            signal-to-noise ratios. Constant outputs are not normalized.
        absolute_sigma: Whether `sigma` is used in an absolute sense and the estimated
            parameter covariance reflects these absolute values. Otherwise, only
            the relative magnitudes of the sigma values matter. See also
            :func:`scipy.optimize.curve_fit`.
        reg_val: Weight of the :math:`L_2` regularization.
        reg_bias: Substractive bias term in the :math:`L_2` regularization. If
            `initial`, uses the initial parameters.
        verbose_mse: Whether the cost is scaled to the mean-squared error during logging
            with `verbose=2`.
        observer_gains: Improve the initial parameters by first fitting the model
            with an observer, once for each of the given gains :math:`L`. For a
            :py:class:`~dynax.Flow`, the vector field becomes
            :math:`f(x, u, t) + L (y - h(x, u, t))`. For a :py:class:`~dynax.Map`, the
            state is corrected before each step, :math:`x_{k+1} = f(x_k + L e_k, u_k,
            t_k)` with :math:`e_k = y_k - h(x_k, u_k, t_k)`. The observer keeps the
            simulation close to the measured outputs, which removes many local minima.
            Use one or a few decreasing gains. The last fit is always without an
            observer, so the result is a minimum of the same cost as otherwise. A gain
            is either a matrix of shape `(n_states, n_outputs)` or a scalar. For a
            `Flow`, a scalar is the rate in units of one over time with which errors of
            the outputs decay. It should be large compared to the rates at which the
            simulation diverges from the data, but small compared to the sampling
            rate. For a `Map`, a scalar is the fraction of the errors of the outputs
            that is corrected in each step, between 0 and 1. Scalars need outputs that
            depend on the states to first order at the initial state.
            This is the prediction error method (L. Ljung, System Identification,
            2nd ed., 1999), also known as synchronization-based parameter estimation
            (U. Parlitz, L. Junge and L. Kocarev, Phys. Rev. E 54, 6253, 1996).
        kwargs: Optional parameters for :py:func:`scipy.optimize.least_squares`. Also
            used for the fits with an observer.

    Returns:
        A Result object with the following additional attributes.

        - `result`: Fitted model.
        - `pcov`: Covariance matrix of the predicted parameters.
          Infinite for parameters that are not identifiable from the data.
        - `y_pred`: Predicted outputs.
        - `key_paths`: Paths to free parameters of the model, see
          :py:func:`jax.tree_util.tree_flatten_with_path`.
        - `mse`: Mean-squared error of each output.
        - `nmse`: Normalized mean-squared error of each output.
        - `nrmse`: Normalized root mean-squared error of each output.

        If `batched`, the errors are computed over all trajectories.

    """
    t = jnp.asarray(t)
    y = jnp.asarray(y)

    if batched:
        # First axis holds experiments, second axis holds time.
        std_y = _nonzero_std(y, axis=1, keepdims=True)
        calc_coeffs = jax.vmap(dfx.backward_hermite_coefficients)
    else:
        # First axis holds time.
        std_y = _nonzero_std(y, axis=0, keepdims=True)
        calc_coeffs = dfx.backward_hermite_coefficients

    if sigma is None:
        weight = 1 / std_y
    else:
        sigma = np.asarray(sigma)
        weight = 1 / sigma

    uin = None  # input as passed to _simulate
    if u is not None:
        uin = jnp.asarray(u)
        if isinstance(model, Flow):
            uin = calc_coeffs(t, uin)

    init_params, bounds, unravel = ravel_and_bounds(model)

    param_bias: ArrayLike = 0
    if reg_bias == "initial":
        param_bias = init_params

    is_regularized = np.any(reg_val != 0)
    if is_regularized:
        prior_sqrt_precision = np.diag(np.abs(reg_val) * np.ones(len(init_params)))
        reg_term = eqx.Partial(
            _l2_penalty, jnp.asarray(reg_val), jnp.asarray(param_bias)
        )
    else:
        prior_sqrt_precision = None
        reg_term = None

    # If the solver fails, e.g. by reaching `max_steps`, the solution is not finite and
    # the optimizer retries with a smaller step. MINPACK can't do that.
    throw = kwargs.get("method") == "lm"

    def fit(model, uin, init_params):
        residuals = eqx.Partial(
            _output_residuals, model, t, y, uin, jnp.asarray(weight), batched, throw
        )
        return _least_squares(
            residuals,
            init_params,
            bounds,
            reg_term=reg_term,
            verbose_mse=verbose_mse,
            **kwargs,
        )

    if len(observer_gains) > 0:
        if not isinstance(model, (Flow, Map)):
            raise ValueError("observer_gains requires a model of type Flow or Map.")
        # The observer needs the measured outputs as additional inputs.
        time_shape = t.shape
        uy = y.reshape(time_shape + (-1,))
        if u is not None:
            uy = jnp.concatenate((jnp.asarray(u).reshape(time_shape + (-1,)), uy), -1)
        uyin = calc_coeffs(t, uy) if isinstance(model, Flow) else uy
        for gain in observer_gains:
            system = unravel(np.asarray(init_params)).system
            gain = _observer_gain(system, gain, t.reshape(-1)[0])
            observer = eqx.tree_at(
                lambda m: m.system,
                model,
                _ObservedSystem(  # type: ignore[call-arg]
                    system, gain, discrete=isinstance(model, Map)
                ),
            )
            # Round-off in the scaling of the parameters can violate the bounds.
            init_params = np.clip(fit(observer, uyin, init_params).x, *bounds)

    res = fit(model, uin, init_params)

    res.result = unravel(res.x)
    res.pcov = _compute_covariance(
        res.jac, res.cost, absolute_sigma, prior_sqrt_precision
    )
    res.y_pred = y - res.fun.reshape(y.shape) / weight
    res.key_paths = _key_paths(model, root=model.__class__.__name__)
    axis = (0, 1) if batched else 0
    res.mse = np.atleast_1d(mse(y, res.y_pred, axis))
    res.nmse = np.atleast_1d(nmse(y, res.y_pred, axis))
    res.nrmse = np.atleast_1d(nrmse(y, res.y_pred, axis))

    return res


def _nonzero_std(x: ArrayLike, **kwargs: Any) -> np.ndarray:
    """Compute standard deviation, but return 1 for signals constant up to round-off."""
    arr = np.asarray(x)
    dtype = arr.dtype if np.issubdtype(arr.dtype, np.inexact) else np.float64
    eps = 10 * np.finfo(dtype).eps * np.max(np.abs(arr), **kwargs)
    # Shifting makes constant signals exactly zero, as the sums in std accumulate
    # round-off errors that grow with the length of the signal.
    std = np.std(arr - np.min(arr, axis=kwargs.get("axis"), keepdims=True), **kwargs)
    return np.where(std > eps, std, 1.0)


def _moving_window(a: Array, size: int, stride: int) -> Array:
    start_idx = jnp.arange(0, len(a) - size + 1, stride)[:, None]
    inner_idx = jnp.arange(size)[None, :]
    return a[start_idx + inner_idx]


def _simulate_segments(
    model: AbstractEvolution, ts: Array, us: Any, x0s: Array, throw: bool
) -> tuple[Array, Array]:
    """Simulate shooting segments from their initial states."""
    return jax.vmap(lambda t, u, x0: _simulate(model, t, u, x0, throw=throw))(
        ts, us, x0s
    )


_simulate_segments_jit = eqx.filter_jit(_simulate_segments)


def _shooting_residuals(
    model: AbstractEvolution,
    ts: Array,
    ys: Array,
    us: Any,
    x0s: Array,
    std_y: Array,
    std_x: Array,
    continuity_penalty: ArrayLike,
    throw: bool,
    params: Array,
) -> Array:
    """Compute normalized output errors and discontinuities of the states.

    `params` holds the initial states of the segments but the first, and the trainable
    parameters of `model`. The values of `x0s` are not used.
    """
    model_params = ravel_pytree(partition(model)[0])[0]
    x0s, model_params = ravel_pytree((x0s, model_params))[1](params)
    model = _with_params(model, model_params)
    x0s = jnp.concatenate((model.system.initial_state[None], x0s), axis=0)
    xs_pred, ys_pred = _simulate_segments(model, ts, us, x0s, throw)
    # output residual
    _check_output_shape(ys, ys_pred)
    res_y = ((ys - ys_pred) / std_y).reshape(-1)
    res_y = res_y * np.sqrt(2 / res_y.size)
    # continuity residual
    res_x0 = ((x0s[1:] - xs_pred[:-1, -1]) / std_x).reshape(-1)
    res_x0 = res_x0 * np.sqrt(2 / max(res_x0.size, 1))
    return jnp.concatenate((res_y, continuity_penalty * res_x0))


def fit_multiple_shooting(
    model: AbstractEvolution,
    t: ArrayLike,
    y: ArrayLike,
    u: Optional[ArrayLike] = None,
    num_shots: int = 1,
    continuity_penalty: float = 0.1,
    state_scale: Optional[ArrayLike] = None,
    x0s: Optional[ArrayLike] = None,
    **kwargs,
) -> OptimizeResult:
    """Fit evolution model with multiple shooting.

    Multiple shooting subdivides the training problem into shooting segments and fits
    the initial states of the segments and the model parameters by minimizing the
    output error and a continuity loss of the states along the segment boundaries.

    For an example, see :ref:`example-fit-multiple-shooting`.

    Args:
        model: Concrete evolution object.
        t: Time signal.
        y: Outputs with time dimension along the first axis.
        u: Optional inputs with time along the first axis.
        num_shots: Number of shooting segments the training problem is divided into.
            Neighboring segments share one sample. If the length of the signals minus
            one is not divisible by `num_shots`, the last few samples are ignored.
        continuity_penalty: Weights the penalty for discontinuities of the solution
            along shooting segment boundaries.
        state_scale: Scale of the states by which discontinuities are divided.
            Defaults to the standard deviation of the states of the segments simulated
            with the initial model. Set it if the initial model is unstable, as the
            continuity penalty is effectively disabled for huge scales.
        x0s: Initial guess for the initial states of all segments but the first, with
            shape `(num_shots - 1,) + initial_state.shape`. Defaults to zeros. To
            continue from a previous result `res`, pass `res.x0s[1:]`.
        kwargs: Optional parameters for :py:func:`scipy.optimize.least_squares`. For
            robust loss functions, `f_scale` refers to the normalized outputs. The
            threshold for discontinuities is `f_scale * sqrt(m / n) /
            continuity_penalty` in units of `state_scale`, where `m` and `n` are the
            numbers of discontinuities and outputs.

    Returns:
        Result object with the following attributes

        - `cost`: The mean-squared error of the normalized outputs plus the squared
          `continuity_penalty` times the mean-squared normalized discontinuities.
        - `result`: The fitted model.
        - `x0s`: The initial states of the shooting segments.
        - `ts`: The times of the segments.
        - `ts0`: The times of the segments relative to the start of each segment.
        - `us`: The inputs of the segments. Only returned if `u` is not `None`.

    """
    t = jnp.asarray(t)
    y = jnp.asarray(y)

    if u is None:
        msg = (
            f"t, y must have same number of samples, but have shapes "
            f"{t.shape}, {y.shape}"
        )
        assert t.shape[0] == y.shape[0], msg
    else:
        u = jnp.asarray(u)
        msg = (
            f"t, y, u must have same number of samples, but have shapes "
            f"{t.shape}, {y.shape} and {u.shape}"
        )
        assert t.shape[0] == y.shape[0] == u.shape[0], msg

    # Compute number of samples per segment. Neighboring segments share one sample.
    # Remove samples at end that don't fill a segment.
    num_samples = len(t)
    if not 1 <= num_shots < num_samples:
        raise ValueError(
            f"num_shots must be between 1 and {num_samples - 1}, but is {num_shots}."
        )
    num_samples_per_segment = int(np.floor((num_samples + (num_shots - 1)) / num_shots))
    leftover_samples = num_samples - ((num_samples_per_segment - 1) * num_shots + 1)
    if leftover_samples:
        print("Warning: removing last ", leftover_samples, "samples.")
    num_samples -= leftover_samples
    t = t[:num_samples]
    y = y[:num_samples]

    # TODO: use numpy for everything that is not jitted
    # Divide signals into segments.
    ts = _moving_window(t, num_samples_per_segment, num_samples_per_segment - 1)
    ys = _moving_window(y, num_samples_per_segment, num_samples_per_segment - 1)
    # By default, don't start from states simulated with the initial model: without
    # discontinuities the optimizer tends to end up in the same local minima as single
    # shooting.
    x0s_shape = (num_shots - 1,) + np.shape(model.system.initial_state)
    if x0s is None:
        x0s = np.zeros(x0s_shape)
    else:
        x0s = np.asarray(x0s, dtype=float)
        if x0s.shape != x0s_shape:
            raise ValueError(
                f"x0s must have shape {x0s_shape}, but has shape {x0s.shape}."
            )

    us: Array | None = None
    uin: Array | None = None  # input as passed to _simulate
    if u is not None:
        us = u[:num_samples]
        us = _moving_window(us, num_samples_per_segment, num_samples_per_segment - 1)
        uin = us
        if isinstance(model, Flow):
            coeffs = lambda t, u: jnp.stack(dfx.backward_hermite_coefficients(t, u))
            uin = jax.vmap(coeffs)(ts, us)

    # Times relative to the start of each segment. Only returned for convenience, the
    # segments are simulated at their true times as the system may be time-varying.
    ts0 = ts - ts[:, :1]

    # Prepare optimization.
    model_params, param_bounds, unravel_model = ravel_and_bounds(model)
    init_params, unravel_params = ravel_pytree((x0s, model_params))

    state_bounds = (
        np.full(x0s.size, -np.inf),
        np.full(x0s.size, np.inf),
    )
    bounds = (
        np.concatenate((state_bounds[0], param_bounds[0])),
        np.concatenate((state_bounds[1], param_bounds[1])),
    )
    std_y = _nonzero_std(y, axis=0)

    # Scale the continuity loss by the spread of the states of the initial model. This
    # must not depend on the parameters, else inflating the states reduces the loss.
    if state_scale is None:
        x0s_all = jnp.concatenate(
            (jnp.asarray(model.system.initial_state)[None], jnp.asarray(x0s))
        )
        xs_init, _ = _simulate_segments_jit(model, ts, uin, x0s_all, False)
        std_x = _nonzero_std(xs_init, axis=(0, 1))
    else:
        state_shape = np.shape(model.system.initial_state)
        std_x = np.broadcast_to(np.asarray(state_scale, dtype=float), state_shape)
        if not np.all(np.isfinite(std_x) & (std_x > 0)):
            raise ValueError(f"state_scale must be positive and finite: {state_scale}")

    # See `fit_least_squares`.
    throw = kwargs.get("method") == "lm"

    residuals = eqx.Partial(
        _shooting_residuals,
        model,
        ts,
        ys,
        uin,
        jnp.asarray(x0s),
        jnp.asarray(std_y),
        jnp.asarray(std_x),
        jnp.asarray(continuity_penalty),
        throw,
    )

    kwargs.pop("verbose_mse", None)  # the residuals are already mean-squared errors
    # Let f_scale of robust loss functions refer to the normalized outputs.
    kwargs["f_scale"] = kwargs.get("f_scale", 1.0) * np.sqrt(2 / ys.size)
    kwargs.setdefault("x_scale", False)
    res = _least_squares(residuals, init_params, bounds, verbose_mse=False, **kwargs)

    fitted_x0s, model_params = unravel_params(res.x)
    res.result = unravel_model(model_params)
    res.x0s = jnp.concatenate(
        (res.result.system.initial_state[None], fitted_x0s), axis=0
    )
    res.ts = np.asarray(ts)
    res.ts0 = np.asarray(ts0)

    if u is not None:
        res.us = np.asarray(us)

    return res


def transfer_function(
    sys: AbstractSystem, to_states: bool = False, **kwargs
) -> Callable[[ArrayLike], Array]:
    """Compute transfer-function :math:`H(s)` of the linearized system.

    Args:
        sys: Concrete dynamical system.
        to_states: Whether to return the transfer-function between input and states.
            Otherwise compute it between input and output.
        kwargs: Optional arguments for :any:`AbstractSystem.linearize`.

    Returns:
        A function that computes the transfer-function at a given complex frequency.

    """
    linsys = sys.linearize(**kwargs)
    A, B, C, D = linsys.A, linsys.B, linsys.C, linsys.D

    def H(s: ArrayLike) -> Array:
        """Transfer-function at s."""
        assert linsys.initial_state is not None
        identity = np.eye(linsys.initial_state.size)
        phi_B = jnp.linalg.solve(s * identity - A, B)
        if to_states:
            return phi_B
        res = C.dot(phi_B) + D
        return res

    return H


def estimate_spectra(
    u: ArrayLike,
    y: ArrayLike,
    sr: float,
    with_dc: bool = False,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate cross- and autospectral densities using Welch's method.

    Args:
        u: Input signal with time along the first axis.
        y: Output signal with time along the first axis.
        sr: Sampling rate.
        with_dc: Whether or not to include zero frequency term.
        kwargs: Passed to `scipy.signal.csd`.

    Returns:
        Tuple `(f, S_yu, S_uu)` of frequencies, cross- and autospectral densities. If
        `u` has a second axis of size `n_inputs`, `S_uu` is the spectral density matrix
        with shape `(len(f), n_inputs, n_inputs)`.

    """
    u_ = np.asarray(u)
    y_ = np.asarray(y)
    u_shape = u_.shape
    y_shape = y_.shape

    # Prep for correct broadcasting in sig.csd
    if u_.ndim == 1:
        u_ = u_[:, None]
    if y_.ndim == 1:
        y_ = y_[:, None]
    f, Syu = sig.csd(u_[:, None, :], y_[:, :, None], fs=sr, **kwargs, axis=0)
    if len(u_shape) == 1:
        _, Suu = sig.welch(u, fs=sr, **kwargs, axis=0)
    else:
        # Inputs can be correlated, so we need the full spectral density matrix.
        _, Suu = sig.csd(u_[:, None, :], u_[:, :, None], fs=sr, **kwargs, axis=0)
    Syu = cast(np.ndarray, Syu)
    Suu = cast(np.ndarray, Suu)

    # Reshape back with dimensions of arguments
    Syu = Syu.reshape((Syu.shape[0],) + y_shape[1:] + u_shape[1:])

    if not with_dc:
        # remove dc term
        f = f[1:]
        Syu = Syu[1:]
        Suu = Suu[1:]

    return f, Syu, Suu


def _csd_residuals(
    sys: AbstractSystem,
    s: Array,
    Syu: Array,
    Suu: Array,
    weight: Array,
    linearize_kwargs: dict,
    params: Array,
) -> Array:
    """Compute the weighted error of the CSD of `sys` with parameters `params`."""
    H = transfer_function(_with_params(sys, params), **linearize_kwargs)
    Gyu_pred = jax.vmap(H)(s)
    if Suu.ndim == 1:
        Syu_pred = Gyu_pred * broadcast_right(Suu, Gyu_pred)
    else:
        Syu_pred = jnp.einsum("f...i,fij->f...j", Gyu_pred, Suu)
    r = (Syu - Syu_pred) * weight
    r = jnp.concatenate((jnp.real(r), jnp.imag(r)))
    return r.reshape(-1)


def fit_csd_matching(
    sys: AbstractSystem,
    f: ArrayLike,
    Syu: ArrayLike,
    Suu: ArrayLike,
    reg: float = 0,
    x_scale: bool = True,
    verbose_mse: bool = True,
    absolute_sigma: bool = False,
    linearize_kwargs: dict | None = None,
    **kwargs,
) -> OptimizeResult:
    """Estimate parameters of linearized system by matching cross-spectral densities.

    Args:
        sys: Concrete dynamical system.
        f: Frequencies.
        Syu: Cross-spectral density.
        Suu: Auto-spectral density. For systems with several inputs, the spectral
            density matrix of shape `(len(f), n_inputs, n_inputs)`, or just its diagonal
            of shape `(len(f), n_inputs)` if the inputs are uncorrelated.
        reg: Weight of the :math:`L_2` regularization.
        x_scale: Whether parameters are scaled by the initial values.
        verbose_mse: Whether the cost is scaled to the mean-squared error during logging
            with `verbose=2`.
        absolute_sigma: Whether `sigma` is used in an absolute sense and the estimated
            parameter covariance reflects these absolute values. Otherwise, only
            the relative magnitudes of the sigma values matter. See also
            :func:`scipy.optimize.curve_fit`.
        linearize_kwargs: Arguments passed to
            :py:meth:`~dynax.system.AbstractSystem.linearize`.
        kwargs: Optional parameters for `scipy.optimize.least_squares`.

    Returns:
        Result object with these additional attributes.

        - `result`: Fitted model.
        - `pcov`: Estimated covariance of the parameters. Infinite for
          parameters that are not identifiable from the data.
        - `key_paths`: Paths to free parameters of the model, see
          :py:func:`jax.tree_util.tree_flatten_with_path`.
        - `mse`: Mean-squared error.
        - `nmse`: Normalized mean-squared error.
        - `nrmse`: Normalized root mean-squared error.

    """
    if linearize_kwargs is None:
        linearize_kwargs = {}

    f = np.asarray(f)
    Syu = np.asarray(Syu)
    Suu = np.asarray(Suu)

    if Suu.ndim == 2:
        Suu = Suu[:, :, None] * np.eye(Suu.shape[1])

    s = 2 * np.pi * f * 1j
    weight = 1 / _nonzero_std(Syu, axis=0)
    init_params, bounds, unravel = ravel_and_bounds(sys)

    is_regularized = np.any(reg != 0)
    if is_regularized:
        prior_sqrt_precision = np.diag(np.abs(reg) * np.ones(len(init_params)))
        reg_term = eqx.Partial(_l2_penalty, jnp.asarray(reg), jnp.zeros(()))
    else:
        prior_sqrt_precision = None
        reg_term = None

    residuals = eqx.Partial(_csd_residuals, sys, s, Syu, Suu, weight, linearize_kwargs)

    res = _least_squares(
        residuals,
        init_params,
        bounds,
        reg_term=reg_term,
        x_scale=x_scale,
        verbose_mse=verbose_mse,
        **kwargs,
    )

    Syu_pred_real, Syu_pred_imag = res.fun[: Syu.size], res.fun[Syu.size :]
    Syu_pred = Syu - (Syu_pred_real + 1j * Syu_pred_imag).reshape(Syu.shape) / weight

    res.result = unravel(res.x)
    res.pcov = _compute_covariance(
        res.jac, res.cost, absolute_sigma, prior_sqrt_precision
    )
    res.key_paths = _key_paths(sys, root=sys.__class__.__name__)
    res.mse = np.atleast_1d(mse(Syu, Syu_pred))
    res.nmse = np.atleast_1d(nmse(Syu, Syu_pred))
    res.nrmse = np.atleast_1d(nrmse(Syu, Syu_pred))

    return res

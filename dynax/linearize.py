"""Functions related to input-output linearization of nonlinear systems."""

from collections.abc import Callable
from functools import partial
from typing import Literal, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from .custom_types import Array, ArrayLike, FloatScalarLike
from .derivative import lie_derivative
from .system import (
    _CoupledSystemMixin,
    AbstractControlAffine,
    AbstractSystem,
    DynamicStateFeedbackSystem,
    LinearSystem,
    static_field,
)
from .util import dim2shape


def _channels(sys: AbstractSystem, output: Optional[int]) -> list:
    # Indices of the scalar output channels; `()` indexes a scalar output.
    if output is not None:
        return [output]
    if sys.n_outputs == "scalar":
        return [()]
    return list(range(sys.n_outputs))


def _channel(fn: Callable[[Array], Array], idx) -> Callable[[Array], Array]:
    return lambda x: jnp.asarray(fn(x))[idx]


def _LgLfh(
    sys: AbstractControlAffine, h: Callable[[Array], Array], n: int
) -> Callable[[Array], Array]:
    # Row L_g L_f^{n-1} h of the decoupling matrix (a scalar for a scalar input): the
    # derivatives of L_f^{n-1} h along the columns of g, in forward mode. For several
    # inputs, the columns are pushed through in parallel and share the evaluation at x.
    Lfh = lie_derivative(sys.f, h, n - 1)

    def row(x: Array) -> Array:
        g = sys.g(x)
        if g.ndim == 1:
            return jax.jvp(Lfh, (x,), (g,))[1]
        return jax.vmap(lambda gj: jax.jvp(Lfh, (x,), (gj,))[1])(g.T)

    return row


def relative_degree(
    sys: AbstractControlAffine, xs: ArrayLike, output: Optional[int] = None
) -> int | tuple[int, ...]:
    """Estimate the (vector) relative degree of a control-affine system.

    For each output :math:`h_i`, the relative degree :math:`r_i` is the smallest
    :math:`r` for which :math:`L_g L_f^{r-1} h_i` is nonzero for every state in `xs`,
    where :math:`r = 0` tests the feedthrough :math:`i(x)`. For multiple outputs, the
    decoupling matrix with rows :math:`L_g L_f^{r_i-1} h_i` must also have full row
    rank for every state in `xs`.

    Args:
        sys: Continous time control-affine system with well defined relative degree.
        xs: Samples of the state space stacked along the first axis.
        output: Optional index of a single output to consider.

    Returns:
        Relative degree of `sys`, or a tuple of relative degrees, one per output, if
        `sys` has more than one output and `output` is None.

    Raises:
        ValueError: If `sys` has more outputs than inputs and `output` is None.
        RuntimeError: If the relative degree is ill-defined on `xs`.

    """
    xs = jnp.asarray(xs)
    channels = _channels(sys, output)
    feedthrough = lambda x: jnp.broadcast_to(
        sys.i(x), jnp.shape(sys.h(x)) + dim2shape(sys.n_inputs)
    )

    n_inputs = 1 if sys.n_inputs == "scalar" else sys.n_inputs
    if len(channels) > n_inputs:
        raise ValueError(
            f"sys has {len(channels)} outputs but only {n_inputs} inputs. "
            "Select a single output with `output`."
        )

    reldegs, rows = [], []
    for idx in channels:
        h = _channel(sys.h, idx)
        for n in range(jnp.size(sys.initial_state) + 1):
            if n == 0:
                row = jax.vmap(_channel(feedthrough, idx))(xs)
            else:
                row = jax.vmap(_LgLfh(sys, h, n))(xs)
            nonzero = np.any(np.reshape(row, (len(xs), -1)) != 0, axis=1)
            if np.all(nonzero):
                reldegs.append(n)
                rows.append(np.reshape(row, (len(xs), -1)))
                break
        else:
            raise RuntimeError("sys has ill-defined relative degree.")

    if len(channels) == 1:
        return reldegs[0]

    decoupling = np.stack(rows, axis=1)
    if not np.all(np.linalg.matrix_rank(decoupling) == len(channels)):
        raise RuntimeError(
            "sys has ill-defined relative degree: its decoupling matrix is singular."
        )
    return tuple(reldegs)


# TODO: remove?
def is_controllable(A, B) -> bool:
    """Test controllability of linear system."""
    n = A.shape[0]
    contrmat = np.hstack([np.linalg.matrix_power(A, ni).dot(B) for ni in range(n)])
    return np.linalg.matrix_rank(contrmat) == n


# TODO: Adapt to general nonlinear reference system.
def input_output_linearize(
    sys: AbstractControlAffine,
    reldeg: int | Sequence[int],
    ref: LinearSystem,
    output: Optional[int] = None,
    asymptotic: Optional[Sequence] = None,
    reg: Optional[float] = None,
) -> Callable[[Array, Array, Array | float], Array]:
    r"""Construct an input-output linearizing feedback law.

    For :math:`m` inputs and outputs with relative degrees :math:`r_i`, the law is

    .. math::

        u = β(x)^{-1} (y_{ref}^{(r)} - α(x)),

    with the decoupling matrix :math:`β_{ij} = L_{g_j} L_f^{r_i-1} h_i` and
    :math:`α_i = L_f^{r_i} h_i`, see :cite:p:`sastry2013nonlinear`.

    Args:
        sys: Continous time control-affine system with well defined relative degree and
            as many (selected) outputs as inputs.
        reldeg: Relative degree of `sys` and lower bound of relative degree of `ref`.
            A sequence with one relative degree per output for multiple outputs, as
            returned by :py:func:`relative_degree`. Each output of `ref` must have at
            least the relative degree of the same output of `sys`.
        ref: Linear target system with the same number of inputs and outputs as `sys`.
        output: Optional index of the output if `sys` has multiple outputs but a
            single input.
        asymptotic: If `None`, compute the exactly linearizing law. Otherwise, compute
            an asymptotically linearizing law. Then `asymptotic` is the sequence
            :math:`(a_0, ..., a_{r-1})` of length `reldeg` that sets the tracking error
            dynamics :math:`e^{(r)} + a_{r-1} e^{(r-1)} + ... + a_0 e = 0`, which must
            be Hurwitz. If `reldeg` is a sequence, a sequence of such sequences, one
            per output.
        reg: Tikhonov regularization parameter that limits the linearization effort by
            replacing :math:`β^{-1}` with :math:`(β^Tβ + reg I)^{-1} β^T`.

    Returns:
        Feedback law `u = u(x, z, v)` that input-output linearizes the system.

    """
    if sys.n_inputs != ref.n_inputs:
        raise ValueError("sys and ref must have the same number of inputs.")
    if output is None and sys.n_outputs != ref.n_outputs:
        raise ValueError("sys and ref must have the same number of outputs.")
    channels = _channels(sys, output)
    n_inputs = 1 if sys.n_inputs == "scalar" else sys.n_inputs
    if len(channels) != n_inputs:
        raise ValueError(
            f"sys must have as many outputs as inputs, but has {len(channels)} "
            f"outputs and {n_inputs} inputs."
        )
    reldegs = list(reldeg) if isinstance(reldeg, Sequence) else [reldeg]
    if len(reldegs) != len(channels):
        raise ValueError(f"reldeg must have {len(channels)} entries, one per output.")
    if any(r < 1 for r in reldegs):
        raise ValueError("Relative degrees must be at least 1.")
    if asymptotic is None:
        alphass = [[] for _ in reldegs]
    else:
        alphass = list(asymptotic) if isinstance(reldeg, Sequence) else [asymptotic]
        if len(alphass) != len(reldegs):
            raise ValueError(f"asymptotic must have {len(reldegs)} entries.")
        for r, alphas in zip(reldegs, alphass, strict=True):
            if len(alphas) != r:
                raise ValueError(
                    f"asymptotic must be of length {r=} but, {len(alphas)=}"
                )
            if not np.all(np.real(np.roots(np.concatenate(([1], alphas[::-1])))) <= 0):
                raise ValueError("Polynomial must be Hurwitz")

    A, B = ref.A, ref.B
    laws = []
    for idx, r, alphas in zip(channels, reldegs, alphass, strict=True):
        h = _channel(sys.h, idx)
        c = ref.C[idx]
        laws.append(
            (
                lie_derivative(sys.f, h, r),
                _LgLfh(sys, h, r),
                c.dot(np.linalg.matrix_power(A, r)),
                c.dot(np.linalg.matrix_power(A, r - 1)).dot(B),
                # Tracking-error terms of the asymptotic law; empty for the exact law.
                [
                    (
                        a,
                        c.dot(np.linalg.matrix_power(A, k)),
                        lie_derivative(sys.f, h, k),
                    )
                    for k, a in enumerate(alphas)
                ],
            )
        )

    def feedbacklaw(x: Array, z: Array, v: Array | float) -> Array:
        errors, rows = [], []
        for Lfrh, LgLfh, cAr, cAr1B, terms in laws:
            error = cAr.dot(z) + jnp.dot(cAr1B, v) - Lfrh(x)
            for a, cAk, Lfkh in terms:
                error += a * (cAk.dot(z) - Lfkh(x))
            errors.append(error)
            rows.append(jnp.atleast_1d(LgLfh(x)))
        e, beta = jnp.stack(errors), jnp.stack(rows)
        if beta.shape == (1, 1):
            # Single input and output. A division is many times faster than a linear
            # solve, which matters as the law is evaluated at every solver step.
            b = beta[0, 0]
            u = e / b if reg is None else b * e / (b**2 + reg)
        elif reg is None:
            u = jnp.linalg.solve(beta, e)
        else:
            u = jnp.linalg.solve(beta.T @ beta + reg * jnp.eye(n_inputs), beta.T @ e)
        return u[0] if sys.n_inputs == "scalar" else u

    return feedbacklaw


def _propagate(
    f: Callable[[Array, Array | float], Array], n: int, x: Array, u: Array | float
) -> Array:
    # Propagates system for n <= discrete_relative_degree(sys) steps."""
    def fun(x, _):
        return f(x, u), None

    xn, _ = jax.lax.scan(fun, x, jnp.arange(n))
    return xn


def discrete_relative_degree(
    sys: AbstractSystem,
    xs: ArrayLike,
    us: ArrayLike,
    output: Optional[int] = None,
):
    """Estimate the relative degree of a SISO discrete-time system.

    Tests that exactly the first relative-degree - 1 output samples are independent of
    the input for each `(x, u)` for the initial state and input samples `(xs, us)`. In
    this way, the discrete relative-degree can be interpreted as a system delay.

    Args:
        sys: Discrete-time dynamical system with well defined relative degree and
            single input and output.
        xs: Initial state samples stacked along the first axis.
        us: Initial input samples stacked along the first axis.
        output: Optional index of the output if the system has multiple outputs.

    Returns:
        The discrete-time relative degree of the system.

    See :cite:p:`leeLinearizationNonlinearControl2022{def 7.7.}`.

    """
    xs = jnp.asarray(xs)
    us = jnp.asarray(us)

    if sys.n_inputs not in ["scalar", 1]:
        raise ValueError("System must be single input.")
    if output is None:
        # Make sure system has single output
        if sys.n_outputs not in ["scalar", 1]:
            raise ValueError(f"Output is None, but system has {sys.n_outputs} outputs.")
        h = sys.output
    else:
        h = lambda *args, **kwargs: sys.output(*args, **kwargs)[output]

    _vf = sys.vector_field
    f: Callable[[Array, Array | float], Array] = lambda x, u: _vf(x, jnp.asarray(u))
    y = lambda n, x, u: h(_propagate(f, n, x, u), u)
    y_depends_u = jax.grad(y, 2)

    max_reldeg = jnp.size(sys.initial_state)
    for n in range(0, max_reldeg + 1):
        res = jax.vmap(partial(y_depends_u, n))(xs, us)
        if np.all(res == 0):
            continue
        elif np.all(res != 0):
            return n
    raise RuntimeError("sys has ill defined relative degree.")


def discrete_input_output_linearize(
    sys: AbstractSystem,
    reldeg: int,
    ref: AbstractSystem,
    output: Optional[int] = None,
    solver: Optional[optx.AbstractRootFinder] = None,
) -> Callable[[Array, Array, float, float], float]:
    """Construct the input-output linearizing feedback for a discrete-time system.

    This is similar to model-predictive control with a horizon of a single time
    step and without constraints. The reference system can be nonlinear, in
    which case the feedback law implements an exact tracking controller.

    Args:
        sys: Discrete-time dynamical system with well defined relative degree and
            single input and output.
        reldeg: Relative degree of `sys` and lower bound of relative degree of `ref`.
        ref: Discrete-time reference system.
        output: Optional index of the output if the `sys` has multiple outputs.
        solver: Root finding algorithm to solve the feedback law. Defaults to
            :py:class:`optimistix.Newton` with absolute and relative tolerance `1e-6`.

    Returns:
        Feedback law :math:`u_n = u(x_n, z_n, v_n, u_{n-1})` that input-output
        linearizes the system.

    See :cite:p:`leeLinearizationNonlinearControl2022{def 7.4.}`.

    """
    f: Callable[[Array, Array | float], Array] = lambda x, u: sys.vector_field(
        x, jnp.asarray(u)
    )
    h = sys.output
    if sys.n_inputs not in ["scalar", 1] or ref.n_inputs not in ["scalar", 1]:
        raise ValueError("Systems must have single input.")
    if output is None:
        if not (sys.n_outputs == ref.n_outputs and sys.n_outputs in ["scalar", 1]):
            raise ValueError("Systems must be single output and `output` is None.")
        _output = lambda x: x
    else:
        _output = lambda x: x[output]

    if solver is None:
        solver = optx.Newton(rtol=1e-6, atol=1e-6)

    def y_reldeg_ref(z, v):
        if isinstance(ref, LinearSystem):
            # A little faster for the linear case (if this is not optimized by jit)
            A, b, c = ref.A, ref.B, ref.C
            A_reldeg = c.dot(np.linalg.matrix_power(A, reldeg))
            B_reldeg = c.dot(np.linalg.matrix_power(A, reldeg - 1)).dot(b)
            return _output(A_reldeg.dot(z) + B_reldeg.dot(v))
        else:
            _ref_f: Callable[[Array, Array | float], Array] = lambda x, u: (
                ref.vector_field(x, jnp.asarray(u))
            )
            _output(ref.output(_propagate(_ref_f, reldeg, z, v)))

    def feedbacklaw(x: Array, z: Array, v: float, u_prev: float) -> float:
        def fn(u, _):
            return (
                _output(h(_propagate(f, reldeg, x, u))) - y_reldeg_ref(z, v)
            ).squeeze()

        u = optx.root_find(fn, solver, u_prev).value
        return u

    return feedbacklaw


class DiscreteLinearizingSystem(AbstractSystem, _CoupledSystemMixin):
    r"""Coupled discrete-time system of dynamics, reference and linearizing feedback.

    .. math::

        x_{n+1} &= f^{sys}(x_n, v_n)   \\
        z_{n+1} &= f^{ref}(z_n, u_n)   \\
        y_n &= v_n = v(x_n, z_n, u_n)

    where :math:`v` is such that :math:`y_n^{sys} = h^{sys}(x_n, u_n)` equals
    :math:`y^{ref}_n = h^{ref}(z_n, u_n)`.

    Args:
        sys: Discrete-time dynamical system with well defined relative degree and
            single input and output.
        ref: Discrete-time reference system.
        reldeg: Discrete relative degree of `sys` and lower bound of discrete relative
            degree of `ref`.
        fb_kwargs: Additional keyword arguments passed to
            :py:func:`discrete_input_output_linearize`.

    """

    _v: Callable
    initial_state: Array = static_field(init=False)
    n_inputs: int | Literal["scalar"] = static_field(init=False)

    def __init__(
        self,
        sys: AbstractSystem,
        ref: AbstractSystem,
        reldeg: int,
        **fb_kwargs,
    ):
        if sys.n_inputs != "scalar":
            raise ValueError("Only single input systems supported.")
        self._sys1 = sys
        self._sys2 = ref
        self.initial_state = jnp.append(
            self._pack_states(
                jnp.asarray(self._sys1.initial_state),
                jnp.asarray(self._sys2.initial_state),
            ),
            0.0,
        )
        self.n_inputs = "scalar"
        self._v = discrete_input_output_linearize(sys, reldeg, ref, **fb_kwargs)

    def vector_field(self, x, u=None, t=None):
        (x, z), v_last = self._unpack_states(x[:-1]), x[-1]
        v = self._v(x, z, u, v_last)
        xn = self._sys1.vector_field(x, v)
        zn = self._sys2.vector_field(z, u)
        return jnp.append(self._pack_states(xn, zn), v)

    def output(self, x, u=None, t=None):
        (x, z), v_last = self._unpack_states(x[:-1]), x[-1]
        v = self._v(x, z, u, v_last)  # NOTE: feedback law is computed twice
        return v


class LinearizingSystem(DynamicStateFeedbackSystem):
    r"""Coupled ODE of nonlinear dynamics, linear reference and linearizing feedback.

    .. math::

        ẋ &= f(x) + g(x)v   \\
        ż &= Az + Bu        \\
        y &= v = v(x, z, u)

    where :math:`v` is such that :math:`y^{sys} = h(x) + i(x)v` equals
    :math:`y^{ref} = Cz + Du`.

    Args:
        sys: Continous time control-affine system with well defined relative degree and
            as many outputs as inputs.
        ref: Linear target system with the same number of inputs and outputs as `sys`.
        reldeg: Relative degree of `sys` and lower bound of relative degree of `ref`,
            one per output for multiple outputs.
        fb_kwargs: Additional keyword arguments passed to
            :py:func:`input_output_linearize`.

    """

    def __init__(
        self,
        sys: AbstractControlAffine,
        ref: LinearSystem,
        reldeg: int | Sequence[int],
        **fb_kwargs,
    ):
        v = input_output_linearize(sys, reldeg, ref, **fb_kwargs)
        super().__init__(sys, ref, v)

    def output(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        x, z = self._unpack_states(x)
        v = self._v(x, z, u if u is not None else jnp.zeros(dim2shape(self.n_inputs)))
        return v

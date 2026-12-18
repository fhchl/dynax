"""Classes representing dynamical systems."""

import dataclasses
import warnings
from abc import abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, Literal, Optional, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from .custom_types import Array, ArrayLike, FloatScalarLike
from .util import dim2shape, pretty


def _linearize(
    f, h, x0: Array, u0: Array, t0: float
) -> tuple[Array, Array, Array, Array]:
    """Linearize dx=f(x,u,t), y=h(x,u,t) around x0, u0, t0."""
    A = jax.jacfwd(f, argnums=0)(x0, u0, t0)
    B = jax.jacfwd(f, argnums=1)(x0, u0, t0)
    C = jax.jacfwd(h, argnums=0)(x0, u0, t0)
    D = jax.jacfwd(h, argnums=1)(x0, u0, t0)
    return A, B, C, D


T = TypeVar("T")


def _is_array_literal(x: Any) -> bool:
    """Whether `x` is a number or a nested sequence of numbers."""
    if isinstance(x, (list, tuple)):
        return all(_is_array_literal(y) for y in x)
    return isinstance(x, (bool, int, float, complex, np.number))


def _to_trainable_array(x: Any) -> Any:
    """Convert arrays and numbers to float arrays, as integers can't be optimized.

    In containers such as a dict, the arrays and numbers are converted. Modules are kept
    as they are, as their own fields declare their parameters.
    """

    def convert(y):
        if isinstance(y, eqx.Module) or not (eqx.is_array(y) or _is_array_literal(y)):
            return y
        y = jnp.asarray(y)
        return y if jnp.issubdtype(y.dtype, jnp.inexact) else y.astype(float)

    is_leaf = lambda y: isinstance(y, eqx.Module) or _is_array_literal(y)
    return jtu.tree_map(convert, x, is_leaf=is_leaf)


def trainable(lower: float = -np.inf, upper: float = np.inf, **kwargs: Any) -> Any:
    """Declare a field trainable, optionally bounded on `[lower, upper]`.

    Fields declared with this function hold the trainable parameters of a model. Fields
    declared otherwise are fixed: their arrays are traced by
    :py:func:`equinox.filter_jit` like any other array, but not optimized. Use
    `equinox.field(static=True)` for hashable compile-time constants, such as sizes and
    indices.

    Numbers, arrays and nested sequences of numbers are converted to float arrays, also
    in containers such as a dict. Modules such as an :py:class:`equinox.nn.MLP` are
    kept: their floating-point arrays are trainable, unless their fields are declared
    themselves, see :py:func:`partition`.

    Args:
        lower: Lower bound.
        upper: Upper bound.
        **kwargs: Keyword arguments passed to :py:func:`equinox.field`.

    """
    metadata = dict(kwargs.pop("metadata", {}))
    metadata["trainable"] = True
    metadata["bounds"] = (lower, upper)
    return eqx.field(converter=_to_trainable_array, metadata=metadata, **kwargs)


def _warn_deprecated(old: str, new: str) -> None:
    warnings.warn(
        f"dynax.{old} is deprecated, use {new} instead. Note that arrays, including "
        "those of modules such as equinox.nn.MLP, are only trained if their field is "
        "declared with dynax.trainable.",
        DeprecationWarning,
        stacklevel=3,
    )


def field(**kwargs: Any) -> Any:
    """Declare a field trainable. Deprecated, use :py:func:`trainable` instead."""
    _warn_deprecated("field", "dynax.trainable()")
    return trainable(**kwargs)


def boxed_field(lower: float, upper: float, **kwargs: Any) -> Any:
    """Declare a field trainable and bounded. Deprecated, use :py:func:`trainable`."""
    _warn_deprecated("boxed_field", "dynax.trainable(lower=..., upper=...)")
    return trainable(lower=lower, upper=upper, **kwargs)


def non_negative_field(min_val: float = 0.0, **kwargs: Any) -> Any:
    """Declare a trainable field with a lower bound. Deprecated, use `trainable`."""
    _warn_deprecated("non_negative_field", "dynax.trainable(lower=...)")
    return trainable(lower=min_val, **kwargs)


def static_field(**kwargs: Any) -> Any:
    """Declare a field fixed. Deprecated.

    Use a plain annotation for fixed values instead, and `equinox.field(static=True)`
    for hashable compile-time constants. See :py:func:`trainable`.

    Args:
        **kwargs: Keyword arguments passed to :py:func:`equinox.field`.

    """
    _warn_deprecated(
        "static_field",
        "a plain annotation, as fields are fixed unless declared with "
        "dynax.trainable, or equinox.field(static=True) for hashable compile-time "
        "constants",
    )
    metadata = dict(kwargs.pop("metadata", {}))
    metadata["trainable"] = False
    return eqx.field(metadata=metadata, **kwargs)


def _declarations(tree: Any, declaration: Optional[Mapping] = None) -> list:
    """Return the metadata of the field that declares each leaf, in leaf order.

    A field declares its leaves if it was made by :py:func:`trainable` or
    :py:func:`static_field`. Leaves of other fields inherit the declaration of the
    enclosing field, `declaration` at the top.
    """
    if isinstance(tree, eqx.Module):
        out = []
        # Equinox flattens the fields that are not static in this order.
        for f in dataclasses.fields(tree):
            if f.metadata.get("static", False):
                continue
            own = f.metadata if "trainable" in f.metadata else declaration
            out += _declarations(tree.__dict__.get(f.name), own)
        return out
    is_module = lambda x: isinstance(x, eqx.Module)
    out = []
    for leaf in jtu.tree_leaves(tree, is_leaf=is_module):
        out += _declarations(leaf, declaration) if is_module(leaf) else [declaration]
    return out


def _trainable(tree: Any) -> list[Optional[Mapping]]:
    """For each leaf, the metadata of the field declaring it trainable, or `None`."""
    leaves = jtu.tree_leaves(tree)
    declarations = _declarations(tree)
    if len(declarations) != len(leaves):
        raise ValueError("Can't match the leaves of the model to its fields.")
    return [
        d if d is not None and d["trainable"] and eqx.is_inexact_array(x) else None
        for x, d in zip(leaves, declarations, strict=True)
    ]


def partition(tree: T) -> tuple[T, T]:
    """Split a model into its trainable parameters and the rest.

    The trainable parameters are the floating-point arrays in fields declared with
    :py:func:`trainable`, and in the fields of modules inside such a field that aren't
    declared themselves. For example, all weights of an
    `mlp: equinox.nn.MLP = dynax.trainable()` are trainable.

    Differentiate with respect to the parameters, not the whole model, which also holds
    fixed arrays such as the initial state::

        params, rest = dynax.partition(model)
        grads = jax.grad(lambda p: loss(equinox.combine(p, rest)))(params)

    Returns:
        Two pytrees like `tree`, as returned by :py:func:`equinox.partition`.

    """
    spec = [d is not None for d in _trainable(tree)]
    return eqx.partition(tree, jtu.tree_unflatten(jtu.tree_structure(tree), spec))


class AbstractSystem(eqx.Module):
    r"""Base class for dynamical systems.

    Any dynamical system in Dynax must inherit from this class. Subclasses can define
    continuous-time

    .. math::

        ẋ &= f(x, u, t) \\
        y &= h(x, u, t)

    or discrete-time

    .. math::

        x_{k+1} &= f(x_k, u_k, t) \\
        y_k &= h(x_k, u_k, t)

    system. The distinction between the two is only made when instances of subclasses
    are passed to objects such as :py:class:`dynax.evolution.Flow`,
    :py:class:`dynax.evolution.Map`, :py:class:`dynax.linearize.input_output_linearize`,
    or :py:class:`dynax.linearize.discrete_input_output_linearize`.

    Subclasses must set the `n_inputs` and `initial_state` attributes, as
    :py:class:`typing.ClassVar` if they are the same for all instances or as fields
    otherwise, and
    implement the `vector_field` method. The `output` method describes the measurement
    equations. By default, the full state vector is returned as output. Trainable
    parameters are declared with :py:func:`trainable`.

    Example::

        class IntegratorAndGain(AbstractSystem):
            gain: float = trainable()
            initial_state: ClassVar[np.ndarray] = np.array(0.0)
            n_inputs: ClassVar[str] = "scalar"

            def vector_field(self, x, u, t):
                dx = u
                return dx

            def output(self, x, u, t):
                return self.gain*x


    `AbstractSystem` is a dataclass and as such defines a default constructor which can
    make it necessary to implement a custom `__init__` method.

    """

    initial_state: eqx.AbstractVar[Array | np.ndarray]
    """Initial state vector."""
    n_inputs: eqx.AbstractVar[int | Literal["scalar"]]
    """Number of inputs."""

    def __check_init__(self):
        # TODO: remove
        # Check that required attributes are initialized
        required_attrs = ["initial_state", "n_inputs"]
        for attr in required_attrs:
            if not hasattr(self, attr):
                raise AttributeError(f"Attribute '{attr}' not initialized.")

        with jax.ensure_compile_time_eval():
            # Check that vector_field and output returns Arrays or scalars - not PyTrees
            x = jax.ShapeDtypeStruct(self.initial_state.shape, jnp.float64)
            u = jax.ShapeDtypeStruct(dim2shape(self.n_inputs), jnp.float64)
            try:
                dx = eqx.filter_eval_shape(self.vector_field, x, u, t=1.0)
                y = eqx.filter_eval_shape(self.output, x, u, t=1.0)
            except Exception as e:
                raise ValueError(
                    "Can not evaluate output shapes. Check your definitions!"
                ) from e
            for val, func in zip((dx, y), ("vector_field, output")):  # noqa: B905
                if not isinstance(val, jax.ShapeDtypeStruct):
                    raise ValueError(
                        f"{func} must return arrays or scalars, not {type(val)}"
                    )

    @abstractmethod
    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        """Compute state derivative.

        Args:
            x: State vector.
            u: Optional input vector.
            t: Optional time.

        Returns:
            State derivative.

        """
        raise NotImplementedError

    def output(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        """Compute output.

        Args:
            x: State vector.
            u: Optional input vector.
            t: Optional time.

        Returns:
            System output.

        """
        return x

    @property
    def n_outputs(self) -> int | Literal["scalar"]:
        """The size of the output vector."""
        with jax.ensure_compile_time_eval():
            x = jax.ShapeDtypeStruct(self.initial_state.shape, jnp.float64)
            u = jax.ShapeDtypeStruct(dim2shape(self.n_inputs), jnp.float64)
            y = eqx.filter_eval_shape(self.output, x, u, t=1.0)
            n_out = "scalar" if y.ndim == 0 else y.shape[0]
        return n_out

    def linearize(
        self,
        x0: Array | None = None,
        u0: Array | None = None,
        t0: float | None = None,
    ) -> "LinearSystem":
        """Compute the Jacobian linearization around a point.

        Args:
            x0: State at which to linearize. Defaults to `initial_state`.
            u0: Input at which to linearize. Defaults to zero input.
            t: Time at which to linearize.

        Returns:
            Linearized system.

        """
        if x0 is None:
            x0 = jnp.array(self.initial_state)
        if u0 is None:
            u0 = jnp.zeros(dim2shape(self.n_inputs))
        if t0 is None:
            t0 = 0.0
        A, B, C, D = _linearize(self.vector_field, self.output, x0, u0, t0)
        return LinearSystem(A, B, C, D)

    def pretty(self) -> str:
        """Return a pretty formatted string representation.

        The string includes the constrains of all trainable parameters and the values of
        all parameters.
        """
        return pretty(self)


class AbstractControlAffine(AbstractSystem):
    r"""Base class for control-affine dynamical systems.

    Both in continuous-time

    .. math::

        ẋ &= f(x) + g(x)u \\
        y &= h(x) + i(x)u

    or the discrete-time equivalent.

    Subclasses must implement the `f` and `g` methods that characterize the vector
    field. Optionally, the `h` and `i` methods can be implemented to describe the
    measurement equations. By default, the full state vector is returned as output.

    """

    @abstractmethod
    def f(self, x: Array) -> Array:
        """The constant-input part of the vector field."""
        pass

    @abstractmethod
    def g(self, x: Array) -> Array:
        """The input-proportional part of the vector field."""
        pass

    def h(self, x: Array) -> Array:
        """The constant-input part of the output equation."""
        return x

    def i(self, x: Array) -> Array:
        """The input-proportional part of the output equation."""
        return jnp.zeros(jnp.shape(self.h(x)) + dim2shape(self.n_inputs))

    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        out = self.f(x)
        if u is not None:
            out += self.g(x).dot(u)
        return out

    def output(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        out = self.h(x)
        if u is not None:
            out += self.i(x).dot(u)
        return out


class LinearSystem(AbstractControlAffine):
    r"""A linear, time-invariant dynamical system.

    .. math::

        ẋ &= Ax + Bu \\
        y &= Cx + Du

    Args:
        A, B, C, D: System matrices of appropriate shape.
        initial_state: Initial state. Defaults to zeros.

    """

    A: Array = trainable()
    """State matrix."""
    B: Array = trainable()
    """Input matrix."""
    C: Array = trainable()
    """Output matrix."""
    D: Array = trainable()
    """Feedthrough matrix."""

    initial_state: Array | np.ndarray
    n_inputs: int | Literal["scalar"] = eqx.field(static=True, init=False)

    def __init__(
        self,
        A: ArrayLike,
        B: ArrayLike,
        C: ArrayLike,
        D: ArrayLike,
        initial_state: Optional[ArrayLike] = None,
    ):
        # Equinox converts the matrices after `__init__`, so they may be lists here.
        self.A, self.B, self.C, self.D = A, B, C, D  # type: ignore[assignment]
        if initial_state is None:
            initial_state = np.zeros(np.shape(A)[:1])
        self.initial_state = (
            initial_state
            if isinstance(initial_state, jax.Array)
            else np.asarray(initial_state)
        )
        state_ndim, input_ndim = np.ndim(self.initial_state), np.ndim(B)
        if input_ndim == state_ndim:
            self.n_inputs = "scalar"
        elif input_ndim == state_ndim + 1:
            self.n_inputs = np.shape(B)[-1]
        else:
            raise ValueError("Dimension mismatch.")

    def f(self, x: Array) -> Array:
        return self.A.dot(x)

    def g(self, x: Array) -> Array:
        return self.B

    def h(self, x: Array) -> Array:
        return self.C.dot(x)

    def i(self, x: Array) -> Array:
        return self.D


class _CoupledSystemMixin(eqx.Module):
    _sys1: AbstractSystem
    _sys2: AbstractSystem

    def _pack_states(self, x1: Array, x2: Array) -> Array:
        return jnp.concatenate(
            (
                jnp.atleast_1d(x1),
                jnp.atleast_1d(x2),
            )
        )

    def _unpack_states(self, x: Array) -> tuple[Array, Array]:
        sys1_size = (
            1
            if jnp.ndim(self._sys1.initial_state) == 0
            else self._sys1.initial_state.size
        )
        return (
            x[:sys1_size].reshape(self._sys1.initial_state.shape),
            x[sys1_size:].reshape(self._sys2.initial_state.shape),
        )


class SeriesSystem(AbstractSystem, _CoupledSystemMixin):
    r"""Two systems in series.

    .. math::

        ẋ_1 &= f_1(x_1, u, t)   \\
        y_1 &= h_1(x_1, u, t)   \\
        ẋ_2 &= f_2(x_2, y1, t)  \\
        y_2 &= h_2(x_2, y1, t)

    .. aafig::

               +------+      +------+
        u --+->+ sys1 +--y1->+ sys2 +--> y2
               +------+      +------+

    Args:
        sys1: System with :math:`n` outputs.
        sys2: System with :math:`n` inputs.

    """

    initial_state: Array
    n_inputs: int | Literal["scalar"] = eqx.field(static=True, init=False)

    def __init__(self, sys1: AbstractSystem, sys2: AbstractSystem):
        self._sys1 = sys1
        self._sys2 = sys2
        self.initial_state = self._pack_states(
            jnp.asarray(sys1.initial_state), jnp.asarray(sys2.initial_state)
        )
        self.n_inputs = sys1.n_inputs

    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        x1, x2 = self._unpack_states(x)
        y1 = self._sys1.output(x1, u, t)
        dx1 = self._sys1.vector_field(x1, u, t)
        dx2 = self._sys2.vector_field(x2, y1, t)
        return self._pack_states(dx1, dx2)

    def output(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        x1, x2 = self._unpack_states(x)
        y1 = self._sys1.output(x1, u, t)
        y2 = self._sys2.output(x2, y1, t)
        return y2


class FeedbackSystem(AbstractSystem, _CoupledSystemMixin):
    r"""Two systems connected via feedback.

    .. math::

        ẋ_1 &= f_1(x_1, u + y_2, t) \\
        y_1 &= h_1(x_1, t)          \\
        ẋ_2 &= f_2(x_2, y_1, t)     \\
        y_2 &= h_2(x_2, y_1, t)

    .. aafig::

               +------+
        u --+->+ sys1 +--+-> y1
            ^  +------+  |
            |            |
          y2|  +------+  |
            +--+ sys2 |<-+
               +------+

    Args:
        sys1: System in forward path with :math:`n` inputs.
        sys2: System in feedback path with :math:`n` outputs.

    """

    initial_state: Array
    n_inputs: int | Literal["scalar"] = eqx.field(static=True, init=False)

    def __init__(self, sys1: AbstractSystem, sys2: AbstractSystem):
        self._sys1 = sys1
        self._sys2 = sys2
        self.initial_state = self._pack_states(
            jnp.asarray(sys1.initial_state), jnp.asarray(sys2.initial_state)
        )
        self.n_inputs = sys1.n_inputs

    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        if u is None:
            u = jnp.zeros(dim2shape(self._sys1.n_inputs))
        x1, x2 = self._unpack_states(x)
        y1 = self._sys1.output(x1, None, t)
        y2 = self._sys2.output(x2, y1, t)
        dx1 = self._sys1.vector_field(x1, u + y2, t)
        dx2 = self._sys2.vector_field(x2, y1, t)
        dx = self._pack_states(dx1, dx2)
        return dx

    def output(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        x1, _ = self._unpack_states(x)
        y = self._sys1.output(x1, None, t)
        return y


class StaticStateFeedbackSystem(AbstractSystem):
    r"""System with static state-feedback.

    .. math::

        ẋ &= f(x, v(x), t) \\
        y &= h(x, u, t)

    .. aafig::

                           +-----+
        u --+------------->+ sys +----> y
            ^              +--+--+
            |                 |
            |                 | x
            |  +--------+     |
            +--+ "v(x)" +<----+
               +--------+

    Args:
        sys: System with vector field :math:`f` and output :math:`h`.
        v: Static feedback law :math:`v`.

    """

    _sys: AbstractSystem
    _v: Callable[[Array], Array]
    initial_state: Array
    n_inputs: int | Literal["scalar"] = eqx.field(static=True, init=False)

    def __init__(self, sys: AbstractSystem, v: Callable[[Array], Array]):
        self._sys = sys
        self._v = staticmethod(v)
        self.initial_state = jnp.asarray(sys.initial_state)
        self.n_inputs = sys.n_inputs

    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        v = self._v(x)
        dx = self._sys.vector_field(x, v, t)
        return dx

    def output(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        y = self._sys.output(x, u, t)
        return y


class DynamicStateFeedbackSystem(AbstractSystem, _CoupledSystemMixin):
    r"""System with dynamic state-feedback.

    .. math::

        ẋ_1 &= f_1(x_1, v(x_1, x_2, u), t) \\
        ẋ_2 &= f_2(x_2, u, t)              \\
        y   &= h_1(x_1, u, t)

    .. aafig::

              +--------------+     +-----+
        u -+->+ v(x1, x2, u) +--v->+ sys +-> y
           |  +-+-------+----+     +--+--+
           |    ^       ^             |
           |    | x2    |      x1     |
           |    |       +-------------+
           |  +------+
           +->+ sys2 |
              +------+

    Args:
        sys1: System with vector field :math:`f_1` and output :math:`h`.
        sys2: System with vector field :math:`f_2`.
        v: dynamic feedback law :math:`v`.

    """

    _v: Callable[[Array, Array, Array | float], Array]
    initial_state: Array
    n_inputs: int | Literal["scalar"] = eqx.field(static=True, init=False)

    def __init__(
        self,
        sys1: AbstractSystem,
        sys2: AbstractSystem,
        v: Callable[[Array, Array, Array | float], Array],
    ):
        self._sys1 = sys1
        self._sys2 = sys2
        self._v = staticmethod(v)
        self.initial_state = self._pack_states(
            jnp.asarray(sys1.initial_state), jnp.asarray(sys2.initial_state)
        )
        self.n_inputs = sys1.n_inputs

    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        if u is None:
            u = jnp.zeros(dim2shape(self._sys1.n_inputs))
        x1, x2 = self._unpack_states(x)
        v = self._v(x1, x2, u)
        dx = self._sys1.vector_field(x1, v, t)
        dz = self._sys2.vector_field(x2, u, t)
        return jnp.concatenate((dx, dz))

    def output(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        x1, _ = self._unpack_states(x)
        y = self._sys1.output(x1, u, t)
        return y

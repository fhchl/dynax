import dataclasses
import functools
from typing import Any, Callable, Literal

import equinox
import jax
import jax.numpy as jnp
import numpy as np
import wadler_lindig as wl

from .custom_types import Array, ArrayLike, Scalar


def value_and_jacfwd(fun: Callable, x: Array) -> tuple[Array, Array]:
    """Evaluate `fun` and its forward-mode Jacobian at `x`.

    Args:
        fun: Function whose Jacobian is to be computed.
        x: Point at which function and Jacobian is evaluated.

    Returns:
        Tuple `(y, jac)` of the function value and Jacobian matrix at `x`.

    From this `issue <https://github.com/google/jax/pull/762#issuecomment-1002267121>`_.
    """
    pushfwd = functools.partial(jax.jvp, fun, (x,))
    basis = jnp.eye(x.size, dtype=x.dtype)
    y, jac = jax.vmap(pushfwd, out_axes=(None, 1))((basis,))
    return y, jac


def value_and_jacrev(fun: Callable, x: Array) -> tuple[Array, Array]:
    """Evaluate `fun` and its reverse-mode Jacobian at `x`.

    Args:
        fun: Function whose Jacobian is to be computed.
        x: Point at which function and Jacobian is evaluated.

    Returns:
        Tuple `(y, jac)` of the function value and Jacobian matrix at `x`.

    From this `issue <https://github.com/google/jax/pull/762#issuecomment-1002267121>`_.
    """
    y, pullback = jax.vjp(fun, x)
    basis = jnp.eye(y.size, dtype=y.dtype)
    jac = jax.vmap(pullback)(basis)
    return y, jac


def mse(
    target: ArrayLike, prediction: ArrayLike, axis: int | tuple[int, ...] = 0
) -> Scalar:
    """Compute mean-squared error."""
    target = jnp.asarray(target)
    prediction = jnp.asarray(prediction)
    return jnp.mean(jnp.abs(target - prediction) ** 2, axis=axis)


def nmse(
    target: ArrayLike, prediction: ArrayLike, axis: int | tuple[int, ...] = 0
) -> Scalar:
    """Compute normalized mean-squared error."""
    return mse(target, prediction, axis) / jnp.mean(jnp.abs(target) ** 2, axis=axis)


def nrmse(
    target: ArrayLike, prediction: ArrayLike, axis: int | tuple[int, ...] = 0
) -> Scalar:
    """Compute normalized root mean-squared error."""
    return jnp.sqrt(nmse(target, prediction, axis))


def pretty(tree):
    """Return a pretty-formatted string representation of an equinox pytree.

    Unlike `repr`, arrays are shown in full and fields are marked as static or
    constrained.
    """

    def custom(obj):
        if not isinstance(obj, equinox.Module):
            return None

        def name(field):
            if field.metadata.get("static", False):
                return f"{field.name}(static)"
            if constr := field.metadata.get("constrained", False):
                return f"{field.name}({constr[0]}: {constr[1]})"
            return field.name

        pairs = [
            (name(f), getattr(obj, f.name, "<uninitialised>"))
            for f in dataclasses.fields(obj)
            if f.repr
        ]
        return wl.bracketed(
            begin=wl.TextDoc(f"{type(obj).__name__}("),
            docs=wl.named_objs(pairs, **kwargs),
            sep=wl.comma,
            end=wl.TextDoc(")"),
            indent=kwargs["indent"],
        )

    kwargs: dict[str, Any] = dict(
        short_arrays=False, hide_defaults=False, custom=custom, indent=2
    )
    return wl.pformat(tree, **kwargs)


def broadcast_right(arr, target):
    """Append trailing size-1 axes to `arr` until it has the same ndim as `target`."""
    return arr.reshape(arr.shape + (1,) * (target.ndim - arr.ndim))


def dim2shape(x: int | Literal["scalar"]) -> tuple:
    """Convert a dimension specifier to a shape tuple.

    Args:
        x: Either `"scalar"` or a non-negative integer number of dimensions.

    Returns:
        `()` if `x` is `"scalar"`, otherwise `(x,)`.

    """
    return () if x == "scalar" else (x,)


def multitone(length: int, num_tones: int, first_tone: int = 0) -> Array:
    """Create a periodic bandpassed multitone signal.

    Has flat spectrum and crest factor <= 2.

    From: S. Boyd, "Multitone Signals with Low Crest Factor"
          IEEE Transactions on Circuits and Systems, CAS-33(10):1018-1022, October 1986
    """
    if np.log2(num_tones) % 1 != 0:
        raise ValueError("Number of tones must be power of 2")

    def rudin_sign(k: int) -> int:
        previous_bit, sign = 1, 1
        k = k - 1
        while k > 0:
            previous_bit = k % 2
            if (k := k // 2) == 0:
                break
            if previous_bit == 1 and k % 2 == 1:
                sign = -sign
        return sign

    t = np.linspace(0, 2 * np.pi, length, endpoint=False)
    u = 0
    for k in range(1, num_tones + 1):
        u += rudin_sign(k) * np.sin((k + first_tone) * t)
    u *= np.sqrt(2 / num_tones)
    return u

"""Structural identifiability."""

import jax
import jax.numpy as jnp

from .custom_types import Array, ArrayLike
from .derivative import lie_derivatives_jet
from .estimation import ravel_and_bounds
from .system import AbstractSystem
from .util import dim2shape


def obs_ident_mat(
    sys: AbstractSystem,
    x0: ArrayLike,
    u: ArrayLike | None = None,
    t: float = 0.0,
) -> Array:
    r"""Generalized observability-identifiability matrix.

    The free parameters are treated as constant states :math:`p` and the matrix
    stacks the Jacobians of the Lie derivatives :math:`L_f^k h`,
    :math:`k = 0, …, n_x + n_p - 1`, of the output with respect to :math:`x` and
    :math:`p` (Villaverde et al., 2016). If it has full column rank, the system is
    locally observable and its parameters are locally structurally identifiable. The
    columns of a null space show which states and parameters can't be told apart.

    Time-varying inputs are handled by treating the input and its derivatives as
    further states (Karlsson et al., 2012). Derivatives of the input above those given
    in `u` are assumed to be zero.

    Evaluate the matrix at a generic point, e.g. a random one: at special points, such
    as an equilibrium with zero input, identifiable parameters can seem unidentifiable.
    For high orders, the rank decision in floating point is unreliable.

    Args:
        sys: The system, whose free parameters are ordered as in
            :py:func:`dynax.estimation.ravel_and_bounds`.
        x0: State at which the matrix is evaluated.
        u: Input and its time derivatives at `t`, with the order of the derivative along
            the first axis. Defaults to zero input.
        t: Time at which the matrix is evaluated.

    Returns:
        Matrix with :math:`n_x + n_p` columns, the states first, and
        :math:`(n_x + n_p) n_y` rows.

    """
    x0 = jnp.asarray(x0, dtype=float)
    p0, _, unravel = ravel_and_bounds(sys)
    if u is None:
        u = jnp.zeros((1, *dim2shape(sys.n_inputs)))
    u = jnp.asarray(u, dtype=float)
    n_x, n_p, u_shape = x0.size, p0.size, u.shape

    # Augmented state z = [x, p, t, u, u', …]
    z0 = jnp.concatenate((x0, p0, jnp.array([t]), u.ravel()))

    def split(z):
        x = z[:n_x]
        model = unravel(z[n_x : n_x + n_p])
        u = z[n_x + n_p + 1 :].reshape(u_shape)
        return x, model, z[n_x + n_p], u

    def f(z):
        x, model, t, u = split(z)
        dx = model.vector_field(x, u[0], t)
        du = jnp.concatenate((u[1:], jnp.zeros_like(u[:1])))
        return jnp.concatenate((dx, jnp.zeros(n_p), jnp.ones(1), du.ravel()))

    def h(z):
        x, model, t, u = split(z)
        return model.output(x, u[0], t)

    jac = jax.jacfwd(lie_derivatives_jet(f, h, n_x + n_p - 1))(z0)
    return jac.reshape(-1, z0.size)[:, : n_x + n_p]

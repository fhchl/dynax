import jax.numpy as jnp
import numpy as np

from .custom_types import Array, FloatScalarLike, Scalar
from .system import (
    AbstractControlAffine,
    AbstractSystem,
    boxed_field,
    field,
    non_negative_field,
    static_field,
)


# Define a general dynamical system by subclassing `AbstractSystem`.
class SpringMassDamper(AbstractSystem):
    """Forced linear spring-mass-damper system.

    .. math:: m x'' + r x' + k x = u.

    """

    # Define the system parameters as data fields.
    m: float = field()
    """Mass."""
    r: float = field()
    """Linear drag."""
    k: float = field()
    """Stiffness."""

    initial_state: np.ndarray = static_field(default_factory=lambda: np.zeros(2))
    n_inputs: str = "scalar"

    # Define the vector field of the system by implementing the `vector_field` method.
    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        """The vector field.

        .. math:: ẋ = [x_2, (u - r x_2 - k x_1) / m]^T.

        Args:
            x: State vector.
            u: Optional input vector.

        Returns:
            State derivative.

        """
        x1, x2 = x
        u_val = u if u is not None else jnp.zeros(())
        return jnp.array([x2, (u_val - self.r * x2 - self.k * x1) / self.m])

    # This class does not override the `AbstractSystem.output` method. The output is
    # then the full state vector by default.


# Systems that have a control affine structure can subclass `AbstractControlAffine` and
# implement the `f`, `g`, and `h` methods. Such systems can often be input-output
# linearized with the functions in `dynax.linearizate`.
class NonlinearDrag(AbstractControlAffine):
    """Forced spring-mass-damper system with nonlin drag.

    .. math:: m x'' +  r x' + r_2 x'|x'| + k x = u.

    """

    r: float = field()
    """Linear drag."""
    r2: float = field()
    """Nonlinear drag."""
    k: float = field()
    """Stiffness."""
    m: float = field()
    """Mass."""

    # We can define additional dataclass fields that do not represent trainable
    # model parameters using the `static_field` function. This function tells JAX that
    # the field is a constant and should not be differentiated by.
    outputs: tuple[int, ...] = static_field(default=(0,))
    """Indeces of state vectors that are outputs. Defaults to `[0]`."""

    initial_state: np.ndarray = static_field(default_factory=lambda: np.zeros(2))
    n_inputs: str = "scalar"

    def f(self, x: Array) -> Array:
        """Constant-input part of the vector field.

        .. math: f(x) = [x_2, (-r x_2 - r_2 |x_2| x_2 - k x_1) / m]^T.

        """
        x1, x2 = x
        return jnp.array(
            [x2, (-self.r * x2 - self.r2 * jnp.abs(x2) * x2 - self.k * x1) / self.m]
        )

    def g(self, x: Array) -> Array:
        """Input-proportional part of the vector field.

        .. math: g(x) = [0, 1 / m]^T.

        """
        return jnp.array([0.0, 1.0 / self.m])

    def h(self, x: Array) -> Array:
        """Output function.

        .. math: y = h(x) = {x_j | j ∈ outputs}.

        """
        return x[np.array(self.outputs)]


class Sastry9_9(AbstractControlAffine):
    r"""Example 9.9 in :cite:t:`sastry2013nonlinear`.

    .. math::

        x_1' &= e^{x_1} u \\
        x_2' &= x_1 + x_2^2 + e^{x_1} u \\
        x_3' &= x_1 - x_2 \\
           y &= x_3 \\

    """

    initial_state: np.ndarray = static_field(default_factory=lambda: np.zeros(3))
    n_inputs: str = "scalar"

    def f(self, x: Array) -> Array:
        return jnp.array([0.0, x[0] + x[1] ** 2, x[0] - x[1]])

    def g(self, x: Array) -> Array:
        return jnp.array([jnp.exp(x[1]), jnp.exp(x[1]), 0.0])

    def h(self, x: Array) -> Scalar:
        return x[2]


class TwoLinkArm(AbstractControlAffine):
    r"""Planar two-link arm with point masses at the link ends, hanging in gravity.

    .. math::

        M(q) q'' + c(q, q') + b q' + G(q) &= τ \\
                                         y &= q

    The angle :math:`q_1` of the first link is measured from the downward vertical, the
    angle :math:`q_2` of the second link relative to the first. The inputs are the joint
    torques :math:`τ`. The decoupling matrix is :math:`M(q)^{-1}`.

    """

    m1: float = field(default=1.0)
    """Mass at the end of link 1."""
    m2: float = field(default=1.0)
    """Mass at the end of link 2."""
    l1: float = field(default=1.0)
    """Length of link 1."""
    l2: float = field(default=1.0)
    """Length of link 2."""
    b: float = field(default=0.5)
    """Joint friction."""
    gravity: float = field(default=9.81)
    """Gravitational acceleration."""

    initial_state: np.ndarray = static_field(default_factory=lambda: np.zeros(4))
    n_inputs: int = 2

    def _mass_matrix(self, q: Array) -> Array:
        c2 = jnp.cos(q[1])
        m12 = self.m2 * (self.l2**2 + self.l1 * self.l2 * c2)
        m11 = self.m1 * self.l1**2 + self.m2 * self.l1**2 + self.m2 * self.l2**2
        return jnp.array(
            [
                [m11 + 2 * self.m2 * self.l1 * self.l2 * c2, m12],
                [m12, self.m2 * self.l2**2],
            ]
        )

    def f(self, x: Array) -> Array:
        q1, q2, dq1, dq2 = x
        k = self.m2 * self.l1 * self.l2 * jnp.sin(q2)
        coriolis = jnp.array([-k * (2 * dq1 * dq2 + dq2**2), k * dq1**2])
        s12 = jnp.sin(q1 + q2)
        gravity = self.gravity * jnp.array(
            [
                (self.m1 + self.m2) * self.l1 * jnp.sin(q1) + self.m2 * self.l2 * s12,
                self.m2 * self.l2 * s12,
            ]
        )
        dq = x[2:]
        ddq = jnp.linalg.solve(
            self._mass_matrix(x[:2]), -coriolis - self.b * dq - gravity
        )
        return jnp.concatenate([dq, ddq])

    def g(self, x: Array) -> Array:
        return jnp.concatenate(
            [jnp.zeros((2, 2)), jnp.linalg.inv(self._mass_matrix(x[:2]))]
        )

    def h(self, x: Array) -> Array:
        return x[:2]


class Unicycle(AbstractControlAffine):
    r"""Kinematic unicycle observed at a point ahead of its wheel axle.

    .. math::

        p_x' &= v \cos θ \\
        p_y' &= v \sin θ \\
        θ'   &= ω \\
        y    &= (p_x + d \cos θ, p_y + d \sin θ)

    The inputs are the forward speed :math:`v` and turn rate :math:`ω`. The decoupling
    matrix has determinant :math:`d`: for :math:`d = 0`, i.e. observing the wheel axle,
    the system cannot be input-output linearized by static feedback.

    """

    offset: float = field(default=0.5)
    """Distance :math:`d` of the observed point ahead of the wheel axle."""

    initial_state: np.ndarray = static_field(default_factory=lambda: np.zeros(3))
    n_inputs: int = 2

    def f(self, x: Array) -> Array:
        return jnp.zeros(3)

    def g(self, x: Array) -> Array:
        theta = x[2]
        return jnp.array([[jnp.cos(theta), 0.0], [jnp.sin(theta), 0.0], [0.0, 1.0]])

    def h(self, x: Array) -> Array:
        px, py, theta = x
        return jnp.array(
            [px + self.offset * jnp.cos(theta), py + self.offset * jnp.sin(theta)]
        )


class LotkaVolterra(AbstractSystem):
    r"""The notorious predator-prey model.

    .. math::

        x_1' &= α x_1 - β x_1 x_2 \\
        x_2' &= δ x_1 x_2 - γ x_2 \\
        y &= [x_1, x_2]^T

    """

    # The values of parameters can be constrained by initializing them with the
    # `non_negative_field` and `boxed_field` functions
    alpha: float = boxed_field(0.0, jnp.inf, default=0.0)
    beta: float = boxed_field(0.0, jnp.inf, default=0.0)
    gamma: float = boxed_field(0.0, jnp.inf, default=0.0)
    delta: float = non_negative_field(default=0.0)  # same as boxed_field(0, jnp.inf)

    initial_state: np.ndarray = static_field(default_factory=lambda: np.ones(2) * 0.5)

    # Systems without inputs should set n_inputs to zero.
    n_inputs: int = 0

    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        x, y = x
        return jnp.array(
            [self.alpha * x - self.beta * x * y, self.delta * x * y - self.gamma * y]
        )


# We can also subclass already defined systems to further change their behaviour.
class LotkaVolterraWithTrainableInitialState(LotkaVolterra):
    # We can release parameter constraints with `field`. This will remove
    # the metadata on the corresponding field, indcating that this parameter is
    # unconstrained.
    alpha: float = field(default=1.0)

    # In constrast, the following line will not change the constraint on the parameter,
    # only its default value. The metadata of the field is unchanged.
    beta = 1.0

    # Here we redeclare the initial_state field to be trainable. When default values
    # with the field functions are set to mutable values (which includes
    # jax.Array), one must use the `default_factory` argument.
    initial_state: Array = field(default_factory=lambda: jnp.ones(2) * 0.5)

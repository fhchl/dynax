import diffrax as dfx
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
from scipy.signal import dlsim, dlti

from dynax import (
    AbstractControlAffine,
    AbstractSystem,
    Flow,
    LinearSystem,
    Map,
    spline_it,
)
from dynax.custom_types import Array, FloatScalarLike
from dynax.example_models import SpringMassDamper
from dynax.system import static_field


class SecondOrder(AbstractSystem):
    """Second-order, linear system with constant coefficients."""

    b: float
    c: float

    initial_state: Array = static_field(default_factory=lambda: jnp.zeros(2))
    n_inputs: int | str = static_field(default=0)

    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        """ddx + b dx + c x = u as first order with x1=x and x2=dx."""
        x1, x2 = x
        dx1 = x2
        dx2 = -self.b * x2 - self.c * x1
        return jnp.array([dx1, dx2])

    def output(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        x1, _ = x
        return x1


def test_forward_model_crit_damp():
    b = 2
    c = 1  # critical damping as b**2 == 4*c
    sys = SecondOrder(b, c)

    def x(t, x0, dx0):
        """Solution to critically damped linear second-order system."""
        C2 = x0
        C1 = b / 2 * C2
        return np.exp(-b * t / 2) * (C1 * t + C2)

    x0 = jnp.array([1, 0])  # x(t=0)=1, dx(t=0)=0
    t = jnp.linspace(0, 1)
    model = Flow(sys, stepsize_controller=dfx.PIDController(rtol=1e-7, atol=1e-9))
    x_pred = model(t, initial_state=x0)[1]
    x_true = x(t, *x0)
    assert np.allclose(x_true, x_pred)


def test_forward_model_lin_sys():
    b = 2
    c = 1  # critical damping as b**2 == 4*c
    uconst = 1

    A = jnp.array([[0, 1], [-c, -b]])
    B = jnp.array([[0], [1]])
    C = jnp.array([[1, 0]])
    D = jnp.zeros((1, 1))
    sys = LinearSystem(A, B, C, D)  # type: ignore[call-arg]

    def x(t, x0, dx0, uconst):
        """Solution to critically damped linear second-order system."""
        C2 = x0 - uconst / c
        C1 = b / 2 * C2
        return np.exp(-b * t / 2) * (C1 * t + C2) + uconst / c

    x0 = jnp.array([1, 0])  # x(t=0)=1, dx(t=0)=0
    t = jnp.linspace(0, 1)
    u = jnp.ones(t.shape + (1,)) * uconst
    model = Flow(sys, stepsize_controller=dfx.PIDController(rtol=1e-7, atol=1e-9))
    x_pred = model(t, u, initial_state=x0)[1]
    x_true = x(t, x0[0], x0[1], uconst)
    assert np.allclose(x_true, x_pred)


def test_discrete_forward_model():
    b = 2
    c = 1
    t = jnp.arange(50)
    u = jnp.arange(50)[:, None]  # single input
    x0 = jnp.array([1.0, 0.0])
    A = jnp.array([[0, 1], [-c, -b]])
    B = jnp.array([[0], [1]])
    C = jnp.array([[1, 0]])
    D = jnp.zeros((1, 1))
    # test just input
    sys = LinearSystem(A, B, C, D)  # type: ignore[call-arg]
    model = Map(sys)
    x, y = model(u=u, initial_state=x0)  # ours
    scipy_sys = dlti(A, B, C, D)
    _, scipy_y, scipy_x = dlsim(scipy_sys, u, x0=x0)  # type: ignore[misc]
    npt.assert_array_equal(y, scipy_y)
    npt.assert_array_equal(x, scipy_x)
    # test input and time (results should be same)
    x, y = model(u=u, t=t, initial_state=x0)
    scipy_t, scipy_y, scipy_x = dlsim(scipy_sys, u, x0=x0, t=t)  # type: ignore[misc]
    npt.assert_array_equal(y, scipy_y)
    npt.assert_array_equal(x, scipy_x)


def test_initial_state():
    class Sys(AbstractSystem):
        initial_state: Array = static_field(default_factory=lambda: jnp.array(1.0))
        n_inputs: int | str = static_field(default="scalar")

        def vector_field(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            return x * 0.1 + (u if u is not None else jnp.zeros(()))

    t = jnp.arange(5)
    u = jnp.zeros(5)
    x, y = Flow(Sys())(t, u)


def test_constant_step_size_is_independent_of_time_offset():
    t = jnp.linspace(0, 5, 200)
    u = jnp.sin(t)
    model = Flow(SpringMassDamper(1.0, 2.0, 30.0))
    x, _ = model(t, u)
    x_shifted, _ = model(t + 10, u)
    npt.assert_allclose(x_shifted, x, atol=1e-8)


def test_feedthrough_is_independent_of_input_type():
    t = jnp.linspace(0, 1, 50)
    u = jnp.sin(2 * np.pi * t)
    sys = LinearSystem(
        jnp.array([[-1.0]]), jnp.array([1.0]), jnp.array([[1.0]]), jnp.array([2.0])
    )  # type: ignore[call-arg]
    model = Flow(sys)
    x, y = model(t, u)
    npt.assert_allclose(y, x + 2 * u[:, None])
    _, y_ucoeffs = model(t, ucoeffs=dfx.backward_hermite_coefficients(t, u))
    npt.assert_allclose(y_ucoeffs, y, atol=1e-12)
    _, y_ufun = model(t, ufun=spline_it(t, u))
    npt.assert_allclose(y_ufun, y, atol=1e-12)


def test_control_affine_output_shape_with_multiple_inputs():
    class TwoInputs(AbstractControlAffine):
        initial_state: Array = static_field(default_factory=lambda: jnp.zeros(1))
        n_inputs: int | str = static_field(default=2)

        def f(self, x: Array) -> Array:
            return -x

        def g(self, x: Array) -> Array:
            return jnp.ones((1, 2))

    t = jnp.linspace(0, 1, 10)
    _, y = Flow(TwoInputs())(t, jnp.ones((10, 2)))
    assert y.shape == (10, 1)


def test_discrete_model_with_time_and_several_inputs():
    A, B, C, D = 0.5 * jnp.eye(2), jnp.eye(2), jnp.eye(2), jnp.zeros((2, 2))
    model = Map(LinearSystem(A, B, C, D))  # type: ignore[call-arg]
    u = jnp.arange(20.0).reshape(10, 2)
    x, y = model(u=u)
    x_t, y_t = model(jnp.arange(10), u)
    npt.assert_array_equal(x_t, x)
    npt.assert_array_equal(y_t, y)
    npt.assert_allclose(x[1:], 0.5 * x[:-1] + u[:-1])

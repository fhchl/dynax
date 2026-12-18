import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from diffrax import Kvaerno5, PIDController
from scipy.optimize import curve_fit

from dynax import (
    AbstractSystem,
    estimation,
    fit_csd_matching,
    fit_least_squares,
    fit_multiple_shooting,
    Flow,
    LinearSystem,
    Map,
    trainable,
    transfer_function,
)
from dynax.custom_types import Array, FloatScalarLike
from dynax.estimation import (
    _compute_covariance,
    _least_squares,
    _nonzero_std,
    _ObservedSystem,
    _observer_gain,
    estimate_spectra,
    ravel_and_bounds,
)
from dynax.example_models import LotkaVolterra, NonlinearDrag, SpringMassDamper
from dynax.util import multitone


@pytest.mark.parametrize("outputs", [(0,), (0, 1)])
def test_fit_least_squares(outputs):
    # data
    t = jnp.linspace(0, 1, 100)
    u = jnp.array(
        0.1 * np.sin(1 * 2 * np.pi * t)
        + np.sin(0.1 * 2 * np.pi * t)
        + np.sin(10 * 2 * np.pi * t)
    )
    true_model = Flow(
        NonlinearDrag(1.0, 2.0, 3.0, 4.0, outputs),
    )
    _, y_true = true_model(t, u)
    # fit
    init_model = Flow(NonlinearDrag(1.0, 2.0, 3.0, 4.0, outputs))
    pred_model = fit_least_squares(init_model, t, y_true, u, verbose=2).result
    # check result
    _, y_pred = pred_model(t, u)
    npt.assert_allclose(y_pred, y_true, rtol=1e-02, atol=1e-04)
    assert eqx.tree_equal(pred_model, true_model, rtol=1e-02, atol=1e-04)


def test_fit_least_squares_on_batch():
    # data
    t = jnp.linspace(0, 1, 100)
    us = jnp.stack(
        (
            np.sin(1 * 2 * np.pi * t),
            np.sin(0.1 * 2 * np.pi * t),
            np.sin(10 * 2 * np.pi * t),
        ),
        axis=0,
    )
    ts = jnp.repeat(t[None], us.shape[0], axis=0)
    true_model = Flow(
        NonlinearDrag(1.0, 2.0, 3.0, 4.0),
    )
    _, ys = jax.vmap(true_model)(ts, us)
    # fit
    init_model = Flow(
        NonlinearDrag(1.0, 2.0, 3.0, 4.0),
    )
    pred_model = fit_least_squares(init_model, ts, ys, us, batched=True).result
    # check result
    _, ys_pred = jax.vmap(pred_model)(ts, us)
    npt.assert_allclose(ys_pred, ys, rtol=1e-02, atol=1e-04)
    assert eqx.tree_equal(pred_model, true_model, rtol=1e-02, atol=1e-04)


def test_can_compute_jacfwd_with_implicit_methods():
    # don't get caught by https://github.com/patrick-kidger/diffrax/issues/135
    t = jnp.linspace(0, 1, 10)
    x0 = jnp.array([1.0, 0.0])

    def fun(m, r, k, x0=x0, t=t):
        model = Flow(
            SpringMassDamper(m, r, k),
            solver=Kvaerno5(),
            stepsize_controller=PIDController(atol=1e-6, rtol=1e-3),
        )
        x_true, _ = model(t, u=jnp.zeros_like(t), initial_state=x0)
        return x_true

    jac = jax.jacfwd(fun, argnums=(0, 1, 2))
    jac(1.0, 2.0, 3.0)


def test_fit_with_bounded_parameters():
    # data
    t = jnp.linspace(0, 1, 100)
    true_model = Flow(
        LotkaVolterra(alpha=2 / 3, beta=4 / 3, gamma=1.0, delta=1.0),
        stepsize_controller=PIDController(rtol=1e-5, atol=1e-7),
    )
    x_true, _ = true_model(t)
    # fit
    init_model = Flow(
        LotkaVolterra(alpha=1.0, beta=1.0, gamma=1.5, delta=2.0),
        stepsize_controller=PIDController(rtol=1e-5, atol=1e-7),
    )
    pred_model = fit_least_squares(init_model, t, x_true).result
    # check result
    x_pred, _ = pred_model(t)
    npt.assert_allclose(x_pred, x_true, rtol=1e-02, atol=1e-04)
    assert eqx.tree_equal(pred_model, true_model, rtol=1e-02, atol=1e-04)


def test_fit_with_bounded_parameters_and_ndarrays():
    # model
    class LotkaVolterraBounded(AbstractSystem):
        alpha: float = trainable()
        beta: float = trainable()
        delta_gamma: Array = trainable(lower=0.0)

        initial_state: Array = eqx.field(default_factory=lambda: jnp.array((0.5, 0.5)))
        n_inputs = 0

        def vector_field(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            x, y = x
            gamma, delta = self.delta_gamma
            return jnp.array(
                [self.alpha * x - self.beta * x * y, delta * x * y - gamma * y]
            )

    # data
    t = jnp.linspace(0, 1, 100)
    true_model = Flow(
        LotkaVolterraBounded(
            alpha=2 / 3, beta=4 / 3, delta_gamma=jnp.array([1.0, 1.0])
        ),
        stepsize_controller=PIDController(rtol=1e-5, atol=1e-7),
    )
    x_true, _ = true_model(t)
    # fit
    init_model = Flow(
        LotkaVolterraBounded(alpha=1.0, beta=1.0, delta_gamma=jnp.array([1.5, 2])),
        stepsize_controller=PIDController(rtol=1e-5, atol=1e-7),
    )
    pred_model = fit_least_squares(init_model, t, x_true).result
    # check result
    x_pred, _ = pred_model(t)
    assert eqx.tree_equal(pred_model, true_model, rtol=1e-02, atol=1e-04)
    npt.assert_allclose(x_pred, x_true, rtol=1e-02, atol=1e-04)


@pytest.mark.parametrize("num_shots", [1, 2, 3])
def test_fit_multiple_shooting_with_input(num_shots):
    # data
    t = jnp.linspace(0, 1, 200)
    u = jnp.sin(1 * 2 * np.pi * t)
    true_model = Flow(SpringMassDamper(1.0, 2.0, 3.0))
    x_true, _ = true_model(t, u)
    # fit
    init_model = Flow(SpringMassDamper(1.0, 1.0, 1.0))
    pred_model = fit_multiple_shooting(
        init_model,
        t,
        x_true,
        u,
        continuity_penalty=1,
        num_shots=num_shots,
        verbose=2,
    ).result
    # check result
    x_pred, _ = pred_model(t, u)
    npt.assert_allclose(x_pred, x_true, rtol=1e-02, atol=1e-04)
    assert eqx.tree_equal(pred_model, true_model, rtol=1e-02, atol=1e-04)


@pytest.mark.parametrize("num_shots", [1, 2, 3])
def test_fit_multiple_shooting_without_input(num_shots):
    # data
    t = jnp.linspace(0, 1, 200)
    true_model = Flow(
        LotkaVolterra(alpha=2 / 3, beta=4 / 3, gamma=1.0, delta=1.0),
        stepsize_controller=PIDController(rtol=1e-3, atol=1e-6),
    )
    x_true, _ = true_model(t)
    # fit
    init_model = Flow(
        LotkaVolterra(alpha=1.0, beta=1.0, gamma=1.5, delta=2.0),
        stepsize_controller=PIDController(rtol=1e-3, atol=1e-6),
    )
    pred_model = fit_multiple_shooting(
        init_model, t, x_true, num_shots=num_shots, continuity_penalty=1
    ).result
    # check result
    x_pred, _ = pred_model(t)
    npt.assert_allclose(x_pred, x_true, atol=1e-3, rtol=1e-3)
    assert eqx.tree_equal(
        pred_model,
        true_model,
        atol=1e-2,
        rtol=1e-2,
    )


def test_transfer_function():
    sys = SpringMassDamper(1.0, 1.0, 1.0)
    sr = 100
    f = jnp.linspace(0, sr / 2, 100)
    s = 2 * np.pi * f * 1j
    H = jax.vmap(transfer_function(sys))(s)[:, 0]
    H_true = 1 / (sys.m * s**2 + sys.r * s + sys.k)
    npt.assert_array_almost_equal(H, H_true)


# FIXME: this test fails in jax>0.4.23 when run with others, but succeeds alone ...
def test_csd_matching():
    np.random.seed(123)
    # model
    sys = SpringMassDamper(1.0, 1.0, 1.0)
    model = Flow(sys, stepsize_controller=PIDController(rtol=1e-4, atol=1e-6))
    # input
    duration = 1000
    sr = 50
    t = np.arange(int(duration * sr)) / sr
    u = np.random.normal(size=len(t))
    # output
    _, y = model(jnp.asarray(t), jnp.asarray(u))
    # fit
    f, Syu, Suu = estimate_spectra(u, y, sr, nperseg=1024)
    fitted_sys = fit_csd_matching(sys, f, Syu, Suu, verbose=1).result

    # poor fit due to random input signal that requires windowing
    assert eqx.tree_equal(
        fitted_sys,
        sys,
        rtol=1e-1,
        atol=1e-1,
    )


def test_csd_matching_multitone():
    np.random.seed(123)
    # model
    sys = SpringMassDamper(1.0, 1.0, 1.0)
    model = Flow(sys, stepsize_controller=PIDController(rtol=1e-6, atol=1e-6))
    # input
    nperseg = 1024
    segs = 10
    num_total_samples = nperseg * segs
    sr = 50
    t = jnp.arange(num_total_samples) / sr
    u = jnp.tile(multitone(nperseg, num_tones=nperseg // 2), segs)
    # output
    _, y = model(t, u)
    # fit
    warmup_seps = 5
    warmup = warmup_seps * nperseg
    f, Syu, Suu = estimate_spectra(
        u[warmup:], y[warmup:], sr, nperseg=nperseg, window="boxcar", noverlap=0
    )
    fitted_sys = fit_csd_matching(sys, f, Syu, Suu, verbose=1).result

    # good fit with much less data!
    assert eqx.tree_equal(
        fitted_sys,
        sys,
        rtol=1e-2,
        atol=1e-2,
    )


def test_estimate_initial_state():
    class NonlinearDragFreeInitialState(NonlinearDrag):
        initial_state: Array = trainable(init=False)

        def __post_init__(self):
            self.initial_state = jnp.zeros(2)

    # data
    t = np.linspace(0, 2, 200)
    u = (
        np.sin(1 * 2 * np.pi * t)
        + np.sin(0.1 * 2 * np.pi * t)
        + np.sin(10 * 2 * np.pi * t)
    )

    # True model has nonzero initial state
    true_initial_state = jnp.array([1.0, 0.5])
    true_model = Flow(
        NonlinearDragFreeInitialState(
            1.0,
            2.0,
            3.0,
            4.0,
            outputs=(0, 1),
        )
    )
    true_model = eqx.tree_at(
        lambda t: t.system.initial_state, true_model, true_initial_state
    )
    _, y_true = true_model(jnp.asarray(t), jnp.asarray(u), true_initial_state)

    # fit
    init_model = Flow(
        NonlinearDragFreeInitialState(
            1.0,
            1.0,
            1.0,
            1.0,
            outputs=(0, 1),
        )
    )
    pred_model = fit_least_squares(init_model, t, y_true, u=u).result

    # check result
    _, y_pred = pred_model(jnp.asarray(t), jnp.asarray(u))
    npt.assert_allclose(y_pred, y_true, rtol=1e-02, atol=1e-04)
    npt.assert_allclose(
        pred_model.system.initial_state,
        true_initial_state,
        rtol=1e-02,
        atol=1e-04,
    )


@pytest.mark.parametrize("fit", [fit_least_squares, fit_multiple_shooting])
def test_fit_raises_on_output_shape_mismatch(fit):
    t = jnp.linspace(0, 1, 50)
    u = jnp.sin(2 * np.pi * t)
    model = Flow(NonlinearDrag(1.0, 2.0, 3.0, 4.0))
    _, y = model(t, u)  # has shape (50, 1)
    with pytest.raises(ValueError, match="model output has shape"):
        fit(model, t, y[:, 0], u)


@pytest.mark.parametrize("absolute_sigma", [True, False])
@pytest.mark.parametrize("verbose_mse", [True, False])
@pytest.mark.parametrize("x_scale", [True, False])
def test_covariance_matches_scipy(absolute_sigma, verbose_mse, x_scale):
    rng = np.random.default_rng(0)
    t = np.linspace(0, 5, 200)
    u = rng.normal(size=len(t))
    _, y = Flow(SpringMassDamper(1.0, 2.0, 30.0))(t, u)
    sigma = 0.01
    y = np.asarray(y) + sigma * rng.normal(size=y.shape)
    p0 = (1.5, 1.0, 20.0)

    @jax.jit
    def simulate(m, r, k):
        return Flow(SpringMassDamper(m, r, k))(t, u)[1].reshape(-1)

    _, pcov = curve_fit(
        lambda _, *p: np.asarray(simulate(*p)),
        t,
        y.reshape(-1),
        p0,
        sigma=np.full(y.size, sigma),
        absolute_sigma=absolute_sigma,
    )
    res = fit_least_squares(
        Flow(SpringMassDamper(*p0)),
        t,
        y,
        u,
        sigma=sigma,
        absolute_sigma=absolute_sigma,
        verbose_mse=verbose_mse,
        x_scale=x_scale,
    )
    npt.assert_allclose(res.pcov, pcov, rtol=1e-2)
    npt.assert_allclose(res.cost, np.sum(res.fun**2) / 2)


def test_covariance_with_dominating_prior():
    t = np.linspace(0, 1, 50)
    u = np.sin(t)
    model = Flow(SpringMassDamper(1.0, 2.0, 30.0))
    _, y = model(t, u)
    reg_val = 10.0
    res = fit_least_squares(
        model,
        t,
        y,
        u,
        sigma=1e6,
        absolute_sigma=True,
        reg_val=reg_val,
        reg_bias="initial",
    )
    npt.assert_allclose(res.pcov, np.eye(3) / reg_val**2, atol=1e-8)


def test_covariance_of_badly_scaled_parameters():
    jac = np.random.default_rng(0).normal(size=(100, 2))
    scale = np.array([1.0, 1e-9])
    pcov = _compute_covariance(jac, 1.0, absolute_sigma=True)
    pcov_scaled = _compute_covariance(jac * scale, 1.0, absolute_sigma=True)
    npt.assert_allclose(pcov_scaled, pcov / np.outer(scale, scale))


def test_fit_multiple_shooting_time_varying():
    class TimeVarying(AbstractSystem):
        a: float = trainable()
        initial_state: Array = eqx.field(default_factory=lambda: jnp.ones(1))
        n_inputs = 0

        def vector_field(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            return -self.a * x + jnp.sin(t)

    t = jnp.linspace(0, 5, 199)
    _, y = Flow(TimeVarying(1.0))(t)
    res = fit_multiple_shooting(
        Flow(TimeVarying(1.5)), t, y, num_shots=3, continuity_penalty=1
    )
    npt.assert_allclose(res.result.system.a, 1.0, rtol=1e-3)


@pytest.mark.parametrize("init", [(1, 1.0, 20.0), (1, 1, 20)])
def test_fit_integer_parameters(init):
    t = jnp.linspace(0, 5, 200)
    u = jnp.sin(t) + jnp.sin(7 * t)
    _, y = Flow(SpringMassDamper(1.6, 2.0, 30.0))(t, u)
    res = fit_least_squares(Flow(SpringMassDamper(*init)), t, y, u)
    npt.assert_allclose(res.x, [1.6, 2.0, 30.0], rtol=1e-3)


def test_fit_linear_system_with_integer_matrices():
    t = jnp.linspace(0, 5, 200)
    u = jnp.sin(t)
    B, C, D = jnp.array([1]), jnp.array([[1]]), jnp.array([0])
    _, y = Flow(LinearSystem(jnp.array([[-1.5]]), B, C, D))(t, u)  # type: ignore[call-arg]
    init_model = Flow(LinearSystem(jnp.array([[-1]]), B, C, D))  # type: ignore[call-arg]
    res = fit_least_squares(init_model, t, y, u)
    npt.assert_allclose(res.result.system.A, [[-1.5]], rtol=1e-3)


@pytest.mark.parametrize("correlated", [True, False])
@pytest.mark.parametrize("n_outputs", ["scalar", 1, 2])
def test_csd_matching_multiple_inputs(correlated, n_outputs):
    class TwoInputs(AbstractSystem):
        a: float = trainable()
        b: float = trainable()
        initial_state: Array = eqx.field(default_factory=lambda: jnp.zeros(2))
        n_inputs = 2

        def vector_field(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            assert u is not None
            return jnp.array(
                [-self.a * x[0] + u[0] + 0.5 * u[1], -self.b * x[1] + u[1]]
            )

        def output(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            if n_outputs == "scalar":
                return x[0] + x[1]
            elif n_outputs == 1:
                return x[:1] + x[1:]
            return x

    # Periodic signals without leakage
    nperseg, sr = 1024, 50
    rng = np.random.default_rng(0)
    u = rng.normal(size=(nperseg, 2)) * [1, 5]
    if correlated:
        u[:, 0] += u[:, 1]
    u = np.tile(u, (4, 1))
    t = np.arange(len(u)) / sr
    _, y = Flow(TwoInputs(2.0, 3.0))(t, u)
    f, Syu, Suu = estimate_spectra(
        u[nperseg:], y[nperseg:], sr, nperseg=nperseg, window="boxcar", noverlap=0
    )
    assert Suu.shape == (len(f), 2, 2)
    npt.assert_allclose(Suu, np.conj(np.swapaxes(Suu, 1, 2)), atol=1e-12)
    res = fit_csd_matching(TwoInputs(1.0, 1.0), f, Syu, Suu)
    npt.assert_allclose(res.x, [2.0, 3.0], rtol=2e-2)


def test_csd_matching_accepts_diagonal_of_uncorrelated_inputs():
    A, B = jnp.diag(jnp.array([-2.0, -3.0])), jnp.eye(2)
    sys = LinearSystem(A, B, jnp.ones((1, 2)), jnp.zeros((1, 2)))  # type: ignore[call-arg]
    f = np.linspace(0.1, 5, 50)
    Suu = np.stack((np.ones(50), np.full(50, 25.0)), axis=1)
    Syu = jax.vmap(transfer_function(sys))(2j * np.pi * f) * Suu[:, None, :]
    res = fit_csd_matching(sys, f, Syu, Suu, max_nfev=1)
    npt.assert_allclose(res.fun, 0, atol=1e-12)


@pytest.mark.parametrize("kwargs", [{}, {"f_scale": 3.0}])
def test_verbose_mse_does_not_change_robust_fit(kwargs):
    rng = np.random.default_rng(0)
    t = np.linspace(0, 5, 200)
    u = rng.normal(size=len(t))
    _, y = Flow(SpringMassDamper(1.0, 2.0, 30.0))(t, u)
    y = np.asarray(y) + 0.01 * rng.normal(size=y.shape)
    y[::10] += 1  # outliers
    init_model = Flow(SpringMassDamper(1.5, 1.0, 20.0))
    res, res_mse = (
        fit_least_squares(
            init_model,
            t,
            y,
            u,
            sigma=0.01,
            loss="soft_l1",
            verbose_mse=verbose_mse,
            xtol=1e-12,
            ftol=1e-12,
            **kwargs,
        )
        for verbose_mse in (False, True)
    )
    npt.assert_allclose(res_mse.x, res.x, rtol=1e-4)
    npt.assert_allclose(res_mse.cost, res.cost, rtol=1e-6)


@pytest.mark.parametrize("num_samples, num_shots", [(20, 5), (25, 10), (20, 19)])
def test_fit_multiple_shooting_segments(num_samples, num_shots):
    t = jnp.linspace(0, 1, num_samples)
    u = jnp.sin(t)
    model = Flow(SpringMassDamper(1.0, 2.0, 3.0))
    _, y = model(t, u)
    res = fit_multiple_shooting(model, t, y, u, num_shots=num_shots, max_nfev=1)
    assert len(res.ts) == len(res.x0s) == num_shots
    # segments are connected and only an incomplete segment is dropped
    npt.assert_array_equal(res.ts[1:, 0], res.ts[:-1, -1])
    assert num_samples - len(np.unique(res.ts)) < num_shots


@pytest.mark.parametrize("num_shots", [0, 20])
def test_fit_multiple_shooting_raises_on_invalid_num_shots(num_shots):
    t = jnp.linspace(0, 1, 20)
    model = Flow(LotkaVolterra(alpha=1.0, beta=1.0, gamma=1.5, delta=2.0))
    _, y = model(t)
    with pytest.raises(ValueError, match="num_shots must be"):
        fit_multiple_shooting(model, t, y, num_shots=num_shots)


def test_fit_with_arrays_in_stepsize_controller():
    t = jnp.linspace(0, 1, 50)
    controller = PIDController(rtol=1e-5, atol=1e-7, step_ts=jnp.array([0.25, 0.5]))
    true_model = Flow(
        LotkaVolterra(alpha=2 / 3, beta=4 / 3, gamma=1.0, delta=1.0),
        stepsize_controller=controller,
    )
    _, y = true_model(t)
    init_model = Flow(
        LotkaVolterra(alpha=1.0, beta=1.0, gamma=1.5, delta=2.0),
        stepsize_controller=controller,
    )
    res = fit_least_squares(init_model, t, y)
    npt.assert_allclose(res.x, [2 / 3, 4 / 3, 1.0, 1.0], rtol=1e-2)


def test_fit_without_trainable_parameters_raises():
    class Plain(AbstractSystem):
        a: Array
        initial_state: Array = eqx.field(default_factory=lambda: jnp.ones(1))
        n_inputs = 0

        def vector_field(self, x, u=None, t=None):
            return -self.a * x

    t = jnp.linspace(0, 1, 10)
    with pytest.raises(ValueError, match="no trainable parameters"):
        fit_least_squares(Flow(Plain(jnp.array(1.0))), t, jnp.ones((10, 1)))


def test_fit_with_prng_key_in_model():
    class Noisy(AbstractSystem):
        a: Array = trainable()
        key: Array = eqx.field(default_factory=lambda: jax.random.key(0))
        initial_state: Array = eqx.field(default_factory=lambda: jnp.ones(1))
        n_inputs = 0

        def vector_field(self, x, u=None, t=None):
            return -self.a * x

    t = jnp.linspace(0, 1, 20)
    _, y = Flow(Noisy(jnp.array(2.0)))(t)
    res = fit_least_squares(Flow(Noisy(jnp.array(1.0))), t, y)
    npt.assert_allclose(res.x, [2.0], rtol=1e-4)


def test_bounds_of_nested_parameters():
    class Gain(eqx.Module):
        free: Array = trainable()
        positive: Array = trainable(lower=0.0)

    class Nested(eqx.Module):
        params: dict = trainable()
        boxed: Array = trainable(lower=-1.0, upper=2.0)
        gains: tuple = ()

    module = Nested(
        params={"b": jnp.zeros(2), "a": [Gain(1.0, 2.0)]},
        boxed=jnp.ones((2, 1)),
        gains=(Gain(jnp.ones(2), 4.0), None),
    )
    params, (lower, upper), _ = ravel_and_bounds(module)
    inf = np.inf
    # order: a.free, a.positive, b, boxed, gains.free, gains.positive
    npt.assert_array_equal(params, [1, 2, 0, 0, 1, 1, 1, 1, 4])
    npt.assert_array_equal(lower, [-inf, 0, -inf, -inf, -1, -1, -inf, -inf, 0])
    npt.assert_array_equal(upper, [inf, inf, inf, inf, 2, 2, inf, inf, inf])


def test_fit_neural_network():
    class NeuralODE(AbstractSystem):
        net: eqx.nn.MLP = trainable()
        initial_state: Array = eqx.field(default_factory=lambda: jnp.ones(1))
        n_inputs = 0

        def vector_field(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            return self.net(x)

    t = jnp.linspace(0, 1, 50)
    y = jnp.exp(-2 * t)[:, None]
    net = eqx.nn.MLP(1, 1, 4, 1, activation=jnp.tanh, key=jax.random.key(0))
    res = fit_least_squares(Flow(NeuralODE(net)), t, y)
    assert len(res.key_paths) == len(res.x)
    assert res.nmse < 1e-4


def test_batched_error_metrics():
    t = jnp.linspace(0, 1, 50)
    ts = jnp.stack((t, t, t))
    us = jnp.stack((jnp.sin(t), jnp.cos(t), t))
    model = Flow(SpringMassDamper(1.0, 2.0, 3.0))
    _, ys = jax.vmap(model)(ts, us)
    ys = ys + 0.1 * np.random.default_rng(0).normal(size=ys.shape)
    res = fit_least_squares(model, ts, ys, us, batched=True)
    mse = np.mean((ys - res.y_pred) ** 2, axis=(0, 1))
    assert mse.shape == (2,)
    npt.assert_allclose(res.mse, mse)
    npt.assert_allclose(res.nmse, mse / np.mean(ys**2, axis=(0, 1)))
    npt.assert_allclose(res.nrmse, np.sqrt(res.nmse))


@pytest.mark.parametrize("fit", [fit_least_squares, fit_multiple_shooting])
def test_fit_recovers_from_solver_failure(fit):
    class Decay(AbstractSystem):
        a: float = trainable()
        initial_state: Array = eqx.field(default_factory=lambda: jnp.ones(1))
        n_inputs = 0

        def vector_field(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            return -jnp.exp(20 * self.a - 26) * x

    t = jnp.linspace(0, 1, 20)
    stepsize_controller = PIDController(rtol=1e-6, atol=1e-8)
    _, y = Flow(Decay(1.3), stepsize_controller=stepsize_controller)(t)
    # The first trial step makes the system so stiff that `max_steps` is reached.
    init_model = Flow(Decay(1.0), stepsize_controller=stepsize_controller)
    res = fit(init_model, t, y)
    npt.assert_allclose(res.result.system.a, 1.3, rtol=1e-3)


def test_covariance_of_unidentifiable_parameters():
    jac = np.random.default_rng(0).normal(size=(100, 4))
    pcov_identifiable = _compute_covariance(jac[:, :1], 1.0, absolute_sigma=False)
    jac[:, 0] -= jac[:, 1:] @ np.linalg.lstsq(jac[:, 1:], jac[:, 0])[0]
    jac[:, 2] = 0  # no influence
    jac[:, 3] = -2 * jac[:, 1]  # only a linear combination is identifiable
    with pytest.warns(UserWarning, match=r"indices \[1, 2, 3\]"):
        pcov = _compute_covariance(jac, 1.0, absolute_sigma=True)
    npt.assert_allclose(pcov[0, 0], 1 / np.sum(jac[:, 0] ** 2))
    assert np.isinf(pcov[1:]).all() and np.isinf(pcov[:, 1:]).all()
    assert np.isfinite(pcov_identifiable).all()
    # no NaNs for a perfect fit
    with pytest.warns(UserWarning):
        pcov = _compute_covariance(jac, 0.0, absolute_sigma=False)
    assert not np.isnan(pcov).any()


def test_continuity_loss_does_not_depend_on_spread_of_states(monkeypatch):
    captured = {}

    def capture(fun, init_params, *args, **kwargs):
        captured.update(fun=fun, init_params=init_params)
        return _least_squares(fun, init_params, *args, **kwargs)

    monkeypatch.setattr(estimation, "_least_squares", capture)
    t = jnp.linspace(0, 1, 51)
    u = jnp.sin(5 * t)
    model = Flow(SpringMassDamper(1.0, 2.0, 3.0))
    _, y = model(t, u)
    fit_multiple_shooting(model, t, y, u, num_shots=2, max_nfev=1)
    # The system is linear, so the residuals must be linear in the segment states.
    fun, params = captured["fun"], captured["init_params"]
    step = jnp.zeros_like(params).at[0].set(1.0)
    res, res1, res2 = (fun(params + i * step) for i in range(3))
    npt.assert_allclose(res2 - res, 2 * (res1 - res), atol=1e-10)


def test_fit_multiple_shooting_with_unstable_initial_model():
    t = jnp.linspace(0, 20, 201)
    u = jnp.sin(t) + jnp.sin(3 * t)
    true_model = Flow(SpringMassDamper(1.0, 2.0, 3.0))
    _, y = true_model(t, u)
    init_model = Flow(SpringMassDamper(1.0, -3.0, 1.0))
    _, y_init = init_model(t, u)
    assert jnp.max(jnp.abs(y_init)) > 1e10
    res = fit_multiple_shooting(init_model, t, y, u, num_shots=10, continuity_penalty=1)
    npt.assert_allclose(res.x[-3:], [1.0, 2.0, 3.0], rtol=1e-3)


@pytest.mark.parametrize("state_scale", [None, np.array([2.0, 3.0])])
@pytest.mark.parametrize("num_shots", [1, 4])
def test_multiple_shooting_cost_is_mean_squared_error(num_shots, state_scale):
    t = jnp.linspace(0, 10, 101)
    model = Flow(SpringMassDamper(1.0, 2.0, 3.0))
    u = jnp.sin(t)
    _, y = model(t, u)
    y = y + 0.1 * np.random.default_rng(0).normal(size=y.shape)
    res = fit_multiple_shooting(
        model,
        t,
        y,
        u,
        num_shots=num_shots,
        continuity_penalty=0.5,
        state_scale=state_scale,
        max_nfev=1,
    )
    xs, ys_pred = jax.vmap(model)(res.ts, res.us, res.x0s)
    ys = jnp.interp(res.ts, t, y[:, 0]), jnp.interp(res.ts, t, y[:, 1])
    cost = np.mean((jnp.stack(ys, axis=-1) - ys_pred) ** 2 / np.var(y, axis=0))
    if num_shots > 1:
        gaps = res.x0s[1:] - xs[:-1, -1]
        if state_scale is None:
            state_scale = np.std(xs, axis=(0, 1))
        cost += 0.5**2 * np.mean(gaps**2 / state_scale**2)
    npt.assert_allclose(res.cost, cost)


@pytest.mark.parametrize("constant", [0.0, 0.1])
@pytest.mark.parametrize("fit", [fit_least_squares, fit_multiple_shooting])
def test_fit_with_constant_state(fit, constant):
    class ConstantState(AbstractSystem):
        a: float = trainable()
        initial_state: Array = eqx.field(
            default_factory=lambda: jnp.array([1.0, constant])
        )
        n_inputs = 0

        def vector_field(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            return jnp.array([-self.a * x[0], 0.0])

    t = jnp.linspace(0, 1, 100)
    _, y = Flow(ConstantState(2.0))(t)
    kwargs = {"num_shots": 3} if fit is fit_multiple_shooting else {}
    res = fit(Flow(ConstantState(1.0)), t, y, **kwargs)
    npt.assert_allclose(res.result.system.a, 2.0, rtol=1e-3)


@pytest.mark.parametrize("kwargs", [{"verbose_mse": True}, {"x_scale": True}])
def test_fit_multiple_shooting_accepts_least_squares_options(kwargs):
    t = jnp.linspace(0, 1, 21)
    model = Flow(LotkaVolterra(alpha=1.0, beta=1.0, gamma=1.5, delta=2.0))
    _, y = model(t)
    res = fit_multiple_shooting(model, t, y, num_shots=2, max_nfev=1, **kwargs)
    assert np.isfinite(res.cost)


def test_covariance_of_ill_conditioned_parameters():
    x = np.linspace(0, 1, 100)
    jac = np.stack((x, x + 1e-7 * np.sin(30 * x)), axis=1)
    _, sv, vt = np.linalg.svd(jac, full_matrices=False)
    pcov_ref = (vt.T / sv**2) @ vt  # as in scipy's curve_fit
    pcov = _compute_covariance(jac, 1.0, absolute_sigma=True)
    npt.assert_allclose(pcov, pcov_ref, rtol=1e-6)


def test_covariance_with_fewer_residuals_than_parameters():
    jac = np.array([[1.0, 2.0, 0.0]])
    with pytest.warns(UserWarning, match=r"indices \[0, 1, 2\]"):
        pcov = _compute_covariance(jac, 0.0, absolute_sigma=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pcov = _compute_covariance(jac, 0.0, True, prior_sqrt_precision=np.eye(3))
    npt.assert_allclose(pcov, np.linalg.inv(jac.T @ jac + np.eye(3)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.int64])
@pytest.mark.parametrize("value, size", [(0.1, 1000), (1 / 3, 12345), (2, 10)])
def test_nonzero_std_of_constant(dtype, value, size):
    x = np.full((size, 3), value, dtype=dtype)
    x[:, 1] = np.arange(size) % 2
    if np.issubdtype(dtype, np.inexact):
        x[::3, 2] = np.nextafter(x[0, 2].real, 2 * x[0, 2].real)  # round-off noise
    npt.assert_allclose(_nonzero_std(x, axis=0), [1.0, 0.5, 1.0], rtol=1e-3)


def test_robust_loss_in_multiple_shooting_matches_least_squares():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 5, 200)
    u = rng.normal(size=len(t))
    _, y = Flow(SpringMassDamper(1.0, 2.0, 30.0))(t, u)
    y = np.asarray(y) + 0.01 * rng.normal(size=y.shape)
    y[::10] += 1  # outliers
    init_model = Flow(SpringMassDamper(1.5, 1.0, 20.0))
    kwargs = dict(loss="soft_l1", f_scale=0.1, xtol=1e-12, ftol=1e-12)
    res = fit_least_squares(init_model, t, y, u, **kwargs)
    res_ms = fit_multiple_shooting(init_model, t, y, u, num_shots=1, **kwargs)
    npt.assert_allclose(res_ms.x, res.x, rtol=1e-4)


@pytest.mark.parametrize("verbose_mse", [True, False])
def test_cost_of_robust_fit_without_regularization(verbose_mse):
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 50)
    u = rng.normal(size=len(t))
    _, y = Flow(SpringMassDamper(1.0, 2.0, 30.0))(t, u)
    y = np.asarray(y) + 0.1 * rng.normal(size=y.shape)
    model = Flow(SpringMassDamper(1.5, 1.0, 20.0))
    kwargs = dict(loss="huber", f_scale=0.5, verbose_mse=verbose_mse, max_nfev=3)
    res = fit_least_squares(model, t, y, u, **kwargs)
    res_reg = fit_least_squares(model, t, y, u, reg_val=1e-9, **kwargs)
    npt.assert_allclose(res_reg.cost, res.cost, rtol=1e-6)


def test_initial_state_of_linear_system_is_not_a_parameter():
    A, B, C, D = jnp.eye(2), jnp.ones((2, 1)), jnp.ones((1, 2)), jnp.zeros((1, 1))
    params, _, _ = ravel_and_bounds(Flow(LinearSystem(A, B, C, D)))  # type: ignore[call-arg]
    assert len(params) == A.size + B.size + C.size + D.size


@pytest.mark.parametrize("fit", [fit_least_squares, fit_multiple_shooting])
def test_fit_explains_failure_at_initial_parameters(fit):
    t = jnp.linspace(0, 1, 20)
    u = jnp.sin(t)
    model = Flow(SpringMassDamper(1.0, 2.0, 3.0))
    _, y = model(t, u)
    stiff_model = Flow(
        SpringMassDamper(1.0, 2.0, 1e12),
        stepsize_controller=PIDController(rtol=1e-8, atol=1e-10),
    )
    with pytest.raises(ValueError, match="initial parameters"):
        fit(stiff_model, t, y, u)


class DiscreteSystem(AbstractSystem):
    a: float = trainable()
    initial_state: Array = eqx.field(default_factory=lambda: jnp.zeros(2))
    n_inputs = "scalar"

    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        assert u is not None
        A = jnp.array([[self.a, 0.2], [-0.2, 0.8]])
        return A @ x + jnp.array([0.0, 1.0]) * u


@pytest.mark.parametrize("fit", [fit_least_squares, fit_multiple_shooting])
def test_fit_discrete_model(fit):
    t = jnp.arange(100)
    u = jnp.asarray(np.random.default_rng(0).normal(size=len(t)))
    _, y = Map(DiscreteSystem(0.9))(t, u)
    kwargs = {"num_shots": 3} if fit is fit_multiple_shooting else {}
    res = fit(Map(DiscreteSystem(0.5)), t, y, u, **kwargs)
    npt.assert_allclose(res.result.system.a, 0.9, rtol=1e-6)


def test_fit_discrete_model_on_batch():
    t = jnp.arange(20)
    us = jnp.stack((jnp.sin(t), jnp.cos(t)))
    ts = jnp.stack((t, t))
    _, ys = jax.vmap(Map(DiscreteSystem(0.9)))(ts, us)
    res = fit_least_squares(Map(DiscreteSystem(0.5)), ts, ys, us, batched=True)
    npt.assert_allclose(res.result.system.a, 0.9, rtol=1e-6)


def test_fit_multiple_shooting_with_initial_segment_states():
    t = jnp.linspace(0, 10, 101)
    model = Flow(LotkaVolterra(alpha=1.0, beta=1.0, gamma=1.5, delta=2.0))
    x, y = model(t)
    res = fit_multiple_shooting(model, t, y, num_shots=4, x0s=x[25:76:25], max_nfev=1)
    npt.assert_allclose(res.fun, 0, atol=1e-6)
    npt.assert_allclose(res.x0s, x[:76:25])
    with pytest.raises(ValueError, match="x0s must have shape"):
        fit_multiple_shooting(model, t, y, num_shots=4, x0s=x[:76:25])


def test_covariance_with_partial_regularization():
    t = np.linspace(0, 1, 50)
    u = np.sin(5 * t)
    model = Flow(SpringMassDamper(1.0, 2.0, 30.0))
    _, y = model(t, u)
    reg_val = np.array([10.0, 0.0, 1.0])
    res = fit_least_squares(
        model, t, y, u, sigma=0.1, absolute_sigma=True, reg_val=reg_val, max_nfev=1
    )
    expected = np.linalg.inv(res.jac.T @ res.jac + np.diag(reg_val**2))
    npt.assert_allclose(res.pcov, expected, rtol=1e-8)


@pytest.mark.parametrize("state_scale", [np.array([1.0, 0.0]), np.inf, np.ones(3)])
def test_fit_multiple_shooting_raises_on_invalid_state_scale(state_scale):
    t = jnp.linspace(0, 1, 21)
    model = Flow(LotkaVolterra(alpha=1.0, beta=1.0, gamma=1.5, delta=2.0))
    _, y = model(t)
    with pytest.raises(ValueError, match="state_scale|broadcast"):
        fit_multiple_shooting(model, t, y, num_shots=2, state_scale=state_scale)


def test_fits_of_similar_models_compile_once():
    # A new type, such that other tests can't have compiled the same fits before.
    class System(SpringMassDamper):
        pass

    num_compiled = 0

    def count(event, duration, **kwargs):
        nonlocal num_compiled
        num_compiled += event == "/jax/core/compile/backend_compile_duration"

    t = jnp.linspace(0, 1, 50)
    u = jnp.sin(t)
    f = np.linspace(0.1, 1, 20)
    data = []
    for k in (3.0, 4.0):
        true_model = Flow(System(1.0, 2.0, k))
        init_model = Flow(System(1.0, 2.0, k / 2))
        H = jax.vmap(transfer_function(true_model.system))(2j * np.pi * f)
        data.append((k, init_model, true_model(t, u)[1], H))

    jax.monitoring.register_event_duration_secs_listener(count)
    try:
        for fit in (
            lambda m, y, _: fit_least_squares(m, t, y, u, reg_val=1e-9),
            lambda m, y, _: fit_least_squares(m, t, y, u, observer_gains=[1.0]),
            lambda m, y, _: fit_multiple_shooting(m, t, y, u, num_shots=2),
            lambda m, _, H: fit_csd_matching(m.system, f, H, np.ones(len(f))),
        ):
            compiled = []
            for k, init_model, y, H in data:
                num_compiled = 0
                # The second fit must not use the data of the first.
                npt.assert_allclose(fit(init_model, y, H).x[-1], k, rtol=1e-3)
                compiled.append(num_compiled)
            assert compiled[0] > 0 and compiled[1] == 0, compiled
        # The fits with different observer gains share the compiled code.
        _, init_model, y, _ = data[0]
        num_compiled = 0
        fit_least_squares(init_model, t, y, u, observer_gains=[2.0, 0.5])
        assert num_compiled == 0
    finally:
        jax.monitoring.clear_event_listeners()


@pytest.mark.parametrize("gain", [1.0, np.eye(2)])
def test_observer_avoids_local_minimum(gain):
    t = jnp.linspace(0, 100, 1001)
    params = np.array([0.1, 0.2, 0.3, 0.4])
    make_model = lambda p: Flow(
        LotkaVolterra(alpha=p[0], beta=p[1], gamma=p[2], delta=p[3])
    )
    _, y = make_model(params)(t)
    noise = np.random.default_rng(0).normal(size=y.shape)
    y = y + 0.1 * np.std(y, axis=0) * noise
    init_model = make_model([0.5, 0.5, 0.5, 0.5])
    res = fit_least_squares(init_model, t, y)
    assert res.nrmse.max() > 0.3
    res = fit_least_squares(init_model, t, y, observer_gains=[gain, 0.1 * gain])
    npt.assert_allclose(res.x, params, rtol=1e-2)
    # The result is a minimum of the cost without an observer.
    res_ref = fit_least_squares(make_model(params), t, y)
    npt.assert_allclose(res.x, res_ref.x, rtol=1e-4)
    npt.assert_allclose(res.pcov, res_ref.pcov, rtol=1e-2)
    assert res.key_paths == res_ref.key_paths


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("outputs", [(0,), (0, 1)])
def test_observer_with_input_and_free_initial_state(outputs, batched):
    class NonlinearDragWithInitialState(NonlinearDrag):
        initial_state: Array = trainable(default_factory=lambda: jnp.zeros(2))

    make_model = lambda *args: Flow(
        NonlinearDragWithInitialState(*args[:4], outputs, jnp.array(args[4]))
    )
    t = jnp.linspace(0, 5, 200)
    us = jnp.stack((jnp.sin(3 * t), jnp.sin(5 * t) + 1))
    ts = jnp.stack((t, t))
    true_model = make_model(1.0, 0.2, 4.0, 1.0, [0.5, 1.0])
    init_model = make_model(0.5, 0.5, 2.0, 2.0, [0.1, 0.1])
    if batched:
        _, y = jax.vmap(true_model)(ts, us)
        data = (ts, y, us)
    else:
        _, y = true_model(t, us[0])
        data = (t, y, us[0])
    res = fit_least_squares(init_model, *data, batched=batched, observer_gains=[5.0])
    assert type(res.result.system) is NonlinearDragWithInitialState
    expected = ravel_and_bounds(true_model)[0]
    npt.assert_allclose(res.x, expected, rtol=1e-3)


def test_scalar_observer_gain_is_independent_of_units():
    class Scaled(AbstractSystem):
        scale: np.ndarray
        initial_state: Array = eqx.field(default_factory=lambda: np.ones(3))
        n_inputs = 0

        def vector_field(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            return -x

        def output(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            return self.scale * x[:2]

    scale = np.array([1e-6, 1e3])
    gain = _observer_gain(Scaled(scale), 2.0, jnp.array(0.0))  # type: ignore[call-arg]
    C = np.eye(2, 3) * scale[:, None]
    npt.assert_allclose(gain @ C, np.diag([2.0, 2.0, 0.0]), atol=1e-12)


def test_observer_raises_on_invalid_arguments():
    t = jnp.linspace(0, 1, 20)
    model = Flow(SpringMassDamper(1.0, 2.0, 3.0))
    u = jnp.sin(t)
    _, y = model(t, u)
    with pytest.raises(ValueError, match="shape"):
        fit_least_squares(model, t, y, u, observer_gains=[np.ones((2, 1))])


class DiscreteLotkaVolterra(AbstractSystem):
    """Lotka-Volterra model discretized with the Euler method."""

    alpha: Array = trainable(lower=0.0)
    beta: Array = trainable(lower=0.0)
    gamma: Array = trainable(lower=0.0)
    delta: Array = trainable(lower=0.0)
    initial_state: np.ndarray = eqx.field(default_factory=lambda: np.ones(2) * 0.5)
    n_inputs = 0

    def vector_field(
        self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
    ) -> Array:
        a, b = x
        dt = 0.1
        return jnp.array(
            [
                a + dt * (self.alpha * a - self.beta * a * b),
                b + dt * (self.delta * a * b - self.gamma * b),
            ]
        )


@pytest.mark.parametrize("gain", [0.5, 0.5 * np.eye(2)])
def test_map_observer_avoids_local_minimum(gain):
    t = jnp.arange(1000)
    params = np.array([0.1, 0.2, 0.3, 0.4])
    make_model = lambda p: Map(DiscreteLotkaVolterra(*p))
    _, y = make_model(params)(t)
    noise = np.random.default_rng(0).normal(size=y.shape)
    y = y + 0.1 * np.std(y, axis=0) * noise
    init_model = make_model([0.5, 0.5, 0.5, 0.5])
    res = fit_least_squares(init_model, t, y)
    assert res.nrmse.max() > 0.3
    res = fit_least_squares(init_model, t, y, observer_gains=[gain, 0.1 * gain])
    npt.assert_allclose(res.x, params, rtol=2e-2)
    res_ref = fit_least_squares(make_model(params), t, y)
    npt.assert_allclose(res.x, res_ref.x, rtol=1e-4)


def test_map_observer_corrects_state_before_step():
    system = DiscreteLotkaVolterra(0.1, 0.2, 0.3, 0.4)  # type: ignore[call-arg]
    observer = _ObservedSystem(system, np.eye(2), discrete=True)  # type: ignore[call-arg]
    x, y = jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0])
    # With unit gain and the state as output, the state is replaced by the measurement.
    npt.assert_allclose(observer.vector_field(x, y), system.vector_field(y))
    npt.assert_allclose(observer.output(x, y), x)


@pytest.mark.parametrize("batched", [True, False])
def test_map_observer_with_input_and_partial_output(batched):
    class Linear(AbstractSystem):
        a: Array = trainable()
        b: Array = trainable()
        c: Array = trainable()
        initial_state: np.ndarray = eqx.field(default_factory=lambda: np.zeros(2))
        n_inputs = "scalar"

        def vector_field(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            assert u is not None
            return jnp.array(
                [self.a * x[0] - 0.3 * x[1] + u, self.b * x[0] + self.c * x[1]]
            )

        def output(
            self, x: Array, u: Array | None = None, t: FloatScalarLike | None = None
        ) -> Array:
            return x[:1]

    t = jnp.arange(300)
    us = np.random.default_rng(1).normal(size=(2, 300))
    true_model = Map(Linear(0.9, 0.2, 0.7))  # type: ignore[call-arg]
    init_model = Map(Linear(0.5, 0.5, 0.5))  # type: ignore[call-arg]
    if batched:
        ts = jnp.stack((t, t))
        _, y = jax.vmap(true_model)(ts, us)
        data = (ts, y, us)
    else:
        _, y = true_model(t, us[0])
        data = (t, y, us[0])
    res = fit_least_squares(init_model, *data, batched=batched, observer_gains=[0.5])
    npt.assert_allclose(res.x, [0.9, 0.2, 0.7], rtol=1e-4)

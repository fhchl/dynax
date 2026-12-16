import equinox as eqx
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from dynax.estimation import ravel_and_bounds
from dynax.evolution import Flow
from dynax.example_models import (
    LotkaVolterraWithTrainableInitialState,
    SpringMassDamper,
)
from dynax.ident import practical_identifiability, structural_identifiability
from dynax.system import AbstractSystem, field, LinearSystem, static_field


@pytest.fixture
def model():
    sys = SpringMassDamper(m=1.3, r=0.4, k=2.1)
    return Flow(eqx.tree_at(lambda s: s.initial_state, sys, np.array([0.3, -0.2])))


def _check_only_ratios_identifiable(model, identifiable, null):
    # The output stays the same when m, r and k are scaled together.
    params = np.asarray(ravel_and_bounds(model)[0])
    assert not identifiable.any()
    assert null.shape == (3, 1)
    npt.assert_allclose(np.abs(null[:, 0]), params / np.linalg.norm(params))


def test_structural_identifiability(model):
    _check_only_ratios_identifiable(model, *structural_identifiability(model))
    for u in ([1.0], [1.0, 0.5]):
        identifiable, null = structural_identifiability(model, u=np.array(u))
        assert identifiable.all()
        assert null.shape == (3, 0)


class Decay(AbstractSystem):
    a: float = field()
    c: float = field()
    initial_state: np.ndarray = static_field(default_factory=lambda: np.ones(1))
    n_inputs: int = 0

    def vector_field(self, x, u=None, t=None):
        return -self.a * x

    def output(self, x, u=None, t=None):
        return self.c * x


def test_unknown_initial_state():
    # y = c x₀ exp(-a t), so c can only be identified if x₀ is known.
    model = Flow(Decay(a=0.7, c=1.5))
    identifiable, null = structural_identifiability(model)
    npt.assert_array_equal(identifiable, [True, False])
    npt.assert_allclose(np.abs(null), [[0], [1]])
    identifiable, _ = practical_identifiability(model, np.linspace(0, 2, 50))
    npt.assert_array_equal(identifiable, [True, True])


def test_scalar_state():
    # ẏ = A y + C B - A D for constant u = 1 and y(0) = C x₀ + D only fixes x₀, so
    # only A is identifiable.
    A, B, C, D = map(jnp.array, (-0.7, 1.3, 2.0, 0.5))
    sys = LinearSystem(A, B, C, D, initial_state=np.array(0.4))
    identifiable, null = structural_identifiability(Flow(sys), u=np.array([1.0]))
    npt.assert_array_equal(identifiable, [True, False, False, False])
    assert null.shape == (4, 2)


def test_free_initial_state():
    # With the full state as output, the initial state is identifiable.
    sys = LotkaVolterraWithTrainableInitialState(
        alpha=0.6, beta=0.4, gamma=0.8, delta=0.3
    )
    model = Flow(sys)
    assert structural_identifiability(model)[0].all()
    assert practical_identifiability(model, np.linspace(0, 5, 100))[0].all()


def test_input_derivatives():
    # Only a similarity transform of the state can't be identified, if the input has
    # enough nonzero derivatives.
    rng = np.random.default_rng(0)
    shapes = ((2, 2), (2, 2), (1, 2), (1, 2))
    A, B, C, D = (jnp.array(rng.normal(size=s)) for s in shapes)
    sys = LinearSystem(A, B, C, D, initial_state=rng.normal(size=2))
    for n_derivatives, n_null in ((4, 6), (6, 4)):
        u = rng.normal(size=(n_derivatives, 2))
        assert structural_identifiability(Flow(sys), u=u)[1].shape == (12, n_null)


def test_practical_identifiability(model):
    t = np.linspace(0, 5, 200)
    _check_only_ratios_identifiable(
        model, *practical_identifiability(model, t, np.zeros_like(t))
    )
    identifiable, null = practical_identifiability(model, t, np.sin(3 * t))
    assert identifiable.all()
    assert null.shape == (3, 0)

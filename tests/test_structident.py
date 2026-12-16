import jax.numpy as jnp

from dynax.example_models import SpringMassDamper
from dynax.structident import obs_ident_mat


def _rank(O):
    return jnp.linalg.matrix_rank(O / jnp.linalg.norm(O, axis=0))


def test_obs_ident_mat():
    sys = SpringMassDamper(m=1.3, r=0.4, k=2.1)
    x0 = jnp.array([0.3, -0.2])
    # Without input, only r/m and k/m are identifiable.
    assert _rank(obs_ident_mat(sys, x0)) == 4
    assert _rank(obs_ident_mat(sys, x0, u=jnp.array([1.0]))) == 5
    assert _rank(obs_ident_mat(sys, x0, u=jnp.array([1.0, 0.5]))) == 5

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import numpy.testing as npt
import pytest

from dynax import (
    boxed_field,
    FeedbackSystem,
    field,
    LinearSystem,
    non_negative_field,
    partition,
    pretty,
    SeriesSystem,
    static_field,
    trainable,
)
from dynax.custom_types import Array


def _paths(tree):
    return [jtu.keystr(path) for path, _ in jtu.tree_flatten_with_path(tree)[0]]


def test_partition_follows_field_declarations():
    class Inner(eqx.Module):
        free: Array = trainable()
        bounded: Array = trainable(lower=0.0, upper=1.0)
        plain: Array

    class Model(eqx.Module):
        param: Array = trainable()
        container: dict = trainable()
        plain: Array
        plain_inner: Inner
        index: tuple = eqx.field(static=True, default=(0,))

    inner = lambda: Inner(free=1.0, bounded=0.5, plain=jnp.ones(2))  # type: ignore
    model = Model(
        param=np.ones(3),  # type: ignore
        container={"w": jnp.ones(2), "n": [1, 2], "inner": inner()},
        plain=jnp.ones(4),
        plain_inner=inner(),
    )
    # Undeclared fields inherit the declaration of the enclosing field. Numbers in a
    # trainable container are converted to float arrays.
    expected = [
        ".param",
        ".container['inner'].free",
        ".container['inner'].bounded",
        ".container['inner'].plain",
        ".container['n']",
        ".container['w']",
        ".plain_inner.free",
        ".plain_inner.bounded",
    ]
    params, rest = partition(model)
    assert _paths(params) == expected
    assert eqx.tree_equal(eqx.combine(params, rest), model)
    # The type of the arrays does not matter, so partitioning works inside of jit.
    jitted = eqx.filter_jit(lambda m: _paths(partition(m)[0]))
    assert jitted(eqx.tree_at(lambda m: m.plain, model, np.ones(4))) == expected

    string = pretty(model)
    assert "param(trainable)" in string
    assert "bounded(trainable: [0.0, 1.0])" in string
    assert "plain=" in string


def test_partition_of_equinox_module_in_field():
    class Net(eqx.Module):
        mlp: eqx.nn.MLP = trainable()

    net = Net(eqx.nn.MLP(2, 1, 3, 1, key=jax.random.key(0)))
    params, rest = partition(net)
    assert len(jtu.tree_leaves(params)) == 4  # weights and biases of two layers
    grads = jax.grad(lambda p: jnp.sum(eqx.combine(p, rest).mlp(jnp.ones(2))))(params)
    assert jtu.tree_structure(grads) == jtu.tree_structure(params)
    # Integer arrays in modules are not trainable.
    net = eqx.tree_at(lambda n: n.mlp.layers[0].bias, net, jnp.arange(3))
    assert len(jtu.tree_leaves(partition(net)[0])) == 3


def test_deprecated_fields_still_work():
    with pytest.warns(DeprecationWarning, match="is deprecated"):

        class Old(eqx.Module):
            free: Array = field()
            boxed: Array = boxed_field(-1.0, 2.0)
            positive: Array = non_negative_field(1.0)
            fixed: Array = static_field()

    class Model(eqx.Module):
        container: eqx.Module = trainable()

    model = Model(Old(1.0, 1.0, 1.0, jnp.ones(2)))  # type: ignore
    # The fixed field stays fixed, also inside a trainable field.
    assert _paths(partition(model)[0]) == [
        ".container.free",
        ".container.boxed",
        ".container.positive",
    ]
    bounds = [f.metadata["bounds"] for f in dataclasses.fields(Old)[:3]]
    assert bounds == [(-np.inf, np.inf), (-1.0, 2.0), (1.0, np.inf)]


def test_linear_system_defaults():
    sys = LinearSystem([[0.0, 1.0], [-1.0, 0.0]], [0.0, 1.0], [[1.0, 0.0]], [0.0])
    npt.assert_array_equal(sys.initial_state, np.zeros(2))
    assert sys.n_inputs == "scalar"
    assert isinstance(sys.A, jax.Array)
    sys = LinearSystem(1.0, [1.0, 2.0], 1.0, [0.0, 0.0], initial_state=2.0)
    assert sys.initial_state.shape == ()
    assert sys.n_inputs == 2
    with pytest.raises(ValueError, match="Dimension mismatch"):
        LinearSystem(jnp.eye(2), jnp.ones((2, 1, 1)), jnp.ones((1, 2)), jnp.zeros(1))
    sys = dataclasses.replace(sys, A=-1.0)
    npt.assert_array_equal(sys.A, -1.0)
    assert sys.n_inputs == 2


def test_series():
    n1, m1, p1 = 4, 3, 2
    A1 = jnp.array(np.random.randint(-5, 5, size=(n1, n1)))
    B1 = jnp.array(np.random.randint(-5, 5, size=(n1, m1)))
    C1 = jnp.array(np.random.randint(-5, 5, size=(p1, n1)))
    D1 = jnp.array(np.random.randint(-5, 5, size=(p1, m1)))
    sys1 = LinearSystem(A1, B1, C1, D1)  # type: ignore[call-arg]
    n2, m2, p2 = 5, p1, 3
    A2 = jnp.array(np.random.randint(-5, 5, size=(n2, n2)))
    B2 = jnp.array(np.random.randint(-5, 5, size=(n2, m2)))
    C2 = jnp.array(np.random.randint(-5, 5, size=(p2, n2)))
    D2 = jnp.array(np.random.randint(-5, 5, size=(p2, m2)))
    sys2 = LinearSystem(A2, B2, C2, D2)  # type: ignore[call-arg]
    sys = SeriesSystem(sys1, sys2)
    linsys = sys.linearize()
    npt.assert_array_equal(
        linsys.A, np.block([[A1, np.zeros((n1, n2))], [B2.dot(C1), A2]])
    )
    npt.assert_array_equal(linsys.B, np.block([[B1], [B2.dot(D1)]]))
    npt.assert_array_equal(linsys.C, np.block([[D2.dot(C1), C2]]))
    npt.assert_array_equal(linsys.D, D2.dot(D1))


def test_feedback():
    n1, m1, p1 = 4, 3, 2
    A1 = jnp.array(np.random.randint(-5, 5, size=(n1, n1)))
    B1 = jnp.array(np.random.randint(-5, 5, size=(n1, m1)))
    C1 = jnp.array(np.random.randint(-5, 5, size=(p1, n1)))
    D1 = jnp.array(np.zeros((p1, m1)))
    sys1 = LinearSystem(A1, B1, C1, D1)  # type: ignore[call-arg]
    n2, m2, p2 = 5, p1, 3
    A2 = jnp.array(np.random.randint(-5, 5, size=(n2, n2)))
    B2 = jnp.array(np.random.randint(-5, 5, size=(n2, m2)))
    C2 = jnp.array(np.random.randint(-5, 5, size=(p2, n2)))
    D2 = jnp.array(np.random.randint(-5, 5, size=(p2, m2)))
    sys2 = LinearSystem(A2, B2, C2, D2)  # type: ignore[call-arg]
    sys = FeedbackSystem(sys1, sys2)
    linsys = sys.linearize()
    npt.assert_array_equal(
        linsys.A, np.block([[A1 + B1 @ D2 @ C1, B1 @ C2], [B2 @ C1, A2]])
    )
    npt.assert_array_equal(linsys.B, np.block([[B1], [np.zeros((n2, m1))]]))
    npt.assert_array_equal(linsys.C, np.block([[C1, np.zeros((p1, n2))]]))
    npt.assert_array_equal(linsys.D, np.zeros((p1, m1)))

"""Check which parameters of a model can be identified, before fitting it."""

import equinox as eqx
import numpy as np

from dynax import Flow
from dynax.example_models import SpringMassDamper
from dynax.ident import practical_identifiability, structural_identifiability


# A forced spring-mass-damper m x'' + r x' + k x = u, whose full state is measured.
# Both functions evaluate the model at its parameters and initial state. Choose generic
# values: at an equilibrium with zero input, nothing can be identified.
system = SpringMassDamper(m=1.0, r=0.4, k=2.0)
system = eqx.tree_at(lambda s: s.initial_state, system, np.array([0.5, -0.3]))
model = Flow(system)
# Order of the free parameters, which is also that of `fit_least_squares(...).key_paths`
names = ["m", "r", "k"]


def report(title, identifiable, null_space):
    print(f"{title}:")
    print("  identifiable:", [n for n, i in zip(names, identifiable, strict=True) if i])
    for direction in null_space.T:
        # Changing the parameters along this direction doesn't change the output.
        print(
            "  output is invariant along",
            dict(zip(names, direction.round(3).tolist(), strict=True)),
        )
    return identifiable


# Structural identifiability: could any experiment identify the parameters? It uses
# Lie derivatives of the output at the initial state, which is treated as unknown.
# Without input, scaling m, r and k together doesn't change the output, so only the
# ratios r/m and k/m are identifiable.
identifiable = report("structural, no input", *structural_identifiability(model))
assert not identifiable.any()

# The input and its time derivatives are given at the time of evaluation. A constant
# input fixes the scale.
identifiable = report(
    "structural, constant input", *structural_identifiability(model, u=np.array([1.0]))
)
assert identifiable.all()

# With this input, x = [u / k, 0] is an equilibrium. Evaluated there, only k is
# identifiable, as the system doesn't move.
at_rest = eqx.tree_at(lambda m: m.system.initial_state, model, np.array([0.5, 0.0]))
identifiable = report(
    "structural, constant input, at rest",
    *structural_identifiability(at_rest, u=np.array([1.0])),
)
assert identifiable.tolist() == [False, False, True]

# Practical identifiability: can this experiment identify the parameters? It uses the
# sensitivity of the simulated output to the parameters, starting from the known
# initial state. A free decay has the same problem as above, a sine input doesn't.
t = np.linspace(0, 10, 500)
for title, u in [("free decay", np.zeros_like(t)), ("sine input", np.sin(2 * t))]:
    identifiable, null_space = practical_identifiability(model, t, u)
    report(f"practical, {title}", identifiable, null_space)
    assert identifiable.all() == (title == "sine input")

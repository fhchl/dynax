"""Example: avoid local minima by first fitting a system with an observer."""

import matplotlib.pyplot as plt
import numpy as np

from dynax import fit_least_squares, Flow, pretty
from dynax.example_models import LotkaVolterra


# Generate noisy training data. This could be your measurement data.
true_system = LotkaVolterra(alpha=0.1, beta=0.2, gamma=0.3, delta=0.4)
print("true system:", pretty(true_system))
t_train = np.linspace(0, 100, 1000)
_, y_true = Flow(true_system)(t_train)
noise = np.random.default_rng(0).normal(size=y_true.shape)
y_train = y_true + 0.1 * np.std(y_true, axis=0) * noise

# Initiate ODE with some initial parameters.
init_model = Flow(LotkaVolterra(alpha=0.5, beta=0.5, gamma=0.5, delta=0.5))

# The simulation quickly drifts away from the data and the optimizer gets stuck in a
# local minimum.
res = fit_least_squares(init_model, t_train, y_train)
print("without observer:", pretty(res.result.system))

# An observer keeps the simulation close to the data. The scalar gains are the rates at
# which it corrects errors. The oscillation has a period of about 37, so a rate of one
# is fast. The final fit is always without an observer.
res_observer = fit_least_squares(
    init_model, t_train, y_train, observer_gains=[1.0, 0.1]
)
print("with observer:", pretty(res_observer.result.system))

for i, ax in enumerate(plt.subplots(2, sharex=True)[1]):
    ax.plot(t_train, y_train[:, i], "k.", markersize=1, label="data")
    ax.plot(t_train, res.y_pred[:, i], label="without observer")
    ax.plot(t_train, res_observer.y_pred[:, i], label="with observer")
plt.legend()
plt.show()

# Check the results.
assert np.max(res.nrmse) > 0.3
assert np.allclose(res_observer.x, [0.1, 0.2, 0.3, 0.4], rtol=1e-2)

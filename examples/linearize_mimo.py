import matplotlib.pyplot as plt
import numpy as np

from dynax import Flow, LinearizingSystem, relative_degree
from dynax.example_models import TwoLinkArm, Unicycle


t = np.linspace(0, 5, 1000)

# A two-link arm with two joint torques as inputs and the two joint angles as outputs.
# Gravity and Coriolis forces couple the joints nonlinearly. We want the arm to behave
# like its linearization around the hanging position.
arm = TwoLinkArm()
arm_ref = arm.linearize()
u = 10 * np.stack([np.sin(2 * t), np.cos(3 * t)], axis=1)

# For multiple outputs, the relative degree is a tuple with one entry per output.
reldeg = relative_degree(arm, np.random.normal(size=(100, 4)))
print(f"Relative degree of the arm: {reldeg}")

# The linearizing system outputs the joint torques that make the arm behave linearly.
_, torques = Flow(LinearizingSystem(arm, arm_ref, reldeg))(t=t, u=u)
_, q_orig = Flow(arm)(t=t, u=u)
_, q_ref = Flow(arm_ref)(t=t, u=u)
_, q_linearized = Flow(arm)(t=t, u=torques)

fig, axes = plt.subplots(2, sharex=True)
for i, ax in enumerate(axes):
    ax.plot(t, q_orig[:, i], label="nonlinear arm")
    ax.plot(t, q_ref[:, i], label="linear reference")
    ax.plot(t, q_linearized[:, i], "--", label="input-output linearized")
    ax.set_ylabel(f"$q_{i + 1}$")
axes[0].legend()
axes[1].set_xlabel("t")

# Replaying the sampled torques open-loop adds a little interpolation error.
assert np.allclose(q_ref, q_linearized, atol=1e-3)

# A unicycle steered by forward speed and turn rate. We observe a point ahead of the
# wheel axle: at the axle itself the system is not input-output linearizable. The
# linearized unicycle moves the observed point like two integrators.
unicycle = Unicycle(offset=0.5)
unicycle_ref = unicycle.linearize()
reldeg = relative_degree(unicycle, np.random.normal(size=(100, 3)))
print(f"Relative degree of the unicycle: {reldeg}")

u = np.stack([np.cos(t), np.sin(2 * t)], axis=1)
_, inputs = Flow(LinearizingSystem(unicycle, unicycle_ref, reldeg))(t=t, u=u)
_, p_ref = Flow(unicycle_ref)(t=t, u=u)
_, p_linearized = Flow(unicycle)(t=t, u=inputs)
# The linearization drops the constant output offset of the initial state.
p_linearized = p_linearized - p_linearized[0]

plt.figure()
plt.plot(*p_ref.T, label="linear reference")
plt.plot(*p_linearized.T, "--", label="input-output linearized unicycle")
plt.axis("equal")
plt.legend()
plt.show()

assert np.allclose(p_ref, p_linearized, atol=1e-4)

.. toctree::

User guide
==========

Defining dynamical systems
--------------------------

A system is a subclass of :py:class:`dynax.system.AbstractSystem`, which is an
:py:class:`equinox.Module`, and thus a :py:class:`dataclasses:dataclass`. Dynax
distinguishes between three kinds of dataclass fields:

.. list-table::
   :header-rows: 1

   * - Declaration
     - Behaviour
   * - ``k: float = dynax.trainable()``
     - Trainable value
   * - ``initial_state: np.ndarray``, i.e. any other declaration
     - Fixed value
   * - ``outputs: tuple[int, ...] = equinox.field(static=True, default=(0,))``
     - Hashable compile-time constant, such as a size, an index or a flag

Attributes that are the same for all instances of a system, such as `n_inputs` most of
the time, can also be declared as a :py:class:`typing.ClassVar`. Then they are not a
field and not an argument of the constructor. For example::

    class Decay(dynax.system.AbstractSystem):
        rate: float = dynax.trainable(lower=0.0)
        initial_state: np.ndarray = equinox.field(default_factory=lambda: np.ones(1))
        n_inputs: ClassVar[int] = 0

        def vector_field(self, x, u=None, t=None):
            return -self.rate * x

Fields of modules that are not declared themselves as trainable inherit from the
enclosing field. For example, all weights of ``mlp: equinox.nn.MLP = dynax.trainable()``
are trainable. Use :py:func:`dynax.system.partition` to split a model into its trainable
parameters and the rest.

Compilation and gradients
^^^^^^^^^^^^^^^^^^^^^^^^^

The fits compile models with :py:func:`equinox.filter_jit`. It traces all arrays,
trainable or fixed, and treats all other values, such as Python numbers, strings and
functions, as compile-time constants. Fields declared with ``static=True`` are always
constants.

Later fits of models of the same type to data of the same shape reuse the compiled
code, also with other values of the arrays. A change of a constant compiles again, so
store values that change between fits, such as a coefficient you sweep, in arrays.
Functions are compared by identity: state that a function reads, such as a global
variable, is only read when it is compiled.

To compute gradients of your own loss, differentiate with respect to the trainable
parameters only::

    params, rest = dynax.partition(model)
    grads = jax.grad(lambda p: loss(equinox.combine(p, rest)))(params)

The whole model also holds fixed arrays such as the initial state.

Constraining parameters
-----------------------

The `lower` and `upper` arguments of :py:func:`dynax.system.trainable` bound a
parameter, e.g. ``dynax.trainable(lower=0.0)`` for a non-negative one. The fits pass
the bounds to the optimizer. :py:func:`dynax.estimation.ravel_and_bounds` returns the
parameters as a vector, in the order used throughout Dynax, together with their bounds.

Identifiability
---------------

Before fitting a model, check whether its free parameters can be identified at all.

- :py:func:`dynax.ident.structural_identifiability` checks whether the parameters can
  be identified in principle, from the Lie derivatives of the output at a single point.
  The initial state is treated as unknown and the input is a polynomial in time,
  given by its derivatives.
- :py:func:`dynax.ident.practical_identifiability` checks whether a given experiment,
  i.e. an input signal over a time span from the known initial state, can identify
  them, from the sensitivity of the simulated output to the parameters.

Both return a mask of the identifiable parameters and a basis of the null space, whose
columns are the directions in parameter space along which the output does not change
to first order. Parameters are in the order of
:py:func:`dynax.estimation.ravel_and_bounds`.

Both are local, numerical checks: evaluate them at generic parameters, initial states
and inputs, as identifiable parameters can seem unidentifiable at special points, such
as an equilibrium. Neither accounts for measurement noise. For that, look at the
covariance `pcov` of the fitted parameters returned by
:py:func:`dynax.estimation.fit_least_squares`.

See :ref:`example-identifiability` for an example.



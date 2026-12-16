.. toctree::

User guide
==========

Defining dynamical systems
--------------------------

Constraining parameters
-----------------------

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



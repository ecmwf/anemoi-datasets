.. _selecting-other:

##################
 Other operations
##################

.. warning::

   The operations described in this section do not check that their
   inputs are compatible.

*******
 chain
*******

.. code:: python

   ds = open_dataset(chain=[dataset1, dataset2, ...])

The `chain` operation is used to combine multiple datasets into a single
dataset. The datasets are combined by concatenating the data arrays
along the first dimension (dates). This is similar to the :ref:`concat`
operation, but no checks are done to see if the datasets are compatible.
This means that the shape of the arrays returned when iterating or
indexing may be different.

This operation is identical to Python's :py:func:`itertools.chain`
function.

*****************
 rolling_average
*****************

.. code:: python

   ds = open_dataset(dataset, rolling_average=(0, 3, "frequency"))

The window contains inclusive offsets in the input dataset's time steps.
For a six-hourly dataset, ``(0, 3, "frequency")`` averages the values at
``t``, ``t+6h``, ``t+12h`` and ``t+18h`` and labels the result with ``t``.
``(1, 1, "frequency")`` selects the value at ``t+6h``, still labelled
with ``t``. It does not mean the next day unless the input is daily.
Negative offsets select past values. The start offset must not exceed
the end offset; the window need not include zero.

Only anchor dates within the input dataset with complete windows are
retained. Missing input dates mark every output whose window uses them
as missing; reading one of those outputs raises ``MissingDateError``.
NaN values within a window are ignored when taking its mean.

For trajectory datasets, the same inclusive window semantics apply along the
forecast-step axis instead of the date axis. Base dates are unchanged, output
steps retain their anchor labels, and only steps with a complete window are
retained.

Date selection is applied before averaging. To average six-hourly data
before selecting daily output, nest the operations:

.. code:: python

   ds = open_dataset(
       dataset={"dataset": dataset, "rolling_average": (0, 3, "frequency")},
       frequency="24h",
   )

Include the future samples in the inner dataset's end date. For example,
an output anchored at midnight on 31 December needs samples through
18:00 that day for ``(0, 3)`` and through 06:00 for ``(1, 1)``.

*********
 shuffle
*********

.. code:: python

   ds = open_dataset(dataset, shuffle=True)

The `shuffle` operation is used to shuffle the data in the dataset along
the first dimension (dates).

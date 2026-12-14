.. _subsetting-datasets:

#####################
 Subsetting datasets
#####################

Subsetting is the action of filtering the dataset by its first dimension
(dates).

.. _start:

*******
 start
*******

This option lets you subset the dataset by time. You can pass a date or
a string:

.. literalinclude:: code/subsetting_start_.py

.. _end:

*****
 end
*****

As for the start option, you can pass a date or a string:

.. literalinclude:: code/subsetting_end_.py

The following are equivalent ways of describing ``start`` or ``end``:

-  ``2020`` and ``"2020"``
-  ``202306``, ``"202306"`` and ``"2023-06"``
-  ``20200301``, ``"20200301"`` and ``"2020-03-01"``

Note that the ``start="2020"`` is equivalent to ``start="2020-01-01"``
while ``end="2020"`` is equivalent to ``end="2020-12-31"``.

Note also how the ``frequency`` of the dataset will change how the
``end`` option is interpreted:

-  ``end="2020"`` with a ``frequency`` of one hour is equivalent to
   ``end="2020-12-31 23:00:00"``
-  ``end="2020"`` with a ``frequency`` of 6 hours is equivalent to
   ``end="2020-12-31 18:00:00"``

.. _frequency:

***********
 frequency
***********

You can change the frequency of the dataset by passing a string with:

.. literalinclude:: code/subsetting_frequency_.py

The new frequency must be a multiple of the original frequency.

To artificially increase the frequency, you can use the
``interpolate_frequency`` option. This will create new dates in the
dataset by linearly interpolating the data values between the original
dates.

.. literalinclude:: code/subsetting_interpolate_frequency_.py

.. _extrapolate_frequency:

***********************
 extrapolate_frequency
***********************

The ``extrapolate_frequency`` option also increases the frequency of a
dataset, but it creates the new dates by repeating data instead of
interpolating: each new date returns the data of the latest original
date before it, unchanged. So at any date, the dataset gives the most
recent data that existed at that time, and never data from a later date.

.. literalinclude:: code/subsetting_extrapolate_frequency_.py

For example, an hourly dataset opened with
``extrapolate_frequency="5m"`` returns the 12:00 data at 12:00, 12:05,
..., 12:55, then the 13:00 data from 13:00 on. This is useful to open a
dataset next to one that has a higher frequency, for instance to train
a model on 5-minute data that also reads the latest available hourly
analysis at every 5-minute step.

The new frequency must divide the original frequency. The last original
date is repeated like the others, so the dataset ends one step of the
new frequency before the next original date would be: an hourly dataset
ending at 23:00 ends at 23:55.

All variables are repeated in the same way. This includes variables that
describe the time, such as ``cos_local_time`` or ``insolation``: they
keep the values of the original date, like the rest of the data.

The ``source_dates`` attribute gives, for each date of the dataset, the
date its data comes from. It has the same length as ``dates``, so
``ds.dates - ds.source_dates`` is how old the data of each date is. For
a dataset that does not repeat data, ``source_dates`` is the same as
``dates``.

.. code:: python

   ds = open_dataset(dataset, extrapolate_frequency="5m")

   ds.dates[:3]         # 12:00, 12:05, 12:10
   ds.source_dates[:3]  # 12:00, 12:00, 12:00

``start``, ``end`` and ``frequency`` given next to
``extrapolate_frequency`` apply to the original dates, before the data
is repeated. To select among the new dates, open the dataset in two
steps:

.. code:: python

   ds = open_dataset(
       {"dataset": dataset, "extrapolate_frequency": "5m"},
       start="2020-01-01 00:30:00",
   )

A missing original date is missing at each of the dates that repeat it.
:ref:`fill_missing_dates <using-missing>` given next to
``extrapolate_frequency`` fills the original dates first. Filling is the
one case where data from a later date can appear:

-  ``closest`` uses the nearest available date, which can be the next
   one. ``source_dates`` gives the date that was used, so the source
   date of a filled date can be later than the date itself.
-  ``interpolate`` mixes the dates before and after. The result is an
   estimate for the missing date, and ``source_dates`` gives that date.

``skip_missing_dates`` given next to ``extrapolate_frequency`` applies to
the new dates.

Datasets that repeat data can be :ref:`concatenated <concat>`, and
``source_dates`` follows. When datasets that repeat data are
:ref:`joined <join>` with datasets that do not, the variables of one
date come from different dates, and ``source_dates`` raises an error.

.. _extend:

********
 extend
********

You can extend the date range of a dataset backwards and/or forwards by
using the ``extend_start`` and ``extend_end`` options. The new dates are
added at the dataset's ``frequency`` and are marked as :ref:`missing
<selecting-missing>`, so accessing them will raise a ``MissingDateError``
unless you combine them with a :ref:`fill_missing_dates
<selecting-missing>` method.

.. code:: python

   ds = open_dataset(dataset, extend_start="2019-01-01", extend_end="2021-12-31")

The ``extend_start`` date must be before (or equal to) the first date of
the dataset, and the ``extend_end`` date must be after (or equal to) the
last date. Either option can be omitted to extend in only one direction:

.. code:: python

   # Extend only backwards
   ds = open_dataset(dataset, extend_start="2019-01-01")

   # Extend only forwards
   ds = open_dataset(dataset, extend_end="2021-12-31")

As with the :ref:`start` and :ref:`end` options, you can pass a partial
date, and it will be expanded taking the dataset's ``frequency`` into
account. The ``extend_start`` is expanded to the first time step of the
period, while ``extend_end`` is expanded to the last time step:

-  ``extend_start="2019"`` is equivalent to ``extend_start="2019-01-01
   00:00:00"``
-  ``extend_end="2021"`` is equivalent to ``extend_end="2021-12-31
   18:00:00"`` for a 6-hourly dataset
-  ``extend_end="2021-06"`` is equivalent to ``extend_end="2021-06-30
   18:00:00"`` for a 6-hourly dataset

Unlike ``start`` and ``end``, the added dates do not need to already
exist in the dataset, so no reference dates are used when expanding.

This is typically combined with a fill method so that the added dates
hold artificial values instead of raising an error:

.. code:: python

   ds = open_dataset(
       dataset,
       extend_start="2019-01-01",
       extend_end="2021-12-31",
       fill_missing_dates="nans",
   )

.. _subsetting-trajectories:

**************************
 Trajectories-only options
**************************

For :ref:`trajectory datasets <layouts-trajectories>`, ``open_dataset``
accepts a few extra keyword arguments to subset the step axis and the
base-date axis independently of the ``start`` / ``end`` / ``frequency``
options (which continue to work with envelope semantics: a base date is
kept iff ``[base + step_start, base + step_end] ⊂ [start, end]``).

Step axis
=========

.. literalinclude:: code/subsetting_traj_step_.py

Base-date axis
==============

``base_start`` and ``base_end`` filter the base-date axis directly,
without the envelope logic used by ``start`` / ``end``:

.. literalinclude:: code/subsetting_traj_base_.py

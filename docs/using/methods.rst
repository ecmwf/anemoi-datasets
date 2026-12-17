.. _using-methods:

########################
 Methods and attributes
########################

For a complete list of methods and attributes available for the objects
returned by ``open_dataset``, please see :ref:`dataset-autodoc`. Here, a
subset of stable and commonly used methods and attributes are described
in more detail.

.. warning::

   All methods and attributes will take into account any subsetting,
   selecting, or combining used to construct the final dataset, with the
   exception of ``statistics``, which will return the values of the
   first dataset encountered. See :ref:`using-statistics` for more
   details.

*********
 Methods
*********

__len__()
   The number of rows (dates) in the dataset.

__getitem__(key)
   Access the dataset's data values. With a few exceptions, the package
   supports the same `indexing and slicing <indexing>`_ as NumPy. The
   following examples are valid:

         .. literalinclude:: code/methods_getitem_.py

      The data returned is a NumPy array. Please note that Zarr will
      load the entire dataset into memory if you use a syntax like
      ``ds[:]``.

metadata()
   Returns the dataset's metadata.

provenance()
   Returns the dataset's provenance information.

source(index)
   For debugging. Given the index of a variable, this will return from
   which Zarr store it will be loaded. This is useful for debugging
   combining datasets with :ref:`join`.

tree()
   For debugging. Returns the dataset's internal tree structure.

statistics_tendencies(delta)
   `Statistics tendencies` are statistics of the difference between two
   dates, typically over 1h, 3h, 6h, 12h and 24h, depending on the
   underlying frequency of the dataset. The delta is given in hours, or
   as a ``datetime.timedelta``. See :ref:`statistics-property` below for
   the format of the returned information.

************
 Attributes
************

shape:
   A tuple of the dataset's dimensions.

field_shape:
   The original shape of a single field, either 1D or 2D. When building
   datasets, the fields are flattened to 1D.

dtype:
   The dataset's `NumPy data type <dtype>`_.

dates:
   The dataset's dates, as a NumPy vector of datetime64_ objects.

source_dates:
   For each date of the dataset, the date its data comes from, as a
   NumPy vector of datetime64_ objects. This is the same as ``dates``,
   except where a date takes its data from another date (see
   :ref:`extrapolate_frequency`).

frequency:
   The dataset's frequency (i.e., the delta between two consecutive
   dates) in hours.

latitudes:
   The dataset's latitudes as a NumPy vector.

longitudes:
   The dataset's longitudes as a NumPy vector.

.. _statistics-property:

statistics:
   The dataset's statistics. This is a dictionary with the following
   entries:

      .. literalinclude:: code/methods_statistics_dict_.py

   Each entry is a NumPy vector with the same length as the number of
   variables, each element corresponding to a variable. You can
   therefore use it like:

      .. literalinclude:: code/methods_statistics_use_.py

   Use the ``name_to_index`` attribute to map variable names to indices.

resolution:
   The dataset's resolution.

name_to_index:
   A dictionary mapping variable names to their indices.

   .. literalinclude:: code/methods_name_to_index_.py

variables:
   A list of the dataset's variable names, in the order they appear in
   the dataset.

missing:
   The set of indices of the missing dates.

grids:
   A tuple of the number of grid points for each dataset that is
   combined with the :ref:`grids` method.

.. _datetime64: https://docs.scipy.org/doc/numpy/reference/arrays.datetime.html

.. _dtype: https://docs.scipy.org/doc/numpy/user/basics.types.html

.. _indexing: https://numpy.org/doc/stable/user/basics.indexing.html

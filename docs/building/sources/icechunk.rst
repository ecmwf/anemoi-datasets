########
 Icechunk
########

The ``icechunk`` source reads a committed Icechunk repository revision through
xarray. Install Icechunk support with ``pip install anemoi-datasets[icechunk]``.
Icechunk currently requires Zarr-Python 3.

.. code-block:: yaml

   input:
     icechunk:
       storage: /data/repositories/forecast
       branch: main
       param: [t2m]
       level: [1000, 850]
       flavour:
         rules:
           latitude: {name: latitude}
           longitude: {name: longitude}
           date: {name: time}

``storage`` can be a local repository path or a mapping describing a provider:

.. code-block:: yaml

   storage:
     type: s3
     bucket: weather-data
     prefix: forecasts/era5
     region: us-east-1
     anonymous: true

The supported provider types are ``local``, ``s3``, ``gcs``, and ``azure``.
For Azure, provide ``account`` and ``container``; ``prefix`` is optional.
For S3, ``region`` is optional, and ``anonymous: true`` can be used to read a
public repository without AWS credentials. Otherwise, S3 credentials are
obtained from the standard AWS environment and credential chain; do not put
credentials in the recipe. GCS and Azure credentials are obtained from their
environment-based configuration.

Specify exactly one of ``branch``, ``tag``, or ``snapshot_id``. A branch points
to its current head and can move as new commits are made, so a build using a
branch may read different data later. Use a tag or snapshot ID to pin the
revision for reproducible builds.

The source accepts the same variable/date selection, ``flavour``, ``patch``,
and xarray ``options`` as other xarray-based sources. Each read-only session is
opened in the process performing the read. The returned fields retain their
lazy xarray data and the associated Icechunk session for as long as that data
is in use.

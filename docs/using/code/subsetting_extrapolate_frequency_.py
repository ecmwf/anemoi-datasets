ds = open_dataset(dataset, extrapolate_frequency="5m")

# The date each time step's data comes from
ds.source_dates

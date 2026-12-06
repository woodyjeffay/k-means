import numpy as np


def standardise(data):
    """Give every feature mean 0 and standard deviation 1, so no feature dominates the distance."""
    # taking each data point for a feature, subtracting the mean of that feature and dividing by the standard deviation
    return (data - data.mean(axis=0)) / data.std(axis=0)

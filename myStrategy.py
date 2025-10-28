from strategy_core import DEFAULT_PARAMS, latest_signal


def myStrategy(pastPriceVec, currentPrice):
	"""Homework entry point delegating to the shared strategy logic."""
	return latest_signal(pastPriceVec, currentPrice, DEFAULT_PARAMS)

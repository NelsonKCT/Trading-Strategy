"""Core strategy utilities for EMA/RSI trading logic.

This module centralises the indicator implementations and signal generation so
that the homework `myStrategy` function, backtests, and live tooling can share
the same deterministic logic.  Everything here is pure numpy/pandas friendly
code without any stateful globals, making it safe for both the Gradescope
environment and real-market deployments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np


@dataclass(frozen=True)
class StrategyParams:
	"""Parameter bundle for the EMA + RSI strategy."""
	fast_period: int = 4
	slow_period: int = 16
	rsi_period: int = 2
	buy_rsi_max: float = 54.0
	sell_rsi_min: float = 36.0


DEFAULT_PARAMS = StrategyParams()


def _ema_last_two(prices: np.ndarray, period: int) -> Tuple[float | None, float | None]:
	"""Return the most recent EMA value and the value one step before."""
	if period <= 0 or prices.size < period:
		return None, None
	alpha = 2.0 / (period + 1)
	ema = float(np.mean(prices[:period]))
	prev = ema
	for price in prices[period:]:
		prev = ema
		ema = alpha * float(price) + (1.0 - alpha) * ema
	return ema, prev


def _ema_series(prices: np.ndarray, period: int) -> np.ndarray:
	"""Compute the EMA for every point in the series."""
	series = np.full(prices.shape, np.nan, dtype=float)
	if period <= 0 or prices.size < period:
		return series
	series[period - 1] = np.mean(prices[:period])
	alpha = 2.0 / (period + 1)
	for idx in range(period, prices.size):
		series[idx] = alpha * prices[idx] + (1.0 - alpha) * series[idx - 1]
	return series


def _wilder_rsi_last(prices: np.ndarray, period: int) -> float | None:
	"""Calculate the current Wilder RSI value."""
	if period <= 0 or prices.size <= period:
		return None
	deltas = np.diff(prices)
	gains = np.maximum(deltas, 0)
	losses = np.maximum(-deltas, 0)
	avg_gain = float(np.mean(gains[:period]))
	avg_loss = float(np.mean(losses[:period]))
	if avg_loss == 0:
		rsi = 100.0
	else:
		rs = avg_gain / avg_loss
		rsi = 100.0 - 100.0 / (1.0 + rs)
	for change in deltas[period:]:
		gain = max(change, 0.0)
		loss = max(-change, 0.0)
		avg_gain = (avg_gain * (period - 1) + gain) / period
		avg_loss = (avg_loss * (period - 1) + loss) / period
		if avg_loss == 0:
			rsi = 100.0
		else:
			rs = avg_gain / avg_loss
			rsi = 100.0 - 100.0 / (1.0 + rs)
	return rsi


def _wilder_rsi_series(prices: np.ndarray, period: int) -> np.ndarray:
	"""Vector version of the Wilder RSI calculation."""
	rsi = np.full(prices.shape, np.nan, dtype=float)
	if period <= 0 or prices.size <= period:
		return rsi
	deltas = np.diff(prices)
	gains = np.maximum(deltas, 0)
	losses = np.maximum(-deltas, 0)
	avg_gain = float(np.mean(gains[:period]))
	avg_loss = float(np.mean(losses[:period]))
	if avg_loss == 0:
		rsi[period] = 100.0
	else:
		rs = avg_gain / avg_loss
		rsi[period] = 100.0 - 100.0 / (1.0 + rs)
	for idx in range(period + 1, prices.size):
		gain = gains[idx - 1]
		loss = losses[idx - 1]
		avg_gain = (avg_gain * (period - 1) + gain) / period
		avg_loss = (avg_loss * (period - 1) + loss) / period
		if avg_loss == 0:
			rsi[idx] = 100.0
		else:
			rs = avg_gain / avg_loss
			rsi[idx] = 100.0 - 100.0 / (1.0 + rs)
	return rsi


def latest_signal(past_prices: Iterable[float], current_price: float, params: StrategyParams = DEFAULT_PARAMS) -> int:
	"""Replicate Gradescope's per-call contract with shared logic."""
	prices = np.append(np.asarray(past_prices, dtype=float), float(current_price))
	if prices.size < params.slow_period + 1:
		return 0
	fast_now, fast_prev = _ema_last_two(prices, params.fast_period)
	slow_now, slow_prev = _ema_last_two(prices, params.slow_period)
	if fast_now is None or slow_now is None or fast_prev is None or slow_prev is None:
		return 0
	rsi_value = _wilder_rsi_last(prices, params.rsi_period)
	if fast_now > slow_now and fast_prev <= slow_prev:
		if rsi_value is None or rsi_value <= params.buy_rsi_max:
			return 1
	if fast_now < slow_now and fast_prev >= slow_prev:
		if rsi_value is None or rsi_value >= params.sell_rsi_min:
			return -1
	return 0


def generate_signals(price_vec: np.ndarray, params: StrategyParams = DEFAULT_PARAMS) -> np.ndarray:
	"""Generate the raw buy/sell/hold suggestions for an entire series."""
	fast = _ema_series(price_vec, params.fast_period)
	slow = _ema_series(price_vec, params.slow_period)
	rsi = _wilder_rsi_series(price_vec, params.rsi_period)
	actions = np.zeros(price_vec.shape, dtype=int)
	for idx in range(1, price_vec.size):
		fast_now = fast[idx]
		slow_now = slow[idx]
		fast_prev = fast[idx - 1]
		slow_prev = slow[idx - 1]
		if np.isnan(fast_now) or np.isnan(slow_now) or np.isnan(fast_prev) or np.isnan(slow_prev):
			continue
		rsi_now = rsi[idx]
		if fast_now > slow_now and fast_prev <= slow_prev:
			if np.isnan(rsi_now) or rsi_now <= params.buy_rsi_max:
				actions[idx] = 1
		elif fast_now < slow_now and fast_prev >= slow_prev:
			if np.isnan(rsi_now) or rsi_now >= params.sell_rsi_min:
				actions[idx] = -1
	return actions


def simulate_trades(price_vec: np.ndarray, params: StrategyParams = DEFAULT_PARAMS, initial_capital: float = 1000.0) -> Tuple[float, float]:
	"""Backtest helper returning (return_rate, final_capital)."""
	actions = generate_signals(price_vec, params)
	capital = float(initial_capital)
	stock_holding = 0.0
	for idx, price in enumerate(price_vec):
		action = actions[idx]
		if action == 1 and stock_holding == 0.0:
			stock_holding = capital / price
			capital = 0.0
		elif action == -1 and stock_holding > 0.0:
			capital = stock_holding * price
			stock_holding = 0.0
	final_capital = capital + stock_holding * price_vec[-1]
	return_rate = (final_capital - initial_capital) / initial_capital
	return return_rate, final_capital


def ema_series(prices: np.ndarray, period: int) -> np.ndarray:
	"""Public wrapper for EMA calculations (used in parameter sweeps)."""
	return _ema_series(prices, period)


def wilder_rsi_series(prices: np.ndarray, period: int) -> np.ndarray:
	"""Public wrapper for the Wilder RSI calculations."""
	return _wilder_rsi_series(prices, period)


__all__ = [
	"StrategyParams",
	"DEFAULT_PARAMS",
	"generate_signals",
	"latest_signal",
	"simulate_trades",
	"ema_series",
	"wilder_rsi_series",
]

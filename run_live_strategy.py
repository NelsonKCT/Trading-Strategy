"""Utility script to run the EMA+RSI strategy on real Taiwan market data."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from strategy_core import DEFAULT_PARAMS, StrategyParams, generate_signals, simulate_trades

try:
	from twse_fetch import TWSEFetchError, fetch_stock_history
except ImportError:  # pragma: no cover - optional dependency when offline
	TWSEFetchError = RuntimeError
	def fetch_stock_history(*args, **kwargs):  # type: ignore
		raise RuntimeError("twse_fetch module not available")


def _parse_date(value: str) -> dt.date:
	return dt.datetime.strptime(value, "%Y-%m-%d").date()


def _load_prices(args: argparse.Namespace) -> pd.DataFrame:
	if args.csv:
		path = Path(args.csv)
		if not path.exists():
			raise FileNotFoundError(path)
		df = pd.read_csv(path)
		if "Date" in df.columns:
			df["Date"] = pd.to_datetime(df["Date"]).dt.date
		return df

	if not args.symbol:
		raise ValueError("Either --csv or --symbol must be provided")
	start = _parse_date(args.start) if args.start else dt.date.today() - dt.timedelta(days=180)
	end = _parse_date(args.end) if args.end else dt.date.today()
	try:
		return fetch_stock_history(args.symbol, start, end)
	except TWSEFetchError as exc:
		raise RuntimeError(f"TWSE fetch failed: {exc}") from exc


def _extract_prices(df: pd.DataFrame, column: Optional[str]) -> np.ndarray:
	if column and column in df.columns:
		series = df[column]
	elif "Adj Close" in df.columns:
		series = df["Adj Close"]
	elif "Close" in df.columns:
		series = df["Close"]
	else:
		raise ValueError("Unable to locate a price column. Use --price-column to specify one.")
	return series.astype(float).to_numpy()


def run_strategy(args: argparse.Namespace) -> None:
	df = _load_prices(args)
	prices = _extract_prices(df, args.price_column)
	params = StrategyParams(
		fast_period=args.fast or DEFAULT_PARAMS.fast_period,
		slow_period=args.slow or DEFAULT_PARAMS.slow_period,
		rsi_period=args.rsi or DEFAULT_PARAMS.rsi_period,
		buy_rsi_max=args.buy or DEFAULT_PARAMS.buy_rsi_max,
		sell_rsi_min=args.sell or DEFAULT_PARAMS.sell_rsi_min,
	)

	signals = generate_signals(prices, params)
	df = df.copy()
	df["signal"] = signals
	return_rate, final_capital = simulate_trades(prices, params, initial_capital=args.capital)
	print(f"Parameters: {params}")
	print(f"Final capital: {final_capital:,.2f} ({return_rate*100:.2f}% return)")
	print("Latest row:")
	print(df.iloc[-1][[col for col in df.columns if col != "signal"]].to_dict())
	print(f"Latest signal: {int(df['signal'].iloc[-1])} (1=buy, -1=sell, 0=hold)")

	if args.output:
		output_path = Path(args.output)
		price_col = args.price_column or ("Adj Close" if "Adj Close" in df.columns else "Close")
		columns = [price_col, "signal"]
		if "Date" in df.columns:
			columns.insert(0, "Date")
		df[columns].to_csv(output_path, index=False)
		print(f"Signals exported to {output_path}")


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Run EMA+RSI strategy on Taiwan market data")
	parser.add_argument("--symbol", help="TWSE stock number (e.g., 2330)")
	parser.add_argument("--start", help="Start date YYYY-MM-DD", default=None)
	parser.add_argument("--end", help="End date YYYY-MM-DD", default=None)
	parser.add_argument("--csv", help="Path to a CSV file with price data", default=None)
	parser.add_argument("--price-column", help="Column name for prices", default=None)
	parser.add_argument("--output", help="CSV path for signal export", default=None)
	parser.add_argument("--capital", type=float, default=100000.0, help="Initial capital for simulation")
	parser.add_argument("--fast", type=int, help="Override fast EMA period")
	parser.add_argument("--slow", type=int, help="Override slow EMA period")
	parser.add_argument("--rsi", type=int, help="Override RSI period")
	parser.add_argument("--buy", type=float, help="Override buy RSI threshold")
	parser.add_argument("--sell", type=float, help="Override sell RSI threshold")
	return parser


if __name__ == "__main__":
	parser = build_parser()
	args = parser.parse_args()
	run_strategy(args)

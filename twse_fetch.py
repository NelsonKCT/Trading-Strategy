"""Helpers for pulling Taiwan Stock Exchange daily data for live trading.

The open API catalogue at https://openapi.twse.com.tw/ lists the
``exchangeReport/STOCK_DAY`` dataset, which serves one month of daily OHLCV data
per request from ``www.twse.com.tw``. This wrapper stitches a date range
together and normalises the payload into a tidy pandas DataFrame with Gregorian
dates and numeric columns suitable for backtesting or live signal generation.
"""

from __future__ import annotations

import datetime as dt
from typing import List

import pandas as pd
import requests


TWSE_STOCK_DAY_URL = "https://www.twse.com.tw/exchangeReport/STOCK_DAY"


class TWSEFetchError(RuntimeError):
	"""Raised when the TWSE API responds with an error status."""


def _roc_to_date(date_str: str) -> dt.date:
	"""Convert a ROC calendar date (YYY/MM/DD) into a Gregorian date."""
	year, month, day = date_str.split("/")
	return dt.date(int(year) + 1911, int(month), int(day))


def _month_iterator(start: dt.date, end: dt.date):
	"""Yield the first day of each month covering the inclusive range."""
	current = dt.date(start.year, start.month, 1)
	final = dt.date(end.year, end.month, 1)
	while current <= final:
		yield current
		if current.month == 12:
			current = dt.date(current.year + 1, 1, 1)
		else:
			current = dt.date(current.year, current.month + 1, 1)


def fetch_stock_history(stock_no: str, start: dt.date, end: dt.date) -> pd.DataFrame:
	"""Fetch daily OHLCV data for the given TWSE stock number."""
	frames: List[pd.DataFrame] = []
	for month_start in _month_iterator(start, end):
		params = {
			"response": "json",
			"date": month_start.strftime("%Y%m%d"),
			"stockNo": stock_no,
		}
		headers = {"User-Agent": "Mozilla/5.0"}
		response = requests.get(TWSE_STOCK_DAY_URL, params=params, headers=headers, timeout=10)
		response.raise_for_status()
		payload = response.json()
		if payload.get("stat") != "OK":
			raise TWSEFetchError(payload.get("stat", "Unknown error"))
		raw_rows = payload.get("data", [])
		columns = payload.get("fields", [])
		if not raw_rows:
			continue
		df = pd.DataFrame(raw_rows, columns=columns)
		frames.append(df)

	if not frames:
		raise TWSEFetchError("No data returned for the requested range")

	data = pd.concat(frames, ignore_index=True)
	rename_map = {
		"日期": "Date",
		"成交股數": "Volume",
		"成交金額": "Turnover",
		"開盤價": "Open",
		"最高價": "High",
		"最低價": "Low",
		"收盤價": "Close",
		"漲跌價差": "Change",
		"成交筆數": "Transactions",
	}
	available_cols = {k: v for k, v in rename_map.items() if k in data.columns}
	data = data.rename(columns=available_cols)
	data["Date"] = data["Date"].apply(_roc_to_date)

	def _clean_numeric(series: pd.Series) -> pd.Series:
		cleaned = series.astype(str).str.replace(",", "").str.replace("--", "0")
		return pd.to_numeric(cleaned, errors="coerce")

	for column in ["Open", "High", "Low", "Close", "Change"]:
		if column in data.columns:
			data[column] = _clean_numeric(data[column])

	for column in ["Volume", "Turnover", "Transactions"]:
		if column in data.columns:
			data[column] = _clean_numeric(data[column])

	data = data.sort_values("Date").reset_index(drop=True)
	mask = (data["Date"] >= start) & (data["Date"] <= end)
	return data.loc[mask].reset_index(drop=True)


__all__ = ["fetch_stock_history", "TWSEFetchError"]

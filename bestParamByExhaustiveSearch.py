import sys
import numpy as np
import pandas as pd


def _ema_series(prices, period):
    ema = np.full_like(prices, fill_value=np.nan, dtype=float)
    if len(prices) < period:
        return ema
    ema[period - 1] = np.mean(prices[:period])
    alpha = 2 / (period + 1)
    for idx in range(period, len(prices)):
        ema[idx] = alpha * prices[idx] + (1 - alpha) * ema[idx - 1]
    return ema


def _rsi_series(prices, period):
    rsi = np.full(len(prices), np.nan, dtype=float)
    if len(prices) <= period:
        return rsi

    deltas = np.diff(prices)
    gains = np.maximum(deltas, 0)
    losses = np.maximum(-deltas, 0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    if avg_loss == 0:
        rsi[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi[period] = 100 - 100 / (1 + rs)

    for idx in range(period + 1, len(prices)):
        gain = gains[idx - 1]
        loss = losses[idx - 1]
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss == 0:
            rsi[idx] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[idx] = 100 - 100 / (1 + rs)

    return rsi


def computeReturnRate(priceVec, fast_period, slow_period, rsi_period, buy_rsi_max, sell_rsi_min):
    fast_ema = _ema_series(priceVec, fast_period)
    slow_ema = _ema_series(priceVec, slow_period)
    rsi = _rsi_series(priceVec, rsi_period)

    capital = 1000
    stock_holding = 0

    for idx, price in enumerate(priceVec):
        if idx >= slow_period:
            fast_today = fast_ema[idx]
            slow_today = slow_ema[idx]
            fast_prev = fast_ema[idx - 1]
            slow_prev = slow_ema[idx - 1]

            if not np.isnan(fast_prev) and not np.isnan(slow_prev):
                rsi_today = rsi[idx]

                if fast_today > slow_today and fast_prev <= slow_prev and stock_holding == 0:
                    if np.isnan(rsi_today) or rsi_today <= buy_rsi_max:
                        stock_holding = capital / price
                        capital = 0
                elif fast_today < slow_today and fast_prev >= slow_prev and stock_holding > 0:
                    if np.isnan(rsi_today) or rsi_today >= sell_rsi_min:
                        capital = stock_holding * price
                        stock_holding = 0

    final_capital = capital + stock_holding * priceVec[-1]
    return (final_capital - 1000) / 1000


if __name__ == '__main__':
    returnRateBest = -1.00
    df = pd.read_csv(sys.argv[1])
    adjClose = df["Adj Close"].values

    fast_periods = list(range(4, 20, 2))
    slow_periods = list(range(24, 84, 4))
    rsi_periods = [10, 14, 20]
    buy_rsi_maxes = [55, 60, 65, 70]
    sell_rsi_mins = [40, 45, 50, 55]

    best = None

    for fast_period in fast_periods:
        print(f"fast_period={fast_period}")
        for slow_period in slow_periods:
            if slow_period <= fast_period:
                continue
            print(f"\tslow_period={slow_period}")
            for rsi_period in rsi_periods:
                print(f"\t\trsi_period={rsi_period}")
                for buy_rsi_max in buy_rsi_maxes:
                    for sell_rsi_min in sell_rsi_mins:
                        if sell_rsi_min >= buy_rsi_max:
                            continue
                        returnRate = computeReturnRate(
                            adjClose,
                            fast_period,
                            slow_period,
                            rsi_period,
                            buy_rsi_max,
                            sell_rsi_min,
                        )
                        print(
                            f"\t\t\tbuy_rsi_max={buy_rsi_max}, sell_rsi_min={sell_rsi_min} ==> returnRate={returnRate:.6f}"
                        )
                        if returnRate > returnRateBest:
                            best = (
                                fast_period,
                                slow_period,
                                rsi_period,
                                buy_rsi_max,
                                sell_rsi_min,
                            )
                            returnRateBest = returnRate

    fastPeriodBest, slowPeriodBest, rsiPeriodBest, buyRsiMaxBest, sellRsiMinBest = best
    print(
        "Best settings: fast_period=%d, slow_period=%d, rsi_period=%d, buy_rsi_max=%d, sell_rsi_min=%d ==> returnRate=%f"
        % (
            fastPeriodBest,
            slowPeriodBest,
            rsiPeriodBest,
            buyRsiMaxBest,
            sellRsiMinBest,
            returnRateBest,
        )
    )

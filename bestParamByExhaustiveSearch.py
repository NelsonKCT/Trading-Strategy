import sys
import heapq

import numpy as np
import pandas as pd

from strategy_core import StrategyParams, ema_series, wilder_rsi_series


EMA_CACHE = {}
RSI_CACHE = {}


def compute_return_rate(price_vec: np.ndarray, params: StrategyParams) -> float:
    fast_ema = EMA_CACHE[params.fast_period]
    slow_ema = EMA_CACHE[params.slow_period]
    rsi = RSI_CACHE[params.rsi_period]

    capital = 1000.0
    stock_holding = 0.0

    for idx, price in enumerate(price_vec):
        if idx == 0:
            continue

        fast_today = fast_ema[idx]
        slow_today = slow_ema[idx]
        fast_prev = fast_ema[idx - 1]
        slow_prev = slow_ema[idx - 1]

        if (
            np.isnan(fast_today)
            or np.isnan(slow_today)
            or np.isnan(fast_prev)
            or np.isnan(slow_prev)
        ):
            continue

        cross_up = fast_today > slow_today and fast_prev <= slow_prev
        cross_down = fast_today < slow_today and fast_prev >= slow_prev

        rsi_today = rsi[idx]

        if stock_holding == 0 and cross_up:
            if np.isnan(rsi_today) or rsi_today <= params.buy_rsi_max:
                stock_holding = capital / price
                capital = 0.0
                continue

        if stock_holding > 0:
            if (np.isnan(rsi_today) or rsi_today >= params.sell_rsi_min) and cross_down:
                capital = stock_holding * price
                stock_holding = 0.0

    final_capital = capital + stock_holding * price_vec[-1]
    return (final_capital - 1000.0) / 1000.0


if __name__ == '__main__':
    df = pd.read_csv(sys.argv[1])
    prices = df["Adj Close"].values.astype(float)

    fast_periods = list(range(2, 12))
    slow_periods = list(range(6, 40))
    rsi_periods = [2, 3, 4, 5, 7, 10]
    buy_rsi_maxes = list(range(48, 62, 2))
    sell_rsi_mins = list(range(28, 42, 2))

    ema_periods_needed = set(fast_periods + slow_periods)
    for period in ema_periods_needed:
        EMA_CACHE[period] = ema_series(prices, period)

    for period in rsi_periods:
        RSI_CACHE[period] = wilder_rsi_series(prices, period)

    best = None
    returnRateBest = -np.inf
    top_heap = []  # min-heap storing the top 5 return rates

    total = 0

    for fast_period in fast_periods:
        for slow_period in slow_periods:
            if slow_period <= fast_period:
                continue
            for rsi_period in rsi_periods:
                for buy_rsi_max in buy_rsi_maxes:
                    for sell_rsi_min in sell_rsi_mins:
                        if sell_rsi_min >= buy_rsi_max:
                            continue
                        total += 1
                        params = StrategyParams(
                            fast_period=fast_period,
                            slow_period=slow_period,
                            rsi_period=rsi_period,
                            buy_rsi_max=buy_rsi_max,
                            sell_rsi_min=sell_rsi_min,
                        )

                        rr = compute_return_rate(prices, params)

                        if rr > returnRateBest:
                            returnRateBest = rr
                            best = (
                                fast_period,
                                slow_period,
                                rsi_period,
                                buy_rsi_max,
                                sell_rsi_min,
                            )
                            print(
                                "New best: fast=%d slow=%d rsi=%d buy<=%d sell>=%d ==> rr=%f"
                                % (
                                    fast_period,
                                    slow_period,
                                    rsi_period,
                                    buy_rsi_max,
                                    sell_rsi_min,
                                    rr,
                                )
                            )

                        entry = (rr, fast_period, slow_period, rsi_period, buy_rsi_max, sell_rsi_min)
                        if len(top_heap) < 5:
                            heapq.heappush(top_heap, entry)
                        else:
                            if rr > top_heap[0][0]:
                                heapq.heapreplace(top_heap, entry)

    print("Evaluated %d combinations" % total)
    print("Top 5 settings:")
    for rr, fast_period, slow_period, rsi_period, buy_rsi_max, sell_rsi_min in sorted(top_heap, reverse=True):
        print(
            "rr=%f :: fast=%d slow=%d rsi=%d buy<=%d sell>=%d"
            % (
                rr,
                fast_period,
                slow_period,
                rsi_period,
                buy_rsi_max,
                sell_rsi_min,
            )
        )

    (fast_best, slow_best, rsi_best, buy_best, sell_best) = best
    print(
        "Best settings: fast_period=%d, slow_period=%d, rsi_period=%d, buy_rsi_max=%d, sell_rsi_min=%d ==> returnRate=%f"
        % (
            fast_best,
            slow_best,
            rsi_best,
            buy_best,
            sell_best,
            returnRateBest,
        )
    )

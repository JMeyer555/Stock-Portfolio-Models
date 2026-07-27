"""
Risk-based portfolio weighting for a custom stock basket, including
variance-minimizing portfolios subject to fixed return targets.

Requires:
    pip install yfinance PyPortfolioOpt pandas numpy

Run:
    python portfolio_weights_v2.py
"""

import numpy as np
import pandas as pd
import yfinance as yf

from pypfopt import risk_models, expected_returns
from pypfopt.efficient_frontier import EfficientFrontier
from pypfopt.hierarchical_portfolio import HRPOpt
from pypfopt import objective_functions

# ---------------------------------------------------------------------------
# 1. Define your basket
#    Micron (MU) replaces the DRAM ETF here since DRAM only launched in
#    April 2026 and doesn't have 3 years of history.
#    Eaton (ETN) replaces GE Vernova (GEV) - similar "AI needs power
#    infrastructure" theme, but with much longer trading history than GEV's
#    2024 spinoff, so it no longer truncates the 3-year window for everyone.
# ---------------------------------------------------------------------------
tickers = [
    "NVDA",  # Nvidia
    "ORCL",  # Oracle
    "AMZN",  # Amazon
    "META",  # Meta
    "CEG",   # Constellation Energy
    "MU",    # Micron
    "NOW",   # ServiceNow
    "PLTR",  # Palantir
    "CHAT",  # Roundhill Generative AI & Technology ETF
    "GOOGL", # Google/Alphabet
    "ETN",   # Eaton Corporation
    "MSFT",  # Microsoft
    "IBM",   # IBM
    "VRT",   # Vertiv
    "AVGO",  # Broadcom
    "SOFI",  # SoFi
]

LOOKBACK_YEARS = 3
TARGET_RETURNS = [0.20, 0.30, 0.40, 0.50]
RISK_FREE_RATE = 0.04

# ---------------------------------------------------------------------------
# 2. Pull price history
# ---------------------------------------------------------------------------
def get_prices(tickers, years=LOOKBACK_YEARS):
    data = yf.download(tickers, period=f"{years}y", auto_adjust=True)["Close"]
    data = data.dropna(axis=1, how="all")
    missing = set(tickers) - set(data.columns)
    if missing:
        print(f"Warning: no data found for {missing} - check tickers.")
    data = data.dropna()
    print(f"Using {len(data)} trading days across {data.shape[1]} tickers "
          f"({data.index[0].date()} to {data.index[-1].date()})\n")
    return data


# ---------------------------------------------------------------------------
# 3. Weighting methods
# ---------------------------------------------------------------------------
def hierarchical_risk_parity(prices):
    rets = prices.pct_change().dropna()
    hrp = HRPOpt(rets)
    hrp.optimize()
    return pd.Series(hrp.clean_weights())


def max_sharpe(prices, mu, S, risk_free_rate=RISK_FREE_RATE):
    ef = EfficientFrontier(mu, S, weight_bounds=(0, 1))
    ef.add_objective(objective_functions.L2_reg, gamma=0.1)
    ef.max_sharpe(risk_free_rate=risk_free_rate)
    return pd.Series(ef.clean_weights())


def min_variance(prices, S):
    ef = EfficientFrontier(None, S, weight_bounds=(0, 1))
    ef.min_volatility()
    return pd.Series(ef.clean_weights())


def target_return_portfolio(mu, S, target):
    """Minimum-variance portfolio subject to hitting `target` expected return."""
    ef = EfficientFrontier(mu, S, weight_bounds=(0, 1))
    ef.add_objective(objective_functions.L2_reg, gamma=0.1)
    try:
        ef.efficient_return(target_return=target)
        return pd.Series(ef.clean_weights())
    except Exception as e:
        print(f"  Target {target:.0%} infeasible with this asset set: {e}")
        return pd.Series(np.nan, index=mu.index)


# ---------------------------------------------------------------------------
# 4. Run and compare
# ---------------------------------------------------------------------------
def main():
    prices = get_prices(tickers)

    mu = expected_returns.capm_return(prices)
    S = risk_models.CovarianceShrinkage(prices).ledoit_wolf()

    print("CAPM-estimated annual expected returns (input to the optimizer):")
    print(mu.sort_values(ascending=False).apply(lambda x: f"{x:.1%}"))
    print()

    results = {
        "Min Variance": min_variance(prices, S),
        "HRP": hierarchical_risk_parity(prices),
        "Max Sharpe (L2-reg)": max_sharpe(prices, mu, S),
    }

    for target in TARGET_RETURNS:
        label = f"Target {int(target*100)}% Return"
        results[label] = target_return_portfolio(mu, S, target)

    results_df = pd.DataFrame(results).round(4)

    pd.set_option("display.float_format", "{:.2%}".format)
    print("Weights by method:\n")
    print(results_df)

    # Portfolio-level stats for each method
    rets = prices.pct_change().dropna()
    cov = rets.cov() * 252

    print("\nAnnualized portfolio volatility and expected return by method:")
    for col in results_df.columns:
        w = results_df[col].fillna(0).values
        port_vol = np.sqrt(w @ cov.values @ w)
        port_ret = float((results_df[col].fillna(0) * mu).sum())
        print(f"  {col:22s}: vol={port_vol:.2%}   expected return={port_ret:.2%}")


if __name__ == "__main__":
    main()

"""Stock Portfolio Tracker - tools for analyzing and comparing stock performance."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_prices(filepath):
    """Load stock closing prices from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file from Yahoo Finance.

    Returns
    -------
    pd.DataFrame
        DataFrame with Date as index and Close prices.
    """
    df = pd.read_csv(filepath)
    # convert Date column from string to datetime for time series plotting
    df['Date'] = pd.to_datetime(df['Date'])
    # set Date as index so rows are labeled by date for time series operations
    df = df.set_index('Date')
    # use double brackets to return a DataFrame instead of a Series
    # final table has only Date index and Close column
    return df[['Close']]

    
def compute_returns(prices_df):
    """Compute daily percentage returns from closing prices.

    Parameters
    ----------
    prices_df : pd.DataFrame
        DataFrame with Date index and Close prices.

    Returns
    -------
    pd.DataFrame
        DataFrame with daily percentage returns.
    """
    # calculate daily percentage change between each closing price 
    # formula: ((today's price - yesterday's price) / yesterday's price)
    returns = prices_df.pct_change()
    # remove first row since it has no previous day to compare to
    returns = returns.dropna()
    return returns


def sharpe_ratio(returns, rf_rate=0.0):
    """Compute the annualized Sharpe ratio of a stock.

    Parameters
    ----------
    returns : pd.DataFrame
        DataFrame of daily percentage returns.
    rf_rate : float, optional
        Daily risk-free rate. Default is 0.0.

    Returns
    -------
    float
        Annualized Sharpe ratio.
    """
    # subtract risk-free rate from each daily return to get how much the stock earned above a risk free investment
    excess_returns = returns['Close'] - rf_rate
    # divide mean excess return by standard deviation then multiply by sqrt(252) to annualize to a yearly number
    sharpe = excess_returns.mean() / excess_returns.std() * np.sqrt(252)
    # convert to float and round to 4 decimal places
    return round(float(sharpe), 4)


def portfolio_return(returns_dict, weights):
    """Compute the weighted average return of a portfolio.

    Parameters
    ----------
    returns_dict : dict
        Dictionary of ticker names to mean daily returns.
    weights : dict
        Dictionary of ticker names to portfolio weights. Must sum to 1.

    Returns
    -------
    float
        Weighted average portfolio return.
    """
    # multiply each stock's return by its weight and sum them up
    total = 0
    for ticker in returns_dict:
        total += returns_dict[ticker] * weights[ticker]
    # round to 4 decimal places for clean output
    return round(total, 4)


def plot_performance(prices_df, ticker='Stock'):
    """Plot cumulative returns of a stock over time.

    Parameters
    ----------
    prices_df : pd.DataFrame
        DataFrame with Date index and Close prices.
    ticker : str, optional
        Stock ticker label for the chart. Default is 'Stock'.

    Returns
    -------
    None
        Displays a matplotlib chart.
    """
    # add 1 to each daily return and multiply them together cumulatively to get growth of $1
    cumulative = (1 + prices_df.pct_change().dropna()).cumprod()
    plt.figure(figsize=(10, 5))
    # draw the line using dates as x axis and cumulative returns as y axis
    plt.plot(cumulative.index, cumulative['Close'])
    plt.title(ticker + ' Cumulative Returns')
    plt.xlabel('Date')
    plt.ylabel('Growth of $1')
    plt.grid(True)
    plt.show()

"""Tests for Stock Portfolio Tracker functions."""

import unittest
import pandas as pd
import numpy as np
import module


class TestLoadPrices(unittest.TestCase):

    def test_load_prices_has_close_column(self):
        # loaded data should have a Close column
        df = module.load_prices('AAPL.csv')
        self.assertIn('Close', df.columns)


class TestComputeReturns(unittest.TestCase):

    def test_compute_returns_first_value_is_correct(self):
        # first return from 100 to 110 should be 0.1 (10%)
        prices = pd.DataFrame({'Close': [100.0, 110.0, 99.0]})
        returns = module.compute_returns(prices)
        self.assertAlmostEqual(returns.loc[1, 'Close'], 0.1, places=4)

    def test_compute_returns_drops_na(self):
        # first row should be dropped leaving no NaN values
        prices = pd.DataFrame({'Close': [100.0, 110.0, 99.0]})
        returns = module.compute_returns(prices)
        self.assertFalse(returns.isnull().values.any())


class TestSharpeRatio(unittest.TestCase):

    def test_sharpe_ratio_returns_positive_for_positive_returns(self):
        # flat positive returns should give a positive Sharpe
        returns = pd.DataFrame({'Close': [0.01] * 100})
        result = module.sharpe_ratio(returns)
        self.assertGreater(result, 0)


class TestPortfolioReturn(unittest.TestCase):

    def test_portfolio_return_weighted_average_is_correct(self):
        # weighted average of known returns should equal expected result
        returns_dict = {'AAPL': 0.2, 'MSFT': 0.1, 'NVDA': 0.3}
        weights = {'AAPL': 0.4, 'MSFT': 0.3, 'NVDA': 0.3}
        result = module.portfolio_return(returns_dict, weights)
        # 0.2*0.4 + 0.1*0.3 + 0.3*0.3 = 0.08 + 0.03 + 0.09 = 0.2
        self.assertAlmostEqual(result, 0.2, places=4)


if __name__ == '__main__':
    unittest.main()
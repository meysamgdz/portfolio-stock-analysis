import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from modules.FatTailStock import FatTailStock as fts


class ModernPortfolioTheory(fts):
    def __init__(self, data: pd.DataFrame, asset_type: str = "powerlaw", big_loss: float = 0.20):
        """
        Initializes the ModernPortfolioTheory class.

        Args:
            data (pd.DataFrame): Stock price data with tickers as columns.
            asset_type (str): Type of asset return distribution.
                              Options: "normal", "powerlaw".
            big_loss (float): Loss threshold as a fraction (0.20 = a 20% loss). It scales the reported
                              loss probability but does not change which portfolio has the lowest risk.
        """
        super().__init__(data)
        self.asset_type = asset_type.lower()
        self.n_assets: int = self.data.shape[1]
        self.n_days: int = 252
        self.get_fat_tail_metrics()  # Compute α, lognormal σ, kurtosis etc.
        self.big_loss = big_loss
        self._data_test = None
        self.w_opt = None
        self._results = None
        self._lowest_risk_indx = None

        self._validate_inputs_mpt()

    def _validate_inputs_mpt(self) -> None:
        """Validate constructor inputs"""
        if not isinstance(self.data, pd.DataFrame) or self.data.empty:
            raise ValueError("Input data must be a non-empty DataFrame")
        valid_types = ["normal", "powerlaw"]
        if self.asset_type not in valid_types:
            raise ValueError(f"Invalid asset_type: {self.asset_type}")
        if self.data.isna().any().any():
            raise ValueError("Input data contains missing values.")
    # Getters
    @property
    def data_test(self):
        """Gets the variables value."""
        return self._data_test

    # Setters
    @data_test.setter
    def data_test(self, new_data):
        """Sets the variable to its new value.
        Args:
            new_data: Variable's new value.
        """
        if not isinstance(new_data, pd.DataFrame):
            raise ValueError("Data must be a Pandas DataFrame!")
        self._data_test = new_data

    def compute_mpt_params(self, n_portfolios: int = 10000, n_paths: int = 1000,
                           min_return: float | None = None) -> None:
        """
        Runs the appropriate portfolio simulation based on the selected asset type.

        Args:
            n_portfolios (int): Number of portfolios to simulate.
            n_paths (int): Number of simulated one-year return paths.
            min_return (float, optional): Minimum expected annual return as a fraction. None means no constraint.
        """
        if self.asset_type == "powerlaw":
            self._results, self.w_opt, self._lowest_risk_indx = self.powerlaw_assets(
                n_portfolios, n_paths, min_return)
        elif self.asset_type == "normal":
            self._results, self.w_opt, self._lowest_risk_indx = self.norm_assets(
                n_portfolios, n_paths, min_return)
        else:
            raise ValueError(f"Invalid asset_type: {self.asset_type}")

    @staticmethod
    def _lowest_risk_index(risk: np.ndarray, expected_return: np.ndarray, min_return: float | None) -> int:
        """Index of the lowest-risk portfolio whose expected return is at least min_return."""
        if min_return is None:
            return np.argmin(risk)
        feasible = expected_return >= min_return
        if not feasible.any():
            raise ValueError(f"No simulated portfolio reaches the minimum return of {min_return:.1%}; "
                             f"the highest expected return is {expected_return.max():.1%}.")
        return np.argmin(np.where(feasible, risk, np.inf))

    @staticmethod
    def _capped_pareto_mean(x_min: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Mean of min(X, 1) for a power law X with threshold x_min and survival exponent k."""
        log_x_min = np.log(x_min)
        # Integral of the survival function from x_min to 1; its limit at k = 1 is -x_min * log(x_min)
        with np.errstate(divide="ignore", invalid="ignore"):
            integral = x_min * np.expm1((k - 1) * log_x_min) / (1 - k)
        return x_min + np.where(np.isclose(k, 1), -x_min * log_x_min, integral)

    def sample_mixed_returns(self):
        """
        Simulates daily returns with a Gaussian body and power-law loss and gain tails.

        Single-day moves are capped at 100%, and each asset is shifted so that its expected
        daily return equals its historical mean.

        Returns:
            np.ndarray: Simulated returns, shape (n_assets, n_days).
        """
        mu = self.lin_returns.mean().values[:, np.newaxis]
        sigma = self.lin_returns.std().values[:, np.newaxis]
        alpha_left, x_min_left = np.array(self.alpha.loc["left"].tolist()).T[:, :, np.newaxis]
        alpha_right, x_min_right = np.array(self.alpha.loc["right"].tolist()).T[:, :, np.newaxis]
        # alpha is the density exponent, so the survival function decays with k = alpha - 1.
        k_left, k_right = alpha_left - 1, alpha_right - 1

        # Sample the Gaussian body, then replace everything beyond the thresholds with power-law moves
        size = (self.n_assets, self.n_days)
        body = np.random.normal(loc=mu, scale=sigma, size=size)
        u = 1 - np.random.uniform(0, 1, size)  # in (0, 1]
        losses = np.minimum(x_min_left * u ** (-1 / k_left), 1)
        gains = np.minimum(x_min_right * u ** (-1 / k_right), 1)
        returns = np.where(body < -x_min_left, -losses, np.where(body > x_min_right, gains, body))

        # Replacing the tails moves the mean, so shift it back to the historical one
        z_left, z_right = (-x_min_left - mu) / sigma, (x_min_right - mu) / sigma
        p_left, p_right = norm.cdf(z_left), norm.sf(z_right)
        mean = (mu * (1 - p_left - p_right) - sigma * (norm.pdf(z_right) - norm.pdf(z_left))
                - p_left * self._capped_pareto_mean(x_min_left, k_left)
                + p_right * self._capped_pareto_mean(x_min_right, k_right))
        return np.maximum(returns + mu - mean, -1)  # A stock cannot lose more than 100%

    def norm_assets(self, n_portfolios: int = 10000, n_paths: int = 1000,
                    min_return: float | None = None) -> tuple:
        """
        Simulates portfolios assuming uncorrelated Gaussian returns and variance as risk.

        Args:
            n_portfolios (int): Number of portfolios to simulate.
            n_paths (int): Number of simulated one-year return paths.
            min_return (float, optional): Minimum expected annual return as a fraction.
        """
        results = np.zeros((3, n_portfolios))
        w = np.random.dirichlet(np.ones(self.n_assets), n_portfolios)
        w /= np.tile(w.sum(axis=1), (self.n_assets, 1)).T
        for j in range(n_paths):
            returns = self.sample_mixed_returns()
            cov_mat = np.cov(returns)*self.n_days
            returns = (1 + returns).prod(axis=1) - 1
            return_tot = w @ returns
            vol = np.einsum('ki,ij,kj->k', w, cov_mat, w)**0.5
            sharpe = return_tot / vol

            results[0, :] += vol
            results[1, :] += return_tot
            results[2, :] += sharpe
        results /= n_paths
        lowest_risk_indx = self._lowest_risk_index(results[0, :], results[1, :], min_return)
        return results, w[lowest_risk_indx, :], lowest_risk_indx

    def powerlaw_assets(self, n_portfolios: int = 10000, n_paths: int = 1000,
                        min_return: float | None = None) -> tuple:
        """
        Simulates portfolios under power-law-distributed tail losses using log tail risk.

        Args:
            n_portfolios (int): Number of portfolios to simulate.
            n_paths (int): Number of simulated one-year return paths (used for the expected return).
            min_return (float, optional): Minimum expected annual return as a fraction.
        """
        mu = self.lin_returns.mean().values
        sigma = self.lin_returns.std().values
        alpha = np.array([item[0] for _, item in self.alpha.loc["left"].items()])
        x_min = np.array([item[1] for _, item in self.alpha.loc["left"].items()])

        # Changing variable to fit the definition of the book [Theory of finance, jean-philippe-bouchaud]
        # In the book notation: A = x_min, mu = alpha-1.
        mu_eff = alpha.min() - 1  # Smallest exponents dominates when x->\inf
        A_pow_mu = x_min**mu_eff

        # Scale the tail for the total (Gaussian + powerlaw) to sum to 1, using each asset's own threshold
        tail_tot_prob = norm.cdf(x=-x_min, loc=mu, scale=sigma)
        A_pow_mu *= tail_tot_prob

        # Tail covariance matrix
        tail_cov = self.compute_tail_covariance(mu_eff)

        results = np.zeros((3, n_portfolios))
        w = np.random.dirichlet(np.ones(self.n_assets), n_portfolios)
        w /= np.tile(w.sum(axis=1), (self.n_assets, 1)).T

        # The tail risk is analytical, so it does not depend on the simulated paths.
        uncorrelated_term = np.sum(w ** mu_eff * A_pow_mu, axis=1)
        correlated_term = np.einsum('ki,ij,kj->k', (w ** mu_eff) ** 0.5, tail_cov, (w ** mu_eff) ** 0.5)
        results[0, :] = np.log(uncorrelated_term + correlated_term)
        results[2, :] = results[0, :] - mu_eff * np.log(self.big_loss)

        # The expected return is averaged over the simulated paths.
        for _ in range(n_paths):
            returns = (1 + self.sample_mixed_returns()).prod(axis=1) - 1
            results[1, :] += w @ returns
        results[1, :] /= n_paths
        lowest_risk_indx = self._lowest_risk_index(results[2, :], results[1, :], min_return)

        return results, w[lowest_risk_indx, :], lowest_risk_indx

    def compute_tail_covariance(self, mu_eff: float) -> np.ndarray:
        """
        Estimates the tail covariance matrix based on Bouchaud's formulation (§ 11.1.5).

        Args:
            mu_eff (float): Effective tail exponent (alpha_min - 1)

        Returns:
            np.ndarray: Tail covariance matrix
        """
        # Extreme events: left-tail thresholding
        x_min = np.array([item[1] for _, item in self.alpha.loc["left"].items()])
        extreme_mask = self.lin_returns.lt(-x_min).T  # Shape: (n_assets, n_days)

        # Indicator for tail events (1 if in tail, 0 otherwise)
        tail_events = extreme_mask.astype(float)

        # Weighting by power-law scaling
        A_mu = x_min ** mu_eff
        scale = np.outer(A_mu, A_mu)

        # Compute co-occurrence matrix of extreme events
        co_events = np.cov(tail_events)
        C_t = co_events * scale  # Elementwise scaling

        return C_t

    def compute_test_return(self, data_test: pd.DataFrame) -> float:
        """
        Computes the potential return on the test data using the w computed from the train data.

        Args:
            data_test: The test data

        Return:
            A float denoting the potetial return.
        """
        if not isinstance(data_test, pd.DataFrame):
            raise ValueError("Test data must be a DataFrame.")
        if set(data_test.columns) != set(self.data.columns):
            raise ValueError("Test data columns must match training data.")

        self.data_test = data_test
        returns = self.data_test.pct_change().dropna()
        returns = (1 + returns).prod(axis=0) - 1
        # Align by ticker: w_opt follows the column order of the training data.
        return_tot = self.w_opt @ returns[self.data.columns]

        return return_tot

    def plot_frontier(self) -> tuple:
        """
        Utility function to plot the efficient frontier and best portfolio.
        """
        print(f"\nBest Portfolio:")
        print(f"Return: {self._results[1, self._lowest_risk_indx]:.2f}")
        if self.asset_type == "powerlaw":
            print(f"Risk = Logarithm of loss probability ≥ {self.big_loss:.0%} : {self._results[2, self._lowest_risk_indx]:.2f}")
            xlabel = r"Tail Risk $log(∑ wᵢ^μ Aᵢ^μ)$"
            colorbar = r"Return-risk trade-off (tail risk - $log(l^μ)$)"
        else:
            print(f"Risk = Standard deviation: {self._results[0, self._lowest_risk_indx]:.2f}")
            log_loss_prob = norm.logcdf(x=-self.big_loss, loc=self._results[1, self._lowest_risk_indx],
                                        scale=self._results[0, self._lowest_risk_indx])
            print(f"Risk = Logarithm of loss probability ≥ {self.big_loss:.0%} : {log_loss_prob:.2f}")
            xlabel = "Risk (standard deviation)"
            colorbar = "Return-risk trade-off (Sharpe)"
        print(f"Weights: {np.round(self.w_opt, 3)}")

        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        sc = ax.scatter(self._results[0, :], self._results[1, :], c=self._results[2, :], cmap="plasma", alpha=0.6)
        plt.colorbar(sc, label=colorbar)
        plt.xlabel(xlabel)
        plt.ylabel("Annual Return")
        plt.title("Efficient Frontier for Different Portfolios")
        plt.grid(True)

        return fig, ax

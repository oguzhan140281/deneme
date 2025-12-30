"""
Quantile-on-Quantile (QQ) Regression
====================================

Based on Sim & Zhou (2015) methodology.

This implementation analyzes the relationship between variables
across different quantile levels of both dependent and independent variables.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("viridis")


class QuantileOnQuantileRegression:
    """
    Quantile-on-Quantile Regression Implementation

    This class implements the QQ regression methodology where we estimate
    the effect of X on Y at different quantile combinations.

    Parameters
    ----------
    tau_y : array-like
        Quantiles of Y to estimate (default: 0.05 to 0.95)
    tau_x : array-like
        Quantiles of X for conditioning (default: 0.05 to 0.95)
    bandwidth : float
        Bandwidth for local estimation (default: 0.05)
    """

    def __init__(self,
                 tau_y: np.ndarray = None,
                 tau_x: np.ndarray = None,
                 bandwidth: float = 0.05):

        self.tau_y = tau_y if tau_y is not None else np.arange(0.05, 1.0, 0.05)
        self.tau_x = tau_x if tau_x is not None else np.arange(0.05, 1.0, 0.05)
        self.bandwidth = bandwidth

        self.beta0_ = None
        self.beta1_ = None
        self.x_quantiles_ = None
        self.is_fitted_ = False

    def _gaussian_kernel(self, u: np.ndarray) -> np.ndarray:
        """Gaussian kernel function"""
        return norm.pdf(u)

    def _compute_weights(self, x: np.ndarray, x_q: float) -> np.ndarray:
        """Compute kernel weights centered at x_q"""
        u = (x - x_q) / (self.bandwidth * np.std(x))
        weights = self._gaussian_kernel(u)
        weights = weights / np.sum(weights)
        return weights

    def fit(self, y: np.ndarray, x: np.ndarray) -> 'QuantileOnQuantileRegression':
        """
        Fit the QQ regression model

        Parameters
        ----------
        y : array-like
            Dependent variable
        x : array-like
            Independent variable

        Returns
        -------
        self : QuantileOnQuantileRegression
            Fitted model
        """
        y = np.asarray(y).flatten()
        x = np.asarray(x).flatten()

        if len(y) != len(x):
            raise ValueError("y and x must have the same length")

        self.y_ = y
        self.x_ = x
        self.n_ = len(y)

        n_tau_y = len(self.tau_y)
        n_tau_x = len(self.tau_x)

        # Calculate X quantiles
        self.x_quantiles_ = np.quantile(x, self.tau_x)

        # Initialize coefficient matrices
        self.beta0_ = np.zeros((n_tau_y, n_tau_x))
        self.beta1_ = np.zeros((n_tau_y, n_tau_x))

        # Main estimation loop
        print("Fitting QQ Regression...")
        for j, tau_x_val in enumerate(self.tau_x):
            x_q = self.x_quantiles_[j]

            # Compute weights
            weights = self._compute_weights(x, x_q)

            # Center X
            x_centered = x - x_q
            X_design = sm.add_constant(x_centered)

            for i, tau_y_val in enumerate(self.tau_y):
                try:
                    # Weighted quantile regression
                    model = QuantReg(y, X_design)
                    result = model.fit(q=tau_y_val, max_iter=1000)

                    # Weight adjustment through resampling approximation
                    # For weighted QR, we use importance sampling
                    weighted_result = self._weighted_quantile_regression(
                        y, x_centered, weights, tau_y_val
                    )

                    self.beta0_[i, j] = weighted_result[0]
                    self.beta1_[i, j] = weighted_result[1]

                except Exception as e:
                    self.beta0_[i, j] = np.nan
                    self.beta1_[i, j] = np.nan

        self.is_fitted_ = True
        print("Fitting complete!")
        return self

    def _weighted_quantile_regression(self, y: np.ndarray, x: np.ndarray,
                                       weights: np.ndarray, tau: float) -> Tuple[float, float]:
        """
        Perform weighted quantile regression using importance sampling
        """
        # Normalize weights
        w = weights / np.sum(weights)

        # Resample based on weights (importance sampling approximation)
        n_resample = min(len(y), 500)
        indices = np.random.choice(len(y), size=n_resample, replace=True, p=w)

        y_w = y[indices]
        x_w = x[indices]

        X_design = sm.add_constant(x_w)

        try:
            model = QuantReg(y_w, X_design)
            result = model.fit(q=tau, max_iter=1000)
            return result.params[0], result.params[1]
        except:
            return np.nan, np.nan

    def bootstrap_ci(self, n_bootstrap: int = 100,
                     confidence: float = 0.95) -> dict:
        """
        Compute bootstrap confidence intervals

        Parameters
        ----------
        n_bootstrap : int
            Number of bootstrap replications
        confidence : float
            Confidence level

        Returns
        -------
        dict : Dictionary with lower/upper bounds and standard errors
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted first")

        print(f"Running {n_bootstrap} bootstrap replications...")

        n_tau_y = len(self.tau_y)
        n_tau_x = len(self.tau_x)

        beta1_boot = np.zeros((n_tau_y, n_tau_x, n_bootstrap))

        for b in range(n_bootstrap):
            if (b + 1) % 20 == 0:
                print(f"  Bootstrap iteration {b + 1}/{n_bootstrap}")

            # Bootstrap sample
            idx = np.random.choice(self.n_, self.n_, replace=True)
            y_boot = self.y_[idx]
            x_boot = self.x_[idx]

            # Fit on bootstrap sample
            qq_boot = QuantileOnQuantileRegression(
                tau_y=self.tau_y,
                tau_x=self.tau_x,
                bandwidth=self.bandwidth
            )

            try:
                # Suppress print during bootstrap
                import io
                import sys
                old_stdout = sys.stdout
                sys.stdout = io.StringIO()
                qq_boot.fit(y_boot, x_boot)
                sys.stdout = old_stdout

                beta1_boot[:, :, b] = qq_boot.beta1_
            except:
                beta1_boot[:, :, b] = np.nan

        alpha = 1 - confidence

        result = {
            'beta1_lower': np.nanpercentile(beta1_boot, alpha/2 * 100, axis=2),
            'beta1_upper': np.nanpercentile(beta1_boot, (1 - alpha/2) * 100, axis=2),
            'beta1_se': np.nanstd(beta1_boot, axis=2),
            'confidence': confidence
        }

        print("Bootstrap complete!")
        return result

    def summary(self) -> None:
        """Print summary statistics"""
        if not self.is_fitted_:
            raise ValueError("Model must be fitted first")

        print("\n" + "="*50)
        print("   Quantile-on-Quantile Regression Summary")
        print("="*50)

        print(f"\nData:")
        print(f"  Sample size: {self.n_}")
        print(f"  Y quantiles: {len(self.tau_y)} ({self.tau_y.min():.2f} to {self.tau_y.max():.2f})")
        print(f"  X quantiles: {len(self.tau_x)} ({self.tau_x.min():.2f} to {self.tau_x.max():.2f})")
        print(f"  Bandwidth: {self.bandwidth}")

        print(f"\nBeta1 (Slope) Statistics:")
        print(f"  Min: {np.nanmin(self.beta1_):.4f}")
        print(f"  Max: {np.nanmax(self.beta1_):.4f}")
        print(f"  Mean: {np.nanmean(self.beta1_):.4f}")
        print(f"  Median: {np.nanmedian(self.beta1_):.4f}")
        print(f"  Std Dev: {np.nanstd(self.beta1_):.4f}")

        # Find extremes
        max_idx = np.unravel_index(np.nanargmax(self.beta1_), self.beta1_.shape)
        min_idx = np.unravel_index(np.nanargmin(self.beta1_), self.beta1_.shape)

        print(f"\nExtreme Values:")
        print(f"  Highest β₁ at τ_y={self.tau_y[max_idx[0]]:.2f}, τ_x={self.tau_x[max_idx[1]]:.2f}")
        print(f"  Lowest β₁ at τ_y={self.tau_y[min_idx[0]]:.2f}, τ_x={self.tau_x[min_idx[1]]:.2f}")
        print("="*50)


def plot_qq_heatmap(qq_model: QuantileOnQuantileRegression,
                    coef: str = 'beta1',
                    title: str = None,
                    save_path: str = None,
                    figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
    """
    Create heatmap visualization of QQ coefficients
    """
    if not qq_model.is_fitted_:
        raise ValueError("Model must be fitted first")

    z = qq_model.beta1_ if coef == 'beta1' else qq_model.beta0_

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(z, aspect='auto', origin='lower',
                   extent=[qq_model.tau_x.min(), qq_model.tau_x.max(),
                          qq_model.tau_y.min(), qq_model.tau_y.max()],
                   cmap='viridis')

    cbar = plt.colorbar(im, ax=ax, label=f'{coef} Coefficient')

    ax.set_xlabel(r'Quantile of X ($\tau_x$)', fontsize=12)
    ax.set_ylabel(r'Quantile of Y ($\tau_y$)', fontsize=12)

    if title is None:
        title = f'QQ Regression: {coef} Coefficients'
    ax.set_title(title, fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


def plot_qq_contour(qq_model: QuantileOnQuantileRegression,
                    coef: str = 'beta1',
                    title: str = None,
                    save_path: str = None,
                    figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
    """
    Create contour plot of QQ coefficients
    """
    if not qq_model.is_fitted_:
        raise ValueError("Model must be fitted first")

    z = qq_model.beta1_ if coef == 'beta1' else qq_model.beta0_

    fig, ax = plt.subplots(figsize=figsize)

    X, Y = np.meshgrid(qq_model.tau_x, qq_model.tau_y)

    cs = ax.contourf(X, Y, z, levels=15, cmap='viridis')
    ax.contour(X, Y, z, levels=15, colors='white', linewidths=0.5, alpha=0.5)

    cbar = plt.colorbar(cs, ax=ax, label=f'{coef} Coefficient')

    ax.set_xlabel(r'Quantile of X ($\tau_x$)', fontsize=12)
    ax.set_ylabel(r'Quantile of Y ($\tau_y$)', fontsize=12)

    if title is None:
        title = f'QQ Regression: {coef} Contour Plot'
    ax.set_title(title, fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


def plot_qq_3d(qq_model: QuantileOnQuantileRegression,
               coef: str = 'beta1',
               title: str = None,
               save_path: str = None,
               figsize: Tuple[int, int] = (12, 9)) -> plt.Figure:
    """
    Create 3D surface plot of QQ coefficients
    """
    if not qq_model.is_fitted_:
        raise ValueError("Model must be fitted first")

    z = qq_model.beta1_ if coef == 'beta1' else qq_model.beta0_

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    X, Y = np.meshgrid(qq_model.tau_x, qq_model.tau_y)

    surf = ax.plot_surface(X, Y, z, cmap='viridis',
                           edgecolor='none', alpha=0.9)

    ax.set_xlabel(r'$\tau_x$', fontsize=11)
    ax.set_ylabel(r'$\tau_y$', fontsize=11)
    ax.set_zlabel(f'{coef}', fontsize=11)

    if title is None:
        title = f'QQ Regression: 3D Surface ({coef})'
    ax.set_title(title, fontsize=14)

    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label=coef)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


def plot_qq_slices(qq_model: QuantileOnQuantileRegression,
                   fixed_quantiles: List[float] = [0.1, 0.5, 0.9],
                   fixed_axis: str = 'x',
                   bootstrap_result: dict = None,
                   save_path: str = None,
                   figsize: Tuple[int, int] = (12, 5)) -> plt.Figure:
    """
    Create slice plots at fixed quantile levels
    """
    if not qq_model.is_fitted_:
        raise ValueError("Model must be fitted first")

    fig, axes = plt.subplots(1, len(fixed_quantiles), figsize=figsize, sharey=True)

    if len(fixed_quantiles) == 1:
        axes = [axes]

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(fixed_quantiles)))

    for idx, (q, ax) in enumerate(zip(fixed_quantiles, axes)):
        if fixed_axis == 'x':
            j = np.argmin(np.abs(qq_model.tau_x - q))
            actual_q = qq_model.tau_x[j]
            x_vals = qq_model.tau_y
            y_vals = qq_model.beta1_[:, j]
            xlabel = r'$\tau_y$'
            title = f'$\\tau_x$ = {actual_q:.2f}'
        else:
            i = np.argmin(np.abs(qq_model.tau_y - q))
            actual_q = qq_model.tau_y[i]
            x_vals = qq_model.tau_x
            y_vals = qq_model.beta1_[i, :]
            xlabel = r'$\tau_x$'
            title = f'$\\tau_y$ = {actual_q:.2f}'

        ax.plot(x_vals, y_vals, color=colors[idx], linewidth=2, label='β₁')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

        if bootstrap_result is not None:
            if fixed_axis == 'x':
                lower = bootstrap_result['beta1_lower'][:, j]
                upper = bootstrap_result['beta1_upper'][:, j]
            else:
                lower = bootstrap_result['beta1_lower'][i, :]
                upper = bootstrap_result['beta1_upper'][i, :]

            ax.fill_between(x_vals, lower, upper, alpha=0.2, color=colors[idx])

        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel(r'$\beta_1$ Coefficient', fontsize=11)

    plt.suptitle('QQ Regression: Coefficient Slices', fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


def generate_example_data(n: int = 500, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic data with heterogeneous dependence
    """
    np.random.seed(seed)

    x = np.random.normal(0, 1, n)
    epsilon = np.random.normal(0, 1, n)

    # Create heterogeneous dependence structure
    # - Stronger effect in tails
    # - Location-scale model with varying coefficients
    q25 = np.percentile(x, 25)
    q75 = np.percentile(x, 75)

    y = (0.5 * x +
         0.3 * x * (x < q25) +
         0.8 * x * (x > q75) +
         (1 + 0.5 * np.abs(x)) * epsilon)

    return y, x


def run_full_analysis(y: np.ndarray = None,
                      x: np.ndarray = None,
                      output_dir: str = '.') -> QuantileOnQuantileRegression:
    """
    Run complete QQ regression analysis with visualizations
    """
    print("\n" + "="*60)
    print("    Quantile-on-Quantile Regression Analysis")
    print("="*60)

    # Generate data if not provided
    if y is None or x is None:
        print("\nGenerating synthetic data with heterogeneous dependence...")
        y, x = generate_example_data(n=500)
        print(f"  Sample size: {len(y)}")

    # Create and fit model
    print("\n" + "-"*40)
    tau_y = np.arange(0.1, 1.0, 0.1)
    tau_x = np.arange(0.1, 1.0, 0.1)

    qq = QuantileOnQuantileRegression(
        tau_y=tau_y,
        tau_x=tau_x,
        bandwidth=0.05
    )

    qq.fit(y, x)

    # Summary
    qq.summary()

    # Create visualizations
    print("\n" + "-"*40)
    print("Creating visualizations...")

    # 1. Heatmap
    fig1 = plot_qq_heatmap(qq, coef='beta1',
                           title='QQ Regression: β₁ Coefficients (Heatmap)',
                           save_path=f'{output_dir}/qq_heatmap.png')

    # 2. Contour
    fig2 = plot_qq_contour(qq, coef='beta1',
                           title='QQ Regression: β₁ Coefficients (Contour)',
                           save_path=f'{output_dir}/qq_contour.png')

    # 3. 3D Surface
    fig3 = plot_qq_3d(qq, coef='beta1',
                      title='QQ Regression: 3D Surface',
                      save_path=f'{output_dir}/qq_3d_surface.png')

    # 4. Slices
    fig4 = plot_qq_slices(qq, fixed_quantiles=[0.1, 0.5, 0.9], fixed_axis='x',
                          save_path=f'{output_dir}/qq_slices_x.png')

    fig5 = plot_qq_slices(qq, fixed_quantiles=[0.1, 0.5, 0.9], fixed_axis='y',
                          save_path=f'{output_dir}/qq_slices_y.png')

    # Create coefficient table
    print("\n" + "-"*40)
    print("β₁ Coefficient Matrix:")
    print("-"*40)

    df = pd.DataFrame(
        qq.beta1_,
        index=[f'τ_y={t:.1f}' for t in qq.tau_y],
        columns=[f'τ_x={t:.1f}' for t in qq.tau_x]
    )
    print(df.round(3).to_string())

    # Save results
    df.to_csv(f'{output_dir}/qq_beta1_coefficients.csv')
    print(f"\nCoefficient table saved to: {output_dir}/qq_beta1_coefficients.csv")

    print("\n" + "="*60)
    print("    Analysis Complete!")
    print("="*60)

    plt.show()

    return qq


if __name__ == "__main__":
    # Run full analysis
    qq_result = run_full_analysis(output_dir='/home/user/deneme')

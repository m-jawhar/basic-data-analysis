"""
Data Visualization Module

This module contains functions for creating informative and publication-quality
visualizations to tell stories with data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Tuple
import warnings

warnings.filterwarnings("ignore")

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 10


class DataVisualizer:
    """
    A class for creating various data visualizations.
    """

    def __init__(self, data: pd.DataFrame, output_dir: str = "outputs/figures"):
        """
        Initialize the DataVisualizer.

        Args:
            data (pd.DataFrame): Dataset to visualize
            output_dir (str): Directory to save figures
        """
        self.data = data
        self.output_dir = output_dir
        self.numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = data.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

    def plot_distribution(
        self,
        column: str,
        bins: int = 30,
        kde: bool = True,
        save: bool = False,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot the distribution of a numerical variable.

        Args:
            column (str): Column name to plot
            bins (int): Number of bins for histogram
            kde (bool): Whether to overlay kernel density estimate
            save (bool): Whether to save the figure
            filename (str): Filename to save (optional)
        """
        if column not in self.numerical_cols:
            raise ValueError(f"{column} is not a numerical column")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Histogram with KDE
        axes[0].hist(
            self.data[column].dropna(),
            bins=bins,
            alpha=0.7,
            color="skyblue",
            edgecolor="black",
        )
        axes[0].set_xlabel(column)
        axes[0].set_ylabel("Frequency")
        axes[0].set_title(f"Distribution of {column}")
        axes[0].grid(True, alpha=0.3)

        # Add KDE if requested
        if kde:
            ax2 = axes[0].twinx()
            self.data[column].dropna().plot(
                kind="kde", ax=ax2, color="red", linewidth=2
            )
            ax2.set_ylabel("Density", color="red")
            ax2.tick_params(axis="y", labelcolor="red")

        # Box plot
        sns.boxplot(y=self.data[column], ax=axes[1], color="lightcoral")
        axes[1].set_ylabel(column)
        axes[1].set_title(f"Box Plot of {column}")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            save_name = filename or f"distribution_{column}.png"
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches="tight")
            print(f"✓ Saved: {save_name}")

        plt.show()

    def plot_correlation_heatmap(
        self, annot: bool = True, save: bool = False, filename: Optional[str] = None
    ) -> None:
        """
        Plot correlation heatmap for numerical variables.

        Args:
            annot (bool): Whether to annotate cells with correlation values
            save (bool): Whether to save the figure
            filename (str): Filename to save (optional)
        """
        if len(self.numerical_cols) < 2:
            print("Need at least 2 numerical columns for correlation heatmap.")
            return

        corr_matrix = self.data[self.numerical_cols].corr()

        fig, ax = plt.subplots(figsize=(12, 10))

        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        # Plot heatmap
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=annot,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            linewidths=1,
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )

        ax.set_title("Correlation Heatmap", fontsize=16, fontweight="bold")
        plt.tight_layout()

        if save:
            save_name = filename or "correlation_heatmap.png"
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches="tight")
            print(f"✓ Saved: {save_name}")

        plt.show()

    def plot_scatter(
        self,
        x_col: str,
        y_col: str,
        hue: Optional[str] = None,
        add_regression: bool = True,
        save: bool = False,
        filename: Optional[str] = None,
    ) -> None:
        """
        Create scatter plot with optional regression line.

        Args:
            x_col (str): Column for x-axis
            y_col (str): Column for y-axis
            hue (str): Column for color coding points
            add_regression (bool): Whether to add regression line
            save (bool): Whether to save the figure
            filename (str): Filename to save (optional)
        """
        fig, ax = plt.subplots(figsize=(10, 7))

        if add_regression and hue is None:
            sns.regplot(
                data=self.data,
                x=x_col,
                y=y_col,
                ax=ax,
                scatter_kws={"alpha": 0.6, "s": 50},
                line_kws={"color": "red", "linewidth": 2},
            )
        else:
            sns.scatterplot(
                data=self.data, x=x_col, y=y_col, hue=hue, ax=ax, alpha=0.6, s=50
            )

        # Calculate and display correlation
        corr = self.data[[x_col, y_col]].corr().iloc[0, 1]
        ax.text(
            0.05,
            0.95,
            f"r = {corr:.3f}",
            transform=ax.transAxes,
            fontsize=12,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        ax.set_xlabel(x_col, fontsize=12)
        ax.set_ylabel(y_col, fontsize=12)
        ax.set_title(f"{y_col} vs {x_col}", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            save_name = filename or f"scatter_{x_col}_vs_{y_col}.png"
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches="tight")
            print(f"✓ Saved: {save_name}")

        plt.show()

    def plot_pairplot(
        self,
        columns: Optional[List[str]] = None,
        hue: Optional[str] = None,
        save: bool = False,
        filename: Optional[str] = None,
    ) -> None:
        """
        Create pairwise scatter plots for numerical variables.

        Args:
            columns (List[str]): Specific columns to include (None = all numerical)
            hue (str): Column for color coding
            save (bool): Whether to save the figure
            filename (str): Filename to save (optional)
        """
        cols_to_plot = (
            columns if columns else self.numerical_cols[:5]
        )  # Limit to 5 to avoid clutter

        if len(cols_to_plot) < 2:
            print("Need at least 2 columns for pairplot.")
            return

        pairplot = sns.pairplot(
            self.data[cols_to_plot + ([hue] if hue else [])],
            hue=hue,
            diag_kind="kde",
            corner=False,
        )
        pairplot.fig.suptitle(
            "Pairwise Relationships", y=1.01, fontsize=16, fontweight="bold"
        )

        if save:
            save_name = filename or "pairplot.png"
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches="tight")
            print(f"✓ Saved: {save_name}")

        plt.show()

    def plot_categorical(
        self,
        column: str,
        top_n: int = 10,
        save: bool = False,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot categorical variable distribution.

        Args:
            column (str): Categorical column to plot
            top_n (int): Number of top categories to show
            save (bool): Whether to save the figure
            filename (str): Filename to save (optional)
        """
        if column not in self.categorical_cols:
            raise ValueError(f"{column} is not a categorical column")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Count plot
        value_counts = self.data[column].value_counts().head(top_n)
        axes[0].bar(range(len(value_counts)), value_counts.values, color="steelblue")
        axes[0].set_xticks(range(len(value_counts)))
        axes[0].set_xticklabels(value_counts.index, rotation=45, ha="right")
        axes[0].set_xlabel(column)
        axes[0].set_ylabel("Count")
        axes[0].set_title(f"Top {top_n} Categories in {column}")
        axes[0].grid(True, alpha=0.3, axis="y")

        # Pie chart
        axes[1].pie(
            value_counts.values,
            labels=value_counts.index,
            autopct="%1.1f%%",
            startangle=90,
        )
        axes[1].set_title(f"Distribution of {column}")

        plt.tight_layout()

        if save:
            save_name = filename or f"categorical_{column}.png"
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches="tight")
            print(f"✓ Saved: {save_name}")

        plt.show()

    def plot_grouped_comparison(
        self,
        numerical_col: str,
        group_col: str,
        plot_type: str = "box",
        save: bool = False,
        filename: Optional[str] = None,
    ) -> None:
        """
        Compare numerical variable across groups.

        Args:
            numerical_col (str): Numerical column to compare
            group_col (str): Column defining groups
            plot_type (str): Type of plot ('box', 'violin', or 'bar')
            save (bool): Whether to save the figure
            filename (str): Filename to save (optional)
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        if plot_type == "box":
            sns.boxplot(data=self.data, x=group_col, y=numerical_col, ax=ax)
        elif plot_type == "violin":
            sns.violinplot(data=self.data, x=group_col, y=numerical_col, ax=ax)
        elif plot_type == "bar":
            self.data.groupby(group_col)[numerical_col].mean().plot(
                kind="bar", ax=ax, color="teal"
            )
        else:
            raise ValueError("plot_type must be 'box', 'violin', or 'bar'")

        ax.set_xlabel(group_col, fontsize=12)
        ax.set_ylabel(numerical_col, fontsize=12)
        ax.set_title(f"{numerical_col} by {group_col}", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")
        plt.xticks(rotation=45, ha="right")

        plt.tight_layout()

        if save:
            save_name = (
                filename or f"grouped_{plot_type}_{numerical_col}_by_{group_col}.png"
            )
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches="tight")
            print(f"✓ Saved: {save_name}")

        plt.show()

    def plot_time_series(
        self,
        date_column: str,
        value_column: str,
        rolling_window: Optional[int] = None,
        save: bool = False,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot time series data.

        Args:
            date_column (str): Column with dates
            value_column (str): Column with values to plot
            rolling_window (int): Window size for rolling average (optional)
            save (bool): Whether to save the figure
            filename (str): Filename to save (optional)
        """
        df = self.data.copy()
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.sort_values(date_column)

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(df[date_column], df[value_column], label="Original", alpha=0.6)

        if rolling_window:
            rolling_mean = df[value_column].rolling(window=rolling_window).mean()
            ax.plot(
                df[date_column],
                rolling_mean,
                label=f"{rolling_window}-period Moving Average",
                color="red",
                linewidth=2,
            )

        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel(value_column, fontsize=12)
        ax.set_title(f"{value_column} Over Time", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45, ha="right")

        plt.tight_layout()

        if save:
            save_name = filename or f"timeseries_{value_column}.png"
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches="tight")
            print(f"✓ Saved: {save_name}")

        plt.show()

    def create_dashboard(
        self, save: bool = True, filename: str = "dashboard.png"
    ) -> None:
        """
        Create a comprehensive dashboard with multiple visualizations.

        Args:
            save (bool): Whether to save the figure
            filename (str): Filename to save
        """
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Plot 1: Distribution of first numerical column
        if len(self.numerical_cols) > 0:
            ax1 = fig.add_subplot(gs[0, 0])
            col = self.numerical_cols[0]
            ax1.hist(
                self.data[col].dropna(), bins=30, color="skyblue", edgecolor="black"
            )
            ax1.set_title(f"Distribution: {col}", fontweight="bold")
            ax1.set_xlabel(col)
            ax1.set_ylabel("Frequency")
            ax1.grid(True, alpha=0.3)

        # Plot 2: Box plot
        if len(self.numerical_cols) > 1:
            ax2 = fig.add_subplot(gs[0, 1])
            col = self.numerical_cols[1]
            sns.boxplot(y=self.data[col], ax=ax2, color="lightcoral")
            ax2.set_title(f"Box Plot: {col}", fontweight="bold")
            ax2.grid(True, alpha=0.3)

        # Plot 3: Categorical distribution
        if len(self.categorical_cols) > 0:
            ax3 = fig.add_subplot(gs[0, 2])
            col = self.categorical_cols[0]
            value_counts = self.data[col].value_counts().head(5)
            ax3.bar(range(len(value_counts)), value_counts.values, color="steelblue")
            ax3.set_xticks(range(len(value_counts)))
            ax3.set_xticklabels(value_counts.index, rotation=45, ha="right")
            ax3.set_title(f"Top Categories: {col}", fontweight="bold")
            ax3.grid(True, alpha=0.3, axis="y")

        # Plot 4: Correlation heatmap
        if len(self.numerical_cols) >= 3:
            ax4 = fig.add_subplot(gs[1, :2])
            cols = self.numerical_cols[:5]
            corr = self.data[cols].corr()
            sns.heatmap(
                corr,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                center=0,
                square=True,
                ax=ax4,
                cbar_kws={"shrink": 0.8},
            )
            ax4.set_title("Correlation Matrix", fontweight="bold")

        # Plot 5: Scatter plot
        if len(self.numerical_cols) >= 2:
            ax5 = fig.add_subplot(gs[1, 2])
            sns.scatterplot(
                data=self.data,
                x=self.numerical_cols[0],
                y=self.numerical_cols[1],
                ax=ax5,
                alpha=0.6,
            )
            ax5.set_title(
                f"{self.numerical_cols[1]} vs {self.numerical_cols[0]}",
                fontweight="bold",
            )
            ax5.grid(True, alpha=0.3)

        # Plot 6: Summary statistics
        ax6 = fig.add_subplot(gs[2, :])
        stats_text = f"Dataset Summary:\n"
        stats_text += f"  • Total Rows: {len(self.data)}\n"
        stats_text += f"  • Total Columns: {len(self.data.columns)}\n"
        stats_text += f"  • Numerical Columns: {len(self.numerical_cols)}\n"
        stats_text += f"  • Categorical Columns: {len(self.categorical_cols)}\n"
        stats_text += f"  • Missing Values: {self.data.isnull().sum().sum()}\n"

        if len(self.numerical_cols) > 0:
            stats_text += f"\nKey Statistics ({self.numerical_cols[0]}):\n"
            col = self.data[self.numerical_cols[0]].dropna()
            stats_text += f"  • Mean: {col.mean():.2f}\n"
            stats_text += f"  • Median: {col.median():.2f}\n"
            stats_text += f"  • Std Dev: {col.std():.2f}\n"

        ax6.text(
            0.1,
            0.5,
            stats_text,
            fontsize=12,
            verticalalignment="center",
            family="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
        )
        ax6.axis("off")

        fig.suptitle("Data Analysis Dashboard", fontsize=20, fontweight="bold")

        if save:
            plt.savefig(f"{self.output_dir}/{filename}", dpi=300, bbox_inches="tight")
            print(f"✓ Saved dashboard: {filename}")

        plt.show()


def create_visualizations(
    data: pd.DataFrame, output_dir: str = "outputs/figures", save_all: bool = True
) -> DataVisualizer:
    """
    Convenience function to create multiple standard visualizations.

    Args:
        data (pd.DataFrame): Dataset to visualize
        output_dir (str): Directory to save figures
        save_all (bool): Whether to save all figures

    Returns:
        DataVisualizer: Visualizer object for custom plots
    """
    viz = DataVisualizer(data, output_dir)

    print("\n" + "=" * 50)
    print("Creating Visualizations")
    print("=" * 50 + "\n")

    # Create correlation heatmap if enough numerical columns
    if len(viz.numerical_cols) >= 2:
        print("Creating correlation heatmap...")
        viz.plot_correlation_heatmap(save=save_all)

    # Create distribution plots for first 3 numerical columns
    for i, col in enumerate(viz.numerical_cols[:3]):
        print(f"Creating distribution plot for {col}...")
        viz.plot_distribution(col, save=save_all)

    # Create dashboard
    print("Creating comprehensive dashboard...")
    viz.create_dashboard(save=save_all)

    print("\n✓ Visualization complete!")
    print("=" * 50 + "\n")

    return viz


if __name__ == "__main__":
    # Example usage
    print("Visualization Module - Example Usage")
    print("=" * 50)

    # This would work with actual data:
    # import pandas as pd
    # df = pd.read_csv('data/processed/cleaned_data.csv')
    # viz = create_visualizations(df, save_all=True)

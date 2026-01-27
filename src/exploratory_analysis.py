"""
Exploratory Data Analysis (EDA) Module

This module contains functions for statistical analysis, pattern recognition,
and data exploration using concepts from linear algebra and calculus.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings("ignore")


class ExploratoryAnalysis:
    """
    A class for performing comprehensive exploratory data analysis.
    """

    def __init__(self, data: pd.DataFrame):
        """
        Initialize the ExploratoryAnalysis with a DataFrame.

        Args:
            data (pd.DataFrame): The dataset to analyze
        """
        self.data = data
        self.numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = data.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

    def descriptive_statistics(self) -> pd.DataFrame:
        """
        Calculate comprehensive descriptive statistics for numerical columns.

        Returns:
            pd.DataFrame: DataFrame with descriptive statistics
        """
        if not self.numerical_cols:
            print("No numerical columns found in the dataset.")
            return pd.DataFrame()

        stats_dict = {}

        for col in self.numerical_cols:
            col_data = self.data[col].dropna()

            stats_dict[col] = {
                "count": len(col_data),
                "mean": col_data.mean(),
                "median": col_data.median(),
                "mode": col_data.mode()[0] if not col_data.mode().empty else np.nan,
                "std": col_data.std(),
                "variance": col_data.var(),
                "min": col_data.min(),
                "max": col_data.max(),
                "range": col_data.max() - col_data.min(),
                "q25": col_data.quantile(0.25),
                "q75": col_data.quantile(0.75),
                "iqr": col_data.quantile(0.75) - col_data.quantile(0.25),
                "skewness": col_data.skew(),
                "kurtosis": col_data.kurtosis(),
                "coefficient_of_variation": (
                    (col_data.std() / col_data.mean()) * 100
                    if col_data.mean() != 0
                    else np.nan
                ),
            }

        stats_df = pd.DataFrame(stats_dict).T
        print("✓ Descriptive statistics calculated")
        return stats_df

    def correlation_analysis(self, method: str = "pearson") -> pd.DataFrame:
        """
        Calculate correlation matrix between numerical variables.

        Args:
            method (str): Correlation method ('pearson', 'spearman', or 'kendall')

        Returns:
            pd.DataFrame: Correlation matrix
        """
        if len(self.numerical_cols) < 2:
            print("Need at least 2 numerical columns for correlation analysis.")
            return pd.DataFrame()

        corr_matrix = self.data[self.numerical_cols].corr(method=method)
        print(f"✓ {method.capitalize()} correlation matrix calculated")
        return corr_matrix

    def find_strong_correlations(
        self, threshold: float = 0.7, method: str = "pearson"
    ) -> List[Tuple]:
        """
        Find pairs of variables with strong correlations.

        Args:
            threshold (float): Minimum absolute correlation value (0-1)
            method (str): Correlation method ('pearson', 'spearman', or 'kendall')

        Returns:
            List[Tuple]: List of tuples (var1, var2, correlation)
        """
        corr_matrix = self.correlation_analysis(method=method)

        strong_corrs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) >= threshold:
                    strong_corrs.append(
                        (corr_matrix.columns[i], corr_matrix.columns[j], corr_val)
                    )

        # Sort by absolute correlation value
        strong_corrs.sort(key=lambda x: abs(x[2]), reverse=True)

        print(f"✓ Found {len(strong_corrs)} strong correlations (|r| >= {threshold})")
        return strong_corrs

    def distribution_analysis(self, column: str) -> Dict:
        """
        Analyze the distribution of a numerical column.

        Args:
            column (str): Column name to analyze

        Returns:
            Dict: Dictionary with distribution statistics and test results
        """
        if column not in self.numerical_cols:
            raise ValueError(f"{column} is not a numerical column")

        col_data = self.data[column].dropna()

        # Normality tests
        shapiro_stat, shapiro_p = (
            stats.shapiro(col_data) if len(col_data) <= 5000 else (np.nan, np.nan)
        )
        ks_stat, ks_p = stats.kstest(
            col_data, "norm", args=(col_data.mean(), col_data.std())
        )

        analysis = {
            "skewness": col_data.skew(),
            "kurtosis": col_data.kurtosis(),
            "is_normal_shapiro": shapiro_p > 0.05 if not np.isnan(shapiro_p) else None,
            "shapiro_statistic": shapiro_stat,
            "shapiro_pvalue": shapiro_p,
            "is_normal_ks": ks_p > 0.05,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_p,
            "interpretation": self._interpret_distribution(
                col_data.skew(), col_data.kurtosis()
            ),
        }

        return analysis

    def _interpret_distribution(self, skewness: float, kurtosis: float) -> str:
        """
        Interpret distribution characteristics based on skewness and kurtosis.

        Args:
            skewness (float): Skewness value
            kurtosis (float): Kurtosis value

        Returns:
            str: Interpretation of the distribution
        """
        interpretation = []

        # Skewness interpretation
        if abs(skewness) < 0.5:
            interpretation.append("approximately symmetric")
        elif skewness > 0:
            interpretation.append("right-skewed (positive skew)")
        else:
            interpretation.append("left-skewed (negative skew)")

        # Kurtosis interpretation
        if kurtosis > 3:
            interpretation.append("heavy-tailed (leptokurtic)")
        elif kurtosis < 3:
            interpretation.append("light-tailed (platykurtic)")
        else:
            interpretation.append("normal tails (mesokurtic)")

        return ", ".join(interpretation)

    def categorical_analysis(self) -> Dict:
        """
        Analyze categorical variables in the dataset.

        Returns:
            Dict: Dictionary with categorical variable statistics
        """
        if not self.categorical_cols:
            print("No categorical columns found in the dataset.")
            return {}

        analysis = {}

        for col in self.categorical_cols:
            col_data = self.data[col].dropna()
            value_counts = col_data.value_counts()

            analysis[col] = {
                "unique_values": len(value_counts),
                "most_common": value_counts.index[0],
                "most_common_count": value_counts.iloc[0],
                "most_common_percentage": (value_counts.iloc[0] / len(col_data)) * 100,
                "value_counts": value_counts.to_dict(),
            }

        print(f"✓ Analyzed {len(self.categorical_cols)} categorical columns")
        return analysis

    def hypothesis_testing_ttest(self, column: str, group_column: str) -> Dict:
        """
        Perform independent t-test between two groups.

        Args:
            column (str): Numerical column to test
            group_column (str): Column defining the groups

        Returns:
            Dict: Test results
        """
        if column not in self.numerical_cols:
            raise ValueError(f"{column} is not a numerical column")

        groups = self.data[group_column].unique()

        if len(groups) != 2:
            raise ValueError("T-test requires exactly 2 groups")

        group1_data = self.data[self.data[group_column] == groups[0]][column].dropna()
        group2_data = self.data[self.data[group_column] == groups[1]][column].dropna()

        # Perform t-test
        t_stat, p_value = stats.ttest_ind(group1_data, group2_data)

        # Effect size (Cohen's d)
        cohens_d = (group1_data.mean() - group2_data.mean()) / np.sqrt(
            (
                (len(group1_data) - 1) * group1_data.std() ** 2
                + (len(group2_data) - 1) * group2_data.std() ** 2
            )
            / (len(group1_data) + len(group2_data) - 2)
        )

        results = {
            "group1": groups[0],
            "group2": groups[1],
            "group1_mean": group1_data.mean(),
            "group2_mean": group2_data.mean(),
            "group1_std": group1_data.std(),
            "group2_std": group2_data.std(),
            "t_statistic": t_stat,
            "p_value": p_value,
            "cohens_d": cohens_d,
            "significant": p_value < 0.05,
            "interpretation": (
                "Significant difference"
                if p_value < 0.05
                else "No significant difference"
            ),
        }

        print(f"✓ T-test completed: {results['interpretation']} (p={p_value:.4f})")
        return results

    def hypothesis_testing_anova(self, column: str, group_column: str) -> Dict:
        """
        Perform one-way ANOVA test for multiple groups.

        Args:
            column (str): Numerical column to test
            group_column (str): Column defining the groups

        Returns:
            Dict: Test results
        """
        if column not in self.numerical_cols:
            raise ValueError(f"{column} is not a numerical column")

        groups = self.data[group_column].unique()
        group_data = [
            self.data[self.data[group_column] == group][column].dropna()
            for group in groups
        ]

        # Perform ANOVA
        f_stat, p_value = stats.f_oneway(*group_data)

        results = {
            "groups": list(groups),
            "n_groups": len(groups),
            "f_statistic": f_stat,
            "p_value": p_value,
            "significant": p_value < 0.05,
            "interpretation": (
                "Significant difference between groups"
                if p_value < 0.05
                else "No significant difference"
            ),
        }

        print(f"✓ ANOVA completed: {results['interpretation']} (p={p_value:.4f})")
        return results

    def detect_patterns(self) -> Dict:
        """
        Detect common patterns in the data.

        Returns:
            Dict: Dictionary with detected patterns
        """
        patterns = {
            "highly_correlated_pairs": self.find_strong_correlations(threshold=0.7),
            "skewed_distributions": [],
            "constant_columns": [],
            "high_cardinality_categorical": [],
        }

        # Find skewed distributions
        for col in self.numerical_cols:
            skewness = self.data[col].skew()
            if abs(skewness) > 1:
                patterns["skewed_distributions"].append(
                    {
                        "column": col,
                        "skewness": skewness,
                        "direction": "right" if skewness > 0 else "left",
                    }
                )

        # Find constant columns
        for col in self.data.columns:
            if self.data[col].nunique() == 1:
                patterns["constant_columns"].append(col)

        # Find high cardinality categorical columns
        for col in self.categorical_cols:
            unique_ratio = self.data[col].nunique() / len(self.data)
            if unique_ratio > 0.5:  # More than 50% unique values
                patterns["high_cardinality_categorical"].append(
                    {
                        "column": col,
                        "unique_count": self.data[col].nunique(),
                        "unique_ratio": unique_ratio,
                    }
                )

        print("✓ Pattern detection completed")
        return patterns

    def generate_summary_report(self) -> str:
        """
        Generate a comprehensive text summary of the EDA.

        Returns:
            str: Summary report as formatted text
        """
        report = []
        report.append("=" * 70)
        report.append("EXPLORATORY DATA ANALYSIS SUMMARY REPORT")
        report.append("=" * 70)
        report.append("")

        # Dataset overview
        report.append("DATASET OVERVIEW")
        report.append("-" * 70)
        report.append(f"Total rows: {len(self.data)}")
        report.append(f"Total columns: {len(self.data.columns)}")
        report.append(f"Numerical columns: {len(self.numerical_cols)}")
        report.append(f"Categorical columns: {len(self.categorical_cols)}")
        report.append(f"Missing values: {self.data.isnull().sum().sum()}")
        report.append("")

        # Numerical summary
        if self.numerical_cols:
            report.append("NUMERICAL VARIABLES SUMMARY")
            report.append("-" * 70)
            desc_stats = self.descriptive_statistics()
            report.append(desc_stats.to_string())
            report.append("")

        # Correlation insights
        if len(self.numerical_cols) >= 2:
            report.append("CORRELATION INSIGHTS")
            report.append("-" * 70)
            strong_corrs = self.find_strong_correlations(threshold=0.5)
            if strong_corrs:
                for var1, var2, corr in strong_corrs[:5]:  # Top 5
                    report.append(f"  {var1} ↔ {var2}: {corr:.3f}")
            else:
                report.append("  No strong correlations found (|r| >= 0.5)")
            report.append("")

        # Patterns detected
        report.append("DETECTED PATTERNS")
        report.append("-" * 70)
        patterns = self.detect_patterns()

        if patterns["skewed_distributions"]:
            report.append("Skewed distributions:")
            for item in patterns["skewed_distributions"]:
                report.append(
                    f"  - {item['column']}: {item['direction']}-skewed ({item['skewness']:.2f})"
                )

        if patterns["constant_columns"]:
            report.append(
                f"Constant columns: {', '.join(patterns['constant_columns'])}"
            )

        report.append("")
        report.append("=" * 70)
        report.append("END OF REPORT")
        report.append("=" * 70)

        return "\n".join(report)


def perform_eda(
    data: pd.DataFrame, save_report: bool = False, output_path: Optional[str] = None
) -> ExploratoryAnalysis:
    """
    Convenience function to perform complete EDA.

    Args:
        data (pd.DataFrame): Dataset to analyze
        save_report (bool): Whether to save the report to file
        output_path (str): Path to save the report

    Returns:
        ExploratoryAnalysis: EDA object with all analysis results
    """
    eda = ExploratoryAnalysis(data)

    print("\n" + "=" * 50)
    print("Performing Exploratory Data Analysis")
    print("=" * 50 + "\n")

    # Run analyses
    eda.descriptive_statistics()
    eda.correlation_analysis()
    eda.categorical_analysis()
    eda.detect_patterns()

    # Generate and optionally save report
    report = eda.generate_summary_report()
    print(report)

    if save_report and output_path:
        with open(output_path, "w") as f:
            f.write(report)
        print(f"\n✓ Report saved to: {output_path}")

    return eda


if __name__ == "__main__":
    # Example usage
    print("Exploratory Analysis Module - Example Usage")
    print("=" * 50)

    # This would work with actual data:
    # import pandas as pd
    # df = pd.read_csv('data/processed/cleaned_data.csv')
    # eda = perform_eda(df, save_report=True, output_path='outputs/reports/eda_report.txt')

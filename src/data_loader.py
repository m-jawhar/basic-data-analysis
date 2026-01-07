"""
Data Loading and Cleaning Module

This module handles data loading, cleaning, and preprocessing operations.
It includes functions for handling missing values, outliers, and data formatting.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Union
import warnings

warnings.filterwarnings("ignore")


class DataLoader:
    """
    A class for loading and cleaning data from various sources.
    """

    def __init__(self, file_path: str):
        """
        Initialize the DataLoader with a file path.

        Args:
            file_path (str): Path to the data file
        """
        self.file_path = file_path
        self.raw_data = None
        self.cleaned_data = None

    def load_data(self) -> pd.DataFrame:
        """
        Load data from file. Supports CSV, Excel, and JSON formats.

        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            if self.file_path.endswith(".csv"):
                self.raw_data = pd.read_csv(self.file_path)
            elif self.file_path.endswith((".xlsx", ".xls")):
                self.raw_data = pd.read_excel(self.file_path)
            elif self.file_path.endswith(".json"):
                self.raw_data = pd.read_json(self.file_path)
            else:
                raise ValueError("Unsupported file format. Use CSV, Excel, or JSON.")

            print(
                f"✓ Data loaded successfully: {self.raw_data.shape[0]} rows, {self.raw_data.shape[1]} columns"
            )
            return self.raw_data

        except Exception as e:
            print(f"✗ Error loading data: {str(e)}")
            raise

    def get_data_info(self) -> Dict:
        """
        Get basic information about the dataset.

        Returns:
            Dict: Dictionary containing dataset information
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_data() first.")

        info = {
            "shape": self.raw_data.shape,
            "columns": list(self.raw_data.columns),
            "dtypes": self.raw_data.dtypes.to_dict(),
            "missing_values": self.raw_data.isnull().sum().to_dict(),
            "duplicate_rows": self.raw_data.duplicated().sum(),
            "memory_usage": self.raw_data.memory_usage(deep=True).sum() / 1024**2,  # MB
        }

        return info

    def handle_missing_values(
        self,
        strategy: str = "auto",
        columns: Optional[List[str]] = None,
        fill_value: Optional[Union[int, float, str]] = None,
    ) -> pd.DataFrame:
        """
        Handle missing values in the dataset using various strategies.

        Args:
            strategy (str): Strategy for handling missing values
                          'auto' - automatic based on data type
                          'mean' - fill with mean (numerical)
                          'median' - fill with median (numerical)
                          'mode' - fill with mode
                          'drop' - drop rows with missing values
                          'forward' - forward fill
                          'backward' - backward fill
                          'constant' - fill with constant value
            columns (List[str]): Specific columns to handle (None = all)
            fill_value: Value to use for 'constant' strategy

        Returns:
            pd.DataFrame: DataFrame with missing values handled
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_data() first.")

        df = self.raw_data.copy()
        cols_to_process = columns if columns else df.columns

        for col in cols_to_process:
            if df[col].isnull().sum() == 0:
                continue

            if strategy == "auto":
                if df[col].dtype in ["int64", "float64"]:
                    # Use median for numerical columns (robust to outliers)
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    # Use mode for categorical columns
                    df[col].fillna(
                        df[col].mode()[0] if not df[col].mode().empty else "Unknown",
                        inplace=True,
                    )

            elif strategy == "mean" and df[col].dtype in ["int64", "float64"]:
                df[col].fillna(df[col].mean(), inplace=True)

            elif strategy == "median" and df[col].dtype in ["int64", "float64"]:
                df[col].fillna(df[col].median(), inplace=True)

            elif strategy == "mode":
                df[col].fillna(
                    df[col].mode()[0] if not df[col].mode().empty else "Unknown",
                    inplace=True,
                )

            elif strategy == "forward":
                df[col].fillna(method="ffill", inplace=True)

            elif strategy == "backward":
                df[col].fillna(method="bfill", inplace=True)

            elif strategy == "constant":
                df[col].fillna(fill_value, inplace=True)

        if strategy == "drop":
            df.dropna(subset=cols_to_process, inplace=True)

        print(f"✓ Missing values handled using '{strategy}' strategy")
        return df

    def detect_outliers(
        self, columns: Optional[List[str]] = None, method: str = "iqr"
    ) -> Dict:
        """
        Detect outliers in numerical columns.

        Args:
            columns (List[str]): Columns to check for outliers (None = all numerical)
            method (str): Method for outlier detection ('iqr' or 'zscore')

        Returns:
            Dict: Dictionary with outlier information for each column
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_data() first.")

        df = self.raw_data.copy()
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        cols_to_check = columns if columns else numerical_cols

        outliers_info = {}

        for col in cols_to_check:
            if col not in numerical_cols:
                continue

            if method == "iqr":
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]

            elif method == "zscore":
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = df[z_scores > 3]

            outliers_info[col] = {
                "count": len(outliers),
                "percentage": (len(outliers) / len(df)) * 100,
                "indices": outliers.index.tolist(),
            }

        return outliers_info

    def remove_outliers(
        self, columns: Optional[List[str]] = None, method: str = "iqr"
    ) -> pd.DataFrame:
        """
        Remove outliers from the dataset.

        Args:
            columns (List[str]): Columns to process (None = all numerical)
            method (str): Method for outlier detection ('iqr' or 'zscore')

        Returns:
            pd.DataFrame: DataFrame with outliers removed
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_data() first.")

        df = self.raw_data.copy()
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        cols_to_process = columns if columns else numerical_cols

        original_rows = len(df)

        for col in cols_to_process:
            if col not in numerical_cols:
                continue

            if method == "iqr":
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

            elif method == "zscore":
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z_scores <= 3]

        removed_rows = original_rows - len(df)
        print(
            f"✓ Removed {removed_rows} outlier rows ({(removed_rows/original_rows)*100:.2f}%)"
        )

        return df

    def remove_duplicates(self) -> pd.DataFrame:
        """
        Remove duplicate rows from the dataset.

        Returns:
            pd.DataFrame: DataFrame with duplicates removed
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_data() first.")

        df = self.raw_data.copy()
        original_rows = len(df)
        df.drop_duplicates(inplace=True)
        removed_rows = original_rows - len(df)

        print(f"✓ Removed {removed_rows} duplicate rows")
        return df

    def clean_data(
        self,
        remove_duplicates: bool = True,
        handle_missing: bool = True,
        missing_strategy: str = "auto",
        remove_outliers_flag: bool = False,
        outlier_method: str = "iqr",
    ) -> pd.DataFrame:
        """
        Perform complete data cleaning pipeline.

        Args:
            remove_duplicates (bool): Whether to remove duplicate rows
            handle_missing (bool): Whether to handle missing values
            missing_strategy (str): Strategy for handling missing values
            remove_outliers_flag (bool): Whether to remove outliers
            outlier_method (str): Method for outlier detection

        Returns:
            pd.DataFrame: Cleaned dataset
        """
        print("\n" + "=" * 50)
        print("Starting Data Cleaning Pipeline")
        print("=" * 50)

        df = self.raw_data.copy()

        if remove_duplicates:
            df = pd.DataFrame(df.drop_duplicates())
            print(f"✓ Duplicates removed: {len(self.raw_data) - len(df)} rows")

        if handle_missing:
            loader = DataLoader(self.file_path)
            loader.raw_data = df
            df = loader.handle_missing_values(strategy=missing_strategy)

        if remove_outliers_flag:
            loader = DataLoader(self.file_path)
            loader.raw_data = df
            df = loader.remove_outliers(method=outlier_method)

        self.cleaned_data = df

        print("=" * 50)
        print(f"✓ Data cleaning complete!")
        print(f"  Original shape: {self.raw_data.shape}")
        print(f"  Cleaned shape: {df.shape}")
        print("=" * 50 + "\n")

        return df

    def save_cleaned_data(self, output_path: str) -> None:
        """
        Save cleaned data to file.

        Args:
            output_path (str): Path to save the cleaned data
        """
        if self.cleaned_data is None:
            raise ValueError("No cleaned data available. Call clean_data() first.")

        if output_path.endswith(".csv"):
            self.cleaned_data.to_csv(output_path, index=False)
        elif output_path.endswith(".xlsx"):
            self.cleaned_data.to_excel(output_path, index=False)
        elif output_path.endswith(".json"):
            self.cleaned_data.to_json(output_path, orient="records", indent=2)
        else:
            raise ValueError("Unsupported file format. Use CSV, Excel, or JSON.")

        print(f"✓ Cleaned data saved to: {output_path}")


def load_and_clean_data(
    file_path: str,
    remove_duplicates: bool = True,
    handle_missing: bool = True,
    missing_strategy: str = "auto",
    remove_outliers: bool = False,
) -> pd.DataFrame:
    """
    Convenience function to load and clean data in one step.

    Args:
        file_path (str): Path to the data file
        remove_duplicates (bool): Whether to remove duplicates
        handle_missing (bool): Whether to handle missing values
        missing_strategy (str): Strategy for missing values
        remove_outliers (bool): Whether to remove outliers

    Returns:
        pd.DataFrame: Cleaned dataset
    """
    loader = DataLoader(file_path)
    loader.load_data()
    cleaned_df = loader.clean_data(
        remove_duplicates=remove_duplicates,
        handle_missing=handle_missing,
        missing_strategy=missing_strategy,
        remove_outliers_flag=remove_outliers,
    )

    return cleaned_df


if __name__ == "__main__":
    # Example usage
    print("Data Loader Module - Example Usage")
    print("=" * 50)

    # This would work with an actual data file:
    # loader = DataLoader('data/raw/your_data.csv')
    # loader.load_data()
    # info = loader.get_data_info()
    # print(info)
    # cleaned_df = loader.clean_data()
    # loader.save_cleaned_data('data/processed/cleaned_data.csv')

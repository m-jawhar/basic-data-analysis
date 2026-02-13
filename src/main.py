"""
Main Analysis Pipeline

This script orchestrates the complete data analysis workflow:
1. Load and clean data
2. Perform exploratory data analysis
3. Create visualizations
4. Generate reports
"""

import os
import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import DataLoader, load_and_clean_data
from src.exploratory_analysis import ExploratoryAnalysis, perform_eda
from src.visualizations import DataVisualizer, create_visualizations

import pandas as pd
import warnings

warnings.filterwarnings("ignore")


def ensure_directories():
    """Create necessary directories if they don't exist."""
    directories = ["data/raw", "data/processed", "outputs/figures", "outputs/reports"]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def main():
    """
    Main function to run the complete analysis pipeline.
    """
    print("\n" + "=" * 70)
    print(" " * 20 + "DATA ANALYSIS PIPELINE")
    print("=" * 70 + "\n")

    # Ensure output directories exist
    ensure_directories()

    # Configuration
    data_file = "data/raw/happiness_data.csv"  # Update with your data file
    processed_file = "data/processed/cleaned_data.csv"
    report_file = "outputs/reports/analysis_report.txt"

    # Check if data file exists
    if not os.path.exists(data_file):
        print("⚠ Data file not found!")
        print(f"  Expected: {data_file}")
        print("\nPlease download a dataset and place it in the data/raw/ directory.")
        print("\nSuggested datasets:")
        print(
            "  1. World Happiness Report: https://www.kaggle.com/datasets/unsdsn/world-happiness"
        )
        print(
            "  2. Titanic Dataset: https://www.kaggle.com/datasets/yasserh/titanic-dataset"
        )
        print("  3. Iris Dataset: https://archive.ics.uci.edu/ml/datasets/iris")
        print("  4. Any CSV from: https://www.kaggle.com/datasets\n")

        # Create a sample dataset for demonstration
        print("Creating a sample dataset for demonstration purposes...")
        create_sample_dataset(data_file)
        print(f"✓ Sample dataset created at: {data_file}\n")

    try:
        # ===================================
        # STEP 1: LOAD AND CLEAN DATA
        # ===================================
        print("\n" + "-" * 70)
        print("STEP 1: DATA LOADING AND CLEANING")
        print("-" * 70)

        loader = DataLoader(data_file)
        loader.load_data()

        # Display data info
        info = loader.get_data_info()
        print("\nDataset Information:")
        print(f"  Shape: {info['shape']}")
        print(f"  Columns: {len(info['columns'])}")
        print(f"  Missing values: {sum(info['missing_values'].values())}")
        print(f"  Duplicate rows: {info['duplicate_rows']}")

        # Clean the data
        cleaned_data = loader.clean_data(
            remove_duplicates=True,
            handle_missing=True,
            missing_strategy="auto",
            remove_outliers_flag=False,  # Set to True if you want to remove outliers
        )

        # Save cleaned data
        loader.save_cleaned_data(processed_file)

        # ===================================
        # STEP 2: EXPLORATORY DATA ANALYSIS
        # ===================================
        print("\n" + "-" * 70)
        print("STEP 2: EXPLORATORY DATA ANALYSIS")
        print("-" * 70)

        eda = ExploratoryAnalysis(cleaned_data)

        # Descriptive statistics
        print("\nCalculating descriptive statistics...")
        desc_stats = eda.descriptive_statistics()
        print("\nDescriptive Statistics (first 3 columns):")
        print(desc_stats.head(3).to_string())

        # Correlation analysis
        if len(eda.numerical_cols) >= 2:
            print("\nPerforming correlation analysis...")
            strong_corrs = eda.find_strong_correlations(threshold=0.5)
            if strong_corrs:
                print("\nStrong Correlations Found:")
                for var1, var2, corr in strong_corrs[:5]:
                    print(f"  • {var1} ↔ {var2}: {corr:.3f}")

        # Pattern detection
        print("\nDetecting patterns in data...")
        patterns = eda.detect_patterns()

        if patterns["skewed_distributions"]:
            print("\nSkewed Distributions:")
            for item in patterns["skewed_distributions"][:3]:
                print(f"  • {item['column']}: {item['direction']}-skewed")

        # Generate and save report
        report = eda.generate_summary_report()
        with open(report_file, "w") as f:
            f.write(report)
        print(f"\n✓ Analysis report saved to: {report_file}")

        # ===================================
        # STEP 3: DATA VISUALIZATION
        # ===================================
        print("\n" + "-" * 70)
        print("STEP 3: DATA VISUALIZATION")
        print("-" * 70)

        viz = DataVisualizer(cleaned_data, output_dir="outputs/figures")

        # Create correlation heatmap
        if len(viz.numerical_cols) >= 2:
            print("\nCreating correlation heatmap...")
            viz.plot_correlation_heatmap(save=True)

        # Create distribution plots
        for i, col in enumerate(viz.numerical_cols[:2]):  # First 2 columns
            print(f"Creating distribution plot for '{col}'...")
            viz.plot_distribution(col, save=True)

        # Create scatter plot
        if len(viz.numerical_cols) >= 2:
            print(f"\nCreating scatter plot...")
            viz.plot_scatter(viz.numerical_cols[0], viz.numerical_cols[1], save=True)

        # Create comprehensive dashboard
        print("\nCreating comprehensive dashboard...")
        viz.create_dashboard(save=True)

        # ===================================
        # STEP 4: SUMMARY
        # ===================================
        print("\n" + "=" * 70)
        print(" " * 25 + "ANALYSIS COMPLETE!")
        print("=" * 70)

        print("\n📊 Summary:")
        print(f"  • Dataset: {info['shape'][0]} rows, {info['shape'][1]} columns")
        print(f"  • Cleaned data saved: {processed_file}")
        print(f"  • Analysis report: {report_file}")
        print(f"  • Visualizations: outputs/figures/")

        print("\n✓ All outputs have been generated successfully!")
        print("\n💡 Next steps:")
        print("  1. Review the analysis report in outputs/reports/")
        print("  2. Examine visualizations in outputs/figures/")
        print("  3. Open notebooks/analysis.ipynb for interactive exploration")
        print("  4. Use the cleaned data for machine learning models\n")

    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        print("Please ensure the data file exists in the correct location.\n")
    except Exception as e:
        print(f"\n✗ An error occurred: {e}")
        print("Please check your data file and try again.\n")
        import traceback

        traceback.print_exc()


def create_sample_dataset(filepath: str):
    """
    Create a sample dataset for demonstration purposes.

    Args:
        filepath (str): Path to save the sample dataset
    """
    import numpy as np

    # Create synthetic happiness data
    np.random.seed(42)
    n_countries = 150

    data = {
        "Country": [f"Country_{i}" for i in range(1, n_countries + 1)],
        "Happiness_Score": np.random.normal(5.5, 1.2, n_countries).clip(1, 10),
        "GDP_per_Capita": np.random.lognormal(9, 1.5, n_countries),
        "Social_Support": np.random.beta(8, 2, n_countries),
        "Life_Expectancy": np.random.normal(68, 8, n_countries).clip(50, 90),
        "Freedom": np.random.beta(7, 3, n_countries),
        "Generosity": np.random.normal(0, 0.15, n_countries),
        "Corruption": np.random.beta(2, 5, n_countries),
        "Region": np.random.choice(
            ["Europe", "Asia", "Americas", "Africa", "Oceania"], n_countries
        ),
    }

    # Add some missing values
    df = pd.DataFrame(data)
    missing_indices = np.random.choice(
        df.index, size=int(len(df) * 0.02), replace=False
    )
    missing_columns = np.random.choice(df.columns[1:], size=len(missing_indices))
    for idx, col in zip(missing_indices, missing_columns):
        df.loc[idx, col] = np.nan

    # Save to CSV
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)

    print(f"  Sample dataset created with {len(df)} rows and {len(df.columns)} columns")


if __name__ == "__main__":
    main()

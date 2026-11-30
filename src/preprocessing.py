
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bank-full.csv"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42


def load_data():
    """Load and prepare the Bank Marketing dataset."""

    df = pd.read_csv(DATA_PATH, sep=";")

    # Convert target to binary: yes = 1, no = 0
    df["y"] = df["y"].map({"yes": 1, "no": 0})

    # Define sensitive age groups
    df["age_group"] = df["age"].apply(
        lambda age: "Under 40" if age < 40 else "40 or older"
    )

    # Remove call duration to prevent data leakage
    df = df.drop(columns=["duration"])

    return df


def explore_data(df):
    """Perform exploratory data analysis."""

    print("=" * 60)
    print("BANK MARKETING DATASET")
    print("=" * 60)

    print(f"\nTotal samples: {len(df):,}")
    print(f"Positive samples: {df['y'].sum():,}")
    print(f"Negative samples: {(df['y'] == 0).sum():,}")
    print(f"Subscription rate: {df['y'].mean():.2%}")

    print("\nMissing values:", df.isna().sum().sum())

    summary = df.groupby("age_group")["y"].agg(
        total_samples="count",
        positive_samples="sum",
        subscription_rate="mean"
    )

    summary["negative_samples"] = (
        summary["total_samples"] - summary["positive_samples"]
    )

    print("\nAge Group Statistics:")
    print(summary.to_string())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "eda.csv")

    return summary


def split_data(df, random_state=RANDOM_STATE, verbose=True):
    """Create stratified train, validation, and test sets."""

    # Stratify by both age group and outcome
    stratify_labels = (
        df["age_group"] + "_" + df["y"].astype(str)
    )

    train, temp = train_test_split(
        df,
        test_size=0.4,
        random_state=random_state,
        stratify=stratify_labels
    )

    temp_labels = (
        temp["age_group"] + "_" + temp["y"].astype(str)
    )

    val, test = train_test_split(
        temp,
        test_size=0.5,
        random_state=random_state,
        stratify=temp_labels
    )

    if verbose:
        print("\n" + "=" * 60)
        print("DATA SPLIT")
        print("=" * 60)

        print(f"Training samples:   {len(train):,}")
        print(f"Validation samples: {len(val):,}")
        print(f"Test samples:       {len(test):,}")

        print("\nData split completed successfully!")

    return train, val, test


if __name__ == "__main__":

    df = load_data()

    explore_data(df)

    train, val, test = split_data(df)

    print("\nEDA results saved to results/eda.csv")

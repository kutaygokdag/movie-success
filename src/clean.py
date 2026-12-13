"""Clean the raw TMDb movie data and save data/processed/movies_clean.csv"""
from pathlib import Path 

import pandas as pd 

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "movies.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "movies_clean.csv"

# Movies whose box-office revenue does not measure their success
NOT_THEATRICAL = [
    "The Irishman",                            # Netflix, 2019
    "Don't Look Up",                           # Netflix, 2021
    "Glass Onion: A Knives Out Mystery",       # Netflix, one-week theatrical run, 2022
    "The Tomorrow War",                        # Amazon Prime Video, 2021
    "Turning Red",                             # Disney+, 2022
    "Luca",                                    # Disney+, 2021
    "Palm Springs",                            # Hulu, 2020
    "The SpongeBob Movie: Sponge on the Run",  # Paramount+/Netflix, 2020
    "Trolls World Tour",                       # premium video-on-demand, 2020
    "The Interview",                           # mainly online release, 2014
    "Kill Bill: The Whole Bloody Affair",      # limited re-release of 2003-04 films
]

MIN_VALUE = 10_000          # budget / revenue below this is likely a data-entry error
STRONG_PROFIT_ROI = 2.5     # revenue > 2.5x budget: allowance for marketing and theater share

def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Apply all cleaning steps and add derived columns. Return a new DataFrame."""
    n_start = len(df)

    # Missing genre or runtime of 0
    df = df.dropna(subset=["main_genre"])
    df = df[df["runtime"] > 0]

    before = len(df)
    df = df.drop_duplicates(subset=["title", "release_year", "budget", "revenue"])
    if verbose: 
        print(f"Removed {before - len(df)} duplicate rows")

    # Streaming / special releases 
    before = len(df)
    df = df[~df["title"].isin(NOT_THEATRICAL)]
    if verbose: 
        print(f"Removed {before - len(df)} streaming / special releases")

    # Implausible values 
    before = len(df)
    df = df[(df["budget"] >= MIN_VALUE) & (df["revenue"] >= MIN_VALUE)].copy()
    if verbose:
        print(f"Removed {before - len(df)} rows with budget or revenue under {MIN_VALUE:,}")

    # Derived columns
    df["profit"] = df["revenue"] - df["budget"]
    df["profitable"] = df["profit"] > 0                          # revenue > budget
    df["roi"] = df["revenue"] / df["budget"]
    df["strong_profit"] = df["roi"] > STRONG_PROFIT_ROI          # label for Question 2
    df["budget_m"] = df["budget"] / 1e6
    df["revenue_m"] = df["revenue"] / 1e6
    df = df.reset_index(drop=True)

    if verbose:
        print(f"Clean shape: {df.shape} (started with {n_start} rows)")
    return df

def load_clean() -> pd.DataFrame:
    """Load the cleaned data (run `python -m src.clean` first to create it)."""
    return pd.read_csv(CLEAN_PATH)

def main() -> None:
    df = pd.read_csv(RAW_PATH)
    df = clean(df)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Saved {CLEAN_PATH.relative_to(ROOT)}")
    print(f"strong_profit rate: {df['strong_profit'].mean():.3f} | profitable rate: {df['profitable'].mean():.3f}")

if __name__ == "__main__":
    main()
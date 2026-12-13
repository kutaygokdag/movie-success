"""Build the model inputs (X) and the two targets from the cleaned movie data.

Only information known BEFORE a movie is released is used as a feature.
vote_average, vote_count, popularity, profit and roi are excluded because they
are only known after release (they would leak the answer).

Scaling is NOT done here. Each model standardizes inside its own fit(),
using training rows only, so no information leaks from the test rows.
"""

import numpy as np
import pandas as pd 

# Genres with at least 15 movies in the cleaned data. Everything else is grouped
# as "Other", the reference category (it gets no column). Hardcoded so the feature
# set is identical for every person and every CV fold.

GENRES_KEEP = [
    "Action", "Adventure", "Animation", "Comedy", "Crime",
    "Drama", "Fantasy", "Horror", "Science Fiction", "Thriller",
]
COVID_YEARS = (2020, 2021)   # theaters closed or restricted: profit rates dropped sharply

def build_features(df: pd.DataFrame):
    """Return (X, y_req, y_clf).
    X      : DataFrame of numeric features
    y_reg  : log(revenue)            -> Question 1 (regression)
    y_clf  : strong_profit as 0 / 1  -> Question 2 (classification)
    """

    X = pd.DataFrame(index=df.index)
    X["log_budget"] = np.log(df["budget"])
    X["runtime"] = df["runtime"]
    X["release_year"] = df["release_year"]
    X["is_english"] = (df["language"] == "en").astype(int)
    X["covid_year"] = df["release_year"].isin(COVID_YEARS).astype(int)

    genre = df["main_genre"].where(df["main_genre"].isin(GENRES_KEEP), "Other")
    for g in GENRES_KEEP:
        X[f"genre_{g.replace(' ', '_')}"] = (genre == g).astype(int)

    y_reg = np.log(df["revenue"]).rename("log_revenue")
    y_clf = df["strong_profit"].astype(int).rename("strong_profit")
    return X, y_reg, y_clf



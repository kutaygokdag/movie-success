# What Makes a Movie Succeed?

DS 3000 final project. We study ~520 popular movies (2010-2024) from TMDb and ask:

1. **Q1 (regression):** how well do budget, runtime, genre, language and release year explain worldwide revenue?
2. **Q2 (classification):** using only pre-release information, can we predict whether a movie earns more than 2.5x its budget (`strong_profit`)?

Team: Nhu "Katie" Lau, Kutay Deniz Gokdag, Michael Li Fan Cheong

Models: a hand-coded NumPy k-nearest neighbors (k-NN) model and a scikit-learn random forest.

## Reproduce

```bash
pip install -r requirements.txt
python -m src.clean        # data/raw/movies.csv -> data/processed/movies_clean.csv (519 rows)
python -m src.baselines    # scikit-learn baselines -> results/baselines.csv
python -m src.data_summary
python -m src.models.random_forest    # random forest -> results/random_forest.csv, and two figures
python -m src.models.knn_results      # k-NN -> results/knn_q1.csv, knn_q2.csv, and two figures
```

The raw data is committed, so no TMDb API key is needed. The collection code is in
`notebooks/ProofOfConcept.ipynb` and reads the key from the `TMDB_API_KEY` environment variable.

## Rules for everyone

- Use `build_features` (src/features.py) for the inputs and `split_data` (src/evaluate.py) for the 70/30 train/test split, then score with `regression_fit` / `classification_fit`. This way every model is tested on the same movies.

- Model interface: `fit(X, y)`, `predict(X)`, and for classifiers `predict_proba(X)` returning an (n, 2) array. Inputs are NumPy arrays.
- Models standardize features inside `fit()` using training rows only.
- Compare against `results/baselines.csv`. Report accuracy next to the always-guess-majority baseline (72%).
- Never use vote_average, vote_count, popularity, profit or roi as features (known only after release).
- Never commit the TMDb API key.

## Git workflow

One branch per task (`feat/...`), a pull request reviewed by a teammate, merged with a merge commit (no squash).

*This product uses the TMDB API but is not endorsed or certified by TMDB.*

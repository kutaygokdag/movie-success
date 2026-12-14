"""Numbers and Figure 1 for the Introduction, Data Description and Discussion.

    python -m src.data_summary

Writes three files:
    results/data_summary.csv               Table 2 (the 519 films at a glance)
    results/figures/budget_vs_revenue.png  Figure 1
    results/robustness_checks.csv          checks quoted in the Discussion: how stable
                                           the baseline scores are, what budget alone
                                           explains, and whether errors are larger
                                           for non-English films
"""
import matplotlib

matplotlib.use("Agg")                       # save files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.clean import ROOT, STRONG_PROFIT_ROI, load_clean
from src.evaluate import SEED, TEST_SIZE, split_data
from src.features import COVID_YEARS, GENRES_KEEP, build_features

RESULTS = ROOT / "results"
N_BOOT = 4000        # bootstrap resamples of the test set
N_SPLITS = 200       # other random 70/30 splits
N_PERM = 20000       # label shuffles for the language check

# Figure colours: most films in quiet grey, one blue accent on the films the title is about
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ACCENT, QUIET = "#257de0", "#c4c4c4"


def ridge():
    """The scikit-learn ridge baseline, as in baselines.py."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 2, 20)))


def logistic():
    """The scikit-learn logistic regression baseline, as in baselines.py."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def summary_table(df):
    """Table 2: median, middle 50% and range of the main numeric columns."""
    columns = {
        "Budget ($ millions)": df["budget_m"],
        "Worldwide revenue ($ millions)": df["revenue_m"],
        "Revenue / budget": df["roi"],
        "Runtime (minutes)": df["runtime"],
    }
    rows = {name: {"median": s.median(), "q25": s.quantile(0.25), "q75": s.quantile(0.75),
                   "min": s.min(), "max": s.max()}
            for name, s in columns.items()}
    return pd.DataFrame(rows).T.round(2)


def print_facts(df):
    """Counts quoted in the Data Description."""
    covid = df["release_year"].isin(COVID_YEARS)
    english = df["language"] == "en"
    fifth = pd.qcut(df["budget"], 5)
    short = 1 - df["strong_profit"].groupby(fifth, observed=True).mean()
    print(f"{len(df)} films released {df['release_year'].min()}-{df['release_year'].max()}")
    print("Films per year:", df["release_year"].value_counts().sort_index().to_dict())
    print(f"English: {english.sum()} ({english.mean():.1%}) | largest genre: "
          f"{df['main_genre'].value_counts().idxmax()} ({df['main_genre'].value_counts().max()})")
    print(f"Strong profit: {df['strong_profit'].sum()} ({df['strong_profit'].mean():.1%}) | "
          f"earned back budget: {df['profitable'].mean():.1%}")
    print(f"Strong profit in {COVID_YEARS}: {df.loc[covid, 'strong_profit'].mean():.0%} of "
          f"{covid.sum()} films | other years: {df.loc[~covid, 'strong_profit'].mean():.0%}")
    print("Share below 2.5x budget, cheapest to most expensive fifth:", short.round(2).tolist())


def plot_budget_revenue(df, path):
    """Figure 1: budget vs worldwide revenue on log scales; films short of 2.5x in blue."""
    b, r = df["budget_m"], df["revenue_m"]
    short = ~df["strong_profit"].astype(bool)
    slope, intercept = np.polyfit(np.log10(b), np.log10(r), 1)
    corr = np.corrcoef(np.log(b), np.log(r))[0, 1]
    share = 1 - df["strong_profit"].groupby(pd.qcut(b, 5), observed=True).mean()

    fig, ax = plt.subplots(figsize=(7.2, 5.3))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.805, bottom=0.135)

    # Reference line, trend line, then the films (blue drawn last so it stays on top)
    x = np.array([0.7, 1000])
    ref, = ax.plot(x, STRONG_PROFIT_ROI * x, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1,
                   label="Revenue = 2.5 × budget")
    trend, = ax.plot(x, 10 ** intercept * x ** slope, color=INK, linewidth=2, solid_capstyle="round",
                     zorder=4, label=f"Average trend: 10× budget, {10 ** slope:.1f}× revenue")
    above = ax.scatter(b[~short], r[~short], s=22, color=QUIET, edgecolor="white", linewidth=0.6,
                       zorder=2, label=f"More than 2.5× budget ({(~short).sum()} films)")
    below = ax.scatter(b[short], r[short], s=22, color=ACCENT, edgecolor="white", linewidth=0.6,
                       zorder=3, label=f"Below 2.5× budget ({short.sum()} films)")

    # Label the two films named in the Introduction, in open space
    marvels = df.loc[df["title"] == "The Marvels"].iloc[0]
    insidious = df.loc[df["title"] == "Insidious"].iloc[0]
    ax.annotate(f"Insidious (2011)\n{insidious['roi']:.0f}× its budget",
                xy=(insidious["budget_m"], insidious["revenue_m"]), xytext=(0.78, 200),
                fontsize=8, color=INK, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8, shrinkB=3))
    ax.annotate(f"The Marvels (2023)\n{marvels['roi']:.2f}× its budget",
                xy=(marvels["budget_m"], marvels["revenue_m"]), xytext=(930, 30),
                fontsize=8, color=INK, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8, shrinkB=3))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.7, 1000)
    ax.set_ylim(0.3, 6000)
    ticks = [1, 10, 100, 1000]
    labels = ["$1M", "$10M", "$100M", "$1B"]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Production budget (log scale)", color=INK_2, fontsize=9.5)
    ax.set_ylabel("Worldwide box-office revenue (log scale)", color=INK_2, fontsize=9.5)
    ax.tick_params(colors=INK_2, labelsize=9, length=0, pad=6)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)

    legend = ax.legend(handles=[below, above, ref, trend], loc="upper left", frameon=False,
                       fontsize=8, handletextpad=0.5, handlelength=2.2, borderaxespad=0.4,
                       labelspacing=0.45, markerscale=1.2)
    for text in legend.get_texts():
        text.set_color(INK)

    fig.text(0.13, 0.945, "Bigger budgets earn more, but fall short of 2.5× their cost more often",
             fontsize=11.5, color=INK, weight="bold", ha="left")
    fig.text(0.13, 0.895, f"Share of films below 2.5× their budget: {share.iloc[0]:.0%} in the cheapest "
             f"fifth, {share.iloc[-1]:.0%} in the most expensive fifth.", fontsize=9, color=INK_2, ha="left")
    fig.text(0.13, 0.855, f"Each dot is one film. Both axes use log scales; correlation of the logs: {corr:.2f}.",
             fontsize=9, color=INK_2, ha="left")
    fig.text(0.13, 0.022, f"Source: TMDb API, {len(df)} theatrical films released 2010–2024. "
             "Code: src/data_summary.py", fontsize=7.5, color=INK_2, ha="left")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def robustness_checks(df):
    """The checks quoted in the Discussion, as (check, value) rows."""
    X, y_reg, y_clf = build_features(df)
    rows = []

    def add(check, value):
        rows.append({"check": check, "value": round(float(value), 3)})

    # 1. What budget alone explains, on the shared split
    Xtr, Xte, ytr, yte = split_data(X, y_reg)
    b = list(X.columns).index("log_budget")
    full = ridge().fit(Xtr, ytr)
    budget_only = ridge().fit(Xtr[:, [b]], ytr)
    pred_r = full.predict(Xte)
    add("Q1 ridge test R2, all 15 inputs", r2_score(yte, pred_r))
    add("Q1 ridge test R2, log budget only", r2_score(yte, budget_only.predict(Xte[:, [b]])))

    # 2. Bootstrap the test set (models fixed): how precise are the test scores?
    Ctr, Cte, ctr, cte = split_data(X, y_clf, classification=True)
    logit = logistic().fit(Ctr, ctr)
    forest = RandomForestClassifier(300, min_samples_leaf=3, random_state=0).fit(Ctr, ctr)
    p_logit, p_forest = logit.predict_proba(Cte)[:, 1], forest.predict_proba(Cte)[:, 1]
    c_logit, c_forest = logit.predict(Cte), forest.predict(Cte)
    add("Q2 test films labelled strong profit by logistic regression", c_logit.sum())
    add("Q2 test films labelled strong profit by random forest", c_forest.sum())
    add("Q2 test films", len(cte))
    p = cte.mean()
    add("Q2 accuracy margin of error (95%, binomial) on the test set", 1.96 * np.sqrt(p * (1 - p) / len(cte)))

    rng = np.random.default_rng(0)
    boot = {"Q1 ridge test R2": [], "Q2 logistic test AUC": [], "Q2 random forest test AUC": [],
            "Q2 logistic accuracy minus always-guess": [], "Q2 random forest accuracy minus always-guess": []}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(yte), len(yte))
        j = rng.integers(0, len(cte), len(cte))
        y = cte[j]
        boot["Q1 ridge test R2"].append(r2_score(yte[i], pred_r[i]))
        boot["Q2 logistic test AUC"].append(roc_auc_score(y, p_logit[j]))
        boot["Q2 random forest test AUC"].append(roc_auc_score(y, p_forest[j]))
        # always guessing "strong profit" is right for exactly the share of positives
        boot["Q2 logistic accuracy minus always-guess"].append(accuracy_score(y, c_logit[j]) - y.mean())
        boot["Q2 random forest accuracy minus always-guess"].append(accuracy_score(y, c_forest[j]) - y.mean())
    for name, values in boot.items():
        low, high = np.percentile(values, [2.5, 97.5])
        add(f"{name}: bootstrap 95% interval, low", low)
        add(f"{name}: bootstrap 95% interval, high", high)

    # 3. Other random splits: how much does the score depend on which films are held out?
    Xa, ya, ca = np.asarray(X, dtype=float), np.asarray(y_reg), np.asarray(y_clf)
    r2s, aucs, test_beats_train = [], [], 0
    for seed in range(N_SPLITS):
        a = train_test_split(Xa, ya, test_size=TEST_SIZE, random_state=seed)
        m = ridge().fit(a[0], a[2])
        r2s.append(r2_score(a[3], m.predict(a[1])))
        test_beats_train += r2s[-1] > r2_score(a[2], m.predict(a[0]))
        c = train_test_split(Xa, ca, test_size=TEST_SIZE, random_state=seed, stratify=ca)
        aucs.append(roc_auc_score(c[3], logistic().fit(c[0], c[2]).predict_proba(c[1])[:, 1]))
    for name, values in (("Q1 ridge test R2", r2s), ("Q2 logistic test AUC", aucs)):
        add(f"{name} over {N_SPLITS} splits: median", np.median(values))
        add(f"{name} over {N_SPLITS} splits: 5th percentile", np.percentile(values, 5))
        add(f"{name} over {N_SPLITS} splits: 95th percentile", np.percentile(values, 95))
    add(f"Q1 share of {N_SPLITS} splits where ridge test R2 beats training R2", test_beats_train / N_SPLITS)

    # 4. Errors by language and genre: each film predicted by a ridge model that never saw it
    oof = cross_val_predict(ridge(), Xa, ya, cv=KFold(5, shuffle=True, random_state=SEED))
    abs_err = np.abs(ya - oof)
    non_en = (df["language"] != "en").to_numpy()
    gap = abs_err[non_en].mean() - abs_err[~non_en].mean()
    rng = np.random.default_rng(1)
    shuffled = [abs_err[s].mean() - abs_err[~s].mean()
                for s in (rng.permutation(non_en) for _ in range(N_PERM))]
    add("Non-English films", non_en.sum())
    add("Q1 ridge mean absolute error (log units), English films", abs_err[~non_en].mean())
    add("Q1 ridge mean absolute error (log units), non-English films", abs_err[non_en].mean())
    add("Q1 ridge typical miss factor, English films", np.exp(abs_err[~non_en].mean()))
    add("Q1 ridge typical miss factor, non-English films", np.exp(abs_err[non_en].mean()))
    add(f"Share of {N_PERM} language shuffles with a gap this large", np.mean(np.array(shuffled) >= gap))
    # same comparison among small films only, so budget size can't explain the gap
    small = (df["budget_m"] < 25).to_numpy()
    add("Q1 ridge typical miss factor, English films under $25M", np.exp(abs_err[small & ~non_en].mean()))
    add("Q1 ridge typical miss factor, non-English films under $25M", np.exp(abs_err[small & non_en].mean()))
    add("Films under $25M: English", (small & ~non_en).sum())
    add("Films under $25M: non-English", (small & non_en).sum())
    genre = df["main_genre"].where(df["main_genre"].isin(GENRES_KEEP), "Other").to_numpy()
    by_genre = pd.Series(abs_err).groupby(genre).mean()
    add("Q1 ridge typical miss factor, best genre group", np.exp(by_genre.min()))
    add("Q1 ridge typical miss factor, worst genre group", np.exp(by_genre.max()))
    print("Mean absolute error by genre group (log units):", by_genre.round(2).sort_values().to_dict())

    # 5. Returns per dollar: slope of log revenue on log budget (below 1 = smaller returns)
    lb, lr = np.log(df["budget"].to_numpy()), np.log(df["revenue"].to_numpy())
    rng = np.random.default_rng(2)
    slopes = [np.polyfit(lb[i], lr[i], 1)[0] for i in (rng.integers(0, len(lb), len(lb)) for _ in range(N_BOOT))]
    add("Slope of log revenue on log budget", np.polyfit(lb, lr, 1)[0])
    add("Slope: bootstrap 95% interval, low", np.percentile(slopes, 2.5))
    add("Slope: bootstrap 95% interval, high", np.percentile(slopes, 97.5))
    return pd.DataFrame(rows)


def main():
    df = load_clean()
    RESULTS.mkdir(parents=True, exist_ok=True)

    table = summary_table(df)
    table.to_csv(RESULTS / "data_summary.csv")
    print(f"Table 2\n{table}\n")
    print_facts(df)

    figure = RESULTS / "figures" / "budget_vs_revenue.png"
    plot_budget_revenue(df, figure)
    print(f"\nSaved {figure.relative_to(ROOT)}")

    checks = robustness_checks(df)
    checks.to_csv(RESULTS / "robustness_checks.csv", index=False)
    print(f"\n{checks.to_string(index=False)}")
    print(f"\nSaved {(RESULTS / 'robustness_checks.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Unsupervised spatial analysis: autocorrelation, local hot spots, area trajectories, projections."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CFG, FEATURES
from src.features.build import panel

S, SEED = CFG["spatial"], CFG["seed"]


def moran(values: np.ndarray, w: np.ndarray) -> dict:
    """Global and local Moran's I with conditional permutation p-values. `w` is row-standardized."""
    rng = np.random.default_rng(SEED)
    z = (values - values.mean()) / values.std()
    local = z * (w @ z)
    n, sims = len(z), np.empty((S["lisa_permutations"], len(z)))
    sims_global = np.empty(S["lisa_permutations"])
    for k in range(S["lisa_permutations"]):
        z_all = rng.permutation(z)
        sims_global[k] = (z_all * (w @ z_all)).mean()
        for i in range(n):      # keep area i fixed, draw its neighbors from all other areas
            others = rng.permutation(np.delete(z, i))[:np.count_nonzero(w[i])]
            sims[k, i] = z[i] * others.mean()
    p = (np.minimum((sims >= local).sum(0), (sims <= local).sum(0)) + 1) / (S["lisa_permutations"] + 1)
    lag, sig = w @ z, p < S["lisa_alpha"]
    label = np.select([sig & (z > 0) & (lag > 0), sig & (z < 0) & (lag < 0), sig & (z > 0), sig], ["high-high", "low-low", "high-low", "low-high"],
                      "not significant")
    return {"i": float(local.mean()), "p": float(((sims_global >= local.mean()).sum() + 1) / (S["lisa_permutations"] + 1)),
            "local": local, "local_p": p, "label": label}


def trajectories(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict, dict]:
    """Clusters areas by the shape of their monthly series, not by their size."""
    c = panel(daily)
    monthly = c.resample("MS").mean()       # per day, so month length does not matter
    relative = monthly / monthly.mean()
    shape = relative.rolling(3, center=True, min_periods=2).mean().T
    scores, best = {}, None
    for k in S["cluster_k"]:
        labels = KMeans(k, n_init=S["kmeans_inits"], random_state=SEED).fit_predict(shape)
        scores[k] = float(silhouette_score(shape, labels))
        if scores[k] == max(scores.values()):
            best = labels
    # Number clusters by growth, so labels are stable and readable (0 = strongest decline).
    growth = shape.iloc[:, -12:].mean(axis=1) - shape.iloc[:, :12].mean(axis=1)
    order = growth.groupby(best).mean().sort_values().index
    labels = pd.Series(pd.Series(best).map({old: new for new, old in enumerate(order)}).to_numpy(), index=c.columns, name="cluster")
    long = monthly.stack().rename("crime_count").reset_index().rename(columns={"date": "month"})
    long["relative"] = relative.stack().to_numpy()
    info = {str(k): {"areas": int((labels == k).sum()), "growth_pct": float(100 * growth[labels == k].mean())} for k in sorted(labels.unique())}
    return long, labels, scores, info


def project(x: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """PCA and t-SNE of a row sample. `x` carries the features and `season`."""
    z = StandardScaler().fit_transform(x[FEATURES])
    pca = PCA(min(10, z.shape[1]), random_state=SEED).fit(z)
    xy = {"PCA": pca.transform(z)[:, :2],
          "t-SNE": TSNE(perplexity=min(CFG["export"]["tsne_perplexity"], len(z) // 4), random_state=SEED, n_jobs=CFG["n_jobs"]).fit_transform(pca.transform(z))}
    keep = x[["high_crime_day", "community_area", "season", "crime_count"]]
    out = pd.concat([keep.assign(method=m, x=v[:, 0], y=v[:, 1]) for m, v in xy.items()], ignore_index=True)
    top = {f"PC{i + 1}": dict(sorted(zip(FEATURES, pca.components_[i].tolist()), key=lambda t: -abs(t[1]))[:8]) for i in range(2)}
    return out, {"explained": pca.explained_variance_ratio_.tolist(), "loadings": top}

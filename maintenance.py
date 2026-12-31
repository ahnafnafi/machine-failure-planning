"""When should a machine be serviced: on a fixed schedule, or when its sensors say so?

Run:  python maintenance.py      (about 1 minute)
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
CAP = 125        # Early in life sensors show no wear, so "125 or more left" is treated as one group.
SERVICE_COST, FAILURE_COST = 1.0, 5.0     # ASSUMPTION: a breakdown costs 5 times a planned service.


def read(name): return pd.read_csv(f"data/{name}_FD001.txt", sep=r"\s+", header=None, names=COLS)


def features(d):
    """Current wear signals plus their recent average and drift. Only uses the past of each engine."""
    s = [c for c in COLS[5:] if d[c].nunique() > 5]; g = d.groupby("unit")[s]
    mean = g.transform(lambda x: x.rolling(10, min_periods=1).mean()); long = g.transform(lambda x: x.rolling(40, min_periods=1).mean())
    return pd.concat([d[["cycle"]], mean.add_suffix("_avg"), (mean - long).add_suffix("_drift")], axis=1)


def model(seed=0, **k): return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, random_state=seed, **k)


def policy_cost(lives, when):
    """Average cost per cycle of running time. `when` = cycle at which each engine is serviced."""
    failed = when >= lives; run = np.where(failed, lives, when)
    return {"cost_per_1000_cycles": float((np.where(failed, FAILURE_COST, SERVICE_COST)).sum() / run.sum() * 1000),
            "breakdowns_pct": float(failed.mean() * 100), "life_used_pct": float((run / lives).mean() * 100)}


def main():
    tr, te = read("train"), read("test"); truth = pd.read_csv("data/RUL_FD001.txt", header=None)[0].values
    life = tr.groupby("unit").cycle.max(); tr["left"] = tr.unit.map(life) - tr.cycle
    R = {"train_engines": int(len(life)), "life_median": float(life.median()), "life_min": int(life.min()), "life_max": int(life.max())}

    # ---------- 1. Predict remaining life for 100 unseen engines ----------
    X, Xt = features(tr), features(te); Xt = Xt[X.columns]; last = te.groupby("unit").tail(1).index; age = te.loc[last, "cycle"].values
    m = model().fit(X, tr.left.clip(upper=CAP)); pred = m.predict(Xt.loc[last])
    # Baseline uses age only: the average remaining life of training engines that got this old.
    age_only = np.array([np.minimum(life[life > a] - a, CAP).mean() if (life > a).any() else 0 for a in age])
    cap = np.minimum(truth, CAP)
    err = lambda p: {"avg_error_cycles": float(np.abs(p - cap).mean()), "rmse": float(np.sqrt(((p - cap) ** 2).mean())),
                     "avg_error_if_under_50_left": float(np.abs(p - cap)[truth < 50].mean()), "too_optimistic_by_20plus": int((p - cap > 20).sum())}
    R["test"] = {"Age only": err(age_only), "Sensors": err(pred)}; R["n_under_50"] = int((truth < 50).sum())
    lo, hi = (model(loss="quantile", quantile=q).fit(X, tr.left.clip(upper=CAP)).predict(Xt.loc[last]) for q in (0.05, 0.95))
    R["range90_coverage"] = float(((cap >= lo) & (cap <= hi)).mean())

    # ---------- 2. Turn predictions into a service rule ----------
    # Predictions for each training engine come from models that never saw that engine.
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(X, groups=tr.unit): oof[b] = model().fit(X.iloc[a], tr.left.iloc[a].clip(upper=CAP)).predict(X.iloc[b])
    tr["pred"] = oof; L = life.values; units = life.index.values
    def sensor_when(k, u):
        d = tr[tr.unit.isin(u) & (tr.pred <= k)].groupby("unit").cycle.min(); return d.reindex(u).fillna(9999).values
    ages, ks = range(60, 360, 2), range(5, 81)
    # Choose each rule's setting on half the engines and score it on the other half, many times.
    rng = np.random.default_rng(0); res = {"Run to failure": [], "Fixed schedule": [], "Sensor rule": []}; ch = []
    W = {k: sensor_when(k, units) for k in ks}
    for _ in range(200):
        i = rng.permutation(len(L)); a, b = i[:50], i[50:]
        A = min(ages, key=lambda x: policy_cost(L[a], np.full(50, x))["cost_per_1000_cycles"]); K = min(ks, key=lambda k: policy_cost(L[a], W[k][a])["cost_per_1000_cycles"]); ch.append((A, K))
        res["Run to failure"].append(policy_cost(L[b], np.full(50, 9999))); res["Fixed schedule"].append(policy_cost(L[b], np.full(50, A))); res["Sensor rule"].append(policy_cost(L[b], W[K][b]))
    R["rules"] = {n: pd.DataFrame(v).mean().to_dict() for n, v in res.items()}; R["typical_settings"] = {"service_at_cycle": float(np.median([c[0] for c in ch])), "service_when_predicted_left": float(np.median([c[1] for c in ch]))}
    # Does the conclusion depend on the cost assumption?
    global FAILURE_COST; keep = FAILURE_COST; R["saving_vs_schedule_by_failure_cost"] = {}
    for c in (2, 5, 10, 20):
        FAILURE_COST = c; f = min(policy_cost(L, np.full(len(L), x))["cost_per_1000_cycles"] for x in ages); s = min(policy_cost(L, W[k])["cost_per_1000_cycles"] for k in ks); R["saving_vs_schedule_by_failure_cost"][str(c)] = (1 - s / f) * 100
    FAILURE_COST = keep
    json.dump(R, open("results.json", "w"), indent=2); print(json.dumps(R, indent=1))

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    fig, ax = plt.subplots(figsize=(7, 4)); KaplanMeierFitter().fit(life, label="Engines").plot_survival_function(ax=ax, color="#2563a8", legend=False)
    ax.set(xlabel="Cycles run", ylabel="Share still running", title="Lifetimes vary a lot, so one fixed date cannot suit all"); fig.tight_layout(); fig.savefig("figures/survival.png"); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 4), sharey=True)
    for a, (n, p) in zip(ax, (("Age only", age_only), ("Sensors", pred))): a.scatter(cap, p, s=16, color="#2563a8"); a.plot([0, 125], [0, 125], "--", color="#9aa3ad"); a.set(title=n, xlabel="True cycles left (capped at 125)")
    ax[0].set_ylabel("Predicted cycles left"); fig.tight_layout(); fig.savefig("figures/predictions.png"); plt.close(fig)


if __name__ == "__main__":
    main()

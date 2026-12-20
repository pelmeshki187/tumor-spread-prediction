"""Cross-fitted IPCW scores. Event codes: 0 censored, 1 target, 2 competing."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv


def check(name, days, event, designs, horizon=1095, repeats=5, radiomics=False):
    days, event = np.asarray(days, float), np.asarray(event, float)
    assert np.isin(event, [0, 1, 2]).all() and np.all(days >= 0)
    y = (event == 1) & (days <= horizon)
    seen = (event != 0) | (days >= horizon)
    print(name, horizon, "N/events/early", len(y), y.sum(), (~seen).sum(), flush=True)
    stats = []
    for seed in range(repeats):
        p = {}
        w = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(days, y):
            times, surv = kaplan_meier_estimator(event[tr] != 0, days[tr], reverse=True)
            assert times[-1] >= horizon
            g = np.r_[1., surv][times.searchsorted(np.minimum(days, horizon))]
            assert np.all(g > 0)
            wt = (seen / g)[tr]
            w[te] = (seen / g)[te]

            def add(label, pred):
                p.setdefault(label, np.full(len(y), np.nan))[te] = pred

            add("group", np.average(y[tr], weights=wt))
            for label, x in designs.items():
                x = np.asarray(x, dtype=float)
                imp = SimpleImputer(strategy="median").fit(x[tr])
                z = imp.transform(x)
                z = StandardScaler().fit(z[tr]).transform(z)
                if radiomics and label == "panel":
                    # Preserve age and volume, rank the remaining features on training data only.
                    residual = y[tr] - np.average(y[tr], weights=wt)
                    corr = np.abs(z[tr, 2:].T @ (wt * residual))
                    idx = np.argsort(-corr)[:8] + 2
                    variants = {"top8": z[:, np.r_[0, 1, idx]],
                                "ridge_all": np.c_[z[:, :2], z[:, 2:] / np.sqrt(len(corr))]}
                else:
                    variants = {label: z}
                for key, features in variants.items():
                    model = LogisticRegression(C=0.1, max_iter=500)
                    model.fit(features[tr], y[tr], sample_weight=wt)
                    add(key, model.predict_proba(features[te])[:, 1])
                if z.shape[1] <= 12:
                    target = Surv.from_arrays(y[tr], np.minimum(days[tr], horizon))
                    cox = CoxPHSurvivalAnalysis(alpha=10).fit(z[tr], target)
                    add(label + "_cox_rank", cox.predict(z[te]))
        scores = {}
        for label, pred in p.items():
            auc = roc_auc_score(y, pred, sample_weight=w)
            brier = 0 if label.endswith("_rank") else np.mean(w * (y - pred)**2)
            scores[label] = (auc, brier)
        stats.append(scores)
    for label in stats[0]:
        a, b = np.array([s[label] for s in stats]).T
        print(label, round(a.mean(), 5), round(a.min(), 5), round(a.max(), 5),
              round(b.mean(), 6) if b.mean() else "-", flush=True)

"""Paired, conditional evaluation of held-out patient predictions."""
import numpy as np
from sksurv.nonparametric import kaplan_meier_estimator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def folds(strata, seed, n=5):
    out = np.full(len(strata), -1)
    for k, (_, test) in enumerate(StratifiedKFold(n, shuffle=True, random_state=seed).split(out, strata)):
        out[test] = k
    return out


def evaluate(y, w, predictions, reference, seed):
    if not np.all(np.isfinite(w) & (w >= 0)) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid labels or weights")
    samples = np.random.default_rng(seed).integers(len(y), size=(2000, len(y)))
    result = {}
    for name, p in predictions.items():
        if not np.all((0 <= p) & (p <= 1)):
            raise ValueError("Missing or invalid predictions")
        loss = w * (y - p)**2
        diff = loss - w * (y - predictions[reference])**2
        result[name] = {
            "brier": float(loss.mean()), "auc": float(roc_auc_score(y, p, sample_weight=w)),
            "mean_risk": float(p.mean()), "observed": float(np.average(y, weights=w)),
            "delta_vs_" + reference: float(diff.mean()),
            "paired_fixed_oof_95": np.quantile(diff[samples].mean(axis=1), [.025, .975]).tolist(),
        }
    return result


H = 3 * 365.25


def weights(train, sample):
    # Events precede censoring on tied days. Use G(t-) for an observed event.
    times, survival = kaplan_meier_estimator(
        train.event_type.to_numpy() != 0, train.time_days.to_numpy(), reverse=True)
    if times[-1] < H:
        raise ValueError("No training support at horizon")
    t = sample.time_days.to_numpy()
    event = sample.event_type.to_numpy()
    g = np.r_[1., survival][times.searchsorted(np.minimum(t, H), side="left")]
    if np.any(g <= 0):
        raise ValueError("Zero censoring survival")
    return ((event == 1) & (t <= H)).astype(int), ((event != 0) | (t >= H)) / g

"""Small synthetic sensitivity study using the actual nested D3/D5 estimators."""
import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from duke_nested import H, fit, folds, strata, weights
from project_data import ROOT, save_json


def sample(seed, beta, n=674):
    rng = np.random.default_rng(seed)
    age, volume, signal = rng.normal(size=(3, n))
    # Two correlated blocks with dominant first two components.
    latent = np.column_stack([signal, rng.normal(size=n)])
    embedding = latent @ rng.normal(size=(2, 256)) + rng.normal(size=(n, 256))
    x = np.column_stack([age, volume, embedding])
    score = .25*age + .35*volume + beta*signal
    intercept = brentq(lambda a: expit(a+score).mean()*.9 - 30/n, -30, 30)
    event = rng.random(n) < expit(score+intercept)
    death = ~event & (rng.random(n) < .05)
    t = np.where(event | death, rng.integers(1, H, n), H+365)
    censor = np.where(rng.random(n) < .2, rng.integers(1, H, n), H+366)
    out = pd.DataFrame(dict(time_days=np.minimum(t, censor),
                            event_type=np.where(t <= censor, event.astype(int)+2*death, 0)))
    return x, out, rng.random(n)


def trial(x, out, split):
    delta = np.empty(len(out))
    for k in range(5):
        test = split == k
        train = out[~test]
        y, w = weights(train, out[test])
        losses = []
        for name in ("D3", "D5"):
            model, _ = fit(x[~test], train, name)
            losses.append(w*(y-model.predict_proba(x[test])[:, 1])**2)
        delta[test] = losses[1]-losses[0]
    boot = np.random.default_rng(42).choice(delta, (2000, len(delta))).mean(1)
    return delta.mean(), np.quantile(boot, .975) < 0


@threadpool_limits.wrap(limits=1)
def run(repeats):
    results = []
    for beta in (0., .6, 1.2):
        for coverage in (1., .8):
            values, events, skipped = [], [], 0
            for i in range(repeats):
                x, out, u = sample(100+i, beta)
                keep = u < coverage
                splits = [folds(strata(out), seed)[keep] for seed in (42, 43)]
                if any(np.min(np.bincount(s[strata(out[keep]) == 1], minlength=5)) == 0 for s in splits):
                    skipped += 1
                    continue
                events.append(int(sum(strata(out[keep]) == 1)))
                values.append([trial(x[keep], out[keep], s) for s in splits])
            if not values:
                raise ValueError("No valid synthetic cohorts")
            delta, detected = np.moveaxis(np.asarray(values), -1, 0)
            results.append(dict(beta=beta, coverage=coverage, skipped=skipped, cohorts=len(values),
                                mean_events=float(np.mean(events)), mean_delta=float(delta.mean()),
                                split_change=float(np.abs(delta[:, 0]-delta[:, 1]).mean()),
                                upper_ci_below_zero=float(detected.mean())))
            print(results[-1], flush=True)
    save_json(ROOT/"reports/duke/simulation.json", dict(repeats=repeats, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    run(parser.parse_args().repeats)

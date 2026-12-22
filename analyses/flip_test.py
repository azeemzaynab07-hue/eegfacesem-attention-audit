"""Test 1. The attention flip.

Train a decoder on face attribute A vs B in the blocks where A was the target,
test it in the blocks where B was the target (and the reverse). The faces are the
same kinds of faces; only attention flips. A decoder reading the face should keep
working (AUC > 0.5). A decoder reading attention should invert (AUC < 0.5).

Usage: python analyses/flip_test.py [01 02 ... | all]  then  python analyses/flip_test.py --summary"""
import os, sys, json
import numpy as np
from scipy import stats
from common import out_dir, subjects_from_argv, save
from facesem.data import load, display_lag, window, PAIRS
from facesem.decode import svm_scores, auc

OUT = out_dir("flip")


def cross(X, times, task, rel, keep, lo, hi):
    F = window(X, times, lo, hi)
    res = {}
    for a, b, name in PAIRS:
        ia, ib = (task == a) & keep, (task == b) & keep
        y = np.where(task == a, rel, 1 - rel)          # 1 = a face of pole a, in both block types
        res[name] = [auc(y[ib], svm_scores(F[ia], y[ia], F[ib])),
                     auc(y[ia], svm_scores(F[ib], y[ib], F[ia]))]
    return res


def person(sub):
    X, times, ch, task, t, rel, img, prev = load(sub)
    keep = prev != 1                                   # drop trials that follow a target (its late response spills over)
    lag, n170 = display_lag(X, times, ch, keep)
    full = cross(X, times, task, rel, keep, 0.05 + lag, min(0.65 + lag, 0.9))
    early = cross(X, times, task, rel, keep, 0.05 + lag, 0.25 + lag)
    return {"sub": sub, "lag_ms": lag * 1000, "n170_ms": n170 * 1000, "n_kept": int(keep.sum()),
            "full": full, "full_score": float(np.mean([np.mean(v) for v in full.values()])),
            "early": early, "early_score": float(np.mean([np.mean(v) for v in early.values()]))}


def summary():
    R = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.startswith("sub-")]
    f = np.array([r["full_score"] for r in R]); e = np.array([r["early_score"] for r in R])
    s = {"n": len(R), "full_mean": float(f.mean()), "full_n_below_0.5": int((f < 0.5).sum()),
         "full_p_below": float(stats.ttest_1samp(f, 0.5, alternative="less").pvalue),
         "early_mean": float(e.mean()), "early_n_above_0.5": int((e > 0.5).sum()),
         "early_p_above": float(stats.ttest_1samp(e, 0.5, alternative="greater").pvalue),
         "lag_at_100ms_cap": int(sum(abs(r["lag_ms"] - 100) < 1e-6 for r in R))}
    save(os.path.join(OUT, "summary.json"), s); print(json.dumps(s, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary"]:
        summary()
    else:
        for sub in subjects_from_argv(sys.argv[1:]):
            p = os.path.join(OUT, f"sub-{sub}.json")
            if os.path.exists(p): continue
            o = person(sub); save(p, o)
            print(sub, f"flip full {o['full_score']:.3f}, early {o['early_score']:.3f}, lag {o['lag_ms']:.0f} ms", flush=True)

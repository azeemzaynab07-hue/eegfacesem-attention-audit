"""Test 2. The balanced design.

Pool each task with its partner (e.g. female-target and male-target blocks). Label every
trial by its face (female or male), not by target status. Each class is then about 30%
attended and 70% ignored, so attention cannot predict the label. Folds hold out whole blocks.

Controls on the same trials: labels shuffled within each block (should be about 0.5), and
attention itself (target vs non-target; should be well above 0.5).

Usage: python analyses/balanced.py [01 02 ... | all]  then  python analyses/balanced.py --summary"""
import os, sys, json
import numpy as np
from scipy import stats
from common import out_dir, subjects_from_argv, save
from facesem.data import load, display_lag, window, block_index, PAIRS
from facesem.decode import svm_scores, auc

OUT = out_dir("balanced")


def person(sub):
    X, times, ch, task, t, rel, img, prev = load(sub)
    kblk = block_index(t, task, rel)
    lag, _ = display_lag(X, times, ch, prev != 1)
    rng = np.random.default_rng(int(sub))
    out = {"sub": sub, "lag_ms": lag * 1000}
    for wname, (lo, hi) in (("full", (0.05 + lag, min(0.65 + lag, 0.9))), ("early", (0.05 + lag, 0.25 + lag))):
        F = window(X, times, lo, hi)
        out[wname] = {}
        for a, b, name in PAIRS:
            m = np.isin(task, [a, b]) & (prev != 1)
            face = np.where(task == a, rel, 1 - rel)          # 1 = a face of pole a
            shuffled = face.copy()
            for blk in np.unique(np.c_[task[m], kblk[m]], axis=0):
                s = np.flatnonzero(m & (task == blk[0]) & (kblk == blk[1]))
                shuffled[s] = rng.permutation(face[s])
            r = {"face": [], "shuffled": [], "attention": []}
            for f in range(4):
                tr, te = m & (kblk != f), m & (kblk == f)
                for key, y in (("face", face), ("shuffled", shuffled), ("attention", rel)):
                    r[key].append(auc(y[te], svm_scores(F[tr], y[tr], F[te])))
            out[wname][name] = {k: float(np.mean(v)) for k, v in r.items()}
    return out


def summary():
    R = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.startswith("sub-")]
    s = {"n": len(R)}
    for w in ("full", "early"):
        s[w] = {}
        for _, _, name in PAIRS:
            d = {k: np.array([r[w][name][k] for r in R]) for k in ("face", "shuffled", "attention")}
            s[w][name] = {**{k + "_mean": float(v.mean()) for k, v in d.items()},
                          "face_n_above_0.5": int((d["face"] > 0.5).sum()),
                          "face_p_above": float(stats.ttest_1samp(d["face"], 0.5, alternative="greater").pvalue)}
    save(os.path.join(OUT, "summary.json"), s); print(json.dumps(s, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary"]:
        summary()
    else:
        for sub in subjects_from_argv(sys.argv[1:]):
            p = os.path.join(OUT, f"sub-{sub}.json")
            if os.path.exists(p): continue
            o = person(sub); save(p, o); fm = o["full"]["female_vs_male"]
            print(sub, f"face {fm['face']:.3f}, shuffled {fm['shuffled']:.3f}, attention {fm['attention']:.3f}", flush=True)

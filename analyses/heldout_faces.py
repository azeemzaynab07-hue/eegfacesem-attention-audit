"""Test 3. Is the balanced female/male signal real face information?

Same balanced female + male trials as Test 2, but folds are split by face identity, so no
test face was ever seen in training. Three readouts:
  H      full window (50 to 650 ms after the person's delay correction)
  clean  window ending before the next face appears (50 to 450 ms), because targets never
         follow targets, so the next face's attribute is anti-correlated with the current one
  T      time course: 50 ms windows every 25 ms, to find when the signal starts

Usage: python analyses/heldout_faces.py [01 02 ... | all]  then  python analyses/heldout_faces.py --summary"""
import os, sys, json
import numpy as np
from scipy import stats
from common import out_dir, subjects_from_argv, save
from facesem.data import load, display_lag, window, next_target
from facesem.decode import auc_heldout_faces

OUT = out_dir("heldout_faces")
STARTS = np.round(np.arange(-0.100, 0.6001, 0.025), 3)


def person(sub):
    X, times, ch, task, t, rel, img, prev = load(sub)
    lag, _ = display_lag(X, times, ch, prev != 1)
    m = np.isin(task, [1224, 1223]) & (prev != 1)
    y_all = np.where(task == 1224, rel, 1 - rel)            # 1 = female face
    y, Xm, faces = y_all[m], X[m], img[m]
    nxt = next_target(t, rel)
    ny = np.where(task == 1224, nxt, 1 - nxt)              # next face's pole, where known
    k = m & (nxt >= 0)
    return {"sub": sub, "lag_ms": lag * 1000, "n_trials": int(m.sum()), "n_faces": int(len(np.unique(faces))),
            "H_full": auc_heldout_faces(window(Xm, times, 0.05 + lag, min(0.65 + lag, 0.9)), y, faces),
            "clean": auc_heldout_faces(window(Xm, times, 0.05 + lag, 0.45 + lag), y, faces),
            "corr_current_vs_next_pole": float(np.corrcoef(y_all[k], ny[k])[0, 1]),
            "T": {f"{s:.3f}": auc_heldout_faces(window(Xm, times, s + lag, min(s + 0.05 + lag, 0.9)), y, faces) for s in STARTS}}


def fdr(p, q=0.05):
    """Benjamini-Hochberg: which p-values survive at false discovery rate q."""
    p = np.asarray(p); o = np.argsort(p); n = len(p)
    ok = p[o] <= (np.arange(1, n + 1) / n) * q
    sig = np.zeros(n, bool)
    if ok.any(): sig[o[:np.max(np.flatnonzero(ok)) + 1]] = True
    return sig


def summary():
    R = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.startswith("sub-")]
    H = np.array([r["H_full"] for r in R]); C = np.array([r["clean"] for r in R]); P = np.array([r["corr_current_vs_next_pole"] for r in R])
    T = np.array([[r["T"][f"{x:.3f}"] for x in STARTS] for r in R])
    p = [stats.ttest_1samp(T[:, j], 0.5, alternative="greater").pvalue for j in range(len(STARTS))]
    sig = fdr(p); centres = (STARTS + 0.025) * 1000
    onset = next((centres[j] for j in range(len(sig) - 1) if sig[j] and sig[j + 1]), None)
    s = {"n": len(R),
         "H_mean": float(H.mean()), "H_n_above_0.5": int((H > 0.5).sum()), "H_p": float(stats.ttest_1samp(H, 0.5, alternative="greater").pvalue),
         "clean_mean": float(C.mean()), "clean_n_above_0.5": int((C > 0.5).sum()), "clean_p": float(stats.ttest_1samp(C, 0.5, alternative="greater").pvalue),
         "corr_current_vs_next_pole_mean": float(P.mean()),
         "onset_ms": None if onset is None else float(onset),
         "time_course": [{"centre_ms": float(c), "mean": float(T[:, j].mean()), "p": float(p[j]), "fdr_sig": bool(sig[j])} for j, c in enumerate(centres)]}
    save(os.path.join(OUT, "summary.json"), s)
    print(json.dumps({k: v for k, v in s.items() if k != "time_course"}, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary"]:
        summary()
    else:
        for sub in subjects_from_argv(sys.argv[1:]):
            pth = os.path.join(OUT, f"sub-{sub}.json")
            if os.path.exists(pth): continue
            o = person(sub); save(pth, o)
            print(sub, f"held-out faces {o['H_full']:.3f}, clean window {o['clean']:.3f}", flush=True)

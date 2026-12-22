"""Known-answer check: the refactored code must reproduce the original Nov 19 run exactly.
Point ORIGINAL at the folder of the original analysis (with results/gate30, balanced, robust).
Usage: ORIGINAL=../eegfacesem python analyses/check_against_record.py 01 02"""
import os, sys, json
from common import RESULTS
ORIG = os.path.join(os.environ["ORIGINAL"], "results")
worst = 0.0
for sub in sys.argv[1:]:
    f = json.load(open(os.path.join(RESULTS, "flip", f"sub-{sub}.json")))
    g = json.load(open(os.path.join(ORIG, "gate30", f"sub-{sub}.json")))
    b = json.load(open(os.path.join(RESULTS, "balanced", f"sub-{sub}.json")))
    bo = json.load(open(os.path.join(ORIG, "balanced", f"sub-{sub}.json")))
    h = json.load(open(os.path.join(RESULTS, "heldout_faces", f"sub-{sub}.json")))
    ho = json.load(open(os.path.join(ORIG, "robust", f"sub-{sub}.json")))
    diffs = {"lag": abs(f["lag_ms"] - g["lag_ms"]), "flip_full": abs(f["full_score"] - g["full_score"]),
             "flip_early": abs(f["early_score"] - g["early_score"]),
             "balanced_face": abs(b["full"]["female_vs_male"]["face"] - bo["full"]["female_vs_male"]["face"]),
             "balanced_shuffled": abs(b["full"]["female_vs_male"]["shuffled"] - bo["full"]["female_vs_male"]["shuffled"]),
             "heldout_H": abs(h["H_full"] - ho["H_full"]),
             "heldout_T_max": max(abs(h["T"][k] - ho["T"][k]) for k in ho["T"])}
    worst = max(worst, max(diffs.values()))
    print(sub, {k: f"{v:.1e}" for k, v in diffs.items()})
print("KNOWN ANSWER", "PASSED" if worst < 1e-9 else f"FAILED (max diff {worst:.2e})")

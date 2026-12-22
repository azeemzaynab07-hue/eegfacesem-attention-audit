import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
RESULTS = os.path.join(os.path.dirname(HERE), "results")


def out_dir(name):
    d = os.path.join(RESULTS, name)
    os.makedirs(d, exist_ok=True)
    return d


def subjects_from_argv(argv):
    from facesem.data import SUBJECTS
    return SUBJECTS if argv in ([], ["all"]) else argv


def save(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)

"""The decoder used throughout: per-pattern normalisation + linear SVM (C = 1).

The normalisation follows the pairwise face-decoding method described in
Shoura et al. (2025, Frontiers in Human Neuroscience): each pattern is z-scored across its own
features (sample SD), divided by its largest absolute value, then mapped to 0-1."""
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score


def normalise(p):
    z = (p - p.mean(axis=1, keepdims=True)) / p.std(axis=1, ddof=1, keepdims=True)
    z = z / np.abs(z).max(axis=1, keepdims=True)
    return (z + 1.0) / 2.0


def svm_scores(Xtr, ytr, Xte):
    """Train a linear SVM on Xtr, return decision values for Xte."""
    A, B = normalise(Xtr), normalise(Xte)
    return SVC(kernel="precomputed", C=1.0).fit(A @ A.T, ytr).decision_function(B @ A.T)


def auc(y, scores):
    return float(roc_auc_score(y, scores))


def auc_heldout_faces(F, y, faces, n_folds=4):
    """Mean AUC over folds split by face identity, so no test face was seen in training."""
    return float(np.mean([auc(y[te], svm_scores(F[tr], y[tr], F[te]))
                          for tr, te in GroupKFold(n_folds).split(F, y, faces)]))

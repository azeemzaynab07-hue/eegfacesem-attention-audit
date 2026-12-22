"""Loading EEGFaceSem epochs and the trial bookkeeping every analysis needs.

Data: Ma, Spape, Davis & Ruotsalo (2026), EEGFaceSem, CC BY 4.0.
Set EEGFACESEM_DATA to the folder holding XX-epo.fif files (default: ./data).
"""
import os
import numpy as np
import mne

mne.set_log_level("ERROR")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("EEGFACESEM_DATA", os.path.join(ROOT, "data"))
SUBJECTS = [f"{i:02d}" for i in range(1, 31)]

# Trigger code of each task = the attribute participants were looking for in that block.
TASKS = {1224: "female", 1223: "male", 1229: "blond", 1230: "darkhaired",
         1227: "smiles", 1228: "nosmile", 1225: "old", 1226: "young"}
# Each task has a partner whose target is the opposite pole: the hidden 2 x 2 (face attribute x attention).
PAIRS = [(1224, 1223, "female_vs_male"), (1229, 1230, "blond_vs_darkhaired"),
         (1227, 1228, "smiles_vs_nosmile"), (1225, 1226, "old_vs_young")]
# Side-back channels used only to estimate each person's display delay from the N170.
TIMING_CHANNELS = ["P7", "PO9", "TP9", "P8", "PO10", "TP10"]


def load(sub):
    """One person's epochs: 32 EEG channels, average reference, microvolts.

    Returns X (trials x channels x time), times (s), channel names, task code, onset sample,
    rel (1 = target), image id, and prev (1 if the previous face in the stream, < 600 ms
    earlier, was a target; 0 if not; -1 if there was no previous face)."""
    e = mne.read_epochs(os.path.join(DATA, f"{sub}-epo.fif"), preload=True)
    e.pick(e.ch_names[:32]).set_eeg_reference("average", projection=False)
    X = e.get_data() * 1e6
    task, t = e.events[:, 2], e.events[:, 0]
    rel = e.metadata["rel"].values.astype(int)
    img = e.metadata["img"].astype(int).values
    order = np.argsort(t)
    prev = np.full(len(t), -1)
    for i in range(1, len(order)):
        if t[order[i]] - t[order[i - 1]] < 600:
            prev[order[i]] = rel[order[i - 1]]
    return X, e.times, e.ch_names, task, t, rel, img, prev


def next_target(t, rel):
    """1 if the NEXT face (< 600 ms later) is a target, 0 if not, -1 if none."""
    order = np.argsort(t)
    nxt = np.full(len(t), -1)
    for k in range(len(order) - 1):
        if t[order[k + 1]] - t[order[k]] < 600:
            nxt[order[k]] = rel[order[k + 1]]
    return nxt


def block_index(t, task, rel):
    """Blocks are runs of trials without a pause longer than 5 s. Returns, per trial,
    which of the 4 blocks of its task it belongs to (0-3, in time order)."""
    order = np.argsort(t)
    b = np.zeros(len(t), int)
    b[order] = np.concatenate([[0], np.cumsum(np.diff(t[order]) > 5000)])
    blk_task = np.zeros(len(t), int)
    k = np.zeros(len(t), int)
    for bb in np.unique(b):
        m = b == bb
        tg = task[m & (rel == 1)]
        blk_task[m] = np.bincount(tg).argmax() if len(tg) else -1
    for tk in np.unique(blk_task):
        bs = sorted(np.unique(b[blk_task == tk]), key=lambda x: t[b == x].min())
        for i, bb in enumerate(bs):
            k[b == bb] = i
    return k


def display_lag(X, times, ch, keep):
    """Per-person timing correction: (N170 peak - 170 ms), clamped to 0-100 ms.
    The N170 peak is the most negative point 150-320 ms in the average of all kept trials
    over the side-back channels. No labels are used."""
    ga = X[keep][:, [ch.index(c) for c in TIMING_CHANNELS if c in ch]].mean(axis=(0, 1))
    m = (times >= 0.15) & (times <= 0.32)
    n170 = float(times[m][ga[m].argmin()])
    return float(np.clip(n170 - 0.17, 0, 0.1)), n170


def window(X, times, lo, hi):
    """Flatten channels x time between lo and hi seconds into one feature vector per trial."""
    w = (times >= lo - 1e-9) & (times <= hi + 1e-9)
    return X[:, :, w].reshape(len(X), -1)

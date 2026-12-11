import json, os, sys
from itertools import product
import numpy as np
from scipy.signal import spectrogram
from scipy.stats import spearmanr
sys.path.insert(0, os.path.expanduser("~/sleepsqa/code")); sys.path.insert(0, os.path.expanduser("~/sleepsqa/ops"))
from build_sqa import ROOT, EVENTS, load, extract
import rules, detect_v2 as new
def merged(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
def agreement(reference, detected, windows):
    hit = sum(any(c < b and d > a for c, d in detected) for a, b in reference); good = sum(any(c < b and d > a for a, b in reference) for c, d in detected)
    recall, precision = hit / max(len(reference), 1), good / max(len(detected), 1)
    count = lambda spans: np.minimum([sum(w <= a < w + 30 for a, b in spans) for w in windows], 3)
    r, c = count(reference), count(detected)
    pairs = [(b - a, min(d - c for c, d in detected if c < b and d > a)) for a, b in reference if any(c < b and d > a for c, d in detected)]
    return {"F1": round(2 * recall * precision / max(recall + precision, 1e-9), 3), "recall": round(recall, 3), "precision": round(precision, 3), "count exact": round(float(np.mean(r == c)), 3), "count within 1": round(float(np.mean(abs(r - c) <= 1)), 3), "duration rho": round(float(spearmanr(*zip(*pairs))[0]), 2) if len(pairs) > 5 else None}
def pooled(parts):
    reference, detected, windows = [], [], []
    for k, (ref, det, win) in enumerate(parts):
        shift = k * 1e6
        reference += [(a + shift, b + shift) for a, b in ref]; detected += [(a + shift, b + shift) for a, b in det]; windows += [w + shift for w in win]
    return agreement(reference, detected, windows)
for name, task in EVENTS.items():
    old_key = "spindles" if task == "spindle" else "k_complexes"
    detector = new.spindles if task == "spindle" else new.k_complexes
    grid = [dict(relative=a, deviation=b, correlation=c) for a, b, c in product((0.1, 0.15, 0.2), (1.0, 1.25, 1.5), (0.5, 0.65))] if task == "spindle" else [dict(amplitude=a, prominence=b) for a, b in product((50, 75), (1.5, 2.0, 3.0))]
    records = []
    for record in load(name):
        ann = list(record["task_meta"]["annotator_events"].values())
        scorers = [[(e["start_sec"], e["end_sec"]) for e in scorer] for scorer in ann]
        seconds = int(record["shape"][0] / record["sampling_rate"])
        slim = {k: v for k, v in record.items() if k not in ("label", "task_meta")}
        signals, rows = extract((name, slim, [ann[0][0]["channel"]], [(start, task, "x") for start in range(0, seconds - 29, 30)]))
        xs = [(row["start_sec"], s.astype(np.float32)[0].astype(np.float64)) for s, row in zip(signals, rows)]
        old = [(row["start_sec"] + t, row["start_sec"] + t + 0.5) for row in rows for t in row["rule"][old_key]]
        records.append((scorers, xs, old))
    union = lambda scorers: merged([span for scorer in scorers for span in scorer])
    detect = lambda xs, params: [(w + a, w + b) for w, x in xs for a, b in detector(x, **params)]
    windows = lambda xs: [w for w, x in xs]
    train, test = records[3:], records[:3]
    best = max(grid, key=lambda p: pooled([(union(s), detect(xs, p), windows(xs)) for s, xs, old in train])["F1"])
    print(f"== {task}: scorer-1 mean duration {np.mean([b - a for s, xs, o in records for a, b in s[0]]):.2f} s, scorer-2 durations {sorted({round(b - a, 1) for s, xs, o in records for a, b in s[1]})[:6]}; chosen on training excerpts {best}", flush=True)
    both = [r for r in records if r[0][1]]
    print("   expert 2 against expert 1 (excerpts scored by both):", pooled([(s[0], s[1], windows(xs)) for s, xs, old in both]))
    for label, part in (("training excerpts", train), ("test excerpts", test)):
        print(f"   {label}: old code vs union   ", pooled([(union(s), old, windows(xs)) for s, xs, old in part]))
        print(f"   {label}: new default vs union", pooled([(union(s), detect(xs, {}), windows(xs)) for s, xs, old in part]))
        print(f"   {label}: new chosen vs union ", pooled([(union(s), detect(xs, best), windows(xs)) for s, xs, old in part]))
        print(f"   {label}: new chosen vs expert 1", pooled([(s[0], detect(xs, best), windows(xs)) for s, xs, old in part]), flush=True)
events = {rec["subject_id"]: rec["task_meta"]["events"] for rec in load("SHHS1_events", 1001)[1:]}
def old_arousals(x):
    freqs, _, power = spectrogram(x, 100, nperseg=200, noverlap=100)
    power = power * freqs[:, None]
    fast = power[(freqs >= 4) & (freqs < 11) | (freqs >= 16) & (freqs <= 35)].sum(0)
    ratio = np.array([fast[t] / (np.median(fast[t - 10:t]) + 1e-12) for t in range(10, len(fast))])
    edges = rules.runs(ratio >= 2.0)
    return (edges[edges[:, 1] - edges[:, 0] >= 3] + 11).astype(float)
def gather(path, signals, keep, limit):
    yes, no, seen = [], [], 0
    for line in open(path):
        if '"arousal"' in line[:120]:
            seen += 1
            if seen % keep:
                continue
            r = json.loads(line); s = np.array(signals[r["index"]], np.float32); x = s[np.ptp(s, 1) > 0].mean(0).astype(np.float64)
            if r["label"] == "No" and len(no) < limit:
                no.append((r["subject_id"], x))
            spans = [(ev["Start"] - r["start_sec"], ev["Duration"]) for ev in events[r["subject_id"]] if "rousal" in ev["EventConcept"] and r["start_sec"] + 10 <= ev["Start"] <= r["start_sec"] + 27]
            if r["label"] == "Yes" and spans and len(yes) < limit:
                yes.append((r["subject_id"], x, spans[0][0], min(spans[0][1], 30 - spans[0][0])))
    return yes, no
def report(detector, yes, no):
    found = [detector(x) for _, x, a, d in yes]; false = np.mean([len(detector(x)) > 0 for _, x in no])
    near = [(f[abs(f[:, 0] - a).argmin()], a, d) for f, (_, x, a, d) in zip(found, yes) if len(f)]
    onset = np.array([abs(f[0] - a) for f, a, d in near]); measured = np.array([f[1] - f[0] for f, a, d in near]); truth = np.array([d for f, a, d in near])
    cat = lambda v: np.digitize(v, (6, 10))
    return {"sensitivity": round(len(near) / len(yes), 3), "specificity": round(1 - false, 3), "balanced": round((len(near) / len(yes) + 1 - false) / 2, 3), "onset within 2 s": round(float(np.mean(onset <= 2)), 3), "duration median": round(float(np.median(measured)), 1), "expert median": round(float(np.median(truth)), 1), "duration rho": round(float(spearmanr(truth, measured)[0]), 2), "duration category": round(float(np.mean(cat(truth) == cat(measured))), 3), "majority category": round(float(np.bincount(cat(truth)).max() / len(truth)), 3)}
yes, no = gather(ROOT + "sqa/train.jsonl", np.load(ROOT + "sqa/train.npy", mmap_mode="r"), 10, 6000)
subjects = sorted({s for s, *_ in yes}); fit = set(subjects[::2])
split = lambda rows, inside: [r for r in rows if (r[0] in fit) == inside]
grid = [dict(threshold=a, release=b) for a, b in product((1.5, 1.75, 2.0, 2.5, 3.0), (1.2, 1.5))]
best = max(grid, key=lambda p: report(lambda x: new.arousals(x, **p), split(yes, True), split(no, True))["balanced"])
print(f"== arousal: training windows yes {len(yes)} no {len(no)} subjects {len(subjects)}; chosen on half of the training subjects {best}", flush=True)
for p in grid:
    print("   grid", p, {k: v for k, v in report(lambda x: new.arousals(x, **p), split(yes, True), split(no, True)).items() if k in ("sensitivity", "specificity", "balanced", "duration rho", "duration category")}, flush=True)
tyes, tno = gather(ROOT + "sqa/test.jsonl", np.load(ROOT + "sqa/test.npy", mmap_mode="r"), 1, 6000)
for label, a, b in (("other half of training subjects", split(yes, False), split(no, False)), ("test subjects", tyes, tno)):
    print(f"   {label}: old code  ", report(old_arousals, a, b))
    print(f"   {label}: new chosen", report(lambda x: new.arousals(x, **best), a, b), flush=True)

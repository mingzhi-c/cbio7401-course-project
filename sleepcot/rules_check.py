import json, os, sys
from multiprocessing import Pool
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, os.path.expanduser("~/sleepsqa/code"))
from build_sqa import ROOT, EVENTS, load, extract
import rules
STAGES = ["Wake", "Non-REM Stage 1", "Non-REM Stage 2", "Non-REM Stage 3", "Rapid Eye Movement"]
COUNTS = {"HMC": [23678, 15543, 50042, 26671, 21253], "SHHS": [244509, 34151, 378297, 113148, 128919]}
ALPHAS = (0.0, 0.8, 1.0, 1.25, 1.5)
def f1(reference, detected):
    hit = sum(any(c < b and d > a for c, d in detected) for a, b in reference); good = sum(any(c < b and d > a for a, b in reference) for c, d in detected)
    recall, precision = hit / max(len(reference), 1), good / max(len(detected), 1)
    return f"F1 {2 * recall * precision / max(recall + precision, 1e-9):.3f} recall {recall:.3f} precision {precision:.3f} n {len(detected)}"
def work(index):
    signal = np.array(SIGNALS[index], np.float32); m = rules.measure(signal)
    x = signal[np.ptp(signal, 1) > 0].astype(np.float64).mean(0)
    return list(m["rhythm"].values()) + list(m["power"].values()) + m["slow_waves"] + [len(m["k_complexes"]), len(m["arousals"])] + [len(rules.spindles(x, alpha=a)) for a in ALPHAS]
if __name__ == "__main__":
    for name, task in EVENTS.items():
        parts = {"training excerpts": [], "test excerpts": []}
        for k, record in enumerate(load(name)):
            ann = list(record["task_meta"]["annotator_events"].values())
            ref = [(e["start_sec"], e["end_sec"]) for scorer in ann for e in scorer]
            seconds = int(record["shape"][0] / record["sampling_rate"])
            signals, rows = extract((name, {key: value for key, value in record.items() if key not in ("label", "task_meta")}, [ann[0][0]["channel"]], [(s, task, "x") for s in range(0, seconds - 29, 30)]))
            parts["test excerpts" if k < 3 else "training excerpts"].append((ref, [(row["start_sec"], s.astype(np.float32)[0].astype(np.float64)) for s, row in zip(signals, rows)]))
        for label, part in parts.items():
            variants = {f"alpha {a}": (lambda x, a=a: rules.spindles(x, alpha=a)) for a in ALPHAS} if task == "spindle" else {"new": rules.k_complexes}
            for variant, detector in variants.items():
                reference = [(a + 1e6 * k, b + 1e6 * k) for k, (ref, xs) in enumerate(part) for a, b in ref]
                detected = [(w + a + 1e6 * k, w + a + (d if task == "spindle" else 1.0) + 1e6 * k) for k, (ref, xs) in enumerate(part) for w, x in xs for a, d in detector(x)]
                print(f"{task} {label} {variant}: {f1(reference, detected)}", flush=True)
    SIGNALS = np.load(ROOT + "sqa/train.npy", mmap_mode="r")
    rows, seen = [], {}
    for line in open(ROOT + "sqa/train.jsonl"):
        if '"sleep_staging"' in line[:120]:
            r = json.loads(line); key = (r["dataset"], STAGES.index(r["label"])); seen[key] = seen.get(key, 0) + 1
            if seen[key] % max(COUNTS[key[0]][key[1]] // 4000, 1) == 0:
                m = r["rule"]; rows.append((r["index"], key[0], key[1], list(m["rhythm"].values()) + [m["amplitude"], m["slow_wave_activity"], len(m["spindles"]), len(m["k_complexes"]), len(m["frequency_shifts"])]))
    with Pool(48) as pool:
        new = np.array(pool.map(work, [r[0] for r in rows], chunksize=200), float)
    data = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows]); old = np.array([r[3] for r in rows], float)
    def tree(name, x):
        model = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(x[data == "SHHS"], y[data == "SHHS"]); hit = model.predict(x[data == "HMC"]) == y[data == "HMC"]
        print(f"tree {name:46s} accuracy {hit.mean():.3f} recall W N1 N2 N3 R {[round(float(hit[y[data == 'HMC'] == s].mean()), 2) for s in range(5)]}", flush=True)
    tree("old rules", old)
    for k, a in enumerate(ALPHAS):
        tree(f"new rules, spindle alpha {a}", np.c_[new[:, :12], new[:, 12 + k]])
        print(f"   share of epochs with a spindle W N1 N2 N3 R: {[round(float(np.mean(new[(data == d) & (y == s), 12 + k] > 0)), 2) for d in ('HMC', 'SHHS') for s in range(5)]}")
    tree("new rules without relative power", np.c_[new[:, :4], new[:, 8:13]])
    tree("new rules without dominant rhythm", new[:, 4:13])
    tree("new rules, slow waves at 75 uV only", np.c_[new[:, :9], new[:, 10:13]])
    for d in ("HMC", "SHHS"):
        n3, n2 = new[(data == d) & (y == 3)], new[(data == d) & (y == 2)]
        print(f"{d} slow waves >=20%: at 75 uV N3 recall {np.mean(n3[:, 8] >= 0.2):.3f} N2 specificity {np.mean(n2[:, 8] < 0.2):.3f}; at 50 uV N3 recall {np.mean(n3[:, 9] >= 0.2):.3f} N2 specificity {np.mean(n2[:, 9] < 0.2):.3f}")
        print(f"{d} K complex present W N1 N2 N3 R: {[round(float(np.mean(new[(data == d) & (y == s), 10] > 0)), 2) for s in range(5)]}; frequency shift present: {[round(float(np.mean(new[(data == d) & (y == s), 11] > 0)), 2) for s in range(5)]}")

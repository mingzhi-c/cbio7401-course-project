import json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, spectrogram
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.expanduser("~/sleepsqa/code"))
from build_sqa import ROOT, EVENTS, load, extract
rate = 100
STAGES = ["Wake", "Non-REM Stage 1", "Non-REM Stage 2", "Non-REM Stage 3", "Rapid Eye Movement"]
SHORT = ["W", "N1", "N2", "N3", "R"]
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 35)}
FILTERS = {"0.3-4 Hz": butter(4, (0.3, 4), "bandpass", fs=rate, output="sos"), "0.5-2 Hz": butter(4, (0.5, 2), "bandpass", fs=rate, output="sos")}
SIGMA = butter(4, (11, 16), "bandpass", fs=rate, output="sos")
COUNTS = {"HMC": [23678, 15543, 50042, 26671, 21253], "SHHS": [244509, 34151, 378297, 113148, 128919]}
def share(x, sos, threshold):
    y = sosfiltfilt(sos, x); down = np.flatnonzero((y[:-1] >= 0) & (y[1:] < 0))
    amplitude = np.array([np.ptp(y[a:b]) for a, b in zip(down[:-1], down[1:])]); duration = np.diff(down) / rate
    return float(duration[(duration >= 0.5) & (duration <= 2) & (amplitude > threshold)].sum() / 30) if len(down) > 1 else 0.0
def rhythms(x):
    freqs, _, power = spectrogram(x, rate, nperseg=2 * rate, noverlap=rate)
    keep = (freqs >= 0.5) & (freqs < 35); f = freqs[keep]; p = power[keep] + 1e-12
    masks = [(f >= low) & (f < high) for low, high in BANDS.values()]
    residual = np.log(p) - np.polyval(np.polyfit(np.log(f), np.log(p.mean(1)), 1), np.log(f))[:, None]
    variants = {"sum f*P (current)": [(p * f[:, None])[m].sum(0) for m in masks], "mean f*P": [(p * f[:, None])[m].mean(0) for m in masks], "mean P": [p[m].mean(0) for m in masks], "sum P": [p[m].sum(0) for m in masks], "above 1/f fit": [residual[m].mean(0) for m in masks]}
    return [np.bincount(np.stack(b).argmax(0), minlength=4) / p.shape[1] for b in variants.values()], list(variants)
def spindle_edges(x, gap):
    envelope = np.convolve(np.abs(hilbert(sosfiltfilt(SIGMA, x))), np.ones(20) / 20, "same")
    edges = np.flatnonzero(np.diff(np.r_[False, envelope > 2.5 * np.median(envelope), False])).reshape(-1, 2) / rate
    out = []
    for a, b in edges:
        if out and a - out[-1][1] <= gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if 0.5 <= b - a <= 3]
def work(index):
    signal = np.array(SIGNALS[index], np.float32); present = signal[np.ptp(signal, 1) > 0].astype(np.float64); mean = present.mean(0)
    slow = [share(mean, sos, t) for sos in FILTERS.values() for t in (75, 50)] + [max(share(c, sos, t) for c in present) for sos in FILTERS.values() for t in (75, 50)]
    spin = [len(spindle_edges(mean, 0)), max(len(spindle_edges(c, 0)) for c in present)]
    return slow, np.stack(rhythms(mean)[0]), spin
SLOW_NAMES = [f"{channel}, {band}, >{t} uV" for channel in ("mean of channels", "best single channel") for band in FILTERS for t in (75, 50)]
if __name__ == "__main__":
    SIGNALS = np.load(ROOT + "sqa/train.npy", mmap_mode="r")
    rows, seen = [], {}
    for line in open(ROOT + "sqa/train.jsonl"):
        if '"sleep_staging"' in line[:120]:
            r = json.loads(line); key = (r["dataset"], STAGES.index(r["label"])); seen[key] = seen.get(key, 0) + 1
            if seen[key] % max(COUNTS[key[0]][key[1]] // 4000, 1) == 0:
                m = r["rule"]; rows.append((r["index"], key[0], key[1], [m["amplitude"], len(m["spindles"]), len(m["k_complexes"]), len(m["frequency_shifts"])]))
    with Pool(48) as pool:
        out = pool.map(work, [r[0] for r in rows], chunksize=200)
    data = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows]); other = np.array([r[3] for r in rows], float)
    slow = np.array([o[0] for o in out]); rhythm = np.stack([o[1] for o in out]); spin = np.array([o[2] for o in out])
    names = rhythms(np.random.default_rng(0).normal(size=3000))[1]
    print("rows", len(rows), {d: np.bincount(y[data == d]).tolist() for d in ("HMC", "SHHS")}, flush=True)
    print("== 1. slow waves: the '>=20% of the epoch' rule against expert N3 vs N2")
    for d in ("HMC", "SHHS"):
        for k, name in enumerate(SLOW_NAMES):
            n3, n2 = slow[(data == d) & (y == 3), k], slow[(data == d) & (y == 2), k]
            print(f"   {d:4s} {name:42s} N3 recall {np.mean(n3 >= 0.2):.3f}  N2 specificity {np.mean(n2 < 0.2):.3f}  AUC {roc_auc_score(np.r_[np.ones(len(n3)), np.zeros(len(n2))], np.r_[n3, n2]):.3f}  median share in N3 {np.median(n3):.2f}")
    print("== 2. dominant rhythm: share of epochs where the band is dominant for >50% of the time, by expert stage (W N1 N2 N3 R)")
    for d in ("HMC", "SHHS"):
        for k, name in enumerate(names):
            alpha, theta, beta = rhythm[:, k, 2], rhythm[:, k, 1], rhythm[:, k, 3]; by = lambda v: [round(float(np.mean(v[(data == d) & (y == s)] > 0.5)), 2) for s in range(5)]
            auc = lambda v, pos, neg: roc_auc_score(np.r_[np.ones(((data == d) & np.isin(y, pos)).sum()), np.zeros(((data == d) & np.isin(y, neg)).sum())], np.r_[v[(data == d) & np.isin(y, pos)], v[(data == d) & np.isin(y, neg)]])
            print(f"   {d:4s} {name:18s} alpha>50% {by(alpha)} theta>50% {by(theta)} beta>50% {by(beta)} | AUC alpha share W vs N1+R {auc(alpha, [0], [1, 4]):.3f}  theta share N1 vs W {auc(theta, [1], [0]):.3f}")
    print("== 3. spindle count in staging epochs: mean of channels vs best single channel, by stage (W N1 N2 N3 R)")
    for d in ("HMC", "SHHS"):
        print(f"   {d} share of epochs with a spindle: mean-of-channels {[round(float(np.mean(spin[(data == d) & (y == s), 0] > 0)), 2) for s in range(5)]} best channel {[round(float(np.mean(spin[(data == d) & (y == s), 1] > 0)), 2) for s in range(5)]}")
    print("== 4. tree model on rule numbers only, trained on SHHS sample, tested on HMC sample (class-balanced)")
    def tree(name, x):
        model = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(x[data == "SHHS"], y[data == "SHHS"]); hit = model.predict(x[data == "HMC"]) == y[data == "HMC"]
        print(f"   {name:60s} accuracy {hit.mean():.3f} recall {[round(float(hit[y[data == 'HMC'] == s].mean()), 2) for s in range(5)]}", flush=True)
    for k, name in enumerate(names):
        tree("rhythm = " + name + ", slow waves = current", np.c_[rhythm[:, k], slow[:, 0], other])
    for k, name in enumerate(SLOW_NAMES):
        tree("rhythm = current, slow waves = " + name, np.c_[rhythm[:, 0], slow[:, k], other])
    tree("all rhythm definitions + all slow-wave definitions", np.c_[rhythm.reshape(len(y), -1), slow, other, spin])
    tree("same without absolute amplitude", np.c_[rhythm.reshape(len(y), -1), slow, other[:, 1:], spin])
    print("== 5. spindle detector: merging fragments closer than a gap (training excerpts, by-event F1 against the union of experts)")
    records = load("DatabaseSpindles")[3:]
    for gap in (0, 0.1, 0.2, 0.3, 0.5):
        hit = good = n_ref = n_det = 0
        for record in records:
            ann = list(record["task_meta"]["annotator_events"].values())
            ref = [(e["start_sec"], e["end_sec"]) for scorer in ann for e in scorer]
            seconds = int(record["shape"][0] / record["sampling_rate"])
            signals, found = extract(("DatabaseSpindles", {k: v for k, v in record.items() if k not in ("label", "task_meta")}, [ann[0][0]["channel"]], [(s, "spindle", "x") for s in range(0, seconds - 29, 30)]))
            det = [(row["start_sec"] + a, row["start_sec"] + b) for s, row in zip(signals, found) for a, b in spindle_edges(s.astype(np.float32)[0].astype(np.float64), gap)]
            hit += sum(any(c < b and e > a for c, e in det) for a, b in ref); good += sum(any(c < b and e > a for a, b in ref) for c, e in det); n_ref += len(ref); n_det += len(det)
        recall, precision = hit / n_ref, good / max(n_det, 1)
        print(f"   gap {gap}: recall {recall:.3f} precision {precision:.3f} F1 {2 * recall * precision / (recall + precision):.3f} detections {n_det}", flush=True)

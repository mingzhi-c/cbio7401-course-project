import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, spectrogram

rate = 100
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 35)}
SLOW = butter(4, (0.3, 4), "bandpass", fs=rate, output="sos")
SIGMA = butter(4, (11, 16), "bandpass", fs=rate, output="sos")
ALPHA = butter(4, (8, 11), "bandpass", fs=rate, output="sos")
TOOLS = {
    "sleep_staging": ("rhythm", "power", "slow_waves", "spindles", "k_complexes", "arousals"),
    "spindle": ("spindles",),
    "k_complex": ("k_complexes",),
    "arousal": ("arousals",),
    "arousal_onset": ("arousals",),
    "arousal_duration": ("arousals",),
    "arousal_count": ("arousals",),
}


def runs(above):
    return np.flatnonzero(np.diff(np.r_[False, above, False])).reshape(-1, 2)


def envelope(x, band):
    return np.convolve(np.abs(hilbert(sosfiltfilt(band, x))), np.ones(20) / 20, "same")


def waves(x):
    y = sosfiltfilt(SLOW, x)
    down = np.flatnonzero((y[:-1] >= 0) & (y[1:] < 0))
    amplitude = np.array([np.ptp(y[a:b]) for a, b in zip(down[:-1], down[1:])])
    duration = np.diff(down) / rate
    keep = (duration >= 0.5) & (duration <= 2)
    return down[:-1][keep] / rate, duration[keep], amplitude[keep], np.median(amplitude) if len(amplitude) else 0.0


def spindles(x, threshold=2.5, alpha=1.25):
    sigma, slower = envelope(x, SIGMA), envelope(x, ALPHA)
    edges = runs(sigma > threshold * np.median(sigma))
    edges = np.array([(a, b) for a, b in edges if 0.5 <= (b - a) / rate <= 3 and sigma[a:b].mean() > alpha * slower[a:b].mean()], float).reshape(-1, 2) / rate
    return np.stack((edges[:, 0], edges[:, 1] - edges[:, 0]), 1)


def k_complexes(x, amplitude=75, prominence=3.0, gap=2.0):
    start, _, height, background = waves(x)
    big = (height > amplitude) & (height > prominence * background)
    alone = np.array([np.sum(abs(start[big] - time) < gap) == 1 for time in start[big]], bool)
    return np.stack((start[big][alone], height[big][alone]), 1)


def arousals(x, threshold=2.0, release=1.5, hop=4):
    freqs, times, power = spectrogram(x, rate, nperseg=rate, noverlap=rate - rate // hop)
    fast = (power * freqs[:, None])[(freqs >= 4) & (freqs < 11) | (freqs >= 16) & (freqs <= 35)].sum(0)
    found, t = [], 10 * hop
    while t < len(fast):
        base = np.median(fast[t - 10 * hop:t]) + 1e-12
        end = t
        while end < len(fast) and fast[t] >= threshold * base and (fast[end:end + hop] >= release * base).any():
            end += 1
        if end - t >= 3 * hop:
            found.append((times[t] - 0.25, (end - t + 1) / hop))
            t = end
        t += 1
    return np.array(found, float).reshape(-1, 2)


def measure(signal):
    channels = signal[np.ptp(signal, 1) > 0].astype(np.float64)
    x = channels.mean(0)
    freqs, _, power = spectrogram(x, rate, nperseg=2 * rate, noverlap=rate)
    masks = [(freqs >= low) & (freqs < high) for low, high in BANDS.values()]
    dominant = np.stack([(power * freqs[:, None])[mask].mean(0) for mask in masks]).argmax(0)
    total = np.array([power[mask].sum() for mask in masks])
    slow = [max(duration[height > limit].sum() for _, duration, height, _ in map(waves, channels)) / x.size * rate for limit in (75, 50)]
    return {
        "rhythm": dict(zip(BANDS, (np.bincount(dominant, minlength=len(BANDS)) / len(dominant)).round(2).tolist())),
        "power": dict(zip(BANDS, (total / total.sum()).round(2).tolist())),
        "slow_waves": np.round(slow, 2).tolist(),
        "spindles": spindles(x).round(1).tolist(),
        "k_complexes": k_complexes(x).round(1).tolist(),
        "arousals": arousals(x).round(1).tolist(),
    }


def events(found, unit):
    return f"{len(found)} at " + ", ".join(f"{time:g} s ({value:g} {unit})" for time, value in found[:8]) if found else "none"


def describe(m, task):
    sentences = {
        "rhythm": "Dominant rhythm by time: " + ", ".join(f"{name} {share:.0%}" for name, share in m["rhythm"].items()) + ".",
        "power": "Relative power: " + ", ".join(f"{name} {share:.0%}" for name, share in m["power"].items()) + ".",
        "slow_waves": f"Slow waves (0.5-2 s): {m['slow_waves'][0]:.0%} of the signal above 75 uV, {m['slow_waves'][1]:.0%} above 50 uV.",
        "spindles": f"Sleep spindles (11-16 Hz, >=0.5 s): {events(m['spindles'], 's')}.",
        "k_complexes": f"K complexes (isolated slow waves >75 uV): {events(m['k_complexes'], 'uV')}.",
        "arousals": f"Abrupt frequency shifts (>=3 s): {events(m['arousals'], 's')}.",
    }
    return " ".join(sentences[tool] for tool in TOOLS[task])

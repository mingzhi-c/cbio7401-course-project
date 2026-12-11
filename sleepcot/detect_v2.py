import numpy as np
from scipy.signal import butter, sosfiltfilt, spectrogram

rate = 100
SIGMA = butter(4, (11, 16), "bandpass", fs=rate, output="sos")
BROAD = butter(4, (1, 30), "bandpass", fs=rate, output="sos")
SLOW = butter(4, (0.3, 4), "bandpass", fs=rate, output="sos")


def runs(above):
    return np.flatnonzero(np.diff(np.r_[False, above, False])).reshape(-1, 2)


def moving(x, n):
    return np.convolve(x, np.ones(n) / n, "same")


def merge(edges, gap):
    out = []
    for a, b in edges:
        if out and a - out[-1][1] <= gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return np.array(out, float).reshape(-1, 2)


def spindles(x, relative=0.2, correlation=0.65, deviation=1.5):
    sigma, broad = sosfiltfilt(SIGMA, x), sosfiltfilt(BROAD, x)
    n = 3 * rate // 10
    power, total = moving(sigma ** 2, n), moving(broad ** 2, n)
    covariance = moving(sigma * broad, n) - moving(sigma, n) * moving(broad, n)
    spread = (power - moving(sigma, n) ** 2) * (total - moving(broad, n) ** 2)
    rms = np.sqrt(power)
    votes = (rms > rms.mean() + deviation * rms.std()).astype(float) + (power / (total + 1e-12) > relative) + (covariance / np.sqrt(spread.clip(1e-12)) > correlation)
    edges = merge(runs(moving(votes, rate // 10) > 2), rate // 2) / rate
    duration = edges[:, 1] - edges[:, 0]
    return edges[(duration >= 0.5) & (duration <= 3)]


def k_complexes(x, amplitude=75, prominence=3.0, gap=2.0):
    y = sosfiltfilt(SLOW, x)
    down = np.flatnonzero((y[:-1] >= 0) & (y[1:] < 0))
    waves = [(a, b, np.ptp(y[a:b]), np.argmin(y[a:b]) < np.argmax(y[a:b])) for a, b in zip(down[:-1], down[1:])]
    if not waves:
        return np.zeros((0, 2))
    background = np.median([wave[2] for wave in waves])
    big = [(a / rate, b / rate) for a, b, ptp, negative_first in waves if 0.5 <= (b - a) / rate <= 2 and ptp > amplitude and ptp > prominence * background and negative_first]
    start = np.array([a for a, b in big])
    alone = [i for i in range(len(big)) if np.sum(abs(start - start[i]) < gap) == 1]
    return np.array(big, float).reshape(-1, 2)[alone]


def arousals(x, threshold=2.0, release=1.5, hop=4):
    freqs, times, power = spectrogram(x, rate, nperseg=rate, noverlap=rate - rate // hop)
    fast = (power * freqs[:, None])[(freqs >= 4) & (freqs < 11) | (freqs >= 16) & (freqs <= 35)].sum(0)
    out, t = [], 10 * hop
    while t < len(fast):
        base = np.median(fast[t - 10 * hop:t]) + 1e-12
        end = t
        while end < len(fast) and (fast[end:end + hop] >= release * base).any() and fast[t] >= threshold * base:
            end += 1
        if end - t >= 3 * hop:
            out.append((times[t] - 0.25, times[end - 1] + 0.25))
            t = end
        t += 1
    return np.array(out, float).reshape(-1, 2)

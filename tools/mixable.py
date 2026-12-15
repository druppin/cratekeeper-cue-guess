"""Experiment (2026-12-15): how many bars of DJ intro / outro does a file have?
    uv run --extra beats --extra dbn python tools/mixable.py list.tsv   # label, path, bpm[, cache key]
intro = bars before the first bar within 3 dB of the track's loud level (90th percentile of bars);
outro = bars after the last such bar. First result, 21 cratesync extended mixes vs their old Spotify
files: outro >= 8 bars in 18/21 extended, 3/21 old. Library tracks titled Extended/Club vs Radio
Edit: 8/15 vs 4/11, so loudness alone is a weak label.
bare<N> in/out = bars at the start / end whose sustained 200 Hz-5 kHz energy (vocals, chords, leads) sits N dB
under the track's full level (90th percentile of bars): a drums-and-bass intro or outro. Rule "bare6 in+out >= 16":
extended 17/21, their old files 4/21, titled Extended/Club 7/15, titled Radio Edit 0/11 (2026-12-15)."""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from cratekeeper_cue_guess import baseline as b

SPEC_N, SPEC_HOP = 2048, 1024
CACHE = Path.home() / ".local/state/cratesync/cue-guess/beat-this-frames"


def bars_of(path: str, bpm: float, key: str):
    total, bass, fps = b.envelopes(path)
    dur = len(total) / fps
    grid = b.beat_grid({"id": key, "path": path, "bpm": bpm, "grid": "beat-this-fit", "cache": CACHE}, dur)
    if isinstance(grid, dict) or grid[0] is None:
        return None
    beats, bar = grid
    starts = beats[(bar or 0)::4]
    idx = (starts * fps).astype(int)
    idx = idx[idx < len(total)]
    ends = np.append(idx[1:], len(total))
    # per bar: mean log energy (dB-ish), mean log bass
    e = np.array([total[s:t].mean() for s, t in zip(idx, ends)]) * 10 / np.log(10)
    lo = np.array([bass[s:t].mean() for s, t in zip(idx, ends)]) * 10 / np.log(10)
    return dict(dur=dur, first_beat=float(beats[0]), e=e, bass=lo, bar_s=4 * float(np.median(np.diff(beats))),
                h=tonal(path, starts[:len(idx)]))


def tonal(path: str, starts_s: np.ndarray) -> np.ndarray:
    """Per bar: dB of sustained (harmonic) energy at 200 Hz-5 kHz, from a median-filter split of the
    spectrogram into sustained and percussive parts (Fitzgerald 2010): vocals, chords, leads; not drums or bass."""
    from scipy.ndimage import median_filter
    sr = sf.info(path).samplerate
    hz = np.fft.rfftfreq(SPEC_N, 1 / sr)
    band = (hz > 200) & (hz < 5000)
    win = np.hanning(SPEC_N).astype(np.float32)
    S = []
    for block in sf.blocks(path, blocksize=SPEC_HOP * 2048, overlap=SPEC_N - SPEC_HOP, dtype="float32", always_2d=True):
        x = block.mean(axis=1)
        if len(x) < SPEC_N:
            break
        S.append(np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, SPEC_N)[::SPEC_HOP] * win, axis=1))[:, band])
    S = np.concatenate(S)
    H = median_filter(S, size=(17, 1))  # steady over ~0.4 s
    P = median_filter(S, size=(1, 17))  # spread over frequency: hits
    h = ((S * (H > P)) ** 2).sum(axis=1)
    idx = np.clip((starts_s * sr / SPEC_HOP).astype(int), 0, len(h))
    ends = np.append(idx[1:], len(h))
    return np.array([10 * np.log10(h[s:t].mean() + 1e-10) if t > s else -100 for s, t in zip(idx, ends)])


def run_of(mask: np.ndarray) -> int:
    """How many leading entries are True."""
    return int(np.argmin(mask)) if not mask.all() else len(mask)


def describe(r: dict) -> dict:
    e, lo = r["e"], r["bass"]
    full = np.percentile(e, 90)
    loud = np.flatnonzero(e >= full - 3)  # bars within 3 dB of the track's loud level
    kick = lo >= np.percentile(lo, 50) - 6  # bass (kick) present
    first, last = int(loud[0]), int(loud[-1])
    n = len(e)
    # leading bars with a kick but not yet full, counted from the first bar with a kick
    k0 = int(np.argmax(kick))
    tail = e[-4:].mean() - full  # how far the last 4 bars sit under full: a fade or a beat outro
    h = r["h"]
    full_h = np.percentile(h, 90)
    out = dict(bars=n, intro=first, kick_intro=first - k0, kick_from=k0, outro=n - 1 - last, tail_db=tail)
    for db in (6, 10, 15):
        bare = h < full_h - db  # little vocal / chords / lead: drums, bass, fx or silence
        out[f"bare{db}"] = (run_of(bare), run_of(bare[::-1]))
    return out


def main():
    for line in open(sys.argv[1]):
        label, path, bpm, *key = line.rstrip("\n").split("\t")
        r = bars_of(path, float(bpm), key[0] if key else "x-" + label.replace(" ", "_").replace("/", "_"))
        if r is None:
            print(f"{label:40} no steady grid")
            continue
        d = describe(r)
        print(f"{label:40} {r['dur']/60:5.2f}m {d['bars']:4d} bars  intro {d['intro']:3d} (kick from {d['kick_from']:2d})"
              f"  outro {d['outro']:3d}  bare in/out " + "  ".join(f"{d[k][0]:3d}/{d[k][1]:3d}" for k in ("bare6", "bare10", "bare15")), flush=True)


main()

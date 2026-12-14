"""Trained ranker: learns which rises in a track you cue as drops, scored on tracks it didn't train on.

    python -m cratekeeper_cue_guess.ranker              # Cratekeeper's newest backup
    python -m cratekeeper_cue_guess.ranker --db copy.sqlite
    python -m cratekeeper_cue_guess.ranker --grid beat-this-fit   # on the fitted Beat This grid (needs the beats and dbn extras)

Reads only: a copy of mixxxdb.sqlite and your audio files. Writes nothing.

1. Candidates: every beat where the 1-bar rise peaks within 2 bars either side (the point
   the baseline's "2 drops" rule sharpens a drop to), plus every 8-bar phrase start.
2. Labels: a candidate is a drop if it's within a beat of one of your cues that has another of
   your cues 8 bars before it (your A, A+8 bars pattern); on tracks without that pattern, any cue.
3. Model: gradient boosting on a few features per candidate (rise sizes, place in the track,
   loudness after vs. before, fit to the track's phrase grid, a big rise 16-32 bars away), and
   from a mel spectrogram and chroma: novelty, timbre change and harmony change across it.
4. Guess: the 2 top-scored candidates 16+ bars apart, each with a cue 8 bars before it; or, where a
   second classifier (LAYOUT_FEATURES) reads the track as one you cue at 4 separate points, the 4 top-scored.
Scored with 5-fold cross-validation, averaged over 5 different splits (one split alone moves
the score by up to 2 points), against the "2 drops" rule on the same tracks. Folds keep each
artist together (else the model is tested on near-copies of what it trained on: remixes, an
artist's production template) and get about the same mix of genres; --folds track splits by
track only, as before 2026-12-13. Also scored per main genre.
"""
import argparse
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from cratekeeper_cue_guess import baseline as b
from cratekeeper import db, host

FOLDS = 5
SPLITS = 5  # cross-validation repeats, each with a different split
FEATURES = ("8-bar rise", "1-bar rise", "rise vs. track's biggest", "place in track", "bars from start",
            "loudness after", "bass after", "loudness before", "on the phrase grid",
            "rise rank in track", "1-bar peak", "big rise 16-32 bars away", "bass before",
            "beats from the grid's phrase start", "1-bar change",
            "novelty over 8 bars", "novelty over 2 bars",
            *(f"timbre {w}: {n}" for w in ("8 bars", "1 bar") for n in ("change", "low", "low-mid", "mid", "high-mid", "high")),
            "brightness after", "harmony change over 8 bars", "harmony change over 1 bar")
SPEC_N, SPEC_HOP, MELS = 2048, 1024, 40  # finer FFT than baseline.envelopes: mel and chroma need the resolution


def banks(sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Mel (40 triangles, 30 Hz-16 kHz) and chroma (12 pitch classes, 60 Hz-4 kHz) filters over FFT bins."""
    hz = np.fft.rfftfreq(SPEC_N, 1 / sr)
    mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    edges = 700 * (10 ** (np.linspace(mel(30), mel(min(16000, sr / 2)), MELS + 2) / 2595) - 1)
    fbm = np.array([np.clip(np.minimum((hz - lo) / (c - lo), (hi - hz) / (hi - c)), 0, None)
                    for lo, c, hi in zip(edges, edges[1:], edges[2:])])
    fbc = np.zeros((12, len(hz)))
    ok = (hz > 60) & (hz < 4000)
    fbc[np.round(12 * np.log2(hz[ok] / 440) + 69).astype(int) % 12, np.flatnonzero(ok)] = 1
    return fbm, fbc


def spectra(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Per SPEC_HOP frame: log mel energies, and chroma as shares of the frame's pitched energy.

    shortcut: decodes the file a second time after baseline.envelopes; merge the two passes if analysis time matters.
    """
    sr = sf.info(path).samplerate
    fbm, fbc = banks(sr)
    win = np.hanning(SPEC_N).astype(np.float32)
    mel, chroma = [], []
    for block in sf.blocks(path, blocksize=SPEC_HOP * 2048, overlap=SPEC_N - SPEC_HOP, dtype="float32", always_2d=True):
        x = block.mean(axis=1)
        if len(x) < SPEC_N:
            break
        p = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, SPEC_N)[::SPEC_HOP] * win, axis=1)) ** 2
        mel.append(p @ fbm.T)
        chroma.append(p @ fbc.T)
    mel, chroma = np.concatenate(mel), np.concatenate(chroma)
    return np.log(mel + b.EPS), chroma / (chroma.sum(axis=1, keepdims=True) + b.EPS)


def per_beat(frames: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Mean of SPEC_HOP frames over each beat; `beats` is in baseline.HOP frames."""
    edges = np.r_[beats, beats[-1] + np.median(np.diff(beats))] * b.HOP / SPEC_HOP
    edges = np.clip(np.round(edges).astype(int), 0, len(frames))
    c = np.concatenate([np.zeros((1, frames.shape[1])), np.cumsum(frames, axis=0)])
    return (c[edges[1:]] - c[edges[:-1]]) / np.maximum(edges[1:] - edges[:-1], 1)[:, None]


def unit_mel(mel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each band z-scored against its own track, and each beat's row of that scaled to length 1."""
    Z = (mel - mel.mean(axis=0)) / (mel.std(axis=0) + 1e-6)
    return Z, Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)


def novelty(U: np.ndarray, i: int, w: int) -> float:
    """Foote: similar within each side of beat i, unlike across (w beats a side, fewer at the track's edges)."""
    A, B = U[max(i - w, 0):i], U[i:i + w]
    return float((A @ A.T).mean() + (B @ B.T).mean() - 2 * (A @ B.T).mean()) if len(A) and len(B) else 0.0


def beat_novelty(U: np.ndarray, w: int) -> np.ndarray:
    """novelty() at every beat with a full window either side; 0 where it runs past the track's edge."""
    n = len(U)
    return np.array([novelty(U, i, w) if w <= i <= n - w else 0.0 for i in range(n)])


def phrase_phase(ch: np.ndarray, short: np.ndarray, mel: np.ndarray, bar: int | None) -> int:
    """The beat (mod 8 bars) phrases start on: where 1-bar change, the rise, and novelty over 2 and 8 bars
    are highest on average, each z-scored across the 32 phases and added up; on a bar start if bar is known.
    Your cues on the picked phase: 73%, vs 66% from the 1-bar change alone; ranker +2.5 points within a beat
    (95% range +1.4 to +3.6; 972 tracks on beat-this-fit, 2026-12-14). Weighting them by a trained model wasn't better."""
    _, U = unit_mel(mel)
    n = len(U)
    rise_up = np.maximum(np.nan_to_num(short, posinf=0, neginf=0), 0)
    M = np.array([[v[p::b.PHRASE].mean() for p in range(min(b.PHRASE, n))]
                  for v in (ch, beat_novelty(U, b.PHRASE), beat_novelty(U, 8), rise_up)]).T
    total = ((M - M.mean(axis=0)) / (M.std(axis=0) + 1e-9)).sum(axis=1)
    return max((p for p in range(len(total)) if bar is None or p % 4 == bar), key=lambda p: total[p], default=0)


def spectral(mel: np.ndarray, chroma: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Per candidate: novelty, timbre change and harmony change across it (each +0.5-1.2 points, 2026-11-14)."""
    Z, U = unit_mel(mel)
    span = lambda A, a, c: A[max(a, 0):min(c, len(A))].mean(axis=0) if min(c, len(A)) > max(a, 0) else np.zeros(A.shape[1])  # noqa: E731
    cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))  # noqa: E731

    rows = []
    for i in idx:
        row = [novelty(U, i, b.PHRASE), novelty(U, i, 8)]
        for w in (b.PHRASE, 4):
            d = span(Z, i, i + w) - span(Z, i - w, i)
            row += [np.linalg.norm(d)] + [d[k:k + 8].mean() for k in range(0, MELS, 8)]
        row.append(span(Z, i, i + b.PHRASE)[24:].mean())
        row += [1 - cos(span(chroma, i - w, i), span(chroma, i, i + w)) for w in (b.PHRASE, 4)]
        rows.append(row)
    return np.array(rows).reshape(len(idx), -1)


def analysis(total, bass, fps: float, bpm: float, mel: np.ndarray, chroma: np.ndarray, grid=(None, None)) -> dict:
    """Everything per beat that features() reads: the beat grid, rises, change, 1-bar peaks, the
    phrase phase (phrase_phase) and the mel spectrum and chroma averaged over each beat.
    grid: (beat times, bar) from baseline.beat_grid; (None, None) is Mixxx's BPM."""
    times, bar = grid
    if times is None:
        period = fps * 60 / bpm
        beats = b.beat_frames(bass, period)
    else:
        beats = np.unique(np.round(np.asarray(times) * fps).astype(int).clip(0, len(total) - 1))
        period = float(np.median(np.diff(beats)))
    width = int(round(period * b.PHRASE))
    long = b.rise(total, bass, beats, width)
    short = b.rise(total, bass, beats, int(round(period * 4)))
    ch = np.nan_to_num(b.change(total, bass, beats, int(round(period * 4))))
    ok = np.flatnonzero(np.isfinite(long) & np.isfinite(short))
    mel = per_beat(mel, beats)
    return {"beats": beats, "fps": fps, "width": width, "long": long, "short": short, "ch": ch, "ok": ok,
            "peaks": [i for i in ok if b.sharpen(short, i) == i], "total": total, "bass": bass,
            "phase": phrase_phase(ch, short, mel, bar), "mel": mel, "chroma": per_beat(chroma, beats),
            "nov8": beat_novelty(unit_mel(mel)[1], b.PHRASE)}


def features(A: dict, idx: np.ndarray) -> np.ndarray:
    """One row of FEATURES per beat index; NaN where a window runs past the track's edge."""
    beats, width, long, short, ch, phase, total, bass = (A[k] for k in ("beats", "width", "long", "short", "ch", "phase", "total", "bass"))
    fin = long[idx][np.isfinite(long[idx])]  # the biggest among these beats, as the drop ranker was trained
    top = fin.max() if len(fin) else 1.0
    after = lambda v: b.window_mean(v, beats[idx], beats[idx] + width) - np.median(v)  # noqa: E731
    before = lambda v: b.window_mean(v, beats[idx] - width, beats[idx]) - np.median(v)  # noqa: E731
    off = (idx - phase) % b.PHRASE
    away = [idx + k for k in (-128, -96, -64, 64, 96, 128)]  # 16, 24, 32 bars: where the other drop tends to be
    partner = np.max([np.where((j >= 0) & (j < len(long)), np.nan_to_num(long[j.clip(0, len(long) - 1)], neginf=-5), 0)
                      for j in away], axis=0)
    lo, sh = np.where(np.isfinite(long[idx]), long[idx], np.nan), np.where(np.isfinite(short[idx]), short[idx], np.nan)
    rank = np.argsort(np.argsort(-np.nan_to_num(lo, nan=-np.inf))) / max(len(idx), 1)
    return np.column_stack([lo, sh, lo / max(top, b.EPS), idx / len(beats), idx / 4 / 100, after(total), after(bass),
                            before(total), 1 - np.minimum(off, b.PHRASE - off) / 16, rank, np.isin(idx, A["peaks"]),
                            partner, before(bass), np.minimum(idx % b.PHRASE, b.PHRASE - idx % b.PHRASE), ch[idx],
                            spectral(A["mel"], A["chroma"], idx)])


def candidates(total, bass, fps: float, bpm: float, mel: np.ndarray, chroma: np.ndarray, grid=(None, None)):
    """Beat frames, drop candidate beat indices, and one feature row per candidate.

    Candidates: the peaks of the 1-bar rise, plus every 8-bar phrase start.
    """
    return drop_candidates(analysis(total, bass, fps, bpm, mel, chroma, grid))


def drop_candidates(A: dict):
    idx = np.array(sorted(set(A["peaks"]) | {i for i in A["ok"] if i % b.PHRASE == A["phase"]}), dtype=int)
    if not len(idx):
        return A["beats"], idx, np.zeros((0, len(FEATURES)))
    X = features(A, idx)
    ok = np.isfinite(X).all(axis=1)  # windows past the track's end
    return A["beats"], idx[ok], X[ok]


def drop_cues(cues, beat: float) -> list[float]:
    """Your cues with another cue 8 bars before them; all cues if none do."""
    found = [c for c in cues if any(abs(c - 32 * beat - o) <= beat for o in cues)]
    return found or list(cues)


def prepare(track: dict) -> dict:
    """Features, labels and the rule's guesses for one track, or {"skip": reason}. Runs in a worker."""
    loaded = b.load(track)
    if isinstance(loaded, dict):
        return loaded
    total, bass, fps = loaded
    grid = b.beat_grid(track, len(total) / fps)
    if isinstance(grid, dict):
        return grid
    try:
        mel, chroma = spectra(track["path"])
    except Exception as e:
        return {"skip": f"can't decode ({Path(track['path']).suffix or 'no extension'})", "error": str(e)}
    A = analysis(total, bass, fps, track["bpm"], mel, chroma, grid)
    beats, idx, X = drop_candidates(A)
    beat = 60 / track["bpm"]
    times = beats[idx] / fps
    labels = drop_cues(track["cues"], beat)
    y = np.array([any(abs(t - c) <= beat for c in labels) for t in times], dtype=float)
    rule = b.guess(total, bass, fps, track["bpm"], *grid)["2 drops"]
    return {"X": X, "y": y, "idx": idx, "beats": beats / fps, "cues": track["cues"], "beat": beat,
            "lay": layout_beats(A), "genre": track.get("genre"), "rule": rule, "reachable": sum(any(abs(t - c) <= beat for t in times) for c in labels), "drops": len(labels)}


def fit(X: np.ndarray, y: np.ndarray):
    """Gradient boosting: a few hundred small trees. Beat logistic regression by 5 points on the library (44% vs 49%)."""
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X, y)


def score(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def top_drops(n: int, idx: np.ndarray, s: np.ndarray, k: int) -> tuple[list[int], np.ndarray]:
    """The k best-scored candidates 16+ bars apart (beat indices), and every beat's score (-inf off the candidates)."""
    r = np.full(n, -np.inf)
    r[idx] = s
    return ([d for d in b.drops(r, k) if np.isfinite(r[d])] if len(idx) else []), r


def pick(t: dict, s: np.ndarray, four: bool = False) -> list[float]:
    """The 2 best-scored candidates 16+ bars apart, each with a cue 8 bars before it, in seconds;
    four: the 4 best instead, no build cues (your layout on 21% of tracks, mostly DnB: see LAYOUT)."""
    found, _ = top_drops(len(t["beats"]), t["idx"], s, 4 if four else 2)
    return sorted(float(t["beats"][i]) for i in found + ([] if four else [max(d - b.PHRASE, 0) for d in found]))


# Your cue layouts (972 tracks, 2026-12-14): build, drop / build, drop on 63%; 4 separate cues 8+ bars apart
# on 21% (53% of DnB, 3% of house). A classifier on these per-track features picks 4 drops or the template:
# +2.0 points within a beat (95% range +1.3 to +2.8), DnB 55% -> 63%. A genre rule alone: +0.4 (noise).
LAYOUT_FEATURES = ("track length (bars)", "BPM", "DnB tag",
                   *(f"drop {k}: {n}" for k in range(1, 5) for n in ("score", "place in track", "8-bar rise 8 bars before",
                                                                     "novelty 8 bars before", "1-bar change 8 bars before",
                                                                     "1-bar rise 8 bars before")),
                   "closest top drops apart (phrases)", "candidates scored over 0.5")


def layout_beats(A: dict) -> np.ndarray:
    """Per beat, what layout_row reads 8 bars before each top drop."""
    return np.column_stack([A["long"], A["nov8"], A["ch"], A["short"]])


def layout_row(t: dict, s: np.ndarray) -> np.ndarray:
    """One row of LAYOUT_FEATURES for a prepared track (t: beats, idx, beat, genre, lay) and its candidates' scores."""
    lay = t["lay"]
    n = len(lay)
    top, r = top_drops(n, t["idx"], s, 4)
    f = [n / 4, 60 / t["beat"], float("dnb" in (t.get("genre") or "").lower())]
    for d in top + [None] * (4 - len(top)):
        if d is None:
            f += [np.nan] * 6
            continue
        pre = max(d - b.PHRASE, 0)
        f += [r[d], d / n, np.nan_to_num(lay[pre, 0], neginf=-5), lay[pre, 1], lay[pre, 2], np.nan_to_num(lay[pre, 3], neginf=-5)]
    apart = [abs(x - y) / b.PHRASE for i, x in enumerate(top) for y in top[i + 1:]]
    return np.array(f + [min(apart) if apart else np.nan, float(np.sum(r > 0.5))])


def layout_rows(tracks: list[dict], folds: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows to learn the layout from: each track's LAYOUT_FEATURES under a ranker that didn't train on it, whether
    4 drops hit more of your cues than the template, and by how much (the sample weight)."""
    tracks = [t for t in tracks if len(t["y"])]
    F, y, w = [np.zeros((0, len(LAYOUT_FEATURES)))], [np.zeros(0)], [np.zeros(0)]
    if len(tracks) < folds:
        return F[0], y[0], w[0]
    fold = np.random.default_rng(seed).permutation(len(tracks)) % folds
    for k in range(folds):
        model = fit(np.vstack([t["X"] for t, f in zip(tracks, fold) if f != k]),
                    np.concatenate([t["y"] for t, f in zip(tracks, fold) if f != k]))
        for t in (t for t, f in zip(tracks, fold) if f == k):
            s = score(model, t["X"])
            hit, hit4 = (b.matched(pick(t, s, four), t["cues"], t["beat"]) for four in (False, True))
            F.append(layout_row(t, s)[None])
            y.append([float(hit4 > hit)])
            w.append([abs(hit4 - hit) + 1e-3])
    return np.vstack(F), np.concatenate(y), np.concatenate(w)


def fit_layout(F: np.ndarray, y: np.ndarray, w: np.ndarray):
    """The layout classifier, or None when there's nothing to learn (always the template)."""
    if not 0 < y.sum() < len(y):
        return None
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=7, random_state=0).fit(F, y, sample_weight=w)


def four_drops(model, t: dict, s: np.ndarray) -> bool:
    return model is not None and len(t["idx"]) > 0 and model.predict_proba(layout_row(t, s)[None])[0, 1] > 0.5


def artist_key(artist: str | None) -> str:
    """The main artist, so "A feat. B" and "A & C" fold together.
    shortcut: a remix credited to its remixer folds apart from the original; match titles too if that matters."""
    return re.split(r"\s*(?:,|&|\bfeat\b\.?|\bft\b\.?|\bvs\b\.?|\bx\b)\s*", (artist or "").lower().strip())[0]


def main_genre(genre: str | None) -> str:
    return re.split(r"[,;/]", (genre or "").lower())[0].strip() or "(none)"


def folds(tracks: list[dict], seed: int, by: str = "artist") -> np.ndarray:
    """Fold number per track. by artist: each artist in one fold, each fold with about the same mix of main
    genres (genres with under 2 tracks per fold count as one, "other"). by track: a plain shuffle."""
    if by == "track":
        return np.random.default_rng(seed).permutation(len(tracks)) % FOLDS
    genres = [main_genre(t.get("genre")) for t in tracks]
    n = Counter(genres)
    strata = [g if n[g] >= 2 * FOLDS else "other" for g in genres]
    groups = [artist_key(t.get("artist")) or f"#{i}" for i, t in enumerate(tracks)]  # no artist: a group of its own
    out = np.zeros(len(tracks), dtype=int)
    for k, (_, test) in enumerate(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(tracks, strata, groups)):
        out[test] = k
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", help="a copy of mixxxdb.sqlite (default: Cratekeeper's newest backup)")
    ap.add_argument("--limit", type=int, help="only the first N marked tracks, for a quick run")
    ap.add_argument("-j", "--jobs", type=int, help="worker processes (default: one per CPU)")
    ap.add_argument("--grid", choices=b.GRIDS, default="mixxx", help="beat grid, as in the baseline (default: Mixxx's BPM)")
    ap.add_argument("--folds", choices=("artist", "track"), default="artist",
                    help="artist (default): each artist in one fold, genres spread evenly; track: a plain shuffle")
    args = ap.parse_args(argv)
    cfg = host.load_config()
    path = Path(args.db).expanduser() if args.db else b.newest_backup(cfg)
    if path.resolve() == cfg.mixxx_db.resolve():
        sys.exit("That's Mixxx's live database; pass a copy (Cratekeeper's backups are copies)")
    setup = b.grid_setup(args.grid, args.jobs)
    con = db.connect(path)
    try:
        tracks = [{**t, **setup} for t in b.marked_tracks(con)[: args.limit]]
    finally:
        con.close()
    print(f"Database: {path}\n{len(tracks)} marked tracks, {args.grid} beat grid")
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(prepare, tracks, chunksize=4))
    skips = Counter(r["skip"] for r in results if "skip" in r)
    done = [{**r, "artist": t["artist"], "genre": t["genre"]} for t, r in zip(tracks, results) if "skip" not in r]
    print(f"Analyzed {len(done)}, skipped {sum(skips.values())}" + "".join(f"\n  {n} {why}" for why, n in skips.most_common()))
    if len(done) < FOLDS:
        print(f"Need at least {FOLDS} analyzed tracks to cross-validate")
        return 1

    names = ("ranker + layout choice", "ranker, always 2 drops", "2 drops rule")
    hits = np.zeros((len(done), len(names), 2))  # per track: cues hit within a beat, within a bar
    fours = 0
    for seed in range(SPLITS):
        fold = folds(done, seed, args.folds)
        for k in range(FOLDS):
            train = [t for t, f in zip(done, fold) if f != k and len(t["y"])]
            model = fit(np.vstack([t["X"] for t in train]), np.concatenate([t["y"] for t in train]))
            layout = fit_layout(*layout_rows(train, seed=seed))
            for i in np.flatnonzero(fold == k):
                t = done[i]
                s = score(model, t["X"]) if len(t["y"]) else None
                four = s is not None and four_drops(layout, t, s)
                fours += four
                guesses = (pick(t, s, four) if s is not None else [], pick(t, s) if s is not None else [], t["rule"])
                for j, g in enumerate(guesses):
                    hits[i, j] += [b.matched(g, t["cues"], t["beat"]) / SPLITS, b.matched(g, t["cues"], 4 * t["beat"]) / SPLITS]

    cues = sum(len(t["cues"]) for t in done)
    drops = sum(t["drops"] for t in done)
    print(f"\nYour {cues} hot cues; {drops} of them count as drops (a cue 8 bars before them)")
    print(f"  drops within a beat of a candidate (the most any ranker can find): {b.pct(sum(t['reachable'] for t in done), drops)}")
    print(f"\n{f'Guesses ({FOLDS}-fold x{SPLITS}, by {args.folds})':<30}{'cues hit within 1 beat':>24}{'within 1 bar':>14}")
    for j, name in enumerate(names):
        print(f"{name:<30}{b.pct(hits[:, j, 0].sum(), cues):>24}{b.pct(hits[:, j, 1].sum(), cues):>14}")
    print(f"  the layout choice guessed 4 drops on {b.pct(fours, len(done) * SPLITS)} of tracks")
    gain = hits[:, 0, 0] - hits[:, 1, 0]
    n_cues = np.array([len(t["cues"]) for t in done])
    rng = np.random.default_rng(0)
    boot = [gain[s].sum() / n_cues[s].sum() * 100 for s in (rng.integers(0, len(done), len(done)) for _ in range(2000))]
    print(f"  layout choice vs always 2 drops: {gain.sum() / cues * 100:+.1f} points within a beat "
          f"(95% range {np.percentile(boot, 2.5):+.1f} to {np.percentile(boot, 97.5):+.1f}, bootstrap over tracks)")
    genres = np.array([main_genre(t["genre"]) for t in done])
    print(f"\n{'Main genre (10+ tracks)':<30}{'tracks':>7}{'layout':>9}{'2 drops':>9}{'rule':>7}   (cues hit within 1 beat)")
    for g, n in Counter(genres).most_common():
        if n < 10:
            break
        c = sum(len(t["cues"]) for t, x in zip(done, genres) if x == g)
        print(f"{g[:30]:<30}{n:>7}" + "".join(f"{b.pct(hits[genres == g, j, 0].sum(), c):>{w}}" for j, w in ((0, 9), (1, 9), (2, 7))))
    return 0


if __name__ == "__main__":
    sys.exit(main())

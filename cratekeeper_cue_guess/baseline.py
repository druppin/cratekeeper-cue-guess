"""Baseline check: how close does a plain rule, with no training, get to the hot cues you set?

    python -m cratekeeper_cue_guess.baseline              # Cratekeeper's newest backup
    python -m cratekeeper_cue_guess.baseline --db copy.sqlite -v
    python -m cratekeeper_cue_guess.baseline --grid beat-this   # beats from Beat This (needs the `beats` extra)
    python -m cratekeeper_cue_guess.baseline --grid beat-this-dbn   # cleaned up by madmom's DBN (needs the `dbn` extra)
    python -m cratekeeper_cue_guess.baseline --grid beat-this-fit   # a straight grid fitted to those, with bars (best)
    python -m cratekeeper_cue_guess.baseline --db copy.sqlite --remap /home/me/Music=/mnt/music   # on another machine

Reads only: a copy of mixxxdb.sqlite and your audio files. Writes only its own results file,
one line per analyzed track (state folder, baseline-<grid>.jsonl), so a stopped run resumes where it
left off. A track whose path, BPM or cues changed is analyzed again; delete the file to redo everything.

For each marked track (4+ hot cues) with a BPM in Mixxx:
1. Beat grid: Mixxx's BPM, with the phase found from the kick drum's onsets;
   or with --grid beat-this, every beat as the Beat This model hears it (follows tempo changes);
   --grid beat-this-dbn keeps only beats that form a steady pulse (drops stray hits in fills and breakdowns);
   --grid beat-this-fit fits one straight grid to those, at Mixxx's tempo if they run at half or double it,
   so half-time sections can't shift the beat count, and starts phrases only on bar starts.
   The model's raw output is kept per track (state folder, beat-this-frames/), so it runs once per track.
2. Phrase grid: every 8 bars (32 beats), at the offset where the track changes most
   (with beat-this-fit, only offsets on a bar start).
3. Change at a point: how much the loudness and the bass differ, 8 bars before vs. after.
4. Rules: "top 4" (the 4 biggest changes), "start + top 3" (first beat, then the 3 biggest),
   and "2 drops" (the 2 biggest rises in loudness and bass, each with a cue 8 bars before it:
   the pattern in the first run, 2026-11-13, where 17 of 19 tracks had cues A, A+8 bars, B, B+8 bars).
   Drops are found with 8-bar windows, moved to where a 1-bar window peaks (within 2 bars),
   and never in the first 16 bars. On all 433 tracks: 42% of cues within a beat, up from 14%.
It then counts how many of your cues a guess lands near, and how many of your cues sit
on the beat grid and on the phrase grid at all (if those are low, a better picker can't help).
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from cratekeeper import db, host

MARKED = 4  # a track counts as marked (cued by you) at 4 or more hot cues


def uncued_genre(genre: str | None) -> bool:
    """Blues and swing: music you don't cue, so never guessed nor learned from. New jack swing is R&B."""
    g = (genre or "").lower()
    return "blues" in g or ("swing" in g and "new jack" not in g)
HOP = 512  # samples per analysis frame
PHRASE = 32  # beats: 8 bars of 4/4
BASS_HZ = 150
EPS = 1e-10
RULES = ("top 4", "start + top 3", "2 drops")
INTRO = 2 * PHRASE  # beats: no drop in the first 16 bars (the first run's earliest drop was ~20 bars in)
# BPM: Beat This at twice Mixxx's tempo in this range is DnB that Mixxx read at half, tagged or not: keep Beat This's
# tempo. All 5 spot-checked (IYRE, Zero T, Hoax, K Motionz, Machinedrum) needed doubling (2026-12-14).
DNB_HEARD = (160, 185)
DNB_HALF, DNB_TWO_THIRDS = (80, 95), (105, 125)  # BPM ranges where Mixxx misreads DnB: 67 tracks at 86-88, 17 at 107-117 (2026-11-18)
GRIDS = ("mixxx", "beat-this", "beat-this-dbn", "beat-this-fit")
# seconds: the fitted grid runs this much early against grids you've set (locked or from djay): median gap
# 13 ms -> 8 ms on 821 tracks (2026-12-14). Aligning each track to its onsets instead was worse (16 ms).
LAG = 0.010  # still right after whole_bpm: signed median -0.8 ms on 840 tracks (2026-12-14)
# share of Beat This's beats within 0.1 beat of the fitted grid, under which it isn't written: 4.4% of your
# tracks; 62% of those are 40+ ms off your grid, against 9% overall (840 tracks, 2026-12-14)
STEADY = 0.7
ON_BEAT = 0.1  # of a beat: how close a cue must be to count as on the grid (~45 ms at 130 BPM)


def marked_tracks(con) -> list[dict]:
    """Marked tracks with their path, BPM and hot cue times in seconds. Tracks with unapproved
    guessed cues don't count: learning from them would teach the model its own guesses. Nor do
    tracks with any cue imported from djay: those aren't your cues. Nor tracks in a review crate ("Cues: ...",
    "Cue timing: ..."): under review, kept as examples, or held out to test the guesser on."""
    from cratekeeper_cue_guess import DJAY_LABEL, GUESS_LABEL, in_review
    guessed = {t for (t,) in con.execute("SELECT DISTINCT track_id FROM cues WHERE hotcue >= 0 AND label IN (?, ?)",
                                         (GUESS_LABEL, DJAY_LABEL))} | in_review(con)
    out = []
    for tid, n in db.hot_cue_counts(con).items():
        if n < MARKED or tid in guessed:
            continue
        rate, channels = db.audio_format(con, tid)
        bpm, genre, artist = con.execute("SELECT bpm, genre, artist FROM library WHERE id = ?", (tid,)).fetchone()
        if uncued_genre(genre):
            continue
        bpm = true_bpm(bpm, genre)
        # Cue positions count samples across all channels (Mixxx 2.5.6).
        cues = sorted(pos / (rate * channels) for _, pos in db.hot_cues(con, tid)) if rate and channels else []
        out.append({"id": tid, "path": db.track_path(con, tid), "bpm": bpm, "cues": cues, "artist": artist, "genre": genre})
    return out


def envelopes(path: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Per frame: log energy, log bass energy; and frames per second."""
    info = sf.info(path)
    total, bass = [], []
    for block in sf.blocks(path, blocksize=HOP * 4096, dtype="float32", always_2d=True):
        x = block.mean(axis=1)
        frames = x[: len(x) // HOP * HOP].reshape(-1, HOP)
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        cut = int(BASS_HZ * HOP / info.samplerate) + 1
        total.append(power.sum(axis=1))
        bass.append(power[:, 1:cut].sum(axis=1))
    return np.log(np.concatenate(total) + EPS), np.log(np.concatenate(bass) + EPS), info.samplerate / HOP


def true_bpm(bpm: float, genre: str | None) -> float:
    """Mixxx's BPM, or for a DnB track (genre tag has "dnb") that Mixxx read at 1/2 or 2/3 tempo, the real one."""
    if "dnb" not in (genre or "").lower():
        return bpm
    if DNB_HALF[0] <= bpm < DNB_HALF[1]:
        return bpm * 2
    return bpm * 1.5 if DNB_TWO_THIRDS[0] <= bpm < DNB_TWO_THIRDS[1] else bpm


_model, _post = None, {}


def neural_frames(track: dict, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Beat This (CPJKU, final0 checkpoint): beat and downbeat logits, 50 per second. The slow part.
    Kept in cache as <track id>-<file bytes>.npz: the same file on another machine has the same name,
    so a cache made on a fast machine can be copied to this one. Loads the model once per process;
    the first call downloads it (~80 MB) to torch's cache."""
    global _model
    saved = cache / f"{track['id']}-{Path(track['path']).stat().st_size}.npz" if cache else None
    if saved and saved.is_file():
        with np.load(saved) as z:
            return z["beat"].astype(np.float32), z["downbeat"].astype(np.float32)
    if _model is None:
        import torch
        from beat_this.inference import Audio2Frames
        torch.set_num_threads(track.get("threads", 1))  # this worker's share of the CPUs
        _model = Audio2Frames("final0", device="cpu")
    x, sr = sf.read(track["path"], dtype="float32", always_2d=True)
    beat, down = (v.float().cpu().numpy() for v in _model(x.mean(axis=1), sr))
    if saved:
        saved.parent.mkdir(parents=True, exist_ok=True)
        tmp = saved.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, beat=beat.astype(np.float16), downbeat=down.astype(np.float16))
        tmp.replace(saved)  # whole file or nothing
    return beat, down


def frames_to_beats(beat: np.ndarray, down: np.ndarray, how: str = "minimal") -> tuple[np.ndarray, np.ndarray]:
    """Beat and downbeat times in seconds. minimal: every likely peak. dbn: madmom's DBN as Beat This
    sets it up (55-215 BPM, 3 or 4 beats a bar), which keeps only beats that form a steady pulse."""
    import torch
    from beat_this.model.postprocessor import Postprocessor
    if how not in _post:
        _post[how] = Postprocessor(how)
    beats, downbeats = _post[how](torch.from_numpy(beat), torch.from_numpy(down))
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def whole_bpm(fit: float, mixxx: float) -> float | None:
    """The whole BPM a fitted tempo stands for: Mixxx's (or its x2, x1.5, x1/2) when whole and within 1%,
    else the nearest whole one within 0.15; None when neither (e.g. 87.5)."""
    for k in (1, 2, 1.5, 0.5):
        c = mixxx * k
        if abs(c - round(c)) < 0.05 and abs(c / fit - 1) < 0.01:
            return float(round(c))
    return float(round(fit)) if abs(fit - round(fit)) < 0.15 else None


def _straight(beats: np.ndarray, p: float) -> tuple[float, float, float]:
    """(share of beats on it, period, phase) of the straight grid fitted from a starting period p."""
    t0 = np.angle(np.exp(2j * np.pi * beats / p).mean()) / (2 * np.pi) * p  # phase from every beat, not the first
    for _ in range(3):
        n = np.round((beats - t0) / p)
        ok = np.abs(beats - (t0 + n * p)) < 0.15 * p
        p, t0 = np.polyfit(n[ok], beats[ok], 1)
    return float(np.mean(np.abs(beats - (t0 + np.round((beats - t0) / p) * p)) < 0.1 * p)), float(p), float(t0)


def fit_grid(beats: np.ndarray, downbeats: np.ndarray, bpm: float, duration: float) -> tuple[np.ndarray | None, int | None]:
    """A straight grid (beat times, seconds) fitted to the beats that sit on it, so half-time sections and
    stray beats don't shift the beat count; at Mixxx's tempo if the beats run at half or double it (but DnB
    heard at DNB_HEARD BPM keeps that tempo: Mixxx read it at half); at a whole BPM where it stands for one
    (whole_bpm). Also which grid beat (index mod 4) starts a bar, or None without downbeats.
    (None, None) when under STEADY of the beats sit on any straight grid: a tempo that changes, or a file that
    skips; then the caller keeps Mixxx's grid."""
    iv = np.diff(beats)
    p = float(np.median(iv))
    starts = [float(iv[np.abs(iv / p - 1) < 0.15].mean())]  # 50 fps steps average out over hundreds of beats
    if len(beats) > 32:  # the median tempo over 32 beats: not dragged off by an intro at another tempo (Trumpets)
        starts.append(float(np.median((beats[32:] - beats[:-32]) / 32)))
    share, p, t0 = max(_straight(beats, s) for s in starts)  # each misses tracks the other gets: 2026-12-15
    if share < STEADY:
        return None, None
    ratio = 60 / p / bpm
    if abs(ratio - 0.5) < 0.03:  # half-time read: put a beat between each
        p /= 2
    elif abs(ratio - 2) < 0.06 and not DNB_HEARD[0] <= 60 / p <= DNB_HEARD[1]:  # double-time read: keep the half of the beats the downbeats fall on
        p *= 2
        t0 += p / 2 * (np.mean(np.round((downbeats - t0) / (p / 2)) % 2) > 0.5) if len(downbeats) else 0
    if whole := whole_bpm(60 / p, bpm):  # 73% -> 89% of fitted BPMs equal yours; drift at the end 10.7 -> 8.1 ms
        p = 60 / whole
        for _ in range(3):  # the phase again at that tempo, from the beats on the grid chosen above
            n = np.round((beats - t0) / p)
            ok = np.abs(beats - (t0 + n * p)) < 0.15 * p
            t0 = float(np.mean(beats[ok] - n[ok] * p)) if ok.any() else t0
    t0 += LAG
    grid = t0 + p * np.arange(np.ceil(-t0 / p), (duration - t0) / p)
    # bars: the beat of 4 most downbeats land on (needing them to agree didn't help: 2026-12-12, 956 tracks)
    on = np.round((downbeats - grid[0]) / p).astype(int) % 4 if len(grid) else np.zeros(0, int)
    return grid, int(np.bincount(on, minlength=4).argmax()) if len(on) else None


def beat_frames(bass: np.ndarray, period: float) -> np.ndarray:
    """Frames of every beat: the phase whose beats land on the most bass onsets."""
    onset = np.maximum(np.diff(bass, prepend=bass[0]), 0)
    phases = np.arange(int(np.ceil(period)))
    count = int((len(bass) - 1) / period)
    scores = [onset[np.round(p + period * np.arange(count)).astype(int).clip(0, len(bass) - 1)].sum() for p in phases]
    first = phases[int(np.argmax(scores))]
    return np.round(first + period * np.arange(int((len(bass) - 1 - first) / period) + 1)).astype(int)


def window_mean(v: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(v)])
    s, e = starts.clip(0, len(v)), ends.clip(0, len(v))
    return np.where(e > s, (c[e] - c[s]) / np.maximum(e - s, 1), np.nan)


def change(total: np.ndarray, bass: np.ndarray, beats: np.ndarray, width: int) -> np.ndarray:
    """At each beat: |after - before| of mean log energy and bass over `width` frames each side."""
    out = np.zeros(len(beats))
    for v in (total, bass):
        before, after = window_mean(v, beats - width, beats), window_mean(v, beats, beats + width)
        out += np.nan_to_num(np.abs(after - before))  # no audio on one side (track edges): no change
    return out


def rise(total: np.ndarray, bass: np.ndarray, beats: np.ndarray, width: int) -> np.ndarray:
    """At each beat: after - before, like change() but signed, so a drop scores high and an outro low.
    Beats without a full window on both sides score -inf: else the silence before the first beat reads as a drop."""
    out = np.zeros(len(beats))
    for v in (total, bass):
        out += window_mean(v, beats, beats + width) - window_mean(v, beats - width, beats)
    out[(beats < width) | (beats + width > len(total))] = -np.inf
    return np.where(np.isnan(out), -np.inf, out)


def sharpen(r: np.ndarray, d: int, reach: int = 8) -> int:
    """The beat within `reach` of d where the short-window rise r peaks: the 8-bar window finds the drop, but blurs it by a bar or two."""
    lo = max(d - reach, 0)
    return lo + int(np.argmax(r[lo:d + reach + 1]))


def drops(r: np.ndarray, n: int = 2, apart: int = 2 * PHRASE) -> list[int]:
    """The n beats with the biggest rise, at least `apart` beats from each other."""
    picked = []
    for i in np.argsort(-r, kind="stable"):
        if all(abs(int(i) - p) >= apart for p in picked):
            picked.append(int(i))
            if len(picked) == n:
                break
    return picked


def guess(total, bass, fps: float, bpm: float, beat_times: np.ndarray | None = None, bar: int | None = None) -> dict:
    """beat_times (seconds, 2+): use these beats instead of a fixed grid at bpm.
    bar: phrases start only on beats with this index mod 4 (the bar starts)."""
    if beat_times is None:
        period = fps * 60 / bpm
        beats = beat_frames(bass, period)
    else:
        beats = np.unique(np.round(np.asarray(beat_times) * fps).astype(int).clip(0, len(total) - 1))
        period = float(np.median(np.diff(beats)))
    score = change(total, bass, beats, int(round(period * PHRASE)))
    offsets = [o for o in range(min(PHRASE, len(beats))) if bar is None or o % 4 == bar] or [0]
    offset = max(offsets, key=lambda o: score[o::PHRASE].sum())
    phrase = np.arange(offset, len(beats), PHRASE)
    top = phrase[np.argsort(-score[phrase], kind="stable")]
    seconds = lambda idx: sorted(float(beats[i] / fps) for i in idx)  # noqa: E731
    short = rise(total, bass, beats, int(round(period * 4)))
    long = rise(total, bass, beats, int(round(period * PHRASE)))
    long[:INTRO] = -np.inf  # the kick coming in after the intro rises too, but you cue drops, not intros
    found = [sharpen(short, d) for d in drops(long)]
    return {
        "beats": beats / fps,
        "phrase": beats[phrase] / fps,
        "top 4": seconds(top[:4]),
        "start + top 3": seconds([0] + [i for i in top if i != 0][:3]),
        "2 drops": seconds(found + [max(d - PHRASE, 0) for d in found]),
    }


def matched(guesses, cues, tol: float) -> int:
    """How many cues a guess lands within tol of, each guess and cue used once (closest first)."""
    pairs = sorted((abs(g - c), i, j) for i, g in enumerate(guesses) for j, c in enumerate(cues) if abs(g - c) <= tol)
    used_g, used_c = set(), set()
    for _, i, j in pairs:
        if i not in used_g and j not in used_c:
            used_g.add(i), used_c.add(j)
    return len(used_c)


def near(points: np.ndarray, cues, tol: float) -> int:
    return sum(bool(len(points)) and float(np.min(np.abs(points - c))) <= tol for c in cues)


def load(track: dict):
    """(total, bass, fps), or {"skip": reason} if the track can't be analyzed."""
    if not track["path"]:
        return {"skip": "no file path"}
    if not track["bpm"] or track["bpm"] <= 0:
        return {"skip": "no BPM in Mixxx"}
    if not track["cues"]:
        return {"skip": "no sample rate in Mixxx"}
    if not Path(track["path"]).is_file():
        return {"skip": "file not found"}
    try:
        return envelopes(track["path"])
    except Exception as e:  # e.g. a format libsndfile can't read
        return {"skip": f"can't decode ({Path(track['path']).suffix or 'no extension'})", "error": str(e)}


def beat_grid(track: dict, duration: float):
    """(beat times in seconds, bar) for track["grid"]: (None, None) for Mixxx's grid, else {"skip": reason}."""
    grid = track.get("grid", "mixxx")
    if grid == "mixxx":
        return None, None
    try:
        times, downs = frames_to_beats(*neural_frames(track, track.get("cache")), "minimal" if grid == "beat-this" else "dbn")
    except Exception as e:
        return {"skip": "Beat This failed", "error": str(e)}
    if len(times) < 8:
        return {"skip": "Beat This found no beats"}
    return fit_grid(times, downs, track["bpm"], duration) if grid == "beat-this-fit" else (times, None)


def grid_setup(grid: str, jobs: int | None) -> dict:
    """What each track needs for --grid; exits with the install command if an extra is missing."""
    if grid != "mixxx":
        try:
            import beat_this  # noqa: F401
        except ImportError:
            sys.exit(f"--grid {grid} needs the beats extra: uv sync --extra beats")
    if grid in ("beat-this-dbn", "beat-this-fit"):
        try:
            import madmom  # noqa: F401
        except ImportError:
            sys.exit(f"--grid {grid} needs the dbn extra too: uv sync --extra beats --extra dbn")
    from cratekeeper_cue_guess import state_folder
    return {"grid": grid, "cache": state_folder() / "beat-this-frames",
            "threads": max(1, (os.cpu_count() or 1) // (jobs or os.cpu_count() or 1))}


def analyze(track: dict) -> dict:
    """One track's result, or {"skip": reason}. Runs in a worker process."""
    loaded = load(track)
    if isinstance(loaded, dict):
        return loaded
    total, bass, fps = loaded
    grid = beat_grid(track, len(total) / fps)
    if isinstance(grid, dict):
        return grid
    g = guess(total, bass, fps, track["bpm"], *grid)
    beat, cues = 60 / track["bpm"], track["cues"]
    out = {"cues": len(cues), "on beat grid": near(g["beats"], cues, beat * ON_BEAT),
           "on phrase grid": near(g["phrase"], cues, beat)}
    for rule in RULES:
        out[rule] = {"beat": matched(g[rule], cues, beat), "bar": matched(g[rule], cues, 4 * beat), "guesses": g[rule]}
    return out


def track_key(track: dict) -> str:
    """Changes when anything the result depends on changes."""
    grid = track.get("grid")
    return json.dumps([track["id"], track["path"], track["bpm"], track["cues"], grid] + ([LAG] if grid == "beat-this-fit" else []))


def load_done(path: Path) -> dict[str, dict]:
    """Saved results by track_key. A line cut short by a crash is skipped (that track runs again)."""
    done = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[row["key"]] = row["result"]
    return done


def run(tracks: list[dict], path: Path, jobs: int | None) -> list[dict]:
    """Results in track order: saved ones from path, the rest analyzed and appended to path as each finishes.
    Skips aren't saved (they're cheap, and a moved or re-encoded file may work next time)."""
    done = load_done(path)
    todo = [t for t in tracks if track_key(t) not in done]
    print(f"{len(tracks) - len(todo)} already in {path}, {len(todo)} to analyze", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(jobs) as pool, path.open("a") as f:
        for i, (t, r) in enumerate(zip(todo, pool.map(analyze, todo, chunksize=1)), 1):
            done[track_key(t)] = r
            if "skip" not in r:
                f.write(json.dumps({"key": track_key(t), "result": r}) + "\n")
                f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    return [done[track_key(t)] for t in tracks]


def newest_backup(cfg) -> Path:
    found = sorted(cfg.backup_dir.glob("mixxxdb-*.sqlite"))
    if not found:
        sys.exit(f"No backups in {cfg.backup_dir}; launch Mixxx through Cratekeeper once, or pass --db")
    return found[-1]


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.0f}%" if d else "-"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", help="a copy of mixxxdb.sqlite (default: Cratekeeper's newest backup)")
    ap.add_argument("--limit", type=int, help="only the first N marked tracks, for a quick run")
    ap.add_argument("-j", "--jobs", type=int, help="worker processes (default: one per CPU)")
    ap.add_argument("--grid", choices=GRIDS, default="mixxx",
                    help="beat grid: Mixxx's BPM with onset phase (default), the Beat This model, cleaned up by a DBN, or a grid fitted to that")
    ap.add_argument("--remap", metavar="OLD=NEW",
                    help="read audio files starting with OLD from NEW instead: a database copied from another machine")
    ap.add_argument("-v", "--verbose", action="store_true", help="one line per track")
    args = ap.parse_args(argv)
    old, eq, new = (args.remap or "").partition("=")
    if args.remap and not (eq and old and new):
        ap.error("--remap takes OLD=NEW, e.g. /home/me/Music=/mnt/music")
    cfg = host.load_config()
    path = Path(args.db).expanduser() if args.db else newest_backup(cfg)
    if path.resolve() == cfg.mixxx_db.resolve():
        sys.exit("That's Mixxx's live database; pass a copy (Cratekeeper's backups are copies)")
    setup = grid_setup(args.grid, args.jobs)
    con = db.connect(path)
    try:
        tracks = [{**t, **setup} for t in marked_tracks(con)[: args.limit]]
    finally:
        con.close()
    for t in tracks:
        if old and t["path"] and t["path"].startswith(old):
            t["path"] = new + t["path"][len(old):]
    print(f"Database: {path}\n{len(tracks)} marked tracks, {args.grid} beat grid")
    results = run(tracks, setup["cache"].parent / f"baseline-{args.grid}.jsonl", args.jobs)

    skips = Counter(r["skip"] for r in results if "skip" in r)
    done = [(t, r) for t, r in zip(tracks, results) if "skip" not in r]
    if args.verbose:
        for t, r in zip(tracks, results):
            name = Path(t["path"] or "?").name
            if "skip" in r:
                print(f"  {t['id']:>5} {name}: skipped, {r['skip']} {r.get('error', '')}")
            else:
                cues = " ".join(f"{c:.1f}" for c in t["cues"])
                best = " ".join(f"{c:.1f}" for c in r[RULES[-1]]["guesses"])
                print(f"  {t['id']:>5} {name}: yours {cues} | {RULES[-1]} {best} | {r[RULES[-1]]['beat']}/{r['cues']} within a beat")
    print(f"Analyzed {len(done)}, skipped {sum(skips.values())}" + "".join(f"\n  {n} {why}" for why, n in skips.most_common()))
    if not done:
        return 1
    cues = sum(r["cues"] for _, r in done)
    print(f"\nYour {cues} hot cues on these tracks:")
    print(f"  within {ON_BEAT:g} beat of the beat grid: {pct(sum(r['on beat grid'] for _, r in done), cues)}")
    print(f"  within a beat of the 8-bar phrase grid: {pct(sum(r['on phrase grid'] for _, r in done), cues)}")
    print(f"\n{'Rule':<16}{'cues hit within 1 beat':>24}{'within 1 bar':>14}")
    for rule in RULES:
        beat = sum(r[rule]["beat"] for _, r in done)
        bar = sum(r[rule]["bar"] for _, r in done)
        print(f"{rule:<16}{pct(beat, cues):>24}{pct(bar, cues):>14}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

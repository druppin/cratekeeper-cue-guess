"""Suspect marked tracks, for checking by hand: their cues teach the guesser, so a wrong one costs.

    uv run --extra beats --extra dbn python -m cratekeeper_cue_guess.audit          # report only
    uv run --extra beats --extra dbn python -m cratekeeper_cue_guess.audit --write  # and fill the crates (Mixxx closed)

Reads Cratekeeper's newest backup (or --db). Marked tracks as the guesser learns from them (4+ hot cues; none
from djay, none blues or swing). Three checks, each its own crate, refilled on every --write:
- BUILDS: not 4 cues, or a build cue not 8 bars (at the real tempo) before its drop (cues 1->2, 3->4).
- OFF_BEAT: a cue more than ON_BEAT of a beat off Mixxx's grid.
- GRID: Mixxx's grid disagrees with a straight grid fitted to Beat This's beats: 10% of beats over ON_BEAT
  apart; shown as how far apart they are on the worst 10% (beats). Only tracks whose Beat This frames are cached (guess/ranker --grid beat-this-fit made them).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from cratekeeper import db, host
from cratekeeper_cue_guess import baseline as b, state_folder

BUILDS, OFF_BEAT, GRID = "_audit: builds not 8 bars", "_audit: cues off the beat", "_audit: grid off"
CRATES = (BUILDS, OFF_BEAT, GRID)


def mixxx_beats(con, tid: int, bpm: float, duration: float) -> np.ndarray | None:
    """Mixxx's beats in seconds, a BeatGrid at the real tempo (bpm), a BeatMap as it is; None without a grid."""
    version, blob, rate = con.execute("SELECT beats_version, beats, samplerate FROM library WHERE id = ?", (tid,)).fetchone()
    frames = db.beat_frames(blob, version)
    if not frames or not rate:
        return None
    if version == "BeatMap-1.0":
        return np.unique(np.array(frames, float)) / rate  # sorted, no repeats: off() divides by the gaps
    p, first = 60 / bpm, frames[0] / rate
    return first + p * np.arange(np.ceil((-60 - first) / p), (duration - first) / p + 1)  # a build cue can sit before the file starts


def off(times, grid: np.ndarray) -> np.ndarray:
    """Each time's distance to the nearest grid beat, in beats (of the local beat length)."""
    times = np.asarray(times, float)
    i = np.searchsorted(grid, times).clip(1, len(grid) - 1)
    lo, hi = grid[i - 1], grid[i]
    return np.minimum(np.abs(times - lo), np.abs(hi - times)) / (hi - lo)


def builds(cues: list[float], bpm: float) -> list[float] | str | None:
    """The build-to-drop gaps in bars when they aren't both 8, "N cues" when there aren't 4, else None."""
    if len(cues) != 4:
        return f"{len(cues)} cues"
    gaps = [round((cues[i + 1] - cues[i]) * bpm / 240, 1) for i in (0, 2)]
    return None if all(abs(g - 8) < 0.5 for g in gaps) else gaps


def severity(v) -> float:
    """Worst first: a share or beat offset as it is; build gaps by how far from 8 bars (no gaps: wrong cue count)."""
    return max(abs(g - 8) for g in v) if isinstance(v, list) else 99 if isinstance(v, str) else v


def check(t: dict) -> dict:
    """One track's findings. Runs in a worker: reads the backup, the audio's length and the cached frames."""
    if not t["bpm"]:
        return {"skip": "no BPM"}
    con = db.connect(t["db"])
    try:
        duration = sf.info(t["path"]).duration
    except Exception as e:
        return {"skip": f"unreadable audio: {e}"}
    out = {}
    if (gaps := builds(t["cues"], t["bpm"])) is not None:
        out["builds"] = gaps
    mixxx = mixxx_beats(con, t["id"], t["bpm"], duration)
    if mixxx is None or len(mixxx) < 2:
        return {**out, "skip": "no Mixxx grid"}
    if (worst := float(off(t["cues"], mixxx).max())) > b.ON_BEAT:
        out["off beat"] = round(worst, 2)
    if (t["cache"] / f"{t['id']}-{t['size']}.npz").is_file():
        fit = b.beat_grid({**t, "grid": "beat-this-fit"}, duration)
        if isinstance(fit, tuple) and fit[0] is not None:
            d = off(fit[0], mixxx)
            if np.mean(d > b.ON_BEAT) > 0.1:
                out["grid"] = round(float(np.quantile(d, 0.9)), 2)  # beats apart on the worst 10%: a drifting grid starts on
        else:
            out["grid unchecked"] = "no straight grid" if isinstance(fit, tuple) else fit["skip"]
    else:
        out["grid unchecked"] = "no Beat This frames cached"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", help="a copy of mixxxdb.sqlite (default: Cratekeeper's newest backup)")
    ap.add_argument("--write", action="store_true", help="fill the _audit crates in Mixxx's database (Mixxx closed)")
    ap.add_argument("-j", "--jobs", type=int, default=2)
    args = ap.parse_args(argv)
    cfg = host.load_config()
    path = args.db or b.newest_backup(cfg)
    con = db.connect(path)
    cache = state_folder() / "beat-this-frames"
    tracks = []
    for t in b.marked_tracks(con):
        try:
            size = os.stat(t["path"]).st_size
        except OSError:
            continue  # file gone: nothing to check
        tracks.append({**t, "db": str(path), "cache": cache, "size": size})
    print(f"{len(tracks)} marked tracks in {path}", flush=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        found = list(pool.map(check, tracks, chunksize=4))
    names = dict(((r["id"], f"{r['artist']} - {r['title']}") for r in con.execute(
        "SELECT id, artist, title FROM library WHERE id IN (%s)" % ",".join(str(t["id"]) for t in tracks))))
    crates = {BUILDS: [], OFF_BEAT: [], GRID: []}
    for t, f in zip(tracks, found):
        for key, crate in (("builds", BUILDS), ("off beat", OFF_BEAT), ("grid", GRID)):
            if key in f:
                crates[crate].append((t["id"], t["path"], f[key]))
    for crate, rows in crates.items():
        print(f"\n{crate}: {len(rows)}")
        for tid, _, v in sorted(rows, key=lambda r: severity(r[2]), reverse=True):
            print(f"  {tid:>5}  {v!s:>14}  {names.get(tid)}")
    unchecked = [f["grid unchecked"] for f in found if "grid unchecked" in f]
    skipped = [f["skip"] for f in found if "skip" in f]
    print(f"\ngrid not checked on {len(unchecked)} ({', '.join(sorted(set(unchecked))) or '-'}); "
          f"{len(skipped)} skipped ({', '.join(sorted(set(skipped))) or '-'})")
    if args.write:
        live = db.connect(cfg.mixxx_db, write=True)
        with db.write(live):
            for crate, rows in crates.items():
                db.empty_crate(live, crate, list(db.crate_members(live, crate)))
                for tid, p, _ in rows:
                    if db.track_path(live, tid) == p:  # the live row still points at that file
                        db.add_to_crate(live, crate, tid)
        print("crates written: " + ", ".join(f"{c} ({len(r)})" for c, r in crates.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

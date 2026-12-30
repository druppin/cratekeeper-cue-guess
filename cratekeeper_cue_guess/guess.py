"""Guess 4 hot cues for each track that has none, for the mod to write at the next launch.

    python -m cratekeeper_cue_guess.guess              # Cratekeeper's newest backup
    python -m cratekeeper_cue_guess.guess --limit 25 -j 3
    python -m cratekeeper_cue_guess.guess --model default   # learn from the shipped rows only

Reads a copy of mixxxdb.sqlite and your audio; writes only <state_dir>/cue-guess/guesses.json.
Trains the ranker and the intro/outro models (--model, see cratekeeper_cue_guess.training: the shipped
rows, plus or instead of your marked tracks, which take a few minutes per 400 to analyse), then guesses each track with no hot cues and a BPM that the mod hasn't written to
before. Guesses are the ranker's 2 drops, each with a cue 8 bars before it (2026-12-15: no more 4 separate
drops; that layout guess was wrong too often to keep); as hot cues 1-4 in
time order (your pads always run in time order: 442 of 442 marked tracks, 2026-11-14), plus an
intro end and an outro start (cratekeeper_cue_guess.markers). Tracks still in Cues: review from an
earlier run without intro/outro get those guessed from their cues as they are now.

    python -m cratekeeper_cue_guess.guess --track 1234 --track ~/Music/x.mp3   # just these (id or path)
    python -m cratekeeper_cue_guess.guess --to "my tests"                      # into the crate "Cues: my tests"

--track guesses a track wherever it stands (track_states): guessed before, in review (its untouched guessed cues
move), or with hot cues of yours, whose guess waits until you clear them in Mixxx. Progress shows as
"progress <phase> <done>/<total>" lines when the output isn't a terminal (the dashboard reads them).
"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


from cratekeeper_cue_guess import (NEW_MIX_REVIEW, REVIEW_CRATE, baseline as b, in_review, is_review_crate, review_crates,
                                   review_name, current_grid, markers, ranker, read_gridded, read_json, state_folder,
                                   training, write_json)
from cratekeeper import db, host


def targets(con, written: set[int], crate: str | None = None) -> list[dict]:
    """Tracks with no hot cues and a BPM, not blues or swing, not written to before; with `crate`, that crate's such tracks,
    written to before or not (a new mix of the song, its old cues cleared: guessed as "new_mix"). A review crate's
    tracks stay in it ("crate"): the mod adds them to no other review crate."""
    rows = con.execute("""SELECT l.id, l.bpm, l.genre FROM library l WHERE l.mixxx_deleted = 0 AND l.bpm > 0
                          AND NOT EXISTS (SELECT 1 FROM cues c WHERE c.track_id = l.id AND c.hotcue >= 0)""")
    members = set(db.crate_members(con, crate)) if crate else None
    return [{"id": tid, "bpm": b.true_bpm(bpm, genre), "genre": genre, "path": db.track_path(con, tid),
             **({"new_mix": True} if crate else {}), **({"crate": crate} if crate and is_review_crate(crate) else {})}
            for tid, bpm, genre in rows
            if (tid in members if crate else tid not in written) and not b.uncued_genre(genre)]


def analyze(track: dict) -> dict:
    """Drop candidates and every beat's features for one track, or {"skip": reason}. Runs in a worker."""
    if not track["path"] or not Path(track["path"]).is_file():
        return {"skip": "file not found"}
    try:
        total, bass, fps = b.envelopes(track["path"])
        mel, chroma = ranker.spectra(track["path"])
    except Exception as e:  # e.g. a format libsndfile can't read
        return {"skip": f"can't decode ({Path(track['path']).suffix or 'no extension'})", "error": str(e)}
    grid = b.beat_grid(track, len(total) / fps)
    if isinstance(grid, dict):
        return grid
    entry = grid_entry(*grid)
    bpm = entry["bpm"] if entry else track["bpm"]  # the grid's tempo can differ from Mixxx's (untagged DnB)
    A = ranker.analysis(total, bass, fps, bpm, mel, chroma, grid)
    beats, idx, X = ranker.drop_candidates(A)
    return {"beats": beats / fps, "idx": idx, "X": X, "Xall": markers.all_features(A),
            "beat": 60 / bpm, "genre": track.get("genre"), "grid": entry,
            "unsteady": track.get("grid") == "beat-this-fit" and grid[0] is None}  # fit_grid: tempo changes or file skips


def grid_entry(times, bar) -> dict | None:
    """The fitted grid as the mod writes it: BPM, and the first beat (seconds) on a bar start. None: Mixxx's grid."""
    if times is None or len(times) < 2:
        return None
    return {"bpm": round(60 * (len(times) - 1) / (times[-1] - times[0]), 6), "first": round(float(times[bar or 0]), 6)}


def _untouched(con, tid: int, path: str, g: dict | None) -> bool:
    """The track's 4 hot cues are still guess `g` as written (label and place): the mod may move them."""
    from cratekeeper_cue_guess import GUESS_LABEL, SAME
    rate, channels = db.audio_format(con, tid)[0], 2  # cues are 2 samples per frame, even in a mono or stem file
    if not g or g["path"] != path or not (rate and channels):
        return False
    cues = con.execute("SELECT position, label FROM cues WHERE track_id = ? AND hotcue >= 0 ORDER BY position", (tid,)).fetchall()
    return len(cues) == 4 == len(g["seconds"]) and all(label == GUESS_LABEL and abs(pos / (rate * channels) - o) <= SAME
                                                      for (pos, label), o in zip(cues, g["seconds"]))


def _again(con, tid: int, path: str, g: dict) -> dict:
    """A track to guess again, with what the mod checks before moving its cues ("replaces")."""
    bpm, genre = con.execute("SELECT bpm, genre FROM library WHERE id = ?", (tid,)).fetchone()
    return {"id": tid, "bpm": b.true_bpm(bpm, genre), "genre": genre, "path": path,
            "replaces": {k: g.get(k) for k in ("seconds", "intro", "outro")}}


def untouched_in_review(con, guesses: dict) -> list[dict]:
    """Tracks in review whose 4 hot cues are still the guess as written, to guess again."""
    return [_again(con, tid, path, guesses[str(tid)])
            for tid, path in {t: p for c in review_crates(con) for t, p in db.crate_members(con, c).items()}.items()
            if _untouched(con, tid, path, guesses.get(str(tid)))]


UNGUESSABLE = ("no BPM", "blues or swing", "file not found")
STATES = {"none": "no cues", "guessed": "guessed before", "review": "in review", "yours": "your cues"}


def track_states(con, guesses: dict, written: set[int], ids: set[int] | None = None) -> dict[int, str]:
    """{track id: where it stands} for the library (or `ids`): a STATES key, or an UNGUESSABLE reason. "review": in a
    review crate with its guessed cues untouched (guessing it again moves them); "yours": any other hot cues."""
    counts, review, paths = db.hot_cue_counts(con), in_review(con), db.library_paths(con)
    out = {}
    for tid, bpm, genre in con.execute("SELECT id, bpm, genre FROM library WHERE mixxx_deleted = 0"):
        if ids is not None and tid not in ids:
            continue
        path = paths.get(tid)
        out[tid] = ("no BPM" if not (bpm or 0) > 0 else "blues or swing" if b.uncued_genre(genre)
                    else "file not found" if not path or not Path(path).is_file()
                    else ("review" if tid in review and _untouched(con, tid, path, guesses.get(str(tid))) else "yours")
                    if counts.get(tid) else "guessed" if str(tid) in guesses or tid in written else "none")
    return out


def chosen(con, refs: list[str], guesses: dict, written: set[int], to: str | None = None) -> list[dict]:
    """--track: the tracks to guess, by library id or file path, wherever they stand (track_states). Exits naming
    one that isn't in the library or can't be guessed."""
    ids = []
    for r in refs:
        tid = int(r) if r.isdigit() and db.track_path(con, int(r)) else db.track_id(con, str(Path(r).expanduser()))
        if tid is None:
            sys.exit(f"No track {r!r} in the library")
        ids.append(tid)
    states = track_states(con, guesses, written, set(ids))
    out = []
    for tid in dict.fromkeys(ids):
        state, path = states.get(tid, "hidden in Mixxx"), db.track_path(con, tid)
        if state not in STATES:
            sys.exit(f"Can't guess {path}: {state}")
        if state == "review":  # its cues move where they are; it stays in its crate
            out.append(_again(con, tid, path, guesses[str(tid)]))
            continue
        bpm, genre = con.execute("SELECT bpm, genre FROM library WHERE id = ?", (tid,)).fetchone()
        out.append({"id": tid, "bpm": b.true_bpm(bpm, genre), "genre": genre, "path": path, "crate": to or REVIEW_CRATE,
                    **({"new_mix": True} if tid in written else {}),  # written once before: write it again
                    **({"waits": True} if state == "yours" else {})})
    return out


def _each(pool, fn, items: list, phase: str, chunksize: int) -> list:
    """pool.map, saying how far it got: a "progress" line per item (the dashboard reads them), or one line on a terminal."""
    out, tty = [], sys.stdout.isatty()
    for i, r in enumerate(pool.map(fn, items, chunksize=chunksize), 1):
        out.append(r)
        print(f"\r{phase} {i}/{len(items)}" if tty else f"progress {phase} {i}/{len(items)}", end="" if tty else "\n", flush=True)
    if tty and items:
        print()
    return out


def grids_in_review(con, guesses: dict, gridded: dict, skip: set[int]) -> list[dict]:
    """Tracks in review not guessed again (`skip`: you've set their cues) whose grid is still the one the mod wrote,
    or still Mixxx's one the guess saw: their grid can be fitted again without touching the cues."""
    out = []
    for tid, path in {t: p for c in review_crates(con) for t, p in db.crate_members(con, c).items()}.items():
        g = guesses.get(str(tid))
        if tid in skip or not g or g["path"] != path:
            continue
        version, sub, beats, bpm, genre, duration = con.execute(
            "SELECT beats_version, beats_sub_version, beats, bpm, genre, duration FROM library WHERE id = ?", (tid,)).fetchone()
        now = current_grid(version, beats, bpm)
        if now and "djay" not in (sub or "") and duration and (gridded.get(tid) == now if tid in gridded else g.get("was") == now):
            out.append({"id": tid, "bpm": b.true_bpm(bpm, genre), "genre": genre, "path": path, "now": now, "duration": duration})
    return out


def refit(track: dict) -> dict:
    """{"grid": the fitted grid or None}, or {"skip": reason}. Runs in a worker."""
    if not Path(track["path"]).is_file():
        return {"skip": "file not found"}
    grid = b.beat_grid(track, track["duration"])
    return grid if isinstance(grid, dict) else {"grid": grid_entry(*grid)}


def in_review_without_markers(con, guesses: dict) -> list[dict]:
    """Tracks guessed before intro/outro existed and still in review, with their hot cues as they are now."""
    out = []
    for tid, path in {t: p for c in review_crates(con) for t, p in db.crate_members(con, c).items()}.items():
        g = guesses.get(str(tid))
        rate, channels = db.audio_format(con, tid)[0], 2  # cues are 2 samples per frame, even in a mono or stem file
        bpm = b.true_bpm(*con.execute("SELECT bpm, genre FROM library WHERE id = ?", (tid,)).fetchone())
        cues = sorted(pos / (rate * channels) for _, pos in db.hot_cues(con, tid)) if rate and channels else []
        if g and "intro" not in g and g["path"] == path and len(cues) >= 4 and bpm:
            out.append({"id": tid, "bpm": bpm, "path": path, "cues": cues})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", help="a copy of mixxxdb.sqlite (default: Cratekeeper's newest backup)")
    ap.add_argument("--limit", type=int, help="guess at most N tracks this run")
    ap.add_argument("-j", "--jobs", type=int, default=3, help="worker processes (default 3: each holds a track's audio)")
    ap.add_argument("--grid", choices=b.GRIDS, default="mixxx",
                    help="beat grid to guess on (default: Mixxx's BPM); beat-this-fit also has the mod write that grid "
                         "on tracks in review with an unlocked Mixxx grid (needs the beats and dbn extras)")
    ap.add_argument("--redo-review", action="store_true",
                    help="guess again the tracks in review whose guessed cues you haven't touched; the mod moves them")
    ap.add_argument("--crate", help="guess only this crate's tracks with no hot cues, guessed before or not (new mixes, "
                                    "e.g. cratesync's _extended); they go to " + NEW_MIX_REVIEW + " for review, or stay in "
                                    "the crate if it's a review crate itself (Cues: ..., Cue timing: ...)")
    ap.add_argument("--track", action="append", metavar="ID_OR_PATH",
                    help="guess only this track (repeatable), wherever it stands: guessed before, in review, or with "
                         "hot cues of yours (that guess waits until you clear them in Mixxx)")
    ap.add_argument("--to", metavar="CRATE", help=f"the review crate for this run's guesses (default {REVIEW_CRATE!r}); "
                                                  "a name without 'Cues:' gets it, and a new one is made at the launch")
    ap.add_argument("--model", choices=training.MODES, default="build",
                    help="what to learn from: default = the shipped rows only; build (the default) = "
                         "the shipped rows plus your marked tracks; scratch = your marked tracks only")
    args = ap.parse_args(argv)
    if args.track and args.crate:
        ap.error("--track and --crate don't go together")
    to = review_name(args.to) if args.to and args.to.strip() else None
    cfg = host.load_config()
    path = Path(args.db).expanduser() if args.db else b.newest_backup(cfg)
    if path.resolve() == cfg.mixxx_db.resolve():
        sys.exit("That's Mixxx's live database; pass a copy (Cratekeeper's backups are copies)")
    setup = b.grid_setup(args.grid, args.jobs) if args.grid != "mixxx" else {}
    folder = state_folder()
    written = set(read_json(folder / "written.json", []))
    guesses = read_json(folder / "guesses.json", {})
    con = db.connect(path)
    try:
        marked = [{**t, **setup, "prepared": folder / "prepared"} for t in markers.marked_tracks(con)] if args.model != "default" else []
        again = untouched_in_review(con, guesses) if args.redo_review and not args.track else []
        if args.crate and db.crate_id(con, args.crate) is None:
            sys.exit(f"No crate named {args.crate!r} in {path}")
        if args.track:
            todo = [{**t, **setup} for t in chosen(con, args.track, guesses, written, to)]
        else:
            fresh = [{**t, **({"crate": to} if to else {})} for t in targets(con, written, args.crate)
                     if str(t["id"]) not in guesses or (args.crate and guesses[str(t["id"])]["path"] != t["path"])]
            todo = [{**t, **setup} for t in (fresh + again)[: args.limit]]  # --crate: an old guess is for the old file
        redo = [] if args.track else [t for t in in_review_without_markers(con, guesses) if t["id"] not in {a["id"] for a in again}]
        regrid = [{**t, **setup} for t in grids_in_review(con, guesses, read_gridded(folder, guesses), {a["id"] for a in again})
                  ] if args.redo_review and args.grid == "beat-this-fit" else []
        for t in todo:  # the grid this guess is made against: the mod writes a new one only while it's unchanged
            t["was"] = current_grid(*con.execute("SELECT beats_version, beats, bpm FROM library WHERE id = ?", (t["id"],)).fetchone())
    finally:
        con.close()
    shipped = training.load() if args.model != "scratch" else None
    print(f"Database: {path}\nTraining on " + " and ".join(
        ([f"the shipped rows ({shipped['tracks']} tracks)"] if shipped else []) + ([f"{len(marked)} marked tracks"] if marked else []))
        + f", then guessing {len(todo)} tracks ({len(again)} again, from review)" + (f" and the intro/outro of {len(redo)} in review" if redo else ""))
    with ProcessPoolExecutor(args.jobs) as pool:
        mine = training.rows([r for r in _each(pool, markers.prepare, marked, "Analysing marked tracks", 4)
                              if "skip" not in r and len(r["y"])])
        if not mine["tracks"] and not shipped:
            sys.exit("No marked track could be analyzed, so there's nothing to learn from; try --model default")
        model, marker_models = training.fit(training.merge(shipped, mine) if shipped else mine)
        results = _each(pool, analyze, todo + redo, "Guessing", 2)
        refits = _each(pool, refit, regrid, "Fitting grids", 4)

    regridded = 0
    for t, r in zip(regrid, refits):  # only the grid changes; the mod writes it while the track's grid is still t["now"]
        g = guesses[str(t["id"])]
        if r.get("grid") and r["grid"] != g.get("grid"):
            g.update(grid=r["grid"], was=t["now"])
            regridded += 1

    skips, redone, waits = Counter(), 0, []
    for t, r in zip(todo + redo, results):
        if "skip" in r:
            skips[r["skip"]] += 1
            continue
        if "cues" in t:  # in review already: only the intro and outro, from its cues as they are now
            guesses[str(t["id"])].update({k: round(v, 4) if v is not None else None
                                          for k, v in markers.pick(marker_models, r["Xall"], r["beats"], t["cues"]).items()})
            redone += 1
            continue
        s = ranker.score(model, r["X"]) if len(r["idx"]) else None
        seconds = ranker.pick(r, s) if s is not None else []
        if len(set(seconds)) != 4:  # too few drops, or a drop in the first 8 bars
            skips["no 2 drops found"] += 1
            continue
        found = markers.pick(marker_models, r["Xall"], r["beats"], seconds)
        guesses[str(t["id"])] = {"path": t["path"], "seconds": [round(s, 4) for s in seconds],
                                 **{k: round(v, 4) if v is not None else None for k, v in found.items()},
                                 **({"grid": r["grid"], "was": t["was"]} if r["grid"] and t["was"] else {}),
                                 **({"unsteady": True} if r.get("unsteady") else {}),
                                 **({"replaces": t["replaces"]} if "replaces" in t else {}),
                                 **({"new_mix": True} if t.get("new_mix") else {}),
                                 **({"crate": t["crate"]} if t.get("crate") else {})}
        if t.get("waits"):
            waits.append(t["path"])
    write_json(folder / "guesses.json", guesses)
    if redo:
        print(f"Intro/outro guessed for {redone} tracks already in review")
    if regrid:
        print(f"Grid fitted again for {regridded} of {len(regrid)} tracks in review whose cues you've set (cues left alone)")
    done = len(todo) - sum(skips.values())
    unsteady = [t["path"] for t, r in zip(todo, results) if r.get("unsteady")]
    if unsteady:
        print(f"No Beat This grid for {len(unsteady)} tracks whose beats don't sit on a straight grid "
              "(a tempo that changes, or a file that skips: worth a listen):" + "".join(f"\n  {p}" for p in unsteady))
    if waits:
        print(f"{len(waits)} guesses wait until you clear the track's hot cues in Mixxx (yours are never touched):"
              + "".join(f"\n  {p}" for p in waits))
    print(f"Guessed {done}, skipped {sum(skips.values())}" + "".join(f"\n  {n} {why}" for why, n in skips.most_common()))
    print(f"{len(guesses)} guesses wait in {folder / 'guesses.json'}; the next Cratekeeper launch writes them into Mixxx")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The Cratekeeper mod: writes guessed hot cues into Mixxx for you to review.

1. `python -m cratekeeper_cue_guess.guess` (slow: it reads audio) trains the ranker on your marked
   tracks and guesses 4 hot cues for each track with none. It writes them to
   <state_dir>/cue-guess/guesses.json and touches no database.
2. At each Cratekeeper launch (Mixxx closed), this mod writes those guesses as hot cues, colored
   GUESS_COLOR and labelled GUESS_LABEL, and adds each track to REVIEW_CRATE, so a
   track whose cues aren't checked yet is easy to tell apart.
   It also sets the intro end and outro start where those aren't set yet, on tracks in REVIEW_CRATE.
3. You check the cues in Mixxx, fix any that are wrong, and remove the track from REVIEW_CRATE.
   That is the approval. (`guess --crate NAME` guesses a crate's tracks with no hot cues, guessed before
   or not, e.g. a new mix of the song whose old cues were cleared; those go to NEW_MIX_REVIEW instead,
   approved the same way; and a crate that is a review crate itself keeps its tracks. `guess --to NAME` sends a
   run's guesses to the review crate NAME instead, made at the launch if new; `guess --track` guesses just the
   tracks named.) Every crate named "Cues: ..." or
   "Cue timing: ..." (REVIEW_PREFIXES) is a review crate: it counts as review everywhere below, and its tracks are
   never training data. At the next launch the mod turns that track's guessed cues
   APPROVED_COLOR and clears their label, so the guess color always means "not checked yet".

A track is guessed once: written.json lists every track the mod wrote cues to, so one you
cleared by hand isn't guessed again. A track that has any hot cues is never written to, with one
exception: `guess --redo-review` re-guesses tracks in REVIEW_CRATE whose 4 guessed cues you haven't
touched, and the mod (apply_review) moves those cues (and the intro end and outro start, where still at the old guess).

With `guess --grid beat-this-fit`, a guess carries its Beat This grid, and apply_review writes it on tracks in
REVIEW_CRATE whose grid is Mixxx's own unlocked analysis and unchanged since the guess: BPM, first beat on a
bar start, BPM locked. gridded.json lists those tracks, so analysis can tell these locks from yours.
That needs Cratekeeper's `crate_tracks` claim (0.13.0 on): only tracks in REVIEW_CRATE, never a locked BPM.
"""
import json
import os
from pathlib import Path

from cratekeeper import db
from cratekeeper.mods import Owns

REVIEW_CRATE = "Cues: review"
NEW_MIX_REVIEW = "Cues: review new mix"  # guesses for a file that's now another mix (guess --crate), reviewed apart
REVIEW_PREFIXES = ("Cues:", "Cue timing:")  # every such crate is a review crate (2026-12-15: your timing tests too)
GUESS_COLOR = 0x0044FF  # blue; no hot cue in the library used it (2026-11-14)
GUESS_LABEL = "guess"
DJAY_LABEL = "djay"  # cues imported from djay: not yours, never training data
APPROVED_COLOR = 0xFF8000  # orange: 1797 of the library's 1809 hot cues (2026-11-14)


def state_folder() -> Path:
    from cratekeeper import host
    return host.load_config().state_dir / "cue-guess"


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def write_json(path: Path, data) -> None:
    """Whole file or nothing: a crash mid-write leaves the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def is_review_crate(name: str) -> bool:
    return name.startswith(REVIEW_PREFIXES)


def review_name(name: str) -> str:
    """A review crate's name from what you typed: "mine" -> "Cues: mine"; a "Cues: ..." or "Cue timing: ..." name stays."""
    name = name.strip()
    return name if is_review_crate(name) else f"Cues: {name}"


def review_crates(con) -> list[str]:
    """Every review crate in the library: REVIEW_CRATE, NEW_MIX_REVIEW, and any other "Cues: ..." or "Cue timing: ..."."""
    return [n for (n,) in con.execute("SELECT name FROM crates ORDER BY name") if is_review_crate(n)]


def in_review(con) -> set[int]:
    """Tracks in any review crate."""
    return {t for c in review_crates(con) for t in db.crate_members(con, c)}


def writable(con, guesses: dict, written: set[int]) -> list[tuple[int, list[tuple[float, int, str]]]]:
    """The guesses the mod would write now, as (track id, [(position, color, label)]). A "new_mix" guess
    (guess --crate: a new file on a row written before, its cues cleared) is written though the row is in `written`."""
    counts = db.hot_cue_counts(con)
    out = []
    for key, g in guesses.items():
        tid = int(key)
        if (tid in written and not g.get("new_mix")) or counts.get(tid, 1) or db.track_path(con, tid) != g["path"]:
            continue  # done before, has cues now (or is gone), or the row points at another file
        rate, channels = db.audio_format(con, tid)[0], 2  # cues are 2 samples per frame, even in a mono or stem file
        if rate and channels:
            out.append((tid, [(s * rate * channels, GUESS_COLOR, GUESS_LABEL) for s in g["seconds"]]))
    return out


def marker_writes(con, guesses: dict, tracks: set[int]) -> list[tuple[int, str, float]]:
    """(track id, "intro" or "outro", position) for each guessed intro end and outro start the mod
    would write now: on `tracks` only, at the guessed file, and only where that marker isn't set.
    Layout: cratekeeper_cue_guess.markers."""
    out = []
    for key, g in guesses.items():
        tid = int(key)
        if tid not in tracks or db.track_path(con, tid) != g["path"]:
            continue
        rate, channels = db.audio_format(con, tid)[0], 2  # cues are 2 samples per frame, even in a mono or stem file
        if not (rate and channels):
            continue
        intro = con.execute("SELECT position, length FROM cues WHERE track_id = ? AND type = 6", (tid,)).fetchall()
        outro = con.execute("SELECT position, length FROM cues WHERE track_id = ? AND type = 7", (tid,)).fetchall()
        if g.get("intro") is not None and len(intro) == 1 and intro[0][1] == 0 and 0 <= intro[0][0] < g["intro"] * rate * channels:
            out.append((tid, "intro", g["intro"] * rate * channels))
        if g.get("outro") is not None and len(outro) == 1 and outro[0][0] == -1 and 0 <= g["outro"] * rate * channels < outro[0][1]:
            out.append((tid, "outro", g["outro"] * rate * channels))
    return out


SAME = 0.01  # seconds: guesses.json keeps 4 decimals, so a cue within this of the written one is untouched


def _near(con, tid: int, pos: float, seconds: float | None) -> bool:
    rate, channels = db.audio_format(con, tid)[0], 2  # cues are 2 samples per frame, even in a mono or stem file
    return seconds is not None and bool(rate and channels) and abs(pos - seconds * rate * channels) <= SAME * rate * channels


def moves(con, guesses: dict, review: set[int]) -> list[tuple[int, list[tuple[str, int, float]]]]:
    """For re-guessed tracks (a "replaces" entry: what was written before), the writes that move them to the new
    guess, as (track id, [("position" or "length", cue id, value)]). Only on tracks in REVIEW_CRATE, at the guessed
    file, whose 4 hot cues are all still labelled GUESS_LABEL at the old positions: a track you touched is left
    as it is. The intro end and outro start move too, each only if it is still at the old guess."""
    out = []
    for key, g in guesses.items():
        tid, old = int(key), g.get("replaces")
        if not old or tid not in review or db.track_path(con, tid) != g["path"]:
            continue
        rate, channels = db.audio_format(con, tid)[0], 2  # cues are 2 samples per frame, even in a mono or stem file
        if not (rate and channels):
            continue
        s = rate * channels
        cues = con.execute("SELECT id, position, label FROM cues WHERE track_id = ? AND hotcue >= 0 ORDER BY position",
                           (tid,)).fetchall()
        if len(cues) != 4 or len(old["seconds"]) != 4 or len(g["seconds"]) != 4 \
                or any(label != GUESS_LABEL or not _near(con, tid, pos, o) for (_, pos, label), o in zip(cues, old["seconds"])):
            continue
        ops = [("position", cid, new * s) for (cid, _, _), new in zip(cues, g["seconds"])]  # pads stay in time order
        intro = con.execute("SELECT id, position, length FROM cues WHERE track_id = ? AND type = 6", (tid,)).fetchall()
        if g.get("intro") is not None and len(intro) == 1 and intro[0][2] > 0 \
                and _near(con, tid, intro[0][1] + intro[0][2], old.get("intro")) and intro[0][1] < g["intro"] * s:
            ops.append(("length", intro[0][0], g["intro"] * s - intro[0][1]))
        outro = con.execute("SELECT id, position, length FROM cues WHERE track_id = ? AND type = 7", (tid,)).fetchall()
        if g.get("outro") is not None and len(outro) == 1 and outro[0][1] >= 0 \
                and _near(con, tid, outro[0][1], old.get("outro")) and g["outro"] * s < outro[0][1] + outro[0][2]:
            end = outro[0][1] + outro[0][2]
            ops += [("position", outro[0][0], g["outro"] * s), ("length", outro[0][0], end - g["outro"] * s)]
        out.append((tid, ops))
    return out


def current_grid(version: str | None, beats: bytes | None, bpm: float | None) -> dict | None:
    """A BeatGrid-2.0 grid as guesses record it ("was"): BPM and first beat (frames). None for any other kind."""
    frames = db.beat_frames(beats, version) if version == "BeatGrid-2.0" else []
    return {"bpm": round(bpm or 0, 6), "first": frames[0]} if frames else None


def read_gridded(folder: Path, guesses: dict | None = None) -> dict[int, dict | None]:
    """gridded.json: {track id: the grid the mod wrote ({"bpm", "first"}, as current_grid gives it)}. Before 0.6.0
    it was a list of ids: what was written is then the guess's "grid" (rate from the library), when known."""
    data = read_json(folder / "gridded.json", {})
    if isinstance(data, dict):
        return {int(k): v for k, v in data.items()}
    return {int(t): (guesses or {}).get(str(t), {}).get("grid") and {"bpm": round(guesses[str(t)]["grid"]["bpm"], 6),
                                                                      "first_s": guesses[str(t)]["grid"]["first"]}
            for t in data}


def grid_writes(con, guesses: dict, tracks: set[int], gridded: dict, own_locked: bool = False) -> list[tuple[int, float, int]]:
    """(track id, BPM, first beat in frames) for each guessed Beat This grid the mod would write now: on `tracks`
    only, at the guessed file, and only over a BeatGrid-2.0 grid that is still the one the guess saw ("was": its
    BPM and first beat), and either Mixxx's own unlocked analysis or, with own_locked (a session with Cratekeeper's
    `tracks`), one this mod wrote and locked that nobody changed since (gridded). A grid you locked, one from djay,
    or one you changed (e.g. doubled its BPM) is yours: left alone."""
    out = []
    for key, g in guesses.items():
        tid, grid, was = int(key), g.get("grid"), g.get("was")
        if not grid or not was or tid not in tracks or db.track_path(con, tid) != g["path"]:
            continue
        version, sub, lock, rate, beats, bpm = con.execute(
            "SELECT beats_version, beats_sub_version, bpm_lock, samplerate, beats, bpm FROM library WHERE id = ?",
            (tid,)).fetchone()
        now = current_grid(version, beats, bpm)
        if version != "BeatGrid-2.0" or "djay" in (sub or "") or not rate or now != was:
            continue
        new = (grid["bpm"], round(grid["first"] * rate))  # BeatGrid positions are frames, not samples
        if tid in gridded:
            wrote = gridded[tid]
            if wrote and "first_s" in wrote:  # recorded before 0.6.0: seconds
                wrote = {"bpm": wrote["bpm"], "first": round(wrote["first_s"] * rate)}
            if own_locked and now == wrote and (round(new[0], 6), new[1]) != (now["bpm"], now["first"]):
                out.append((tid, *new))
        elif not lock:
            out.append((tid, *new))
    return out


def status(con, folder: Path, parked=()) -> dict:
    """Where every track stands, for the dashboard page. Reads only. `parked`: Cratekeeper's
    parked crates (host.hidden), where REVIEW_CRATE is while performance mode keeps it out of Mixxx."""
    from cratekeeper_cue_guess.baseline import MARKED
    guesses = read_json(folder / "guesses.json", {})
    written = set(read_json(folder / "written.json", []))
    counts = db.hot_cue_counts(con)
    review = {t: p for c in review_crates(con) for t, p in db.crate_members(con, c).items()}
    hidden = not review and any(is_review_crate(d["name"]) for d in parked)
    if hidden:
        review = {t: db.track_path(con, t) for d in parked if is_review_crate(d["name"]) for t in d["tracks"]}
    bpm = dict(con.execute("SELECT id, bpm FROM library WHERE mixxx_deleted = 0"))
    uncued = [t for t, n in counts.items() if not n and t not in written]
    guessed = {t for (t,) in con.execute("SELECT DISTINCT track_id FROM cues WHERE hotcue >= 0 AND label = ?", (GUESS_LABEL,))}
    djay = {t for (t,) in con.execute("SELECT DISTINCT track_id FROM cues WHERE hotcue >= 0 AND label = ?", (DJAY_LABEL,))}
    return {
        "waiting": len(writable(con, guesses, written)),
        "in review": len(review),
        "approved, not recolored yet": len(guessed - set(review)),
        "done (left the crate)": len(written - set(review)),
        "to guess": sum(1 for t in uncued if (bpm.get(t) or 0) > 0 and str(t) not in guesses),
        "need analysis in Mixxx first": sum(1 for t in uncued if not (bpm.get(t) or 0) > 0),
        "marked": sum(1 for t, n in counts.items() if n >= MARKED and t not in guessed | djay | set(review)),  # as baseline.marked_tracks
        "review list": sorted(review.items()),
        "review hidden": hidden,
    }


def apply_review(ctx, folder: Path | None = None, own_locked: bool = False) -> tuple[int, int]:
    """Move re-guessed cues (moves) and write Beat This grids, BPM locked (grid_writes), on tracks in REVIEW_CRATE.
    Needs Cratekeeper's `crate_tracks` claim (0.13.0 on), which this mod holds: its session runs it at every
    launch. own_locked: also refresh grids this mod wrote and locked, untouched since; only in a session with
    Cratekeeper's `tracks` (crate_tracks never writes over a lock): cratesync's scripts/apply_cue_guess.py.
    Returns (tracks moved, grids written)."""
    folder = folder or state_folder()
    guesses = read_json(folder / "guesses.json", {})
    gridded = read_gridded(folder, guesses)
    con = ctx.con
    review = in_review(con)
    moved, grids = moves(con, guesses, review), grid_writes(con, guesses, review, gridded, own_locked)
    if not moved and not grids:
        return 0, 0
    with ctx.write():
        for tid, ops in moved:
            for what, cid, value in ops:
                (ctx.set_cue_position if what == "position" else ctx.set_cue_length)(cid, value)
        for tid, bpm, first in grids:
            ctx.set_bpm(tid, bpm)
            beats, = con.execute("SELECT beats FROM library WHERE id = ?", (tid,)).fetchone()
            ctx.set_beats(tid, db.map_beat_frames(beats, "BeatGrid-2.0", lambda _: first))
            ctx.set_bpm_lock(tid)  # else Mixxx's next beat analysis may replace it
    if not ctx.dry_run:
        write_json(folder / "gridded.json", {str(t): v for t, v in sorted(
            {**gridded, **{tid: {"bpm": round(bpm, 6), "first": first} for tid, bpm, first in grids}}.items())})
    return len(moved), len(grids)


class CueGuess:
    name, version = "cue-guess", "0.9.2"
    # crate_tracks (Cratekeeper 0.13.0): cues and grids of tracks in review crates only; `tracks` is cratesync's
    owns = Owns(crate_prefixes=frozenset(REVIEW_PREFIXES), new_cues=True, crate_tracks=True)

    def __init__(self, folder: Path | None = None):
        self._folder = folder  # tests pass one; otherwise Cratekeeper's state folder

    def session(self, ctx) -> None:
        folder = self._folder or state_folder()
        guesses = read_json(folder / "guesses.json", {})
        written = set(read_json(folder / "written.json", []))
        con = ctx.con
        review = in_review(con)
        approved = [cue for cue, tid in con.execute(
            "SELECT id, track_id FROM cues WHERE hotcue >= 0 AND label = ?", (GUESS_LABEL,)) if tid not in review]
        new = writable(con, guesses, written)
        markers = marker_writes(con, guesses, review | {tid for tid, _ in new})  # never on a track you approved
        if approved or new or markers:
            self._write(ctx, folder, written, approved, new, markers, guesses)
        apply_review(ctx, folder)  # after the tracks above went into REVIEW_CRATE: they get their grids too

    @staticmethod
    def _write(ctx, folder, written, approved, new, markers, guesses) -> None:
        with ctx.write():
            for cue in approved:
                ctx.set_cue_look(cue, APPROVED_COLOR, "")
            for tid, cues in new:
                ctx.add_hot_cues(tid, cues)
                g = guesses[str(tid)]  # "crate": the review crate it was guessed for (--to, or --crate on one)
                ctx.add_to_crate(g.get("crate") or (NEW_MIX_REVIEW if g.get("new_mix") else REVIEW_CRATE), tid)
            for tid, kind, pos in markers:
                (ctx.set_intro_end if kind == "intro" else ctx.set_outro_start)(tid, pos)
        if not ctx.dry_run:
            write_json(folder / "written.json", sorted(written | {tid for tid, _ in new}))
            # written once: cleared by hand later, it stays cleared. A list, not any(): that stops at the first
            if [guesses[str(tid)].pop("new_mix", None) for tid, _ in new].count(True):
                write_json(folder / "guesses.json", guesses)

    def performance_hide(self, con):
        """Cratekeeper's performance mode keeps the review crates out of Mixxx: reviewing is maintenance work."""
        return set(review_crates(con)), set()

    def page(self):
        from cratekeeper.host import load_config
        from cratekeeper_cue_guess.page import Page  # PySide6 only when the dashboard opens
        return Page(load_config().mixxx_db, self._folder or state_folder())


mod = CueGuess()

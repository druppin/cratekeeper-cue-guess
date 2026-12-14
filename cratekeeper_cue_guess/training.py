"""Training data you can share: the feature rows the models learn from, with no audio, file
paths or track names in them.

    python -m cratekeeper_cue_guess.training             # export your marked tracks as the shipped default
    python -m cratekeeper_cue_guess.training --out mine.npz

The package ships default.npz, made this way from the author's library, so a new install can
guess before you've marked any tracks. `guess --model` picks what the models learn from:
  default  the shipped rows only (fast: no marked tracks to analyse)
  build    the shipped rows plus your marked tracks
  scratch  your marked tracks only

Rows, not a fitted model: a pickled scikit-learn model only loads in the version that made it,
and loading a pickle runs code. Fitting from rows takes seconds.
"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cratekeeper_cue_guess import baseline as b, markers, ranker
from cratekeeper import db, host

DEFAULT = Path(__file__).with_name("default.npz")
MODES = ("default", "build", "scratch")
KINDS = ("drop", "intro", "outro")


def rows(tracks: list[dict]) -> dict:
    """kind -> (X, y), from markers.prepare results that have drop candidates."""
    drop = (np.vstack([np.zeros((0, len(ranker.FEATURES)))] + [t["X"] for t in tracks]),
            np.concatenate([np.zeros(0)] + [t["y"] for t in tracks]))
    return {"drop": drop, **{n: markers.training_rows(tracks, n) for n in ("intro", "outro")},
            "layout": ranker.layout_rows(tracks), "tracks": len(tracks)}


def save(path: Path, r: dict) -> None:
    F, y, w = r["layout"]
    np.savez_compressed(path, features=np.array(ranker.FEATURES), layout_features=np.array(ranker.LAYOUT_FEATURES),
                        tracks=r["tracks"], layout_X=F.astype(np.float32), layout_y=y.astype(np.uint8),
                        layout_w=w.astype(np.float32),
                        **{f"{k}_X": r[k][0].astype(np.float32) for k in KINDS},
                        **{f"{k}_y": r[k][1].astype(np.uint8) for k in KINDS})


def load(path: Path | None = None) -> dict:
    path = path or DEFAULT
    with np.load(path) as f:  # allow_pickle stays off: the file is data only
        if tuple(f["features"]) != ranker.FEATURES or "layout_features" not in f.files \
                or tuple(f["layout_features"]) != ranker.LAYOUT_FEATURES:
            raise ValueError(f"{path} was made with other features than this version computes; export it again")
        return {**{k: (f[f"{k}_X"].astype(float), f[f"{k}_y"].astype(float)) for k in KINDS},
                "layout": tuple(f[f"layout_{k}"].astype(float) for k in "Xyw"), "tracks": int(f["tracks"])}


def merge(a: dict, c: dict) -> dict:
    return {**{k: (np.vstack([a[k][0], c[k][0]]), np.concatenate([a[k][1], c[k][1]])) for k in KINDS},
            "layout": (np.vstack([a["layout"][0], c["layout"][0]]), *(np.concatenate([a["layout"][i], c["layout"][i]]) for i in (1, 2))),
            "tracks": a["tracks"] + c["tracks"]}


def fit(r: dict):
    """The drop ranker, the intro/outro models and the layout classifier, from rows."""
    return ranker.fit(*r["drop"]), {n: markers.fit_rows(*r[n]) for n in ("intro", "outro")}, ranker.fit_layout(*r["layout"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export your marked tracks' training rows (no audio or names)")
    ap.add_argument("--db", help="a copy of mixxxdb.sqlite (default: Cratekeeper's newest backup)")
    ap.add_argument("--out", default=str(DEFAULT), help=f"where to write (default: the shipped {DEFAULT.name})")
    ap.add_argument("-j", "--jobs", type=int, default=3, help="worker processes (default 3)")
    args = ap.parse_args(argv)
    cfg = host.load_config()
    path = Path(args.db).expanduser() if args.db else b.newest_backup(cfg)
    if path.resolve() == cfg.mixxx_db.resolve():
        sys.exit("That's Mixxx's live database; pass a copy (Cratekeeper's backups are copies)")
    con = db.connect(path)
    try:
        tracks = markers.marked_tracks(con)
    finally:
        con.close()
    print(f"Database: {path}\nAnalysing {len(tracks)} marked tracks")
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(markers.prepare, tracks, chunksize=4))
    print("".join(f"  skipped {n}: {why}\n" for why, n in Counter(r["skip"] for r in results if "skip" in r).items()), end="")
    r = rows([t for t in results if "skip" not in t and len(t["y"])])
    if not r["tracks"]:
        sys.exit("No marked track could be analysed")
    save(Path(args.out), r)
    print(f"Wrote {args.out}: {r['tracks']} tracks, " + ", ".join(f"{len(r[k][1])} {k} rows" for k in KINDS))
    return 0


if __name__ == "__main__":
    sys.exit(main())

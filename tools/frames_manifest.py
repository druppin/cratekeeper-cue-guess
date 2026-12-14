"""The list tools/gpu_frames.py works from: every library track with a readable file and no Beat This output
cached yet, as the cache name the laptop looks for, the path under the music folder, and the audio's length.

    uv run python tools/frames_manifest.py manifest.tsv            # Cratekeeper's newest backup
    uv run python tools/frames_manifest.py manifest.tsv --db copy.sqlite --root ~/Music/cratesync

Reads only. Tracks outside --root (default: the folder all tracks share) are left out.
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

from cratekeeper_cue_guess import baseline as b, state_folder
from cratekeeper import db, host


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--db", help="a copy of mixxxdb.sqlite (default: Cratekeeper's newest backup)")
    ap.add_argument("--root", help="the music folder the other machine has as its own (default: the folder all tracks share)")
    args = ap.parse_args(argv)
    path = Path(args.db).expanduser() if args.db else b.newest_backup(host.load_config())
    con = db.connect(path)
    try:
        tracks = [(tid, db.track_path(con, tid)) for (tid,) in con.execute("SELECT id FROM library WHERE mixxx_deleted = 0")]
    finally:
        con.close()
    tracks = [(t, p) for t, p in tracks if p and Path(p).is_file()]
    root = Path(args.root).expanduser() if args.root else Path(os.path.commonpath([p for _, p in tracks]))
    cache = state_folder() / "beat-this-frames"
    have = set(os.listdir(cache)) if cache.is_dir() else set()
    lines, skipped = [], Counter()
    for tid, p in tracks:
        name = f"{tid}-{Path(p).stat().st_size}.npz"  # as baseline.neural_frames names it
        if name in have:
            skipped["cached already"] += 1
        elif not Path(p).is_relative_to(root):
            skipped[f"outside {root}"] += 1
        else:
            try:
                lines.append(f"{name}\t{Path(p).relative_to(root).as_posix()}\t{sf.info(p).frames}")
            except Exception:
                skipped["unreadable here"] += 1
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{path}\n{len(lines)} tracks to run, under {root}" + "".join(f"\n  {n} {why}" for why, n in skipped.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

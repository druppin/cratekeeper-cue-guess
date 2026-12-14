# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["beat-this>=1.1.0", "torch>=2", "torchaudio", "soundfile", "numpy"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu124" }
# torchaudio = { index = "pytorch-cu124" }
#
# [[tool.uv.index]]
# name = "pytorch-cu124"
# url = "https://download.pytorch.org/whl/cu124"
# explicit = true
# ///
"""Beat This on another machine's GPU, for the laptop's cache (baseline.neural_frames).

    uv run gpu_frames.py manifest.tsv D:/Music out/

manifest.tsv (from tools/frames_manifest.py): one line per track, tab-separated: the cache file to write
(<track id>-<file bytes>.npz, the name the laptop looks for), the file's path under the music folder, and its
length in samples. Files here can differ in their tags (so in bytes), not in their audio: a file whose length
doesn't match is skipped, never cached under the laptop's name. Writes out/<name>, like neural_frames
(float16 logits, 50 per second); a file already there is skipped, so a stopped run resumes.
"""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from beat_this.inference import Audio2Frames


def main(manifest: str, music: str, out: str) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles: a name with ’ or é must not stop the run
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Beat This on {torch.cuda.get_device_name(0) if device == 'cuda' else 'the CPU'}", flush=True)
    model = Audio2Frames("final0", device=device)
    rows = [line.rstrip("\n").split("\t") for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    Path(out).mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    start = time.time()
    for n, (name, rel, length) in enumerate(rows, 1):
        target = Path(out) / name
        path = Path(music) / rel
        if target.exists():
            continue
        try:
            if sf.info(str(path)).frames != int(length):
                raise ValueError("audio length differs from the laptop's file")
            x, sr = sf.read(str(path), dtype="float32", always_2d=True)
            with torch.inference_mode():
                beat, down = (v.float().cpu().numpy() for v in model(x.mean(axis=1), sr))
        except Exception as e:  # missing here, unreadable, or not the same audio
            skipped += 1
            print(f"skip {rel}: {e}", flush=True)
            continue
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, beat=beat.astype(np.float16), downbeat=down.astype(np.float16))
        tmp.replace(target)  # whole file or nothing
        done += 1
        if done % 25 == 0:
            print(f"{n}/{len(rows)}: {done} done, {skipped} skipped, {done / (time.time() - start):.1f} tracks/s", flush=True)
    print(f"Done: {done} written, {skipped} skipped, {len(rows) - done - skipped} already there", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))

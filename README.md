# cratekeeper-cue-guess

A [Cratekeeper](https://github.com/druppin/cratekeeper) mod that guesses where you'd put
hot cues, based on the hot cues you've already set.

Status: **writes guessed hot cues for you to review** (2026-11-14).

Needs Mixxx 2.5.6 or 2.6.1 and [Cratekeeper](https://github.com/druppin/cratekeeper) 0.13.0, on Linux
(Cratekeeper's macOS and Windows support is still being tested). Install it into the same
environment as Cratekeeper:

```
pip install "cratekeeper-cue-guess @ git+https://github.com/druppin/cratekeeper-cue-guess@v0.9.2"
```

The next `python -m cratekeeper launch` runs it. The commands below are shown with
`uv run` from a clone; with pip, drop `uv run`.

## Guessed cues, and approving them

1. `uv run python -m cratekeeper_cue_guess.guess` trains the ranker (below) and guesses 4 hot cues
   for every track with none: 2 drops, each with a cue 8 bars before it, on pads 1-4 in time order. It reads a copy of the database and your audio, and writes only
   `<Cratekeeper state_dir>/cue-guess/guesses.json`. Options: `--model` (see "What it learns from"),
   `--limit N`, `-j N` (default 3), `--db`, and:
   - `--grid beat-this-fit`: guess on the fitted Beat This grid (see "Baseline check"; needs
     `uv sync --extra beats --extra dbn`), and have the mod write that grid too (step 2).
   - `--redo-review`: guess again the tracks in Cues: review whose 4 guessed cues you haven't
     touched (still labelled `guess`, still where they were written); the mod moves them. With
     `--grid beat-this-fit` it also fits again the grids of the other tracks in review (cues you've
     set are left alone), where the grid is still the one the mod wrote or Mixxx's one the guess saw.
   - `--crate NAME`: guess only that crate's tracks with no hot cues, whether guessed before or
     not: a file that's now another mix of the song, its old cues cleared (cratesync's `_extended`).
     Those go to their own crate, **Cues: review new mix**, so you can work through them apart;
     approving one is the same (take it out of that crate). A crate that is a review crate itself
     (below) keeps its tracks: `--crate "Cue timing: new method"` guesses them where they are.
   - `--track ID_OR_PATH` (repeatable): guess just these tracks (a library id or a file path),
     wherever they stand. One guessed before is guessed again (and written again if you cleared
     its cues); one in review whose guessed cues you haven't touched has them moved, as
     `--redo-review` does; one with hot cues of yours is guessed, but the guess waits until you
     clear them in Mixxx (the mod never touches your cues). One with no BPM, blues or swing, or
     a missing file is refused, saying why.
   - `--to NAME`: the review crate this run's guesses go to (default **Cues: review**). A name
     without `Cues:` or `Cue timing:` gets `Cues: ` in front (`--to "my tests"` is **Cues: my
     tests**), and a crate that doesn't exist yet is made at the launch. It's a review crate like
     any other (below): taking a track out approves it.
2. At the next Cratekeeper launch (Mixxx closed), the mod writes them into Mixxx: hot cues colored
   **blue** (`0x0044FF`) and labelled `guess`, and the track goes into the crate **Cues: review**.
   A track that has any hot cues is never written to, nor is one whose file changed since the
   guess.
   On tracks in Cues: review it also sets Mixxx's **intro end** and **outro start**, where you
   haven't set them (see "Intro and outro" below).
   A re-guessed track (`--redo-review`) has its 4 cues moved to the new guess, and its intro end
   and outro start too where they're still at the old guess. A guess made with `--grid
   beat-this-fit` also writes its **beat grid** (BPM, first beat on a bar start) on tracks in
   Cues: review whose grid is Mixxx's own analysis, unlocked and unchanged since the guess; then it
   locks the BPM, so Mixxx's next analysis can't replace it. A grid you locked, changed, or
   imported from djay is never touched. A grid is fitted at a whole BPM where it stands for one
   (Mixxx's when close), and isn't written at all when Beat This's beats don't sit on a straight
   grid: a tempo that changes, or a file that skips (the guess lists those, worth a listen). Since
   0.6.0 (Cratekeeper 0.13.0) the mod does both at launch, with Cratekeeper's `crate_tracks`: only
   on tracks in Cues: review, never over a locked BPM. Refreshing a grid it wrote and locked
   earlier, that you haven't changed since, needs cratesync's `scripts/apply_cue_guess.py`.
   `cue-guess/gridded.json` lists the grids it wrote, so those locks can be told from yours.
   For a DnB track Mixxx read at half tempo, that grid is at the real tempo (e.g. 87 -> 174 BPM).
3. Check the cues (and intro/outro) in Mixxx and fix any that are wrong. Then **remove the track from Cues:
   review**: that's the approval. At the next launch the mod turns its `guess` cues orange
   (`0xFF8000`, your usual color) and clears the label, so blue on a deck always means "not
   checked yet".
The Cratekeeper dashboard (`python -m cratekeeper dashboard`) has a **cue-guess** tab: a row of
counts in the order a track moves through (not guessed, written at the next launch, in review,
turns orange at the next launch, done); a **Guess cues** panel that runs step 1, with what to
learn from, an optional batch size or **Pick tracks…**, the **Review crate** to put guesses in,
a Stop button, a progress bar and the command's output; and the tracks in review (every review crate).
**Pick tracks…** opens a browser laid out like Mixxx's library: your crates on the left, a search
box (`Ctrl+F`; every word must match artist, title, album or genre), and a sortable table. Tracks
that can't be guessed are greyed out; picking ones that already have cues or a guess asks first.

![The cue-guess dashboard tab: counts per stage, the Guess cues panel and the review list](docs/dashboard.png)

(The tracks shown are made up.)

**Review crates.** Every crate whose name starts with `Cues:` or `Cue timing:` is a review crate, as
Cues: review is: blue `guess` cues on a track in one stay unapproved, taking the track out approves
them, and no track in one is ever training data (under review, kept as examples, or held out to test
the guesser on). Cues you set yourself in those crates are never touched.

In Cratekeeper's **performance mode** (0.8.0 on), the review crates are
kept out of Mixxx: reviewing is maintenance work. Switch to maintenance mode to review; the
dashboard tab still counts the crate's tracks while it's hidden.

4. Don't want them? Delete the cues. The mod lists every track it wrote to
   (`cue-guess/written.json`) and never guesses one twice.

Other tools that count tracks with hot cues should skip tracks in Cues: review: their cues
are guesses until you approve them. The mod claims `Owns(crate_prefixes={"Cues:", "Cue timing:"}, new_cues=True, crate_tracks=True)`
in Cratekeeper. `new_cues` lets it add hot cues to tracks with none and change cue colors and labels.
It doesn't claim `tracks` (one mod at most, and cratesync's: 0.5.0 claimed it, and Cratekeeper
skipped both mods). `crate_tracks` (Cratekeeper 0.13.0, any number of mods) covers what it needs:
moving cues and writing grids, on tracks in its own crate, never over a locked BPM.
For Cratekeeper to run it, install this package in the environment that runs
`python -m cratekeeper launch`.

## What it learns from

The package ships `cratekeeper_cue_guess/default.npz`: the feature rows and labels the models learn
from, exported from the author's marked tracks. It holds numbers only: no audio, file paths or
track names. So a new install can guess before you've set any hot cues. `--model` (or "Learn
from" in the dashboard) picks:

- `default`: the shipped rows only. Fastest: no marked tracks to analyse.
- `build` (the default): the shipped rows plus your marked tracks (4+ hot cues; not a track with any
  cue labelled `djay`, nor blues or swing, which are never guessed either), so the
  guesses lean further toward your style the more tracks you mark.
- `scratch`: your marked tracks only. Best once you have a few hundred.

The shipped rows teach the author's patterns: a build cue 8 bars before each drop.

Rows rather than a fitted model: a pickled scikit-learn model only loads in the version that
made it, and loading a pickle runs code. Fitting from rows takes seconds. To share your own:

```
uv run python -m cratekeeper_cue_guess.training --out mine.npz   # default --out: the shipped default.npz
```

A rows file made with a different feature list is refused; export it again after changing
`ranker.FEATURES`.

### Checking your marked tracks

Your cues are what it learns from, so a wrong one costs. The audit lists the suspect ones, for checking by hand:

```
uv run --extra beats --extra dbn python -m cratekeeper_cue_guess.audit           # report only
uv run --extra beats --extra dbn python -m cratekeeper_cue_guess.audit --write   # and fill the _audit crates (Mixxx closed)
```

- `_audit: builds not 8 bars`: not 4 cues, or a build cue not 8 bars (at the real tempo) before its drop.
- `_audit: cues off the beat`: a cue over 0.1 beat off Mixxx's grid.
- `_audit: grid off`: Mixxx's grid and a grid fitted to Beat This's beats are over 0.1 beat apart on
  10%+ of beats (only tracks whose Beat This frames are cached, by a `--grid beat-this-fit` run).

Each `--write` refills the crates. On 631 marked tracks (2026-12-15): 26, 19 and 60.

## Baseline check

```
uv run python -m cratekeeper_cue_guess.baseline           # Cratekeeper's newest database backup
uv run python -m cratekeeper_cue_guess.baseline --db ~/copy-of-mixxxdb.sqlite -v --limit 20
uv run python -m cratekeeper_cue_guess.baseline --db copy.sqlite --remap /home/me/Music=/mnt/music  # another machine's library copy
```

It reads a copy of `mixxxdb.sqlite` (it refuses the live one) and your audio files, and
writes nothing. For each marked track (4+ hot cues) with a BPM in Mixxx:

1. **Beat grid:** Mixxx's BPM, with the phase taken from kick-drum onsets. (Mixxx's own
   beatgrid blob isn't read: its format isn't verified yet.) Or, with `--grid beat-this`,
   every beat as the [Beat This](https://github.com/CPJKU/beat_this) model (MIT) hears it,
   tempo changes included. That needs the optional extra, CPU-only PyTorch (about 1 GB):
   `uv sync --extra beats`. The first run downloads the model (about 80 MB).
   `--grid beat-this-dbn` keeps only the beats that form a steady pulse (madmom's DBN:
   `uv sync --extra beats --extra dbn`), and `--grid beat-this-fit` fits one straight grid
   to those, at Mixxx's tempo if they run at half or double it, with phrases starting on bar starts,
   shifted 10 ms later (it ran that early against grids you've set).
   On 956 tracks (2026-12-12), cues on the phrase grid: Mixxx's BPM with kick phase 40%, beat-this-fit 45%.
   Against the grids stored in Mixxx (2026-12-14, 972 tracks): where you've locked the BPM or the
   grid came from djay, beat-this-fit has the same tempo on 94-97% of tracks, 8 ms from your beats
   (median). Where the grid is Mixxx's unlocked first analysis, only 48% of your cues sit on it, and
   more sit on beat-this-fit than on Mixxx's grid (63% vs 55% within a tenth of a beat).
2. **Phrase grid:** every 8 bars, at the offset where the track changes the most.
3. **Change:** how different loudness and bass are in the 8 bars before and after a point.
4. **Rules, no training:** "top 4" biggest changes, and "start + top 3".

The report shows what share of your cues sit on the beat grid and on the phrase grid (the most
any phrase-based picker could reach), and what share each rule hits within a beat and within
a bar. A trained model has to beat these numbers to be worth building.

Audio goes through libsndfile (WAV, FLAC, MP3, OGG). Other formats, such as M4A, are skipped
and counted.

## Intro and outro

`uv run python -m cratekeeper_cue_guess.markers` scores it. On marked tracks you set the intro end and
outro start almost always (418 and 411 of 438, 2026-11-14), on 8-bar steps from your cues: the
intro end on your first hot cue or 8-24 bars before it, the outro start 8-48 bars after your
last. So the candidates are those steps from the guessed first and last cue, and a
gradient-boosting model (the drop ranker's per-beat features, plus how many phrases away)
picks one of each. Scored 3x5-fold by track (about 380 tracks, 2026-11-14), within a beat:
intro end 50%, outro start 47% from guessed cues; 66% and 63% from your real cues, against 34%
and 32% for a fixed rule (8 bars before the first cue, 16 after the last). The mod writes them only where the marker isn't set, only on tracks in
Cues: review, and never changes one you set (Cratekeeper refuses it).

Mixxx's rows, worked out from the library: intro type 6, start
`position`, end `position + length` (length 0 = no end); outro type 7, `position` -1 with the
end in `length` when no start is set, else start `position`, end `position + length`.
**Not checked yet: that Mixxx shows markers written this way.** Look at one track in Mixxx
after the first launch that writes them.

## Trained ranker

```
uv run python -m cratekeeper_cue_guess.ranker             # same --db / --limit / -j options
```

Learns which rises in a track you cue as drops. Candidates are the beats where loudness and
bass rise most within 2 bars either side, plus every 8-bar phrase start (the phrase phase is the
one where the 1-bar change, the rise, and novelty over 2 and 8 bars add up highest, on a bar start when
the grid knows them; on 2026-12-14 that put 73% of your cues on it, against 66% for the 1-bar change
alone and 82% for the best phase per track). Each gets a few features (how big the rise is over 1
and 8 bars, compared with the track's biggest, where it sits in the track, loudness before and
after, fit to the phrase grid, whether there's another big rise 16-32 bars away; and from a
mel spectrogram and chroma, novelty, timbre change and harmony change across it). A
gradient-boosting model (scikit-learn) scores them. The guess is the 2 best candidates 16+ bars
apart, each with a cue 8 bars before it.

It's scored with 5-fold cross-validation by track, repeated over 5 different splits, so every
track is guessed by a model that never saw it, next to the baseline's "2 drops" rule. On the
library (about 400-430 tracks, 2026-11-14): **55-56%** of hot cues within a beat (64% within a
bar), against 42% (52%) for the rule. About 81% of drop cues sit within a beat of a candidate.
With the new phrase phase (972 tracks, folds by artist, 2026-12-14): **59%** within a beat on
Mixxx's BPM grid (was 56%), **60%** on `--grid beat-this-fit` (was 58%); the 95% range of the
gain on beat-this-fit is +1.4 to +3.6 points.

Your cue layouts (972 tracks, 2026-12-14): build, drop / build, drop on 63% of tracks; 4 separate
cues, all 8+ bars apart, on 21% (53% of DnB, 3% of house), where the 2 build guesses can hardly hit.
Until 0.8.0 a second classifier read each track and guessed 4 separate drops instead where it expected
them to hit more (+1.7 points, mostly DnB, 2026-12-14). Removed 2026-12-15: the 4-drop layout was wrong
too often in review, and every guess is now the same build, drop / build, drop. Choosing the pair of drops from the top 4 by how
alike they sound didn't help (+0.1).
Analysis reads each file twice (once for loudness and bass, once for the mel spectrogram).
`guess` and `training` keep each marked track's analysis in `<state_dir>/cue-guess/prepared` (about 0.1 MB a
track), redone only when the file, its BPM, cues, markers, genre or grid, or the feature code changes: a
guess run on 563 marked tracks took 20 minutes to train with an empty cache, 1 minute with a full one.

Tried and not kept (same tracks, averaged over splits):
- Mixxx's own beatgrid (decoded from the `beats` blob): 94% of cues sit on it against 83% on
  this script's grid, but the score didn't move.
- Every beat as a candidate; picking the best-scoring pair of drops; stricter labels; wider
  drop spacing; bigger or smaller models: all the same or worse.
- Mid and high frequency bands as features: +0.4 points, within the noise between splits.
- Spectrogram models (2026-11-14): an MLP on a 16-bar mel patch around each candidate (46% alone),
  a small CNN on the same patch (51% alone; 54.7% blended 50/50 with gradient boosting), and the
  MLP's score as an extra feature (no gain). How alike the sections after two candidates sound
  (repetition) didn't help either.
- Each feature compared with the rest of its track, features of the build 8 bars earlier, and
  weighting every track equally in training: all within ±0.7 points of the shipped version.

It writes nothing and saves no model yet; that comes with writing cues into Mixxx.

## Tests

`uv run python -m unittest discover tests` uses a synthetic track and a throwaway database
(`cratekeeper.testing.make_db`), never a real library.

## License

Copyright (C) 2026 druppin. Free software under the GNU General Public License as published
by the Free Software Foundation, either version 2 of the License or (at your option) any
later version, like Cratekeeper and Mixxx. It comes with no warranty. The full text is in
`LICENSE`.

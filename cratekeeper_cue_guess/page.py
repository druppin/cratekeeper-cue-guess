"""The mod's dashboard tab: where guessed cues stand, a Guess cues panel (what the models learn
from, how many tracks) and the tracks waiting for your review. Reads the database only;
writing guesses into Mixxx stays with Cratekeeper launch (Mixxx closed)."""
import sys

from PySide6.QtCore import QProcess, Qt, QTimer
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (QComboBox, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QListWidget, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from cratekeeper import db

import cratekeeper_cue_guess as cg
from cratekeeper_cue_guess import training

REFRESH_S = 5
# status key, tile caption, tooltip; left to right, the way a track moves through
STAGES = (("to guess", "Not guessed yet", "Tracks with no hot cues and a BPM: the Guess cues button guesses these."),
          ("waiting", "Written at the next launch", "Guessed; the next Cratekeeper launch (Mixxx closed) writes them as blue cues."),
          ("in review", f"In '{cg.REVIEW_CRATE}'", "Blue guessed cues, waiting for you to check them in Mixxx."),
          ("approved, not recolored yet", "Turn orange at the next launch", "You approved these; the next launch recolors their cues."),
          ("done (left the crate)", "Done", "Guessed, written and approved."))
MODES = {"build": ("Shipped model + my marked tracks",
                   "Learns from the shipped rows ({shipped}) and your {marked} marked tracks. "
                   "Analysing your tracks takes a few minutes per 400."),
         "default": ("Shipped model only",
                     "Learns from the shipped rows ({shipped}) only. Fastest, and works before you've marked any tracks."),
         "scratch": ("Only my marked tracks",
                     "Learns from your {marked} marked tracks (4+ hot cues) only, so guesses follow your style alone. "
                     "Best with a few hundred.")}
_HOW = (f"Guessed cues are blue and labelled '{cg.GUESS_LABEL}'. In Mixxx, check each track below, fix any "
        f"wrong cues, then remove it from '{cg.REVIEW_CRATE}': that approves it. The next launch turns its cues orange.")


def _parked():
    """Cratekeeper's parked crates (performance mode), or none on a Cratekeeper without the modes."""
    from cratekeeper import host
    try:
        return list(host.hidden(host.load_config())["parked"].values())
    except Exception:  # no host.hidden (Cratekeeper before the modes), or an unreadable file: show what the db has
        return []


def _tile(caption: str, tip: str) -> tuple[QFrame, QLabel]:
    frame = QFrame(frameShape=QFrame.Shape.StyledPanel, toolTip=tip)
    value = QLabel("-", alignment=Qt.AlignmentFlag.AlignCenter)
    font = QFont(value.font())
    font.setPointSizeF(font.pointSizeF() * 2)
    font.setBold(True)
    value.setFont(font)
    text = QLabel(caption, alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
    box = QVBoxLayout(frame)
    box.addWidget(value)
    box.addWidget(text)
    frame.setAccessibleName(caption)
    return frame, value


class Page(QWidget):
    def __init__(self, db_path, folder):
        super().__init__()
        self._db_path, self._folder = db_path, folder
        self._marked = 0
        try:
            self._shipped = f"{training.load()['tracks']} tracks"
        except Exception as e:  # missing or from other features: only "scratch" can run
            self._shipped, self._shipped_error = None, str(e)

        self.error = QLabel(wordWrap=True, visible=False, frameShape=QFrame.Shape.StyledPanel, margin=6)
        self.error.setStyleSheet("font-weight: bold")
        tiles = QHBoxLayout()
        self._values = {}
        for key, caption, tip in STAGES:
            frame, self._values[key] = _tile(caption, tip)
            tiles.addWidget(frame)
        self.no_bpm = QLabel(wordWrap=True, visible=False)

        self.mode = QComboBox()
        self.mode.setAccessibleName("Learn from")
        for key, (label, _) in MODES.items():
            self.mode.addItem(label, key)
            if key != "scratch" and not self._shipped:
                self.mode.model().item(self.mode.count() - 1).setEnabled(False)
        saved = cg.read_json(folder / "settings.json", {}).get("model", "build" if self._shipped else "scratch")
        self.mode.setCurrentIndex(max(self.mode.findData(saved), 0))
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.mode_help = QLabel(wordWrap=True)
        self.limit = QSpinBox(minimum=0, maximum=5000, value=0)
        self.limit.setSpecialValueText("All")  # shown at 0
        self.limit.setAccessibleName("Guess at most this many tracks")
        self.run_button = QPushButton("Guess cues")
        self.run_button.setDefault(True)
        self.run_button.clicked.connect(self._run_or_stop)
        form = QFormLayout()
        form.addRow("Learn from:", self.mode)
        form.addRow("", self.mode_help)
        run_row = QHBoxLayout()
        run_row.addWidget(self.limit)
        run_row.addStretch()
        run_row.addWidget(self.run_button)
        form.addRow("Tracks to guess:", run_row)
        self.output = QPlainTextEdit(readOnly=True)
        self.output.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.output.setAccessibleName("Guess command output")
        self.output.setPlaceholderText("Output shows here. Guessing reads the audio of each track to guess "
                                       "(and of your marked tracks, unless you learn from the shipped model only).")
        guess_box = QGroupBox("Guess cues")
        g = QVBoxLayout(guess_box)
        g.addLayout(form)
        g.addWidget(self.output, 1)

        how = QLabel(_HOW, wordWrap=True)
        self.list = QListWidget()
        self.list.setAccessibleName(cg.REVIEW_CRATE)
        self.list_box = QGroupBox()
        r = QVBoxLayout(self.list_box)
        r.addWidget(how)
        r.addWidget(self.list, 1)

        grid = QGridLayout(self)
        grid.addWidget(self.error, 0, 0, 1, 2)
        grid.addLayout(tiles, 1, 0, 1, 2)
        grid.addWidget(self.no_bpm, 2, 0, 1, 2)
        grid.addWidget(guess_box, 3, 0)
        grid.addWidget(self.list_box, 3, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        grid.setRowStretch(3, 1)

        self._proc = None
        self._timer = QTimer(self, interval=REFRESH_S * 1000, timeout=self.refresh)
        self._timer.start()
        self.refresh()

    def _say(self, error: str) -> None:
        self.error.setText(error)
        self.error.setVisible(bool(error))

    def _mode_changed(self) -> None:
        mode = self.mode.currentData()
        self.mode_help.setText(MODES[mode][1].format(shipped=self._shipped, marked=self._marked))
        cg.write_json(self._folder / "settings.json", {"model": mode})
        self._update_button()

    def _update_button(self) -> None:
        running = self._proc is not None
        self.run_button.setText("Stop" if running else "Guess cues")
        self.run_button.setEnabled(running or self.mode.currentData() != "scratch" or self._marked > 0)

    def refresh(self):
        try:
            con = db.connect(self._db_path)
            con.execute("PRAGMA busy_timeout = 0")
            try:
                st = cg.status(con, self._folder, _parked())
                ids = [tid for tid, _ in st["review list"]]
                names = {tid: f"{a or '?'} - {t or '?'}" for tid, a, t in con.execute(
                    f"SELECT id, artist, title FROM library WHERE id IN ({','.join('?' * len(ids))})", ids)}
            finally:
                con.close()
        except Exception as e:  # locked or missing database: say so, try again at the next refresh
            self._say(f"Can't read the database right now: {e}")
            return
        self._say("" if self._shipped else f"The shipped model can't be used ({self._shipped_error}); "
                                           "only your marked tracks can be learned from.")
        for key, label in self._values.items():
            label.setText(str(st[key]))
        n = st["need analysis in Mixxx first"]
        self.no_bpm.setText(f"{n} tracks with no hot cues have no BPM yet: analyse them in Mixxx so they can be guessed.")
        self.no_bpm.setVisible(n > 0)
        self._marked = st["marked"]
        self.mode_help.setText(MODES[self.mode.currentData()][1].format(shipped=self._shipped, marked=self._marked))
        self._update_button()
        wanted = sorted(names.get(tid, path) for tid, path in st["review list"])
        self.list_box.setTitle(f"In '{cg.REVIEW_CRATE}' ({len(wanted)})"
                               + (": hidden from Mixxx in performance mode" if st["review hidden"] else ""))
        if wanted != [self.list.item(i).text() for i in range(self.list.count())]:
            self.list.clear()
            self.list.addItems(wanted)

    def _run_or_stop(self):
        if self._proc is not None:
            self._proc.kill()
            return
        args = ["-m", "cratekeeper_cue_guess.guess", "-j", "3", "--model", self.mode.currentData()]
        args += ["--limit", str(self.limit.value())] if self.limit.value() else []
        self.output.clear()
        self._proc = QProcess(self)
        self._proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._proc.readyReadStandardOutput.connect(
            lambda: self.output.appendPlainText(bytes(self._proc.readAllStandardOutput()).decode(errors="replace").rstrip()))
        self._proc.finished.connect(self._done)
        self._proc.start(sys.executable, ["-u", "-W", "ignore::RuntimeWarning", *args])  # numpy nan warnings: noise here
        self.mode.setEnabled(False)
        self._update_button()

    def _done(self, code, status):
        stopped = status == QProcess.ExitStatus.CrashExit
        self._proc = None
        self.mode.setEnabled(True)
        self._update_button()
        self.output.appendPlainText("Stopped." if stopped else "Done." if code == 0 else f"Stopped with exit code {code}.")
        self.refresh()

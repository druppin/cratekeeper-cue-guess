"""Pick tracks to guess, laid out like Mixxx's library: crates on the left, a search box on top, a sortable table.
Reads the database only. Tracks that can't be guessed are greyed out; picking one that already has cues or a
guess asks first (sure())."""
from collections import Counter

from PySide6.QtCore import QSortFilterProxyModel, Qt
from PySide6.QtGui import QKeySequence, QShortcut, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QSplitter, QTableView, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from cratekeeper import db

import cratekeeper_cue_guess as cg
from cratekeeper_cue_guess.guess import STATES, track_states

COLUMNS = ("Artist", "Title", "Album", "Genre", "BPM", "Key", "Duration", "Cues")
SORT = Qt.ItemDataRole.UserRole  # what a column sorts by: numbers as numbers
TRACK = Qt.ItemDataRole.UserRole + 1  # the library id, on the first column


def sure(states: list[str]) -> list[str]:
    """What guessing tracks in these states would do, one line per kind, for the "are you sure" box. Empty: no need to ask."""
    n = Counter(states)
    return [line for line in (
        n["yours"] and f"{n['yours']} {'has' if n['yours'] == 1 else 'have'} your hot cues: they stay, and the guess waits "
                       "until you clear them in Mixxx.",
        n["review"] and f"{n['review']} {'is' if n['review'] == 1 else 'are'} in review with untouched guesses: those cues "
                        "move at the next launch.",
        n["guessed"] and f"{n['guessed']} {'was' if n['guessed'] == 1 else 'were'} guessed before: the new guess replaces it.")
        if line]


class _Filter(QSortFilterProxyModel):
    """Every word in the search box in one of artist, title, album or genre (as Mixxx's search), within the crate picked."""
    def __init__(self):
        super().__init__()
        self.words, self.ids = [], None
        self.setSortRole(SORT)

    def set(self, words=None, ids=...):
        self.words = self.words if words is None else words.lower().split()
        self.ids = self.ids if ids is ... else ids
        self.invalidateFilter()

    def filterAcceptsRow(self, row, parent):
        m = self.sourceModel()
        if self.ids is not None and m.item(row, 0).data(TRACK) not in self.ids:
            return False
        text = " ".join((m.item(row, c).text() for c in range(4))).lower()
        return all(w in text for w in self.words)


def _cell(text, sort=None) -> QStandardItem:
    item = QStandardItem(text)
    item.setData(text.lower() if sort is None else sort, SORT)
    item.setEditable(False)
    return item


class Browser(QDialog):
    def __init__(self, db_path, folder, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pick tracks to guess")
        self.resize(1200, 700)
        self.picked: list[tuple[int, str]] = []  # (id, "Artist - Title"), once accepted
        con = db.connect(db_path)
        con.execute("PRAGMA busy_timeout = 0")
        try:
            self._states = track_states(con, cg.read_json(folder / "guesses.json", {}),
                                        set(cg.read_json(folder / "written.json", [])))
            rows = con.execute("SELECT id, artist, title, album, genre, bpm, key, duration FROM library "
                               "WHERE mixxx_deleted = 0").fetchall()
            crates = db.crates(con)
            members = {}
            for cid, tid in con.execute("SELECT crate_id, track_id FROM crate_tracks"):
                members.setdefault(cid, set()).add(tid)
        finally:
            con.close()
        self._members = members

        self.model = QStandardItemModel(0, len(COLUMNS))
        self.model.setHorizontalHeaderLabels(COLUMNS)
        self._names = {}
        for tid, artist, title, album, genre, bpm, key, duration in rows:
            state = self._states[tid]
            d = duration or 0
            cells = [_cell(artist or ""), _cell(title or ""), _cell(album or ""), _cell(genre or ""),
                     _cell(f"{bpm:.1f}" if bpm else "", bpm or 0), _cell(key or ""),
                     _cell(f"{int(d // 60)}:{int(d % 60):02d}" if d else "", d), _cell(STATES.get(state, state))]
            cells[0].setData(tid, TRACK)
            if state not in STATES:  # greyed, can't be picked
                for c in cells:
                    c.setFlags(Qt.ItemFlag.NoItemFlags)
                    c.setToolTip(f"Can't be guessed: {state}")
            self.model.appendRow(cells)
            self._names[tid] = f"{artist or '?'} - {title or '?'}"

        self.filter = _Filter()
        self.filter.setSourceModel(self.model)
        self.table = QTableView(sortingEnabled=True)
        self.table.setModel(self.filter)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        for c, w in enumerate((190, 230, 150, 110, 55, 45, 65)):
            self.table.setColumnWidth(c, w)
        self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.table.setAccessibleName("Tracks")
        self.table.doubleClicked.connect(self.accept)
        self.table.selectionModel().selectionChanged.connect(self._selected)

        self.search = QLineEdit(placeholderText="Search", clearButtonEnabled=True)
        self.search.setAccessibleName("Search tracks")
        self.search.textChanged.connect(lambda t: self.filter.set(words=t))
        QShortcut(QKeySequence.StandardKey.Find, self, activated=self.search.setFocus)

        self.side = QTreeWidget(headerHidden=True)
        self.side.setAccessibleName("Library")
        tracks = QTreeWidgetItem(self.side, [f"Tracks ({len(rows)})"])
        heading = QTreeWidgetItem(self.side, ["Crates"])
        for cid, name, _, count in crates:
            QTreeWidgetItem(heading, [f"{name} ({count})"]).setData(0, TRACK, cid)
        heading.setExpanded(True)
        self.side.setCurrentItem(tracks)
        self.side.currentItemChanged.connect(self._crate)

        self.count = QLabel()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.ok = buttons.addButton("Guess these", QDialogButtonBox.ButtonRole.AcceptRole)
        self.ok.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        box = QWidget()
        right = QVBoxLayout(box)
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(self.search)
        right.addWidget(self.table, 1)
        split = QSplitter()
        split.addWidget(self.side)
        split.addWidget(box)
        split.setSizes([220, 980])
        bottom = QHBoxLayout()
        bottom.addWidget(self.count, 1)
        bottom.addWidget(buttons)
        layout = QVBoxLayout(self)
        layout.addWidget(split, 1)
        layout.addLayout(bottom)
        self._selected()
        self.search.setFocus()

    def _crate(self, item, _=None):
        cid = item.data(0, TRACK) if item else None
        self.filter.set(ids=self._members.get(cid, set()) if cid is not None else None)

    def _ids(self) -> list[int]:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self.filter.index(r, 0).data(TRACK) for r in rows]

    def _selected(self, *_):
        n = len(self._ids())
        self.count.setText(f"{n} selected · Shift/Ctrl-click for more · greyed: can't be guessed")
        self.ok.setEnabled(n > 0)

    def accept(self, *_):
        ids = self._ids()
        if not ids:
            return
        lines = sure([self._states[t] for t in ids])
        if lines:
            box = QMessageBox(QMessageBox.Icon.Question, "Guess again?",
                              f"Guess {'this track' if len(ids) == 1 else f'these {len(ids)} tracks'} anyway?",
                              parent=self)
            box.setInformativeText("\n".join(lines))
            anyway = box.addButton("Guess anyway", QMessageBox.ButtonRole.AcceptRole)
            box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Cancel))
            box.exec()
            if box.clickedButton() is not anyway:
                return
        self.picked = [(t, self._names[t]) for t in ids]
        super().accept()

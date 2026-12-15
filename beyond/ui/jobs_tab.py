"""Jobs & Undo inspector tab for the Beyond TranscriptDrawer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from beyond.ui.theme import HUD_BORDER, HUD_MUTED, HUD_SURFACE
from beyond.ui.undo_helper import UndoItem, discover_undo_items, perform_rollback

_ACTIVE_JOB_STATUSES = frozenset({"queued", "running"})

__all__ = ["JobsUndoTab", "UndoItem", "discover_undo_items", "perform_rollback"]


def _clear_layout(layout: QVBoxLayout) -> None:
    while layout.count():
        child = layout.takeAt(0)
        if child is None:
            continue
        widget = child.widget()
        if widget is not None:
            widget.deleteLater()
        sub = child.layout()
        if sub is not None:
            while sub.count():
                nested = sub.takeAt(0)
                if nested and nested.widget() is not None:
                    nested.widget().deleteLater()


def _section_card(title: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setStyleSheet(
        f"QFrame {{ background-color: {HUD_SURFACE}; border: 1px solid {HUD_BORDER}; border-radius: 10px; }}"
    )
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(8, 6, 8, 6)
    layout.setSpacing(4)
    header = QLabel(title)
    header.setStyleSheet("font-weight: 600; font-size: 12px;")
    layout.addWidget(header)
    return frame, layout


class JobsUndoTab(QWidget):
    """Scrollable Background Jobs, Audit Log, and 1-click Undo Rollback tab."""

    job_cancelled = Signal(str)
    rollback_completed = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        job_manager: Any = None,
        audit_logger: Any = None,
        backup_dir: Path | None = None,
        search_root: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._job_manager = job_manager
        self._audit_logger = audit_logger
        self._backup_dir = Path(backup_dir) if backup_dir is not None else None
        self._search_root = Path(search_root) if search_root is not None else None
        self._manual_undo_items: list[UndoItem] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 6, 4, 4)
        root.setSpacing(6)

        top_row = QHBoxLayout()
        self._status_label = QLabel("Session inspector")
        self._status_label.setStyleSheet(f"color: {HUD_MUTED}; font-size: 11px;")
        top_row.addWidget(self._status_label, stretch=1)

        self._refresh_btn = QPushButton("Refresh", self)
        self._refresh_btn.setAccessibleName("Refresh jobs and undo history")
        self._refresh_btn.clicked.connect(self.refresh)
        top_row.addWidget(self._refresh_btn)
        root.addLayout(top_row)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._container = QWidget()
        self._content_layout = QVBoxLayout(self._container)
        self._content_layout.setContentsMargins(2, 2, 2, 2)
        self._content_layout.setSpacing(8)
        self._scroll.setWidget(self._container)
        root.addWidget(self._scroll, stretch=1)

        self.refresh()

    def set_sources(
        self,
        *,
        job_manager: Any = None,
        audit_logger: Any = None,
        backup_dir: Path | None = None,
        search_root: Path | None = None,
    ) -> None:
        """Update backing data sources and refresh the displayed lists."""
        if job_manager is not None:
            self._job_manager = job_manager
        if audit_logger is not None:
            self._audit_logger = audit_logger
        if backup_dir is not None:
            self._backup_dir = Path(backup_dir)
        if search_root is not None:
            self._search_root = Path(search_root)
        self.refresh()

    def register_undo_item(self, item: UndoItem) -> None:
        """Register an explicit rollback item and refresh."""
        self._manual_undo_items = [i for i in self._manual_undo_items if i.item_id != item.item_id]
        self._manual_undo_items.insert(0, item)
        self.refresh()

    def refresh(self) -> None:
        """Reload jobs, recent audit entries, and rollback targets."""
        _clear_layout(self._content_layout)
        audit_rows = self._read_audit_rows()
        self._render_jobs_section()
        self._render_audit_section(audit_rows)
        self._render_undo_section(audit_rows)
        self._content_layout.addStretch(1)

    def _read_audit_rows(self) -> list[dict[str, Any]]:
        if self._audit_logger is None:
            return []
        try:
            return list(self._audit_logger.recent(limit=12))
        except Exception:
            return []

    def _render_jobs_section(self) -> None:
        card, layout = _section_card("Background Jobs")
        jobs: list[Any] = []
        if self._job_manager is not None:
            try:
                jobs = list(self._job_manager.list_jobs(include_finished=True))
            except Exception:
                jobs = []
        if not jobs:
            empty = QLabel("No background jobs in this session.")
            empty.setStyleSheet(f"color: {HUD_MUTED}; font-size: 11.5px;")
            layout.addWidget(empty)
        for job in jobs[:10]:
            status_val = getattr(job.status, "value", str(job.status)).lower()
            row = QHBoxLayout()
            label = QLabel(f"{job.name} · {status_val}")
            label.setWordWrap(True)
            label.setStyleSheet("font-size: 11.5px;")
            row.addWidget(label, stretch=1)
            if status_val in _ACTIVE_JOB_STATUSES:
                cancel_btn = QPushButton("Cancel")
                cancel_btn.setAccessibleName(f"Cancel job {job.name}")
                cancel_btn.clicked.connect(lambda _chk=False, jid=job.job_id: self._cancel_job(jid))
                row.addWidget(cancel_btn)
            layout.addLayout(row)
        self._content_layout.addWidget(card)

    def _render_audit_section(self, rows: list[dict[str, Any]]) -> None:
        card, layout = _section_card("Recent Audit Log")
        if not rows:
            empty = QLabel("No recent audit entries.")
            empty.setStyleSheet(f"color: {HUD_MUTED}; font-size: 11.5px;")
            layout.addWidget(empty)
        for row in rows[:8]:
            ts = str(row.get("ts", ""))[11:19] or "--:--:--"
            tool = str(row.get("tool_name", "unknown"))
            decision = str(row.get("decision", ""))
            outcome = str(row.get("outcome", ""))
            entry = QLabel(f"[{ts}] {tool} · {decision}/{outcome}")
            entry.setWordWrap(True)
            entry.setStyleSheet("font-size: 11px;")
            layout.addWidget(entry)
        self._content_layout.addWidget(card)

    def _render_undo_section(self, audit_rows: list[dict[str, Any]]) -> None:
        card, layout = _section_card("1-Click Undo Rollback")
        discovered = discover_undo_items(
            self._backup_dir, audit_entries=audit_rows, search_root=self._search_root
        )
        seen: set[str] = set()
        items: list[UndoItem] = []
        for item in [*self._manual_undo_items, *discovered]:
            if item.item_id not in seen:
                seen.add(item.item_id)
                items.append(item)

        if not items:
            empty = QLabel("No rollback backups available.")
            empty.setStyleSheet(f"color: {HUD_MUTED}; font-size: 11.5px;")
            layout.addWidget(empty)
        for item in items[:8]:
            row = QHBoxLayout()
            lbl = QLabel(item.label)
            lbl.setWordWrap(True)
            lbl.setStyleSheet("font-size: 11.5px;")
            row.addWidget(lbl, stretch=1)
            btn = QPushButton("Rollback")
            btn.setAccessibleName(f"Rollback {item.label}")
            btn.clicked.connect(lambda _chk=False, u=item: self._trigger_rollback(u))
            row.addWidget(btn)
            layout.addLayout(row)
        self._content_layout.addWidget(card)

    def _cancel_job(self, job_id: str) -> None:
        if self._job_manager is None:
            return
        try:
            cancelled = bool(self._job_manager.cancel(job_id))
        except Exception as exc:
            self._status_label.setText(f"Cancel failed: {exc}")
            return
        if cancelled:
            self._status_label.setText(f"Cancelled job {job_id}")
            self.job_cancelled.emit(job_id)
        self.refresh()

    def _trigger_rollback(self, item: UndoItem) -> None:
        try:
            restored = perform_rollback(item, backup_dir=self._backup_dir)
        except Exception as exc:
            self._status_label.setText(f"Rollback failed: {exc}")
            return
        self._status_label.setText(f"Rolled back {Path(restored).name}")
        self.rollback_completed.emit(item.item_id)
        self.refresh()

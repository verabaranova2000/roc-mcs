from __future__ import annotations

"""Filmstrip, Z-aligned scan comparison and session manager widgets."""

from datetime import datetime
import math
from pathlib import Path
from html import escape

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QBrush, QImage, QPainter, QPen, QPixmap, QPalette
from PyQt6.QtWidgets import (
    QDialog, QFileDialog, QFrame, QGraphicsScene, QGraphicsView, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea,
    QSplitter, QToolButton, QVBoxLayout, QWidget, QInputDialog,
)

from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.components.qt_window_utils import point_sized_font
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors
from .scan_session import (DetectorScanSnapshot, ScanSession,
                           orient_detector_mask_for_beam_side_view)
from .beam_appearance_model import normalize_beam_appearance
from .scan_palette import detector_fluence_to_rgb, detector_mask_to_rgb


_COLOR_BACKGROUND = QColor("#101820")

# Layout constants are kept together so the filmstrip can be tuned without
# touching detector geometry or the session/serialization model.
SCAN_CARD_WIDTH_PX = 146
SCAN_CARD_PREVIEW_PX = 140
SCAN_FILMSTRIP_CARD_GAP_PX = 2
SCAN_Z_ALIGN_DISPLAY_PX_PER_MM = 9.0
SCAN_Z_ALIGN_MIN_COLUMN_SPACING_PX = 148


def _timestamp_label(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.astimezone().strftime("%H:%M:%S")
    except (TypeError, ValueError, OverflowError):
        return str(value)


def scan_mask_rgb(snapshot: DetectorScanSnapshot) -> np.ndarray:
    """Return RGB pixels using the capture-time palette and beam-side view."""
    if snapshot.signal_total is not None:
        detector_image = orient_detector_mask_for_beam_side_view(snapshot.signal_total)
        return detector_fluence_to_rgb(
            detector_image, vmax=snapshot.metadata.get("scan_series_display_vmax"),
        )
    detector_image = orient_detector_mask_for_beam_side_view(snapshot.image)
    return detector_mask_to_rgb(
        detector_image, snapshot.metadata.get("beam_appearance"),
    )


def scan_preview_pixmap(snapshot: DetectorScanSnapshot, *, size: int = 132) -> QPixmap:
    """Colourise the categorical mask using its capture-time beam palette."""
    image = scan_mask_rgb(snapshot)
    qimage = QImage(
        image.data, image.shape[1], image.shape[0], int(image.strides[0]),
        QImage.Format.Format_RGB888,
    ).copy()
    return QPixmap.fromImage(qimage).scaled(
        int(size), int(size), Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


class _ScanCard(QFrame):
    selected = pyqtSignal(str)
    restore_requested = pyqtSignal(str)

    def __init__(self, snapshot: DetectorScanSnapshot, parent=None):
        super().__init__(parent)
        self.snapshot = snapshot
        self.setObjectName("instrumentScanCard")
        # The card frame is painted directly instead of using QSS.  This avoids
        # runtime stylesheet parser differences across Qt 6 minor versions and
        # keeps the thumbnail's pixel area independent of style-engine padding.
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._selected = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        # Native/QVTK font configurations may expose a pixel-sized QFont with
        # pointSizeF() == -1.  Give the card a valid point font before any
        # derived labels or native popups inspect it.
        self.setFont(point_sized_font(parent if isinstance(parent, QWidget) else self, fallback=9.0))
        self.setFixedWidth(SCAN_CARD_WIDTH_PX)
        self.setMinimumHeight(188)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        self.preview = QLabel(self)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setContentsMargins(0, 0, 0, 0)
        self.preview.setFixedSize(SCAN_CARD_PREVIEW_PX, SCAN_CARD_PREVIEW_PX)
        self.preview.setPixmap(scan_preview_pixmap(snapshot, size=SCAN_CARD_PREVIEW_PX))
        layout.addWidget(self.preview)
        self.title = QLabel(f"{snapshot.sequence:03d} · {snapshot.label}", self)
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setContentsMargins(0, 0, 0, 0)
        self.title.setWordWrap(True)
        self.title.setObjectName("instrumentScanCardTitle")
        title_font = point_sized_font(self, fallback=8.0)
        title_font.setPointSizeF(8.0)
        self.title.setFont(title_font)
        layout.addWidget(self.title)
        z = snapshot.detector_z_mm
        md = snapshot.metadata
        series = md.get("scan_series") if isinstance(md.get("scan_series"), dict) else {}
        if snapshot.signal_total is not None and series:
            parameter = str(series.get("parameter", "parameter"))
            value = float(series.get("value", 0.0))
            unit = str(series.get("unit", ""))
            mode = str(md.get("quality", "model"))
            pose = (
                f"{parameter} = {value:+.4g}{unit} · {mode}\n"
                f"Zᴅ {z:+.2f} mm · γᴅ {float(md.get('detector_angle_deg', 0.0)):+.2f}°"
            )
        else:
            pose = (
                f"Zᴅ {z:+.2f} mm  ·  ω {float(md.get('omega_deg', 0.0)):+.2f}°\n"
                f"ψ {float(md.get('psi_deg', 0.0)):+.2f}°  ·  s {float(md.get('carrier_transverse_offset_mm', 0.0)):+.2f} mm"
            )
        self.details = QLabel(pose, self)
        self.setToolTip(
            f"{snapshot.label}\n{snapshot.captured_at}\n"
            f"Z центра матрицы: {z:+.4f} мм\n"
            "Двойной щелчок — восстановить полную конфигурацию."
        )
        self.details.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.details.setContentsMargins(0, 0, 0, 0)
        self.details.setObjectName("instrumentScanCardDetails")
        self.details.setWordWrap(True)
        details_font = point_sized_font(self, fallback=7.0)
        details_font.setPointSizeF(7.0)
        self.details.setFont(details_font)
        layout.addWidget(self.details)

    def mousePressEvent(self, event):  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.snapshot.scan_id)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self.restore_requested.emit(self.snapshot.scan_id)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self.update()

    def paintEvent(self, event):  # noqa: N802 - Qt override
        """Paint a compact theme-aware card border without a style sheet."""
        painter = QPainter(self)
        if not painter.isActive():
            return
        palette = self.palette()
        fill = palette.color(QPalette.ColorRole.Base)
        border_role = (
            QPalette.ColorRole.Highlight if self._selected else QPalette.ColorRole.Mid
        )
        border = palette.color(border_role)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), fill)
        painter.setBrush(fill)
        painter.setPen(QPen(border, 1.6 if self._selected else 0.8))
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 4.0, 4.0)
        painter.end()


class _ZAlignedView(QGraphicsView):
    """Sequence along X; absolute detector Z is the shared vertical axis."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("instrumentScansZAlignedView")
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.BoundingRectViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.scale(1.0, 1.0)

    def set_snapshots(self, snapshots: tuple[DetectorScanSnapshot, ...], theme: str) -> None:
        scene = self.scene()
        scene.clear()
        colors = theme_colors(theme)
        scene.setBackgroundBrush(QBrush(QColor(colors["base"])))
        if not snapshots:
            text = scene.addText("Снимков пока нет")
            text.setDefaultTextColor(QColor(colors["muted"]))
            text.setPos(20.0, 20.0)
            scene.setSceneRect(QRectF(0, 0, 360, 140))
            return

        # All snapshots use the exact same physical scale in this view.
        display_px_per_mm = SCAN_Z_ALIGN_DISPLAY_PX_PER_MM
        image_size_mm = max(float(item.matrix_size_mm) for item in snapshots)
        tile_width = image_size_mm * display_px_per_mm
        tile_height = image_size_mm * display_px_per_mm
        horizontal_step = max(SCAN_Z_ALIGN_MIN_COLUMN_SPACING_PX, tile_width + 14.0)
        z_values = [float(item.detector_z_mm) for item in snapshots]
        z_min = min(item.detector_z_min_mm for item in snapshots)
        z_max = max(item.detector_z_max_mm for item in snapshots)
        z_span = max(10.0, z_max - z_min)
        margin_top = 34.0
        margin_bottom = 30.0
        # QGraphicsView's Y grows down; a larger physical Z is placed higher.
        y_at_zero = margin_top + max(0.0, z_max) * display_px_per_mm
        x_extent = max(horizontal_step, len(snapshots)*horizontal_step)

        tick_step = 5.0 if z_span <= 35.0 else (10.0 if z_span <= 90.0 else 20.0)
        first_tick = int(np.floor(z_min / tick_step))
        last_tick = int(np.ceil(z_max / tick_step))
        grid_pen = QPen(QColor(colors["grid"]), 0.8, Qt.PenStyle.DashLine)
        axis_pen = QPen(QColor(colors["muted"]), 1.0)
        for tick in range(first_tick, last_tick + 1):
            z = tick * tick_step
            y = y_at_zero - z*display_px_per_mm
            scene.addLine(34.0, y, x_extent + 10.0, y, grid_pen)
            label = scene.addText(f"Z={z:+.0f} mm")
            label.setDefaultTextColor(QColor(colors["muted"]))
            label.setScale(0.78)
            label.setPos(2.0, y - 10.0)
        scene.addLine(32.0, y_at_zero-z_max*display_px_per_mm,
                      32.0, y_at_zero-z_min*display_px_per_mm, axis_pen)

        for index, snapshot in enumerate(snapshots):
            pixmap = scan_preview_pixmap(snapshot, size=max(32, round(tile_width)))
            # Keep each matrix square at a common mm→screen scale, including
            # scans with legacy/custom matrix sizes.
            pixmap = pixmap.scaled(
                QSize(round(snapshot.matrix_size_mm*display_px_per_mm),
                      round(snapshot.matrix_size_mm*display_px_per_mm)),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = 56.0 + index*horizontal_step
            y = y_at_zero - snapshot.detector_z_max_mm*display_px_per_mm
            scene.addPixmap(pixmap).setPos(QPointF(x, y))
            scene.addRect(
                QRectF(x, y, pixmap.width(), pixmap.height()),
                QPen(QColor(colors["border"]), 1.0),
            )
            title = scene.addText(f"{snapshot.sequence:03d} · {escape(snapshot.label)}")
            title.setDefaultTextColor(QColor(colors["text"]))
            title.setScale(0.88)
            title.setPos(x, y - 22.0)
            meta = snapshot.metadata
            footer = scene.addText(
                f"Zᴅ={snapshot.detector_z_mm:+.2f} mm  ·  "
                f"γᴅ={snapshot.detector_angle_deg:+.2f}°  ·  "
                f"ω={float(meta.get('omega_deg', 0.0)):+.2f}°"
            )
            footer.setDefaultTextColor(QColor(colors["muted"]))
            footer.setScale(0.78)
            footer.setPos(x, y + pixmap.height() + 3.0)

        scene.setSceneRect(scene.itemsBoundingRect().adjusted(-10, -12, 24, 20))


class ScanManagerDialog(QDialog):
    """Explicit manager for the session-only scan collection."""

    restore_configuration_requested = pyqtSignal(str)
    session_changed = pyqtSignal()

    def __init__(self, session: ScanSession, parent=None):
        super().__init__(parent)
        self.session = session
        self.setObjectName("instrumentScanManagerDialog")
        self.setWindowTitle("Менеджер снимков детектора")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setModal(False)
        self.resize(760, 470)
        self.setMinimumSize(620, 360)
        self._theme = resolve_theme(parent if parent is not None else self)

        root = QVBoxLayout(self)
        root.setContentsMargins(9, 8, 9, 8)
        root.setSpacing(6)
        header = QHBoxLayout()
        title = QLabel("Снимки детектора", self)
        title.setStyleSheet("font-size:12px;font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        self.session_status = QLabel(self)
        self.session_status.setObjectName("scanSessionStatus")
        header.addWidget(self.session_status)
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.list_widget = QListWidget(splitter)
        self.list_widget.setObjectName("scanManagerList")
        self.list_widget.setMinimumWidth(210)
        self.details = QLabel("Выберите снимок", splitter)
        self.details.setObjectName("scanManagerDetails")
        self.details.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.details.setWordWrap(True)
        self.details.setMargin(10)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        splitter.addWidget(self.list_widget)
        splitter.addWidget(self.details)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        actions = QHBoxLayout()
        self.restore_button = QPushButton("Восстановить конфигурацию", self)
        self.rename_button = QPushButton("Переименовать", self)
        self.remove_button = QPushButton("Удалить", self)
        actions.addWidget(self.restore_button)
        actions.addWidget(self.rename_button)
        actions.addWidget(self.remove_button)
        actions.addStretch(1)
        self.export_button = QPushButton("Сохранить…", self)
        self.import_button = QPushButton("Импорт…", self)
        self.close_button = QPushButton("Закрыть", self)
        actions.addWidget(self.export_button)
        actions.addWidget(self.import_button)
        actions.addWidget(self.close_button)
        root.addLayout(actions)

        self.list_widget.currentItemChanged.connect(self._selection_changed)
        self.list_widget.itemDoubleClicked.connect(lambda _item: self._restore_selected())
        self.restore_button.clicked.connect(self._restore_selected)
        self.rename_button.clicked.connect(self._rename_selected)
        self.remove_button.clicked.connect(self._remove_selected)
        self.export_button.clicked.connect(self._export_collection)
        self.import_button.clicked.connect(self._import_collection)
        self.close_button.clicked.connect(self.close)
        self._refresh_list()
        apply_widget_palette(self, self._theme)

    def _selected_id(self) -> str | None:
        item = self.list_widget.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None

    def _refresh_list(self, select_id: str | None = None) -> None:
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        selected = None
        for snapshot in self.session.snapshots:
            item = QListWidgetItem(
                f"{snapshot.sequence:03d}  {snapshot.label}\n"
                f"Zᴅ={snapshot.detector_z_mm:+.2f} mm · {_timestamp_label(snapshot.captured_at)}"
            )
            item.setData(Qt.ItemDataRole.UserRole, snapshot.scan_id)
            self.list_widget.addItem(item)
            if snapshot.scan_id == select_id:
                selected = item
        if selected is not None:
            self.list_widget.setCurrentItem(selected)
        elif self.list_widget.count():
            self.list_widget.setCurrentRow(0)
        self.list_widget.blockSignals(False)
        self._selection_changed(self.list_widget.currentItem(), None)
        self._update_session_status()

    def _update_session_status(self) -> None:
        suffix = " · есть несохранённые изменения" if self.session.dirty else " · сохранено"
        self.session_status.setText(f"В памяти сеанса · {self.session.count} снимков{suffix}")

    def _selection_changed(self, current, _previous) -> None:
        snapshot = self.session.get(current.data(Qt.ItemDataRole.UserRole)) if current is not None else None
        enabled = snapshot is not None
        for button in (self.restore_button, self.rename_button, self.remove_button):
            button.setEnabled(enabled)
        if snapshot is None:
            self.details.setText("Выберите снимок слева.")
            return
        md = snapshot.metadata
        image_note = str(md.get("beam_note", "")).strip()
        safe_label = escape(snapshot.label)
        safe_note = escape(image_note)
        self.details.setText(
            f"<b>{safe_label}</b><br>" 
            f"Порядок: {snapshot.sequence}<br>" 
            f"Время: {escape(_timestamp_label(snapshot.captured_at))}<br><br>" 
            f"<b>Положение детектора</b><br>" 
            f"Z центра матрицы: {snapshot.detector_z_mm:+.4f} мм<br>" 
            f"Угол γD: {snapshot.detector_angle_deg:+.4f}°<br>" 
            f"Шаг пикселя: {snapshot.pixel_pitch_mm:.5f} мм<br>" 
            f"Размер матрицы: {snapshot.matrix_size_mm:.3f} мм<br><br>" 
            f"<b>Поза установки</b><br>" 
            f"ω: {float(md.get('omega_deg', 0.0)):+.4f}°<br>" 
            f"ψ: {float(md.get('psi_deg', 0.0)):+.4f}°<br>" 
            f"s: {float(md.get('carrier_transverse_offset_mm', 0.0)):+.4f} мм<br><br>" 
            f"Видимых пикселей: {snapshot.visible_pixel_count}<br>" 
            f"Затенённых пикселей: {snapshot.shadow_pixel_count}<br>" 
            f"Затенено пикселей следа: "
            f"{100.0*float(md.get('shadowed_pixel_fraction', 0.0)):.2f}%<br>" 
            f"Перекрыто сечение пучка: "
            f"{100.0*float(md.get('shadowed_ray_fraction', 0.0)):.2f}%<br><br>" 
            f"<span style='color:#e77b54'>{safe_note}</span><br><br>" 
            f"<i>Сохранена полная конфигурация InstrumentGeometry. "
            f"Восстановление не записывает её в основной JSON автоматически.</i>"
        )

    def _restore_selected(self) -> None:
        scan_id = self._selected_id()
        if scan_id:
            self.restore_configuration_requested.emit(scan_id)

    def _rename_selected(self) -> None:
        scan_id = self._selected_id()
        snapshot = self.session.get(scan_id) if scan_id else None
        if snapshot is None:
            return
        value, accepted = QInputDialog.getText(
            self, "Переименовать снимок", "Название:", text=snapshot.label,
        )
        if accepted:
            try:
                changed = self.session.rename(scan_id, value)
            except ValueError as exc:
                QMessageBox.warning(self, "Некорректное название", str(exc))
                return
            if changed:
                self._refresh_list(scan_id)
                self.session_changed.emit()

    def _remove_selected(self) -> None:
        scan_id = self._selected_id()
        snapshot = self.session.get(scan_id) if scan_id else None
        if snapshot is None:
            return
        answer = QMessageBox.question(
            self, "Удалить снимок", f"Удалить «{snapshot.label}» из текущей сессии?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.session.remove(scan_id)
            self._refresh_list()
            self.session_changed.emit()

    def _export_collection(self) -> None:
        if not self.session.count:
            QMessageBox.information(self, "Сохранение снимков", "В текущей сессии пока нет снимков.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить коллекцию снимков", "detector_scans.rscans",
            "Коллекция снимков ROC–MCS (*.rscans)",
        )
        if not path:
            return
        if Path(path).suffix.lower() != ".rscans":
            path = f"{path}.rscans"
        try:
            self.session.export_bundle(path)
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось сохранить снимки", str(exc))
            return
        self._update_session_status()
        self.session_changed.emit()

    def _import_collection(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Импортировать коллекцию снимков", "",
            "Коллекция снимков ROC–MCS (*.rscans)",
        )
        if not path:
            return
        try:
            imported = self.session.import_bundle(path)
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось импортировать снимки", str(exc))
            return
        self._refresh_list(imported[0].scan_id if imported else None)
        self.session_changed.emit()


class ScanFilmstripWidget(QWidget):
    """Bottom Scans panel: horizontal filmstrip or LAB-Z-aligned comparison."""

    restore_configuration_requested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("instrumentScansPanel")
        self._session: ScanSession | None = None
        self._theme = resolve_theme(parent if parent is not None else self)
        self._selected_scan_id: str | None = None
        self._manager_dialog: ScanManagerDialog | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 3, 4, 4)
        root.setSpacing(3)

        toolbar = QWidget(self)
        self.toolbar = toolbar
        toolbar.setObjectName("instrumentScansToolbar")
        row = QHBoxLayout(toolbar)
        row.setContentsMargins(3, 1, 3, 1)
        row.setSpacing(5)
        self.title_label = QLabel("Scans", toolbar)
        self.title_label.setStyleSheet("font-size:10px;font-weight:600;")
        row.addWidget(self.title_label)
        self.count_label = QLabel("0", toolbar)
        self.count_label.setObjectName("instrumentScansCount")
        row.addWidget(self.count_label)
        row.addStretch(1)
        self.z_align_button = QToolButton(toolbar)
        self.z_align_button.setObjectName("instrumentScansZAlign")
        self.z_align_button.setCheckable(True)
        self.z_align_button.setAutoRaise(True)
        self.z_align_button.setText("Z-align")
        self.z_align_button.setIcon(svg_icon(ICON_DIR / "scan_z_align.svg", widget=self.z_align_button))
        self.z_align_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.z_align_button.setIconSize(QSize(14, 14))
        self.z_align_button.setToolTip(
            "Совместить матрицы по абсолютной вертикальной координате LAB Z. "
            "Горизонталь остаётся порядком снимков; каждый пиксель сохраняет физический размер. "
            "Горизонтальная ось каждого кадра остаётся локальной U детектора: поворот γD не компенсируется."
        )
        self.z_align_button.toggled.connect(self._set_display_mode)
        row.addWidget(self.z_align_button)
        self.visible_legend = QLabel("● доступно", toolbar)
        self.visible_legend.setObjectName("instrumentScansVisibleLegend")
        row.addWidget(self.visible_legend)
        self.shadow_legend = QLabel("● затенено", toolbar)
        self.shadow_legend.setObjectName("instrumentScansShadowLegend")
        row.addWidget(self.shadow_legend)
        self.manager_button = QToolButton(toolbar)
        self.manager_button.setObjectName("instrumentScansManager")
        self.manager_button.setAutoRaise(True)
        self.manager_button.setIconSize(QSize(16, 16))
        self.manager_button.setIcon(svg_icon(ICON_DIR / "scan_manager.svg", widget=self.manager_button))
        self.manager_button.setToolTip("Открыть менеджер снимков: просмотр, восстановление, переименование, удаление, импорт и экспорт")
        self.manager_button.setAccessibleName("Менеджер снимков детектора")
        self.manager_button.clicked.connect(self.open_manager)
        row.addWidget(self.manager_button)
        root.addWidget(toolbar)

        self.stack = QWidget(self)
        self.stack_layout = QVBoxLayout(self.stack)
        self.stack_layout.setContentsMargins(0, 0, 0, 0)
        self.stack_layout.setSpacing(0)
        self.scroll = QScrollArea(self.stack)
        self.scroll.setObjectName("instrumentScansFilmstripScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cards_host = QWidget(self.scroll)
        self.cards_layout = QHBoxLayout(self.cards_host)
        self.cards_layout.setContentsMargins(2, 2, 2, 2)
        self.cards_layout.setSpacing(SCAN_FILMSTRIP_CARD_GAP_PX)
        self.cards_layout.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.scroll.setWidget(self.cards_host)
        self.z_view = _ZAlignedView(self.stack)
        self.stack_layout.addWidget(self.scroll)
        self.stack_layout.addWidget(self.z_view)
        self.z_view.hide()
        root.addWidget(self.stack, 1)

        self.empty_label = QLabel(
            "Снимков пока нет. В окне 3D нажмите «Сделать снимок детектора», "
            "чтобы добавить геометрическую карту текущей конфигурации. "
            "Это не экспериментальные counts и не измеренная RCI-топограмма.", self,
        )
        self.empty_label.setObjectName("instrumentScansEmpty")
        self.empty_label.setWordWrap(True)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setMinimumHeight(55)
        root.addWidget(self.empty_label)
        self.stack.hide()
        self.apply_theme(self._theme)

    def set_session(self, session: ScanSession) -> None:
        self._session = session
        self.refresh()

    def refresh(self) -> None:
        snapshots = self._session.snapshots if self._session is not None else ()
        self.count_label.setText(str(len(snapshots)))
        self.empty_label.setVisible(not snapshots)
        self.stack.setVisible(bool(snapshots))
        self._selected_scan_id = (
            self._selected_scan_id if any(s.scan_id == self._selected_scan_id for s in snapshots)
            else (snapshots[-1].scan_id if snapshots else None)
        )
        self._sync_legend_appearance(snapshots)
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        # ScanSession.snapshots is sequence-sorted.  Append in that order:
        # there is deliberately no stretch item in this layout.  Previously
        # refresh() removed the initial stretch, while insertWidget(count-1)
        # still assumed it existed; this kept the first scan at the far right.
        for snapshot in sorted(snapshots, key=lambda item: item.sequence):
            card = _ScanCard(snapshot, self.cards_host)
            card.selected.connect(self._select_scan)
            card.restore_requested.connect(self.restore_configuration_requested.emit)
            card.set_selected(snapshot.scan_id == self._selected_scan_id)
            self.cards_layout.addWidget(card)
        if self.z_align_button.isChecked():
            self.z_view.set_snapshots(snapshots, self._theme)
        self._update_session_tooltip()
        if self._manager_dialog is not None and self._manager_dialog.isVisible():
            self._manager_dialog._refresh_list(self._manager_dialog._selected_id())

    def add_snapshot(self, snapshot: DetectorScanSnapshot) -> DetectorScanSnapshot:
        if self._session is None:
            raise RuntimeError("ScanSession не подключена к панели Scans.")
        stored = self._session.add(snapshot)
        self._selected_scan_id = stored.scan_id
        self.refresh()
        return stored

    def _select_scan(self, scan_id: str) -> None:
        self._selected_scan_id = str(scan_id)
        snapshots = self._session.snapshots if self._session is not None else ()
        self._sync_legend_appearance(snapshots)
        for index in range(self.cards_layout.count()):
            card = self.cards_layout.itemAt(index).widget()
            if isinstance(card, _ScanCard):
                card.set_selected(card.snapshot.scan_id == self._selected_scan_id)

    def _sync_legend_appearance(self, snapshots=()) -> None:
        """Keep the Scans legend bound to the selected snapshot's palette."""
        selected = next(
            (item for item in snapshots if item.scan_id == self._selected_scan_id),
            snapshots[-1] if snapshots else None,
        )
        style = normalize_beam_appearance(
            selected.metadata.get("beam_appearance") if selected is not None else None
        )
        visible_color = QColor(style["outgoing_color"])
        shadow_hex = (
            style["outgoing_color"] if style["shadow_mode"] == "same"
            else style["shadow_color"]
        )
        shadow_color = QColor(shadow_hex)
        for label, colour in (
            (self.visible_legend, visible_color),
            (self.shadow_legend, shadow_color),
        ):
            palette = label.palette()
            palette.setColor(QPalette.ColorRole.WindowText, colour)
            palette.setColor(QPalette.ColorRole.Text, colour)
            label.setPalette(palette)
        self.shadow_legend.setVisible(style["shadow_mode"] != "hidden")
        self.visible_legend.setToolTip(
            f"Геометрически открытая часть пятна · {style['outgoing_color']}"
        )
        self.shadow_legend.setToolTip(
            f"Геометрически затенённая часть · {shadow_hex}"
            if style["shadow_mode"] != "hidden" else "Затенённые пиксели скрыты настройкой оформления."
        )

    def _set_display_mode(self, z_aligned: bool) -> None:
        self.scroll.setVisible(not bool(z_aligned))
        self.z_view.setVisible(bool(z_aligned))
        if z_aligned and self._session is not None:
            self.z_view.set_snapshots(self._session.snapshots, self._theme)

    def _update_session_tooltip(self) -> None:
        if self._session is None:
            return
        dirty = "не сохранено на диск" if self._session.dirty else "сохранено"
        self.manager_button.setToolTip(
            f"Менеджер снимков · {self._session.count} шт. · {dirty}. "
            "Снимки живут в памяти текущей сессии до явного экспорта."
        )

    def open_manager(self) -> None:
        if self._session is None:
            return
        if self._manager_dialog is not None and self._manager_dialog.isVisible():
            self._manager_dialog.raise_()
            self._manager_dialog.activateWindow()
            return
        dialog = ScanManagerDialog(self._session, self)
        dialog.restore_configuration_requested.connect(self.restore_configuration_requested.emit)
        dialog.session_changed.connect(self.refresh)
        dialog.finished.connect(lambda _result, d=dialog: setattr(self, "_manager_dialog", None))
        self._manager_dialog = dialog
        dialog.show()

    def apply_theme(self, theme: str | None = None) -> None:
        """Apply the shared palette without a cascading QSS parser on scan cards.

        The cards paint their own frame with QPainter.  Using a parent
        stylesheet here needlessly re-parsed every card during theme changes
        and teardown, and made platform-specific QSS diagnostics difficult to
        attribute.  Palette roles provide the same theme behaviour without
        installing a stylesheet on the filmstrip/card subtree.
        """
        self._theme = apply_widget_palette(self, theme or self._theme)
        # Pixel-sized host/application fonts have pointSizeF() == -1. Qt can
        # emit QFont::setPointSize(-1) when a native child derives a point font
        # during close/cleanup. Normalise only invalid fonts; valid user fonts
        # remain untouched throughout the Scans subtree.
        for target in (self, *self.findChildren(QWidget)):
            try:
                point_size = float(target.font().pointSizeF())
                if not math.isfinite(point_size) or point_size <= 0.0:
                    target.setFont(point_sized_font(target, fallback=8.0))
            except (RuntimeError, TypeError, ValueError, OverflowError):
                continue
        colors = theme_colors(self._theme)
        panel_palette = self.palette()
        panel_palette.setColor(QPalette.ColorRole.Window, QColor(colors["window"]))
        panel_palette.setColor(QPalette.ColorRole.Base, QColor(colors["base"]))
        panel_palette.setColor(QPalette.ColorRole.Text, QColor(colors["text"]))
        self.setPalette(panel_palette)
        self.setAutoFillBackground(True)

        toolbar_palette = self.toolbar.palette() if hasattr(self, "toolbar") else self.palette()
        toolbar_palette.setColor(QPalette.ColorRole.Window, QColor(colors["window"]))
        toolbar_palette.setColor(QPalette.ColorRole.Base, QColor(colors["window"]))
        toolbar_palette.setColor(QPalette.ColorRole.WindowText, QColor(colors["text"]))
        toolbar_palette.setColor(QPalette.ColorRole.Text, QColor(colors["text"]))
        if hasattr(self, "toolbar"):
            self.toolbar.setPalette(toolbar_palette)
            self.toolbar.setAutoFillBackground(True)

        for label, colour in (
            (self.title_label, colors["text"]),
            (self.count_label, colors["muted"]),
            (self.empty_label, colors["muted"]),
        ):
            palette = label.palette()
            palette.setColor(QPalette.ColorRole.WindowText, QColor(colour))
            palette.setColor(QPalette.ColorRole.Text, QColor(colour))
            label.setPalette(palette)
            label.setFont(point_sized_font(label, fallback=8.0))
        for button in (self.manager_button, self.z_align_button):
            palette = button.palette()
            palette.setColor(QPalette.ColorRole.ButtonText, QColor(colors["text"]))
            palette.setColor(QPalette.ColorRole.WindowText, QColor(colors["text"]))
            button.setPalette(palette)
            button.setFont(point_sized_font(button, fallback=8.0))
        self.manager_button.setIcon(svg_icon(
            ICON_DIR / "scan_manager.svg", color=colors["text"], widget=self.manager_button,
        ))
        self.z_align_button.setIcon(svg_icon(
            ICON_DIR / "scan_z_align.svg", color=colors["text"], widget=self.z_align_button,
        ))
        self.z_view.setBackgroundBrush(QBrush(QColor(colors["base"])))
        self._sync_legend_appearance(self._session.snapshots if self._session is not None else ())
        if self._session is not None:
            self.refresh()

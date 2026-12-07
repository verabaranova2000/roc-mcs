from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLabel, QSizePolicy, QToolButton, QSlider
from PyQt6.QtGui import QIcon, QPainter, QPen, QPalette
from PyQt6.QtCore import Qt, pyqtSignal, QPoint, QPointF, QRect, QRectF, QSize, QTimer
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D
from mpl_toolkits.axes_grid1 import make_axes_locatable, axes_size
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from matplotlib.colors import Normalize, to_rgba
import numpy as np

from roc_mcs.roi.spatial_pooling import PoolSpec
from  roc_mcs.gui.roi_explorer.map_tools_widget import MapToolsWidget, pooling_preview_pixmap as _pooling_preview_pixmap
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.components.floating_legend import FloatingLegendPanel, LegendEntry
from roc_mcs.gui.components.grouped_combo import configure_grouped_combo
from roc_mcs.visualization.peak_count_map import peak_count_rgba
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, theme_colors
from roc_mcs.gui.roi_explorer.plot_display_settings import load_plot_display_settings
from roc_mcs.gui.roi_explorer.colormap_catalog import mpl_colormap
from roc_mcs.gui.roi_explorer.map_tools_widget import (
    SmartDropdownButton, QRangeSlider, ColorbarOptionsButton as _ColorbarOptionsButton,
)
from roc_mcs.gui.roi_explorer.selectors import RotatedRectangleSelector
from .selectors.line import LineSelector
from .selectors.point import PointSelector

# =====================================================================
# СТИЛИ И КОНСТАНТЫ ВИДЖЕТА КАРТЫ (MapPlotWidget)
# =====================================================================

# Стиль для выпадающих списков заголовка (плоские, без рамок и стрелочек, с автошироким выпадающим списком)
# Делаем списки визуально "плоскими", как текст заголовка
STYLE_FLAT_COMBOBOX = """
    QComboBox { border:none; background:transparent; font-size:10px; font-family:'DejaVu Sans','Arial',sans-serif; font-weight:bold; padding:2px; color:palette(window-text); }
    QComboBox::drop-down { border:none; width:0px; }
    QComboBox:hover { color:palette(highlight); }
    QComboBox QAbstractItemView { border:1px solid palette(mid); background:palette(base); color:palette(text); selection-background-color:palette(highlight); selection-color:palette(highlighted-text); min-width:250px; }
"""
STYLE_COORD_LABEL = """
    QLabel#MapCoordLabel { font-family:monospace; font-size:10px; font-weight:bold; color:palette(window-text); padding:2px 5px; background:transparent; }
"""

# Геометрия карты: эти значения — основные точки настройки плотности интерфейса.
MAP_HEADER_HEIGHT = 24
# Одна и та же постоянная верхняя полоса: θ-рейка — overlay,
# а Figure оставляет для неё место даже вне режима θ-среза.
THETA_ROW_HEIGHT = 10
THETA_VALUE_LABEL_WIDTH = 54
MAP_AXES_TOP_GAP_PX = THETA_ROW_HEIGHT
MAP_HEADER_COMBO_WIDTHS = ((42, 105), (38, 118), (42, 105))
COLORBAR_WIDTH_FRACTION = 0.014
COLORBAR_WIDTH_INCH = 0.025
COLORBAR_GAP_FRACTION = 0.018
COLORBAR_GAP_INCH = 0.070
# Reserve the colourbar column in every display state.  The detector Axes
# therefore keeps one stable horizontal footprint when the scalar colourbar
# is hidden (empty detector, mask-only, or composite-map mode).
MAP_FIGURE_RIGHT = 0.76
CONTRAST_RAIL_WIDTH = 7
CONTRAST_BUTTON_HIT_WIDTH = 14
CONTRAST_BUTTON_HIT_HEIGHT = 12
# Keep saved ROI outlines legible above the categorical mask while leaving
# the active selector's handles (zorder 6–7) and scale bar (zorder 8) intact.
MASK_OVERLAY_ZORDER = 5.0
PINNED_ROI_ZORDER = MASK_OVERLAY_ZORDER + 0.5


def math_log10(value: float) -> float:
    """Safe base-10 logarithm for already validated positive display limits."""
    return float(np.log10(max(float(value), np.finfo(np.float64).tiny)))


class _ElidedLabel(QLabel):
    """Single-line label that preserves its full value in the tooltip.

    The visible text is elided to the current allocation, so adjacent footer
    fields never overlap when the 2D pane is narrowed.
    """

    def __init__(self, text: str = "", parent=None, *, mode=Qt.TextElideMode.ElideMiddle):
        self._full_text = ""
        self._elide_mode = mode
        super().__init__(parent)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._full_text = str(text or "")
        self.setToolTip(self._full_text)
        self._refresh_elided_text()

    def _refresh_elided_text(self) -> None:
        width = max(0, self.contentsRect().width())
        visible = self.fontMetrics().elidedText(
            self._full_text, self._elide_mode, width
        )
        QLabel.setText(self, visible)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._refresh_elided_text()


class _ThetaRailSlider(QSlider):
    """Одна горизонтальная засечка в точном стиле вертикальной QRangeSlider.

    Геометрия транспонирована относительно вертикального контрастного
    ползунка: его засечка 7×4 px становится 4×7 px. Дорожка 3 px и
    отступы по 6 px сохраняются без зависимости от нативного стиля QSlider.
    """
    _TRACK_INSET = 6.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setTracking(True)
        self.setMinimumWidth(0)
        self.setStyleSheet("QSlider#thetaSliceSlider { background: transparent; border: 0; padding: 0; margin: 0; }")

    def _track_bounds(self) -> tuple[float, float]:
        # Та же формула, что QRangeSlider._val_to_pos() для Horizontal.
        track_length = max(1.0, float(self.width()) - 12.0)
        return self._TRACK_INSET, self._TRACK_INSET + track_length

    def _value_at(self, x: float) -> int:
        left, right = self._track_bounds()
        span = self.maximum() - self.minimum()
        fraction = max(0.0, min(1.0, (float(x) - left) / max(1.0, right - left)))
        return int(self.minimum() + round(fraction * span))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # В точности те же роли/цвета, что и у QRangeSlider.paintEvent().
        palette = self.palette()
        base = palette.color(QPalette.ColorRole.Mid)
        accent = palette.color(QPalette.ColorRole.Highlight)
        edge = palette.color(QPalette.ColorRole.ButtonText)
        fill = palette.color(QPalette.ColorRole.Base)

        x0, x1 = self._track_bounds()
        y = self.height() / 2.0
        span = self.maximum() - self.minimum()
        fraction = ((self.value() - self.minimum()) / span) if span > 0 else 0.0
        handle_x = x0 + fraction * (x1 - x0)

        painter.setPen(QPen(base, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(x0, y), QPointF(x1, y))
        painter.setPen(QPen(accent, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(x0, y), QPointF(handle_x, y))

        # Транспонированная засечка вертикальной QRangeSlider: ровно 4×7 px.
        painter.setPen(QPen(edge, 0.8))
        painter.setBrush(fill)
        painter.drawRoundedRect(QRectF(handle_x - 2.0, y - 3.5, 4.0, 7.0), 1.1, 1.1)
        painter.setPen(QPen(accent, 0.8))
        painter.drawLine(QPointF(handle_x, y - 2.2), QPointF(handle_x, y + 2.2))
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.isEnabled():
            event.ignore()
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.setSliderDown(True)
        self.setValue(self._value_at(event.position().x()))
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self.isSliderDown() and self.isEnabled():
            self.setValue(self._value_at(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setValue(self._value_at(event.position().x()))
            self.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)



class MapPlotWidget(QWidget):
    """
    Автономный виджет для визуализации 2D карт.
    Сам управляет выбором скана, карты и редукции.
    """
    # --- Сигналы наружу (чтобы Главное окно знало об изменениях) ---
    scan_changed = pyqtSignal(str)
    map_changed =  pyqtSignal(str)
    mask_changed = pyqtSignal(str)
    reduction_changed =  pyqtSignal(str)
    pool_changed = pyqtSignal(object)      # Новый PoolSpec выбран пользователем
    pixel_clicked = pyqtSignal(int, int)   # Индексы пикселя в текущем view: x, y
    pixel_pick_selected = pyqtSignal(float, float)  # Физические координаты X/Y detector-grid
    data_updated =  pyqtSignal()             # Сигнал, что картинка перерисовалась
    settings_requested = pyqtSignal()
    pin_roi_requested = pyqtSignal()         # сигнал умного списка ROI
    preview_roi_changed = pyqtSignal(object) # Геометрия ROI при движении селектора.
    preview_roi_finished = pyqtSignal(object) # Финальная геометрия после отпускания мыши.
    theta_index_changed = pyqtSignal(int)
    display_options_changed = pyqtSignal()
    cursor_position_changed = pyqtSignal(object)  # (x, y) в координатах детектора либо None при выходе

    # =========================================================================
    # РЕЕСТР ИНСТРУМЕНТОВ (Статичная конфигурация)
    # Ключи обязаны строго совпадать с полем `type` в датаклассе ROI!
    # =========================================================================
    ROI_TOOLS_CONFIG = {
        "rect": {
            "name": "Rectangle ROI", 
            "icon": str(ICON_DIR / "roi_rectangle.svg"),  # ⛶ ⧉
            "selector_class": RotatedRectangleSelector 
        },
        "line": {
            "name": "Line ROI",      
            "icon": str(ICON_DIR / "roi_line.svg"),       # \    
            "selector_class": LineSelector      
        },
        "point": {
            "name": "Point ROI",     
            "icon": str(ICON_DIR / "roi_point.svg"),      # 𖥔 ݁✠    
            "selector_class": PointSelector
        },
    }
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("MapPlotWidget")
        self.repo = None                    # Ссылка на данные
        self._pool_spec = PoolSpec()

        self.setMinimumSize(280, 190); self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._display_settings = load_plot_display_settings()["map"]
        self._scalebar_artist = None
        
        # ---Внутреннее состояние ---
        self.current_scan = None
        self.reduction_mode = "mean"
        self._current_roi_type = "rect"  # Дефолтное состояние селектора. Теперь оно на 100% бьется с ROI(type="rect")
        self._current_selector = None    # Здесь будет жить инстанс активного селектора
        self._pixel_pick_mode = False
        self._pixel_pick_paused_selector = None
        
        # --- Состояние для Pan (перемещения) ---
        self._pan_active = False
        self._pan_start_x_px = None  # Теперь используем физические пиксели экрана!
        self._pan_start_y_px = None
        self._pan_start_xlim = None
        self._pan_start_ylim = None
        # # --- Сохраняем "базовые" лимиты для ограничения зума ---
        # self._base_xlim = None
        # self._base_ylim = None

        # ГЛАВНЫЙ СЛОЙ ВИДЖЕТА
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)                 # Ноль лишних отступов

        # ИНИЦИАЛИЗАЦИЯ MATPLOTLIB
        self.figure = Figure(figsize=(5, 5), tight_layout=False)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.figure.subplots_adjust(left=0.12, right=MAP_FIGURE_RIGHT, bottom=0.11, top=0.985)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # self.canvas.setFixedHeight(450)  # Подобрать цифру, при которой карта выглядит идеально квадратной
        
        self.ax = self.figure.add_subplot(1, 1, 1); self.ax.set_anchor("N")
        self._theme = "light"
        self.cbar = None
        self._colorbar_suppressed = False
        self.map_image = None
        self._branch_footprint_images = []
        self._branch_footprint_contours = []
        # Footprint labels use the same canvas-attached interaction model as
        # the peak-count legend (move, resize, collapse, scroll, font scale).
        self._branch_footprint_legend_panel = FloatingLegendPanel(
            self.canvas, "ВЕТВИ · XY-FOOTPRINTS", default_size=QSize(250, 212), margin=10
        )
        self._branch_footprint_legend_panel.set_entries(())
        self._branch_footprint_legend_panel.hide_on_canvas()
        self._branch_footprint_legend = None  # retained as a compatibility alias; no Matplotlib legend is created
        self._branch_footprint_note = None
        self._branch_footprint_provenance_note = None  # compatibility alias; no inline annotation is rendered
        self._mask_overlay_image = None
        # Scalar source for hover readout; categorical masks remain display-only.
        self._cursor_intensity_map = None
        # Keep raw detector values separate from the transformed display array.
        # Hover readout and quantitative tools always consume the unmodified data.
        self._display_source_image = None
        self._display_base_limits = (None, None)
        self._display_symmetric_autocontrast = False
        self.roi_right_click_callback = None
        self.cax = None
        self._divider = None
        self._cbar_multiplier = None
        self._peak_map_active = False
        self._colorbar_mode = "continuous"
        self.peak_count_legend = FloatingLegendPanel(
            self.canvas, "2D-ЛЕГЕНДА", default_size=QSize(258, 214), margin=10
        )
        self.peak_count_legend.set_alpha_gradient_rows(
            [
                LegendEntry("1", "#1f77b4"),
                LegendEntry("2", "#d62728"),
                LegendEntry("3", "#2ca02c"),
                LegendEntry("4", "#ff7f0e"),
                LegendEntry("5+", "#9467bd"),
            ],
            axis_label="Яркость цвета ∝ интегральной интенсивности",
        )
        # Keep a deterministic stacking order for canvas-child overlays.
        # The most recently shown/dragged legend is always last (frontmost).
        self._legend_stack_order = [
            self._branch_footprint_legend_panel,
            self.peak_count_legend,
        ]
        for legend_panel in tuple(self._legend_stack_order):
            legend_panel.raised.connect(
                lambda panel=legend_panel: self._on_legend_panel_raised(panel)
            )
        
        # Панель вынесена отдельно; публичные атрибуты сохранены для совместимости.
        self.current_cmap = "inferno"
        self.tools = MapToolsWidget(self.ROI_TOOLS_CONFIG, self._current_roi_type, SmartDropdownButton, QRangeSlider, self)
        self.toolbar = self.tools
        for name in ("home_btn", "roi_btn", "roi_menu", "roi_action_group", "roi_tool_buttons", "pool_btn", "pool_menu",
                     "pool_size_spin", "pool_stride_spin", "pool_apply_btn", "pool_preview_label", "pin_roi_btn",
                     "theta_range_btn", "theta_range_menu", "results_btn", "cmap_btn",
                     "cmap_menu", "auto_contrast_btn", "low_pct", "high_pct",
                     "display_scale_combo", "auto_contrast_check", "settings_btn"):
            setattr(self, name, getattr(self.tools, name))
        self.display_scale_combo.currentIndexChanged.connect(
            lambda *_args: self.display_options_changed.emit()
        )
        self.auto_contrast_check.toggled.connect(
            lambda *_args: self.display_options_changed.emit()
        )
        self.range_slider = QRangeSlider(low=1.0, high=99.0, orientation=Qt.Orientation.Vertical, parent=self.canvas)
        self.range_slider.setObjectName("mapContrastRangeSlider"); self.range_slider.setToolTip("Перетащите верхнюю и нижнюю засечки, чтобы изменить контраст")
        self.tools.bind_range_slider(self.range_slider)
        self.contrast_popup_btn = _ColorbarOptionsButton(self.canvas); self.contrast_popup_btn.setObjectName("mapContrastPopupButton")
        self.contrast_popup_btn.setAutoRaise(False); self.contrast_popup_btn.setToolTip("Контраст, автоконтраст и цветовая карта")
        self.contrast_popup_btn.setMinimumSize(0, 0); self.contrast_popup_btn.setMaximumSize(16777215, 16777215); self.contrast_popup_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.contrast_popup_btn.setStyleSheet("QToolButton#mapContrastPopupButton{border:1px solid palette(mid);border-radius:2px;background:palette(button);color:palette(text);font-size:8px;font-weight:700;padding:0;margin:0;} QToolButton#mapContrastPopupButton:hover{border-color:palette(highlight);background:palette(midlight);}")
        self.contrast_popup_btn.clicked.connect(lambda: self.tools.open_contrast_dialog(self.contrast_popup_btn.mapToGlobal(QPoint(self.contrast_popup_btn.width()//2, self.contrast_popup_btn.height()+2))))
        self.range_slider.hide(); self.contrast_popup_btn.hide()
        self.tools.reset_view_requested.connect(self.reset_view)
        self.tools.settings_requested.connect(self.settings_requested.emit)
        self.tools.pin_roi_requested.connect(self.pin_roi_requested.emit)
        self.tools.cmap_selected.connect(self._on_cmap_selected)
        self.tools.roi_toggled.connect(self._on_roi_toggled)
        self.tools.roi_tool_clicked.connect(self._on_flyout_btn_clicked)
        self.tools.pool_size_changed.connect(self._on_pool_size_changed)
        self.tools.pool_stride_changed.connect(self._update_pool_preview)
        self.tools.pool_apply_requested.connect(self._apply_pool_selection)
        self.set_pool_spec(PoolSpec())
        self.pool_btn.setEnabled(False)

        # ========================================================
        # ЭТАЖ 2: УМНЫЙ ЗАГОЛОВОК (Интерактивная замена title)
        # ========================================================
        self.header_widget = QWidget()
        self.header_widget.setObjectName("MapHeader")
        self.header_layout = QHBoxLayout(self.header_widget)
        self.header_widget.setFixedHeight(MAP_HEADER_HEIGHT); self.header_widget.setMinimumWidth(0); self.header_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header_layout.setContentsMargins(4, 0, 4, 0); self.header_layout.setSpacing(3)

        self.scan_combo = QComboBox()
        self.map_combo = QComboBox()
        self.mask_combo = QComboBox()
        self.map_combo.setObjectName("mapLayerCombo")
        self.mask_combo.setObjectName("maskLayerCombo")
        # The popup uses the regular QComboBox model and stable userData keys.
        # Only the Map metrics section starts collapsed; Mask sections remain
        # expanded until the user chooses otherwise.
        configure_grouped_combo(
            self.map_combo,
            popup_object_name="mapLayerPopupView",
            default_collapsed_groups=("Качество и метрики",),
        )
        configure_grouped_combo(
            self.mask_combo,
            popup_object_name="maskLayerPopupView",
        )
        self.reduction_combo = QComboBox()
        self.reduction_combo.addItems(["mean", "sum"])
        # Подсказки к полям заголовка
        self.scan_combo.setToolTip("Выбор набора данных (скана) из HDF5 архива.")
        self.map_combo.setToolTip("Выбор типа 2D карты (распределение интенсивности, ширины пика, положения и др.).")
        self.mask_combo.setToolTip("Категориальная или бинарная маска поверх выбранной пространственной карты.")
        self.reduction_combo.setToolTip("Режим агрегации пикселей (mean/sum) при проецировании ROI в 1D профиль.")
        
        for combo, (minimum, maximum) in zip((self.scan_combo, self.map_combo, self.mask_combo), MAP_HEADER_COMBO_WIDTHS):
            combo.setStyleSheet(STYLE_FLAT_COMBOBOX); combo.setMinimumWidth(minimum); combo.setMaximumWidth(maximum)
            combo.setSizePolicy(QSizePolicy.Policy.Preferred,QSizePolicy.Policy.Fixed); combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon); combo.setMinimumContentsLength(3)
        
        def create_separator():
            """Создает вертикальный разделитель ' | ' для умного заголовка."""
            lbl = QLabel("|")
            lbl.setObjectName("MapHeaderSeparator"); lbl.setFixedWidth(9); lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("font-size: 10px; font-weight: normal; color: palette(window-text); background:transparent;")
            return lbl
    
        # Управление данными остаётся непосредственно над соответствующим полотном.
        self.header_layout.addStretch(1)
        self.header_layout.addWidget(QLabel("Scan", self.header_widget))
        self.header_layout.addWidget(self.scan_combo)
        self.header_layout.addWidget(create_separator())
        self.header_layout.addWidget(QLabel("Map", self.header_widget))
        self.header_layout.addWidget(self.map_combo)
        self.header_layout.addWidget(create_separator())
        self.header_layout.addWidget(QLabel("Mask", self.header_widget))
        self.header_layout.addWidget(self.mask_combo)
        self.header_layout.addStretch(1)

        # θ-рейка — overlay поверх canvas, как контрастная рейка.
        # Отдельного layout-ряда здесь нет: он не может растянуть/оттолкнуть карту.
        self.theta_row = QWidget(self.canvas)
        self.theta_row.setObjectName("thetaSliceRow")
        self.theta_row.setFixedHeight(THETA_ROW_HEIGHT)
        self.theta_row.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.theta_slider = _ThetaRailSlider(Qt.Orientation.Horizontal, self.theta_row)
        self.theta_slider.setObjectName("thetaSliceSlider")
        self.theta_slider.setPalette(self.range_slider.palette())
        self.theta_slider.setTickPosition(QSlider.TickPosition.NoTicks)
        self.theta_slider.setFixedHeight(THETA_ROW_HEIGHT)
        self.theta_slider.setMinimum(0); self.theta_slider.setMaximum(0)
        self.theta_slider.setEnabled(False)
        self.theta_value_label = QLabel("θ —", self.theta_row)
        self.theta_value_label.setObjectName("thetaSliceValue")
        # Подпись начинается сразу справа от конца дорожки; её ширина — остаток
        # верхней полосы, а не часть длины самой рейки.
        self.theta_value_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.theta_value_label.setMinimumWidth(0)
        self.theta_value_label.setMaximumWidth(THETA_VALUE_LABEL_WIDTH)
        self.theta_value_label.setFixedHeight(THETA_ROW_HEIGHT)
        self.theta_value_label.hide()
        self._theta_values = np.empty(0, dtype=float)
        self.theta_slider.valueChanged.connect(self._on_theta_slider_changed)
        self.theta_row.show()
        self.theta_slider.hide()

        # ========================================================
        # ЭТАЖ 3: Строка координат мыши (x,y)
        # ========================================================
        self.map_title_label = _ElidedLabel(
            "", mode=Qt.TextElideMode.ElideRight
        )
        self.map_title_label.setObjectName("MapDescriptionLabel")
        self.map_title_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.map_title_label.setMinimumWidth(0)
        self.map_title_label.setStyleSheet(
            "QLabel#MapDescriptionLabel { font-size:9px; font-weight:600; "
            "color:palette(placeholderText); padding:1px 5px; background:transparent; }"
        )

        self.coord_label = _ElidedLabel("", mode=Qt.TextElideMode.ElideMiddle)
        self.coord_label.setObjectName("MapCoordLabel")
        self.coord_label.setStyleSheet(STYLE_COORD_LABEL)
        self.coord_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.coord_label.setMinimumWidth(0)

        footer_widget = QWidget(self)
        footer_widget.setObjectName("MapFooter")
        footer_layout = QHBoxLayout(footer_widget)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(4)
        footer_layout.addWidget(self.map_title_label, 2)
        footer_layout.addWidget(self.coord_label, 3)
        footer_widget.setFixedHeight(18)
        self.footer_widget = footer_widget

        # ========================================================
        # СБОРКА ГЛАВНОГО СЛОЯ (main_layout)
        # ========================================================
        self.main_layout.addWidget(self.toolbar, 0)
        self.main_layout.addWidget(self.header_widget, 0)
        self.main_layout.addWidget(self.canvas, 1)
        self.main_layout.addWidget(self.footer_widget, 0)

 
        # ========================================================
        # ПОДКЛЮЧЕНИЕ СИГНАЛОВ И СОБЫТИЙ
        # ========================================================
        self.canvas.mpl_connect("draw_event", self._position_contrast_controls)
        self.canvas.mpl_connect("draw_event", self._sync_theta_rail_geometry)
        self.canvas.mpl_connect("axes_leave_event", self._on_axes_leave)
        self.canvas.mpl_connect('scroll_event', self._on_scroll_zoom)
        self.canvas.mpl_connect('button_press_event', self._on_mouse_press)         # вместо self._on_mouse_click и self._on_mouse_press_pan 
        self.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)     # вместо self._on_mouse_move и self._on_mouse_move_pan
        self.canvas.mpl_connect('button_release_event', self._on_mouse_release) # вместо self._on_mouse_release_pan

        
        # Подключаем комбобоксы к сигналам виджета
        self.scan_combo.currentTextChanged.connect(self.scan_changed.emit)
        self.map_combo.currentTextChanged.connect(self.map_changed.emit)
        self.mask_combo.currentTextChanged.connect(self.mask_changed.emit)
        self.reduction_combo.currentTextChanged.connect(self.reduction_changed.emit)
        self._map_geometry_sync_pending = False
        self.apply_display_settings(self._display_settings)
        QTimer.singleShot(0, self._sync_map_vertical_geometry)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._map_geometry_sync_pending:
            self._map_geometry_sync_pending = True
            QTimer.singleShot(0, self._sync_map_vertical_geometry)

    def _sync_map_vertical_geometry(self) -> None:
        """Резервирует строго THETA_ROW_HEIGHT пикселей над осями карты."""
        self._map_geometry_sync_pending = False
        if not hasattr(self, "canvas") or self.canvas.height() <= 0:
            return
        height = max(1, self.canvas.height())
        top = max(0.55, min(0.998, 1.0 - MAP_AXES_TOP_GAP_PX / height))
        current_top = float(self.ax.get_position().y1)
        divider_position = (
            self._divider.get_position() if self._divider is not None else None
        )
        if divider_position is not None:
            # After an Axes.clear(), the divider is pinned to the detector +
            # colorbar host rectangle. Keep its horizontal geometry fixed while
            # updating only the top edge to the current canvas pixel height.
            if hasattr(divider_position, "bounds"):
                x0, y0, width, _height = divider_position.bounds
            else:
                x0, y0, width, _height = divider_position
            target_height = max(0.01, float(top) - float(y0))
            current_divider_top = float(y0) + float(_height)
            if abs(current_divider_top - top) * height >= 0.5:
                self._divider.set_position((x0, y0, width, target_height))
                self.canvas.draw_idle()
        elif abs(current_top - top) * height >= 0.5:
            # Before the first empty-state reset, the figure SubplotSpec owns
            # the outer rectangle and remains the source of responsive sizing.
            self.figure.subplots_adjust(top=top)
            self.canvas.draw_idle()
        self.ax.set_anchor('N')
        if self._divider is not None: self._divider.set_anchor('N')
        self._sync_theta_rail_geometry()

    def _sync_theta_rail_geometry(self, _event=None) -> None:
        """Синхронизирует θ-рейку с bbox карты без изменения Qt-layout.

        Геометрия является горизонтальным транспонированием QRangeSlider:
        линия 3 px, поля по 6 px, thumb 4×7 px. Widget занимает 10 px по
        высоте; это минимальный ряд, в котором семипиксельный thumb имеет
        одинаковый свободный отступ сверху/снизу. Координаты меняются только
        когда реальный QRect изменился — draw_event не вызывает лишних
        повторных resize/repaint циклов.
        """
        if not hasattr(self, "theta_row") or not hasattr(self, "canvas"):
            return
        canvas_width = self.canvas.width()
        canvas_height = self.canvas.height()
        if canvas_width <= 0 or canvas_height <= 0:
            return

        pos = self.ax.get_position()
        left = max(0, min(canvas_width - 1, int(round(pos.x0 * canvas_width))))
        axes_right = max(left + 1, min(canvas_width, int(round(pos.x1 * canvas_width))))
        row_width = max(1, canvas_width - left)
        slider_width = max(1, min(row_width, axes_right - left))

        row_rect = QRect(left, 0, row_width, THETA_ROW_HEIGHT)
        slider_rect = QRect(0, 0, slider_width, THETA_ROW_HEIGHT)
        # Дорожка заканчивается за 6 px до правой границы slider. Большой
        # отступ до надписи больше не создаётся: 1 px после края thumb.
        label_x = max(0, slider_width - 3)
        label_width = min(THETA_VALUE_LABEL_WIDTH, max(0, row_width - label_x))
        label_rect = QRect(label_x, 0, label_width, THETA_ROW_HEIGHT)

        if self.theta_row.geometry() != row_rect:
            self.theta_row.setGeometry(row_rect)
        if self.theta_slider.geometry() != slider_rect:
            self.theta_slider.setGeometry(slider_rect)
        if self.theta_value_label.geometry() != label_rect:
            self.theta_value_label.setGeometry(label_rect)

        want_label_visible = not self.theta_slider.isHidden()
        label_is_hidden = self.theta_value_label.isHidden()
        if label_is_hidden != (not want_label_visible):
            self.theta_value_label.setVisible(want_label_visible)
        self._update_theta_label(self.theta_slider.value())

    # ============================================================
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ КЛАССА
    # ============================================================
    def set_colormap(self, cmap_name: str, *, redraw: bool = True) -> None:
        """Set the active map palette through the same path as the user action."""
        self.current_cmap = str(cmap_name)
        self.tools.set_current_cmap(self.current_cmap)
        if redraw:
            # Reuse the established percentile-change signal so the map image,
            # toolbar check state and colour bar are refreshed consistently.
            self.low_pct.valueChanged.emit(self.low_pct.value())

    def _on_cmap_selected(self, cmap_name: str) -> None:
        self.set_colormap(cmap_name)

    def _on_pool_size_changed(self, value: int) -> None:
        self._keep_pool_size_odd(value)
        self._update_pool_preview()

    def _update_pool_preview(self, *_args) -> None:
        if hasattr(self, "pool_preview_label"):
            self.pool_preview_label.setPixmap(
                _pooling_preview_pixmap(self.pool_size_spin.value(), self.pool_stride_spin.value(), self.palette())
            )
    
    def _keep_pool_size_odd(self, value: int) -> None:
        if value % 2 == 0:
            maximum = self.pool_size_spin.maximum()
            self.pool_size_spin.setValue(value + 1 if value < maximum else value - 1)

    def set_pool_size_limit(self, source_shape_yx) -> None:
        ny, nx = map(int, source_shape_yx)
        max_size = min(ny, nx)
        max_size = max_size if max_size % 2 else max_size - 1
        self.pool_size_spin.setRange(1, max(1, max_size))
        self.pool_stride_spin.setRange(1, max(1, ny, nx, self._pool_spec.stride))


    def set_pool_spec(self, pool: PoolSpec, *, source_shape_yx=None) -> None:
        self._pool_spec = pool
        if source_shape_yx is not None:
            self.set_pool_size_limit(source_shape_yx)
        for spin, value in ((self.pool_size_spin, pool.size), (self.pool_stride_spin, pool.stride)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self._update_pool_preview()
        label = ("Raw (window 1×1, stride 1)" if not pool.active else
                 f"Count-sum window {pool.size}×{pool.size}, stride {pool.stride}")
        self.pool_btn.setToolTip(f"Spatial view: {label}")
        self.pool_btn.setProperty("poolActive", bool(pool.active))
        self.pool_btn.style().unpolish(self.pool_btn); self.pool_btn.style().polish(self.pool_btn); self.pool_btn.update()
        
    def set_pool_enabled(self, enabled: bool) -> None:
        self.pool_btn.setEnabled(bool(enabled))

    def _apply_pool_selection(self) -> None:
        pool = PoolSpec(size=int(self.pool_size_spin.value()), stride=int(self.pool_stride_spin.value()))
        self.pool_menu.close()
        if pool != self._pool_spec:
            self.pool_changed.emit(pool)

    def reset_preview_selector(self) -> None:
        """Сбрасывает незакреплённый ROI после смены скана."""
        if self._current_selector is not None:
            self._current_selector.remove()
            self._current_selector = None
        # До первой карты селектор создавать нельзя: первый draw_map() очищает Axes.
        if self.roi_btn.isChecked() and self.map_image is not None:
            self._apply_current_roi_tool(active=True)

    # --- Графики ---  
    
    def apply_theme(self, theme: str | None = None) -> None:
        self._theme = str(theme or self._theme).lower()
        if self._theme not in ("dark", "light"): self._theme = "light"
        apply_widget_palette(self, self._theme)
        c = theme_colors(self._theme)
        self.header_widget.setStyleSheet(f"QWidget#MapHeader {{ background:{c['window']}; color:{c['text']}; }} QWidget#MapHeader QLabel {{ color:{c['muted']}; font-size:9px; background:transparent; }}")
        combo_style = f"""
            QComboBox {{ border:none; background:transparent; font-size:10px; font-family:'DejaVu Sans','Arial',sans-serif; font-weight:bold; padding:2px; color:{c['text']}; }}
            QComboBox::drop-down {{ border:none; width:0px; }}
            QComboBox:hover {{ color:{c['highlight']}; }}
            QComboBox QAbstractItemView {{ border:1px solid {c['border']}; background:{c['base']}; color:{c['text']}; selection-background-color:{c['highlight']}; selection-color:{c['highlight_text']}; min-width:250px; }}
        """
        for combo in (self.scan_combo, self.map_combo, self.mask_combo):
            combo.setPalette(self.palette()); combo.setStyleSheet(combo_style)
            view = combo.view()
            view.setPalette(combo.palette())
            view.setAutoFillBackground(True)
            view.setStyleSheet(f"QListView, QAbstractItemView {{ background:{c['base']}; color:{c['text']}; border:1px solid {c['border']}; outline:0; }} QListView::item, QAbstractItemView::item {{ color:{c['text']}; padding:3px 5px; }} QListView::item:selected, QAbstractItemView::item:selected {{ background:{c['highlight']}; color:{c['highlight_text']}; }}")
            view.viewport().setPalette(combo.palette()); view.viewport().setAutoFillBackground(True)
        for label in self.header_widget.findChildren(QLabel, "MapHeaderSeparator"):
            label.setStyleSheet(f"font-size:11px; font-weight:normal; color:{c['muted']}; background:transparent;")
        self.peak_count_legend.set_panel_palette(self.canvas.palette())
        self._branch_footprint_legend_panel.set_panel_palette(self.canvas.palette())
        self._apply_axes_theme(); self._update_scalebar(); self.tools.apply_theme(self._theme); self._update_pool_preview()
        self.coord_label.setStyleSheet(f"QLabel#MapCoordLabel {{ font-family:monospace; font-size:10px; font-weight:600; color:{c['muted']}; padding:1px 4px; background:transparent; }}")
        self.theta_row.setStyleSheet(f"QWidget#thetaSliceRow{{background:transparent;}} QLabel#thetaSliceValue{{color:{c['text']};font-family:Segoe UI,Arial,sans-serif;font-size:9px;font-weight:600;background:transparent;padding:0 1px;}}")
        self.theta_slider.setPalette(self.range_slider.palette())
        self.canvas.draw_idle()

    def _ensure_colorbar(self) -> None:
        """Create or rebind the scalar colorbar without changing its reserved slot.

        The colorbar is a persistent part of the detector layout. When it is
        not applicable, its visual artists are suppressed while its Axes keeps
        participating in AxesDivider layout; hiding/removing the Axes itself
        would let the detector viewport expand into the reserved scale column.
        """
        if self.map_image is None:
            return
        if self.cbar is None:
            self.figure.subplots_adjust(right=MAP_FIGURE_RIGHT)
            divider = make_axes_locatable(self.ax)
            divider.set_anchor("N")
            self._divider = divider
            cbar_width = axes_size.Add(
                axes_size.Fraction(COLORBAR_WIDTH_FRACTION, axes_size.AxesX(self.ax)),
                axes_size.Fixed(COLORBAR_WIDTH_INCH),
            )
            cbar_pad = axes_size.Add(
                axes_size.Fraction(COLORBAR_GAP_FRACTION, axes_size.AxesX(self.ax)),
                axes_size.Fixed(COLORBAR_GAP_INCH),
            )
            self.cax = divider.append_axes("right", size=cbar_width, pad=cbar_pad)
            self.cbar = self.figure.colorbar(self.map_image, cax=self.cax)
        elif self.cbar.mappable is not self.map_image:
            # Colorbar.update_normal() changes the displayed mappable but does
            # not transfer ScalarMappable's change callback. Disconnect the
            # retired image and bind the persistent colorbar to the new one.
            previous = self.cbar.mappable
            previous_cid = getattr(previous, "colorbar_cid", None)
            if previous_cid is not None:
                previous.callbacks.disconnect(previous_cid)
                previous.colorbar = None
                previous.colorbar_cid = None
            self.cbar.update_normal(self.map_image)
            self.map_image.colorbar = self.cbar
            self.map_image.colorbar_cid = self.map_image.callbacks.connect(
                "changed", self.cbar.update_normal
            )
        else:
            self.cbar.update_normal(self.map_image)

    def _apply_colorbar_visibility(self, visible: bool) -> None:
        """Hide colorbar artists without hiding their Axes.

        Matplotlib's AxesDivider recalculates the detector Axes when the cax
        itself becomes invisible. Keep the cax visible for layout and suppress
        only its visual artists instead.
        """
        if self.cax is None:
            return
        self.cax.set_visible(True)
        alpha = None if visible else 0.0
        self.cax.patch.set_alpha(alpha)
        for spine in self.cax.spines.values():
            spine.set_alpha(alpha)
        for axis in (self.cax.xaxis, self.cax.yaxis):
            axis.label.set_alpha(alpha)
            axis.get_offset_text().set_alpha(alpha)
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                for artist in (tick.tick1line, tick.tick2line, tick.label1, tick.label2,
                               tick.gridline):
                    artist.set_alpha(alpha)
        for artist in self.cax.texts:
            artist.set_alpha(alpha)
        if self.cbar is not None:
            if self.cbar.outline is not None:
                self.cbar.outline.set_alpha(alpha)
            if self.cbar.solids is not None:
                self.cbar.solids.set_alpha(alpha)
            for artist in (*getattr(self.cbar, "lines", ()),
                           *getattr(self.cbar, "solids_patches", ()),
                           *getattr(self.cbar, "_extend_patches", ())):
                if hasattr(artist, "set_alpha"):
                    artist.set_alpha(alpha)
            dividers = getattr(self.cbar, "dividers", None)
            if dividers is not None:
                dividers.set_alpha(alpha)

    def _set_colorbar_visible(self, visible: bool) -> None:
        """Show/hide scale contents while keeping its geometry reserved."""
        self._colorbar_suppressed = not bool(visible)
        self._apply_colorbar_visibility(bool(visible))
        if not visible:
            self.range_slider.hide()
            self.contrast_popup_btn.hide()

    def _clear_axes_preserving_layout(self) -> None:
        """Clear detector artists without releasing the colorbar column."""
        divider = self._divider
        divider_position = None
        if divider is not None:
            # Before the first explicit divider position, the active Axes
            # rectangle is the host rectangle that includes map + colorbar.
            position = divider.get_position()
            if position is None:
                position = self.ax.get_position(original=True)
            divider_position = tuple(
                float(value) for value in (
                    position.bounds if hasattr(position, "bounds") else position
                )
            )
        self.ax.clear()
        if divider is not None and divider_position is not None:
            # Axes.clear() restores the SubplotSpec's full rectangle. Pin the
            # divider to the pre-clear host rectangle so the map cannot grow
            # into the scale's reserved column in the empty state.
            divider.set_position(divider_position)

    @property
    def scalebar_visible(self) -> bool:
        """Whether the optional physical scale bar is currently enabled."""
        return bool(self._display_settings.get("show_scalebar", False))

    def set_scalebar_visible(self, visible: bool) -> None:
        """Show/hide the physical scale bar without changing detector data."""
        self._display_settings["show_scalebar"] = bool(visible)
        self._update_scalebar()
        self.canvas.draw_idle()

    def set_pixel_size_um(self, pixel_size_um: float) -> None:
        """Set the detector calibration used by the optional scale bar."""
        value = float(pixel_size_um)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("Размер пикселя должен быть положительным и конечным")
        self._display_settings["pixel_size_um"] = value
        self._update_scalebar()
        self.canvas.draw_idle()

    def apply_display_settings(self, settings: dict | None = None) -> None:
        if settings is not None:
            self._display_settings = dict(settings)
        image_visible = bool(self.map_image is not None and self.map_image.get_visible())
        if image_visible and not self._peak_map_active:
            show_cbar = bool(self._display_settings.get("show_colorbar", True))
            if show_cbar:
                self._ensure_colorbar()
                self._set_colorbar_visible(True)
                self._configure_colorbar()
            else:
                # Keep the colorbar Axes in the divider as an invisible
                # placeholder; the detector viewport must not grow.
                self._set_colorbar_visible(False)
        else:
            # Peak-composite and mask-only modes do not expose scalar contrast
            # controls. Keep the colorbar allocation reserved in these modes.
            self._set_colorbar_visible(False)
        self._apply_axes_theme()
        if self.map_image is not None: self._update_scalebar()
        self.canvas.draw_idle()

    @staticmethod
    def _power_label(exponent: int) -> str:
        superscript = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"×10{superscript}"

    def _configure_colorbar(self) -> None:
        if self.cbar is None or self.map_image is None:
            return
        low, high = map(float, self.map_image.get_clim())
        span = max(abs(high - low), 1e-300)
        font = str(self._display_settings.get("font_family", "Segoe UI"))
        size = int(self._display_settings.get("tick_size", 8))
        axis = self.cbar.ax.yaxis
        axis.set_ticks_position("right")
        self.cbar.ax.tick_params(
            axis="y", which="both", labelright=True, labelleft=False, pad=1.5
        )
        axis.get_offset_text().set_visible(False)

        if self._colorbar_mode == "quantitative":
            # Numerical workflow outputs use an ordinary linear scale. Include
            # both exact bounds (especially zero) and do not reserve space for
            # a scientific-notation multiplier that would hide the baseline.
            ticks = np.linspace(low, high, 5) if high > low else np.asarray([low])
            self.cbar.set_ticks(ticks)

            def _linear_label(value, _position):
                if abs(value) < 5e-13:
                    value = 0.0
                nearest = round(value)
                return str(int(nearest)) if abs(value - nearest) <= max(1e-9, abs(value) * 1e-9) else f"{value:.3g}"

            axis.set_major_formatter(FuncFormatter(_linear_label))
            if self._cbar_multiplier is not None:
                self._cbar_multiplier.set_visible(False)
        else:
            peak = max(abs(low), abs(high))
            exponent = int(np.floor(np.log10(peak))) if np.isfinite(peak) and peak > 0 else 0
            scale = 10.0 ** exponent if -300 < exponent < 300 else 1.0
            # Keep legacy intensity-map formatting unchanged.
            ticks = MaxNLocator(nbins=5).tick_values(low, high)
            ticks = ticks[(ticks >= low + span * 0.04) & (ticks <= high - span * 0.25)]
            if len(ticks) > 4:
                ticks = ticks[np.linspace(0, len(ticks) - 1, 4, dtype=int)]
            if len(ticks) < 2:
                ticks = np.linspace(low + span * 0.28, high - span * 0.28, 3)
            self.cbar.set_ticks(ticks)
            axis.set_major_formatter(
                FuncFormatter(lambda value, _pos, denom=scale: f"{value / denom:.2f}")
            )
            if self._cbar_multiplier is None:
                self._cbar_multiplier = self.cbar.ax.text(
                    1.04, 0.985, "", transform=self.cbar.ax.transAxes,
                    ha="left", va="top", clip_on=False,
                    bbox=dict(facecolor="none", edgecolor="none", pad=0),
                )
            self._cbar_multiplier.set_visible(True)
            self._cbar_multiplier.set_position((1.03, 0.985))
            self._cbar_multiplier.set_clip_on(False)
            self._cbar_multiplier.set_text(self._power_label(exponent))
            self._cbar_multiplier.set_fontsize(size)
            self._cbar_multiplier.set_fontfamily(font)

        for tick in self.cbar.ax.yaxis.get_major_ticks():
            tick.label2.set_ha("left")
            tick.label2.set_x(1.03)
            tick.label2.set_clip_on(False)
            tick.label2.set_fontsize(size)
            tick.label2.set_fontfamily(font)

    def _on_legend_panel_raised(self, panel: FloatingLegendPanel) -> None:
        """Remember which movable legend the user most recently brought forward."""
        self._legend_stack_order = [
            item for item in self._legend_stack_order if item is not panel
        ] + [panel]
        self._raise_canvas_overlays()

    def _raise_canvas_overlays(self) -> None:
        """Keep contrast controls below every visible floating legend.

        Matplotlib's draw_event repositions and raises the Qt contrast controls.
        Re-applying the overlay order afterwards prevents them from appearing
        above a movable legend while keeping their hit targets functional when
        no legend covers them.
        """
        for control in (self.range_slider, self.contrast_popup_btn):
            if control.isVisible():
                control.raise_()
        for panel in self._legend_stack_order:
            if not panel.isHidden():
                panel.raise_()

    def _position_contrast_controls(self, _event=None) -> None:
        """Привязывает ползунок к зазору, кнопку — к шкале; затем упорядочивает overlay."""
        if not hasattr(self, "range_slider") or self.map_image is None or self.cbar is None or self.cax is None:
            self.range_slider.hide(); self.contrast_popup_btn.hide(); return
        cw, ch = max(1, self.canvas.width()), max(1, self.canvas.height())
        a, b = self.ax.get_position(), self.cax.get_position()
        slider_w = CONTRAST_RAIL_WIDTH
        gap_px = max(0, int(round((b.x0 - a.x1) * cw)))
        sy = max(0, min(ch - 1, int(round((1.0 - a.y1) * ch))))
        sh = max(1, min(ch - sy, int(round(a.height * ch))))
        if gap_px >= slider_w:
            sx = int(round((a.x1 + b.x0) * 0.5 * cw - slider_w / 2))
            self.range_slider.setGeometry(max(0, min(cw - slider_w, sx)), sy, slider_w, sh)
            self.range_slider.show()
        else: self.range_slider.hide()
        bw = max(1, int(round((b.x1 - b.x0) * cw)))
        visual_h = max(5, min(8, round(bw * 0.82))); hit_w=max(CONTRAST_BUTTON_HIT_WIDTH,bw); hit_h=max(CONTRAST_BUTTON_HIT_HEIGHT,visual_h)
        center_x=int(round((b.x0+b.x1)*0.5*cw)); by=int(round((1.0-b.y0)*ch))+1
        bx=max(0,min(cw-hit_w,center_x-hit_w//2)); by=max(0,min(ch-hit_h,by))
        self.contrast_popup_btn.set_visual_width(bw); self.contrast_popup_btn.setGeometry(bx,by,hit_w,hit_h); self.contrast_popup_btn.setPalette(self.canvas.palette()); self.contrast_popup_btn.show()
        self._raise_canvas_overlays()

    def set_theta_axis(
        self, values, current_index=None, *, axis_label: str = "θ", axis_unit: str = "°"
    ) -> None:
        """Set the physical axis represented by the compact in-map rail.

        ROI Explorer uses θ in degrees; the rocking simulator reuses the exact
        same rail for ω in arcseconds. The label is metadata only and does not
        alter the underlying scan coordinate.
        """
        axis = np.asarray(values, dtype=float).reshape(-1) if values is not None else np.empty(0, dtype=float)
        if axis.size and not np.isfinite(axis).all():
            raise ValueError("Ось среза должна содержать только конечные значения")
        self._theta_values = axis
        self._theta_axis_label = str(axis_label or "θ")
        self._theta_axis_unit = str(axis_unit or "")
        slider = self.theta_slider
        slider.blockSignals(True)
        slider.setRange(0, max(0, axis.size - 1))
        slider.setTickInterval(max(1, (axis.size - 1) // 4))
        slider.setEnabled(axis.size > 1)
        index = int(np.clip(current_index if current_index is not None else slider.value(), 0, max(0, axis.size - 1)))
        slider.setValue(index)
        slider.blockSignals(False)
        self._update_theta_label(index)

    def set_theta_index(self, index: int, *, emit: bool = True) -> int:
        """Set the compact slice rail and return the selected frame index."""
        maximum = max(0, int(self._theta_values.size) - 1)
        value = max(0, min(int(index), maximum))
        slider = self.theta_slider
        if emit:
            slider.setValue(value)
        else:
            blocked = slider.blockSignals(True)
            try:
                slider.setValue(value)
            finally:
                slider.blockSignals(blocked)
            self._update_theta_label(value)
        return int(slider.value())

    def theta_axis_values(self) -> np.ndarray:
        """Return a copy of the physical axis shown by the slice rail."""
        return self._theta_values.copy()

    def set_theta_slice_mode(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self.theta_row.show()
        self.theta_slider.setVisible(enabled)
        self.theta_value_label.setVisible(enabled)
        self._sync_theta_rail_geometry()

    def _on_theta_slider_changed(self, index: int) -> None:
        self._update_theta_label(index)
        self.theta_index_changed.emit(int(index))

    def _update_theta_label(self, index: int) -> None:
        axis_label = getattr(self, "_theta_axis_label", "θ")
        axis_unit = getattr(self, "_theta_axis_unit", "°")
        suffix = f" {axis_unit}" if axis_unit else ""
        if self._theta_values.size and 0 <= int(index) < self._theta_values.size:
            value = float(self._theta_values[int(index)])
            label_text = f"{axis_label}={value:.4g}{suffix}"
            tooltip = f"Текущий срез: {axis_label} = {value:.7g}{suffix}"
        else:
            label_text = f"{axis_label} —"
            tooltip = f"Положение среза по {axis_label}"
        if self.theta_value_label.text() != label_text:
            self.theta_value_label.setText(label_text)
        if self.theta_slider.toolTip() != tooltip:
            self.theta_slider.setToolTip(tooltip)

    def _apply_axes_theme(self) -> None:
        c = theme_colors(self._theme); s = self._display_settings; font = str(s.get("font_family", "Segoe UI"))
        self.ax.set_anchor("N")
        self.figure.set_facecolor(c["canvas"]); self.ax.set_facecolor(c["axes"])
        for axis, label in ((self.ax.xaxis, self.ax.xaxis.label), (self.ax.yaxis, self.ax.yaxis.label)):
            label.set_color(c["text"]); label.set_fontname(font); label.set_fontsize(int(s.get("label_size", 9)))
        self.ax.tick_params(axis="both", colors=c["muted"], labelsize=int(s.get("tick_size", 8)), direction="in", length=3, width=0.65, top=True, right=True, pad=3)
        for label in (*self.ax.get_xticklabels(), *self.ax.get_yticklabels()): label.set_fontname(font)
        for spine in self.ax.spines.values(): spine.set_color(c["border"]); spine.set_linewidth(0.7)
        if self.cbar is not None:
            self.cbar.ax.set_facecolor(c["axes"]); self.cbar.ax.tick_params(colors=c["muted"], labelsize=int(s.get("tick_size", 8)), direction="in", length=2.5, width=0.6, pad=2, labelright=True, labelleft=False)
            for label in self.cbar.ax.get_yticklabels(): label.set_fontname(str(s.get("font_family", "Segoe UI"))); label.set_fontsize(int(s.get("tick_size", 8))); label.set_ha("left"); label.set_clip_on(False); label.set_x(1.03)
            offset = self.cbar.ax.yaxis.get_offset_text(); offset.set_visible(False)
            if self._cbar_multiplier is not None: self._cbar_multiplier.set_color(c["muted"])
            self.cbar.outline.set_edgecolor(c["border"]); self.cbar.outline.set_linewidth(0.7)
            for spine in self.cbar.ax.spines.values(): spine.set_color(c["border"]); spine.set_linewidth(0.7)
            if self._colorbar_suppressed:
                self._apply_colorbar_visibility(False)
        self.canvas.setStyleSheet(f"background:{c['canvas']};")

    def _update_scalebar(self) -> None:
        if self._scalebar_artist is not None:
            try: self._scalebar_artist.remove()
            except (ValueError, AttributeError): pass
            self._scalebar_artist = None
        s = self._display_settings
        if not bool(s.get("show_scalebar", False)) or self.map_image is None: return
        try:
            pixel_um, length_um = float(s.get("pixel_size_um", 55.0)), float(s.get("scalebar_um", 2000.0))
            if not np.isfinite(pixel_um) or not np.isfinite(length_um) or pixel_um <= 0 or length_um <= 0: return
            size_data = length_um / pixel_um
            xlim = self.ax.get_xlim()
            if size_data >= abs(xlim[1] - xlim[0]) * 0.72: return
            label = f"{length_um/1000:g} mm" if length_um >= 1000 else f"{length_um:g} µm"
            font = FontProperties(family=str(s.get("font_family", "Segoe UI")), size=int(s.get("scalebar_font_size", 9)), weight="bold")
            bar_color = "#f5f7fa"
            self._scalebar_artist = AnchoredSizeBar(self.ax.transData, size_data, label, loc="lower left", pad=0.45,
                color=bar_color, frameon=False, size_vertical=1.0, fontproperties=font, sep=3, borderpad=0.45)
            self._scalebar_artist.set_zorder(8); self.ax.add_artist(self._scalebar_artist)
        except (TypeError, ValueError, RuntimeError):
            self._scalebar_artist = None

    @staticmethod
    def _axis_centers(values, size, name):
        a = np.arange(size, dtype=float) if values is None else np.asarray(values, dtype=float)
        if a.ndim != 1 or a.size != size or not np.all(np.isfinite(a)):
            raise ValueError(f"{name}: ожидалась конечная 1D-ось длины {size}")
        if a.size > 1 and (not np.all(np.diff(a) > 0) or not np.allclose(np.diff(a), np.diff(a)[0])):
            raise ValueError(f"{name} должна быть равномерной и строго возрастающей")
        step = float(np.diff(a)[0]) if a.size > 1 else 1.0
        return a, (float(a[0] - step / 2), float(a[-1] + step / 2))

    @staticmethod
    def _nearest_axis_index(values, coordinate):
        a = np.asarray(values, dtype=float)
        step = float(np.diff(a)[0]) if a.size > 1 else 1.0
        if coordinate < a[0] - step / 2 or coordinate > a[-1] + step / 2:
            return None
        j = int(np.searchsorted(a, coordinate).clip(0, len(a) - 1))
        if j and abs(a[j - 1] - coordinate) <= abs(a[j] - coordinate): j -= 1
        return j

    @staticmethod
    def _format_hover_intensity(value) -> str:
        """Format one scalar map sample without accepting RGBA/vector values."""
        try:
            if value is None or np.ma.is_masked(value):
                return "N/A"
            scalar = np.asarray(value)
            if scalar.size != 1:
                return "N/A"
            number = float(scalar.reshape(-1)[0])
            return f"{number:.1f}" if np.isfinite(number) else "N/A"
        except (TypeError, ValueError, OverflowError):
            return "N/A"
        

    def draw_peak_count_map(
        self,
        peak_count_map,
        intensity_map,
        title: str,
        *,
        x_coords=None,
        y_coords=None,
        valid_mask_yx=None,
    ) -> None:
        """Render peak count as discrete hue and integrated intensity as alpha.

        The regular scalar colorbar/contrast rail is intentionally replaced by
        the movable 2D legend: the two visual channels are coupled, not one
        ordinary scalar map.
        """
        self.clear_branch_footprints(draw=False)
        self.clear_mask_overlay(hide_legend=False, draw=False)
        counts = np.asarray(peak_count_map, dtype=float)
        intensity = np.asarray(intensity_map, dtype=float)
        if counts.ndim != 2 or intensity.shape != counts.shape:
            raise ValueError("peak_count_map и intensity_map должны иметь одинаковую 2D-форму")
        rgba, intensity_range = peak_count_rgba(
            counts, intensity, theme=self._theme, valid_mask_yx=valid_mask_yx
        )
        self._cursor_intensity_map = intensity
        self.map_title_label.setText(str(title))
        self._x_coords, x_edges = self._axis_centers(x_coords, counts.shape[1], "x_coords")
        self._y_coords, y_edges = self._axis_centers(y_coords, counts.shape[0], "y_coords")
        extent = (x_edges[0], x_edges[1], y_edges[0], y_edges[1])

        # A peak-count composite has no scalar colorbar, but its column remains
        # reserved so switching display modes never changes detector geometry.
        self._set_colorbar_visible(False)
        self.range_slider.hide()
        self.contrast_popup_btn.hide()
        first_draw = self.map_image is None
        if first_draw:
            self._clear_axes_preserving_layout()
            self.map_image = self.ax.imshow(
                rgba, origin="lower", interpolation="nearest", aspect="auto", extent=extent
            )
        else:
            old_xlim, old_ylim = self.ax.get_xlim(), self.ax.get_ylim()
            self.map_image.set_data(rgba)
            self.map_image.set_extent(extent)
            self.map_image.set_alpha(None)
            self.ax.set_xlim(old_xlim)
            self.ax.set_ylim(old_ylim)

        self.ax.set_xlabel("Detector X (source pixels)")
        self.ax.set_ylabel("Detector Y (source pixels)")
        self.ax.set_title("")
        self.ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        self.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_anchor("N")
        colors = theme_colors(self._theme)
        self.ax.set_facecolor("#000000" if self._theme == "dark" else "#ffffff")
        self.ax.grid(True, color=colors["grid"], linestyle=":", linewidth=0.55, alpha=0.34)
        low, high = intensity_range
        if np.isfinite(low) and np.isfinite(high):
            label = f"I по θ · {low:.3g}–{high:.3g}"
        else:
            label = "Интегральная интенсивность I"
        self.peak_count_legend.set_alpha_gradient_rows(
            [
                LegendEntry("1", "#1f77b4"),
                LegendEntry("2", "#d62728"),
                LegendEntry("3", "#2ca02c"),
                LegendEntry("4", "#ff7f0e"),
                LegendEntry("5+", "#9467bd"),
            ],
            axis_label=label + " · низкая → высокая",
        )
        self._peak_map_active = True
        self.peak_count_legend.set_panel_palette(self.canvas.palette())
        self._apply_axes_theme()
        # Preserve the pure black/white base used by plot_peak_count_map().
        self.ax.set_facecolor("#000000" if self._theme == "dark" else "#ffffff")
        self._update_scalebar()
        self.peak_count_legend.show_on_canvas()
        self.canvas.draw_idle()

    def clear_mask_overlay(self, *, hide_legend: bool = True, draw: bool = False) -> None:
        """Remove only the categorical mask artist; scalar image and geometry survive."""
        changed = False
        artist = self._mask_overlay_image
        self._mask_overlay_image = None
        if artist is not None:
            try:
                artist.remove()
                changed = True
            except (ValueError, AttributeError, RuntimeError):
                pass
        if hide_legend and not self.peak_count_legend.isHidden():
            self.peak_count_legend.hide_on_canvas()
            changed = True
        if draw and changed:
            self.canvas.draw_idle()

    def show_empty_state(self, message: str = "Выберите карту в поле Map") -> None:
        """Reset every map-owned artist before showing an empty selection.

        The widget owns more than the visible Axes children: it also stores
        image/colorbar references, selector callbacks and overlay state.  A
        caller must not clear ``ax`` directly, otherwise the next ``draw_map``
        can try to update a detached ``AxesImage`` instead of creating one.
        """
        # Selectors own Matplotlib event connections as well as artists. Tear
        # down both the active selector and one temporarily paused for picking.
        selectors = (self._current_selector, self._pixel_pick_paused_selector)
        removed: set[int] = set()
        for selector in selectors:
            if selector is None or id(selector) in removed:
                continue
            removed.add(id(selector))
            try:
                selector.remove()
            except (AttributeError, RuntimeError, ValueError):
                # The Axes may already have been reset by an earlier teardown.
                pass
        self._current_selector = None
        self._pixel_pick_paused_selector = None

        # Remove overlays while their artists still belong to the old Axes.
        self.clear_branch_footprints(draw=False)
        self.clear_mask_overlay(hide_legend=True, draw=False)
        self.peak_count_legend.hide_on_canvas()

        # Hide the scale, but deliberately retain its Axes and divider slot.
        # Removing the colorbar would make the empty detector view wider than
        # the same view with a scalar map selected.
        self._set_colorbar_visible(False)
        self.figure.subplots_adjust(right=MAP_FIGURE_RIGHT)

        if self._scalebar_artist is not None:
            try:
                self._scalebar_artist.remove()
            except (AttributeError, RuntimeError, ValueError):
                pass
            self._scalebar_artist = None

        self.range_slider.hide()
        self.contrast_popup_btn.hide()
        self._pan_active = False
        self._pan_start_x_px = None
        self._pan_start_y_px = None
        self._pan_start_xlim = None
        self._pan_start_ylim = None

        # Clear ownership references together. ``map_image is None`` is the
        # invariant that forces the next draw to create a fresh AxesImage.
        self.map_image = None
        self._mask_overlay_image = None
        self._cursor_intensity_map = None
        self._display_source_image = None
        self._display_base_limits = (None, None)
        self._display_symmetric_autocontrast = False
        self._x_coords = None
        self._y_coords = None
        self._peak_map_active = False
        self._colorbar_mode = "continuous"
        self._branch_footprint_images.clear()
        self._branch_footprint_contours.clear()
        self._branch_footprint_legend = None
        self._branch_footprint_note = None
        self._branch_footprint_provenance_note = None

        self._clear_axes_preserving_layout()
        self.ax.set_axis_off()
        self.ax.text(
            0.5, 0.5, str(message),
            ha="center", va="center", transform=self.ax.transAxes,
            color=theme_colors(self._theme)["muted"], fontsize=9,
        )
        self.map_title_label.setText(str(message))
        self.coord_label.setText("")
        self.canvas.setCursor(
            Qt.CursorShape.CrossCursor if self._pixel_pick_mode else Qt.CursorShape.ArrowCursor
        )
        self.canvas.draw_idle()

    def draw_mask_only_background(
        self, shape_yx, title: str, *, x_coords=None, y_coords=None,
    ) -> None:
        """Prepare detector axes with no scalar layer (for mask-only display).

        A hidden image artist retains the established detector-grid geometry so
        ROI selectors, scalebar placement and later in-place map updates remain
        compatible with the standard map renderer.
        """
        shape = tuple(map(int, shape_yx))
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError(f"Ожидалась положительная 2D-форма детектора, получено {shape}")
        x_centers, _ = self._axis_centers(x_coords, shape[1], "x_coords")
        y_centers, _ = self._axis_centers(y_coords, shape[0], "y_coords")
        same_grid = bool(
            self.map_image is not None
            and np.shape(self.map_image.get_array()) == shape
            and self._x_coords is not None and self._y_coords is not None
            and np.array_equal(np.asarray(self._x_coords), x_centers)
            and np.array_equal(np.asarray(self._y_coords), y_centers)
        )
        if not same_grid:
            self.draw_map(
                np.zeros(shape, dtype=np.float32), str(title), "gray", 0.0, 1.0,
                x_coords=x_centers, y_coords=y_centers, colorbar_mode="continuous",
            )
        else:
            # Keep the user's pan/zoom and the detector Axes geometry when only
            # the scalar layer is hidden. Reusing the existing AxesImage avoids
            # a needless autoscale/layout pass on every Map → — transition.
            self.clear_branch_footprints(draw=False)
            self.clear_mask_overlay(hide_legend=True, draw=False)
            self.map_image.set_data(np.zeros(shape, dtype=np.float32))
            self.map_image.set_clim(0.0, 1.0)
            self.map_image.set_visible(False)
            self._cursor_intensity_map = None
            self.map_title_label.setText(str(title))
        self.map_image.set_visible(False)
        self._cursor_intensity_map = None
        self._peak_map_active = False
        # Mask-only mode keeps the exact detector viewport allocated for the
        # scalar map; only the colorbar itself is hidden.
        self._set_colorbar_visible(False)
        self.range_slider.hide()
        self.contrast_popup_btn.hide()
        self.ax.set_facecolor("#000000" if self._theme == "dark" else "#ffffff")
        self.map_title_label.setText(str(title))
        self._apply_axes_theme()
        self._update_scalebar()

    def draw_categorical_mask(
        self, mask_yx, title: str, *, x_coords=None, y_coords=None,
        strength_map=None, valid_mask_yx=None, labels=None,
        colors=None, strength_label: str = "", binary: bool = False,
    ) -> None:
        """Overlay categorical pixels without changing source arrays or axes limits.

        The category determines hue. When a scalar Map is selected, its values
        determine opacity using the established 5th/99th-percentile, 0.6-power
        law shared with the historical peak-count renderer. Zero-category
        pixels remain transparent, leaving the full scalar map visible below.
        """
        from matplotlib.colors import to_rgba
        from roc_mcs.visualization.peak_count_map import PEAK_COUNT_COLORS

        values = np.asarray(mask_yx)
        if values.ndim != 2:
            raise ValueError(f"Mask должна быть 2D-картой, получено {values.shape}")
        height, width = values.shape
        if self.map_image is None:
            self.draw_mask_only_background(values.shape, title, x_coords=x_coords, y_coords=y_coords)
        elif self._x_coords is None or self._y_coords is None:
            self._x_coords, _ = self._axis_centers(x_coords, width, "x_coords")
            self._y_coords, _ = self._axis_centers(y_coords, height, "y_coords")

        if self._mask_overlay_image is not None:
            self.clear_mask_overlay(hide_legend=False, draw=False)

        scalar = None if strength_map is None else np.asarray(strength_map, dtype=np.float64)
        if scalar is not None and scalar.shape != values.shape:
            raise ValueError(f"Map {scalar.shape} и Mask {values.shape} имеют разные detector-grid формы")
        valid = np.isfinite(values.astype(float, copy=False))
        if valid_mask_yx is not None:
            mask_valid = np.asarray(valid_mask_yx, dtype=bool)
            if mask_valid.shape != values.shape:
                raise ValueError("valid_mask_yx должна совпадать с формой Mask")
            valid &= mask_valid

        if binary:
            category_indices = np.where(np.asarray(values, dtype=bool), 1, 0)
            palette = [str((colors or {}).get(1, "#E69F00"))]
            legend_labels = [str((labels or {}).get(1, "Пиксели маски"))]
        else:
            numeric = np.asarray(values, dtype=np.float64)
            category_indices = np.where(valid & (numeric > 0), np.clip(np.rint(numeric), 1, 5), 0).astype(np.int16)
            palette = [str((colors or {}).get(i, PEAK_COUNT_COLORS[i - 1])) for i in range(1, 6)]
            legend_labels = [str((labels or {}).get(i, str(i) if i < 5 else "5+")) for i in range(1, 6)]

        if scalar is None:
            alpha = np.ones(values.shape, dtype=np.float64)
            scalar_range = None
        else:
            scalar_valid = np.isfinite(scalar) & valid
            finite_strength = scalar[scalar_valid]
            if finite_strength.size:
                low, high = (float(item) for item in np.percentile(finite_strength, [5.0, 99.0]))
            else:
                low, high = 0.0, 1.0
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                alpha = np.ones(values.shape, dtype=np.float64)
            else:
                alpha = np.clip((scalar - low) / (high - low), 0.0, 1.0) ** 0.6
            # A mask pixel must remain inspectable when its base-map value is
            # NaN (notably detector bad-pixel exclusions). Finite scalar values
            # control opacity; missing scalar values use full mask opacity.
            alpha = np.where(scalar_valid, alpha, 1.0)
            scalar_range = (low, high)

        rgba = np.zeros((height, width, 4), dtype=np.float32)
        for category, color in enumerate(palette, start=1):
            try:
                rgb = to_rgba(color)[:3]
            except (TypeError, ValueError):
                rgb = to_rgba(PEAK_COUNT_COLORS[min(category - 1, 4)])[:3]
            selected = (category_indices == category) & valid
            rgba[selected, :3] = rgb
            rgba[selected, 3] = alpha[selected]

        _, x_edges = self._axis_centers(self._x_coords if x_coords is None else x_coords, width, "x_coords")
        _, y_edges = self._axis_centers(self._y_coords if y_coords is None else y_coords, height, "y_coords")
        extent = (x_edges[0], x_edges[1], y_edges[0], y_edges[1])
        axes_state = {
            "xlim": self.ax.get_xlim(), "ylim": self.ax.get_ylim(),
            "aspect": self.ax.get_aspect(), "adjustable": self.ax.get_adjustable(),
            "anchor": self.ax.get_anchor(),
            "autoscalex": self.ax.get_autoscalex_on(), "autoscaley": self.ax.get_autoscaley_on(),
        }
        self._mask_overlay_image = self.ax.imshow(
            rgba, origin="lower", extent=extent, interpolation="nearest",
            zorder=MASK_OVERLAY_ZORDER, aspect=axes_state["aspect"],
        )
        self.ax.set_aspect(axes_state["aspect"], adjustable=axes_state["adjustable"], anchor=axes_state["anchor"])
        self.ax.set_xlim(axes_state["xlim"]); self.ax.set_ylim(axes_state["ylim"])
        self.ax.set_autoscalex_on(axes_state["autoscalex"]); self.ax.set_autoscaley_on(axes_state["autoscaley"])
        self.map_title_label.setText(str(title))

        if binary:
            entries = [LegendEntry(legend_labels[0], palette[0])]
            self.peak_count_legend.set_entries(entries)
        else:
            present = sorted(int(value) for value in np.unique(category_indices) if int(value) > 0)
            entries = [LegendEntry(legend_labels[value - 1], palette[value - 1]) for value in present]
            if scalar_range is not None and entries:
                label = str(strength_label or "Выбранная Map")
                self.peak_count_legend.set_alpha_gradient_rows(
                    entries, axis_label=f"{label} · низкая → высокая"
                )
            else:
                self.peak_count_legend.set_entries(entries)
        self.peak_count_legend.set_panel_palette(self.canvas.palette())
        self.peak_count_legend.show_on_canvas()
        self._apply_axes_theme()
        if self.map_image is not None and not self.map_image.get_visible():
            self.ax.set_facecolor("#000000" if self._theme == "dark" else "#ffffff")
        self._update_scalebar()
        self.canvas.draw_idle()

    def _set_log_scale_available(self, available: bool) -> None:
        """Disable log10 for signed maps instead of clipping negative values."""
        model = self.display_scale_combo.model()
        item = model.item(self.display_scale_combo.findData("log")) if hasattr(model, "item") else None
        if item is not None:
            item.setEnabled(bool(available))
        if not available and self.display_scale_combo.currentData() == "log":
            blocked = self.display_scale_combo.blockSignals(True)
            try:
                self.display_scale_combo.setCurrentIndex(
                    max(0, self.display_scale_combo.findData("linear"))
                )
            finally:
                self.display_scale_combo.blockSignals(blocked)

    def _prepare_display_image(self, source, vmin, vmax):
        """Prepare only the presentation array; source values remain untouched."""
        image = np.asarray(source, dtype=np.float64)
        finite = image[np.isfinite(image)]
        scale = str(self.display_scale_combo.currentData() or "linear")
        log_available = bool(
            finite.size and np.all(finite >= 0.0) and np.any(finite > 0.0)
        )
        self._set_log_scale_available(log_available)
        if scale == "log" and not log_available:
            scale = "linear"

        if finite.size == 0:
            low, high = 0.0, 1.0
        elif self.auto_contrast_check.isChecked():
            p_low = float(self.low_pct.value())
            p_high = float(self.high_pct.value())
            if p_high <= p_low:
                p_high = min(100.0, p_low + 1.0)
            if self._display_symmetric_autocontrast:
                limit = float(np.percentile(np.abs(finite), p_high))
                if not np.isfinite(limit) or limit <= 0.0:
                    limit = max(float(np.max(np.abs(finite))), 1.0e-12)
                low, high = -limit, limit
            else:
                low, high = (float(v) for v in np.percentile(finite, [p_low, p_high]))
        else:
            base_low, base_high = self._display_base_limits
            low = float(np.min(finite)) if base_low is None or not np.isfinite(base_low) else float(base_low)
            high = float(np.max(finite)) if base_high is None or not np.isfinite(base_high) else float(base_high)

        if scale == "log":
            positive = finite[finite > 0.0]
            positive_max = float(np.max(positive)) if positive.size else 1.0
            floor = max(positive_max * 1.0e-8, np.finfo(np.float64).tiny)
            display = np.full(image.shape, np.nan, dtype=np.float64)
            finite_mask = np.isfinite(image)
            display[finite_mask] = np.log10(np.maximum(image[finite_mask], floor))
            low = math_log10(max(float(low), floor))
            high = math_log10(max(float(high), floor))
        else:
            display = image

        if not np.isfinite(low):
            low = float(np.nanmin(display)) if np.isfinite(display).any() else 0.0
        if not np.isfinite(high):
            high = float(np.nanmax(display)) if np.isfinite(display).any() else low + 1.0
        if high <= low:
            high = low + max(abs(low) * 1.0e-9, 1.0e-12)
        return display, Normalize(vmin=low, vmax=high, clip=False)

    def _apply_display_options_to_current_map(self, *_args) -> None:
        """Re-render the existing scalar artist without destroying ROI/mask overlays."""
        if self.map_image is None or self._display_source_image is None:
            return
        display, norm = self._prepare_display_image(
            self._display_source_image, *self._display_base_limits
        )
        self.map_image.set_data(display)
        self.map_image.set_cmap(mpl_colormap(self.current_cmap))
        self.map_image.set_norm(norm)
        if self.cbar is not None:
            self.cbar.update_normal(self.map_image)
            self._configure_colorbar()
        self.canvas.draw_idle()

    def draw_map(
        self, img, title: str, cmap: str, vmin: float | None, vmax: float | None, *,
        x_coords=None, y_coords=None, colorbar_mode: str = "continuous",
        symmetric_autocontrast: bool = False,
    ) -> None:
        """Draw a detector map while retaining raw values for readout/analysis."""
        self.clear_branch_footprints(draw=False)
        self.clear_mask_overlay(hide_legend=False, draw=False)
        self._peak_map_active = False
        mode = str(colorbar_mode).lower()
        if mode not in {"continuous", "quantitative"}:
            raise ValueError(f"Неизвестный режим цветовой шкалы: {colorbar_mode!r}")
        self._colorbar_mode = mode
        self.peak_count_legend.hide_on_canvas()
        source = np.asarray(img, dtype=np.float64)
        if source.ndim != 2:
            raise ValueError(f"Ожидалась 2D-карта, получена форма {source.shape}")
        self._display_source_image = source.copy()
        self._display_base_limits = (vmin, vmax)
        self._display_symmetric_autocontrast = bool(symmetric_autocontrast)
        self._cursor_intensity_map = source
        self.map_title_label.setText(str(title))
        self.current_cmap = str(cmap or self.current_cmap)
        display, norm = self._prepare_display_image(
            self._display_source_image, vmin, vmax
        )
        self._x_coords, x_edges = self._axis_centers(x_coords, source.shape[1], "x_coords")
        self._y_coords, y_edges = self._axis_centers(y_coords, source.shape[0], "y_coords")
        extent = (x_edges[0], x_edges[1], y_edges[0], y_edges[1])
        first_draw = self.map_image is None

        if first_draw:
            self._clear_axes_preserving_layout()
            self.ax.set_xlabel("Detector X (source pixels)")
            self.ax.set_ylabel("Detector Y (source pixels)")
            self.ax.set_title("")
            self.ax.grid(False)
            self.ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True)); self.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            self.ax.set_aspect("equal", adjustable="box"); self.ax.set_anchor("N")
            self.map_image = self.ax.imshow(
                display, origin="lower", cmap=mpl_colormap(self.current_cmap), interpolation="nearest",
                extent=extent, norm=norm,
            )
            self.ax.set_xlim(x_edges)
            self.ax.set_ylim(y_edges)
        else:
            old_xlim, old_ylim = self.ax.get_xlim(), self.ax.get_ylim()
            self.map_image.set_data(display)
            self.map_image.set_extent(extent)
            self.map_image.set_cmap(mpl_colormap(self.current_cmap))
            self.map_image.set_norm(norm)
            self.map_image.set_visible(True)
            self.ax.set_xlabel("Detector X (source pixels)")
            self.ax.set_ylabel("Detector Y (source pixels)")
            self.ax.set_title("")
            self.ax.grid(False)
            self.ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True)); self.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            self.ax.set_aspect("equal", adjustable="box"); self.ax.set_anchor("N")
            self.ax.set_xlim(old_xlim)
            self.ax.set_ylim(old_ylim)

        show_cbar = bool(self._display_settings.get("show_colorbar", True))
        if show_cbar:
            self._ensure_colorbar()
            self._set_colorbar_visible(True)
            self._configure_colorbar()
        else:
            self._set_colorbar_visible(False)
        self._apply_axes_theme(); self._configure_colorbar(); self._update_scalebar()
        if first_draw and self.roi_btn.isChecked() and not self._pixel_pick_mode:
            self._apply_current_roi_tool(active=True)
        self.canvas.draw_idle()

    def update_theta_preview_image(
        self, img, title: str, *, clim: tuple[float, float] | None = None
    ) -> None:
        """Update a θ-range preview while preserving its existing overlays."""
        image = np.asarray(img, dtype=np.float64)
        if image.ndim != 2:
            raise ValueError(
                f"Ожидалась 2D-карта для предпросмотра θ, получена форма {image.shape}"
            )
        if self.map_image is None:
            self.draw_map(
                image, title, self.current_cmap,
                None if clim is None else clim[0], None if clim is None else clim[1],
                x_coords=self._x_coords, y_coords=self._y_coords,
            )
            return
        self._display_source_image = image.copy()
        self._cursor_intensity_map = image
        if clim is not None:
            self._display_base_limits = (float(clim[0]), float(clim[1]))
        display, norm = self._prepare_display_image(
            self._display_source_image, *self._display_base_limits
        )
        self.map_image.set_data(display)
        self.map_image.set_norm(norm)
        if self.cbar is not None:
            self.cbar.update_normal(self.map_image)
        label = str(title)
        if self.map_title_label.text() != label:
            self.map_title_label.setText(label)
        self.canvas.draw_idle()

    @staticmethod
    def _hollow_picker(artist, event) -> tuple[bool, dict]:
        """
        Статический пикер с постоянным жизненным циклом.
        Перехватывает клики только на контуре (границе) рамки.
        """
        if event.xdata is None or event.ydata is None:
            return False, {}
        w2 = artist._roi_width / 2.0
        h2 = artist._roi_height / 2.0
        u, v = artist._roi_inv_trans.transform((event.xdata, event.ydata)) # Перевод координат мыши в локальную плоскую систему координат (u, v)
                                                                           # с центром в (0,0) и без учета поворота рамки с помощью обратной матрицы
        # (динамически подстраивается под шаг сетки):
        EDGE_TOLERANCE = float(getattr(artist, "_roi_edge_tolerance", 1.5))   # Толерантность захвата границы (в единицах осей - пикселях матрицы).
                                                                              # Если матрица 256x256, значение 1.5 означает полтора пикселя в обе стороны.        
        in_outer = (abs(u) <= w2 + EDGE_TOLERANCE) and (abs(v) <= h2 + EDGE_TOLERANCE)                # Проверяем попадание во внешний габарит (границы рамки + допуск)
        in_inner = (abs(u) < max(0, w2 - EDGE_TOLERANCE)) and (abs(v) < max(0, h2 - EDGE_TOLERANCE))  # Проверяем попадание во внутреннюю пустоту (границы рамки - допуск)
        is_hit = in_outer and not in_inner                                                            # Клик валиден ТОЛЬКО если мы в габарите, но НЕ в пустоте
        return is_hit, {}




    def clear_branch_footprints(self, *, draw: bool = False) -> None:
        """Remove display-only branch occupancy overlays from the detector map."""
        changed = False
        for artist in self._branch_footprint_images:
            try:
                artist.remove()
                changed = True
            except (ValueError, AttributeError, RuntimeError):
                pass
        self._branch_footprint_images.clear()
        for contour in self._branch_footprint_contours:
            try:
                contour.remove()
                changed = True
            except (ValueError, AttributeError, RuntimeError):
                # Older Matplotlib versions may not expose QuadContourSet.remove.
                for collection in getattr(contour, "collections", ()):
                    try:
                        collection.remove()
                        changed = True
                    except (ValueError, AttributeError, RuntimeError):
                        pass
        self._branch_footprint_contours.clear()
        if not self._branch_footprint_legend_panel.isHidden():
            self._branch_footprint_legend_panel.hide_on_canvas()
            changed = True
        self._branch_footprint_legend = None
        if self._branch_footprint_note is not None:
            try:
                self._branch_footprint_note.remove()
                changed = True
            except (ValueError, AttributeError, RuntimeError):
                pass
            self._branch_footprint_note = None
        if self._branch_footprint_provenance_note is not None:
            try:
                self._branch_footprint_provenance_note.remove()
                changed = True
            except (ValueError, AttributeError, RuntimeError):
                pass
            self._branch_footprint_provenance_note = None
        if draw and changed:
            self.canvas.draw_idle()

    def draw_branch_footprints(
        self,
        footprint_layers,
        branch_colors,
        *,
        alpha: float = 0.45,
        contour_level: float = 0.35,
        max_legend_entries: int = 8,
    ) -> int:
        """Render normalized branch-occupancy masks as one efficient XY overlay.

        Only one detector-sized RGBA canvas and one contour LineCollection are
        retained, regardless of selected branch count. Per-branch masks are
        consumed one at a time in ascending median-theta painter order. The
        source branch catalogue and quantitative map are never modified.
        """
        self.clear_branch_footprints(draw=False)
        if self.map_image is None:
            return 0
        if self._cursor_intensity_map is not None:
            height, width = np.asarray(self._cursor_intensity_map).shape
        elif self._x_coords is not None and self._y_coords is not None:
            height, width = len(self._y_coords), len(self._x_coords)
        else:
            return 0
        try:
            opacity = float(alpha)
            level = float(contour_level)
        except (TypeError, ValueError, OverflowError):
            return 0
        if not np.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
            return 0
        if not np.isfinite(level) or not 0.0 < level < 1.0:
            return 0

        x_centers, x_edges = self._axis_centers(self._x_coords, width, "x_coords")
        y_centers, y_edges = self._axis_centers(self._y_coords, height, "y_coords")
        extent = (x_edges[0], x_edges[1], y_edges[0], y_edges[1])
        rgba_canvas = np.zeros((height, width, 4), dtype=np.float32)
        colors = dict(branch_colors or {})
        rendered: list[tuple[int, str]] = []
        contour_segments: list[np.ndarray] = []
        contour_colors: list[str] = []

        from matplotlib.colors import to_hex
        from matplotlib.lines import Line2D
        from matplotlib.collections import LineCollection
        import contourpy
        from roc_mcs.analysis.branch_display import composite_footprint_rgba_inplace

        for branch_id, mask, _median_theta in footprint_layers:
            try:
                branch_id = int(branch_id)
                color = to_hex(str(colors.get(branch_id, "#4C9FD6")))
                data = np.asarray(mask, dtype=np.float32)
            except (TypeError, ValueError, OverflowError):
                continue
            if data.shape != (height, width) or not np.isfinite(data).any():
                continue
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            data = np.clip(data, 0.0, 1.0, out=data)
            if float(np.max(data)) <= 0.0:
                continue
            try:
                composited = composite_footprint_rgba_inplace(
                    rgba_canvas, data, color, opacity=opacity,
                )
            except ValueError:
                continue
            if not composited:
                continue
            rendered.append((branch_id, color))

            if float(np.max(data)) >= level and height >= 2 and width >= 2:
                # contourpy is Matplotlib's contour engine. It returns data-space
                # line segments without attaching transient artists to Axes or
                # modifying its data limits/autoscaling state.
                try:
                    generator = contourpy.contour_generator(
                        x=np.asarray(x_centers, dtype=np.float64),
                        y=np.asarray(y_centers, dtype=np.float64),
                        z=data,
                        line_type="Separate",
                    )
                    for segment in generator.lines(level):
                        points = np.asarray(segment, dtype=np.float64)
                        if points.ndim == 2 and points.shape[0] >= 2 and np.isfinite(points).all():
                            contour_segments.append(points)
                            contour_colors.append(color)
                except (ValueError, RuntimeError):
                    # A contour can be absent for a sparse/single-pixel mask;
                    # its soft occupancy layer is still useful and remains valid.
                    pass

        if not rendered:
            return 0

        # Footprints are display-only: adding them must not reset the detector
        # map's physical aspect ratio, visible extent, or autoscale policy.
        axes_state = {
            "xlim": self.ax.get_xlim(),
            "ylim": self.ax.get_ylim(),
            "aspect": self.ax.get_aspect(),
            "adjustable": self.ax.get_adjustable(),
            "anchor": self.ax.get_anchor(),
            "autoscalex": self.ax.get_autoscalex_on(),
            "autoscaley": self.ax.get_autoscaley_on(),
        }
        image = self.ax.imshow(
            rgba_canvas, origin="lower", extent=extent,
            interpolation="bilinear", zorder=4, aspect=axes_state["aspect"],
        )
        self.ax.set_aspect(
            axes_state["aspect"], adjustable=axes_state["adjustable"],
            anchor=axes_state["anchor"],
        )
        self.ax.set_xlim(axes_state["xlim"])
        self.ax.set_ylim(axes_state["ylim"])
        self.ax.set_autoscalex_on(axes_state["autoscalex"])
        self.ax.set_autoscaley_on(axes_state["autoscaley"])
        self._branch_footprint_images.append(image)
        if contour_segments:
            contours = LineCollection(
                contour_segments, colors=contour_colors,
                linewidths=1.15, alpha=0.88, zorder=5,
                capstyle="round", joinstyle="round",
            )
            self.ax.add_collection(contours, autolim=False)
            self._branch_footprint_contours.append(contours)

        # Keep every selected branch individually identifiable.  The shared
        # FloatingLegendPanel provides a scrollable list when many branches are
        # selected, and remains movable/resizable/collapsible like the
        # peak-count legend.  Starting at the upper-left avoids the latter's
        # default upper-right placement when both overlays are visible.
        self._branch_footprint_legend_panel.set_entries([
            LegendEntry(f"Ветвь {branch_id}", color)
            for branch_id, color in rendered
        ])
        self._branch_footprint_legend_panel.set_panel_palette(self.canvas.palette())
        self._branch_footprint_legend_panel.show_on_canvas(position=QPoint(10, 10))

        # Geometry and legend carry the required context; no inline caption is
        # added to the axes so the detector field remains visually unobstructed.
        self._branch_footprint_provenance_note = None
        self.canvas.draw_idle()
        return len(rendered)

    def draw_rois(self, roi_data_list: list) -> dict:
        """Отрисовывает квадратики, линии и точки ROI поверх карты."""
        # 1. Безопасная очистка: удаляем только те объекты, которые принадлежат ROI
        [p.remove() for p in reversed(self.ax.patches) if hasattr(p, '_roi_id')]
        [l.remove() for l in reversed(self.ax.lines) if hasattr(l, '_roi_id')]
        
        map_patches = {}        
        for data in roi_data_list:
            roi_id = data['id']
            roi_type = data.get('type', 'rect')  # По умолчанию rect для совместимости
            
            # Общие визуальные параметры выносим наверх
            lw = 2.2 if data['is_selected'] else 1.6
            alpha = 1.0 if data['is_selected'] else 0.85
            color = data['color']
            
            # --- ТОЧКА ---
            if roi_type == "point":
                point = Line2D(
                    [data['cx']], [data['cy']], 
                    marker='+', markersize=12, 
                    color=color, markeredgewidth=lw, 
                    linestyle='None', alpha=alpha,
                    zorder=PINNED_ROI_ZORDER,
                )
                point._roi_id = roi_id
                point.set_picker(5)  # Стандартный радиус клика 5 пикселей (т.к. у точки нет рамки)
                self.ax.add_line(point)
                map_patches[roi_id] = point

            # --- ЛИНИЯ ---
            elif roi_type == "line":
                corners = data['corners']
                line = Line2D(
                    corners[:, 0], corners[:, 1], 
                    color=color, linewidth=lw, alpha=alpha,
                    zorder=PINNED_ROI_ZORDER,
                )
                line._roi_id = roi_id
                line.set_picker(5)   # Радиус захвата линии 5 пикселей
                self.ax.add_line(line)
                map_patches[roi_id] = line

            # --- ПРЯМОУГОЛЬНИК (Твоя идеальная логика без изменений) ---
            else:
                rect = Rectangle(
                    (-data['width'] / 2.0, -data['height'] / 2.0),
                    data['width'],
                    data['height'],
                    fill=False,
                    linewidth=lw,
                    linestyle="-",
                    edgecolor=color,
                    alpha=alpha,
                    zorder=PINNED_ROI_ZORDER,
                )
                # Изолируем аффинное преобразование
                affine = Affine2D().rotate_deg(data['angle']).translate(data['cx'], data['cy'])
                rect.set_transform(affine + self.ax.transData)
                
                # Инжектируем атрибуты геометрии для пикера
                rect._roi_id = roi_id 
                rect._roi_width = data['width']
                rect._roi_height = data['height']
                rect._roi_inv_trans = affine.inverted()
                dx = float(np.diff(self._x_coords)[0]) if len(self._x_coords) > 1 else 1.0
                dy = float(np.diff(self._y_coords)[0]) if len(self._y_coords) > 1 else 1.0
                rect._roi_edge_tolerance = max(1.5, dx / 2, dy / 2)
                
                rect.set_picker(self._hollow_picker)  # Здесь оставляем твой умный пикер!
                self.ax.add_patch(rect)
                map_patches[roi_id] = rect

        self.canvas.draw_idle()
        return map_patches
    


    def set_pixel_pick_mode(self, enabled: bool) -> None:
        """Temporarily reserve a left click for selecting a detector pixel.

        The existing ROI selector is paused, not destroyed, while picking is
        active and restored when the user turns the mode off.
        """
        enabled = bool(enabled)
        if enabled == self._pixel_pick_mode:
            return
        if enabled:
            self._pixel_pick_mode = True
            self._pixel_pick_paused_selector = self._current_selector
            if self._pixel_pick_paused_selector is not None:
                self._pixel_pick_paused_selector.set_active(False)
            self.canvas.setCursor(Qt.CursorShape.CrossCursor)
            self.canvas.draw_idle()
            return

        self._pixel_pick_mode = False
        self.canvas.setCursor(Qt.CursorShape.ArrowCursor)
        selector = self._pixel_pick_paused_selector
        self._pixel_pick_paused_selector = None
        if selector is not None and selector is self._current_selector:
            selector.set_active(True)
        elif self.roi_btn.isChecked() and self.map_image is not None:
            # The map may have been cleared while pixel-pick mode was active.
            # Re-arm the selected ROI tool once pixel picking ends.
            self._apply_current_roi_tool(active=True)
        self.canvas.draw_idle()

    # ========================================================
    # ЕДИНЫЕ ОБРАБОТЧИКИ СОБЫТИЙ МЫШИ
    # ========================================================
    def _on_mouse_press(self, event) -> None:
        """Единый обработчик мыши; не запускает создание точки по контуру сохранённой ROI."""
        if event.inaxes != self.ax: return
        if self._pixel_pick_mode and event.button == 1 and event.xdata is not None and event.ydata is not None:
            # Persistent mode: keep the ROI selector paused across clicks so a
            # user can sample several pixels without re-arming the tool.
            self.canvas.setCursor(Qt.CursorShape.CrossCursor)
            self.pixel_pick_selected.emit(float(event.xdata), float(event.ydata))
            return
        if event.button == 1 and self._current_roi_type == "point" and self._current_selector is not None:
            for artist in reversed(tuple(self.ax.patches)+tuple(self.ax.lines)):
                if not hasattr(artist,"_roi_id"): continue
                picker=artist.get_picker()
                try: hit,_=picker(artist,event) if callable(picker) else artist.contains(event)
                except Exception: hit=False
                if hit:
                    # Matplotlib передаёт тот же MouseEvent всем подписчикам; PointSelector проверит флаг.
                    event._roi_pinned_contour_hit=True
                    break
        # --- ПРАВЫЙ КЛИК (button == 3): контекстное меню ROI ---
        if event.button == 3:
            clicked_roi_id = None                     # Если кликнули по карте: ищем, попали ли в прямоугольник
            for patch in reversed(self.ax.patches):   # reversed, чтобы сначала проверять верхние
                contains, _ = patch.contains(event)
                if contains and hasattr(patch, "_roi_id"):
                    clicked_roi_id = patch._roi_id
                    break        
            if self.roi_right_click_callback:                    # Если нашли ROI и окно подписано на это событие - передаем ID
                self.roi_right_click_callback(clicked_roi_id)    # Если кликнули в пустое место графика, передастся None.
        
        # --- СРЕДНИЙ КЛИК (button == 2 - зажато колесико): Начало Pan (перемещения) ---
        elif event.button == 2:
            self._pan_active = True
            self._pan_start_x_px = event.x    # ВАЖНО: Берем event.x и event.y (физические пиксели экрана), а не xdata!
            self._pan_start_y_px = event.y
            self._pan_start_xlim = self.ax.get_xlim()
            self._pan_start_ylim = self.ax.get_ylim()
            self.canvas.setCursor(Qt.CursorShape.ClosedHandCursor)  # Курсор-кулачок
        # В выключенном состоянии карта нейтральна: клик не выбирает пиксель и не строит кривую.

    def _on_mouse_move(self, event) -> None:
        """Единый обработчик движения мыши (Координаты + Перемещение)"""
        if event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
            
        # 1. ЛОГИКА ТЕКСТА КООРДИНАТ (работает всегда) (X, Y и интенсивность Z под курсором)
        x, y = event.xdata, event.ydata   
        z_str = ""
        if self.map_image is not None and self.map_image.get_visible():
            # Peak-count masks and other overlays are not scalar intensity.
            # In mask-only mode map_image is deliberately hidden and retained
            # solely to preserve detector geometry; never report its zero-filled
            # backing array as a measured value.
            arr = self._cursor_intensity_map
            if arr is None:
                arr = self.map_image.get_array()
            arr = np.ma.asarray(arr)
            if arr.ndim >= 2:
                x_axis = getattr(self, "_x_coords", np.arange(arr.shape[1], dtype=float))
                y_axis = getattr(self, "_y_coords", np.arange(arr.shape[0], dtype=float))
                ix = self._nearest_axis_index(x_axis, x)
                iy = self._nearest_axis_index(y_axis, y)
                if ix is not None and iy is not None and iy < arr.shape[0] and ix < arr.shape[1]:
                    z_val = arr[iy, ix]
                    z_str = f"  |  Int: {self._format_hover_intensity(z_val)}"
        coord_text = f"X: {x:.1f}   Y: {y:.1f}{z_str}"
        self.coord_label.setText(coord_text)
        # Передаём только два скалярных координатных значения; тяжёлые расчёты
        # и обновление Plotly здесь не выполняются.
        self.cursor_position_changed.emit((float(x), float(y)))

        # 2. ЛОГИКА ПЕРЕМЕЩЕНИЯ КАРТЫ (работает только если зажато колесико)
        if self._pan_active and event.x is not None and event.y is not None:
            # dx = event.xdata - self._pan_start_x
            # dy = event.ydata - self._pan_start_y
            # Считаем сдвиг мыши в пикселях монитора
            dx_px = event.x - self._pan_start_x_px
            dy_px = event.y - self._pan_start_y_px            
            # self.ax.set_xlim([self._pan_start_xlim[0] - dx, self._pan_start_xlim[1] - dx])
            # self.ax.set_ylim([self._pan_start_ylim[0] - dy, self._pan_start_ylim[1] - dy])
            # self.canvas.draw_idle()
            # Вычисляем масштаб: сколько единиц данных в одном пикселе
            bbox = self.ax.bbox
            x_scale = (self._pan_start_xlim[1] - self._pan_start_xlim[0]) / bbox.width
            y_scale = (self._pan_start_ylim[1] - self._pan_start_ylim[0]) / bbox.height
            
            # Переводим пиксели в данные и сдвигаем
            self.ax.set_xlim([self._pan_start_xlim[0] - dx_px * x_scale, 
                              self._pan_start_xlim[1] - dx_px * x_scale])
            self.ax.set_ylim([self._pan_start_ylim[0] - dy_px * y_scale, 
                              self._pan_start_ylim[1] - dy_px * y_scale])
            self.canvas.draw_idle()


    def _on_mouse_release(self, event):
        """Конец перемещения"""
        if event.button == 2 and self._pan_active:
            self._pan_active = False
            self.canvas.setCursor(Qt.CursorShape.ArrowCursor) # Возвращаем обычную стрелку
            
    def _on_axes_leave(self, event) -> None:
        """Метод для слушателя мыши (координаты x,y). Если мышка ушла с карты, очищаем строку координат"""
        self.coord_label.setText("")
        self.cursor_position_changed.emit(None)



    # ========================================================
    # ЛОГИКА НАВИГАЦИИ (С ограничениями!)
    # ========================================================
    def reset_view(self):
        """Показывает полный extent текущего spatial-view."""
        if self.map_image is not None:
            x0, x1, y0, y1 = self.map_image.get_extent()
            self.ax.set_xlim(x0, x1)
            self.ax.set_ylim(y0, y1)
            self._update_scalebar(); self.canvas.draw_idle()

    def _on_scroll_zoom(self, event):
        """Приближение/Отдаление колесиком мыши туда, где находится курсор"""
        if event.inaxes != self.ax:
            return
            
        base_scale = 1.15                                                   # Насколько сильно зумит один "щелчок" колесика
        scale_factor = 1 / base_scale if event.step > 0 else base_scale     # event.step > 0 это скролл вверх (зум), < 0 - вниз (отдаление)

        xdata, ydata = event.xdata, event.ydata
        if xdata is None or ydata is None:
            return

        cur_xlim = self.ax.get_xlim()
        cur_ylim = self.ax.get_ylim()

        # Считаем новые лимиты осей (с центром в точке курсора)
        new_xlim = [xdata - (xdata - cur_xlim[0]) * scale_factor,
                    xdata + (cur_xlim[1] - xdata) * scale_factor]
        new_ylim = [ydata - (ydata - cur_ylim[0]) * scale_factor,
                    ydata + (cur_ylim[1] - ydata) * scale_factor]

        self.ax.set_xlim(new_xlim)
        self.ax.set_ylim(new_ylim)
        self._update_scalebar(); self.canvas.draw_idle()


    # ---------------------------------------------------------------------
    # Слоты для управления ROI-инструментами
    # ---------------------------------------------------------------------
    def _on_flyout_btn_clicked(self, btn: QToolButton) -> None:
        """Обработка клика по иконке внутри кастомного выпадающего меню."""
        self.roi_menu.close() # Прячем меню
        
        roi_id = btn.property("roi_id")
        if roi_id == self._current_roi_type:
            return
            
        self._current_roi_type = roi_id
        info = self.ROI_TOOLS_CONFIG[roi_id]
        # --- Обновляем главную кнопку ---
        self.roi_btn.setIcon(svg_icon(info["icon"], widget=self.roi_btn))       
        self.roi_btn.setToolTip(info["name"])
        # --- Переключаем "зажатость" кнопок внутри flyout ---
        for i in range(btn.parent().layout().count()):  
            child_btn = btn.parent().layout().itemAt(i).widget()
            if isinstance(child_btn, QToolButton) and child_btn != btn:
                child_btn.setChecked(False)
        btn.setChecked(True)
        # --- Синхронизируем главную кнопку-тумблер ---
        if not self.roi_btn.isChecked():
            self.roi_btn.setChecked(True)
        else:
            self._apply_current_roi_tool(active=True)        


    def _on_roi_toggled(self, checked: bool) -> None:
        """Срабатывает при клике на саму кнопку (включение/выключение селектора)."""
        self._apply_current_roi_tool(active=checked)

    
    def _apply_current_roi_tool(self, active: bool) -> None:
        """
        Единая точка управления селекторами. 
        Переключает активный инструмент на графике.
        Создает/удаляет/прячет нужный класс-наследник BaseROISelector.
        Работает без единого if/elif через словарь конфигурации.
        """
        # 1. Уничтожаем старый селектор, если он есть
        if self._current_selector is not None:
            self._current_selector.remove()
            self._current_selector = None
            
        # 2. Если инструмент выключили отжатием кнопки
        if not active:
            self.preview_roi_changed.emit(None)  # <-- ВАЖНО: говорим Главному окну стереть кривую
            self.canvas.draw_idle()
            return

        # 2. Достаем нужный класс прямо из словаря по ID
        config = self.ROI_TOOLS_CONFIG[self._current_roi_type]
        SelectorClass = config["selector_class"]
        
        if SelectorClass is not None:
            colors = theme_colors(self._theme)
            self._current_selector = SelectorClass(   # Создаем новый инстанс нужного селектора (RotatedRectangle, Line или Point)
                self.ax,
                on_change=self._on_selector_changed,
                onselect=self._on_selector_selected,  # чтобы откликивались и промежуточные движения, и завершение
                min_size=1.0,
                handle_size=7.0,
                rotation_handle_offset=18.0,
                edgecolor=colors["roi"],
                facecolor=to_rgba(colors["roi"], alpha=0.08),
                activecolor=colors["roi"],
                hovercolor=colors["roi_hover"],
                lw=2.0,
                allow_create=True,
                allow_move=True,
                allow_resize=True,
                allow_rotate=True,
                keep_aspect=False,
                snap_grid=0.0,
                snap_angle=0.0,
                bounds=None,
                use_blit=True,  # технология быстрой перерисовки только части экрана
            )
            self.canvas.draw_idle()
        else:
            print(f"Инструмент {self._current_roi_type} еще в разработке!")

    def _on_selector_changed(self, roi):
        """Передаёт наружу промежуточную геометрию, не вмешиваясь в расчёт кривой."""
        self.preview_roi_changed.emit(roi)

    def _on_selector_selected(self, roi):
        """Сообщает отдельно о завершении рисования/перемещения ROI."""
        self.preview_roi_changed.emit(roi)
        self.preview_roi_finished.emit(roi)

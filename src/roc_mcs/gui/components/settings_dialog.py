"""Reusable compact, searchable settings dialog with staged apply semantics.

Apply commits to the caller's live model while the dialog remains open. Closing
with the window X or Escape keeps the last applied state; the explicit Cancel
button restores the snapshot captured when the dialog opened.
"""
from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Any

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QColor, QKeySequence, QPalette, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QPushButton, QScrollArea,
    QStackedWidget, QVBoxLayout, QWidget, QAbstractSpinBox, QApplication,
)

from .dialog_chrome import install_dialog_titlebar
from .icon_provider import resource_svg_icon


@dataclass(frozen=True)
class SettingField:
    key: str
    label: str
    minimum: float = -1.0e6
    maximum: float = 1.0e6
    step: float = 0.1
    decimals: int = 2
    suffix: str = ""
    tooltip: str = ""
    kind: str = "number"  # number | integer | boolean | choice
    read_only: bool = False
    options: tuple[tuple[str, str], ...] = ()  # (display label, stored value)


@dataclass(frozen=True)
class SettingPage:
    key: str
    title: str
    fields: tuple[SettingField, ...]
    description: str = ""
    icon_name: str = ""
    preview_factory: Callable[[QWidget], QWidget] | None = None


_FALLBACK_PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "window": "#11151b", "text": "#d8e0ec", "base": "#151c27",
        "alternate": "#1b2430", "button": "#202a38", "button_text": "#d8e0ec",
        "border": "#384454", "hover": "#2a3646", "highlight": "#3e77a8",
        "highlight_text": "#ffffff", "muted": "#9eafc3",
    },
    "light": {
        "window": "#f5f7fa", "text": "#263445", "base": "#ffffff",
        "alternate": "#f3f6fa", "button": "#edf1f5", "button_text": "#263445",
        "border": "#cbd5e1", "hover": "#e3eaf2", "highlight": "#cfe5fa",
        "highlight_text": "#163c5e", "muted": "#64748b",
    },
}


def _resolve_theme(parent: QWidget | None) -> str:
    current = parent
    while current is not None:
        value = str(current.property("rocMcsTheme") or "").lower()
        if value in _FALLBACK_PALETTES:
            return value
        current = current.parentWidget() if hasattr(current, "parentWidget") else None
    app = QApplication.instance()
    if app is not None:
        value = str(app.property("rocMcsTheme") or "").lower()
        if value in _FALLBACK_PALETTES:
            return value
        return "dark" if app.palette().color(QPalette.ColorRole.Window).lightnessF() < 0.5 else "light"
    return "dark"


class SettingsDialog(QDialog):
    """Obsidian-inspired vertical settings navigator and compact editor pages."""

    def __init__(
        self,
        title: str,
        pages: Iterable[SettingPage],
        values: Mapping[str, Any],
        *,
        on_apply: Callable[[dict[str, Any]], tuple[bool, str]],
        on_cancel: Callable[[], None],
        theme: str | None = None,
        theme_palette: Mapping[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._pages = tuple(pages)
        self._on_apply = on_apply
        self._on_cancel = on_cancel
        self._rollback_done = False
        self._theme = (str(theme).lower() if theme else _resolve_theme(parent))
        if self._theme not in _FALLBACK_PALETTES:
            self._theme = "dark"
        self._theme_palette = dict(theme_palette or _FALLBACK_PALETTES[self._theme])
        self._editors: dict[str, QWidget] = {}
        self._integer_field_keys = {
            field.key for page in self._pages for field in page.fields
            if field.kind == "integer"
        }
        self._rows: dict[str, QWidget] = {}
        self._page_previews: dict[str, QWidget] = {}
        self._page_items: list[QListWidgetItem] = []
        self._page_widgets: list[QWidget] = []
        self.setObjectName("ReusableSettingsDialog")
        self.setModal(True)
        self.resize(640, 440)
        self.setMinimumSize(560, 360)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        install_dialog_titlebar(self, root, title)
        self._chrome_style_sheet = self.styleSheet()

        body = QWidget(self)
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(6, 6, 6, 6)
        body_layout.setSpacing(6)
        root.addWidget(body, 1)

        nav_host = QWidget(body)
        nav_host.setObjectName("settingsNavigation")
        nav_host.setFixedWidth(158)
        nav_layout = QVBoxLayout(nav_host)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(3)
        self.search_edit = QLineEdit(nav_host)
        self.search_edit.setObjectName("settingsSearch")
        self.search_edit.setPlaceholderText("Поиск настроек…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setToolTip("Фильтровать параметры по названию и описанию · Ctrl+F для фокуса")
        self.search_edit.setAccessibleName("Поиск по настройкам")
        nav_layout.addWidget(self.search_edit)
        self.navigation = QListWidget(nav_host)
        self.navigation.setObjectName("settingsPageNavigation")
        self.navigation.setSpacing(0)
        self.navigation.setIconSize(QSize(16, 16))
        self.navigation.setUniformItemSizes(True)
        self.navigation.setAccessibleName("Категории настроек установки")
        self.navigation.setToolTip("Выберите раздел настроек; переход между разделами — стрелками ↑ и ↓")
        nav_layout.addWidget(self.navigation, 1)
        body_layout.addWidget(nav_host)

        self.stack = QStackedWidget(body)
        self.stack.setObjectName("settingsPageStack")
        body_layout.addWidget(self.stack, 1)

        for page in self._pages:
            item = QListWidgetItem(page.title)
            item.setData(Qt.ItemDataRole.UserRole, page.key)
            if page.icon_name:
                item.setIcon(resource_svg_icon(
                    page.icon_name, size=16, color=self._theme_palette["muted"]
                ))
            item.setToolTip(page.description or page.title)
            self.navigation.addItem(item)
            self._page_items.append(item)
            page_widget = self._build_page(page)
            self.stack.addWidget(page_widget)
            self._page_widgets.append(page_widget)

        # Connect keyed signals only after every page/editor has been built.
        # Each lightweight schematic declares the exact primary fields it
        # consumes, so a mouse-wheel edit does not serialize/read every
        # settings control or recompute unrelated previews.
        for key, editor in self._editors.items():
            if isinstance(editor, QCheckBox):
                signal = editor.toggled
            elif isinstance(editor, QComboBox):
                signal = editor.currentIndexChanged
            else:
                signal = editor.valueChanged
            signal.connect(
                lambda _value=None, field_key=key:
                    self._refresh_page_previews(changed_key=field_key)
            )

        self.navigation.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.search_edit.textChanged.connect(self._filter_pages)
        self.search_edit.returnPressed.connect(self.navigation.setFocus)
        self._find_shortcut = QShortcut(QKeySequence.StandardKey.Find, self)
        self._find_shortcut.activated.connect(self._focus_search)
        if self._page_items:
            self.navigation.setCurrentRow(0)

        footer = QWidget(self)
        footer.setObjectName("settingsFooter")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(7, 4, 7, 4)
        footer_layout.setSpacing(5)
        self.status_label = QLabel(
            "Применить — обновить сцену; закрыть — сохранить применённое; отмена — вернуть исходное.", footer
        )
        self.status_label.setObjectName("settingsStatus")
        self.status_label.setWordWrap(True)
        footer_layout.addWidget(self.status_label, 1)
        self.cancel_button = QPushButton("Отмена", footer)
        self.cancel_button.setObjectName("settingsCancelButton")
        self.apply_button = QPushButton("Применить", footer)
        self.apply_button.setObjectName("settingsApplyButton")
        self.apply_button.setDefault(True)
        footer_layout.addWidget(self.cancel_button)
        footer_layout.addWidget(self.apply_button)
        root.addWidget(footer)

        self.cancel_button.clicked.connect(self.cancel_and_close)
        self.apply_button.clicked.connect(self.apply_preview)
        self.set_values(values)
        self.apply_theme(self._theme)

    def _focus_search(self) -> None:
        self.search_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.search_edit.selectAll()

    def _build_page(self, page: SettingPage) -> QWidget:
        from PyQt6.QtWidgets import QFrame

        outer = QWidget(self.stack)
        layout = QVBoxLayout(outer)
        layout.setContentsMargins(2, 0, 1, 0)
        layout.setSpacing(2)
        title = QLabel(page.title, outer)
        title.setObjectName("settingsPageTitle")
        layout.addWidget(title)
        if page.description:
            description = QLabel(page.description, outer)
            description.setObjectName("settingsPageDescription")
            description.setWordWrap(True)
            layout.addWidget(description)
        separator = QFrame(outer)
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setObjectName("settingsSeparator")
        layout.addWidget(separator)

        scroll = QScrollArea(outer)
        scroll.setObjectName("settingsPageScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        contents = QWidget(scroll)
        contents_layout = QVBoxLayout(contents)
        contents_layout.setContentsMargins(0, 0, 2, 2)
        contents_layout.setSpacing(5)
        if page.preview_factory is not None:
            preview = page.preview_factory(contents)
            self._page_previews[page.key] = preview
            contents_layout.addWidget(preview, 0)
        form_host = QWidget(contents)
        form = QFormLayout(form_host)
        form.setContentsMargins(0, 0, 2, 2)
        form.setHorizontalSpacing(4)
        form.setVerticalSpacing(1)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        contents_layout.addWidget(form_host, 1)

        for field in page.fields:
            row = QWidget(form_host)
            row.setObjectName("settingsFieldRow")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(2, 1, 2, 1)
            row_layout.setSpacing(4)
            label = QLabel(field.label, row)
            label.setObjectName("settingsFieldLabel")
            label.setMinimumWidth(128)
            label.setWordWrap(True)
            label.setToolTip(field.tooltip)
            row_layout.addWidget(label, 1)
            if field.kind == "boolean":
                editor = QCheckBox(row)
                editor.setObjectName(f"setting_{field.key}")
                editor.setTristate(False)
                editor.setToolTip(field.tooltip)
            elif field.kind == "choice":
                if not field.options:
                    raise ValueError(f"Для поля выбора {field.key} не заданы options")
                editor = QComboBox(row)
                editor.setObjectName(f"setting_{field.key}")
                for option_label, option_value in field.options:
                    editor.addItem(str(option_label), str(option_value))
                editor.setToolTip(field.tooltip)
            else:
                editor = QDoubleSpinBox(row)
                editor.setObjectName(f"setting_{field.key}")
                editor.setRange(float(field.minimum), float(field.maximum))
                editor.setDecimals(int(field.decimals))
                editor.setSingleStep(float(field.step))
                editor.setKeyboardTracking(False)
                editor.setAccelerated(True)
                editor.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
                editor.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                editor.setFixedWidth(100)
                editor.setSuffix(field.suffix)
                editor.setReadOnly(bool(field.read_only))
                if field.read_only:
                    editor.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
                editor.setToolTip(field.tooltip)
            row_layout.addWidget(editor, 0)
            form.addRow(row)
            self._editors[field.key] = editor
            self._rows[field.key] = row
        scroll.setWidget(contents)
        layout.addWidget(scroll, 1)
        return outer

    def values(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, editor in self._editors.items():
            if isinstance(editor, QCheckBox):
                result[key] = editor.isChecked()
            elif isinstance(editor, QComboBox):
                result[key] = editor.currentData()
            else:
                numeric_value = float(editor.value())
                result[key] = (
                    int(round(numeric_value))
                    if key in self._integer_field_keys else numeric_value
                )
        return result

    def set_values(self, values: Mapping[str, Any]) -> None:
        for key, editor in self._editors.items():
            if key not in values:
                continue
            editor.blockSignals(True)
            if isinstance(editor, QCheckBox):
                editor.setChecked(bool(values[key]))
            elif isinstance(editor, QComboBox):
                index = editor.findData(str(values[key]))
                editor.setCurrentIndex(max(index, 0))
            else:
                editor.setValue(float(values[key]))
            editor.blockSignals(False)
        self._refresh_page_previews()

    def _refresh_page_previews(self, *_args, changed_key: str | None = None) -> None:
        """Refresh only the preview(s) affected by one edited primary field.

        Full values() is deliberately reserved for Apply/save.  During wheel
        tracking each preview receives only its declared dependency subset.
        Read-only derived spin boxes are changed only when their displayed
        value actually differs, with signals blocked to prevent feedback loops.
        """
        for preview in self._page_previews.values():
            dependencies = getattr(preview, "parameter_dependencies", None)
            if dependencies is not None and changed_key is not None:
                if changed_key not in dependencies:
                    continue
            if dependencies is None:
                values = self.values()
            else:
                values = {}
                for key in dependencies:
                    editor = self._editors.get(key)
                    if editor is None:
                        continue
                    if isinstance(editor, QCheckBox):
                        values[key] = editor.isChecked()
                    elif isinstance(editor, QComboBox):
                        values[key] = editor.currentData()
                    else:
                        values[key] = float(editor.value())
            setter = getattr(preview, "set_parameters", None)
            if callable(setter):
                setter(values)
            derived_getter = getattr(preview, "derived_values", None)
            if callable(derived_getter):
                for key, value in derived_getter().items():
                    editor = self._editors.get(key)
                    if not isinstance(editor, QDoubleSpinBox) or not editor.isReadOnly():
                        continue
                    target = float(value)
                    tolerance = 0.5 * (10.0 ** (-editor.decimals()))
                    if math.isclose(float(editor.value()), target, rel_tol=0.0,
                                    abs_tol=max(tolerance, 1.0e-12)):
                        continue
                    was_blocked = editor.blockSignals(True)
                    try:
                        editor.setValue(target)
                    finally:
                        editor.blockSignals(was_blocked)

    def apply_preview(self) -> bool:
        try:
            success, message = self._on_apply(self.values())
        except Exception as exc:  # defensive UI boundary; caller keeps model atomic
            success, message = False, f"{type(exc).__name__}: {exc}"
        self.status_label.setText(message or (
            "Параметры применены; окно остаётся открытым." if success
            else "Не удалось применить параметры."
        ))
        self.status_label.setProperty("settingsState", "success" if success else "error")
        self._refresh_status_style()
        return bool(success)

    def cancel_and_close(self) -> None:
        """Explicit Cancel rolls back every applied preview to the opening snapshot."""
        if not self._rollback_done:
            self._rollback_done = True
            try:
                self._on_cancel()
            except Exception as exc:
                self.status_label.setText(f"Не удалось полностью отменить предпросмотр: {exc}")
        super().reject()

    def reject(self) -> None:  # noqa: N802 - Qt override
        """Window close/Escape preserves the most recently applied configuration."""
        super().reject()

    def apply_theme(self, theme: str, palette: Mapping[str, str] | None = None) -> None:
        self._theme = "light" if str(theme).lower() == "light" else "dark"
        self._theme_palette = dict(palette or _FALLBACK_PALETTES[self._theme])
        c = self._theme_palette
        qt_palette = QPalette(self.palette())
        role_values = {
            QPalette.ColorRole.Window: c["window"],
            QPalette.ColorRole.WindowText: c["text"],
            QPalette.ColorRole.Base: c["base"],
            QPalette.ColorRole.AlternateBase: c["alternate"],
            QPalette.ColorRole.Text: c["text"],
            QPalette.ColorRole.Button: c["button"],
            QPalette.ColorRole.ButtonText: c["button_text"],
            QPalette.ColorRole.Highlight: c["highlight"],
            QPalette.ColorRole.HighlightedText: c["highlight_text"],
            QPalette.ColorRole.Mid: c["border"],
            QPalette.ColorRole.Midlight: c["hover"],
            QPalette.ColorRole.ToolTipBase: c["base"],
            QPalette.ColorRole.ToolTipText: c["text"],
        }
        for role, value in role_values.items():
            qt_palette.setColor(role, QColor(value))
        self.setPalette(qt_palette)
        self.setAutoFillBackground(True)
        self.setProperty("rocMcsTheme", self._theme)
        for item, page in zip(self._page_items, self._pages):
            if page.icon_name:
                item.setIcon(resource_svg_icon(page.icon_name, size=16, color=c["muted"]))
        for preview in self._page_previews.values():
            theme_setter = getattr(preview, "set_theme", None)
            if callable(theme_setter):
                theme_setter(self._theme)
        self.setStyleSheet(self._chrome_style_sheet + f"""
            QDialog#ReusableSettingsDialog {{ background:{c['window']}; color:{c['text']}; }}
            QWidget#settingsNavigation {{ background:{c['base']}; border:1px solid {c['border']}; border-radius:7px; }}
            QLabel#dialogTitleLabel {{ font-size:11.5px; }}
            QLineEdit#settingsSearch {{ background:{c['alternate']}; color:{c['text']}; border:1px solid {c['border']}; border-radius:5px; padding:3px 6px; font-size:10px; min-height:18px; }}
            QListWidget#settingsPageNavigation {{ background:transparent; color:{c['text']}; border:0; outline:0; padding:1px; font-size:10px; }}
            QListWidget#settingsPageNavigation::item {{ min-height:22px; padding:1px 5px; border-radius:5px; }}
            QListWidget#settingsPageNavigation::item:hover {{ background:{c['hover']}; }}
            QListWidget#settingsPageNavigation::item:selected {{ background:{c['highlight']}; color:{c['highlight_text']}; font-weight:600; }}
            QLabel#settingsPageTitle {{ color:{c['text']}; font-size:11.5px; font-weight:650; }}
            QLabel#settingsPageDescription {{ color:{c['muted']}; font-size:9px; }}
            QWidget#settingsFieldRow {{ background:transparent; border:0; border-bottom:1px solid {c['border']}; border-radius:0; }}
            QLabel#settingsFieldLabel {{ color:{c['text']}; font-size:9.5px; }}
            QDoubleSpinBox, QCheckBox {{ color:{c['text']}; background:{c['alternate']}; border:1px solid {c['border']}; border-radius:4px; padding:1px 4px; min-height:18px; font-size:9.5px; }}
            QDoubleSpinBox:read-only {{ color:{c['muted']}; background:{c['window']}; }}
            QWidget#settingsFooter {{ background:{c['window']}; border-top:1px solid {c['border']}; }}
            QLabel#settingsStatus {{ color:{c['muted']}; font-size:9px; }}
            QLabel#settingsStatus[settingsState="success"] {{ color:#4b9b74; }}
            QLabel#settingsStatus[settingsState="error"] {{ color:#c65c5c; }}
            QPushButton {{ color:{c['button_text']}; background:{c['button']}; border:1px solid {c['border']}; border-radius:5px; padding:3px 8px; min-width:60px; font-size:9.5px; }}
            QPushButton:hover {{ background:{c['hover']}; }}
            QPushButton#settingsApplyButton {{ background:{c['highlight']}; color:{c['highlight_text']}; font-weight:600; }}
            QPushButton#settingsApplyButton:hover {{ border-color:{c['highlight']}; }}
        """)
        self._refresh_status_style()

    def _refresh_status_style(self) -> None:
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def _filter_pages(self, text: str) -> None:
        query = text.strip().casefold()
        first_visible = -1
        current_row = self.navigation.currentRow()
        for index, page in enumerate(self._pages):
            page_visible = False
            for field in page.fields:
                matched = (
                    not query
                    or query in field.label.casefold()
                    or query in field.tooltip.casefold()
                    or query in page.title.casefold()
                    or query in page.description.casefold()
                )
                self._rows[field.key].setVisible(matched)
                page_visible = page_visible or matched
            self._page_items[index].setHidden(not page_visible)
            if page_visible and first_visible < 0:
                first_visible = index
        if first_visible >= 0:
            if current_row < 0 or self._page_items[current_row].isHidden():
                self.navigation.setCurrentRow(first_visible)
        else:
            self.status_label.setText("По запросу ничего не найдено.")

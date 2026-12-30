from __future__ import annotations

"""Main window for the four-view ROC-MCS instrument-kinematics planner."""

import json
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
import sys

from PyQt6.QtCore import QEventLoop, QSize, Qt, QTimer, QThreadPool
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QAbstractSpinBox, QCheckBox, QComboBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QPlainTextEdit, QScrollArea, QSizePolicy, QSplitter, QToolButton,
    QVBoxLayout, QWidget,
)

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry, arm_endpoints, geometry_from_mapping, incident_beam_point, state,
)
from roc_mcs.diffraction_geometry.instrument_support_geometry import (
    minimum_omega_stage_top_clearance_mm, support_assembly_dimensions,
)
from roc_mcs.diffraction_geometry.silicon_monochromator import (
    SILICON_ALLOWED_REFLECTIONS, asymmetry_angle_from_factor,
    asymmetry_factor_from_angle, format_silicon_hkl, silicon_bragg_angles_deg,
    trace_silicon_bragg_monochromator,
)
from roc_mcs.diffraction_geometry.detector_assembly import detector_alignment_for_beam, detector_assembly_geometry
from roc_mcs.diffraction_geometry.beam_envelope import (
    build_beam_envelope, tube_focus_geometric_half_divergences_mrad,
)
from roc_mcs.diffraction_geometry.xray_tube_source import (
    INSTALLED_XRAY_TUBE, tube_profile_summary,
)
from roc_mcs.diffraction_geometry.sample_alignment import auto_center_transverse_offset
from roc_mcs.diffraction_geometry.instrument_diffraction import (
    calculate_instrument_reflection, calculate_reflection_motor_guidance,
)
from roc_mcs.theory.crystals import available_crystal_models, get_crystal_model
from roc_mcs.gui.app_settings import load_settings, save_settings
from roc_mcs.gui.components.collapsible_section import CollapsibleSection
from roc_mcs.gui.components.compact_mode_button import CompactModeButton
from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.components.settings_dialog import SettingField, SettingPage, SettingsDialog
from roc_mcs.gui.components.paste_aware_spinbox import (
    PasteAwareDoubleSpinBox as QDoubleSpinBox,
    PasteAwareIntSpinBox as QSpinBox,
)
from roc_mcs.gui.instrument_kinematics.workspace import InstrumentWorkspaceWidget
from roc_mcs.gui.instrument_kinematics.support_plan_preview import SupportPlanPreview
from roc_mcs.gui.instrument_kinematics.collimator_chain_preview import CollimatorChainPreview
from roc_mcs.gui.instrument_kinematics.ring_profile_preview import RingProfilePreview
from roc_mcs.gui.instrument_kinematics.scan_session import (
    ScanCaptureError, ScanSession, capture_detector_snapshot,
)
from roc_mcs.gui.instrument_kinematics.detector_tasks import (
    DetectorCalculationTask, DetectorScanTask,
)
from roc_mcs.gui.instrument_kinematics.detector_scan_dialog import DetectorScanDialog
from threading import Event
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.roi_explorer.plot_display_settings import (
    load_workspace_layout_settings,
    save_workspace_layout_settings,
)
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors


PARAMETER_GROUP_KEYS = (
    "kinematics", "incident_beam", "angular_pose", "receiving_ring", "table", "specimen", "specimen_placement", "omega_stage"
)

SETTINGS_DIALOG_GROUP_KEYS = (
    "kinematics", "incident_beam", "receiving_ring", "table", "omega_stage"
)

PARAMETER_GROUPS = (
    (
        "Установка и положение осей", True,
        (
            ("ring_to_sample_mm", "D1 · ось ω → средняя плоскость кольца · расчёт", 1, 2000, 0.1, 2, " мм",
             "Продольная координата осевой средней плоскости приёмного кольца относительно проекции оси ω на плоскость цилиндра. Равна смещению от лицевой плоскости кольца до оси ω (61 мм по плановой геометрии) плюс половина осевой толщины кольца. Это не высота hψ и не кратчайшее расстояние от образца до линии оси ψ; значение производное и отдельно не редактируется."),
            ("psi_axis_height_mm", "hψ · ось X LAB → ось ψ", 1, 1000, 0.1, 2, " мм",
             "ПЕРВИЧНЫЙ ЛАБОРАТОРНЫЙ ЗАМЕР. Кратчайшее перпендикулярное расстояние между осью X LAB (линия Z=0 на верхней поверхности цилиндра ω) и горизонтальной осью ψ. При βψ=0 оси параллельны, а перенос X→ψ задаётся вектором (0, 0, hψ). При βψ≠0 азимут оси задаётся отдельно; hψ остаётся кратчайшим вертикальным расстоянием между линиями. По вашим замерам hψ=98+32+62/2=161 мм. Не зависит от наружного радиуса кольца и толщин стека."),
            ("psi_bearing_deg", "βψ · азимут оси (установка)", -180, 180, 0.1, 2, "°",
             "КАЛИБРОВОЧНЫЙ ПАРАМЕТР, НЕ МОТОР. Задаёт направление горизонтальной оси ψ в плоскости XY при ω=0, отсчитывается от +X. Поворачивает в плане саму ось и плоскость, в которой движется узел при ψ. При фиксированных ψ=0 и ω=0 не перемещает посадку образца и не наклоняет столик." ),
            ("omega_eccentricity_x_mm", "eωX · смещение ω по X", -500, 500, 0.1, 2, " мм",
             "Эксцентриситет линии вертикальной оси ω относительно номинального центра посадки образца."),
            ("omega_eccentricity_y_mm", "eωY · смещение ω по Y", -500, 500, 0.1, 2, " мм",
             "Поперечная составляющая эксцентриситета вертикальной оси ω."),
        ),
    ),
    (
        "Падающий пучок", True,
        (
            ("incident_beam_height_above_omega_surface_mm", "Высота пучка над цилиндром ω · промер", -500, 1000, 0.5, 1, " мм",
             "Лабораторный промер: 14,5 см от верхней плоскости цилиндра со шкалами до горизонтальной оси падающего пучка. Хранится непосредственно как h_beam_ω=145,0 мм; не зависит от высоты кольца, столика или шайб."),
        ),
    ),
    (
        "Моторные углы", True,
        (
            ("omega_deg", "ω · поворот внешней ступени", -180, 180, 0.1, 2, "°",
             "Моторный поворот всей сборки вокруг вертикальной оси ω в LAB. При нулевом эксцентриситете статический азимут оси ψ зависит от суммы βψ+ω: βψ задаёт установочный ноль, ω — команду внешнего привода; это разные физические параметры."),
            ("psi_deg", "ψ · угол вращения вокруг оси", -180, 180, 0.1, 2, "°",
             "МОТОРНЫЙ УГОЛ. Поворачивает жёсткий узел кольцо–столик–образец ВОКРУГ уже заданной горизонтальной оси ψ. При фиксированных βψ и ω сама ось не меняет ни направления, ни положения: посадочная точка образца перемещается по дуге радиуса D3, а нормаль столика наклоняется. Это НЕ установочный азимут βψ."),
            ("carrier_transverse_offset_mm", "s⊥ · поперечный ход", -500, 500, 0.1, 2, " мм",
             "ЛИНЕЙНАЯ СТЕПЕНЬ СВОБОДЫ, не угол. Перемещает всю жёсткую сборку «приёмное кольцо + опорная платформа + столик + образец» вдоль горизонтального направления +v = +Z × uψ, перпендикулярного текущей оси ψ. Ход остаётся горизонтальным при любом ψ; при изменении ω его азимут поворачивается вместе с несущей системой. Корпус/ось ω, детектор и падающий пучок остаются неподвижными в LAB. Положительное направление при βψ=ω=0 — +Y. Диапазон поля ±500 мм является численным пределом редактора, не паспортным ходом механизма."),
        ),
    ),
    (
        "Приёмное кольцо", False,
        (
            ("ring_radius_mm", "Rнаруж · наружный радиус лицевой части", 5, 1000, 0.1, 2, " мм",
             "Наружный радиус лицевой части кольца. По вашим замерам (Ø отверстия 62 + верхний ободок 22×2)/2 = 53 мм. Меняет наружный габарит и верхнюю точку кольца, но не высоту оси ψ."),
            ("ring_radial_width_mm", "tобод · радиальная толщина ободка", 0.1, 100, 0.1, 2, " мм",
             "Радиальная толщина кольцевого ободка. В текущей геометрии Rвнутр = Rнаруж − tобод. По замерам 53 − 22 = 31 мм, отверстие Ø62 мм. На верхней точке эта же величина задаёт верхний ободок."),
            ("ring_lower_web_height_mm", "hнижн · от стыка до нижней точки отверстия", 0.1, 500, 0.1, 2, " мм",
             "Вертикальный размер в системе RING: от физической линии стыка (Z′=−hотв) до нижней точки круглого отверстия (Z′=−Rотв). По вашему промеру 32 мм. Начало RING — центр отверстия O_R=(0,0,0), лежащий на оси ψ. При фиксированном hψ этот размер задаёт положение линии стыка и нижней грани plate_lower."),
            ("ring_hole_diameter_mm", "Ø отверстия · расчёт", 0.1, 1000, 0.1, 2, " мм",
             "Производный диаметр: 2 × (Rнаруж − tобод). Из текущих размеров получается Ø62 мм."),
            ("ring_hole_center_above_joint_mm", "Z′ центра отверстия над стыком · расчёт", 0.1, 1000, 0.1, 2, " мм",
             "Равно hнижн + Ø отверстия/2. Текущая геометрия: 32 + 31 = 63 мм. Центр отверстия лежит на оси ψ."),
            ("ring_joint_line_height_lab_mm", "Z стыка над верхом цилиндра ω · расчёт", 0.1, 1000, 0.1, 2, " мм",
             "LAB Z координата линии стыка: hψ − Z′ центра отверстия. Текущий результат 161 − 63 = 98 мм."),
            ("ring_outer_top_above_joint_mm", "Z′ верхней точки кольца · расчёт", 0.1, 1000, 0.1, 2, " мм",
             "Высота верхней точки кольца над линией стыка: Z′ центра отверстия + наружный радиус. Текущий результат 63 + 53 = 116 мм."),
            ("ring_axial_thickness_mm", "tосевая · толщина вдоль X′ (оси ψ)", 0.1, 100, 0.1, 2, " мм",
             "Толщина кольца вдоль локальной оси X′, совпадающей с осью ψ. В конфиге сохранено прежнее значение 33,5 мм; до отдельного промера не менять."),
        ),
    ),
    (
        "Столик и крепление", False,
        (
            ("plate_lower_attachment_edge_mm", "plate_lower · сторона стыка с кольцом", 1, 500, 0.5, 1, " мм",
             "Длина передней стороны нижней пластины, которая сопрягается с плоскостью лицевой поверхности приёмного кольца. В плане это отрезок u=0, длина 106 мм."),
            ("plate_lower_side_length_mm", "plate_lower · боковые стороны", 1, 500, 0.5, 1, " мм",
             "Длина двух прямых боковых участков, отходящих перпендикулярно от стороны стыка в сторону от кольца. По схеме 100 мм. Разность со стороной стыка задаёт продольный катет фаски."),
            ("plate_lower_far_edge_mm", "plate_lower · дальняя сторона · расчёт", 1, 500, 0.1, 1, " мм",
             "Вычисляется: сторона стыка − 2 × катет фаски. При текущей геометрии 106 − 2×6 = 94 мм. Совпадает по линии с дальней стороной plate_upper."),
            ("plate_lower_thickness_mm", "plate_lower · толщина", 0.1, 100, 0.1, 1, " мм",
             "Вертикальная толщина plate_lower. По вашему последнему измерению — 10 мм. Верхняя грань совпадает с линией стыка с лицевой частью кольца (локальное Z′=0); нижняя грань находится на Z′=−10 мм."),
            ("plate_lower_corner_cut_mm", "plate_lower · катет скоса 45° · расчёт", 0.1, 100, 0.1, 1, " мм",
             "Производная величина: сторона стыка − длина боковой стороны. Катеты продольного и поперечного направлений одинаковы, поэтому угол среза равен 45°."),
            ("plate_upper_width_mm", "plate_upper · сторона квадрата", 1, 500, 0.5, 1, " мм",
             "Номинальная сторона квадрата до срезания углов. Центр plate_upper совпадает с осью ω и центрами обеих шайб при ψ=ω=s⊥=0. По схеме 90 мм."),
            ("plate_upper_straight_side_mm", "plate_upper · прямой участок стороны", 1, 500, 0.5, 1, " мм",
             "Длина прямого участка между фасками на каждой стороне квадрата. По схеме 78 мм. Остаток стороны делится поровну между двумя скосами."),
            ("plate_upper_corner_cut_mm", "plate_upper · катет скоса 45° · расчёт", 0.1, 100, 0.1, 1, " мм",
             "Вычисляется как (сторона квадрата − прямой участок)/2. При 90 и 78 мм получается 6 мм. Проверяется совпадение катета со скосом plate_lower."),
            ("plate_upper_thickness_mm", "plate_upper · толщина", 0.1, 100, 0.1, 1, " мм",
             "Вертикальная толщина plate_upper. По вашему измерению — 20 мм. Нижняя грань соприкасается с верхней гранью plate_lower; верхняя грань несёт две шайбы."),
            ("ring_face_to_omega_axis_mm", "От плоскости отверстия кольца до оси ω · расчёт", 0, 500, 0.1, 2, " мм",
             "Положение центра plate_upper и шайб от планового нуля у отверстия лицевой поверхности кольца. Вычисляется так, чтобы дальние кромки двух пластин совпадали: 106 − 90/2 = 61 мм."),
            ("plate_lower_bottom_above_omega_top_mm", "Z нижней грани plate_lower над цилиндром ω · расчёт", 0.1, 500, 0.1, 2, " мм",
             "Вычисляется из прямого LAB-датума hψ и локального профиля кольца: Zстыка=hψ−(hнижн+Rотв); затем Zниз=Zстыка−t(plate_lower). Для текущих замеров: 161−63−10=88 мм. Не редактируется независимо."),
            ("washer_lower_circumference_mm", "washer_lower · наружная окружность", 0.1, 1000, 0.1, 2, " мм",
             "Первичная измеренная величина нижней шайбы: длина наружной окружности 173 мм. Наружный радиус вычисляется как L/(2π), наружный диаметр — 2R."),
            ("washer_lower_outer_radius_mm", "washer_lower · наружный радиус · расчёт", 0.1, 500, 0.01, 2, " мм",
             "Вычисляется из наружной окружности: R=L/(2π). Только для просмотра; меняйте поле окружности."),
            ("washer_lower_outer_diameter_mm", "washer_lower · наружный диаметр · расчёт", 0.1, 1000, 0.01, 2, " мм",
             "Производный диаметр: D=2R. Только для просмотра; источник — наружная окружность."),
            ("washer_bore_diameter_mm", "washer_lower · диаметр отверстия · оценка", 0.1, 500, 0.1, 2, " мм",
             "Внутренний диаметр нижней кольцевой шайбы. На присланной размерной схеме не проставлен; оставлено прежнее ориентировочное значение 18 мм, обязательно уточнить."),
            ("washer_lower_thickness_mm", "washer_lower · толщина", 0.1, 100, 0.1, 2, " мм",
             "Толщина нижней шайбы. По вашей схеме 3 мм."),
            ("washer_upper_radius_reduction_mm", "washer_upper · радиус меньше нижнего на", 0.1, 100, 0.01, 2, " мм",
             "Заданный на схеме радиальный перепад наружных радиусов: R_upper = R_lower − 2,5 мм. Изменение автоматически обновляет радиус и диаметр верхней шайбы."),
            ("washer_upper_outer_radius_mm", "washer_upper · наружный радиус · расчёт", 0.1, 500, 0.01, 2, " мм",
             "Вычисляется из радиуса нижней шайбы и разности радиусов. Центр совпадает с центром washer_lower и осью ω."),
            ("washer_upper_outer_diameter_mm", "washer_upper · наружный диаметр · расчёт", 0.1, 1000, 0.01, 2, " мм",
             "Производный диаметр верхней шайбы: 2R_upper. Только для просмотра."),
            ("washer_upper_thickness_mm", "washer_upper · толщина", 0.1, 100, 0.1, 2, " мм",
             "Толщина верхней шайбы. По вашей схеме 3 мм. Её верхняя поверхность является плоскостью посадки образца."),
            ("press_column_pitch_mm", "Стойки · межосевой шаг", 1, 500, 0.5, 1, " мм",
             "Межосевое расстояние четырёх стоек крепления пресса. Сохраняет прежнюю оценку 72 мм до отдельного промера."),
            ("press_column_diameter_mm", "Стойки · диаметр", 0.1, 100, 0.1, 1, " мм",
             "Диаметр вертикальной стойки; прежняя оценка 10 мм, требует подтверждения."),
            ("press_column_height_mm", "Стойки · высота", 1, 1000, 1, 1, " мм",
             "Полная видимая длина стоек. Сохраняется прежняя реконструкция 491 мм; не влияет на посадку пластин и шайб."),
        ),
    ),
    (
        "Образец", True,
        (
            ("specimen_x_mm", "Xₛ · толщина пластины", 0.05, 100, 0.05, 2, " мм",
             "Размер механического блока вдоль локальной Xₛ. В принятом креплении это толщина пластины по нормали к срезу; нижнее основание блока опирается на верхнюю шайбу."),
            ("specimen_y_mm", "Yₛ · ширина пластины", 0.1, 100, 0.5, 1, " мм",
             "Размер блока вдоль локальной Yₛ; в принятом креплении это ширина пластины. При χ≠0 ширина поворачивается в плоскости столика вместе с образцом."),
            ("specimen_z_mm", "Zₛ · высота пластины", 0.1, 200, 0.5, 1, " мм",
             "Высота пластины/образца от нижней грани. Нижняя грань остаётся в полном плоском контакте с верхней поверхностью верхней шайбы (посадочная плоскость образца)."),
        ),
    ),
    (
        "Положение образца на столике", True,
        (
            ("specimen_position_radius_mm", "ρ · радиус-вектор центра", 0, 500, 0.1, 2, " мм",
             "Длина плоского радиус-вектора от номинальной опорной точки столика до проекции геометрического центра образца. Перемещает образец в плоскости столика относительно номинальной посадки; кольцо, столик и центр шайб остаются неподвижными относительно carrier. Для физического контакта со стеком шайб используйте ρ=0 до появления модели подвижного образцедержателя."),
            ("specimen_position_azimuth_deg", "φ · направление радиус-вектора", -180, 180, 0.5, 2, "°",
             "Азимут радиус-вектора в плоскости столика: 0° — вдоль продольного звена к кольцу, +90° — поперёк в направлении +v. При ρ=0 угол не меняет положение центра; физическая посадка на центральные шайбы сохраняется при ρ=0."),
            ("specimen_yaw_deg", "χ · поворот на столике", -180, 180, 0.5, 2, "°",
             "Поворот образца вокруг собственной оси через геометрический центр, параллельной нормали столика. Нижняя грань остаётся параллельной столу и полностью поддержанной; наклоны не допускаются."),
        ),
    ),
    (
        "Корпус вертикальной ступени ω", False,
        (
            ("omega_stage_radius_mm", "Радиус корпуса · Ø260", 5, 1000, 1, 1, " мм",
             "Пользователь измерил внешний диаметр цилиндра со шкалами: Ø260 мм; в геометрии задан радиус 130 мм. Уточнить границы измеренной цилиндрической поверхности при контрольном осмотре."),
            ("omega_stage_height_mm", "Высота корпуса", 1, 500, 1, 1, " мм",
             "Условная высота корпуса вертикальной ступени."),
            ("omega_stage_top_clearance_mm", "Фактический зазор до платформы · расчёт", 0, 500, 0.5, 1, " мм",
             "Рассчитывается автоматически как D2 − расстояние до верха нижней платформы − толщина нижней плиты. Верхняя поверхность цилиндра ω закреплена в Z=0; это поле не является независимым регулятором."),
        ),
    ),
)


_SETTINGS_PAGE_ICONS = {
    "kinematics": "settings_axes.svg",
    "incident_beam": "settings_beam.svg",
    "receiving_ring": "settings_ring.svg",
    "table": "settings_table.svg",
    "omega_stage": "settings_omega.svg",
    "xray_tube": "settings_xray_tube.svg",
    "collimator": "settings_collimator.svg",
    "monochromator_model": "settings_beam.svg",
    "detector_hardware": "settings_detector.svg",
}


_SETTINGS_PAGE_DESCRIPTIONS = {
    "kinematics": "Геометрические датумы и установочное положение осей. hψ — прямое измерение кратчайшего перпендикулярного расстояния от оси X LAB (Z=0) до горизонтальной оси ψ. При βψ=0 оси параллельны и связаны переносом r=(0,0,hψ); при βψ≠0 азимут ψ задаётся отдельно, а hψ остаётся их вертикальным кратчайшим расстоянием.",
    "incident_beam": "Положение неподвижной оси падающего пучка в LAB. Высота отсчитывается от верхней поверхности цилиндра со шкалами.",
    "receiving_ring": "Вид спереди в подвижной правой системе RING: начало O_R=(0,0,0) — центр отверстия на оси ψ; X′ направлена вдоль оси ψ (нормаль к лицевой поверхности), Y′ параллельна линии стыка, Z′=X′×Y′ направлена вверх. Физическая линия стыка параллельна Y′ и находится на Z′=−(hнижн+Rотв). Размеры профиля отсчитываются от центра отверстия; осевая толщина — вдоль X′.",
    "table": "Вид сверху в отдельном плане (u,v): u=0 — линия стыка plate_lower с лицевой поверхностью кольца; +u направлена от кольца к образцу, +v поперёк пластин. Это плановая система, не локальная система RING. Центр plate_upper и шайб лежит на оси ω при нулевой позе; дальние кромки пластин совмещены. Вертикальная цепочка отсчитывается от нижней грани plate_lower.",
    "omega_stage": "Габарит корпуса вертикальной ступени ω. Его верхняя плоскость является LAB Z=0; ось ω проходит через центр цилиндра.",
    "xray_tube": (
        "Физическая геометрия источника Mo: размеры 0.4×12 мм берутся из профиля OD 2275/20 Long Fine Focus. "
        "α — угол центрального луча к плоскости анода; β — ориентация фокуса в плоскости анода "
        "(0° point focus, 90° line focus); γ — монтажный азимут вокруг центрального луча. "
        "Важное разделение: старые 3° (tube_takeoff_angle_deg) — legacy-параметр прежней огибающей, "
        "а не подтверждённый α; новый источник использует отдельное α=6° из опубликованного аналога "
        "PW2275/20. Аналог и выбранное окно не подтверждены на вашей трубке; все эти значения требуют проверки. "
        "Проекция выводится из полного 3D-прямоугольника, а не из независимой пары экранных размеров."
    ),
    "collimator": (
        "Размерная цепь от оптического датума отражения Si до оси ω проходит через начало "
        "коллиматора, его длину и расстояние от выходного отверстия до оси ω. Последний размер "
        "задаётся оператором; зазор от выходного отверстия до ближней кромки цилиндра вычисляется "
        "как это расстояние минус радиус цилиндра ω. Для текущей сборки зазор измерен как 80 мм, "
        "радиус цилиндра — 130 мм, поэтому выход→ось ω = 210 мм. Длина прямой трубы 255 мм пока "
        "восстановлена по масштабу чертежа и остаётся оценочной (ориентировочно ±3 мм). "
        "Расстояние Si→плоскость образца выводится автоматически и не является независимым регулятором."
    ),
    "monochromator_model": (
        "Настройки численной модели конечного источника и кристалла: окно локального углового "
        "интегрирования Darwin, поляризация и параметры рандомизированной Sobol-квадратуры. "
        "Число samples и replicate-погрешность относятся к численной сходимости, а не к полной "
        "физической неопределённости. Для отзывчивости главная 3D-сцена визуализирует ограниченную "
        "репрезентативную выборку (не более 2^8 точек × 2 реплики на линию); отдельная оптическая "
        "модель рассчитывает полную настройку. Текущая модель — идеализированная Darwin-аппроксимация, "
        "а не полный решатель уравнений Takagi–Taupin."
    ),
    "detector_hardware": (
        "Конструктивные размеры узла AdvaPIX TPX3 и крепления. Угол, радиальное плечо "
        "и вертикальное смещение центра матрицы остаются в левой панели, поскольку "
        "описывают положение детектора, а не его конструкцию."
    ),
}


def _build_instrument_settings_pages() -> tuple[SettingPage, ...]:
    pages: list[SettingPage] = []
    for key, (title, _expanded, specs) in zip(PARAMETER_GROUP_KEYS, PARAMETER_GROUPS):
        if key not in SETTINGS_DIALOG_GROUP_KEYS:
            continue
        fields = [
            SettingField(
                field_key, label, low, high, step, decimals, suffix, tooltip,
                read_only=(field_key in {
                    "omega_stage_top_clearance_mm", "ring_to_sample_mm",
                    "plate_lower_far_edge_mm", "plate_lower_corner_cut_mm",
                    "plate_upper_corner_cut_mm", "ring_face_to_omega_axis_mm",
                    "washer_lower_outer_radius_mm", "washer_lower_outer_diameter_mm",
                    "washer_upper_outer_radius_mm", "washer_upper_outer_diameter_mm",
                    "ring_hole_diameter_mm", "ring_hole_center_above_joint_mm",
                    "ring_joint_line_height_lab_mm", "ring_outer_top_above_joint_mm",
                    "plate_lower_bottom_above_omega_top_mm",
                }),
            )
            for field_key, label, low, high, step, decimals, suffix, tooltip in specs
        ]
        if key == "table":
            fields.append(SettingField(
                "show_press_columns", "Показывать четыре стойки пневмопресса",
                kind="boolean",
                tooltip=("Показывает или скрывает только вертикальные стойки пресса в 3D-сцене. "
                         "Геометрию несущих деталей и кинематику не меняет."),
            ))
        pages.append(SettingPage(
            key=key, title=title, fields=tuple(fields),
            description=_SETTINGS_PAGE_DESCRIPTIONS.get(key, ""),
            icon_name=_SETTINGS_PAGE_ICONS.get(key, ""),
            preview_factory=(
                SupportPlanPreview if key == "table"
                else RingProfilePreview if key == "receiving_ring"
                else None
            ),
        ))
    pages.extend((
        SettingPage(
            key="collimator",
            title="Коллиматор и расстояние до ω",
            fields=(
                SettingField(
                    "collimator_start_x_mm", "Начало прямой трубы от Si-датума",
                    1.0, 1000.0, 1.0, 1, " мм",
                    tooltip="Координата заднего торца прямой трубы относительно оптической точки отражения Si. Текущие 96 мм следуют из реконструкции переходного адаптера и должны быть подтверждены сборочным чертежом.",
                ),
                SettingField(
                    "collimator_length_mm", "Длина прямой трубы коллиматора",
                    10.0, 1000.0, 1.0, 1, " мм",
                    tooltip="255 мм восстановлены по масштабу чертежа, а не даны единой размерной линией; в геометрии сборки это оценка ±3 мм. Заменить после получения чертежа/измерения.",
                ),
                SettingField(
                    "collimator_bore_diameter_mm", "Световой диаметр круглого канала",
                    1.0, 100.0, 0.1, 1, " мм",
                    tooltip="Внутренний диаметр прямой трубы коллиматора. Номинально Ø18 по сборочному чертежу.",
                ),
                SettingField(
                    "collimator_outer_diameter_mm", "Наружный диаметр прямой трубы",
                    1.0, 150.0, 0.1, 1, " мм",
                    tooltip="Внешний диаметр круглой трубы коллиматора. Номинально Ø24 по сборочному чертежу.",
                ),
                SettingField(
                    "collimator_slit_position_x_mm", "Положение плоскости щели",
                    0.1, 1000.0, 0.5, 1, " мм",
                    tooltip="Координата капсульной щели относительно оптического датума отражения Si; текущая привязка X=95 мм.",
                ),
                SettingField(
                    "collimator_slit_opening_y_mm", "Ширина капсульного окна",
                    0.1, 100.0, 0.1, 1, " мм",
                    tooltip="Малая ширина капсульного окна 10 мм по чертежу.",
                ),
                SettingField(
                    "collimator_slit_opening_z_mm", "Полная высота капсульного окна",
                    0.1, 150.0, 0.1, 1, " мм",
                    tooltip="Полная высота капсульного окна 27 мм по чертежу; должна быть не меньше ширины.",
                ),
                SettingField(
                    "collimator_slit_center_y_mm", "Смещение центра щели по Y",
                    -100.0, 100.0, 0.1, 2, " мм",
                    tooltip="Поперечное положение центра капсульного окна относительно оси круглой трубы.",
                ),
                SettingField(
                    "collimator_slit_center_z_mm", "Смещение центра щели по Z",
                    -100.0, 100.0, 0.1, 2, " мм",
                    tooltip="Вертикальное положение центра капсульного окна относительно оси круглой трубы.",
                ),
                SettingField(
                    "collimator_exit_to_omega_axis_mm", "Выходное отверстие → ось ω",
                    1.0, 3000.0, 1.0, 1, " мм",
                    tooltip="Задаваемый пользователем осевой размер от плоскости выходного отверстия коллиматора до вертикальной оси ω. Для текущего измерения: 80 мм от выходного отверстия до ближней кромки цилиндра + радиус цилиндра 130 мм = 210 мм.",
                ),
                SettingField(
                    "collimator_exit_to_omega_clearance_mm", "Выход → ближняя кромка цилиндра · расчёт",
                    0.1, 2000.0, 0.5, 1, " мм", read_only=True,
                    tooltip="Вычисляется как расстояние выход→ось ω минус omega_stage_radius_mm. Сейчас 210−130=80 мм — ваш измеренный зазор.",
                ),
                SettingField(
                    "monochromator_to_sample_mm", "Оптический датум Si → плоскость образца · расчёт",
                    1.0, 5000.0, 1.0, 1, " мм", read_only=True,
                    tooltip="Производная сумма: collimator_start_x_mm + collimator_length_mm + collimator_exit_to_omega_axis_mm. Текущее значение 96+255+210=561 мм. Плоскость образца X=0 проходит через ось ω.",
                ),
                SettingField(
                    "monochromator_housing_outer_diameter_mm", "Наружный диаметр корпуса",
                    1.0, 300.0, 0.5, 1, " мм",
                    tooltip="Номинально Ø103 по сборочному чертежу корпуса.",
                ),
                SettingField(
                    "monochromator_housing_height_mm", "Высота корпуса",
                    1.0, 300.0, 0.5, 1, " мм",
                    tooltip="Номинально 71,5 мм по сборочному чертежу корпуса.",
                ),
                SettingField(
                    "monochromator_housing_cover_width_mm", "Ширина крышки/площадки корпуса",
                    1.0, 200.0, 0.5, 1, " мм",
                    tooltip="Размер 62 мм из текущей реконструкции узла. Проверить по деталировочному чертежу.",
                ),
            ),
            description=_SETTINGS_PAGE_DESCRIPTIONS["collimator"],
            icon_name=_SETTINGS_PAGE_ICONS["collimator"],
            preview_factory=CollimatorChainPreview,
        ),
        SettingPage(
            key="monochromator_model",
            title="Физическая модель монохроматора",
            fields=(
                SettingField("monochromator_finite_beam_enabled", "Рассчитывать конечный фокус и Darwin-отклик", kind="boolean",
                             tooltip="Включает конечную модель фазового пространства источника, попадания на конечную пластину, Darwin-веса, щель и круглый канал коллиматора в отдельном оптическом расчёте."),
                SettingField("monochromator_darwin_span", "Полуширина локального углового окна", 1.0, 40.0, 0.5, 1, "× Darwin",
                             tooltip="Предел локального углового окна численного интегрирования в единицах полуширины Darwin-профиля."),
                SettingField("monochromator_polarization", "Поляризация", kind="choice",
                             options=(("Неполяризованная", "unpolarized"), ("σ", "sigma"), ("π", "pi")),
                             tooltip="Выбор σ/π-отклика или среднего для неполяризованного пучка в используемой модели Darwin."),
                SettingField("monochromator_phase_space_power", "Показатель Sobol 2ⁿ", 8.0, 15.0, 1.0, 0, "", kind="integer",
                             tooltip="Число квазислучайных точек на реплику: N=2ⁿ. В главной 3D-сцене для отзывчивости строится визуальная выборка до 2⁸×2 реплик; отдельная оптическая модель использует полную заданную точность."),
                SettingField("monochromator_phase_space_replicates", "Число независимых рандомизированных реплик", 2.0, 16.0, 1.0, 0, "", kind="integer",
                             tooltip="Число scrambled Sobol реплик для оценки численной стандартной ошибки. В главной сцене визуальная выборка ограничена двумя репликами."),
                SettingField("monochromator_phase_space_seed", "Seed генератора Sobol", 0.0, 2147483647.0, 1.0, 0, "", kind="integer",
                             tooltip="Фиксированный seed обеспечивает воспроизводимое численное интегрирование."),
            ),
            description=_SETTINGS_PAGE_DESCRIPTIONS["monochromator_model"],
            icon_name=_SETTINGS_PAGE_ICONS["monochromator_model"],
        ),
        SettingPage(
            key="xray_tube",
            title="Рентгеновская трубка",
            fields=(
                SettingField(
                    "monochromator_focus_short_mm", "Физический размер short на аноде",
                    0.001, 100.0, 0.01, 3, "мм", read_only=True,
                    tooltip="Зафиксированный размер установленного аппаратного профиля OD 2275/20. Не является размером проекции; редактирование не допускается без паспорта/измерения.",
                ),
                SettingField(
                    "monochromator_focus_long_mm", "Физический размер long на аноде",
                    0.001, 100.0, 0.01, 3, "мм", read_only=True,
                    tooltip="Зафиксированный размер установленного аппаратного профиля OD 2275/20. Не является размером проекции.",
                ),
                SettingField(
                    "source_anode_takeoff_angle_deg", "Угол выхода α к поверхности анода",
                    0.01, 89.99, 0.1, 2, "°",
                    tooltip=(
                        "Физический угол между центральным направлением излучения и плоскостью анода. "
                        "6° взяты из опубликованного аналога Philips/PANalytical PW2275/20; "
                        "значение не подтверждено измерением именно вашей трубки. Не подменять legacy 3°."
                    ),
                ),
                SettingField(
                    "source_focus_beta_deg", "Ориентация фокуса β в плоскости анода",
                    0.0, 179.99, 0.5, 2, "°",
                    tooltip=(
                        "β задаёт ориентацию прямоугольного фокуса в плоскости анода, период 180°: "
                        "β=0° — point-focus, β=90° — line-focus, промежуточные углы — Custom. "
                        "Текущие 90° сохранены из профиля ROC-MCS; j_lab reference использует 0° "
                        "для опубликованного point-focus аналога. Фактическое окно трубки нужно сверить."
                    ),
                ),
                SettingField(
                    "monochromator_focus_azimuth_deg", "Монтажный азимут γ вокруг луча",
                    -180.0, 180.0, 0.1, 2, "°",
                    tooltip=(
                        "Поворот плоскости анода вокруг центрального луча относительно меридиональной/"
                        "сагиттальной системы; полный азимутальный диапазон ±180°. Не меняет α и β. "
                        "Текущая 0° — монтажная конвенция, пока не подтверждённая чертежом или измерением."
                    ),
                ),
                SettingField(
                    "tube_takeoff_angle_deg", "Legacy-угол прежней огибающей (не α)",
                    0.01, 89.99, 0.1, 2, "°", read_only=True,
                    tooltip=(
                        "Историческое поле 3° из старой модели геометрической огибающей. Методика j_lab "
                        "явно указывает, что это не подтверждённый угол между лучом и анодом. Поле оставлено "
                        "только для совместимости старых конфигураций; новая физическая модель его не использует."
                    ),
                ),
                SettingField(
                    "monochromator_source_long_profile_kind", "Распределение интенсивности вдоль длинной оси",
                    kind="choice", options=(("Равномерное", "uniform"), ("Гауссово", "gaussian"), ("Супергауссово", "super_gaussian")),
                    tooltip="Форма пространственного распределения вдоль длинной оси анодного фокуса. Не выбирать Gaussian/Super-Gaussian без измеренного FWHM или обоснованного профиля.",
                ),
                SettingField(
                    "monochromator_source_long_profile_fwhm_mm", "FWHM длинной оси анодного профиля",
                    0.0, 20.0, 0.01, 3, " мм",
                    tooltip="Измеренная полная ширина на половине максимума длинной оси. Требуется положительное значение для Gaussian/Super-Gaussian.",
                ),
                SettingField(
                    "monochromator_source_long_profile_exponent", "Показатель супергауссового профиля · long",
                    0.1, 20.0, 0.1, 2, "",
                    tooltip="Показатель экспоненты для super_gaussian; не влияет на uniform/Gaussian.",
                ),
                SettingField(
                    "monochromator_source_short_profile_kind", "Распределение интенсивности вдоль короткой оси",
                    kind="choice", options=(("Равномерное", "uniform"), ("Гауссово", "gaussian"), ("Супергауссово", "super_gaussian")),
                    tooltip="Форма пространственного распределения вдоль короткой оси анодного фокуса. Не выбирать Gaussian/Super-Gaussian без измеренного FWHM или обоснованного профиля.",
                ),
                SettingField(
                    "monochromator_source_short_profile_fwhm_mm", "FWHM короткой оси анодного профиля",
                    0.0, 2.0, 0.001, 3, " мм",
                    tooltip="Измеренная полная ширина на половине максимума короткой оси. Требуется положительное значение для Gaussian/Super-Gaussian.",
                ),
                SettingField(
                    "monochromator_source_short_profile_exponent", "Показатель супергауссового профиля · short",
                    0.1, 20.0, 0.1, 2, "",
                    tooltip="Показатель экспоненты для super_gaussian; не влияет на uniform/Gaussian.",
                ),
                SettingField(
                    "monochromator_source_angular_law", "Угловой закон излучения",
                    kind="choice", options=(("Изотропный на стерадиан", "isotropic_per_sr"), ("cosⁿ(θ)", "cosine_power")),
                    tooltip="isotropic_per_sr — равномерная яркость на единицу телесного угла в выходной полусфере. cosine_power — альтернативный чувствительный закон cosⁿθ, не утверждаемый как измеренное свойство трубки.",
                ),
                SettingField(
                    "monochromator_source_angular_power", "Степень углового закона n",
                    0.0, 20.0, 0.1, 2, "",
                    tooltip="Показатель n для cosine_power; при isotropic_per_sr игнорируется.",
                ),
                SettingField(
                    "monochromator_source_self_absorption_tau", "Параметр самопоглощения τ",
                    0.0, 10.0, 0.01, 3, "",
                    tooltip="Безразмерный параметр чувствительности для фактора самопоглощения; τ=0 выключает эту поправку. Не выставлять без материала/геометрии анода.",
                ),
            ),
            description=(
                f"Установленный источник: {tube_profile_summary()}. "
                f"Физическое пятно анода (зафиксированный размер): "
                f"{INSTALLED_XRAY_TUBE.physical_focus_short_mm:.3f} × "
                f"{INSTALLED_XRAY_TUBE.physical_focus_long_mm:.3f} мм; режим — Line focus. "
                "Здесь задаются независимые физические углы источника: α — угол центрального луча "
                "к плоскости анода; β — ориентация фокального прямоугольника в плоскости анода "
                "(0° point focus, 90° line focus); γ — монтажный азимут вокруг центрального луча. "
                "Текущий профиль ROC-MCS соответствует line focus (β=90°), тогда как reference-модель "
                "j_lab использует point focus (β=0°); реальное выходное окно необходимо сверить по "
                "маркировке и документации установленной трубки. α=6° взят из опубликованного аналога, "
                "а не из измерения именно этой трубки. Старое поле 3° сохранено только для совместимости "
                "и не является α. Профили интенсивности, угловой закон и параметр самопоглощения "
                "настраиваются отдельно в модуле оптики монохроматора."
            ),
            icon_name=_SETTINGS_PAGE_ICONS["xray_tube"],
        ),
        SettingPage(
            key="detector_hardware",
            title="Конструкция детектора",
            fields=(
                SettingField(
                    "detector_scale_gap_mm", "Зазор нижней шкалы под ступенью ω",
                    0.0, 30.0, 0.5, 1, " мм",
                    tooltip="Вертикальный монтажный зазор между ступенью ω и нижним цилиндром детекторной шкалы.",
                ),
                SettingField(
                    "detector_scale_height_mm", "Высота нижнего шкального цилиндра",
                    5.0, 40.0, 0.5, 1, " мм",
                    tooltip="Высота нижнего цилиндра; его радиус автоматически равен радиусу ступени ω.",
                ),
                SettingField(
                    "detector_matrix_recess_mm", "Заглубление активной матрицы",
                    0.5, 4.0, 0.1, 1, " мм",
                    tooltip=(
                        "Глубина утопления чувствительной поверхности относительно передней панели. "
                        "1.5 мм — начальная оценка, которую следует уточнить по реальному узлу."
                    ),
                ),
            ),
            description=(
                "Геометрическая модель старой механической ревизии AdvaPIX TPX3: "
                "корпус 125 × 79 × 30.5 мм; матрица 256 × 256 пикселей с шагом 55 мкм "
                "(активная область 14.08 × 14.08 мм). Эти габариты, толщина сенсора, "
                "рамка окна и размеры кронштейна заданы конструктивными константами модели. "
                "Регулируемые здесь три поля — только монтажные размеры шкалы и посадки матрицы. "
                "Поворот γD, расстояние до центра матрицы и ΔZ остаются в левой панели."
            ),
            icon_name=_SETTINGS_PAGE_ICONS["detector_hardware"],
        ),
    ))
    return tuple(pages)


INSTRUMENT_SETTINGS_PAGES = _build_instrument_settings_pages()
INSTRUMENT_SETTINGS_KEYS = tuple(
    field.key for page in INSTRUMENT_SETTINGS_PAGES for field in page.fields
)


class InstrumentKinematicsWindow(QMainWindow):
    """Scientific workbench: parameter sidebar + four independent MDI views."""

    def __init__(self, geometry: InstrumentGeometry, config_path: Path, parent=None):
        super().__init__(parent)
        geometry.validate()
        self.geometry_model = InstrumentGeometry(**asdict(geometry))
        self.config_path = Path(config_path).expanduser().resolve()
        self._theme = resolve_theme(self)
        self._applying_theme = False
        self._controls: dict[str, QDoubleSpinBox] = {}
        self._diffraction_controls: dict[str, QDoubleSpinBox | QSpinBox] = {}
        self._diffraction_material_combo: QComboBox | None = None
        self._diffraction_mode_combo: QComboBox | None = None
        self._beam_profile_reference_combo: QComboBox | None = None
        self._beam_divergence_reference_combo: QComboBox | None = None
        self._beam_observed_dx_checkbox: QCheckBox | None = None
        self._press_columns_checkbox: QCheckBox | None = None
        self._beam_profile_dimension_labels: dict[str, QLabel] = {}
        self._diffraction_result_edit: QPlainTextEdit | None = None
        self._diffraction_calculate_button: QPushButton | None = None
        self._recommendation_actions: dict[str, QToolButton] = {}
        self._recommendation_values: dict[str, float] = {}
        self._recommendation_action_host: QWidget | None = None
        self._last_diffraction_result: str | None = None
        self._calculating_diffraction = False
        self._sections: dict[str, CollapsibleSection] = {}
        self._settings_dialog: SettingsDialog | None = None
        self._settings_button: QToolButton | None = None
        self._section_info_sections: list[CollapsibleSection] = []
        self._mono_asymmetry_spin: QDoubleSpinBox | None = None
        self._mono_asymmetry_mode_button: CompactModeButton | None = None
        self._updating_controls = False
        self._restoring_ui_preferences = False
        self._setting_auto_center = False
        self._pending_auto_center_feedback: tuple[str, str] | None = None
        self._auto_center_feedback_label: QLabel | None = None
        self._auto_center_button: QPushButton | None = None
        self._sidebar_width = 350
        self._ui_preferences: dict = {}
        self._rendered_model = InstrumentGeometry(**asdict(self.geometry_model))
        self._reciprocal_pose_restore_angles: tuple[float, float] | None = None
        # Scan images and their exact geometry are transient until an explicit
        # export is requested in the Scans manager.  Never auto-write them.
        self.scan_session = ScanSession()
        try:
            self._ui_preferences = load_workspace_layout_settings("instrument_kinematics")
        except Exception:
            # User-interface preferences are optional; a broken settings file
            # must not prevent the geometry tool from starting.
            self._ui_preferences = {}

        self.setObjectName("InstrumentKinematicsMainWindow")
        self.setWindowTitle("ROC-MCS · Геометрия установки и кинематика")
        self.setMinimumSize(900, 600)
        self.setProperty("rocMcsTheme", self._theme)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(35)
        self._refresh_timer.timeout.connect(self._refresh_views)

        # Detector calculations run outside the GUI thread.  A single dedicated
        # worker avoids oversubscribing the workstation and serializes scans.
        self._detector_pool = QThreadPool(self)
        self._detector_pool.setMaxThreadCount(1)
        self._detector_generation = 0
        self._detector_cancel_event = None
        self._detector_task = None
        self._detector_scan_dialog = None
        self._detector_scan_cancel_event = None
        self._detector_debounce_timer = QTimer(self)
        self._detector_debounce_timer.setSingleShot(True)
        self._detector_debounce_timer.setInterval(300)
        self._detector_debounce_timer.timeout.connect(self._start_detector_preview)

        self._preferences_timer = QTimer(self)
        self._preferences_timer.setSingleShot(True)
        self._preferences_timer.setInterval(350)
        self._preferences_timer.timeout.connect(self._save_ui_preferences)

        self._build_ui()
        self._build_shortcuts()
        self._restore_ui_preferences()
        self._update_diagnostics()
        self._apply_theme(self._theme, persist=False)

    def closeEvent(self, event):  # noqa: N802 - Qt override
        self._refresh_timer.stop()
        self._preferences_timer.stop()
        self._detector_debounce_timer.stop()
        if self._detector_cancel_event is not None:
            self._detector_cancel_event.set()
        if self._detector_scan_cancel_event is not None:
            self._detector_scan_cancel_event.set()
        try:
            self._detector_pool.clear()
            self._detector_pool.waitForDone(1200)
        except Exception:
            pass
        try:
            self.workspace.mdi_area.save_geometry()
            self._save_ui_preferences()
        except Exception:
            # Closing the instrument workbench must not be blocked by settings I/O.
            pass
        # The embedded VTK timer/interactor must be stopped before Qt destroys
        # the QVTK widget or its OpenGL context. This is intentionally explicit
        # rather than relying on QObject destruction order.
        try:
            self.workspace.shutdown_vtk()
        except Exception:
            pass
        super().closeEvent(event)

    # ------------------------------------------------------------------ layout
    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("instrumentKinematicsCentral")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(7, 6, 7, 7)
        root.setSpacing(5)

        header = QHBoxLayout()
        title = QLabel("INSTRUMENT GEOMETRY · KINEMATICS WORKBENCH", central)
        title.setObjectName("instrumentKinematicsTitle")
        title.setStyleSheet("font-weight:700; letter-spacing:0.45px; font-size:11px;")
        header.addWidget(title)
        header.addStretch(1)
        self.sidebar_toggle_button = QToolButton(central)
        self.sidebar_toggle_button.setObjectName("instrumentSidebarToggle")
        self.sidebar_toggle_button.setCheckable(True)
        self.sidebar_toggle_button.setChecked(True)
        self.sidebar_toggle_button.setText("Скрыть параметры ◂")
        self.sidebar_toggle_button.setToolTip(
            "Свернуть левую панель параметров, чтобы увеличить рабочую область. Ctrl+Alt+P"
        )
        self.sidebar_toggle_button.toggled.connect(self._set_sidebar_visible)
        header.addWidget(self.sidebar_toggle_button)
        self.status_label = QLabel("Геометрия подготовлена", central)
        self.status_label.setObjectName("instrumentKinematicsStatus")
        self.status_label.setWordWrap(False)
        header.addWidget(self.status_label)
        self.theme_button = QToolButton(central)
        self.theme_button.setObjectName("instrumentKinematicsThemeToggle")
        self.theme_button.setAutoRaise(True)
        self.theme_button.setIconSize(QSize(16, 16))
        self.theme_button.setFixedSize(28, 28)
        self.theme_button.setToolTip("Переключить тему приложения")
        self.theme_button.setAccessibleName("Переключить светлую или тёмную тему")
        self.theme_button.clicked.connect(self._toggle_theme)
        header.addWidget(self.theme_button)
        self._settings_button = QToolButton(central)
        self._settings_button.setObjectName("instrumentKinematicsSettingsButton")
        self._settings_button.setAutoRaise(True)
        self._settings_button.setIconSize(QSize(16, 16))
        self._settings_button.setFixedSize(28, 28)
        self._settings_button.setToolTip("Настройки установки и фиксированной геометрии")
        self._settings_button.setAccessibleName("Открыть настройки геометрии установки")
        self._settings_button.clicked.connect(self._open_instrument_settings)
        header.addWidget(self._settings_button)
        root.addLayout(header)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.main_splitter.setObjectName("instrumentKinematicsMainSplitter")
        self.main_splitter.setChildrenCollapsible(False)
        root.addWidget(self.main_splitter, 1)

        # QSplitter has no child at index 0 until the sidebar is inserted.
        # Set per-child collapsibility only after both splitter widgets exist.
        self._build_parameter_sidebar()
        self.workspace = InstrumentWorkspaceWidget(self.geometry_model, self.main_splitter)
        self.workspace.set_scan_session(self.scan_session)
        self.workspace.detector_compute_requested.connect(self._schedule_detector_preview)
        self.workspace.detector_geometry_changed.connect(self._on_detector_geometry_changed)
        self.workspace.detector_full_calculation_requested.connect(self._start_detector_full_calculation)
        self.workspace.detector_scan_requested.connect(self._open_detector_scan_dialog)
        self.workspace.detector_panel.kalpha2_ratio_changed.connect(
            self._set_detector_kalpha2_relative_weight
        )
        self.workspace.detector_panel.set_kalpha2_relative_weight(
            self.geometry_model.detector_kalpha2_relative_weight
        )
        self.workspace.scan_capture_requested.connect(self._capture_detector_scan)
        self.workspace.restore_scan_requested.connect(self._restore_detector_scan)
        self.workspace.reciprocal_pose_apply_requested.connect(
            self._apply_reciprocal_motor_pose
        )
        self.workspace.reciprocal_pose_restore_requested.connect(
            self._restore_reciprocal_motor_pose
        )
        self.workspace.beam_appearance_changed.connect(
            lambda _values: self._schedule_ui_preferences_save()
        )
        self.workspace.reciprocal_space_options_changed.connect(
            lambda _values: self._schedule_ui_preferences_save()
        )
        self.main_splitter.addWidget(self.workspace)
        self.main_splitter.setCollapsible(0, True)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([self._sidebar_width, 1120])
        self.main_splitter.splitterMoved.connect(lambda *_: self._schedule_ui_preferences_save())

    # ------------------------------------------------------- modelled detector
    def _set_detector_kalpha2_relative_weight(self, value: float) -> None:
        """Commit the explicit spectral mixture weight to both config snapshots."""
        value = float(value)
        candidate = InstrumentGeometry(**asdict(self.geometry_model))
        candidate.detector_kalpha2_relative_weight = value
        candidate.validate()
        self.geometry_model = candidate
        self._rendered_model = InstrumentGeometry(**asdict(candidate))
        self._schedule_ui_preferences_save()
        self._schedule_detector_preview()

    def _on_detector_geometry_changed(self, geometry) -> None:
        """Debounce live detector updates after a geometry transaction commits."""
        if not bool(geometry.monochromator_enabled) or not bool(geometry.detector_enabled):
            self._detector_debounce_timer.stop()
            if self._detector_cancel_event is not None:
                self._detector_cancel_event.set()
            self.workspace.clear_detector_result(
                "Включите монохроматор и 2D-детектор, чтобы рассчитать первичный пучок."
            )
            return
        if self.workspace.mdi_area.is_panel_visible("e"):
            self._schedule_detector_preview()

    def _schedule_detector_preview(self) -> None:
        """Coalesce rapid control edits into one preview calculation."""
        if not self.workspace.mdi_area.is_panel_visible("e"):
            return
        geometry = self._rendered_model
        if not geometry.monochromator_enabled or not geometry.detector_enabled:
            self.workspace.clear_detector_result(
                "Для расчёта включите монохроматор и детектор в левой панели."
            )
            return
        if self._detector_cancel_event is not None:
            self._detector_cancel_event.set()
        self._detector_debounce_timer.start()

    def _start_detector_preview(self) -> None:
        self._launch_detector_calculation("preview")

    def _start_detector_full_calculation(self) -> None:
        self._detector_debounce_timer.stop()
        self._launch_detector_calculation("full")

    def _launch_detector_calculation(self, quality: str) -> None:
        from dataclasses import asdict
        geometry = InstrumentGeometry(**asdict(self._rendered_model))
        if not geometry.monochromator_enabled or not geometry.detector_enabled:
            self.workspace.clear_detector_result(
                "Для расчёта включите монохроматор и детектор."
            )
            return
        if self._detector_cancel_event is not None:
            self._detector_cancel_event.set()
        self._detector_generation += 1
        generation = self._detector_generation
        cancel_event = Event()
        self._detector_cancel_event = cancel_event
        task = DetectorCalculationTask(
            generation, asdict(geometry), quality=quality,
            backend="auto", cancel_event=cancel_event,
        )
        task.signals.completed.connect(self._on_detector_calculation_completed)
        task.signals.progress.connect(self._on_detector_calculation_progress)
        task.signals.failed.connect(self._on_detector_calculation_failed)
        task.signals.cancelled.connect(self._on_detector_calculation_cancelled)
        self._detector_task = task
        self.workspace.detector_panel.set_busy(
            "Полный расчёт…" if quality == "full" else "Расчёт обновлённого положения…"
        )
        self._detector_pool.start(task)

    def _on_detector_calculation_progress(self, generation: int, _completed: int, message: str) -> None:
        if int(generation) != self._detector_generation:
            return
        self.workspace.detector_panel.set_progress(str(message))

    def _on_detector_calculation_completed(self, generation: int, geometry_values: dict, result) -> None:
        from dataclasses import asdict
        if int(generation) != self._detector_generation:
            return
        # A late result must never overwrite a newer visible mechanical pose.
        if asdict(self._rendered_model) != dict(geometry_values):
            self._schedule_detector_preview()
            return
        self.workspace.update_detector_result(
            result,
            geometry_summary=(
                f"γD={self._rendered_model.detector_angle_deg:+.3f}° · "
                f"D={self._rendered_model.detector_distance_mm:.3f} мм"
            ),
        )
        self._detector_task = None

    def _on_detector_calculation_failed(self, generation: int, message: str) -> None:
        if int(generation) != self._detector_generation:
            return
        self.workspace.set_detector_status(message, error=True)
        self._detector_task = None

    def _on_detector_calculation_cancelled(self, generation: int) -> None:
        if int(generation) == self._detector_generation:
            self._detector_task = None

    def _open_detector_scan_dialog(self) -> None:
        if not self._rendered_model.monochromator_enabled or not self._rendered_model.detector_enabled:
            QMessageBox.information(
                self, "Модельный скан", "Для модельного скана включите монохроматор и детектор."
            )
            return
        if self._detector_scan_dialog is not None and self._detector_scan_dialog.isVisible():
            self._detector_scan_dialog.raise_()
            self._detector_scan_dialog.activateWindow()
            return
        dialog = DetectorScanDialog(self._rendered_model, self)
        dialog.start_requested.connect(self._start_detector_scan_task)
        dialog.cancel_requested.connect(self._cancel_detector_scan_task)
        dialog.finished.connect(lambda _result: setattr(self, "_detector_scan_dialog", None))
        self._detector_scan_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _start_detector_scan_task(self, spec: dict) -> None:
        from dataclasses import asdict
        dialog = self._detector_scan_dialog
        if dialog is None:
            return
        if self._detector_cancel_event is not None:
            self._detector_cancel_event.set()
        if self._detector_scan_cancel_event is not None:
            self._detector_scan_cancel_event.set()
        self._detector_generation += 1
        generation = self._detector_generation
        cancel_event = Event()
        self._detector_scan_cancel_event = cancel_event
        base = InstrumentGeometry(**asdict(self._rendered_model))
        task = DetectorScanTask(
            generation, asdict(base), spec,
            first_sequence=self.scan_session.next_sequence,
            cancel_event=cancel_event,
        )
        task.signals.progress.connect(self._on_detector_scan_progress)
        task.signals.completed.connect(self._on_detector_scan_completed)
        task.signals.failed.connect(self._on_detector_scan_failed)
        task.signals.cancelled.connect(self._on_detector_scan_cancelled)
        self._detector_task = task
        dialog.set_progress(0, len(spec.get("values", ())), "Подготовка модельного скана…")
        self.workspace.set_detector_status("Выполняется модельный скан…")
        self._detector_pool.start(task)

    def _on_detector_scan_progress(self, generation: int, completed: int, message: str) -> None:
        if int(generation) != self._detector_generation:
            return
        dialog = self._detector_scan_dialog
        if dialog is not None:
            dialog.set_progress(completed, dialog.progress.maximum(), message)

    def _on_detector_scan_completed(self, generation: int, spec: dict, snapshots) -> None:
        if int(generation) != self._detector_generation:
            return
        try:
            # Commit the whole series only after every point passed model and
            # metadata validation.  This prevents partially valid scans.
            stored = self.scan_session.add_many(snapshots)
        except Exception as exc:
            self._on_detector_scan_failed(generation, f"Ошибка сохранения серии: {type(exc).__name__}: {exc}")
            return
        self.workspace.refresh_scans(show=True)
        dialog = self._detector_scan_dialog
        if dialog is not None:
            dialog.set_finished(len(stored))
        self.workspace.set_detector_status(
            f"Модельный скан завершён: {len(stored)} карт добавлено в общую ленту Scans."
        )
        self.status_label.setText(
            f"Модельный скан {spec.get('parameter', '')}: {len(stored)} точек добавлено в Scans"
        )
        self._detector_task = None

    def _on_detector_scan_failed(self, generation: int, message: str) -> None:
        if int(generation) != self._detector_generation:
            return
        dialog = self._detector_scan_dialog
        if dialog is not None:
            dialog.set_failed(message)
        self.workspace.set_detector_status(message, error=True)
        self._detector_task = None

    def _on_detector_scan_cancelled(self, generation: int) -> None:
        if int(generation) != self._detector_generation:
            return
        dialog = self._detector_scan_dialog
        if dialog is not None:
            dialog.set_cancelled()
        self.workspace.set_detector_status("Модельный скан отменён; неполная серия не добавлена.")
        self._detector_task = None

    def _cancel_detector_scan_task(self) -> None:
        if self._detector_scan_cancel_event is not None:
            self._detector_scan_cancel_event.set()

    def _capture_detector_scan(self) -> None:
        """Capture the last successfully rendered detector footprint + geometry."""
        requested_configuration = asdict(self.geometry_model)
        if self._refresh_timer.isActive():
            self._refresh_timer.stop()
            self._refresh_views()
        if asdict(self._rendered_model) != requested_configuration:
            QMessageBox.warning(
                self, "Снимок не создан",
                "Текущая конфигурация не прошла обновление сцены. "
                "Снимок не создан, чтобы не записать изображение от другой геометрии.",
            )
            return
        geometry = InstrumentGeometry(**asdict(self._rendered_model))
        try:
            snapshot = capture_detector_snapshot(
                geometry, sequence=self.scan_session.next_sequence,
                beam_appearance=self.workspace.beam_appearance,
            )
            stored = self.scan_session.add(snapshot)
        except (ScanCaptureError, ValueError, TypeError, RuntimeError) as exc:
            QMessageBox.warning(self, "Не удалось сделать снимок детектора", str(exc))
            return
        except Exception as exc:
            # Keep unexpected model/renderer failures visible to the researcher
            # while leaving the in-memory collection unchanged.
            QMessageBox.critical(
                self, "Ошибка снимка детектора",
                f"Снимок не добавлен в текущую сессию.\n{type(exc).__name__}: {exc}",
            )
            return
        self.workspace.refresh_scans(show=True)
        self.status_label.setText(
            f"Добавлен {stored.label} · геометрический снимок детектора · {self.scan_session.count} в сессии"
        )
        self.status_label.setToolTip(
            "Сохранены дискретная геометрическая маска (видимый/затенённый след), "
            "полная конфигурация InstrumentGeometry и координаты матрицы LAB. "
            "Это не экспериментальные photon counts и не измеренная RCI-топограмма. "
            "Данные пока находятся только в памяти; используйте Менеджер снимков → Сохранить… "
            "для явного экспорта."
        )

    def _restore_detector_scan(self, scan_id: str) -> None:
        """Atomically restore a snapshot's complete InstrumentGeometry."""
        snapshot = self.scan_session.get(str(scan_id))
        if snapshot is None:
            QMessageBox.warning(
                self, "Снимок не найден",
                "Выбранный снимок больше не находится в текущей сессии.",
            )
            self.workspace.refresh_scans()
            return
        try:
            candidate, migration_notices = geometry_from_mapping(snapshot.configuration)
            candidate.validate()
            self._set_model(candidate)
        except Exception as exc:
            QMessageBox.warning(
                self, "Не удалось восстановить конфигурацию",
                f"Снимок «{snapshot.label}» сохранён, но его конфигурация не применена.\n\n"
                f"{type(exc).__name__}: {exc}\n\n"
                "Текущая геометрия оставлена без изменений.",
            )
            return
        self.status_label.setText(
            f"Восстановлена конфигурация {snapshot.label} · снимок #{snapshot.sequence:03d}"
        )
        tooltip = (
            f"Конфигурация восстановлена из снимка от {snapshot.captured_at}. "
            f"Z детектора={snapshot.detector_z_mm:+.3f} мм; "
            f"γD={snapshot.detector_angle_deg:+.3f}°. "
            "Изображение снимка осталось в ленте; восстановление не удаляет и не перезаписывает снимок."
        )
        if migration_notices:
            tooltip += "\nМиграция формата: " + "; ".join(migration_notices)
        self.status_label.setToolTip(tooltip)

    def _settings_dialog_value_keys(self) -> tuple[str, ...]:
        return INSTRUMENT_SETTINGS_KEYS

    def _open_instrument_settings(self) -> None:
        """Open fixed-instrument settings with atomic preview and rollback."""
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return
        snapshot = InstrumentGeometry(**asdict(self.geometry_model))
        values = {key: getattr(snapshot, key) for key in INSTRUMENT_SETTINGS_KEYS}
        dialog = SettingsDialog(
            "Настройки геометрии установки",
            INSTRUMENT_SETTINGS_PAGES,
            values,
            on_apply=self._apply_instrument_settings_preview,
            on_cancel=lambda: self._restore_instrument_settings_snapshot(snapshot),
            theme=self._theme,
            theme_palette=theme_colors(self._theme),
            parent=self,
        )
        self._settings_dialog = dialog
        try:
            dialog.exec()
        finally:
            self._settings_dialog = None
            dialog.deleteLater()

    def _apply_instrument_settings_preview(self, values: dict) -> tuple[bool, str]:
        """Validate and render one settings preview before committing it."""
        self._refresh_timer.stop()
        candidate = InstrumentGeometry(**asdict(self.geometry_model))
        # hψ is a primary LAB measurement entered by the operator.  Only
        # values reconstructed from hψ and the ring/support dimensions belong
        # here; silently skipping psi_axis_height_mm would restore the previous
        # model value after every Apply and make the field appear immutable.
        derived_keys = {
            "omega_stage_top_clearance_mm", "ring_to_sample_mm",
            "collimator_exit_to_omega_clearance_mm", "monochromator_to_sample_mm",
            "plate_lower_far_edge_mm", "plate_lower_corner_cut_mm",
            "plate_upper_corner_cut_mm", "ring_face_to_omega_axis_mm",
            "washer_lower_outer_radius_mm", "washer_lower_outer_diameter_mm",
            "washer_upper_outer_radius_mm", "washer_upper_outer_diameter_mm",
        }
        try:
            for key, value in values.items():
                if key in derived_keys:
                    continue
                if key not in INSTRUMENT_SETTINGS_KEYS:
                    raise ValueError(f"Неизвестный параметр настроек: {key}")
                setattr(candidate, key, value)
            candidate.sync_mechanical_datums()
            candidate.validate()
            # Workspace updates are transactional: all matplotlib panels and
            # the VTK scene are prepared before any view is committed.
            self.workspace.update_geometry(candidate)
        except Exception as exc:
            return False, f"Не применено: {type(exc).__name__}: {exc}"

        self.geometry_model = candidate
        self._rendered_model = InstrumentGeometry(**asdict(candidate))
        # Reflect normalized and derived values (notably the collimator-to-ω
        # dimension chain) back into the open dialog without emitting edits.
        if self._settings_dialog is not None:
            self._settings_dialog.set_values(asdict(candidate))
        self._pending_auto_center_feedback = None
        self._sync_parameter_controls(candidate)
        self._mark_diffraction_result_stale("изменена фиксированная геометрия установки")
        self._update_diagnostics()
        self.status_label.setText("Предпросмотр настроек применён")
        self.status_label.setToolTip(
            "Изменения уже видны в четырёх видах, окно настроек остаётся открытым. "
            "Отмена восстановит состояние до открытия окна."
        )
        return True, "Применено к сцене. Окно остаётся открытым; «Отмена» вернёт исходную геометрию."

    def _restore_instrument_settings_snapshot(self, snapshot: InstrumentGeometry) -> None:
        """Restore the geometry captured when the settings dialog was opened."""
        self._refresh_timer.stop()
        if asdict(self.geometry_model) == asdict(snapshot):
            return
        candidate = InstrumentGeometry(**asdict(snapshot))
        try:
            self.workspace.update_geometry(candidate)
        except Exception as exc:
            self.status_label.setText("Не удалось восстановить исходную сцену настроек")
            self.status_label.setToolTip(f"{type(exc).__name__}: {exc}")
            QMessageBox.critical(
                self, "Ошибка отмены настроек",
                "Не удалось вернуть предыдущую геометрию. Текущая сцена оставлена без дальнейших изменений.\n\n"
                + str(exc),
            )
            return
        self.geometry_model = candidate
        self._rendered_model = InstrumentGeometry(**asdict(candidate))
        self._sync_parameter_controls(candidate)
        self._update_diagnostics()
        self.status_label.setText("Предпросмотр настроек отменён; исходная геометрия восстановлена")
        self.status_label.setToolTip("Восстановлена конфигурация, которая была активна при открытии окна настроек.")

    def _build_parameter_sidebar(self) -> None:
        scroll = QScrollArea(self.main_splitter)
        self.sidebar_scroll = scroll
        scroll.setObjectName("instrumentKinematicsSidebarScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(300)
        scroll.setMaximumWidth(420)

        body = QWidget(scroll)
        body.setObjectName("instrumentKinematicsSidebar")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 3, 5, 5)
        layout.setSpacing(5)
        scroll.setWidget(body)

        for section_key, (title, expanded, specs) in zip(PARAMETER_GROUP_KEYS, PARAMETER_GROUPS):
            if section_key in SETTINGS_DIALOG_GROUP_KEYS:
                continue
            section = CollapsibleSection(title, expanded=expanded, parent=body)
            self._sections[section_key] = section
            section.expandedChanged.connect(self._schedule_ui_preferences_save)
            form_host = QWidget(section.body)
            form = QFormLayout(form_host)
            form.setContentsMargins(2, 1, 2, 1)
            form.setHorizontalSpacing(7)
            form.setVerticalSpacing(4)
            form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            for key, label, low, high, step, decimals, suffix, tooltip in specs:
                spin = QDoubleSpinBox(form_host)
                spin.setRange(float(low), float(high))
                if key == "omega_stage_top_clearance_mm":
                    spin.setMinimum(minimum_omega_stage_top_clearance_mm(self.geometry_model))
                spin.setDecimals(int(decimals))
                spin.setSingleStep(float(step))
                spin.setKeyboardTracking(False)
                spin.setAccelerated(True)
                spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
                spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                spin.setFixedWidth(112)
                spin.setSuffix(suffix)
                spin.setValue(float(getattr(self.geometry_model, key)))
                spin.setToolTip(tooltip)
                spin.setObjectName(f"instrumentParameter_{key}")
                angle_role = {
                    "psi_bearing_deg": "installationAzimuth",
                    "psi_deg": "psiMotor",
                    "omega_deg": "omegaMotor",
                }.get(key)
                motion_role = {
                    "carrier_transverse_offset_mm": "transverseSlide",
                }.get(key)
                if angle_role:
                    spin.setProperty("angleRole", angle_role)
                if motion_role:
                    spin.setProperty("motionRole", motion_role)
                spin.valueChanged.connect(lambda value, parameter=key: self._on_parameter_changed(parameter, value))
                self._controls[key] = spin
                label_widget = QLabel(label, form_host)
                label_widget.setToolTip(tooltip)
                if angle_role:
                    label_widget.setProperty("angleRole", angle_role)
                if motion_role:
                    label_widget.setProperty("motionRole", motion_role)
                form.addRow(label_widget, spin)
                if key == "carrier_transverse_offset_mm":
                    action_host = QWidget(form_host)
                    action_row = QHBoxLayout(action_host)
                    action_row.setContentsMargins(0, 0, 0, 0)
                    action_row.setSpacing(6)
                    self._auto_center_button = QPushButton("Найти центр", action_host)
                    self._auto_center_button.setObjectName("instrumentAutoCenterSampleButton")
                    self._auto_center_button.setFixedSize(92, 22)
                    self._auto_center_button.setAutoDefault(False)
                    self._auto_center_button.setToolTip(
                        "Автоматически подобрать только поперечный ход s⊥, чтобы неподвижный "
                        "LAB-пучок проходил через образец. Углы, высота пучка и сам пучок не меняются. "
                        "Если доступного хода недостаточно или пучок не пересекает объём образца, "
                        "положение не будет изменено."
                    )
                    self._auto_center_button.clicked.connect(self._auto_center_sample_under_beam)
                    self._auto_center_feedback_label = QLabel("", action_host)
                    self._auto_center_feedback_label.setObjectName("instrumentAutoCenterFeedback")
                    self._auto_center_feedback_label.setMinimumWidth(0)
                    self._auto_center_feedback_label.setMaximumHeight(22)
                    self._auto_center_feedback_label.setToolTip(
                        "Результат последнего геометрического автоцентрирования."
                    )
                    action_row.addWidget(self._auto_center_button, 0, Qt.AlignmentFlag.AlignLeft)
                    action_row.addWidget(self._auto_center_feedback_label, 1)
                    action_row.addStretch(1)
                    form.addRow("", action_host)
            if section_key == "table":
                self._press_columns_checkbox = QCheckBox(
                    "Показывать четыре стойки пневмопресса", form_host
                )
                self._press_columns_checkbox.setObjectName(
                    "instrumentParameter_show_press_columns"
                )
                self._press_columns_checkbox.setToolTip(
                    "Включает или скрывает только четыре вертикальные стойки пресса в VTK-сцене. "
                    "Столик, шайбы, приёмное кольцо, оси, кинематика и расчёты не изменяются. "
                    "Состояние сохраняется в JSON-параметре show_press_columns."
                )
                self._press_columns_checkbox.setChecked(
                    bool(self.geometry_model.show_press_columns)
                )
                self._press_columns_checkbox.toggled.connect(
                    lambda checked: self._on_parameter_changed(
                        "show_press_columns", bool(checked)
                    )
                )
                form.addRow(self._press_columns_checkbox)
            section.content_layout.addWidget(form_host)
            if title == "ОБРАЗЕЦ":
                self._attach_section_info(
                    section,
                    "Образец и базис крепления",
                    "Модель держателя: вертикальная пластина с полностью опёртой нижней гранью. "
                    "Правый базис крепления задан явно: кристаллографические +u, +v, +n "
                    "соответствуют локальным +Yₛ, +Zₛ, +Xₛ. Поэтому Xₛ — толщина, "
                    "Yₛ — ширина, Zₛ — высота. При расчёте рефлекса сохраняются положение "
                    "и поворот столика; подбираются только реальные вращения ψ и ω, а "
                    "поперечный ход s⊥ оценивается отдельно. Наклона держателя вокруг G "
                    "в механике этой установки нет.",
                )
            layout.addWidget(section)

        self._build_diffraction_sidebar(layout, body)

        # Tube geometry is maintained in the dedicated Settings page. The
        # sidebar is reserved for live sample/optical pose controls.

        monochromator = CollapsibleSection("МОНОХРОМАТОР Si · БРЭГГ", expanded=False, parent=body)
        self._sections["monochromator"] = monochromator
        monochromator.expandedChanged.connect(self._schedule_ui_preferences_save)
        mono_layout = QVBoxLayout()
        mono_layout.setContentsMargins(2, 2, 2, 2)
        mono_layout.setSpacing(4)

        self._mono_enabled_checkbox = QCheckBox(
            "Показывать монохроматор и два лучевых пути Kα", monochromator.body
        )
        self._mono_enabled_checkbox.setObjectName("instrumentMonochromatorEnabled")
        self._mono_enabled_checkbox.setChecked(self.geometry_model.monochromator_enabled)
        self._mono_enabled_checkbox.setToolTip(
            "Включает только оптический слой схемы. При выключении сохраняется прежняя схема "
            "с неподвижным лучом +X; кинематика образца не изменяется."
        )
        self._mono_enabled_checkbox.toggled.connect(
            lambda value: self._on_monochromator_parameter_changed("monochromator_enabled", bool(value))
        )
        mono_layout.addWidget(self._mono_enabled_checkbox)

        self._mono_assembly_checkbox = QCheckBox(
            "Показывать корпус и коллиматор", monochromator.body
        )
        self._mono_assembly_checkbox.setObjectName("instrumentMonochromatorAssemblyVisible")
        self._mono_assembly_checkbox.setChecked(self.geometry_model.monochromator_assembly_visible)
        self._mono_assembly_checkbox.setToolTip(
            "Показывает/скрывает только механическую сборку корпуса монохроматора, переходного "
            "адаптера и трубы коллиматора. Кристалл Si, источник, центральные лучи и расчёты "
            "остаются включёнными и не изменяются."
        )
        self._mono_assembly_checkbox.toggled.connect(
            lambda value: self._on_monochromator_parameter_changed(
                "monochromator_assembly_visible", bool(value)
            )
        )
        mono_layout.addWidget(self._mono_assembly_checkbox)

        mono_form_host = QWidget(monochromator.body)
        mono_form = QFormLayout(mono_form_host)
        mono_form.setContentsMargins(2, 1, 2, 1)
        mono_form.setHorizontalSpacing(7)
        mono_form.setVerticalSpacing(4)
        mono_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        mono_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._mono_hkl_combo = QComboBox(mono_form_host)
        self._mono_hkl_combo.setObjectName("instrumentMonochromatorReflection")
        self._mono_hkl_combo.setEditable(True)
        self._mono_hkl_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        for hkl in SILICON_ALLOWED_REFLECTIONS:
            self._mono_hkl_combo.addItem("".join(map(str, hkl)))
        self._mono_hkl_combo.setCurrentText(self.geometry_model.monochromator_hkl)
        self._mono_hkl_combo.setToolTip(
            "Выберите частый рефлекс из списка или введите h k l вручную. Для структуры Si "
            "проверяется правило систематических погасаний алмазной структуры; обе длины волн "
            "должны удовлетворять условию Брэгга. d и θB затем независимо рассчитываются xraylib."
        )
        self._mono_hkl_combo.activated.connect(
            lambda _index: self._on_monochromator_parameter_changed(
                "monochromator_hkl", self._mono_hkl_combo.currentText().strip()
            )
        )
        self._mono_hkl_combo.lineEdit().editingFinished.connect(
            lambda: self._on_monochromator_parameter_changed(
                "monochromator_hkl", self._mono_hkl_combo.currentText().strip()
            )
        )
        mono_form.addRow("Отражение Si (hkl)", self._mono_hkl_combo)

        self._mono_line_source_combo = QComboBox(mono_form_host)
        self._mono_line_source_combo.setObjectName("instrumentMonochromatorLineSource")
        self._mono_line_source_combo.addItem("Oxford Xcalibur · табличные λ", "oxford_xcalibur")
        self._mono_line_source_combo.addItem("Энергии линий Mo из xraylib", "xraylib")
        source_index = self._mono_line_source_combo.findData(self.geometry_model.monochromator_line_source)
        self._mono_line_source_combo.setCurrentIndex(max(source_index, 0))
        self._mono_line_source_combo.setToolTip(
            "Oxford Xcalibur: Mo Kα₁=0.7093187 Å, Kα₂=0.713609 Å, "
            "Kβ₁=0.632305 Å (Appendix 1, User Manual v2.4). Текущий трассировщик "
            "использует две Kα-ветви; Kβ₁ сохранена как справочная линия и пока не трассируется. "
            "xraylib: энергии переходов Mo KL₃/KL₂ из собственной NIST-derived таблицы "
            "библиотеки с пересчётом λ=hc/E; значения закономерно немного отличаются. Оба "
            "варианта используют xraylib "
            "для d(Si,hkl) и углов Брэгга. Старый ключ project_calibrated мигрирует в Oxford."
        )
        self._mono_line_source_combo.currentIndexChanged.connect(
            lambda _index: self._on_monochromator_parameter_changed(
                "monochromator_line_source", str(self._mono_line_source_combo.currentData())
            )
        )
        mono_form.addRow("Спектральные данные", self._mono_line_source_combo)

        self._mono_cell_source_combo = QComboBox(mono_form_host)
        self._mono_cell_source_combo.setObjectName("instrumentMonochromatorCellSource")
        self._mono_cell_source_combo.addItem(
            "NIST CODATA 2018 · 22,5 °C", "nist_codata_2018"
        )
        self._mono_cell_source_combo.addItem(
            "Встроенная метрика xraylib", "xraylib_database"
        )
        cell_index = self._mono_cell_source_combo.findData(
            self.geometry_model.monochromator_cell_source
        )
        self._mono_cell_source_combo.setCurrentIndex(max(cell_index, 0))
        self._mono_cell_source_combo.setToolTip(
            "Оба варианта используют xraylib.Crystal_dSpacing и xraylib.Bragg_angle. "
            "NIST сохраняет прежнюю метрику проекта a=5.431020511 Å (22,5 °C), "
            "переданную xraylib как переопределённые параметры ячейки. Встроенная запись Si "
            "использует метрику установленной версии базы xraylib (точное a показывается "
            "в диагностике). Выбор влияет на d и углы Брэгга; не меняет атомный базис Si."
        )
        self._mono_cell_source_combo.currentIndexChanged.connect(
            lambda _index: self._on_monochromator_parameter_changed(
                "monochromator_cell_source", str(self._mono_cell_source_combo.currentData())
            )
        )
        mono_form.addRow("Метрика ячейки Si", self._mono_cell_source_combo)

        asymmetry_modes = (
            ("alpha", "α", "Задавать знаковый угол между поверхностью пластины и отражающими плоскостями (hkl)."),
            ("b", "b₁", "Задавать положительный модуль коэффициента асимметрии для Mo Kα₁. Угол α пересчитывается по θB(Kα₁); b₂ для Kα₂ рассчитывается отдельно."),
        )
        self._mono_asymmetry_mode_button = CompactModeButton(
            asymmetry_modes,
            self.geometry_model.monochromator_asymmetry_mode,
            mono_form_host,
        )
        self._mono_asymmetry_mode_button.modeChanged.connect(self._on_asymmetry_mode_changed)
        self._mono_asymmetry_spin = QDoubleSpinBox(mono_form_host)
        self._mono_asymmetry_spin.setObjectName("instrumentParameter_monochromator_asymmetry")
        self._mono_asymmetry_spin.setKeyboardTracking(False)
        self._mono_asymmetry_spin.setAccelerated(True)
        self._mono_asymmetry_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self._mono_asymmetry_spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._mono_asymmetry_spin.setFixedWidth(112)
        self._mono_asymmetry_spin.valueChanged.connect(self._on_asymmetry_editor_changed)
        mono_form.addRow(self._mono_asymmetry_mode_button, self._mono_asymmetry_spin)
        self._sync_asymmetry_editor(self.geometry_model)

        mono_specs = (
            ("monochromator_roll_deg", "roll · азимут дисперсии Kα", -180.0, 180.0, 0.5, 2, "°",
             "Правосторонний поворот всего узла Si и условного источника вокруг линии выхода Kα₁ "
             "(LAB +X, через точку отражения Kα₁). При +90° дисперсия Kα₂ направлена по +Y, "
             "а поперечное сечение пучка ориентируется относительно LAB; для вертикальных длинных "
             "сторон на детекторе дополнительно учитываются азимут профиля и γD. Луч Kα₁ остаётся неизменным."),
            ("monochromator_source_distance_mm", "Источник → точка отражения Si", 10.0, 10000.0, 5.0, 1, " мм",
             "Расстояние от центра физического фокального пятна источника до расчётной точки отражения Kα₁ на Si. "
             "Это монтажный размер установки, а не характеристика трубки."),
            ("monochromator_to_sample_mm", "Si → плоскость образца X=0", 10.0, 5000.0, 5.0, 1, " мм",
             "Расстояние вдоль выходящего луча Kα₁ от точки отражения до плоскости X=0, "
             "на которой задана существующая линия падающего пучка."),
            ("monochromator_crystal_length_mm", "Длина пластины", 2.0, 500.0, 1.0, 1, " мм",
             "Схематический размер пластины вдоль её поверхности; должен вмещать обе точки отражения."),
            ("monochromator_crystal_thickness_mm", "Толщина пластины", 0.2, 100.0, 0.2, 1, " мм",
             "Схематическая толщина пластины, не используемая в расчёте дифракционного условия."),
            ("monochromator_crystal_width_mm", "Ширина пластины", 1.0, 500.0, 1.0, 1, " мм",
             "Схематический размер пластины поперёк плоскости дисперсии X–Z."),
        )
        for key, label, low, high, step, decimals, suffix, tooltip in mono_specs:
            spin = QDoubleSpinBox(mono_form_host)
            spin.setRange(float(low), float(high))
            spin.setDecimals(int(decimals))
            spin.setSingleStep(float(step))
            spin.setKeyboardTracking(False)
            spin.setAccelerated(True)
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            spin.setFixedWidth(112)
            spin.setSuffix(suffix)
            spin.setValue(float(getattr(self.geometry_model, key)))
            if key == "monochromator_to_sample_mm":
                spin.setReadOnly(True)
                spin.setToolTip(
                    "Вычисляемая размерная цепь: начало коллиматора + его длина + расстояние "
                    "от выходного отверстия до оси ω. Изменяйте эти параметры в настройках коллиматора."
                )
            else:
                spin.setToolTip(tooltip)
            spin.setObjectName(f"instrumentParameter_{key}")
            spin.valueChanged.connect(
                lambda value, parameter=key: self._on_monochromator_parameter_changed(parameter, float(value))
            )
            self._controls[key] = spin
            label_widget = QLabel(label, mono_form_host)
            label_widget.setToolTip(tooltip)
            mono_form.addRow(label_widget, spin)

        mono_layout.addWidget(mono_form_host)
        self._attach_section_info(
            monochromator,
            "Модель асимметричного Si-монохроматора",
            "d(Si,hkl) и θB рассчитываются через xraylib (с явно выбранной метрикой ячейки); "
            "лучевые направления и пересечения строятся векторной геометрией. Параметры трубки "
            "и проекция её фокуса вынесены в отдельную секцию «Рентгеновская трубка». "
            "Обе линии испускаются из конечного фокального пятна, а кристалл Брэгга выбирает "
            "соответствующие центральные лучи. Поворот вокруг Kα₁ согласованно перемещает "
            "источник и пластину, не меняя выход Kα₁. Проекция фокуса даёт только верхнюю геометрическую "
            "оценку входного конуса: она не подставляется автоматически как расходимость после Si, "
            "поскольку её ограничивает углово-спектральная acceptance/кривая качания кристалла. "
            "Динамическая отражательная способность, Darwin-ширина, поглощение и поляризация "
            "здесь не рассчитываются.",
        )
        monochromator.content_layout.addLayout(mono_layout)
        layout.addWidget(monochromator)

        beam_section = CollapsibleSection(
            "КОНЕЧНЫЙ ПУЧОК · ПРЯМОУГОЛЬНАЯ ОГИБАЮЩАЯ", expanded=True, parent=body
        )
        self._sections["beam_envelope"] = beam_section
        beam_section.expandedChanged.connect(self._schedule_ui_preferences_save)
        beam_layout = QVBoxLayout()
        beam_layout.setContentsMargins(2, 2, 2, 2)
        beam_layout.setSpacing(4)
        self._beam_enabled_checkbox = QCheckBox(
            "Показывать конечную огибающую пучков Kα₁/Kα₂", beam_section.body
        )
        self._beam_enabled_checkbox.setObjectName("instrumentBeamEnvelopeEnabled")
        self._beam_enabled_checkbox.setChecked(self.geometry_model.beam_envelope_enabled)
        self._beam_enabled_checkbox.setToolTip(
            "Включает конечный прямоугольный пучок, сформированный из заданного поперечного "
            "сечения и углового диапазона. Не меняет центральные лучи и не подгоняет геометрию "
            "по измеренному смещению на детекторе."
        )
        self._beam_enabled_checkbox.toggled.connect(
            lambda value: self._apply_parameter_change("beam_envelope_enabled", bool(value))
        )
        beam_layout.addWidget(self._beam_enabled_checkbox)

        beam_form_host = QWidget(beam_section.body)
        beam_form = QFormLayout(beam_form_host)
        beam_form.setContentsMargins(2, 1, 2, 1)
        beam_form.setHorizontalSpacing(7)
        beam_form.setVerticalSpacing(4)
        beam_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        beam_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._beam_profile_reference_combo = QComboBox(beam_form_host)
        self._beam_profile_reference_combo.setObjectName("instrumentBeamProfileReference")
        self._beam_profile_reference_combo.addItem("До Si · входное сечение", "before_si")
        self._beam_profile_reference_combo.addItem("На плоскости образца · после Si", "sample_plane")
        self._beam_profile_reference_combo.setCurrentIndex(max(
            self._beam_profile_reference_combo.findData(self.geometry_model.beam_profile_reference), 0
        ))
        self._beam_profile_reference_combo.setToolTip(
            "Задаёт плоскость, в которой определены ширина и высота. Для опубликованных ~8 мм, "
            "измеренных на образце после асимметричного Si(440), выберите ‘На плоскости образца’. "
            "Будет рассчитано эквивалентное сечение сразу после Si с учётом заданной угловой "
            "огибающей до плоскости X=0."
        )
        self._beam_profile_reference_combo.currentIndexChanged.connect(
            self._on_beam_profile_reference_changed
        )
        beam_form.addRow("Где задано сечение", self._beam_profile_reference_combo)

        self._beam_divergence_reference_combo = QComboBox(beam_form_host)
        self._beam_divergence_reference_combo.setObjectName("instrumentBeamDivergenceReference")
        self._beam_divergence_reference_combo.addItem("До Si · входная угловая огибающая", "before_si")
        self._beam_divergence_reference_combo.addItem("После Si · измеренная выходная огибающая", "after_si")
        self._beam_divergence_reference_combo.setCurrentIndex(max(
            self._beam_divergence_reference_combo.findData(self.geometry_model.beam_divergence_reference), 0
        ))
        self._beam_divergence_reference_combo.setToolTip(
            "До Si: сохранённый для совместимости упрощённый перенос меридионального углового диапазона "
            "с множителем |b|; это НЕ расчёт реальной выходной расходимости и НЕ динамическая теория. "
            "После Si: вводятся непосредственно измеренные полууглы выходящего пучка без повторного "
            "масштабирования. Для экспериментальной калибровки предпочтителен режим ‘После Si’. "
            "Не выводите выходную расходимость только из размера фокуса трубки: acceptance Si "
            "задаётся кривой качания и должна быть измерена или рассчитана отдельно."
        )
        self._beam_divergence_reference_combo.currentIndexChanged.connect(
            self._on_beam_divergence_reference_changed
        )
        beam_form.addRow("Плоскость угловой огибающей", self._beam_divergence_reference_combo)

        beam_specs = (
            ("beam_input_width_mm", "Ширина до Si", 0.01, 500.0, 0.25, 3, " мм",
             "Полная ширина заданного прямоугольного сечения. Опорная плоскость выбирается выше. "
             "В режиме ‘до Si’ отражение с |b|<1 увеличивает меридиональный размер примерно в 1/|b|; "
             "в режиме ‘на плоскости образца’ это уже целевой размер после Si и свободного пробега до X=0."),
            ("beam_input_height_mm", "Высота до Si", 0.01, 500.0, 0.25, 3, " мм",
             "Полная высота заданного прямоугольного сечения. Опорная плоскость выбирается выше. "
             "В плоской асимметричной геометрии фактор |b| непосредственно масштабирует только "
             "меридиональное направление; сагиттальное не масштабируется в первом порядке."),
            ("beam_profile_azimuth_deg", "Азимут профиля", -90.0, 90.0, 0.5, 1, "°",
             "Поворот прямоугольного входного сечения вокруг центрального луча относительно "
             "меридиональной/сагиттальной осей. Это калибровочный параметр ориентации формы "
             "пучка, а не асимметрия α и не поворот центральной дисперсии roll. Определяет "
             "наклон длинных границ прямоугольника на детекторе совместно с roll и γD."),
            ("beam_meridional_half_divergence_mrad", "Полурасходимость меридиональная", 0.0, 20.0, 0.01, 3, " мрад",
             "Предельная полуширина углового диапазона. В режиме ‘до Si’ сохраняется историческое "
             "приближение |b| только для совместимости; оно не является точным расчётом распространения "
             "углового фазового объёма через динамический кристалл. Для реального пучка используйте "
             "измеренный выходной полуугол в режиме ‘после Si’."),
            ("beam_sagittal_half_divergence_mrad", "Полурасходимость сагиттальная", 0.0, 20.0, 0.01, 3, " мрад",
             "Предельная полуширина углового диапазона поперёк плоскости дифракции. Её опорная "
             "плоскость выбирается выше; фактор |b| её не масштабирует в этой плоской модели."),
            ("beam_observed_detector_dx_px", "Контрольное Δu(Kα₂−Kα₁)", -256.0, 256.0, 1.0, 1, " px",
             "Измеренное расстояние между центрами прямых Kα₁/Kα₂ профилей на матрице. Используется "
             "только как контрольный остаток после включения флажка ниже; не подгоняет и не меняет лучи."),
        )
        for key, label, low, high, step, decimals, suffix, tooltip in beam_specs:
            spin = QDoubleSpinBox(beam_form_host)
            spin.setRange(float(low), float(high))
            spin.setDecimals(int(decimals))
            spin.setSingleStep(float(step))
            spin.setKeyboardTracking(False)
            spin.setAccelerated(True)
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            spin.setFixedWidth(112)
            spin.setSuffix(suffix)
            spin.setValue(float(getattr(self.geometry_model, key)))
            spin.setToolTip(tooltip)
            spin.setObjectName(f"instrumentParameter_{key}")
            spin.valueChanged.connect(
                lambda value, parameter=key: self._on_parameter_changed(parameter, float(value))
            )
            self._controls[key] = spin
            label_widget = QLabel(label, beam_form_host)
            label_widget.setToolTip(tooltip)
            if key in {"beam_input_width_mm", "beam_input_height_mm"}:
                self._beam_profile_dimension_labels[key] = label_widget
            beam_form.addRow(label_widget, spin)

        self._beam_observed_dx_checkbox = QCheckBox(
            "Сравнивать расчётное Δu с измеренным значением", beam_section.body
        )
        self._beam_observed_dx_checkbox.setObjectName("instrumentBeamObservedDeltaEnabled")
        self._beam_observed_dx_checkbox.setChecked(
            bool(self.geometry_model.beam_observed_detector_dx_enabled)
        )
        self._beam_observed_dx_checkbox.setToolTip(
            "Включает только показ разности ‘расчёт − измерено’. Δu рассчитывается из центральных "
            "геометрических лучей Kα₁/Kα₂; измерение не используется для подгонки лучей, roll, "
            "расходимости или расстояний. По умолчанию отключено, пока измерение не откалибровано."
        )
        self._beam_observed_dx_checkbox.toggled.connect(
            lambda value: self._apply_parameter_change("beam_observed_detector_dx_enabled", bool(value))
        )
        beam_layout.addWidget(self._beam_observed_dx_checkbox)
        beam_layout.addWidget(beam_form_host)
        self._update_beam_field_labels(self.geometry_model.beam_profile_reference)
        self._attach_section_info(
            beam_section,
            "Конечная огибающая пучка",
            "Огибающая строится как конечный фазовый объём: прямоугольное поперечное сечение "
            "× ограниченный диапазон направлений. Опорная плоскость сечения и угловой огибающей "
            "задаются явно. Показаны сечения в плоскости образца и, "
            "при включённом детекторе, на его активной плоскости; фактическое пересечение "
            "пучка с образцом выделяется отдельно. Это геометрическая модель, не расчёт "
            "отражательной способности, кривой Дарвина, поглощения или интенсивности.",
        )
        beam_section.content_layout.addLayout(beam_layout)
        layout.addWidget(beam_section)

        detector = CollapsibleSection("ДЕТЕКТОР AdvaPIX TPX3 · НЕЗАВИСИМЫЙ УЗЕЛ", expanded=False, parent=body)
        self._sections["detector"] = detector
        detector.expandedChanged.connect(self._schedule_ui_preferences_save)
        detector_layout = QVBoxLayout()
        detector_layout.setContentsMargins(2, 2, 2, 2)
        detector_layout.setSpacing(4)

        self._detector_enabled_checkbox = QCheckBox(
            "Показывать детектор, нижнюю шкалу и Г-образный держатель", detector.body
        )
        self._detector_enabled_checkbox.setObjectName("instrumentDetectorEnabled")
        self._detector_enabled_checkbox.setChecked(self.geometry_model.detector_enabled)
        self._detector_enabled_checkbox.setToolTip(
            "Включает отдельную механическую сборку AdvaPIX. Нижняя шкала соосна оси ω "
            "и имеет тот же радиус, что корпус ступени ω. Детектор и Г-образный держатель "
            "имеют собственный угол γD и не вращаются вместе с приёмным кольцом/образцом. "
            "При выключении старая схема не изменяется."
        )
        self._detector_enabled_checkbox.toggled.connect(
            lambda value: self._apply_parameter_change("detector_enabled", bool(value))
        )
        detector_layout.addWidget(self._detector_enabled_checkbox)

        detector_auto_button = QPushButton(
            "Совместить центр матрицы с центральным пучком", detector.body
        )
        detector_auto_button.setObjectName("instrumentDetectorAutoAlign")
        detector_auto_button.setToolTip(
            "Одноразовая команда геометрического наведения: рассчитывает независимый угол γD "
            "и вертикальную поправку так, чтобы центр активной матрицы попал на центральную "
            "линию LAB-пучка +X. Не выполняет поиск максимума интенсивности."
        )
        # This is an action, never a persistent toggle. Prevent QPushButton's
        # default/focus styling from making it look latched after a click.
        detector_auto_button.setCheckable(False)
        detector_auto_button.setAutoDefault(False)
        detector_auto_button.setDefault(False)
        detector_auto_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        detector_auto_button.clicked.connect(self._auto_align_detector)
        detector_layout.addWidget(detector_auto_button)

        detector_form_host = QWidget(detector.body)
        detector_form = QFormLayout(detector_form_host)
        detector_form.setContentsMargins(2, 1, 2, 1)
        detector_form.setHorizontalSpacing(7)
        detector_form.setVerticalSpacing(4)
        detector_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        detector_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        # Expose only true setup/mechanical adjustments. The TPX3 enclosure,
        # pixel pitch, matrix size, sensor construction, shoe and bracket
        # cross-sections are fixed by the selected legacy hardware model and
        # remain internal geometry constants/defaults rather than user knobs.
        detector_specs = (
            ("detector_angle_deg", "γD · независимый поворот", -180.0, 180.0, 0.1, 2, "°",
             "Собственный азимут детекторной ступени вокруг общей LAB-оси aω. Не связан с ω или ψ."),
            ("detector_distance_mm", "Радиальное плечо · ось aω—центр матрицы", 50.0, 600.0, 1.0, 1, " мм",
             "Радиальное расстояние от оси aω до центра активной матрицы. Номинальная установка AdvaPIX — около 200 мм от образца; при нулевых эксцентриситетах эти величины совпадают."),
            ("detector_vertical_offset_mm", "Вертикальное плечо · ΔZ центра матрицы", -100.0, 100.0, 0.5, 1, " мм",
             "Высотная настройка центра активной матрицы относительно центрального пучка. Меняет высоту вертикального участка Г-образной опоры. Ноль — центр матрицы на высоте пучка."),
        )
        for key, label, low, high, step, decimals, suffix, tooltip in detector_specs:
            spin = QDoubleSpinBox(detector_form_host)
            spin.setRange(float(low), float(high))
            spin.setDecimals(int(decimals))
            spin.setSingleStep(float(step))
            spin.setKeyboardTracking(False)
            spin.setAccelerated(True)
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            spin.setFixedWidth(112)
            spin.setSuffix(suffix)
            spin.setValue(float(getattr(self.geometry_model, key)))
            spin.setToolTip(tooltip)
            spin.setObjectName(f"instrumentParameter_{key}")
            spin.valueChanged.connect(
                lambda value, parameter=key: self._apply_parameter_change(parameter, float(value))
            )
            self._controls[key] = spin
            label_widget = QLabel(label, detector_form_host)
            label_widget.setToolTip(tooltip)
            detector_form.addRow(label_widget, spin)

        detector_layout.addWidget(detector_form_host)
        self._attach_section_info(
            detector,
            "Механика детектора AdvaPIX TPX3",
            "Выбрана старая механическая ревизия AdvaPIX TPX3: корпус 125×79×30.5 мм. "
            "Фиксированные параметры матрицы: 256×256 пикселей, шаг 55 мкм, активная область "
            "14.08×14.08 мм; конструктивные размеры корпуса и держателя не вынесены в панель. "
            "Слева регулируется только положение узла: независимый угол γD, радиальное плечо "
            "и высота центра матрицы ΔZ. Конструктивные параметры нижней шкалы и заглубления "
            "матрицы перенесены в Настройки → Конструкция детектора. Кнопка совмещения "
            "является одноразовой командой и не имеет переключаемого состояния.",
        )
        detector.content_layout.addLayout(detector_layout)
        layout.addWidget(detector)

        actions = CollapsibleSection("ФАЙЛЫ И ДЕЙСТВИЯ", expanded=True, parent=body)
        self._sections["actions"] = actions
        actions.expandedChanged.connect(self._schedule_ui_preferences_save)
        actions_grid = QVBoxLayout()
        actions_grid.setContentsMargins(2, 2, 2, 2)
        actions_grid.setSpacing(4)
        row1 = QHBoxLayout()
        self.open_button = QPushButton("Открыть JSON", actions.body)
        self.save_button = QPushButton("Сохранить", actions.body)
        row1.addWidget(self.open_button)
        row1.addWidget(self.save_button)
        row2 = QHBoxLayout()
        self.save_as_button = QPushButton("Сохранить как…", actions.body)
        self.export_button = QPushButton("Экспорт 4 видов…", actions.body)
        row2.addWidget(self.save_as_button)
        row2.addWidget(self.export_button)
        actions_grid.addLayout(row1)
        actions_grid.addLayout(row2)
        self.reset_button = QPushButton("Вернуть номинальные параметры", actions.body)
        actions_grid.addWidget(self.reset_button)
        actions.content_layout.addLayout(actions_grid)
        layout.addWidget(actions)

        diffraction_result = CollapsibleSection(
            "РЕФЛЕКС · РЕКОМЕНДАЦИИ МОТОРОВ", expanded=True, parent=body
        )
        self._sections["diffraction_result"] = diffraction_result
        diffraction_result.expandedChanged.connect(self._schedule_ui_preferences_save)
        self._diffraction_result_edit = QPlainTextEdit(diffraction_result.body)
        self._diffraction_result_edit.setObjectName("instrumentDiffractionResult")
        self._diffraction_result_edit.setReadOnly(True)
        self._diffraction_result_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._diffraction_result_edit.setFixedHeight(154)
        self._diffraction_result_edit.setPlaceholderText(
            "После расчёта здесь появятся целевые ω, ψ и s⊥, невязка ориентации, "
            "проверка стороны отражения и замечания по достижимости."
        )
        diffraction_result.content_layout.addWidget(self._diffraction_result_edit)
        self._build_recommendation_actions(diffraction_result.body)
        layout.addWidget(diffraction_result)

        self.diagnostics_label = QLabel("", body)
        self.diagnostics_label.setObjectName("instrumentKinematicsDiagnostics")
        self.diagnostics_label.setWordWrap(True)
        self.diagnostics_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.diagnostics_label)
        note = QLabel(
            "Примечание: размеры, не измеренные на сборочном чертеже, являются настраиваемыми "
            "предположениями модели. Сохранение компоновки окон не изменяет геометрию.", body
        )
        note.setWordWrap(True)
        note.setObjectName("instrumentKinematicsNote")
        layout.addWidget(note)
        layout.addStretch(1)

        self.open_button.clicked.connect(self.open_config)
        self.save_button.clicked.connect(lambda: self.save_config(save_as=False))
        self.save_as_button.clicked.connect(lambda: self.save_config(save_as=True))
        self.export_button.clicked.connect(self.export_views)
        self.reset_button.clicked.connect(self.reset_nominal)

        self.main_splitter.addWidget(scroll)
        # Sidebar is inserted first in the splitter even though the workspace
        # widget is created later; the visual order is fixed explicitly below.

    def _build_diffraction_sidebar(self, layout: QVBoxLayout, parent: QWidget) -> None:
        """Build compact crystal/reflection and plate-cut input sections."""
        crystal = CollapsibleSection("КРИСТАЛЛ И ОТРАЖЕНИЕ", expanded=True, parent=parent)
        self._sections["diffraction_crystal"] = crystal
        crystal.expandedChanged.connect(self._schedule_ui_preferences_save)
        form_host = QWidget(crystal.body)
        form = QFormLayout(form_host)
        form.setContentsMargins(2, 1, 2, 1)
        form.setHorizontalSpacing(7)
        form.setVerticalSpacing(4)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._diffraction_mode_combo = QComboBox(form_host)
        self._diffraction_mode_combo.setObjectName("instrumentDiffractionGeometryMode")
        self._diffraction_mode_combo.addItem("Лауэ · прохождение через пластину", "laue_transmission")
        self._diffraction_mode_combo.addItem("Брэгг · отражение от входной стороны", "bragg_reflection")
        mode_index = self._diffraction_mode_combo.findData(
            self.geometry_model.diffraction_geometry_mode
        )
        self._diffraction_mode_combo.setCurrentIndex(max(mode_index, 0))
        self._diffraction_mode_combo.setToolTip(
            "Лауэ: падающий и дифрагированный лучи проходят через противоположные стороны "
            "пластины. Брэгг: выход через ту же сторону, с которой вошёл луч. Это меняет "
            "проверку физического пути, но не закон Брэгга и не моторные оси."
        )
        self._diffraction_mode_combo.currentIndexChanged.connect(
            lambda _index: self._apply_parameter_change(
                "diffraction_geometry_mode", self._diffraction_mode_combo.currentData()
            )
        )
        form.addRow("Геометрия эксперимента", self._diffraction_mode_combo)

        self._diffraction_material_combo = QComboBox(form_host)
        self._diffraction_material_combo.setObjectName("instrumentDiffractionMaterial")
        self._diffraction_material_combo.setMinimumWidth(185)
        model_entries = list(available_crystal_models())
        for model_id, display_name in model_entries:
            self._diffraction_material_combo.addItem(display_name, model_id)
        known_ids = {model_id for model_id, _ in model_entries}
        if self.geometry_model.diffraction_material_id not in known_ids:
            self._diffraction_material_combo.addItem(
                f"{self.geometry_model.diffraction_material_id} · сохранённая метка",
                self.geometry_model.diffraction_material_id,
            )
        selected = self._diffraction_material_combo.findData(
            self.geometry_model.diffraction_material_id
        )
        self._diffraction_material_combo.setCurrentIndex(max(selected, 0))
        self._diffraction_material_combo.setToolTip(
            "Выбор модели задаёт начальные параметры ячейки. Шесть метрик ниже остаются "
            "редактируемыми и именно они используются в расчёте."
        )
        self._diffraction_material_combo.currentIndexChanged.connect(
            self._on_diffraction_material_changed
        )
        form.addRow("Материал / модель", self._diffraction_material_combo)

        def add_scalar(key: str, label: str, low: float, high: float,
                       step: float, decimals: int, suffix: str, tooltip: str) -> None:
            spin = QDoubleSpinBox(form_host)
            spin.setRange(float(low), float(high))
            spin.setDecimals(int(decimals))
            spin.setSingleStep(float(step))
            spin.setKeyboardTracking(False)
            spin.setAccelerated(True)
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            spin.setFixedWidth(92)
            spin.setSuffix(suffix)
            spin.setValue(float(getattr(self.geometry_model, key)))
            spin.setToolTip(tooltip)
            spin.setObjectName(f"instrumentParameter_{key}")
            spin.valueChanged.connect(
                lambda value, parameter=key: self._on_parameter_changed(parameter, value)
            )
            self._diffraction_controls[key] = spin
            form.addRow(label, spin)

        def add_scalar_triplet(keys, labels, suffix, low, high, step, decimals, tooltips):
            host = QWidget(form_host)
            row = QHBoxLayout(host)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(3)
            for key, short_label, tooltip in zip(keys, labels, tooltips):
                slot = QWidget(host)
                slot_layout = QHBoxLayout(slot)
                slot_layout.setContentsMargins(0, 0, 0, 0)
                slot_layout.setSpacing(2)
                tag = QLabel(short_label, slot)
                tag.setToolTip(tooltip)
                spin = QDoubleSpinBox(slot)
                spin.setRange(float(low), float(high))
                spin.setDecimals(int(decimals))
                spin.setSingleStep(float(step))
                spin.setKeyboardTracking(False)
                spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
                spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                spin.setFixedWidth(82)
                spin.setSuffix(suffix)
                spin.setValue(float(getattr(self.geometry_model, key)))
                spin.setToolTip(tooltip)
                spin.setObjectName(f"instrumentParameter_{key}")
                spin.valueChanged.connect(
                    lambda value, parameter=key: self._on_parameter_changed(parameter, value)
                )
                self._diffraction_controls[key] = spin
                slot_layout.addWidget(tag)
                slot_layout.addWidget(spin, 1)
                row.addWidget(slot, 1)
            form.addRow("", host)

        def add_index_triplet(keys, labels, tooltip):
            host = QWidget(form_host)
            row = QHBoxLayout(host)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(7)
            for key, short_label in zip(keys, labels):
                slot = QWidget(host)
                slot_layout = QHBoxLayout(slot)
                slot_layout.setContentsMargins(0, 0, 0, 0)
                slot_layout.setSpacing(2)
                tag = QLabel(short_label, slot)
                spin = QSpinBox(slot)
                spin.setRange(-30, 30)
                # Commit a complete multi-digit index on Enter/focus loss rather
                # than emitting partially typed values (e.g. -1 before -10).
                spin.setKeyboardTracking(False)
                spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
                spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                spin.setFixedWidth(42)
                spin.setValue(int(getattr(self.geometry_model, key)))
                spin.setToolTip(tooltip)
                spin.setObjectName(f"instrumentParameter_{key}")
                spin.valueChanged.connect(
                    lambda value, parameter=key: self._on_parameter_changed(parameter, int(value))
                )
                self._diffraction_controls[key] = spin
                slot_layout.addWidget(tag)
                slot_layout.addWidget(spin)
                row.addWidget(slot)
            row.addStretch(1)
            row.setSpacing(5)
            form.addRow("", host)

        add_scalar_triplet(
            ("diffraction_a_A", "diffraction_b_A", "diffraction_c_A"),
            ("a", "b", "c"), " Å", 0.001, 10000.0, 0.01, 5,
            ("Параметр прямой ячейки a в Å.", "Параметр прямой ячейки b в Å.",
             "Параметр прямой ячейки c в Å."),
        )
        add_scalar_triplet(
            ("diffraction_alpha_deg", "diffraction_beta_deg", "diffraction_gamma_deg"),
            ("α", "β", "γ"), "°", 0.1, 179.9, 0.1, 2,
            ("Угол между осями b и c.", "Угол между осями a и c.",
             "Угол между осями a и b."),
        )
        add_index_triplet(
            ("diffraction_h", "diffraction_k", "diffraction_l"),
            ("h", "k", "l"), "Три целых индекса отражающего вектора G=(hkl). (000) не допускается.",
        )
        add_scalar(
            "diffraction_wavelength_A", "Длина волны λ", 0.001, 100.0,
            0.0001, 6, " Å",
            "Длина волны для расчёта Брэгга. Вводится независимо от настроек монохроматора; "
            "для Kα₁/Kα₂ нужны отдельные расчёты с соответствующими λ.",
        )
        add_scalar(
            "diffraction_azimuth_deg", "Азимут рассеяния η", -180.0, 180.0,
            0.1, 2, "°",
            "Азимут выходного луча в поперечной плоскости YZ: η=0° направляет поперечную "
            "составляющую kf вдоль +Y, η=+90° — вдоль +Z.",
        )
        crystal.content_layout.addWidget(form_host)
        self._attach_section_info(
            crystal,
            "Кристаллографические параметры и отражение",
            "G=(hkl) — выбранный вектор обратной решётки; 2θ рассчитывается из закона Брэгга. "
            "Метрики a,b,c,α,β,γ из этой панели используются напрямую. Для метрической модели "
            "(например, α-кварца без атомной базы) расчёт не проверяет систематические погасания "
            "и интенсивность рефлекса.",
        )
        layout.addWidget(crystal)

        plate = CollapsibleSection("ПЛАСТИНА / СРЕЗ", expanded=True, parent=parent)
        self._sections["diffraction_plate"] = plate
        plate.expandedChanged.connect(self._schedule_ui_preferences_save)
        plate_form_host = QWidget(plate.body)
        plate_form = QFormLayout(plate_form_host)
        plate_form.setContentsMargins(2, 1, 2, 1)
        plate_form.setHorizontalSpacing(7)
        plate_form.setVerticalSpacing(4)
        plate_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        plate_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        def add_plate_indices(keys, labels, label, tooltip):
            host = QWidget(plate_form_host)
            row = QHBoxLayout(host)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(7)
            for key, short_label in zip(keys, labels):
                slot = QWidget(host)
                slot_layout = QHBoxLayout(slot)
                slot_layout.setContentsMargins(0, 0, 0, 0)
                slot_layout.setSpacing(2)
                tag = QLabel(short_label, slot)
                spin = QSpinBox(slot)
                spin.setRange(-30, 30)
                # Commit a complete multi-digit index on Enter/focus loss rather
                # than emitting partially typed values (e.g. -1 before -10).
                spin.setKeyboardTracking(False)
                spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
                spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                spin.setFixedWidth(42)
                spin.setValue(int(getattr(self.geometry_model, key)))
                spin.setToolTip(tooltip)
                spin.setObjectName(f"instrumentParameter_{key}")
                spin.valueChanged.connect(
                    lambda value, parameter=key: self._on_parameter_changed(parameter, int(value))
                )
                self._diffraction_controls[key] = spin
                slot_layout.addWidget(tag)
                slot_layout.addWidget(spin)
                row.addWidget(slot)
            row.addStretch(1)
            plate_form.addRow(label, host)

        add_plate_indices(
            ("diffraction_surface_h", "diffraction_surface_k", "diffraction_surface_l"),
            ("h", "k", "l"), "Нормаль среза (hkl)s",
            "Индексы плоскости реального среза/поверхности пластины.",
        )
        add_plate_indices(
            ("diffraction_uvw_u", "diffraction_uvw_v", "diffraction_uvw_w"),
            ("u", "v", "w"), "Направление в срезе [uvw]",
            "Целочисленное направление в плоскости среза: h·u+k·v+l·w=0.",
        )

        def add_plate_scalar(key, label, low, high, step, decimals, tooltip):
            spin = QDoubleSpinBox(plate_form_host)
            spin.setRange(float(low), float(high))
            spin.setDecimals(int(decimals))
            spin.setSingleStep(float(step))
            spin.setKeyboardTracking(False)
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            spin.setFixedWidth(92)
            spin.setSuffix("°")
            spin.setValue(float(getattr(self.geometry_model, key)))
            spin.setToolTip(tooltip)
            spin.setObjectName(f"instrumentParameter_{key}")
            spin.valueChanged.connect(
                lambda value, parameter=key: self._on_parameter_changed(parameter, value)
            )
            self._diffraction_controls[key] = spin
            plate_form.addRow(label, spin)

        add_plate_scalar(
            "diffraction_in_plane_rotation_deg", "Поворот в плоскости φs", -180.0, 180.0,
            0.1, 2, "Правосторонний поворот направления [uvw] вокруг номинальной нормали среза.",
        )
        add_plate_scalar(
            "diffraction_miscut_angle_deg", "Угол miscut αm", 0.0, 89.9,
            0.05, 2, "Отклонение фактической нормали пластины от номинальной нормали (hkl)s.",
        )
        add_plate_scalar(
            "diffraction_miscut_azimuth_deg", "Азимут miscut ψm", -180.0, 180.0,
            0.1, 2, "Азимут направления наклона miscut в повернутом базисе пластины.",
        )
        plate.content_layout.addWidget(plate_form_host)
        self._attach_section_info(
            plate,
            "Пластина, срез и кристаллографический базис",
            "Размеры пластины задаются в блоке «Образец»: Xₛ = толщина, Yₛ = ширина, Zₛ = высота. "
            "[uvw] должно лежать в (hkl)s: h·u+k·v+l·w=0. Конечная толщина уже задана "
            "размером Xₛ и присутствует в геометрии образца. В rocking-симуляторе "
            "finite_thickness_enabled включает объёмное взвешивание интенсивности, а не задаёт "
            "толщину тела; здесь интенсивность и её объёмный интеграл не рассчитываются. "
            "Поворот mount_roll_about_G намеренно не перенесён: в механике нет соответствующей "
            "оси/держателя, а основание должно сохранять полный контакт со столиком.",
        )
        self._diffraction_calculate_button = QPushButton(
            "Рассчитать ориентацию и показать плоскости", plate.body
        )
        self._diffraction_calculate_button.setObjectName("instrumentCalculateDiffractionButton")
        self._diffraction_calculate_button.setToolTip(
            "Рассчитать Брэгговский вектор, подобрать только реальные оси ψ и ω, затем независимо "
            "оценить поперечный ход s⊥ существующим геометрическим автоцентрированием, "
            "рассчитать целевую азимутальную/вертикальную установку детектора и огибающую "
            "дифрагированного пучка. Ничего автоматически не перемещается. Плоскости на графиках показываются для текущих "
            "моторных углов; после ручного ввода рекомендуемых значений они обновятся.",
        )
        self._diffraction_calculate_button.clicked.connect(self._calculate_diffraction)
        plate.content_layout.addWidget(self._diffraction_calculate_button)
        layout.addWidget(plate)

    def _build_shortcuts(self) -> None:
        actions = [
            ("Сохранить параметры", QKeySequence.StandardKey.Save,
             lambda: self.save_config(save_as=False)),
            ("Сохранить параметры как", QKeySequence("Ctrl+Shift+S"),
             lambda: self.save_config(save_as=True)),
            ("Открыть конфигурацию", QKeySequence.StandardKey.Open, self.open_config),
            ("Вернуть номинальные параметры", QKeySequence("Ctrl+0"), self.reset_nominal),
            ("Показать/скрыть панель параметров", QKeySequence("Ctrl+Alt+P"),
             self._toggle_sidebar),
        ]
        self._shortcuts = []
        for text, shortcut, callback in actions:
            action = QAction(text, self)
            action.setShortcut(shortcut)
            action.triggered.connect(lambda _checked=False, slot=callback: slot())
            self.addAction(action)
            self._shortcuts.append(action)

    # --------------------------------------------------------------- parameters
    def _on_parameter_changed(self, key: str, value: float | int | bool) -> None:
        # QDoubleSpinBox emits float, while QSpinBox emits int. Preserve that
        # distinction: the geometry model validates crystallographic indices
        # as strict integers and must never receive them as 1.0, 2.0, etc.
        self._apply_parameter_change(key, value)

    def _attach_section_info(self, section: CollapsibleSection, title: str, text: str) -> None:
        """Install the shared 20px Info affordance without consuming body space."""
        colors = theme_colors(self._theme)
        icon = svg_icon(
            ICON_DIR / "info_circle_icon.svg",
            widget=section,
            size=13,
            color=colors["muted"],
        )
        section.set_info(title, text, icon=icon)
        self._section_info_sections.append(section)

    def _sync_asymmetry_editor(self, geometry: InstrumentGeometry) -> None:
        """Show α or b₁ while retaining α as the serialized canonical variable."""
        spin = self._mono_asymmetry_spin
        mode_button = self._mono_asymmetry_mode_button
        if spin is None:
            return
        mode = str(geometry.monochromator_asymmetry_mode)
        if mode_button is not None and mode_button.mode != mode:
            mode_button.set_mode(mode, emit=False)
        spin.blockSignals(True)
        try:
            if mode == "alpha":
                spin.setDecimals(6)
                spin.setRange(-89.0, 89.0)
                spin.setSingleStep(0.01)
                spin.setSuffix("°")
                spin.setValue(float(geometry.monochromator_asymmetry_deg))
                spin.setEnabled(True)
                spin.setToolTip(
                    "Знаковый угол α между поверхностью среза и плоскостями Si(hkl). "
                    "Должно выполняться |α| < θB(Kα₁). Эквивалентный b₁ рассчитывается автоматически."
                )
            elif mode == "b":
                theta1_deg, _theta2_deg = silicon_bragg_angles_deg(
                    geometry.monochromator_hkl,
                    wavelength_source=geometry.monochromator_line_source,
                    cell_source=geometry.monochromator_cell_source,
                )
                factor = asymmetry_factor_from_angle(
                    theta1_deg, float(geometry.monochromator_asymmetry_deg)
                )
                spin.setDecimals(7)
                spin.setRange(0.0000001, 1000.0)
                spin.setSingleStep(0.001)
                spin.setSuffix("")
                spin.setValue(float(factor))
                spin.setEnabled(True)
                spin.setToolTip(
                    "Положительный модуль b₁ для Mo Kα₁: "
                    "b₁=sin(θB₁−α)/sin(θB₁+α). Угол α автоматически восстанавливается "
                    "из текущего θB(Kα₁); b₂ для Kα₂ не приравнивается к b₁, а вычисляется отдельно."
                )
            else:
                raise ValueError(f"Неизвестный режим асимметрии: {mode}")
        except Exception as exc:
            # Keep the application usable without xraylib when the monochromator
            # is disabled. A saved b-mode cannot be edited until Bragg data load.
            spin.setEnabled(False)
            spin.setToolTip(f"Невозможно вычислить текущий b₁: {exc}")
            if mode_button is not None:
                mode_button.setToolTip(f"Режим b₁ недоступен: {exc}")
        finally:
            spin.blockSignals(False)

    def _on_asymmetry_mode_changed(self, mode: str) -> None:
        if self._updating_controls:
            return
        if mode == "b":
            try:
                theta1_deg, _ = silicon_bragg_angles_deg(
                    self.geometry_model.monochromator_hkl,
                    wavelength_source=self.geometry_model.monochromator_line_source,
                    cell_source=self.geometry_model.monochromator_cell_source,
                )
                asymmetry_factor_from_angle(
                    theta1_deg, self.geometry_model.monochromator_asymmetry_deg
                )
            except Exception as exc:
                if self._mono_asymmetry_mode_button is not None:
                    self._mono_asymmetry_mode_button.set_mode(
                        self.geometry_model.monochromator_asymmetry_mode, emit=False
                    )
                self.status_label.setText("Режим b₁ недоступен")
                self.status_label.setToolTip(str(exc))
                return
        self._apply_parameter_change("monochromator_asymmetry_mode", mode)
        self._sync_asymmetry_editor(self.geometry_model)

    def _on_asymmetry_editor_changed(self, value: float) -> None:
        if self._updating_controls or self._mono_asymmetry_spin is None:
            return
        mode = self.geometry_model.monochromator_asymmetry_mode
        try:
            if mode == "alpha":
                alpha_deg = float(value)
            else:
                theta1_deg, _ = silicon_bragg_angles_deg(
                    self.geometry_model.monochromator_hkl,
                    wavelength_source=self.geometry_model.monochromator_line_source,
                    cell_source=self.geometry_model.monochromator_cell_source,
                )
                alpha_deg = asymmetry_angle_from_factor(theta1_deg, float(value))
            if not self._apply_parameter_change("monochromator_asymmetry_deg", alpha_deg):
                self._sync_asymmetry_editor(self.geometry_model)
        except Exception as exc:
            self._sync_asymmetry_editor(self.geometry_model)
            self.status_label.setText("Значение асимметрии отклонено")
            self.status_label.setToolTip(str(exc))

    def _build_recommendation_actions(self, parent: QWidget) -> None:
        """Create compact, individually applicable controls for computed targets."""
        host = QWidget(parent)
        host.setObjectName("instrumentRecommendationActions")
        row = QHBoxLayout(host)
        row.setContentsMargins(2, 0, 2, 0)
        row.setSpacing(2)
        label = QLabel("Применить:", host)
        label.setObjectName("instrumentRecommendationActionsLabel")
        row.addWidget(label, 0, Qt.AlignmentFlag.AlignVCenter)
        definitions = (
            ("psi_deg", "ψ", "Применить рекомендованный моторный угол ψ", "Применить целевой поворот вокруг оси ψ."),
            ("omega_deg", "ω", "Применить рекомендованный моторный угол ω", "Применить целевой поворот внешней ступени ω."),
            ("carrier_transverse_offset_mm", "s⊥", "Применить рекомендованный поперечный ход s⊥", "Применить рассчитанное поперечное положение носителя образца."),
            ("detector_angle_deg", "γD", "Применить рекомендованный угол детектора γD", "Применить рассчитанный независимый поворот детекторной ступени."),
            ("detector_vertical_offset_mm", "ΔZ", "Применить рекомендованную высоту матрицы ΔZ", "Применить рассчитанное вертикальное смещение центра активной матрицы."),
        )
        for key, symbol, accessible, tooltip in definitions:
            button = QToolButton(host)
            button.setObjectName(f"instrumentApplyRecommendation_{key}")
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setAutoRaise(True)
            button.setFixedHeight(23)
            button.setIconSize(QSize(12, 12))
            button.setText(symbol)
            button.setToolTip(f"{accessible}. {tooltip}")
            button.setAccessibleName(accessible)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.clicked.connect(
                lambda checked=False, parameter=key: self._apply_recommended_parameter(parameter)
            )
            button.setEnabled(False)
            self._recommendation_actions[key] = button
            row.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addStretch(1)
        self._recommendation_action_host = host
        host.setVisible(False)
        parent.layout().addWidget(host)

    def _clear_recommendation_actions(self) -> None:
        self._recommendation_values.clear()
        for button in self._recommendation_actions.values():
            button.setEnabled(False)
            button.setToolTip(button.accessibleName() + ". Рекомендация отсутствует или устарела.")
        if self._recommendation_action_host is not None:
            self._recommendation_action_host.setVisible(False)

    def _sync_recommendation_actions(self, result) -> None:
        """Publish only reachable recommendations that fit the actual editors."""
        self._clear_recommendation_actions()
        values: dict[str, float] = {}

        def add_if_editable(key: str, candidate_value) -> None:
            """Expose only finite targets that the actual editor can represent."""
            control = self._controls.get(key)
            if control is None or candidate_value is None:
                return
            try:
                value = float(candidate_value)
            except (TypeError, ValueError, OverflowError):
                return
            if math.isfinite(value) and control.minimum() <= value <= control.maximum():
                values[key] = value

        orientation_ok = bool(
            result.motor_solution.orientation_reachable and result.surface_path.compatible
        )
        if orientation_ok:
            add_if_editable("psi_deg", result.target_psi_deg)
            add_if_editable("omega_deg", result.target_omega_deg)
        if result.target_transverse_offset_mm is not None and result.centering.success:
            add_if_editable("carrier_transverse_offset_mm", result.target_transverse_offset_mm)

        beam = result.diffracted_beam
        if beam is not None and self.geometry_model.detector_enabled:
            target = beam.detector_target
            if (
                target.reachable
                and target.within_vertical_editor_range
                and target.detector_angle_deg is not None
                and target.detector_vertical_offset_mm is not None
            ):
                angle = float(target.detector_angle_deg)
                vertical = float(target.detector_vertical_offset_mm)
                add_if_editable("detector_angle_deg", angle)
                add_if_editable("detector_vertical_offset_mm", vertical)

        self._recommendation_values = values
        any_available = False
        for key, button in self._recommendation_actions.items():
            value = values.get(key)
            available = value is not None and key in self._controls
            button.setEnabled(bool(available))
            if available:
                control = self._controls[key]
                any_available = True
                button.setToolTip(
                    f"Применить {button.text()} = {value:+.6f}. "
                    f"Текущее поле отобразит значение с точностью {control.decimals()} знаков. "
                    "После применения новый расчёт потребуется выполнить повторно."
                )
            else:
                button.setToolTip(
                    f"{button.accessibleName()}: недостижимо, вне диапазона редактора "
                    "или недоступно для текущей конфигурации."
                )
        if self._recommendation_action_host is not None:
            self._recommendation_action_host.setVisible(any_available)

    def _apply_recommended_parameter(self, key: str) -> None:
        recommendation = self._recommendation_values.get(key)
        control = self._controls.get(key)
        if recommendation is None or control is None:
            return
        value = float(recommendation)
        if not math.isfinite(value) or value < control.minimum() or value > control.maximum():
            self.status_label.setText("Рекомендация не применена: значение вне диапазона поля")
            self.status_label.setToolTip(f"{key}={value!r} не входит в диапазон редактора")
            return
        previous_block_state = control.blockSignals(True)
        try:
            control.setValue(value)
            rounded_value = float(control.value())
        finally:
            control.blockSignals(previous_block_state)
        if not self._apply_parameter_change(key, rounded_value):
            self._sync_parameter_controls(self.geometry_model)
            return
        self.status_label.setText(f"Рекомендация {key} применена: {rounded_value:.{control.decimals()}f}")
        self.status_label.setToolTip(
            "Применено только выбранное поле. Другие моторы не изменены; "
            "расчёт рекомендаций помечен устаревшим и требует повторного запуска."
        )

    def _on_monochromator_parameter_changed(self, key: str, value) -> None:
        self._apply_parameter_change(key, value)

    def _on_diffraction_material_changed(self, _index: int) -> None:
        if self._updating_controls or self._diffraction_material_combo is None:
            return
        model_id = self._diffraction_material_combo.currentData()
        if not model_id:
            return
        try:
            model = get_crystal_model(str(model_id))
            parameters = model.unit_cell_parameters_A
            angles = model.unit_cell_angles_deg
            candidate = InstrumentGeometry(**asdict(self.geometry_model))
            candidate.diffraction_material_id = str(model_id)
            candidate.diffraction_a_A = float(parameters["a"])
            candidate.diffraction_b_A = float(parameters["b"])
            candidate.diffraction_c_A = float(parameters["c"])
            candidate.diffraction_alpha_deg = float(angles["alpha"])
            candidate.diffraction_beta_deg = float(angles["beta"])
            candidate.diffraction_gamma_deg = float(angles["gamma"])
            candidate.diffraction_enabled = False
            self._set_model(candidate)
            self.status_label.setText("Метрика ячейки загружена; проверьте параметры и пересчитайте отражение")
        except Exception as exc:
            self._sync_parameter_controls(self.geometry_model)
            self.status_label.setText("Не удалось загрузить параметры модели кристалла")
            self.status_label.setToolTip(str(exc))

    def _mark_diffraction_result_stale(self, reason: str) -> None:
        self._clear_recommendation_actions()
        if self._last_diffraction_result is None or self._diffraction_result_edit is None:
            return
        self._diffraction_result_edit.setPlainText(
            "РАСЧЁТ УСТАРЕЛ — " + str(reason) + ".\n"
            "Рекомендации ω, ψ и s⊥ ниже больше не гарантируют соответствие текущему набору параметров. "
            "Нажмите «Рассчитать ориентацию и показать плоскости» повторно."
        )

    @staticmethod
    def _format_diffraction_result(result) -> str:
        g = result.geometry
        solution = result.motor_solution
        lines = [
            f"Рефлекс ({g.hkl[0]} {g.hkl[1]} {g.hkl[2]})  |  λ={g.wavelength_A:.6f} Å",
            f"d={g.d_A:.8f} Å  ·  θB={g.theta_bragg_deg:.6f}°  ·  2θB={g.two_theta_bragg_deg:.6f}°  ·  η={g.detector_azimuth_deg:+.3f}°",
            f"Текущая ошибка направления G↔Q: {result.current_orientation_error_deg:.6f}°",
        ]
        if solution.orientation_reachable:
            lines.append(
                f"ЦЕЛЬ:  ψ={result.target_psi_deg:+.4f}° (Δψ={result.delta_psi_deg:+.4f}°); "
                f"ω={result.target_omega_deg:+.4f}° (Δω={result.delta_omega_deg:+.4f}°)."
            )
        else:
            lines.append(
                f"НЕТ ТОЧНОГО РЕШЕНИЯ: ближайшая поза ψ={result.target_psi_deg:+.4f}°, "
                f"ω={result.target_omega_deg:+.4f}°; невязка={solution.orientation_error_deg:.6f}°."
            )
        lines.append(
            f"Угловая невязка после подбора: {solution.orientation_error_deg:.6e}°; "
            f"проверка порядка осей: {result.mechanical_composition_error_deg:.3e}°."
        )
        if result.target_transverse_offset_mm is not None:
            lines.append(
                f"Поперечный ход: s⊥={result.target_transverse_offset_mm:+.3f} мм "
                f"(Δs⊥={result.delta_transverse_offset_mm:+.3f} мм от текущего)."
            )
        else:
            lines.append("Поперечный ход: допустимое центрирование не найдено; текущий s⊥ не менять автоматически.")
        mode_label = (
            "Лауэ / прохождение" if result.diffraction_mode == "laue_transmission"
            else "Брэгг / отражение"
        )
        expected_side = (
            "противоположная сторона" if result.surface_path.mode == "transmission"
            else "входная сторона"
        )
        lines.append(
            f"Режим: {mode_label}. Путь через срез: n·ki="
            f"{result.surface_path.incident_normal_cosine:+.4f}, "
            f"n·kf={result.surface_path.exit_normal_cosine:+.4f}; "
            f"{'выход через ' + expected_side + ' подтверждён' if result.surface_path.compatible else 'ожидаемый выход через ' + expected_side + ' НЕ подтверждён'}."
        )
        if result.centering.success:
            lines.append(
                f"Центрирование: {result.centering.mode}; доля пересечения пучка="
                f"{100.0*result.centering.beam_fraction:.1f}%; средняя хорда="
                f"{result.centering.mean_chord_mm:.3f} мм."
            )
        else:
            lines.append("Центрирование: " + result.centering.details)
        beam = result.diffracted_beam
        if beam is not None:
            if beam.illuminated_volume_mm3 > 0.0:
                lines.append(
                    f"Обрезанный освещённый объём образца: "
                    f"V≈{beam.illuminated_volume_mm3:.3f} мм³; "
                    f"геометрическая огибающая конечного пучка учтена."
                )
            elif len(beam.illuminated_vertices_lab_mm):
                lines.append(
                    "Обрезанный освещённый участок: центральная хорда; "
                    "конечная площадь пучка не моделировалась."
                )
            else:
                lines.append("Дифрагирующий участок: " + beam.note)
            detector_target = beam.detector_target
            if detector_target.reachable:
                delta_gamma = (
                    (float(detector_target.detector_angle_deg) - float(result.current_detector_angle_deg)
                     + 180.0) % 360.0 - 180.0
                )
                lines.append(
                    f"ДЕТЕКТОР: целевой поворот γD={detector_target.detector_angle_deg:+.4f}° "
                    f"(ΔγD={delta_gamma:+.4f}° от текущего); "
                    f"вертикальный ход центра матрицы ΔZ={detector_target.detector_vertical_offset_mm:+.3f} мм; "
                    f"расстояние вдоль луча={detector_target.ray_distance_mm:.3f} мм."
                )
                if not detector_target.within_vertical_editor_range:
                    lines.append("ВНИМАНИЕ: требуемый ΔZ выходит за диапазон редактора ±100 мм; это не исполнимая рекомендация текущего интерфейса.")
            else:
                lines.append("ДЕТЕКТОР: " + detector_target.message)
            lines.append(beam.note)
        lines.append("Плоскости на графиках относятся к текущим введённым ω/ψ, не к целевой позе.")
        lines.append("Огибающая дифрагированного пучка появится в 3D после ручной установки моторных углов в расчётное положение; при невыполнении условия Эвальда или проверки стороны выхода программа не рисует фиктивный луч.")
        lines.append("Ни один мотор и ни одно положение столика автоматически не изменены.")
        if result.note:
            lines.append("ПРЕДУПРЕЖДЕНИЕ: " + result.note)
        return "\n".join(lines)

    def _calculate_diffraction(self) -> None:
        button = self._diffraction_calculate_button
        result_edit = self._diffraction_result_edit
        if button is None or result_edit is None or not button.isEnabled():
            return
        button.setEnabled(False)
        result_edit.setPlainText("Расчёт метрики, Брэгговского вектора, моторной ориентации и поперечного центрирования…")
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            snapshot = InstrumentGeometry(**asdict(self.geometry_model))
            result = calculate_instrument_reflection(snapshot)
            candidate = InstrumentGeometry(**asdict(snapshot))
            candidate.diffraction_enabled = True
            self._calculating_diffraction = True
            try:
                self._set_model(candidate)
            finally:
                self._calculating_diffraction = False
            text = self._format_diffraction_result(result)
            if snapshot.monochromator_enabled:
                text += (
                    "\nМОНОХРОМАТОР / ОБРАЗЕЦ: прямое геометрическое разделение Kα₁/Kα₂, "
                    "показанное в диагностике конечного пучка, относится к пути после Si без "
                    "дифракции на образце. Этот расчёт ориентации решает отражение только для "
                    f"введённой длины волны λ={snapshot.diffraction_wavelength_A:.6f} Å. "
                    "Вторую линию нельзя автоматически копировать в дифрагированный пучок: "
                    "для неё отдельно проверяются условие Эвальда и спектрально-угловая "
                    "acceptance отражения; Darwin-кривая в данной модели не рассчитывается."
                )
            self._last_diffraction_result = text
            result_edit.setPlainText(text)
            self._sync_recommendation_actions(result)
            if result.motor_solution.orientation_reachable and result.surface_path.compatible:
                self.status_label.setText("Решение по геометрии рефлекса найдено; моторы не перемещались")
                self.status_label.setToolTip(result.note or "Целевые значения показаны как рекомендация.")
            else:
                self.status_label.setText("Расчёт выполнен с предупреждением; проверьте блок результата")
                self.status_label.setToolTip(result.note or result.surface_path.message)
        except Exception as exc:
            self._clear_recommendation_actions()
            self._last_diffraction_result = None
            result_edit.setPlainText(
                "РАСЧЁТ НЕ ВЫПОЛНЕН — параметры и геометрия не изменены.\n" + str(exc)
            )
            self.status_label.setText("Расчёт дифракции не выполнен; прежняя геометрия сохранена")
            self.status_label.setToolTip(str(exc))
        finally:
            button.setEnabled(True)

    def _auto_align_detector(self) -> None:
        candidate = InstrumentGeometry(**asdict(self.geometry_model))
        try:
            angle, vertical_offset = detector_alignment_for_beam(candidate)
            candidate.detector_enabled = True
            candidate.detector_angle_deg = float(angle)
            candidate.detector_vertical_offset_mm = float(vertical_offset)
            candidate.validate()
            self._set_model(candidate)
            self.status_label.setText(
                f"Матрица совмещена с центральным пучком: γD={angle:+.3f}°; ΔZ=0.000 мм"
            )
            self.status_label.setToolTip(
                "Геометрическое совмещение центра активной матрицы с LAB-линией +X. "
                "Это не измерительная юстировка по максимуму интенсивности."
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось совместить детектор с пучком", str(exc))

    def _apply_parameter_change(self, key: str, value) -> bool:
        if self._updating_controls:
            return False
        if not self._setting_auto_center:
            self._pending_auto_center_feedback = None
            if self._auto_center_feedback_label is not None:
                self._auto_center_feedback_label.clear()
                self._auto_center_feedback_label.setToolTip(
                    "Результат последнего геометрического автоцентрирования."
                )
        candidate = InstrumentGeometry(**asdict(self.geometry_model))
        setattr(candidate, key, value)
        if str(key).startswith("diffraction_"):
            # Any edit to the diffraction input invalidates the previously
            # computed overlay until the user explicitly recalculates it.
            candidate.diffraction_enabled = False
        try:
            candidate.validate()
        except (ValueError, TypeError, RuntimeError) as exc:
            self._sync_parameter_controls(self.geometry_model)
            self.status_label.setText("Параметр отклонён; прежняя геометрия сохранена")
            self.status_label.setToolTip(str(exc))
            return False

        self.geometry_model = candidate
        if key in {
            "monochromator_hkl", "monochromator_line_source", "monochromator_cell_source",
            "monochromator_asymmetry_deg", "monochromator_asymmetry_mode",
        }:
            self._sync_asymmetry_editor(candidate)
        if not self._calculating_diffraction:
            self._mark_diffraction_result_stale(f"изменён параметр {key}")
        self.status_label.setText("Обновление четырёх видов…")
        self._refresh_timer.start()
        return True

    def _auto_center_sample_under_beam(self) -> None:
        """Find and transactionally apply the best transverse-only sample position."""
        button = self._auto_center_button
        feedback = self._auto_center_feedback_label
        if button is None or feedback is None or button.isEnabled() is False:
            return
        button.setEnabled(False)
        feedback.setText("Расчёт…")
        feedback.setToolTip("Рассчитывается геометрическое пересечение фиксированного пучка с образцом.")
        # Paint the small inline status without processing queued user input or
        # allowing another geometry edit during the synchronous calculation.
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            result = auto_center_transverse_offset(
                InstrumentGeometry(**asdict(self.geometry_model))
            )
        except Exception as exc:
            feedback.setText("Ошибка расчёта")
            feedback.setToolTip(str(exc))
            self.status_label.setText("Автоцентрирование не выполнено; параметры не изменены")
            self.status_label.setToolTip(str(exc))
            button.setEnabled(True)
            return

        if not result.success or result.offset_mm is None:
            feedback.setText("Нет решения")
            feedback.setToolTip(result.details)
            self.status_label.setText("Не найдено допустимое положение образца под пучком")
            self.status_label.setToolTip(result.details)
            button.setEnabled(True)
            return

        selected = float(result.offset_mm)
        current = float(self.geometry_model.carrier_transverse_offset_mm)
        if abs(selected - current) < 0.005:
            feedback.setText("Уже центрировано")
            feedback.setToolTip(result.details)
            self.status_label.setText(result.message)
            self.status_label.setToolTip(result.details)
            button.setEnabled(True)
            return

        control = self._controls["carrier_transverse_offset_mm"]
        control.blockSignals(True)
        control.setValue(selected)
        control.blockSignals(False)
        self._setting_auto_center = True
        try:
            applied = self._apply_parameter_change("carrier_transverse_offset_mm", selected)
        finally:
            self._setting_auto_center = False
        if applied:
            self._pending_auto_center_feedback = (result.message, result.details)
            feedback.setText("Применение…")
            feedback.setToolTip(result.details)
            # Keep the command disabled until the four views commit the new
            # geometry (or roll back); this prevents overlapping requests.
        else:
            self._sync_parameter_controls(self.geometry_model)
            feedback.setText("Не применено")
            feedback.setToolTip("Найденное значение не прошло проверку геометрии; сохранено прежнее положение.")
            button.setEnabled(True)

    def _refresh_views(self) -> None:
        candidate = InstrumentGeometry(**asdict(self.geometry_model))
        try:
            self.workspace.update_geometry(candidate)
        except Exception as exc:
            # The geometry model and all four canvases behave transactionally:
            # if any renderer fails, roll controls/model back to the last fully
            # rendered configuration instead of showing values that disagree
            # with the visible plots.
            self.geometry_model = InstrumentGeometry(**asdict(self._rendered_model))
            self._sync_parameter_controls(self.geometry_model)
            self._update_diagnostics()
            if self._pending_auto_center_feedback is not None:
                self._pending_auto_center_feedback = None
                if self._auto_center_feedback_label is not None:
                    self._auto_center_feedback_label.setText("Не применено")
                    self._auto_center_feedback_label.setToolTip(
                        "Обновление сцены завершилось ошибкой; прежнее значение поперечного хода восстановлено. "
                        + str(exc)
                    )
            self.status_label.setText(f"Обновление отменено: {type(exc).__name__}")
            self.status_label.setToolTip(str(exc))
            if self._auto_center_button is not None:
                self._auto_center_button.setEnabled(True)
            return
        self._rendered_model = InstrumentGeometry(**asdict(candidate))
        self.geometry_model = candidate
        # The permitted omega-housing clearance depends on the transverse
        # carrier position as well as on the reconstructed support dimensions.
        # Refresh the editor bound only after the new geometry has rendered
        # successfully, keeping the model, controls and visible scene atomic.
        clearance_control = self._controls.get("omega_stage_top_clearance_mm")
        if clearance_control is not None:
            clearance_control.blockSignals(True)
            clearance_control.setMinimum(
                minimum_omega_stage_top_clearance_mm(self.geometry_model)
            )
            clearance_control.blockSignals(False)
        self._update_diagnostics()
        if self._pending_auto_center_feedback is not None:
            message, details = self._pending_auto_center_feedback
            self._pending_auto_center_feedback = None
            if self._auto_center_feedback_label is not None:
                self._auto_center_feedback_label.setText("Готово")
                self._auto_center_feedback_label.setToolTip(details)
            self.status_label.setText(message)
            self.status_label.setToolTip(details)
        if self._auto_center_button is not None:
            self._auto_center_button.setEnabled(True)

    def _on_beam_profile_reference_changed(self, _index: int) -> None:
        combo = self._beam_profile_reference_combo
        if combo is None or self._updating_controls:
            return
        value = str(combo.currentData())
        if self._apply_parameter_change("beam_profile_reference", value):
            self._update_beam_field_labels(value)

    def _on_beam_divergence_reference_changed(self, _index: int) -> None:
        combo = self._beam_divergence_reference_combo
        if combo is None or self._updating_controls:
            return
        self._apply_parameter_change("beam_divergence_reference", str(combo.currentData()))

    def _update_beam_field_labels(self, reference: str) -> None:
        """Keep width/height labels synchronized with their declared reference plane."""
        if not self._beam_profile_dimension_labels:
            return
        if reference == "sample_plane":
            self._beam_profile_dimension_labels["beam_input_width_mm"].setText(
                "Ширина на плоскости образца"
            )
            self._beam_profile_dimension_labels["beam_input_height_mm"].setText(
                "Высота на плоскости образца"
            )
        else:
            self._beam_profile_dimension_labels["beam_input_width_mm"].setText("Ширина до Si")
            self._beam_profile_dimension_labels["beam_input_height_mm"].setText("Высота до Si")

    def _sync_parameter_controls(self, geometry: InstrumentGeometry) -> None:
        self._updating_controls = True
        try:
            for key, control in self._controls.items():
                control.blockSignals(True)
                if key == "omega_stage_top_clearance_mm":
                    control.setMinimum(minimum_omega_stage_top_clearance_mm(geometry))
                control.setValue(float(getattr(geometry, key)))
                control.blockSignals(False)
            if self._press_columns_checkbox is not None:
                self._press_columns_checkbox.blockSignals(True)
                self._press_columns_checkbox.setChecked(bool(geometry.show_press_columns))
                self._press_columns_checkbox.blockSignals(False)
            for key, control in self._diffraction_controls.items():
                control.blockSignals(True)
                control.setValue(getattr(geometry, key))
                control.blockSignals(False)
            if self._diffraction_mode_combo is not None:
                self._diffraction_mode_combo.blockSignals(True)
                mode_index = self._diffraction_mode_combo.findData(
                    geometry.diffraction_geometry_mode
                )
                self._diffraction_mode_combo.setCurrentIndex(max(mode_index, 0))
                self._diffraction_mode_combo.blockSignals(False)
            if self._diffraction_material_combo is not None:
                self._diffraction_material_combo.blockSignals(True)
                model_index = self._diffraction_material_combo.findData(
                    geometry.diffraction_material_id
                )
                if model_index < 0:
                    self._diffraction_material_combo.addItem(
                        f"{geometry.diffraction_material_id} · сохранённая метка",
                        geometry.diffraction_material_id,
                    )
                    model_index = self._diffraction_material_combo.count() - 1
                self._diffraction_material_combo.setCurrentIndex(model_index)
                self._diffraction_material_combo.blockSignals(False)
            if hasattr(self, "_mono_enabled_checkbox"):
                self._mono_enabled_checkbox.blockSignals(True)
                self._mono_enabled_checkbox.setChecked(bool(geometry.monochromator_enabled))
                self._mono_enabled_checkbox.blockSignals(False)
            if hasattr(self, "_mono_assembly_checkbox"):
                self._mono_assembly_checkbox.blockSignals(True)
                self._mono_assembly_checkbox.setChecked(bool(geometry.monochromator_assembly_visible))
                self._mono_assembly_checkbox.blockSignals(False)
            if hasattr(self, "_mono_hkl_combo"):
                self._mono_hkl_combo.blockSignals(True)
                self._mono_hkl_combo.setCurrentText(str(geometry.monochromator_hkl))
                self._mono_hkl_combo.blockSignals(False)
            if hasattr(self, "_mono_line_source_combo"):
                self._mono_line_source_combo.blockSignals(True)
                source_index = self._mono_line_source_combo.findData(geometry.monochromator_line_source)
                self._mono_line_source_combo.setCurrentIndex(max(source_index, 0))
                self._mono_line_source_combo.blockSignals(False)
            if hasattr(self, "_mono_cell_source_combo"):
                self._mono_cell_source_combo.blockSignals(True)
                cell_index = self._mono_cell_source_combo.findData(geometry.monochromator_cell_source)
                self._mono_cell_source_combo.setCurrentIndex(max(cell_index, 0))
                self._mono_cell_source_combo.blockSignals(False)
            if self._beam_profile_reference_combo is not None:
                self._beam_profile_reference_combo.blockSignals(True)
                index = self._beam_profile_reference_combo.findData(geometry.beam_profile_reference)
                self._beam_profile_reference_combo.setCurrentIndex(max(index, 0))
                self._beam_profile_reference_combo.blockSignals(False)
            if self._beam_divergence_reference_combo is not None:
                self._beam_divergence_reference_combo.blockSignals(True)
                index = self._beam_divergence_reference_combo.findData(geometry.beam_divergence_reference)
                self._beam_divergence_reference_combo.setCurrentIndex(max(index, 0))
                self._beam_divergence_reference_combo.blockSignals(False)
            self._update_beam_field_labels(geometry.beam_profile_reference)
            if self._beam_observed_dx_checkbox is not None:
                self._beam_observed_dx_checkbox.blockSignals(True)
                self._beam_observed_dx_checkbox.setChecked(bool(geometry.beam_observed_detector_dx_enabled))
                self._beam_observed_dx_checkbox.blockSignals(False)
            if hasattr(self, "_beam_enabled_checkbox"):
                self._beam_enabled_checkbox.blockSignals(True)
                self._beam_enabled_checkbox.setChecked(bool(geometry.beam_envelope_enabled))
                self._beam_enabled_checkbox.blockSignals(False)
            if self._settings_dialog is not None:
                self._settings_dialog.set_values({
                    key: getattr(geometry, key)
                    for key in self._settings_dialog_value_keys()
                })
            if hasattr(self, "_detector_enabled_checkbox"):
                self._detector_enabled_checkbox.blockSignals(True)
                self._detector_enabled_checkbox.setChecked(bool(geometry.detector_enabled))
                self._detector_enabled_checkbox.blockSignals(False)
            self._sync_asymmetry_editor(geometry)
        finally:
            self._updating_controls = False

    def _update_diagnostics(self) -> None:
        endpoints = arm_endpoints(self.geometry_model)
        dz = float(endpoints[1, 2] - endpoints[0, 2])
        current_state = state(self.geometry_model)
        reference_pose = InstrumentGeometry(**asdict(self.geometry_model))
        reference_pose.psi_deg = 0.0
        reference_seat = state(reference_pose).sample_seat
        delta_psi = current_state.sample_seat - reference_seat
        axis_bearing_lab = math.degrees(math.atan2(
            current_state.psi_axis_direction[1], current_state.psi_axis_direction[0]
        ))
        table_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(current_state.table_normal[2])))))
        delta_psi_norm = float((delta_psi @ delta_psi) ** 0.5)
        sample_center = current_state.sample_center
        sample_base_center = current_state.sample_base_center
        sample_pose_note = (
            f"Положение образца на столике: ρ={self.geometry_model.specimen_position_radius_mm:.2f} мм, "
            f"φ={self.geometry_model.specimen_position_azimuth_deg:+.2f}°, "
            f"χ={self.geometry_model.specimen_yaw_deg:+.2f}°; "
            f"центр LAB=({sample_center[0]:+.2f}, {sample_center[1]:+.2f}, {sample_center[2]:+.2f}) мм; "
            f"контактное основание=({sample_base_center[0]:+.2f}, {sample_base_center[1]:+.2f}, "
            f"{sample_base_center[2]:+.2f}) мм.\n"
        )
        beam_point = incident_beam_point(self.geometry_model)
        eccentricity = math.hypot(
            self.geometry_model.omega_eccentricity_x_mm,
            self.geometry_model.omega_eccentricity_y_mm,
        )
        beta_omega_note = (
            "Примечание: eω=0, поэтому βψ и ω неразличимы по одному статическому положению; "
            "их разделяют по известному нулю привода.\n"
            if eccentricity < 1e-9 else
            "Эксцентриситет ω задан ненулевым; положение линии ω участвует в переносах.\n"
        )
        slide_direction = current_state.transverse_stage_axis_direction
        slide_bearing = math.degrees(math.atan2(
            float(slide_direction[1]), float(slide_direction[0])
        ))
        slide_reference = InstrumentGeometry(**asdict(self.geometry_model))
        slide_reference.carrier_transverse_offset_mm = 0.0
        slide_zero_seat = state(slide_reference).sample_seat
        slide_vector = current_state.sample_seat - slide_zero_seat
        detector_note = "Детектор: отображение выключено.\n"
        if self.geometry_model.detector_enabled:
            detector = detector_assembly_geometry(self.geometry_model)
            detector_note = (
                f"AdvaPIX TPX3: γD={self.geometry_model.detector_angle_deg:+.2f}°; "
                f"вылет от aω={self.geometry_model.detector_distance_mm:.1f} мм; "
                f"фактическое расстояние образец—центр матрицы="
                f"{math.dist(detector.active_center, sample_center):.2f} мм; "
                f"ΔZ матрицы={self.geometry_model.detector_vertical_offset_mm:+.2f} мм.\n"
            )
        monochromator_note = "Монохроматор Si: отображение выключено; действует прежний луч +X.\n"
        if self.geometry_model.monochromator_enabled:
            mono = trace_silicon_bragg_monochromator(
                beam_point=beam_point,
                hkl=self.geometry_model.monochromator_hkl,
                asymmetry_deg=self.geometry_model.monochromator_asymmetry_deg,
                roll_deg=self.geometry_model.monochromator_roll_deg,
                wavelength_source=self.geometry_model.monochromator_line_source,
                cell_source=self.geometry_model.monochromator_cell_source,
                source_to_crystal_mm=self.geometry_model.monochromator_source_distance_mm,
                crystal_to_sample_mm=self.geometry_model.monochromator_to_sample_mm,
                crystal_length_mm=self.geometry_model.monochromator_crystal_length_mm,
                crystal_thickness_mm=self.geometry_model.monochromator_crystal_thickness_mm,
                crystal_width_mm=self.geometry_model.monochromator_crystal_width_mm,
            )
            delta_y, delta_z = mono.sample_plane_separation_mm[1:3]
            focus_m, focus_s = tube_focus_geometric_half_divergences_mrad(self.geometry_model)
            alpha = math.radians(self.geometry_model.source_anode_takeoff_angle_deg)
            beta = math.radians(self.geometry_model.source_focus_beta_deg)
            source_short = INSTALLED_XRAY_TUBE.physical_focus_short_mm
            source_long = INSTALLED_XRAY_TUBE.physical_focus_long_mm
            focus_eff_long = source_long * math.sqrt(
                max(0.0, 1.0 - (math.cos(beta) * math.cos(alpha)) ** 2)
            )
            focus_eff_short = source_short * math.sqrt(
                max(0.0, 1.0 - (math.sin(beta) * math.cos(alpha)) ** 2)
            )
            spectral_source_label = (
                "Oxford Xcalibur" if mono.spectral_source == "oxford_xcalibur" else "xraylib/NIST"
            )
            monochromator_note = (
                f"Si({format_silicon_hkl(mono.hkl)}), a={mono.lattice_parameter_angstrom:.9f} Å "
                f"({mono.cell_source}), d={mono.d_spacing_angstrom:.8f} Å; "
                f"θB₁={mono.theta_kalpha1_deg:.6f}°, θB₂={mono.theta_kalpha2_deg:.6f}°; "
                f"roll={mono.roll_deg:+.2f}°; ΔY={delta_y:+.4f} мм, ΔZ={delta_z:+.4f} мм; "
                f"λ₁/λ₂={mono.wavelength_kalpha1_angstrom:.9f}/{mono.wavelength_kalpha2_angstrom:.9f} Å "
                f"({mono.spectral_source}); E₁/E₂={mono.energy_kalpha1_kev:.6f}/"
                f"{mono.energy_kalpha2_kev:.6f} keV; b₁/b₂="
                f"{mono.asymmetry_factor_magnitude:.6f}/{mono.asymmetry_factor_kalpha2_magnitude:.6f}; "
                f"M₁/M₂={1.0/mono.asymmetry_factor_magnitude:.2f}/"
                f"{1.0/mono.asymmetry_factor_kalpha2_magnitude:.2f}.\n"
                f"Трубка {INSTALLED_XRAY_TUBE.model_code} · Line focus; "
                f"фокус на аноде={INSTALLED_XRAY_TUBE.physical_focus_short_mm:.3f}×"
                f"{INSTALLED_XRAY_TUBE.physical_focus_long_mm:.3f} мм; "
                f"α={self.geometry_model.source_anode_takeoff_angle_deg:.2f}°; "
                f"проекция граней={focus_eff_short:.5f}×{focus_eff_long:.3f} мм; "
                f"β={self.geometry_model.source_focus_beta_deg:.1f}°; "
                f"γ={self.geometry_model.monochromator_focus_azimuth_deg:+.1f}°; "
                f"legacy θproj={self.geometry_model.tube_takeoff_angle_deg:.1f}° (не α); "
                f"нефильтрованный геометрический входной конус на Si: "
                f"±{focus_m:.2f}/±{focus_s:.2f} мрад (meridional/sagittal). "
                f"Это НЕ расходимость после Si: угловая acceptance кристалла отдельно не моделируется.\n"
            )
            if self.geometry_model.beam_envelope_enabled:
                envelope = build_beam_envelope(self.geometry_model, mono)
                profile_reference_label = (
                    "на плоскости образца X=0" if self.geometry_model.beam_profile_reference == "sample_plane"
                    else "до Si"
                )
                branch1, branch2 = envelope.branches
                beam_note = (
                    f"Конечная огибающая ({profile_reference_label}): "
                    f"W₁/W₂={branch1.output_width_mm:.3f}/{branch2.output_width_mm:.3f} мм; "
                    f"H₁/H₂={branch1.output_height_mm:.3f}/{branch2.output_height_mm:.3f} мм; "
                    f"эквивалентное сечение на входе Si: Kα₁="
                    f"{branch1.equivalent_input_width_mm:.4f}×{branch1.equivalent_input_height_mm:.4f} мм, "
                    f"Kα₂={branch2.equivalent_input_width_mm:.4f}×{branch2.equivalent_input_height_mm:.4f} мм; "
                    f"выходные полууглы Kα₁={branch1.half_divergence_meridional_mrad:.4f}/"
                    f"{branch1.half_divergence_sagittal_mrad:.4f} мрад, "
                    f"Kα₂={branch2.half_divergence_meridional_mrad:.4f}/"
                    f"{branch2.half_divergence_sagittal_mrad:.4f} мрад; "
                    f"азимут профиля={self.geometry_model.beam_profile_azimuth_deg:+.2f}°.\n"
                )
                if envelope.vertical_edge_deviation_deg is not None:
                    beam_note += (
                        f"Отклонение длинных границ от вертикали детектора="
                        f"{envelope.vertical_edge_deviation_deg:.2f}°. "
                    )
                if envelope.detector_delta_u_px is not None:
                    beam_note += (
                        f"Прямой геометрический дублет Kα₂−Kα₁ (монохроматор, без дифракции "
                        f"на образце; свободная расчётная экстраполяция ветвей до плоскости "
                        f"детектора, не отображаемый входной путь): Δu={envelope.detector_delta_u_mm:+.4f} мм "
                        f"({envelope.detector_delta_u_px:+.2f} px при шаге "
                        f"{envelope.detector_pixel_pitch_mm*1000:.1f} мкм). "
                    )
                    if self.geometry_model.beam_observed_detector_dx_enabled:
                        residual = envelope.detector_delta_u_px - self.geometry_model.beam_observed_detector_dx_px
                        beam_note += (
                            f"Контрольное измерение={self.geometry_model.beam_observed_detector_dx_px:+.1f} px; "
                            f"остаток расчёт−измерение={residual:+.2f} px.\n"
                        )
                    else:
                        beam_note += "Сравнение с измерением выключено.\n"
                monochromator_note += beam_note
            else:
                monochromator_note += "Конечная огибающая пучка выключена.\n"
        support_dims = support_assembly_dimensions(self.geometry_model)
        clearance_min = minimum_omega_stage_top_clearance_mm(self.geometry_model)
        clearance_value = float(self.geometry_model.omega_stage_top_clearance_mm)
        clearance_note = (
            f"Зазор над корпусом ω до нижней плоскости опорной подсборки: "
            f"{clearance_value:.1f} мм; минимум по полному повороту ψ: "
            f"{clearance_min:.1f} мм; запас сверх минимума: "
            f"{clearance_value-clearance_min:.1f} мм. "
            f"Ширина нижней платформы в реконструкции: "
            f"{support_dims.base_platform_width_mm:.1f} мм; "
            f"глубина всего стека: {support_dims.stack_depth_below_seat_mm:.1f} мм.\n"
        )
        self.diagnostics_label.setText(
            "КОНТРОЛЬ НЕЗАВИСИМОСТИ УГЛОВ\n"
            f"βψ = {self.geometry_model.psi_bearing_deg:+.2f}°  — УСТАНОВКА: направление оси/плоскости движения при ω=0\n"
            f"ψ = {self.geometry_model.psi_deg:+.2f}°  — ПРИВОД: положение узла на дуге вокруг этой оси\n"
            f"Азимут оси ψ в LAB = βψ + ω = {axis_bearing_lab:+.2f}°  (не зависит от ψ)\n"
            f"Наклон нормали столика к вертикали = {table_tilt:.2f}°\n"
            f"Поперечный ход каретки s⊥ = {self.geometry_model.carrier_transverse_offset_mm:+.2f} мм; "
            f"ось LAB = ({slide_direction[0]:+.3f}, {slide_direction[1]:+.3f}, "
            f"{slide_direction[2]:+.3f}), азимут {slide_bearing:+.2f}°; "
            f"Δr=({slide_vector[0]:+.2f}, {slide_vector[1]:+.2f}, {slide_vector[2]:+.2f}) мм\n"
            f"LAB: верх цилиндра ω = Z=0; ось ω проходит через его центр; +X || падающему пучку\n"
            f"Высота пучка над верхом цилиндра ω: h_beam_ω={beam_point[2]:.2f} мм\n"
            f"Смещение номинальной точки столика от положения ψ=0: ΔS=({delta_psi[0]:+.2f}, "
            f"{delta_psi[1]:+.2f}, {delta_psi[2]:+.2f}) мм; |ΔS|={delta_psi_norm:.2f} мм\n"
            f"ΔZ продольного звена: {dz:+.3e} мм\n"
            "Различие: βψ меняет НАПРАВЛЕНИЕ оси; ψ двигает узел ВОКРУГ оси.\n"
            + sample_pose_note
            + "Поза образца ограничена плоским переносом и yaw; наклонов нет, вся нижняя грань поддержана.\n"
            + monochromator_note
            + detector_note
            + beta_omega_note
            + clearance_note
            + "Посадка образца и жёсткие связи проверены."
        )
        self.status_label.setText(
            f"LAB Z=0: верх цилиндра ω   |   ΔZ звена = {dz:+.2e} мм   |   βψ[уст.] = {self.geometry_model.psi_bearing_deg:+.1f}°   "
            f"|   ω[привод] = {self.geometry_model.omega_deg:+.1f}°   "
            f"|   ψ[привод] = {self.geometry_model.psi_deg:+.1f}°"
        )
        self.status_label.setToolTip(
            "Это контроль геометрических инвариантов принятой модели, а не измерение реального прибора."
        )

    def _apply_reciprocal_motor_pose(self, request: dict) -> None:
        """Apply an HKL motor solution to the virtual geometry only.

        The solver is re-run against the current model at click time, so stale
        hover data can never be applied after another parameter has changed.
        No hardware adapter or motor-control API is called from this path.
        """
        try:
            hkl = tuple(int(value) for value in request.get("hkl", ()))
            if len(hkl) != 3 or hkl == (0, 0, 0):
                raise ValueError("Не выбран корректный рефлекс hkl")
            guidance = calculate_reflection_motor_guidance(self.geometry_model, hkl)
            if not guidance.orientation_reachable:
                raise ValueError(
                    "Точная ориентация недостижима на текущих осях ψ/ω; "
                    "показано только ближайшее решение. Виртуальная поза не изменена."
                )
            if not guidance.surface_path_compatible:
                raise ValueError(
                    "Рассчитанное направление несовместимо с выбранным режимом "
                    "прохождения через срез. Виртуальная поза не изменена."
                )
            candidate = InstrumentGeometry(**asdict(self.geometry_model))
            candidate.psi_deg = float(guidance.target_psi_deg)
            candidate.omega_deg = float(guidance.target_omega_deg)
            candidate.validate()
        except Exception as exc:
            QMessageBox.warning(
                self, "Моторная поза не применена",
                f"Для выбранного рефлекса {request.get('hkl', '—')} нельзя применить "
                f"точное решение.\n\n{exc}",
            )
            return

        previous_angles = (float(self.geometry_model.psi_deg), float(self.geometry_model.omega_deg))
        try:
            self._set_model(candidate)
        except Exception as exc:
            QMessageBox.critical(
                self, "Не удалось обновить виртуальную позу",
                "Расчётное решение найдено, но сцена не приняла новую геометрию. "
                "Предыдущая поза сохранена.\n\n"
                f"{type(exc).__name__}: {exc}",
            )
            return
        if self._reciprocal_pose_restore_angles is None:
            self._reciprocal_pose_restore_angles = previous_angles
        self.workspace.set_reciprocal_pose_preview_active(True)
        self.status_label.setText(
            f"Виртуальная поза применена для ({hkl[0]} {hkl[1]} {hkl[2]}): "
            f"ψ={candidate.psi_deg:+.4f}°, ω={candidate.omega_deg:+.4f}°"
        )
        self.status_label.setToolTip(
            "Изменена только виртуальная InstrumentGeometry. "
            "Команды реальным моторам не отправлялись. "
            "Используйте «Вернуть позу до применения», чтобы восстановить прежние ψ/ω."
        )

    def _restore_reciprocal_motor_pose(self) -> None:
        """Restore only the ψ/ω values captured before the virtual preview."""
        if self._reciprocal_pose_restore_angles is None:
            self.workspace.set_reciprocal_pose_preview_active(False)
            return
        psi_before, omega_before = self._reciprocal_pose_restore_angles
        candidate = InstrumentGeometry(**asdict(self.geometry_model))
        candidate.psi_deg = float(psi_before)
        candidate.omega_deg = float(omega_before)
        try:
            self._set_model(candidate)
        except Exception as exc:
            QMessageBox.critical(
                self, "Не удалось вернуть виртуальную позу",
                "Предыдущие углы не применены; текущая геометрия оставлена без изменений.\n\n"
                f"{type(exc).__name__}: {exc}",
            )
            return
        self._reciprocal_pose_restore_angles = None
        self.workspace.set_reciprocal_pose_preview_active(False)
        self.status_label.setText(
            f"Исходная виртуальная поза восстановлена: ψ={psi_before:+.4f}°, "
            f"ω={omega_before:+.4f}°"
        )
        self.status_label.setToolTip(
            "Восстановлены только моторные углы ψ/ω, сохранённые перед виртуальным preview."
        )

    def _set_model(self, geometry: InstrumentGeometry) -> None:
        geometry.validate()
        self._refresh_timer.stop()
        candidate = InstrumentGeometry(**asdict(geometry))
        # Render before committing the model and controls. A rendering exception
        # leaves the currently displayed geometry and its parameter values intact.
        self.workspace.update_geometry(candidate)
        self.geometry_model = candidate
        self._rendered_model = InstrumentGeometry(**asdict(candidate))
        self._pending_auto_center_feedback = None
        if self._auto_center_button is not None:
            self._auto_center_button.setEnabled(True)
        if self._auto_center_feedback_label is not None:
            self._auto_center_feedback_label.clear()
            self._auto_center_feedback_label.setToolTip(
                "Результат последнего геометрического автоцентрирования; сбрасывается при загрузке другой геометрии."
            )
        self._sync_parameter_controls(candidate)
        if not self._calculating_diffraction:
            self._mark_diffraction_result_stale("загружена или применена другая конфигурация")
        self._update_diagnostics()

    # ------------------------------------------------------------------ files
    def open_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть конфигурацию геометрии", str(self.config_path), "JSON (*.json)"
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            candidate, migration_notices = geometry_from_mapping(data)
            self._set_model(candidate)
            self.config_path = Path(path).expanduser().resolve()
            if migration_notices:
                self.status_label.setText("Конфигурация загружена с обновлением геометрического зазора")
                self.status_label.setToolTip("\n".join(migration_notices))
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось открыть конфигурацию", str(exc))

    def save_config(self, *, save_as: bool = False) -> None:
        path = self.config_path
        if save_as:
            selected, _ = QFileDialog.getSaveFileName(
                self, "Сохранить параметры геометрии", str(path), "JSON (*.json)"
            )
            if not selected:
                return
            path = Path(selected)
            if path.suffix.lower() != ".json":
                path = path.with_suffix(".json")
        try:
            if self._refresh_timer.isActive():
                self._refresh_timer.stop()
                self._refresh_views()
            self.geometry_model.validate()
            path.parent.mkdir(parents=True, exist_ok=True)
            payload_data = asdict(self.geometry_model)
            payload_data.pop("incident_beam_height_offset_mm", None)
            payload_data["lab_coordinate_system"] = "omega_scale_cylinder_top_surface_v1"
            payload = json.dumps(payload_data, ensure_ascii=False, indent=2) + "\n"
            fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                    stream.write(payload)
                Path(temp_name).replace(path)
            except Exception:
                Path(temp_name).unlink(missing_ok=True)
                raise
            self.config_path = path.resolve()
            self.status_label.setText(f"Параметры сохранены: {self.config_path.name}")
            self.status_label.setToolTip(str(self.config_path))
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось сохранить конфигурацию", str(exc))

    def export_views(self) -> None:
        default_path = self.config_path.with_name("instrument_kinematics_4views.png")
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспортировать четыре вида", str(default_path), "PNG (*.png)"
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != ".png":
            target = target.with_suffix(".png")
        try:
            if self._refresh_timer.isActive():
                self._refresh_timer.stop()
                self._refresh_views()
            self.workspace.export_composite(self.geometry_model, target)
            self.status_label.setText(f"Экспортировано: {target.name}")
            self.status_label.setToolTip(str(target.resolve()))
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось экспортировать виды", str(exc))

    def reset_nominal(self) -> None:
        answer = QMessageBox.question(
            self,
            "Вернуть номинальную конфигурацию",
            "Вернуть все параметры геометрии к демонстрационным номинальным значениям?\n"
            "Текущая конфигурация не будет перезаписана на диске до команды «Сохранить».",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self._set_model(InstrumentGeometry())
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось обновить геометрию", str(exc))

    # ------------------------------------------------------- workspace prefs
    def _schedule_ui_preferences_save(self, *_args) -> None:
        if not self._restoring_ui_preferences:
            self._preferences_timer.start()

    def _set_sidebar_visible(self, visible: bool, *, persist: bool = True) -> None:
        if not hasattr(self, "sidebar_scroll"):
            return
        visible = bool(visible)
        if visible:
            self.sidebar_scroll.show()
            total = max(1, self.main_splitter.width())
            width = max(280, min(420, int(self._sidebar_width)))
            self.main_splitter.setSizes([width, max(1, total-width)])
            self.sidebar_toggle_button.setText("Скрыть параметры ◂")
            self.sidebar_toggle_button.setToolTip("Свернуть левую панель параметров. Ctrl+Alt+P")
        else:
            current = self.main_splitter.sizes()
            if current and current[0] >= 100:
                self._sidebar_width = int(current[0])
            self.sidebar_scroll.hide()
            self.main_splitter.setSizes([0, max(1, self.main_splitter.width())])
            self.sidebar_toggle_button.setText("Параметры ▸")
            self.sidebar_toggle_button.setToolTip("Показать левую панель параметров. Ctrl+Alt+P")
        self.sidebar_toggle_button.blockSignals(True)
        self.sidebar_toggle_button.setChecked(visible)
        self.sidebar_toggle_button.blockSignals(False)
        if persist:
            self._schedule_ui_preferences_save()

    def _toggle_sidebar(self) -> None:
        self._set_sidebar_visible(not self.sidebar_scroll.isVisible())

    def _restore_ui_preferences(self) -> None:
        self._restoring_ui_preferences = True
        try:
            preferences = self._ui_preferences if isinstance(self._ui_preferences, dict) else {}
            width = preferences.get("sidebar_width", 350)
            try:
                self._sidebar_width = max(280, min(420, int(width)))
            except (TypeError, ValueError):
                self._sidebar_width = 350
            states = preferences.get("parameter_sections_expanded", {})
            if isinstance(states, dict):
                for key, section in self._sections.items():
                    if key in states:
                        section.setExpanded(bool(states[key]))
            visible = bool(preferences.get("sidebar_visible", True))
            self._set_sidebar_visible(visible, persist=False)
            scans_visible = bool(preferences.get("scans_panel_visible", False))
            scans_height = preferences.get("scans_panel_height", 176)
            self.workspace.restore_scans_panel_state(
                visible=scans_visible, height=scans_height,
            )
            beam_appearance = preferences.get("beam_appearance")
            if isinstance(beam_appearance, dict):
                try:
                    self.workspace.set_beam_appearance(beam_appearance)
                except (TypeError, ValueError, RuntimeError):
                    # Invalid visual preferences must not prevent the instrument
                    # workbench from opening with its validated defaults.
                    pass
            reciprocal_options = preferences.get("reciprocal_space_options")
            try:
                reciprocal_options_version = int(
                    preferences.get("reciprocal_space_options_version", 0) or 0
                )
            except (TypeError, ValueError, OverflowError):
                reciprocal_options_version = 0
            if reciprocal_options_version < 4:
                # Restore a useful initial reciprocal-lattice coverage after the
                # temporary sparse v3 default. Preserve all appearance preferences,
                # the user's visibility choice, and any explicitly wider HKL range.
                from roc_mcs.gui.instrument_kinematics.reciprocal_space_options import (
                    DEFAULT_INDEX_LIMIT, DEFAULT_RECIPROCAL_SPACE_OPTIONS, MAX_INDEX_LIMIT,
                )
                migrated_options = dict(DEFAULT_RECIPROCAL_SPACE_OPTIONS)
                if isinstance(reciprocal_options, dict):
                    migrated_options.update(reciprocal_options)
                try:
                    previous_limit = int(migrated_options.get("index_limit", DEFAULT_INDEX_LIMIT))
                except (TypeError, ValueError, OverflowError):
                    previous_limit = DEFAULT_INDEX_LIMIT
                migrated_options["index_limit"] = max(
                    DEFAULT_INDEX_LIMIT, min(MAX_INDEX_LIMIT, previous_limit)
                )
                reciprocal_options = migrated_options
                preferences["reciprocal_space_options_version"] = 4
                preferences["reciprocal_space_options"] = dict(migrated_options)
            if isinstance(reciprocal_options, dict):
                try:
                    self.workspace.set_reciprocal_space_options(reciprocal_options)
                except (TypeError, ValueError, RuntimeError):
                    # A stale or invalid display preference is safely ignored.
                    pass
        finally:
            self._restoring_ui_preferences = False

    def restore_main_window_bounds(self, available_geometry) -> None:
        """Restore the last normal window rectangle, clamped to the current screen."""
        value = self._ui_preferences.get("main_window_geometry") if isinstance(self._ui_preferences, dict) else None
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            return
        try:
            x, y, width, height = map(int, value)
        except (TypeError, ValueError, OverflowError):
            return
        bounds = available_geometry
        # A previously saved 900x600 minimum must not make the application
        # impossible to restore on a smaller laptop/display. Temporarily adapt
        # the main-window minimum to the actual available screen rectangle.
        min_width = min(self.minimumWidth(), max(1, bounds.width()))
        min_height = min(self.minimumHeight(), max(1, bounds.height()))
        self.setMinimumSize(min_width, min_height)
        width = max(min_width, min(width, bounds.width()))
        height = max(min_height, min(height, bounds.height()))
        x = max(bounds.x(), min(x, bounds.right()-width+1))
        y = max(bounds.y(), min(y, bounds.bottom()-height+1))
        self.setGeometry(x, y, width, height)

    def _save_ui_preferences(self) -> None:
        try:
            preferences = load_workspace_layout_settings("instrument_kinematics")
            if self.sidebar_scroll.isVisible():
                sizes = self.main_splitter.sizes()
                if sizes and sizes[0] >= 100:
                    self._sidebar_width = int(sizes[0])
            preferences["sidebar_width"] = int(self._sidebar_width)
            preferences["sidebar_visible"] = bool(self.sidebar_toggle_button.isChecked())
            preferences["scans_panel_visible"] = not self.workspace.scans_panel.isHidden()
            preferences["scans_panel_height"] = int(self.workspace.scans_panel_height())
            beam_appearance = self.workspace.beam_appearance
            if beam_appearance:
                preferences["beam_appearance"] = beam_appearance
            reciprocal_options = self.workspace.reciprocal_space_options
            if reciprocal_options:
                preferences["reciprocal_space_options"] = reciprocal_options
                preferences["reciprocal_space_options_version"] = 4
            preferences["parameter_sections_expanded"] = {
                key: section.isExpanded() for key, section in self._sections.items()
            }
            normal_geometry = (
                self.normalGeometry()
                if self.isMaximized() or self.isMinimized()
                else self.geometry()
            )
            preferences["main_window_geometry"] = list(normal_geometry.getRect())
            preferences["ui_preferences_version"] = 1
            save_workspace_layout_settings("instrument_kinematics", preferences)
        except Exception:
            # UI preferences are non-critical and must not interrupt interaction.
            pass

    def _toggle_theme(self) -> None:
        target = "light" if self._theme == "dark" else "dark"
        self._apply_theme(target, persist=True)

    def _apply_theme(self, theme: str | None = None, *, persist: bool = False) -> None:
        """Apply one shared ROI-Explorer palette to the full window and all plots."""
        if self._applying_theme:
            return
        requested = str(theme or self._theme or "dark").strip().lower()
        if requested not in {"light", "dark"}:
            requested = "dark"

        self._applying_theme = True
        try:
            # The workspace rebuilds all four Matplotlib figures as one transaction.
            # If a renderer fails, its old figures and the current Qt theme remain intact.
            self.workspace.apply_theme(requested)
            self._theme = requested
            self.setProperty("rocMcsTheme", requested)
            app = QApplication.instance()
            if app is not None:
                app.setProperty("rocMcsTheme", requested)
            apply_widget_palette(self, requested)
            self._apply_styles()

            colors = theme_colors(requested)
            for section in self._section_info_sections:
                section.set_info_icon(svg_icon(
                    ICON_DIR / "info_circle_icon.svg",
                    widget=section.info_button,
                    size=13,
                    color=colors["muted"],
                ))
            apply_icon_path = ICON_DIR / "apply_recommendation.svg"
            for action_button in self._recommendation_actions.values():
                action_button.setIcon(svg_icon(
                    apply_icon_path,
                    widget=action_button,
                    size=12,
                    color=colors["muted"],
                ))
            icon_name = "theme_moon.svg" if requested == "light" else "theme_sun.svg"
            self.theme_button.setIcon(
                svg_icon(ICON_DIR / icon_name, color=colors["text"], widget=self.theme_button)
            )
            target_label = "тёмную" if requested == "light" else "светлую"
            tooltip = f"Переключить приложение на {target_label} тему"
            self.theme_button.setToolTip(tooltip)
            self.theme_button.setAccessibleName(tooltip)
            if self._settings_button is not None:
                self._settings_button.setIcon(svg_icon(
                    ICON_DIR / "setting_icon.svg", color=colors["text"], widget=self._settings_button
                ))
                self._settings_button.setToolTip("Настройки фиксированной геометрии установки")
            if self._settings_dialog is not None:
                self._settings_dialog.apply_theme(requested, palette=colors)
        except Exception as exc:
            # A theme-render failure is non-fatal and does not alter geometry.
            self.status_label.setText("Не удалось применить тему")
            self.status_label.setToolTip(f"{type(exc).__name__}: {exc}")
            return
        finally:
            self._applying_theme = False

        if persist:
            try:
                settings = load_settings()
                settings["theme"] = requested
                save_settings(settings)
            except Exception as exc:
                # The active in-memory theme remains usable; only persistence failed.
                self.status_label.setText("Тема применена, но не сохранена")
                self.status_label.setToolTip(f"Не удалось записать settings.json: {exc}")

    # ------------------------------------------------------------------ style
    def _apply_styles(self) -> None:
        colors = theme_colors(self._theme)
        role_accents = (
            {"installation": "#8664a8", "psi": "#2674a6", "omega": "#b44b45", "slide": "#16806b"}
            if self._theme == "light" else
            {"installation": "#bb9de6", "psi": "#62b7ed", "omega": "#f08078", "slide": "#59c7a6"}
        )
        self.setStyleSheet(
            f"QWidget#instrumentKinematicsCentral{{background:{colors['window']};}}"
            f"QWidget#instrumentKinematicsSidebar{{background:{colors['window']};"
            f"color:{colors['text']};}}"
            f"QScrollArea#instrumentKinematicsSidebarScroll{{background:{colors['window']};"
            f"border:0;}}"
            f"QScrollArea#instrumentKinematicsSidebarScroll QWidget#instrumentKinematicsSidebar{{"
            f"background:{colors['window']};color:{colors['text']};}}"
            # CollapsibleSection is a shared project component. Its surfaces and
            # header are themed explicitly here because this workbench owns a
            # local stylesheet instead of the full ROI Explorer stylesheet.
            f"QWidget#instrumentKinematicsSidebar QWidget#collapsibleSection,"
            f"QWidget#instrumentKinematicsSidebar QWidget#collapsibleSectionBody{{"
            f"background:{colors['window']};color:{colors['text']};}}"
            f"QToolButton#collapsibleSectionHeader{{text-align:left;"
            f"padding:5px 4px;font-size:10px;font-weight:700;"
            f"border:0;border-bottom:1px solid {colors['border']};"
            f"border-radius:3px;background:transparent;color:{colors['text']};}}"
            f"QToolButton#collapsibleSectionHeader:hover{{"
            f"background:{colors['hover']};}}"
            f"QLabel#instrumentKinematicsTitle{{color:{colors['text']};}}"
            f"QLabel#instrumentKinematicsStatus{{color:{colors['muted']};font-size:10px;}}"
            f"QLabel#instrumentKinematicsDiagnostics{{color:{colors['text']};"
            f"background:{colors['base']};border:1px solid {colors['border']};"
            f"border-radius:3px;padding:6px;font-size:10px;}}"
            f"QLabel#instrumentKinematicsNote{{color:{colors['muted']};font-size:9px;}}"
            f"QDoubleSpinBox{{background:{colors['base']};color:{colors['text']};"
            f"border:1px solid {colors['border']};border-radius:3px;padding:2px 4px;min-height:20px;}}"
            f"QDoubleSpinBox[angleRole='installationAzimuth']{{border-left:3px solid {role_accents['installation']};}}"
            f"QLabel[angleRole='installationAzimuth']{{color:{role_accents['installation']};font-weight:600;}}"
            f"QDoubleSpinBox[angleRole='psiMotor']{{border-left:3px solid {role_accents['psi']};}}"
            f"QLabel[angleRole='psiMotor']{{color:{role_accents['psi']};font-weight:600;}}"
            f"QDoubleSpinBox[angleRole='omegaMotor']{{border-left:3px solid {role_accents['omega']};}}"
            f"QLabel[angleRole='omegaMotor']{{color:{role_accents['omega']};font-weight:600;}}"
            f"QDoubleSpinBox[motionRole='transverseSlide']{{border-left:3px solid {role_accents['slide']};}}"
            f"QLabel[motionRole='transverseSlide']{{color:{role_accents['slide']};font-weight:600;}}"
            f"QPushButton{{padding:4px 6px;min-height:22px;font-size:9px;}}"
            f"QToolButton#instrumentSidebarToggle{{color:{colors['text']};"
            f"background:{colors['base']};border:1px solid {colors['border']};"
            f"border-radius:3px;padding:3px 7px;font-size:9px;}}"
            f"QToolButton#instrumentSidebarToggle:hover{{border-color:{colors['highlight']};}}"
            f"QToolButton#instrumentKinematicsThemeToggle{{color:{colors['text']};"
            f"background:{colors['base']};border:1px solid {colors['border']};"
            f"border-radius:3px;padding:2px;}}"
            f"QToolButton#instrumentKinematicsThemeToggle:hover{{"
            f"background:{colors['hover']};border-color:{colors['highlight']};}}"
            f"QToolButton#collapsibleSectionInfoButton{{background:transparent;"
            f"border:1px solid transparent;border-radius:3px;padding:0;}}"
            f"QToolButton#collapsibleSectionInfoButton:hover{{background:{colors['hover']};"
            f"border-color:{colors['border']};}}"
            f"QToolButton#compactScientificModeButton{{color:{colors['muted']};"
            f"background:{colors['base']};border:1px solid {colors['border']};"
            f"border-radius:3px;padding:1px 4px;font-size:10px;font-weight:600;}}"
            f"QToolButton#compactScientificModeButton:hover{{color:{colors['text']};"
            f"border-color:{colors['highlight']};background:{colors['hover']};}}"
            f"QToolButton#compactScientificModeButton:focus{{border-color:{colors['highlight']};}}"
            f"QMenu#compactScientificModeMenu{{background:{colors['base']};"
            f"color:{colors['text']};border:1px solid {colors['border']};}}"
            f"QWidget#instrumentRecommendationActions{{background:transparent;}}"
            f"QLabel#instrumentRecommendationActionsLabel{{color:{colors['muted']};"
            f"font-size:9px;padding-right:2px;}}"
            f"QToolButton[instrumentApplyRecommendation='true']{{color:{colors['text']};"
            f"background:transparent;border:1px solid {colors['border']};border-radius:3px;"
            f"padding:0 3px;font-size:9px;}}"
            f"QWidget#instrumentRecommendationActions QToolButton{{color:{colors['text']};"
            f"background:transparent;border:1px solid {colors['border']};border-radius:3px;"
            f"padding:0 3px;font-size:9px;}}"
            f"QWidget#instrumentRecommendationActions QToolButton:enabled:hover{{"
            f"background:{colors['hover']};border-color:{colors['highlight']};}}"
            f"QWidget#instrumentRecommendationActions QToolButton:disabled{{"
            f"color:{colors['muted']};border-color:transparent;}}"
            f"QSplitter::handle{{background:{colors['border']};}}"
            f"QSplitter::handle:hover{{background:{colors['highlight']};}}"
        )
        self.workspace.apply_theme(self._theme)


def run_window(
    geometry: InstrumentGeometry, config_path: Path, argv=None,
    *, startup_notice: str | None = None,
) -> int:
    """Create and run the Qt application, respecting the global ROC-MCS theme."""
    app = QApplication.instance() or QApplication(list(argv or sys.argv[:1]))
    app.setApplicationName("ROC-MCS Instrument Kinematics")
    app.setOrganizationName("ROC-MCS")
    settings = load_settings()
    theme = str(settings.get("theme", "dark")).strip().lower()
    if theme not in {"dark", "light"}:
        theme = "dark"
    try:
        icon_size = max(12, min(20, int(settings.get("icon_size", 16))))
    except (TypeError, ValueError, OverflowError):
        icon_size = 16
    app.setProperty("rocMcsTheme", theme)
    app.setProperty("rocMcsIconSize", icon_size)
    window = InstrumentKinematicsWindow(geometry, config_path)
    if startup_notice:
        window.status_label.setText("Конфигурация загружена с миграцией зазора")
        window.status_label.setToolTip(str(startup_notice))

    screen = app.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        window.setMinimumSize(
            min(window.minimumWidth(), max(1, available.width())),
            min(window.minimumHeight(), max(1, available.height())),
        )
        width = min(max(1080, int(available.width() * 0.88)), available.width())
        height = min(max(700, int(available.height() * 0.86)), available.height())
        window.resize(width, height)
        window.move(
            available.x() + max(0, (available.width()-width)//2),
            available.y() + max(0, (available.height()-height)//2),
        )
        window.restore_main_window_bounds(available)
    window.show()
    return app.exec()

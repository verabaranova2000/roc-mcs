"""Adapters from immutable workflow stages to existing ROC-MCS algorithms.

This module intentionally contains orchestration only. Scientific algorithms remain
in roc_mcs.roi, roc_mcs.processing, roc_mcs.peaks and roc_mcs.fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from .artifacts import ArtifactBundle


@dataclass(frozen=True, slots=True)
class OperationResult:
    bundle: ArtifactBundle
    output_ports: tuple[str, ...]
    summary: str


@dataclass(frozen=True, slots=True)
class OperationSpec:
    operation_id: str
    label: str
    description: str
    output_ports: tuple[str, ...]
    execute: Callable[..., OperationResult]
    validate: Callable[[Mapping[str, Any]], dict[str, Any]]
    parameter_schema_version: int = 1
    reports_progress: bool = False




def _integer_parameter(parameters: Mapping[str, Any], name: str, default: int) -> int:
    raw = parameters.get(name, default)
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{name} должен быть целым числом, не bool")
    try:
        number = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} должен быть целым числом") from exc
    if not np.isfinite(number) or not number.is_integer():
        raise ValueError(f"{name} должен быть конечным целым числом")
    return int(number)


class OperationRegistry:
    def __init__(self):
        self._specs: dict[str, OperationSpec] = {}

    def register(self, spec: OperationSpec) -> None:
        if spec.operation_id in self._specs:
            raise ValueError(f"Операция уже зарегистрирована: {spec.operation_id}")
        self._specs[spec.operation_id] = spec

    def get(self, operation_id: str) -> OperationSpec:
        try:
            return self._specs[operation_id]
        except KeyError as exc:
            raise KeyError(f"Неизвестная операция: {operation_id}") from exc

    def all(self) -> tuple[OperationSpec, ...]:
        return tuple(self._specs.values())

    def execute(
        self,
        operation_id: str,
        inputs: Mapping[str, ArtifactBundle],
        parameters: Mapping[str, Any],
        *,
        progress_callback: Callable[[str, int | None, int | None], None] | None = None,
    ) -> OperationResult:
        spec = self.get(operation_id)
        normalized = spec.validate(parameters)
        if progress_callback is not None:
            # Operations without an explicit work counter remain indeterminate,
            # but still expose the real stage name instead of a generic spinner.
            try:
                progress_callback(spec.label, None, None)
            except Exception:
                pass
        if progress_callback is not None and spec.reports_progress:
            result = spec.execute(
                inputs, normalized, progress_callback=progress_callback
            )
        else:
            result = spec.execute(inputs, normalized)
        if result.output_ports != spec.output_ports:
            raise RuntimeError(
                f"{operation_id}: фактические output_ports {result.output_ports} "
                f"не совпадают с контрактом {spec.output_ports}"
            )
        return result


def _normalise_detector_pixels(value: Any) -> list[dict[str, int]]:
    """Normalize zero-based source detector (x,y) indices for a workflow record."""
    if isinstance(value, str):
        parsed = []
        for token in value.split(";"):
            token = token.strip()
            if not token:
                continue
            parts = [part.strip() for part in token.split(",")]
            if len(parts) != 2:
                raise ValueError(
                    f"Некорректная координата {token!r}; используйте формат x,y; x,y"
                )
            parsed.append(parts)
        value = parsed
    if not isinstance(value, (list, tuple)):
        raise ValueError("pixels должен быть списком координат detector-grid (x,y)")
    result: list[dict[str, int]] = []
    seen: set[tuple[int, int]] = set()
    for item in value:
        if isinstance(item, Mapping):
            raw_x, raw_y = item.get("x"), item.get("y")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            raw_x, raw_y = item
        else:
            raise ValueError(f"Некорректная координата битого пикселя: {item!r}")
        if isinstance(raw_x, (bool, np.bool_)) or isinstance(raw_y, (bool, np.bool_)):
            raise ValueError("Координаты битых пикселей должны быть целыми числами")
        try:
            xf, yf = float(raw_x), float(raw_y)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Некорректная координата пикселя: {(raw_x, raw_y)!r}") from exc
        if (
            not np.isfinite(xf) or not np.isfinite(yf)
            or not xf.is_integer() or not yf.is_integer()
            or xf < 0 or yf < 0 or xf > 1_000_000 or yf > 1_000_000
        ):
            raise ValueError("Координаты битых пикселей должны быть целыми неотрицательными индексами")
        coord = (int(xf), int(yf))
        if coord not in seen:
            result.append({"x": coord[0], "y": coord[1]})
            seen.add(coord)
        if len(result) > 4096:
            raise ValueError("Допускается не более 4096 исключаемых пикселей")
    return result


def _validate_detector_bad_pixels(parameters: Mapping[str, Any]) -> dict[str, Any]:
    pixels = _normalise_detector_pixels(parameters.get("pixels", ()))
    return {
        "pixels": pixels,
        # An empty list is an explicit, auditable confirmation that this scan
        # has no detector exclusions. It is not silently skipped.
        "mode": "exclude" if pixels else "confirm_none",
        "replacement": "preserve_measurements" if pixels else "none",
        "coordinate_space": "source_detector_xy_zero_based",
    }


def _run_detector_bad_pixels(
    inputs: Mapping[str, ArtifactBundle],
    parameters: Mapping[str, Any],
) -> OperationResult:
    """Exclude configured detector defect pixels without changing measured counts.

    The measured data array is carried through unchanged. Only explicit validity
    masks and provenance metadata are added. Downstream scientific operations must
    honor those masks; display code must render invalid sites as no-data, not zero.
    The source HDF5 is never modified.
    """
    scan = inputs["scan"]
    data = np.asarray(scan.arrays["data_yxt"])
    if data.ndim != 3:
        raise ValueError(f"Ожидался массив Y×X×θ, получено {data.shape}")
    pool = dict(scan.metadata.get("pool") or {"size": 1, "stride": 1})
    if int(pool.get("size", 1)) != 1 or int(pool.get("stride", 1)) != 1:
        raise ValueError(
            "Маску дефектных пикселей нужно применять на исходной detector-grid "
            "до пространственного pooling."
        )
    if "detector_bad_pixel_mask_yx" in scan.arrays or scan.metadata.get("detector_bad_pixel_exclusions"):
        raise ValueError("К этому Scan уже применена маска дефектных пикселей")

    ny, nx, ntheta = data.shape
    pixels = parameters["pixels"]
    outside = [
        (item["x"], item["y"]) for item in pixels
        if item["x"] >= nx or item["y"] >= ny
    ]
    if outside:
        raise ValueError(
            f"Координаты {outside} выходят за detector-grid X=0…{nx - 1}, Y=0…{ny - 1}. "
            "Проверьте, что индексы взяты из исходной системы координат детектора."
        )

    if pixels and len(pixels) >= ny * nx:
        raise ValueError("Нельзя исключить все пиксели detector-grid")

    # Preserve measured counts byte-for-byte. Detector exclusion is represented
    # exclusively by validity masks; do not write synthetic zero/NaN samples into
    # the scientific signal array.
    existing_valid = scan.arrays.get("valid_mask_yxt")
    valid = (
        np.ones((ny, nx, ntheta), dtype=bool)
        if existing_valid is None
        else np.array(existing_valid, dtype=bool, copy=True)
    )
    if valid.shape != data.shape:
        raise ValueError("Существующая valid_mask_yxt не согласована с Scan")

    bad_mask = np.zeros((ny, nx), dtype=bool)
    for item in pixels:
        x, y = item["x"], item["y"]
        valid[y, x, :] = False
        bad_mask[y, x] = True

    if pixels and not np.any(np.all(valid, axis=-1)):
        raise ValueError(
            "После исключения битых пикселей не осталось полностью валидных detector-пикселей."
        )

    arrays = dict(scan.arrays)
    arrays.update({
        "data_yxt": data,
        "valid_mask_yxt": valid,
        "detector_bad_pixel_mask_yx": bad_mask,
        "analysis_valid_mask_yx": np.all(valid, axis=-1),
        "valid_pixel_count_yx": np.all(valid, axis=-1).astype(np.int64),
        "represented_detector_pixel_count_yx": np.ones((ny, nx), dtype=np.int64),
        "valid_fraction_yx": np.all(valid, axis=-1).astype(np.float32),
    })
    metadata = dict(scan.metadata)
    metadata.update({
        "operation": "detector bad-pixel validity masking",
        "detector_bad_pixel_exclusions": pixels,
        "detector_bad_pixel_count": int(len(pixels)),
        "detector_bad_pixel_stage_applied": True,
        "detector_bad_pixel_mode": "exclude" if pixels else "confirm_none",
        "detector_bad_pixel_replacement": "none; measured counts preserved" if pixels else "none",
        "valid_mask_semantics": (
            "False means excluded detector sample; data_yxt retains the original measured values unchanged"
        ),
        "source_hdf5_modified": False,
    })
    return OperationResult(
        bundle=ArtifactBundle(arrays=arrays, tables=dict(scan.tables), metadata=metadata),
        output_ports=("scan",),
        summary=(
            (
                f"Исключено дефектных пикселей: {len(pixels)}; "
                f"исходные ROC и counts сохранены без изменений на {ntheta} θ-отсчётах; "
                "валидность снята маской. "
            )
            if pixels else "Для этого скана подтверждено отсутствие исключаемых пикселей. "
        ) + "Validity/coverage masks сохранены отдельно; исходный HDF5 не изменён.",
    )


def _validate_pool(parameters: Mapping[str, Any]) -> dict[str, Any]:
    from roc_mcs.roi.spatial_pooling import PoolSpec

    size = _integer_parameter(parameters, "size", 5)
    stride = _integer_parameter(parameters, "stride", 1)
    spec = PoolSpec(size=size, stride=stride)
    return {"size": int(spec.size), "stride": int(spec.stride)}


def _run_pool(inputs: Mapping[str, ArtifactBundle], parameters: Mapping[str, Any]) -> OperationResult:
    from roc_mcs.roi.spatial_pooling import PoolSpec, pool_centers, pool_yxt

    scan = inputs["scan"]
    data = np.asarray(scan.arrays["data_yxt"])
    theta = np.asarray(scan.arrays["theta"], dtype=float)
    x_coords = np.asarray(scan.arrays["x_coords"], dtype=float)
    y_coords = np.asarray(scan.arrays["y_coords"], dtype=float)
    ny, nx, ntheta = data.shape
    spec = PoolSpec(**parameters)
    source_valid = scan.arrays.get("valid_mask_yxt")
    coverage_metadata: dict[str, Any] = {}
    if source_valid is not None:
        source_valid = np.asarray(source_valid, dtype=bool)
        if source_valid.shape != data.shape:
            raise ValueError("valid_mask_yxt не согласована с входным Scan")
        # A pooled bin may contain both valid detector pixels and excluded
        # detector pixels. Preserve the sum of the valid contributions for
        # display; never zero valid neighbours just because one site is bad.
        # Keep strict full-coverage validity separately for scientific stages.
        valid_per_theta = pool_yxt(source_valid.astype(np.int32), spec)
        pooled_valid = valid_per_theta > 0
        pooled = np.asarray(
            pool_yxt(np.where(source_valid, data, 0), spec), dtype=np.float64
        )
        # A bin with no valid detector contribution is missing data, not a
        # measured zero. Partial bins retain the valid-count sum plus coverage.
        pooled[~pooled_valid] = np.nan

        source_valid_pixel_count = scan.arrays.get("valid_pixel_count_yx")
        if source_valid_pixel_count is None:
            source_valid_pixel_count = np.all(source_valid, axis=-1).astype(np.int32)
        else:
            source_valid_pixel_count = np.asarray(source_valid_pixel_count, dtype=np.int32)
        source_represented_count = scan.arrays.get("represented_detector_pixel_count_yx")
        if source_represented_count is None:
            source_represented_count = np.ones((ny, nx), dtype=np.int32)
        else:
            source_represented_count = np.asarray(source_represented_count, dtype=np.int32)
        if source_valid_pixel_count.shape != (ny, nx) or source_represented_count.shape != (ny, nx):
            raise ValueError("Detector coverage counts не согласованы с входным Scan")
        if np.any(source_valid_pixel_count < 0) or np.any(source_represented_count <= 0):
            raise ValueError("Detector coverage counts должны быть неотрицательными, а represented count — положительным")
        if np.any(source_valid_pixel_count > source_represented_count):
            raise ValueError("Число валидных detector-пикселей превышает represented count")

        valid_pixel_count = pool_yxt(
            source_valid_pixel_count.astype(np.int64, copy=False)[..., None], spec
        )[..., 0]
        represented_pixel_count = pool_yxt(
            source_represented_count.astype(np.int64, copy=False)[..., None], spec
        )[..., 0]
        analysis_valid = valid_pixel_count == represented_pixel_count
        valid_fraction = np.divide(
            valid_pixel_count,
            represented_pixel_count,
            out=np.zeros(valid_pixel_count.shape, dtype=np.float32),
            where=represented_pixel_count > 0,
        )
        coverage_metadata = {
            "pool_coverage_policy": (
                "valid count contributions are preserved for map display; "
                "partial-coverage bins are excluded from downstream scientific analysis by default"
            ),
            "pool_partial_coverage_bins": int(np.count_nonzero(~analysis_valid)),
            "pool_min_valid_fraction": float(np.min(valid_fraction)) if valid_fraction.size else 0.0,
        }
    else:
        pooled_valid = None
        valid_pixel_count = None
        analysis_valid = None
        valid_fraction = None
        pooled = pool_yxt(data, spec)
    x_idx, y_idx = pool_centers((ny, nx), spec)
    # pool_centers returns detector-grid coordinates as float for ROI geometry;
    # here the same integer-valued centers are used as array indices.
    out_x = x_coords[np.rint(x_idx).astype(np.intp)]
    out_y = y_coords[np.rint(y_idx).astype(np.intp)]

    parent_grid = str(scan.metadata["grid_id"])
    grid_id = _grid_signature(parent_grid, spec.signature)
    metadata = dict(scan.metadata)
    metadata.update({
        "grid_id": grid_id,
        "shape_yx": [int(pooled.shape[0]), int(pooled.shape[1])],
        "pool": spec.to_dict(),
        "pool_signature": spec.signature,
        "operation": "spatial count-sum pooling",
        "input_shape_yxt": [int(ny), int(nx), int(ntheta)],
        **coverage_metadata,
    })
    arrays = {
        "data_yxt": pooled,
        "theta": theta,
        "x_coords": out_x,
        "y_coords": out_y,
    }
    if pooled_valid is not None:
        arrays["valid_mask_yxt"] = pooled_valid
        arrays["analysis_valid_mask_yx"] = analysis_valid
        arrays["valid_pixel_count_yx"] = valid_pixel_count
        arrays["represented_detector_pixel_count_yx"] = represented_pixel_count
        arrays["valid_fraction_yx"] = valid_fraction
    bad_mask = scan.arrays.get("detector_bad_pixel_mask_yx")
    if bad_mask is not None:
        bad_mask = np.asarray(bad_mask, dtype=bool)
        affected = pool_yxt(bad_mask[..., None].astype(np.int8), spec)[..., 0] > 0
        arrays["detector_bad_pixel_mask_yx"] = affected
        metadata["detector_bad_pixel_affected_pool_bins"] = int(np.count_nonzero(affected))
    bundle = ArtifactBundle(arrays=arrays, metadata=metadata)
    return OperationResult(
        bundle=bundle,
        output_ports=("scan",),
        summary=(
            f"Pooling size={spec.size}, stride={spec.stride}: "
            f"{ny}×{nx} → {pooled.shape[0]}×{pooled.shape[1]} pixels"
            + (
                f"; частично покрытых окон: {int(np.count_nonzero(~analysis_valid))} "
                f"(валидные counts сохранены, coverage записан отдельно)"
                if analysis_valid is not None else ""
            )
        ),
    )


def _validate_spikes(parameters: Mapping[str, Any]) -> dict[str, Any]:
    max_iter = _integer_parameter(parameters, "max_iter", 5)
    tolerance = float(parameters.get("tol", 1e-3))
    if max_iter < 1 or max_iter > 100:
        raise ValueError("max_iter должен быть в диапазоне 1…100")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tol должен быть конечным числом > 0")
    return {
        "max_iter": max_iter,
        "tol": tolerance,
        "collect_kappa_fits": bool(parameters.get("collect_kappa_fits", True)),
    }


def _run_spikes(
    inputs: Mapping[str, ArtifactBundle],
    parameters: Mapping[str, Any],
    *,
    progress_callback: Callable[[str, int | None, int | None], None] | None = None,
) -> OperationResult:
    from roc_mcs.processing.spikes import refine_spike_mask

    def report_progress(label, current=None, total=None) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(label, current, total)
        except Exception:
            # UI telemetry must never interrupt scientific validation/calculation.
            pass

    scan = inputs["scan"]
    raw_yxt = np.asarray(scan.arrays["data_yxt"])
    if not np.issubdtype(raw_yxt.dtype, np.number) or np.iscomplexobj(raw_yxt):
        raise TypeError(f"Spike detection требует вещественный числовой HDF5-массив, получен dtype={raw_yxt.dtype}")
    data_yxt = np.asarray(raw_yxt, dtype=np.float64)
    if data_yxt.ndim != 3 or min(data_yxt.shape) < 1:
        raise ValueError("Spike detection требует непустой 3D-массив Y×X×θ")
    theta = np.asarray(scan.arrays.get("theta"), dtype=float)
    if theta.ndim != 1 or theta.size != data_yxt.shape[-1] or theta.size < 2 or not np.isfinite(theta).all():
        raise ValueError("Для удаления спайков нужна конечная ось theta длины data_yxt.shape[-1] минимум из двух отсчётов")
    # Проверяем конечность и неотрицательность небольшими полосами по Y,
    # не создавая дополнительную bool-копию всего тома.
    finite_traces = np.empty(data_yxt.shape[:2], dtype=bool)
    has_finite = False
    validation_blocks = (data_yxt.shape[0] + 31) // 32
    for block_index, y0 in enumerate(range(0, data_yxt.shape[0], 32), start=1):
        block = data_yxt[y0:y0 + 32]
        finite = np.isfinite(block)
        has_finite |= bool(finite.any())
        if np.any(block[finite] < 0):
            raise ValueError("Spike detection основан на модели счётных данных и требует неотрицательные raw counts")
        finite_traces[y0:y0 + 32] = np.all(finite, axis=-1)
        report_progress("Проверка данных детектора", block_index, validation_blocks)
    if not has_finite:
        raise ValueError("Spike detection требует хотя бы один конечный отсчёт")
    theta_step = np.diff(theta)
    if theta_step.size and not (np.all(theta_step > 0) or np.all(theta_step < 0)):
        raise ValueError("Ось theta для удаления спайков должна быть строго монотонной")
    step_magnitude = np.abs(theta_step)
    nominal_step = float(np.median(step_magnitude)) if step_magnitude.size else 0.0
    if step_magnitude.size and not np.allclose(
        step_magnitude, nominal_step, rtol=1e-6,
        atol=max(nominal_step * 1e-9, 1e-12),
    ):
        raise ValueError(
            "Текущий алгоритм spike-интерполяции предполагает равномерный шаг theta; "
            "неравномерная ось отклонена, чтобы не подменять физическую интерполяцию "
            "усреднением соседних индексов."
        )
    # The existing spike algorithm acts independently along theta for each
    # detector pixel. Excluded detector traces are removed from global
    # background/kappa estimation (not merely zeroed before the fit).
    data_tyx = np.moveaxis(data_yxt, -1, 0)
    scan_valid = scan.arrays.get("valid_mask_yxt")
    pixel_valid = finite_traces.copy()
    if scan_valid is not None:
        scan_valid = np.asarray(scan_valid, dtype=bool)
        if scan_valid.shape != data_yxt.shape:
            raise ValueError("valid_mask_yxt не согласована со spike input")
        pixel_valid &= np.all(scan_valid, axis=-1)

    # A pooled cell with only partial detector coverage is useful for intensity
    # display, but is not a complete measurement area. Keep it out of the
    # global spike/background estimator and out of the spike result by default.
    analysis_valid = scan.arrays.get("analysis_valid_mask_yx")
    if analysis_valid is not None:
        analysis_valid = np.asarray(analysis_valid, dtype=bool)
        if analysis_valid.shape != data_yxt.shape[:2]:
            raise ValueError("analysis_valid_mask_yx не согласована со spike input")
        pixel_valid &= analysis_valid

    if not np.any(pixel_valid):
        raise ValueError("Все detector-пиксели исключены; spike detection невозможен")
    if np.all(pixel_valid):
        result = refine_spike_mask(
            data_tyx,
            max_iter=parameters["max_iter"],
            tol=parameters["tol"],
            verbose=False,
            collect_kappa_fits=parameters["collect_kappa_fits"],
            progress_callback=report_progress,
        )
        mask_tyx = np.asarray(result.spike_mask, dtype=bool)
        clean_tyx = np.asarray(result.clean_data, dtype=float)
    else:
        flat = data_tyx.reshape(data_tyx.shape[0], -1)
        keep = pixel_valid.ravel()
        compact = flat[:, keep][:, None, :]
        compact_result = refine_spike_mask(
            compact,
            max_iter=parameters["max_iter"],
            tol=parameters["tol"],
            verbose=False,
            collect_kappa_fits=parameters["collect_kappa_fits"],
            progress_callback=report_progress,
        )
        mask_flat = np.zeros(flat.shape, dtype=bool)
        clean_flat = flat.copy()
        mask_flat[:, keep] = np.asarray(compact_result.spike_mask).reshape(flat.shape[0], -1)
        clean_flat[:, keep] = np.asarray(compact_result.clean_data).reshape(flat.shape[0], -1)
        mask_tyx = mask_flat.reshape(data_tyx.shape)
        clean_tyx = clean_flat.reshape(data_tyx.shape)
        result = compact_result
    if not np.isfinite(float(result.kappa)):
        raise RuntimeError("Spike detection не смог определить конечное значение κ")
    mask_tyx = np.asarray(mask_tyx, dtype=bool)
    clean_tyx = np.asarray(clean_tyx, dtype=float)
    if mask_tyx.shape != data_tyx.shape or clean_tyx.shape != data_tyx.shape:
        raise ValueError("refine_spike_mask вернул результат с несовместимой формой")
    valid_yxt = ~np.moveaxis(mask_tyx, 0, -1)
    valid_yxt &= pixel_valid[..., None]
    if scan_valid is not None:
        valid_yxt &= scan_valid
    if analysis_valid is not None:
        valid_yxt &= analysis_valid[..., None]
    # Интерполированное представление не должно показывать исключённые
    # detector-пиксели как исходные измерения.
    if not np.all(pixel_valid):
        clean_tyx = np.array(clean_tyx, dtype=float, copy=True)
        clean_tyx[:, ~pixel_valid] = np.nan
    clean_yxt = np.moveaxis(clean_tyx, 0, -1)
    count_map = np.count_nonzero(mask_tyx, axis=0).astype(np.int32)
    detector_valid_yxt = (
        np.ones(data_yxt.shape, dtype=bool) if scan_valid is None else scan_valid
    )
    detector_bad_mask = np.asarray(
        scan.arrays.get("detector_bad_pixel_mask_yx", np.zeros(data_yxt.shape[:2], dtype=bool)),
        dtype=bool,
    )
    if detector_bad_mask.shape != data_yxt.shape[:2]:
        raise ValueError("detector_bad_pixel_mask_yx не согласована со spike input")

    arrays = {
        "spike_mask_tyx": mask_tyx,
        "valid_mask_yxt": valid_yxt,
        "detector_valid_mask_yxt": detector_valid_yxt,
        "detector_bad_pixel_mask_yx": detector_bad_mask,
        "clean_data_yxt": clean_yxt,
        "spike_count_map": count_map,
        "kappa_history": np.asarray([row["kappa"] for row in result.history], dtype=float),
        "spike_count_history": np.asarray([row["n_spikes"] for row in result.history], dtype=np.int64),
    }
    for coordinate_name in ("theta", "x_coords", "y_coords"):
        if coordinate_name in scan.arrays:
            arrays[coordinate_name] = np.asarray(scan.arrays[coordinate_name])
    import pandas as pd
    iteration_table = pd.DataFrame(result.history)
    kappa_rows: list[dict[str, Any]] = []
    if result.kappa_fits:
        for iteration_index, fit in enumerate(result.kappa_fits):
            for tested_kappa, n_spikes in zip(fit.kappas_positive, fit.n_spikes_positive):
                kappa_rows.append({
                    "iteration": int(iteration_index),
                    "tested_kappa": float(tested_kappa),
                    "n_spikes": int(n_spikes),
                    "selected_kappa": float(fit.kappa),
                    "n_segments": int(fit.n_segments),
                    "bic_2": float(fit.bic_2),
                    "bic_3": float(fit.bic_3),
                })
    kappa_table = pd.DataFrame(
        kappa_rows,
        columns=["iteration", "tested_kappa", "n_spikes", "selected_kappa", "n_segments", "bic_2", "bic_3"],
    )

    metadata = {
        "grid_id": scan.metadata["grid_id"],
        "kappa": float(result.kappa),
        "converged": bool(result.converged),
        "iterations": int(result.iterations),
        "n_spikes": int(np.count_nonzero(mask_tyx)),
        "spike_fraction": float(
            np.count_nonzero(mask_tyx) / max(1, int(np.count_nonzero(pixel_valid)) * int(data_yxt.shape[-1]))
        ),
        "excluded_detector_pixels": int(
            scan.metadata.get(
                "detector_bad_pixel_count",
                np.count_nonzero(scan.arrays.get("detector_bad_pixel_mask_yx", np.zeros(pixel_valid.shape, dtype=bool))),
            )
        ),
        "excluded_analysis_bins": int(np.count_nonzero(~pixel_valid)),
        "excluded_nonfinite_traces": int(np.count_nonzero(~finite_traces)),
        "analysis_grid_shape_yx": [int(v) for v in pixel_valid.shape],
        "theta_sampling": "uniform" if theta_step.size else "single_sample",
        "theta_step_abs": nominal_step,
        "background_median": float(result.background.median),
        "background_sigma": float(result.background.sigma),
        "background_threshold": float(result.background.threshold),
        "mask_semantics": "True means detected spike / invalid sample",
        "clean_data_semantics": "interpolation output from existing refine_spike_mask",
        "diagnostic_tables": ["spike_iterations", "kappa_thresholds"],
    }
    return OperationResult(
        bundle=ArtifactBundle(
            arrays=arrays,
            tables={"spike_iterations": iteration_table, "kappa_thresholds": kappa_table},
            metadata=metadata,
        ),
        output_ports=("spikes",),
        summary=(
            f"Обнаружено {metadata['n_spikes']:,} spike-точек "
            f"({metadata['spike_fraction']:.4%}); κ={metadata['kappa']:.4g}; "
            f"итераций={metadata['iterations']}"
        ),
    )


def _validate_peaks(parameters: Mapping[str, Any]) -> dict[str, Any]:
    from roc_mcs.peaks.detection import PeakDetectionConfig

    mode = str(parameters.get("prominence_mode", "sigma"))
    prominence = float(parameters.get("prominence_value", 3.0))
    config_kwargs: dict[str, Any] = {
        "smooth_window": _integer_parameter(parameters, "smooth_window", 11),
        "smooth_polyorder": _integer_parameter(parameters, "smooth_polyorder", 2),
        "min_distance": _integer_parameter(parameters, "min_distance", 6),
        "min_relative_prominence": (
            None if parameters.get("min_relative_prominence", 0.07) in (None, "")
            else float(parameters.get("min_relative_prominence", 0.07))
        ),
    }
    if not np.isfinite(prominence) or prominence <= 0:
        raise ValueError("prominence_value должен быть конечным числом > 0")
    if mode == "sigma":
        config_kwargs["prominence_sigma"] = prominence
        config_kwargs["prominence_fraction"] = None
    elif mode == "fraction":
        config_kwargs["prominence_fraction"] = prominence
        config_kwargs["prominence_sigma"] = None
    else:
        raise ValueError("prominence_mode должен быть 'sigma' или 'fraction'")
    config = PeakDetectionConfig(**config_kwargs)
    window_size = _integer_parameter(parameters, "window_size", 3)
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size должен быть положительным нечётным числом")
    return {
        "window_size": window_size,
        "use_interpolated_data": bool(parameters.get("use_interpolated_data", False)),
        "smooth_window": config.smooth_window,
        "smooth_polyorder": config.smooth_polyorder,
        "min_distance": config.min_distance,
        "prominence_mode": mode,
        "prominence_value": prominence,
        "min_relative_prominence": config.min_relative_prominence,
    }


def _theta_axis_sampling_metadata(theta_values: Any) -> dict[str, Any]:
    """Record the signed physical step corresponding to one theta_index.

    The 3D branch registration performs an integer shift in theta_index and
    converts that shift to physical theta. A single constant conversion is
    valid only for a uniformly sampled axis, so uniformity is recorded rather
    than silently approximated for irregular scans.
    """
    theta = np.asarray(theta_values, dtype=np.float64)
    if theta.ndim != 1 or theta.size < 2 or not np.isfinite(theta).all():
        return {
            "theta_index_step_arcsec": None,
            "theta_index_step_uniform": False,
            "theta_index_step_max_deviation_arcsec": None,
        }
    steps = np.diff(theta)
    signed_step = float(np.median(steps))
    if signed_step == 0.0 or not np.isfinite(signed_step):
        uniform = False
        deviation = None
    else:
        deviations = np.abs(steps - signed_step)
        tolerance = max(abs(signed_step) * 1e-6, 1e-12)
        uniform = bool(np.all(deviations <= tolerance))
        deviation = float(np.max(deviations))
    return {
        "theta_index_step_arcsec": signed_step,
        "theta_index_step_uniform": uniform,
        "theta_index_step_max_deviation_arcsec": deviation,
    }


def _run_peaks(
    inputs: Mapping[str, ArtifactBundle],
    parameters: Mapping[str, Any],
    *,
    progress_callback: Callable[[str, int | None, int | None], None] | None = None,
) -> OperationResult:
    import pandas as pd
    from roc_mcs.peaks.catalog import build_peak_catalog
    from roc_mcs.peaks.detection import PeakDetectionConfig

    scan = inputs["scan"]
    data_yxt = np.asarray(scan.arrays["data_yxt"], dtype=float)
    theta = np.asarray(scan.arrays["theta"], dtype=float)
    # build_peak_catalog / estimate_background_stats contract is canonical
    # theta×Y×X. Do not reconstruct the HDF5-native order here: when the
    # source file stores theta on axis 2, passing Y×X×theta would make the
    # background estimator reduce the wrong dimension.
    source_data_yxt = data_yxt
    used_interpolated_data = bool(parameters["use_interpolated_data"] and "spikes" in inputs)
    if parameters["use_interpolated_data"] and "spikes" not in inputs:
        raise ValueError(
            "Включено использование интерполированных данных, но в выбранной ветви "
            "нет этапа обнаружения спайков. Добавьте этот этап или отключите флажок."
        )
    if used_interpolated_data:
        spike_grid = str(inputs["spikes"].metadata.get("grid_id", ""))
        if spike_grid != str(scan.metadata.get("grid_id", "")):
            raise ValueError("Spike mask и scan относятся к разным spatial-grid")
        source_data_yxt = np.asarray(inputs["spikes"].arrays["clean_data_yxt"], dtype=float)
    if theta.ndim != 1 or not np.isfinite(theta).all() or np.any(np.diff(theta) <= 0):
        raise ValueError("Детектор пиков требует конечную строго возрастающую ось θ")
    if parameters["smooth_window"] > theta.size:
        raise ValueError(
            f"Окно Savitzky–Golay ({parameters['smooth_window']}) больше числа θ-отсчётов ({theta.size})"
        )
    data_tyx = np.moveaxis(source_data_yxt, -1, 0)
    scan_valid = scan.arrays.get("valid_mask_yxt")
    pixel_valid = None
    if scan_valid is not None:
        scan_valid = np.asarray(scan_valid, dtype=bool)
        if scan_valid.shape != data_yxt.shape:
            raise ValueError("valid_mask_yxt не согласована с peak input")
        pixel_valid = np.all(scan_valid, axis=-1)
    else:
        pixel_valid = np.ones(data_yxt.shape[:2], dtype=bool)
    analysis_valid = scan.arrays.get("analysis_valid_mask_yx")
    if analysis_valid is not None:
        analysis_valid = np.asarray(analysis_valid, dtype=bool)
        if analysis_valid.shape != data_yxt.shape[:2]:
            raise ValueError("analysis_valid_mask_yx не согласована с peak input")
        pixel_valid &= analysis_valid
    if not np.any(pixel_valid):
        raise ValueError("Нет полностью покрытых detector-пикселей; детектор пиков невозможен")

    if parameters["prominence_mode"] == "sigma":
        config = PeakDetectionConfig(
            smooth_window=parameters["smooth_window"],
            smooth_polyorder=parameters["smooth_polyorder"],
            min_distance=parameters["min_distance"],
            prominence_sigma=parameters["prominence_value"],
            prominence_fraction=None,
            min_relative_prominence=parameters["min_relative_prominence"],
        )
    else:
        config = PeakDetectionConfig(
            smooth_window=parameters["smooth_window"],
            smooth_polyorder=parameters["smooth_polyorder"],
            min_distance=parameters["min_distance"],
            prominence_sigma=None,
            prominence_fraction=parameters["prominence_value"],
            min_relative_prominence=parameters["min_relative_prominence"],
        )

    # Deliberately call the established catalogue builder instead of
    # duplicating its local-neighbourhood/background scientific logic.
    catalog, background_sigma, background_threshold = build_peak_catalog(
        data_tyx,
        theta,
        window_size=parameters["window_size"],
        peak_detection_config=config,
        pixel_valid=pixel_valid,
        progress_callback=progress_callback,
    )
    if not isinstance(catalog, pd.DataFrame):
        catalog = pd.DataFrame(catalog)
    # Keep a stable schema even when no peaks were detected. Downstream Fit and
    # preview code rely on x/y/theta columns being present for an empty catalog.
    empty_catalog_columns = {
        "peak_id": np.int64,
        "x": np.int64,
        "y": np.int64,
        "theta_index": np.int64,
        "theta": np.float64,
        "prominence": np.float64,
        "width_samples": np.float64,
        "width_theta": np.float64,
        "left_ip": np.float64,
        "right_ip": np.float64,
        "height": np.float64,
    }
    if catalog.empty:
        for column, dtype in empty_catalog_columns.items():
            if column not in catalog.columns:
                catalog[column] = pd.Series(dtype=dtype)
    else:
        missing_columns = set(empty_catalog_columns) - set(catalog.columns)
        if missing_columns:
            raise ValueError(
                "build_peak_catalog вернул неполную схему каталога: "
                f"отсутствуют {sorted(missing_columns)}"
            )
    peak_count = np.zeros(data_yxt.shape[:2], dtype=np.int32)
    if not catalog.empty:
        counts = catalog.groupby(["y", "x"], sort=False).size()
        for (y, x), count in counts.items():
            if 0 <= int(y) < peak_count.shape[0] and 0 <= int(x) < peak_count.shape[1]:
                peak_count[int(y), int(x)] = int(count)
    metadata = {
        "grid_id": scan.metadata["grid_id"],
        **_theta_axis_sampling_metadata(theta),
        "theta_unit": "arcsec",
        "used_interpolated_data": used_interpolated_data,
        "peak_input_source": (
            "spike_interpolated" if used_interpolated_data else "scan_counts"
        ),
        "peak_signal_definition": "spatial_neighbourhood_mean",
        "excluded_detector_pixels": int(
            scan.metadata.get(
                "detector_bad_pixel_count",
                np.count_nonzero(scan.arrays.get("detector_bad_pixel_mask_yx", np.zeros(data_yxt.shape[:2], dtype=bool))),
            )
        ),
        "excluded_analysis_bins": int(np.count_nonzero(~pixel_valid)) if pixel_valid is not None else 0,
        "analysis_grid_shape_yx": [int(v) for v in data_yxt.shape[:2]],
        "n_peaks": int(len(catalog)),
        "n_pixels_with_peaks": int(np.count_nonzero(peak_count)),
        "background_sigma": float(background_sigma),
        "background_threshold": float(background_threshold),
        "peak_config": {
            key: parameters[key] for key in (
                "window_size", "smooth_window", "smooth_polyorder",
                "min_distance", "prominence_mode", "prominence_value",
                "min_relative_prominence",
            )
        },
    }
    return OperationResult(
        bundle=ArtifactBundle(
            arrays={"peak_count_map": peak_count},
            tables={"peak_catalog": catalog},
            metadata=metadata,
        ),
        output_ports=("peaks",),
        summary=(
            f"Найдено пиков: {metadata['n_peaks']:,}; "
            f"пикселей с пиками: {metadata['n_pixels_with_peaks']:,}"
        ),
    )



def _module_available(module_name: str) -> bool:
    """Return whether an optional runtime dependency can be discovered."""
    import importlib.util

    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def fit_backend_availability() -> dict[str, Any]:
    """Single source of truth for optional fit backends and model support."""
    from roc_mcs.fitting.registry import MODEL_SPECS

    return {
        "lmfit": _module_available("lmfit"),
        "jax": _module_available("jax") and _module_available("jaxlib"),
        "jax_models": {
            name: spec.jax_func is not None for name, spec in MODEL_SPECS.items()
        },
    }


def _validate_fit(parameters: Mapping[str, Any]) -> dict[str, Any]:
    model = str(parameters.get("model", "pvoigt"))
    backend = str(parameters.get("backend", "lmfit")).lower()
    if backend not in {"jax", "lmfit"}:
        raise ValueError("backend должен быть 'jax' или 'lmfit'")
    from roc_mcs.fitting.registry import MODEL_SPECS
    if model not in MODEL_SPECS:
        raise ValueError(f"Неизвестная fit-модель {model!r}")
    availability = fit_backend_availability()
    if not availability[backend]:
        module_name = "jax/jaxlib" if backend == "jax" else "lmfit"
        raise ValueError(
            f"Для backend={backend!r} не установлены необходимые пакеты {module_name!r}. "
            "Установите зависимость или выберите доступный backend."
        )
    if backend == "jax" and not availability["jax_models"].get(model, False):
        raise ValueError(
            f"Для модели {model!r} JAX-backend не реализован; выберите LMFit."
        )
    center_window = float(parameters.get("center_window", 40.0))
    if not np.isfinite(center_window) or center_window <= 0:
        raise ValueError("center_window должен быть конечным числом > 0")
    batch_size = _integer_parameter(parameters, "batch_size", 128) if backend == "jax" else None
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size должен быть >= 1")
    solver_max_iter = _integer_parameter(parameters, "solver_max_iter", 200) if backend == "jax" else None
    if solver_max_iter is not None and solver_max_iter < 1:
        raise ValueError("solver_max_iter должен быть >= 1")
    requested_uncertainty = parameters.get("compute_center_uncertainty", False)
    if backend == "jax":
        if not isinstance(requested_uncertainty, (bool, np.bool_)):
            raise ValueError("compute_center_uncertainty должен быть bool")
        compute_center_uncertainty = bool(requested_uncertainty)
    else:
        # LMFit всегда пытается оценить covariance. Пользовательская галочка его не выключает.
        compute_center_uncertainty = True
    return {
        "model": model,
        "backend": backend,
        "use_spike_mask": bool(parameters.get("use_spike_mask", True)),
        "allow_center_shift": bool(parameters.get("allow_center_shift", True)),
        "center_window": center_window,
        "add_background": bool(parameters.get("add_background", True)),
        "batch_size": batch_size,
        "solver_max_iter": solver_max_iter,
        "compute_center_uncertainty": compute_center_uncertainty,
    }


def _run_fit(
    inputs: Mapping[str, ArtifactBundle],
    parameters: Mapping[str, Any],
    *,
    progress_callback: Callable[[str, int | None, int | None], None] | None = None,
) -> OperationResult:
    from roc_mcs.fitting.pipeline import fit_scan
    from roc_mcs.fitting.registry import MODEL_SPECS

    scan = inputs["scan"]
    peaks = inputs["peaks"]
    catalog = peaks.tables.get("peak_catalog")
    if catalog is None:
        raise ValueError("Во входном артефакте отсутствует peak_catalog")
    scan_grid = str(scan.metadata.get("grid_id", ""))
    if str(peaks.metadata.get("grid_id", "")) != scan_grid:
        raise ValueError("Каталог пиков и scan относятся к разным spatial-grid")
    scan_shape = np.asarray(scan.arrays["data_yxt"]).shape
    valid_mask = None
    detector_valid = scan.arrays.get("valid_mask_yxt")
    if detector_valid is not None:
        detector_valid = np.asarray(detector_valid, dtype=bool)
        if detector_valid.shape != scan_shape:
            raise ValueError("Scan valid_mask_yxt имеет форму, несовместимую с data_yxt")
        valid_mask = detector_valid.copy()

    analysis_valid = scan.arrays.get("analysis_valid_mask_yx")
    if analysis_valid is not None:
        analysis_valid = np.asarray(analysis_valid, dtype=bool)
        if analysis_valid.shape != scan_shape[:2]:
            raise ValueError("Scan analysis_valid_mask_yx имеет форму, несовместимую с data_yxt")
        if valid_mask is None:
            valid_mask = np.broadcast_to(analysis_valid[..., None], scan_shape).copy()
        else:
            valid_mask &= analysis_valid[..., None]

    spike_bundle = inputs.get("spikes") if parameters.get("use_spike_mask", True) else None
    if spike_bundle is not None:
        if str(spike_bundle.metadata.get("grid_id", "")) != scan_grid:
            raise ValueError("Spike mask и scan относятся к разным spatial-grid")
        spike_valid = np.asarray(spike_bundle.arrays["valid_mask_yxt"], dtype=bool)
        if spike_valid.shape != scan_shape:
            raise ValueError("Spike valid_mask имеет форму, несовместимую со scan")
        valid_mask = spike_valid.copy() if valid_mask is None else (valid_mask & spike_valid)
    spec = MODEL_SPECS.get(parameters["model"])
    if spec is None:
        raise ValueError(f"Неизвестная fit-модель {parameters['model']!r}")
    result = fit_scan(
        np.asarray(scan.arrays["data_yxt"], dtype=float),
        np.asarray(scan.arrays["theta"], dtype=float),
        catalog,
        spec,
        backend=parameters["backend"],
        valid_mask=valid_mask,
        allow_center_shift=parameters["allow_center_shift"],
        center_window=parameters["center_window"],
        add_background=parameters["add_background"],
        B=parameters["batch_size"] or 128,
        solver_config=(
            {"max_iter": parameters["solver_max_iter"]}
            if parameters["solver_max_iter"] is not None else None
        ),
        compute_center_uncertainty=parameters["compute_center_uncertainty"],
        progress=False,
        metadata={"workflow_operation": "fit.scan", "grid_id": scan.metadata["grid_id"]},
        progress_callback=progress_callback,
    )

    arrays: dict[str, np.ndarray] = {
        "theta": np.asarray(result.theta),
        "theta_valid": np.asarray(result.theta_valid),
    }
    if result.fit_cube is not None:
        arrays["fit_cube"] = np.asarray(result.fit_cube)
    if result.residual_cube is not None:
        arrays["residual_cube"] = np.asarray(result.residual_cube)
    if result.valid_mask is not None:
        arrays["valid_mask"] = np.asarray(result.valid_mask)
    if not result.pixel_fit_catalog.empty and "n_fitted" in result.pixel_fit_catalog:
        nmap = np.zeros(result.image_shape, dtype=np.int32)
        for row in result.pixel_fit_catalog[["x", "y", "n_fitted"]].itertuples(index=False, name=None):
            x, y, count = row
            if not np.isfinite(float(x)) or not np.isfinite(float(y)) or not np.isfinite(float(count)):
                continue
            xi, yi = int(x), int(y)
            if 0 <= yi < nmap.shape[0] and 0 <= xi < nmap.shape[1]:
                nmap[yi, xi] = int(count)
        arrays["n_fitted_map"] = nmap

    tables = {
        "peak_catalog": result.peak_catalog,
        "fitted_peak_catalog": result.fitted_peak_catalog,
        "pixel_fit_catalog": result.pixel_fit_catalog,
    }
    fitted_catalog = result.fitted_peak_catalog
    se_status_counts = (
        fitted_catalog["theta_se_status"].astype(str).value_counts(dropna=False).to_dict()
        if "theta_se_status" in fitted_catalog else {}
    )
    method_values = (
        fitted_catalog["theta_se_method"].dropna().astype(str).unique()
        if "theta_se_method" in fitted_catalog else ()
    )
    se_methods = sorted(value for value in method_values if value and value != "not_computed")
    se_available = int(
        fitted_catalog["theta_se_status"].astype(str).eq("available").sum()
    ) if "theta_se_status" in fitted_catalog else 0
    center_uncertainty_metadata = {
        "schema": "theta_se_arcsec_v1",
        "enabled": bool(result.fit_config.get("compute_center_uncertainty", False)),
        "unit": "arcsec",
        "backend": result.backend,
        "policy": "always_attempted" if result.backend == "lmfit" else "user_selectable",
        "methods": se_methods,
        "n_centers": int(len(fitted_catalog)),
        "n_available": se_available,
        "status_counts": {str(k): int(v) for k, v in se_status_counts.items()},
    }
    metadata = {
        "center_uncertainty": center_uncertainty_metadata,
        "grid_id": scan.metadata["grid_id"],
        **_theta_axis_sampling_metadata(np.asarray(scan.arrays["theta"], dtype=np.float64)),
        "theta_unit": "arcsec",
        "model_id": result.model_id,
        "model_version": result.model_version,
        "backend": result.backend,
        "use_spike_mask": bool(spike_bundle is not None),
        # Count invalid detector acquisitions on the original detector grid,
        # not output bins after pooling. The per-bin exclusions caused by partial
        # coverage are recorded separately below.
        "detector_invalid_samples": int(
            scan.metadata.get("detector_bad_pixel_count", 0)
        ) * int(scan_shape[-1]),
        "detector_bad_pixel_count": int(scan.metadata.get("detector_bad_pixel_count", 0)),
        "analysis_invalid_bins": int(
            np.count_nonzero(~analysis_valid)
        ) if analysis_valid is not None else 0,
        "fit_excluded_samples": int(
            np.size(valid_mask) - np.count_nonzero(valid_mask)
        ) if valid_mask is not None else 0,
        "run_id": result.run_id,
        "fit_config": result.fit_config,
        "component_param_names": list(result.component_param_names),
        "pixel_param_names": list(result.pixel_param_names),
        "image_shape": list(result.image_shape),
    }
    statuses = (
        result.pixel_fit_catalog["fit_status"].value_counts(dropna=False).to_dict()
        if "fit_status" in result.pixel_fit_catalog else {}
    )
    summary = f"Fit завершён: модель={result.model_id}, backend={result.backend}; статусы={statuses}"
    return OperationResult(
        bundle=ArtifactBundle(arrays=arrays, tables=tables, metadata=metadata),
        output_ports=("fit",),
        summary=summary,
    )



def _validate_branches(parameters: Mapping[str, Any]) -> dict[str, Any]:
    try:
        theta_gate = float(parameters.get("theta_gate", 60.0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("theta_gate должен быть положительным числом в единицах оси θ") from exc
    if not np.isfinite(theta_gate) or theta_gate <= 0:
        raise ValueError("theta_gate должен быть конечным положительным числом")
    raw_minimum = parameters.get("min_branch_events", None)
    if raw_minimum is None or (isinstance(raw_minimum, str) and raw_minimum.strip().lower() == "auto"):
        minimum = None
    else:
        if isinstance(raw_minimum, (bool, np.bool_)):
            raise ValueError("min_branch_events должен быть положительным целым числом или auto")
        try:
            numeric = float(raw_minimum)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("min_branch_events должен быть положительным целым числом или auto") from exc
        if not np.isfinite(numeric) or not numeric.is_integer() or numeric < 1:
            raise ValueError("min_branch_events должен быть положительным целым числом или auto")
        minimum = int(numeric)
    return {
        "theta_gate": theta_gate,
        "min_branch_events": minimum,
        "algorithm": "4-connected one-to-one minimum-|Δθ|",
    }


def _run_branches(inputs: Mapping[str, ArtifactBundle], parameters: Mapping[str, Any]) -> OperationResult:
    import pandas as pd
    from roc_mcs.peaks.branches import (
        build_peak_branch_graph, label_peak_branches, summarize_peak_spacing,
        fitted_peak_positions, recommend_min_branch_events,
    )

    positions = inputs["positions"]
    position_kind = str(positions.metadata.get("position_kind", "detected"))
    if "fitted_peak_catalog" in positions.tables and "peak_catalog" in positions.tables:
        catalog = fitted_peak_positions(positions)
        position_kind = "fitted"
    else:
        source_catalog = positions.tables.get("peak_catalog")
        if source_catalog is None:
            raise ValueError("В позициионном артефакте отсутствует peak_catalog")
        catalog = source_catalog.copy()
        position_kind = "detected"
    if catalog.empty:
        raise ValueError("Каталог не содержит peak-events; определение ветвей невозможно")
    spacing = summarize_peak_spacing(catalog)
    edges, edge_deltas = build_peak_branch_graph(catalog, theta_gate=parameters["theta_gate"])
    n_branches, labels = label_peak_branches(catalog, edges)
    catalog = catalog.copy()
    catalog["branch_id"] = labels.astype(np.int32)
    catalog["branch_position_kind"] = position_kind

    edges_frame = pd.DataFrame(
        [(int(a), int(b), float(delta)) for (a, b), delta in zip(edges, edge_deltas)],
        columns=["peak_id_a", "peak_id_b", "delta_theta"],
    )
    spacing_rows = pd.DataFrame(spacing.get("internal_gap_by_n", ()))
    branch_sizes = catalog.groupby("branch_id", sort=True).size().rename("event_count").reset_index()
    auto_minimum, selection_diagnostics = recommend_min_branch_events(
        branch_sizes["event_count"].to_numpy(dtype=np.int64, copy=False)
    )
    requested_minimum = parameters.get("min_branch_events")
    effective_minimum = int(auto_minimum if requested_minimum is None else requested_minimum)
    branch_sizes["analysis_included"] = (
        pd.to_numeric(branch_sizes["event_count"], errors="coerce") >= effective_minimum
    ).astype(bool)
    include_by_id = branch_sizes.set_index("branch_id")["analysis_included"].to_dict()
    catalog["analysis_included"] = catalog["branch_id"].map(include_by_id).fillna(False).astype(bool)
    n_analysis_branches = int(branch_sizes["analysis_included"].sum())
    n_excluded_branches = int(len(branch_sizes) - n_analysis_branches)
    n_analysis_events = int(branch_sizes.loc[branch_sizes["analysis_included"], "event_count"].sum())
    n_excluded_events = int(len(catalog) - n_analysis_events)
    selection_metadata = {
        **selection_diagnostics,
        "mode": "auto" if requested_minimum is None else "manual",
        "recommended_min_branch_events": int(auto_minimum),
        "min_branch_events": effective_minimum,
        "n_analysis_branches": n_analysis_branches,
        "n_excluded_branches": n_excluded_branches,
        "n_analysis_events": n_analysis_events,
        "n_excluded_events": n_excluded_events,
        "preserves_all_catalog_rows": True,
    }
    metadata = dict(positions.metadata)
    metadata.update({
        "operation": "spatial diffraction peak-branch assignment",
        "grid_id": positions.metadata.get("grid_id"),
        "position_kind": position_kind,
        "branch_algorithm": parameters["algorithm"],
        "theta_gate": float(parameters["theta_gate"]),
        "theta_unit": spacing.get("theta_unit", "arcsec"),
        "n_peak_events": int(len(catalog)),
        "n_branches": int(n_branches),
        "n_analysis_branches": n_analysis_branches,
        "n_excluded_branches": n_excluded_branches,
        "n_analysis_events": n_analysis_events,
        "n_excluded_events": n_excluded_events,
        "branch_selection": selection_metadata,
        "n_edges": int(len(edges)),
        "spacing_diagnostics": spacing,
    })
    return OperationResult(
        bundle=ArtifactBundle(
            tables={
                "branch_catalog": catalog,
                "branch_edges": edges_frame,
                "branch_spacing": spacing_rows,
                "branch_sizes": branch_sizes,
            },
            metadata=metadata,
        ),
        output_ports=("branches",),
        summary=(
            f"Ветви определены: событий={len(catalog):,}; ветвей={n_branches:,}; "
            f"для анализа={n_analysis_branches:,}, исключено={n_excluded_branches:,} "
            f"(минимум {effective_minimum} событий); связей={len(edges):,}; "
            f"θ-gate={parameters['theta_gate']:g}″; "
            f"позиции={'после Fit' if position_kind == 'fitted' else 'после детектора пиков'}"
        ),
    )


def _normalise_branch_ids(value: Any, *, name: str) -> list[int]:
    """Accept a sequence or a comma/semicolon-separated list of branch IDs."""
    if isinstance(value, str):
        value = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        value = [value]
    elif value is None:
        value = []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} должен быть branch_id или списком branch_id через запятую")
    result: list[int] = []
    for raw in value:
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(f"{name}: bool не является branch_id")
        try:
            number = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name}: некорректный branch_id {raw!r}") from exc
        if not np.isfinite(number) or not number.is_integer() or number < 0:
            raise ValueError(f"{name}: branch_id должны быть неотрицательными целыми числами")
        result.append(int(number))
    if len(result) != len(set(result)):
        raise ValueError(f"{name}: повторяющиеся branch_id")
    return result


def _validate_branch_correlation(parameters: Mapping[str, Any]) -> dict[str, Any]:
    source_ids = _normalise_branch_ids(parameters.get("source_branch_id", ""), name="source_branch_id")
    if len(source_ids) != 1:
        raise ValueError("Укажите ровно один исходный source_branch_id")
    partner_ids = _normalise_branch_ids(parameters.get("partner_branch_ids", ()), name="partner_branch_ids")
    if not partner_ids:
        raise ValueError("Укажите хотя бы один partner_branch_id")
    if len(partner_ids) > 8:
        raise ValueError("За один расчёт можно указать не более 8 ветвей-партнёров")
    if source_ids[0] in partner_ids:
        raise ValueError("Исходная ветвь не может быть указана среди партнёров")

    def finite_float(name: str, default: float) -> float:
        try:
            value = float(parameters.get(name, default))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} должен быть конечным числом") from exc
        if not np.isfinite(value):
            raise ValueError(f"{name} должен быть конечным числом")
        return value

    xy_tol = finite_float("xy_tolerance_px", 1.5)
    theta_tol = finite_float("theta_tolerance_arcsec", 45.0)
    margin = finite_float("assignment_margin", 0.20)
    if xy_tol <= 0.0 or theta_tol <= 0.0:
        raise ValueError("Допуски по X/Y и θ должны быть положительными")
    if not 0.0 <= margin < 1.0:
        raise ValueError("assignment_margin должен находиться в диапазоне [0, 1)")
    return {
        "source_branch_id": source_ids[0],
        "partner_branch_ids": partner_ids,
        "xy_tolerance_px": xy_tol,
        "theta_tolerance_arcsec": theta_tol,
        "assignment_margin": margin,
        "algorithm": "binary_3d_cross_correlation_float64_fft+directed_support+core_refinement_v2",
    }


def _branch_correlation_geometry_summary(catalog: Any, branch_ids: list[int]) -> list[dict[str, Any]]:
    """Small, auditable geometry summary used in success metadata and failures."""
    import pandas as pd

    required = {"branch_id", "peak_id", "theta_index", "x", "y"}
    if not hasattr(catalog, "columns") or not required.issubset(catalog.columns):
        return []
    summaries: list[dict[str, Any]] = []
    branch_values = catalog["branch_id"].to_numpy(dtype=np.int64, copy=False)
    for branch_id in branch_ids:
        subset = catalog.loc[branch_values == int(branch_id), ["theta_index", "y", "x"]]
        if subset.empty:
            summaries.append({"branch_id": int(branch_id), "event_count": 0})
            continue
        try:
            numeric = subset.apply(lambda column: pd.to_numeric(column, errors="coerce"))
            coords_float = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
            if (
                not np.isfinite(coords_float).all()
                or not np.equal(coords_float, np.rint(coords_float)).all()
            ):
                raise ValueError("non-finite or non-integer coordinates")
            coords = np.rint(coords_float).astype(np.int64)
        except (TypeError, ValueError, OverflowError):
            summaries.append({
                "branch_id": int(branch_id),
                "event_count": int(len(subset)),
                "geometry_status": "unavailable_invalid_coordinates",
            })
            continue
        low = coords.min(axis=0)
        high = coords.max(axis=0)
        shape = high - low + 1
        summaries.append({
            "branch_id": int(branch_id),
            "event_count": int(len(coords)),
            "occupied_voxel_count": int(np.unique(coords, axis=0).shape[0]),
            "bbox_theta_y_x": [int(v) for v in shape],
            "bbox_voxel_count": int(np.prod(shape.astype(object))),
        })
    return summaries


def _run_branch_correlation(
    inputs: Mapping[str, ArtifactBundle],
    parameters: Mapping[str, Any],
) -> OperationResult:
    import pandas as pd
    from roc_mcs.processing.branch_correlation import (
        BranchCorrelationConfig, correlate_branch_catalog,
    )

    parent = inputs["branches"]
    catalog = parent.tables.get("branch_catalog")
    if catalog is None:
        raise ValueError("В артефакте ветвей отсутствует branch_catalog")
    if "branch_id" not in catalog.columns:
        raise ValueError("В branch_catalog отсутствует столбец branch_id")
    branch_values = pd.to_numeric(catalog["branch_id"], errors="coerce").to_numpy(dtype=float)
    if (
        branch_values.size == 0
        or not np.all(np.isfinite(branch_values))
        or not np.all(branch_values == np.floor(branch_values))
        or np.any(branch_values < 0)
    ):
        raise ValueError("branch_catalog содержит пустые или некорректные branch_id")
    all_branch_ids = set(branch_values.astype(np.int64).tolist())
    from roc_mcs.peaks.branches import branch_analysis_mask
    inclusion_mask = branch_analysis_mask(catalog)
    if inclusion_mask.size != len(catalog):
        raise ValueError("Маска analysis_included не согласована с branch_catalog")
    analysis_catalog = catalog.loc[inclusion_mask].copy()
    analysis_values = pd.to_numeric(analysis_catalog["branch_id"], errors="coerce").to_numpy(dtype=float)
    available_branch_ids = set(analysis_values.astype(np.int64).tolist())
    requested_branch_ids = {
        int(parameters["source_branch_id"]),
        *(int(value) for value in parameters["partner_branch_ids"]),
    }
    excluded_requested = sorted((requested_branch_ids & all_branch_ids) - available_branch_ids)
    if excluded_requested:
        raise ValueError(
            f"Выбранные ветви branch_id: {excluded_requested} исключены из анализа порогом размера. "
            "Измените порог в исходном этапе определения ветвей либо выберите принятую ветвь."
        )
    if len(available_branch_ids) < 2:
        raise ValueError(
            "3D-кросс-корреляция требует как минимум две различные дифракционные "
            "ветви, принятые для анализа. Уменьшите порог размера в настройках "
            "этапа определения ветвей либо проверьте выбранный theta-gate."
        )
    missing_branch_ids = sorted(requested_branch_ids - all_branch_ids)
    if missing_branch_ids:
        raise ValueError(
            f"В выбранном branch_catalog отсутствуют branch_id: {missing_branch_ids}. "
            "Проверьте ID по подсказкам 3D-облака и убедитесь, что выбран тот же результат ветвей."
        )
    theta_step = parent.metadata.get("theta_index_step_arcsec")
    uniform_step = parent.metadata.get("theta_index_step_uniform")
    if uniform_step is False:
        raise ValueError(
            "3D-кросс-корреляция требует равномерную ось θ: постоянный сдвиг "
            "theta_index нельзя точно перевести в физический θ для неравномерной сетки. "
            "Проверьте метаданные исходного скана; алгоритм не будет подменять шаг усреднённым."
        )
    if uniform_step is not True:
        raise ValueError(
            "В артефакте ветвей отсутствуют метаданные равномерности оси θ. "
            "Повторно выполните поиск пиков/Fit и определение ветвей в текущей версии."
        )
    try:
        theta_step = float(theta_step)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "В артефакте ветвей нет корректного шага θ на один theta_index. "
            "Повторно выполните поиск пиков/Fit и определение ветвей в текущей версии."
        ) from exc
    if not np.isfinite(theta_step) or theta_step == 0.0:
        raise ValueError("В артефакте ветвей сохранён некорректный шаг θ на theta_index")
    selected_ids = [
        int(parameters["source_branch_id"]),
        *(int(value) for value in parameters["partner_branch_ids"]),
    ]
    geometry_summary = _branch_correlation_geometry_summary(analysis_catalog, selected_ids)
    try:
        result = correlate_branch_catalog(
            analysis_catalog,
            source_branch_id=parameters["source_branch_id"],
            partner_branch_ids=parameters["partner_branch_ids"],
            config=BranchCorrelationConfig(
                theta_step_arcsec=theta_step,
                xy_tolerance_px=parameters["xy_tolerance_px"],
                theta_tolerance_arcsec=parameters["theta_tolerance_arcsec"],
                assignment_margin=parameters["assignment_margin"],
            ),
        )
    except Exception as exc:
        # Preserve the original exception as the cause, but add the selected IDs
        # and branch geometry. This makes memory/shape/data failures actionable
        # from the workflow record without changing the numerical algorithm.
        detail = (
            f"Не удалось выполнить 3D-кросс-корреляцию: source_branch_id="
            f"{selected_ids[0]}, partner_branch_ids={selected_ids[1:]}. "
            f"Геометрия выбранных ветвей (theta_index, y, x): {geometry_summary}. "
            f"Причина: {type(exc).__name__}: {exc}"
        )
        raise RuntimeError(detail) from exc
    metadata = dict(parent.metadata)
    metadata.update({
        "operation": "3D diffraction-branch cross-correlation",
        "branch_correlation": dict(result.metadata),
        "parent_branch_algorithm": parent.metadata.get("branch_algorithm"),
        "parent_branch_count": parent.metadata.get("n_branches"),
        "parent_analysis_branch_count": parent.metadata.get("n_analysis_branches", parent.metadata.get("n_branches")),
        "parent_branch_selection": parent.metadata.get("branch_selection", {}),
        "parent_grid_id": parent.metadata.get("grid_id"),
        "theta_index_step_arcsec": theta_step,
        "theta_index_step_uniform": True,
        "theta_step_source": "parent_scan_axis_metadata",
        "branch_correlation_input_geometry": geometry_summary,
    })
    assigned = int(result.metadata["assigned_event_count"])
    ambiguous = int(result.metadata["ambiguous_event_count"])
    residual = int(result.metadata["residual_event_count"])
    return OperationResult(
        bundle=ArtifactBundle(
            tables={
                "branch_correlation_pairs": result.pairs,
                "branch_correlation_assignments": result.assignments,
                "branch_correlation_candidates": result.candidates,
            },
            metadata=metadata,
        ),
        output_ports=("branch_correlation",),
        summary=(
            f"3D-корреляция branch_id={parameters['source_branch_id']} с "
            f"{len(parameters['partner_branch_ids'])} партнёрами (шаг θ={theta_step:g}″/index): "
            f"назначено={assigned:,}; неоднозначно={ambiguous:,}; остаток={residual:,}."
        ),
    )



def _validate_kalpha_hkl(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a reproducible crystal Kα-doublet identification run."""
    model_id = str(parameters.get("crystal_model_id", "caf2_fluorite")).strip()
    from roc_mcs.theory.crystals import (
        get_crystal_model, unit_cell_volume_A3,
    )
    crystal_model = get_crystal_model(model_id)
    database_parameters = dict(crystal_model.unit_cell_parameters_A)
    database_angles = dict(crystal_model.unit_cell_angles_deg)

    def finite_float(value: Any, name: str, *, positive: bool = False) -> float:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} должен быть числом, не логическим значением")
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} должен быть конечным числом") from exc
        if not np.isfinite(result) or (positive and result <= 0.0):
            qualifier = "конечным положительным числом" if positive else "конечным числом"
            raise ValueError(f"{name} должен быть {qualifier}")
        return result

    raw_parameters = parameters.get("unit_cell_parameters_A")
    raw_angles = parameters.get("unit_cell_angles_deg")
    if raw_parameters is None:
        # Backward compatibility with old saved CaF2 operation parameters and
        # pre-editor workflow nodes. XrayLib nodes fall back to their own DB cell.
        cell_parameters = dict(database_parameters)
        if model_id == "caf2_fluorite":
            legacy_a = finite_float(parameters.get("lattice_a_A", 5.4635), "lattice_a_A", positive=True)
            cell_parameters = {"a": legacy_a, "b": legacy_a, "c": legacy_a}
    else:
        if not isinstance(raw_parameters, Mapping):
            raise ValueError("unit_cell_parameters_A должен быть словарём a/b/c")
        cell_parameters = {
            key: finite_float(raw_parameters.get(key), f"Параметр ячейки {key}", positive=True)
            for key in ("a", "b", "c")
        }

    if raw_angles is None:
        cell_angles = dict(database_angles)
    else:
        if not isinstance(raw_angles, Mapping):
            raise ValueError("unit_cell_angles_deg должен быть словарём alpha/beta/gamma")
        cell_angles = {
            key: finite_float(raw_angles.get(key), f"Угол ячейки {key}")
            for key in ("alpha", "beta", "gamma")
        }

    # Common metric validation is used for database-backed models. For the
    # built-in CaF2 model the cell remains cubic by construction.
    unit_cell_volume_A3(cell_parameters, cell_angles)
    if model_id == "caf2_fluorite":
        a = float(cell_parameters["a"])
        if not (
            np.isclose(cell_parameters["b"], a, rtol=0.0, atol=1e-10)
            and np.isclose(cell_parameters["c"], a, rtol=0.0, atol=1e-10)
            and all(np.isclose(cell_angles[key], 90.0, rtol=0.0, atol=1e-9)
                    for key in ("alpha", "beta", "gamma"))
        ):
            raise ValueError("Встроенная модель CaF₂ остаётся кубической: a=b=c, α=β=γ=90°")
    lattice_a = float(cell_parameters["a"])

    def positive_float(name: str, default: float) -> float:
        return finite_float(parameters.get(name, default), name, positive=True)

    lambda_1 = positive_float("lambda_ka1_A", 0.7093000)
    lambda_2 = positive_float("lambda_ka2_A", 0.7135900)
    if lambda_2 <= lambda_1:
        raise ValueError("Для Kα-дублета требуется λ(Kα2) > λ(Kα1)")
    max_index = _integer_parameter(parameters, "max_miller_index", 10)
    if not 1 <= max_index <= 30:
        raise ValueError("max_miller_index должен находиться в диапазоне 1–30")
    crystal_thickness = positive_float("crystal_thickness_m", 1e-5)
    include_crystalpy = parameters.get("include_crystalpy", False)
    if not isinstance(include_crystalpy, (bool, np.bool_)):
        raise ValueError("include_crystalpy должен быть логическим значением")
    return {
        "crystal_model_id": model_id, "crystal_model_label": str(crystal_model.display_name),
        "lattice_a_A": lattice_a,
        "unit_cell_parameters_A": cell_parameters,
        "unit_cell_angles_deg": cell_angles,
        "unit_cell_database_parameters_A": database_parameters,
        "unit_cell_database_angles_deg": database_angles,
        "unit_cell_overridden": (
            any(not np.isclose(cell_parameters[key], database_parameters[key], rtol=0.0, atol=1e-10)
                for key in ("a", "b", "c"))
            or any(not np.isclose(cell_angles[key], database_angles[key], rtol=0.0, atol=1e-9)
                   for key in ("alpha", "beta", "gamma"))
        ),
        "lambda_ka1_A": lambda_1, "lambda_ka2_A": lambda_2,
        "max_miller_index": max_index,
        "include_crystalpy": bool(include_crystalpy),
        "crystal_thickness_m": crystal_thickness,
        "algorithm": "kalpha_doublet_raw_peak_id_pairing+user_cell_metric_xraylib_basis_v3",
        "unit_cell_validation": (
            "positive_lengths_and_positive_definite_metric; no space_group_symmetry_constraint"
        ),
    }


def _run_kalpha_hkl(
    inputs: Mapping[str, ArtifactBundle],
    parameters: Mapping[str, Any],
) -> OperationResult:
    from roc_mcs.processing.kalpha_identification import (
        KAlphaIdentificationConfig, identify_kalpha_hkl,
    )

    branches = inputs["branches"]
    correlation = inputs["branch_correlation"]
    catalog = branches.tables.get("branch_catalog")
    if catalog is None:
        raise ValueError("В артефакте ветвей отсутствует branch_catalog")
    reflections, rejected, measurements, pair_stats, ranking, theory_meta = identify_kalpha_hkl(
        catalog, correlation.tables, branch_metadata=branches.metadata,
        config=KAlphaIdentificationConfig(
            crystal_model_id=parameters["crystal_model_id"],
            lattice_a_A=parameters["lattice_a_A"],
            unit_cell_parameters_A=parameters["unit_cell_parameters_A"],
            unit_cell_angles_deg=parameters["unit_cell_angles_deg"],
            lambda_ka1_A=parameters["lambda_ka1_A"],
            lambda_ka2_A=parameters["lambda_ka2_A"],
            max_miller_index=parameters["max_miller_index"],
            include_crystalpy=parameters["include_crystalpy"],
            crystal_thickness_m=parameters["crystal_thickness_m"],
        ),
    )
    metadata = {
        "operation": "Kα doublet / theoretical HKL identification",
        "algorithm": parameters["algorithm"],
        "theory": theory_meta,
        "branch_correlation_artifact_metadata": dict(correlation.metadata.get("branch_correlation", {})),
        "branch_artifact_metadata": {
            "grid_id": branches.metadata.get("grid_id"),
            "position_kind": branches.metadata.get("position_kind"),
            "theta_unit": branches.metadata.get("theta_unit"),
            "n_branches": branches.metadata.get("n_branches"),
        },
    }
    ready = int((pair_stats.get("identification_status", []) == "ready").sum()) if not pair_stats.empty else 0
    best_labels = [
        f"{row.pair_id}: {row.best_hkl} (ошибка {row.best_abs_difference_arcsec:.2f}″)"
        for row in pair_stats.itertuples(index=False)
        if getattr(row, "best_hkl", None) is not None and str(getattr(row, "best_hkl", "")) not in {"", "nan", "None"}
    ]
    summary = (
        f"HKL-идентификация Kα-дублета для {parameters['crystal_model_label']}: пар={len(pair_stats)}, "
        f"с достаточными назначениями={ready}, теоретических рефлексов={len(reflections)}. "
        + ("Ближайшие: " + "; ".join(best_labels[:4]) if best_labels else "Нет пар с достаточным числом принятых соответствий.")
    )
    return OperationResult(
        bundle=ArtifactBundle(
            tables={
                "hkl_theoretical_reflections": reflections,
                "hkl_bragg_rejected": rejected,
                "hkl_pair_measurements": measurements,
                "hkl_pair_statistics": pair_stats,
                "hkl_pair_ranking": ranking,
            },
            metadata=metadata,
        ),
        output_ports=("hkl_analysis",),
        summary=summary,
    )

def _grid_signature(parent_grid: str, operation_signature: str) -> str:
    import hashlib

    return hashlib.sha256(
        f"{parent_grid}|{operation_signature}".encode("utf-8")
    ).hexdigest()[:24]


def default_registry() -> OperationRegistry:
    """Реестр поддерживаемых операций первой интеграционной версии."""
    registry = OperationRegistry()
    registry.register(OperationSpec(
        operation_id="preprocess.detector_bad_pixels",
        label="Исключение битых пикселей детектора",
        description=(
            "Сохраняет исходные counts и исключает заданные detector-пиксели только "
            "через validity mask. Выполнять на исходной сетке до pooling."
        ),
        output_ports=("scan",),
        execute=_run_detector_bad_pixels,
        validate=_validate_detector_bad_pixels,
    ))
    registry.register(OperationSpec(
        operation_id="preprocess.pool",
        label="Пространственный pooling",
        description="Суммирование пространственных окон; ось θ не агрегируется.",
        output_ports=("scan",),
        execute=_run_pool,
        validate=_validate_pool,
    ))
    registry.register(OperationSpec(
        operation_id="preprocess.spikes",
        label="Обнаружение и маскирование спайков",
        description="Автоматический κ-fit, spike mask и отдельное interpolated представление.",
        output_ports=("spikes",),
        execute=_run_spikes,
        validate=_validate_spikes,
        reports_progress=True,
    ))
    registry.register(OperationSpec(
        operation_id="peaks.detect",
        label="Детектор пиков",
        description="Существующий build_peak_catalog с зафиксированной конфигурацией.",
        output_ports=("peaks",),
        execute=_run_peaks,
        validate=_validate_peaks,
        reports_progress=True,
    ))
    registry.register(OperationSpec(
        operation_id="fit.scan",
        label="Подгонка скана",
        description="Существующая fit_scan; явные ссылки на peak catalog и valid mask.",
        output_ports=("fit",),
        execute=_run_fit,
        validate=_validate_fit,
        reports_progress=True,
    ))
    registry.register(OperationSpec(
        operation_id="peaks.branches",
        label="Определение дифракционных ветвей",
        description=(
            "Группирует peak-events в пространственно связанные ветви по 4-связности "
            "и one-to-one соответствию соседних ROC-пиков в пределах theta_gate. "
            "Работает по детектированным или fitted-центрам."
        ),
        output_ports=("branches",),
        execute=_run_branches,
        validate=_validate_branches,
    ))
    registry.register(OperationSpec(
        operation_id="peaks.branch_correlation",
        label="3D-кросс-корреляция дифракционных ветвей",
        description=(
            "Регистрирует вручную выбранную исходную ветвь с одной или несколькими "
            "ветвями-партнёрами в (θ, Y, X), уточняет сдвиг и разделяет события "
            "на назначенные, неоднозначные и остаточные. Вход — принятый результат "
            "«Определение дифракционных ветвей»; исходные каталоги не изменяются."
        ),
        output_ports=("branch_correlation",),
        execute=_run_branch_correlation,
        validate=_validate_branch_correlation,
    ))
    registry.register(OperationSpec(
        operation_id="theory.identify_hkl",
        label="Теоретическая идентификация HKL по Kα-дублету",
        description=(
            "Сопоставляет исходные угловые разности Δθ принятых peak_id-пар "
            "с расчётными разделениями Kα1/Kα2 для заданных длин волн и выбранной кристаллической "
            "модели или материала из базы XrayLib. Результат — ранжирование по "
            "близости медианы, а не формальная вероятность; исходные артефакты неизменны."
        ),
        output_ports=("hkl_analysis",),
        execute=_run_kalpha_hkl,
        validate=_validate_kalpha_hkl,
        parameter_schema_version=2,
    ))
    return registry

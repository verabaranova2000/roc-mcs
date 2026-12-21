# Анализ результата Takagi–Taupin

Исходный NPZ: `C:\Users\Baranova Vera\Downloads\roc-mcs\results\takagi_taupin\riemann_result.npz`

**Численный статус:** `FAIL_ANALYTIC_REFERENCE`

## Сетка и связь

- Узлов: 2001 × 2001; ячеек: 2000 × 2000.
- Шаги: p = 1e-06 м, q = 1e-06 м.
- |G| = 1.96163e+11 м⁻².
- G̃_cell = |G|pq/4 = 0.0490408.
- Длина связи 1/√|G| = 2.25783e-06 м.
- Доля валидных узлов: 62.519%.
- Реальная валидная область FEM: s0 ≤ 0.002 м; sh ≤ 0.00125 м.
- Масштаб при оси s0 по первой валидной строке: 4.07824e-09 м (p / scale = 245.204).
- Масштаб при оси sh по первой валидной колонке: 2.5489e-09 м (q / scale = 392.326).

## Деформационный коэффициент

- max |Wψ| = 4.1211e-08 м⁻¹.
- max |p Wψ/2| = 2.06055e-14.
- Считать W пренебрежимо малым для аналитического теста: True.

## Аналитическая проверка идеального предела

Для практически нулевого W сравнение выполнено с `J0(2√(G s0 sh))`:
- max ошибка: 1.29596.
- RMS ошибка: 0.235839.
- относительная L2 ошибка: 5.05893.
- max |v| (численно): 1.
- max |J0| (в валидной области): 1.
- квантили |ошибки| (p50/p90/p95/p99): [0.028804866777525685, 0.09555837897746358, 0.8964509482836391, 1.0503865877241059].
- доля узлов с |ошибкой| > допуска: 77.937%.
- точка максимальной ошибки: s0=1e-06 м, sh=6.3e-05 м.
- численное/аналитическое значение в этой точке: -0.995876+-2.28927e-17i / 0.300081.
- критерий max ошибки ≤ 0.01: **НЕ ПРОЙДЕН**.

Сравнение: `riemann_vs_ideal_reference.png`.

## Проверка согласованности геометрии Брэгга

- Статус: `WARNING_INCONSISTENT`.
- θ из направлений лучей: 0.32175055 рад.
- θ из конфигурации: 0.2 рад.
- |H_config| / |k(s_h−s_0)|: 0.35699443.
- |cos(angle(H, Δk))|: 0.31622777.

## Автоматические предупреждения

- The first s0 cell is wider than the near-axis scale computed from the valid FEM-backed first s0 row.
- The first sh cell is wider than the near-axis scale computed from the valid FEM-backed first sh column.
- The numerical Riemann map fails the exact constant-coefficient J0 reference; do not interpret this run quantitatively.
- Configured Bragg angle is inconsistent with half the angle between the two propagation directions.
- Configured |H| is inconsistent with the wavevector difference k*(s_h-s_0).
- Configured H direction is not collinear (up to sign) with k*(s_h-s_0).

## Правильная интерпретация

Этот NPZ содержит функцию Римана Carvalho–Epelboin `v(P,Q)` и коэффициент `Wψ`. Он **не содержит** интенсивность на детекторе.
Даже при успешном завершении процесса численное решение нельзя считать количественно достоверным, если аналитический предел не пройден или геометрия Брэгга не согласована.

# Phase 6. Wave64 в графических стадиях

В Gen9 `ID3D12PipelineState::IsWave32` читает флаг пакета Compute PSO. Заголовок ограничивает вызов Compute PSO. Размер wave задаёт область lane reads и масок активных полос. В Windows диапазон `WaveLaneCountMin/Max` описывает возможности адаптера. На Windows DXC 1.9.2602.17 атрибут `WaveSize(64)` отклонили PS, VS, GS и MS для всех проверенных профилей SM 6.6–6.9. Контрольные Compute-компиляции прошли для всех четырёх профилей. [Gen9 ABI](<D:/Projects/Microsoft GDK/261000/xbox/include/gen9/d3d12_xs.h:18364>) · [Windows Wave Size](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_WaveSize.html) · [Квалификация Radeon и WARP](WAVE-QUALIFICATION.md).

| Стадия | Уникальных Wave64 | Открытый контракт |
|---|---:|---|
| PS | 10 946 | Чтения между полосами и waterfall зависят от состава wave. Для quad-local пути требуется сохранять идентичность quad, helper lanes, производные и состояние после discard. |
| MS | 8 765 | Явные индексы потоков дают адресацию полос. Обмен требует доказанной точки участия всей группы или отдельной трансформации управления. Все 73 шейдера с fixed-lane reads используют группы 128 потоков. Ни один такой read не находится в префиксе до первого перехода и изменения EXEC. |
| VS | 2 193 | Открыты общие first-active-lane, lane reads и waterfall при различной упаковке vertex invocations. |
| GS | 195 | Связанные ES и GS обмениваются данными через LDS. Анализ ES встречает косвенный переход. Требуются проверка handoff, соответствие примитивов и доказательство порядка выходов. |

Таблица считает уникальные контейнеры. Отдельные строки ES в ISA-отчёте относятся к связанной паре ES/GS. Счётчики инструкций статические. [Корпус](../../../xorcist-data/evidence/runs/phase6-shader-corpus-audit/stage-summary.tsv) · [Операции по стадиям](../../../xorcist-data/evidence/runs/phase6-shader-corpus-audit/gdkx/graphics-wave64/stage-operation-rows.tsv) · [PIX, позиции mesh reads](../../../xorcist-data/evidence/runs/phase6-shader-corpus-audit/gdkx/graphics-wave64/mesh-readlane-site-census.tsv).

## Реализованный контракт MeshGroup

Оригинальный Scarlett DXC 261000 в синтетическом MS 6.6 на 128 потоков выставляет полный EXEC и читает `v5` через `v_readfirstlane_b32` для получения входа, вычисленного из `SV_GroupID.x`. Xorcist уже материализует этот вход как `GroupID.x * guest stride`. Lowering берёт это значение напрямую в начальном блоке Wave64 при полном EXEC, отсутствии guard и чтении исходного SSA input `MeshGroup`. Затронута одна операция в каждом из 8 765 исходных Wave64 mesh-контейнеров. Все 8 765 совпадений установлены по ISA, IR и ABI, проверка полного исполнения этих контейнеров остаётся открытой. [Оригинальный Scarlett DXC](../../../xorcist-data/evidence/runs/phase6-shader-corpus-audit/gdkx/graphics-wave64/gen9-mesh-group-origin.log) · [Lowering](../../crates/xorcist-shader/src/emit/lower.rs) · [Census](../../../xorcist-data/evidence/runs/phase6-shader-corpus-audit/gdkx/graphics-wave64/mesh-group-census-summary.json).

Дифференциальная проверка вычисляет ожидаемый результат через условие `GroupID.x == 1`. На RTX 4080 SUPER и WARP каждый из пяти fixture отрисовал все 256 ожидаемых RGBA-значений, включая Wave64 с 64 и 128 потоками. DXIL проверен валидатором. В двух Wave64 fixture сохранены исходные strides 64 и 128, вызова `waveReadLaneFirst` для чтения group input нет. [Тесты](../../crates/xorcist-shader/src/emit/mod.rs) · [Журнал RTX и WARP](../../../xorcist-data/evidence/runs/phase6-shader-corpus-audit/gdkx/graphics-wave64/mesh-group-native-regression.log).

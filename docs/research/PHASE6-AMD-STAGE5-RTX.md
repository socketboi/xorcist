# AMD Stage 5 на RTX

Воспроизводимые исходники и отчёты AMD перенесены из `f1e2ca5b`. Четыре исходных коммита — `c44e35e3`, `2ca0d7ef`, `453b4e5f` и `f1e2ca5b`. Стенд NVIDIA использовал RTX 4080 SUPER, драйвер 32.0.16.2140, Windows 11 build 26300 и DXC 1.9.2602.17. [Исходники пробы](../../scripts/dxr-probe) · [Измерения AMD](../amd-stage5-nvidia-acceptance.md)

## Predication

| Стенд | Неверные результаты | Ошибки независимого чтения предиката | GPU Upload Heap |
|---|---:|---:|---|
| RTX 4080 SUPER | 0 / 3360 | 0 / 3360 | Недоступен |
| WARP, стенд NVIDIA | 0 / 4320 | 0 / 4320 | Доступен |
| Radeon 780M, Stage 5 | 560 / 4320 | 0 / 4320 | Доступен |

RTX и WARP на стенде NVIDIA получили один и тот же `PredicateMatrix.dxil` с SHA-256 `801711b13c75359867d2a78ea0d188df6b1d62dbf2be10d73578c3e3af6dec43`. AMD использовал тот же тест и DXC 1.8.2502.11. Байтовое равенство с DXIL на Radeon не подтверждено. На RTX прошли и свежие, и повторно исполняемые списки с изменяемыми предикатами. Radeon дал ошибки только при повторном исполнении Compute. [Контроль AMD](../amd-stage5-predication.md) · [Команда и хеши RTX](../../../xorcist-data/evidence/runs/phase6-amd-stage5-rtx/predicate-rtx/command.json) · [Команда и хеши WARP](../../../xorcist-data/evidence/runs/phase6-amd-stage5-rtx/predicate-warp/command.json)

Срез RTX для Compute, DEFAULT-UAV и двух flights. Первые пять samples исключены. Каждая строка содержит 70 наблюдений. Значения p50 / p95 / p99 приведены в мкс. GPU timestamps округляются шагом около 1,024 мкс.

| Операция | Запись списка | CPU recording | CPU submit | GPU timestamps |
|---|---|---|---|---|
| Dispatch | Повторное исполнение | 0 / 0 / 0 | 8,4 / 10,6 / 15,2 | 0 / 1,024 / 1,024 |
| Dispatch | Свежая запись | 72,1 / 80,0 / 94,9 | 16,3 / 17,8 / 20,7 | 0 / 1,024 / 1,024 |
| CopyBufferRegion | Повторное исполнение | 0 / 0 / 0 | 8,2 / 10,4 / 12,3 | 1,024 / 2,048 / 2,048 |
| CopyBufferRegion | Свежая запись | 71,8 / 79,5 / 100,8 | 16,2 / 18,5 / 21,4 | 1,024 / 2,048 / 3,072 |

Это самостоятельный D3D12-тест. В нём отсутствуют замеры Xorcist ledger, PCIe traffic, VRAM residency, lock contention и межочередного перекрытия. [Наблюдения RTX](../../../xorcist-data/evidence/runs/phase6-amd-stage5-rtx/predicate-rtx/predication.jsonl)

## DXR и Wave

| Стенд | Triangle explicit | Triangle observe | Procedural origin | Frontier32 | Frontier64 |
|---|---:|---:|---:|---|---|
| RTX, каждый из `-O3` / `-Od` | 0 / 86 | 0 / 86 | 0 / 36 | 512 / 512 полос совпали | Недоступен |
| WARP, каждый из `-O3` / `-Od` | 34 / 86 | 34 / 86 | 0 / 36 | Недоступен | Недоступен |
| Radeon, Stage 5 | 32 / 86 | 26 / 86 | 28 / 36 | 512 / 512 полос совпали | 512 / 512 полос совпали |

Первые три столбца содержат число несовпадений. На RTX дополнительно прошёл исходный Wave32 с 512 полосами на профиль. Frontier32 сохранил результаты 63 полей на полосу между профилями. Возможности RTX указывают минимальную и максимальную ширину 32. Проба подтверждает D3D12 Wave32 и проверенный DXR workload. Эквивалентность lowered Wave64 в Xorcist остаётся открытой. На этих результатах общая поправка координат или отключение predication не основаны. [Отчёт AMD по extents](../amd-stage5-dxr.md) · [Отчёт AMD по Wave](../amd-stage5-wave64.md) · [Парный readback RTX](../../../xorcist-data/evidence/runs/phase6-amd-stage5-wave-runner-rtx/ab.json)

## Источники Xbox BVH 261000

- Оригинальный offline builder строит BLAS. Документация описывает Embree и привязку offline BVH к версии GDK. Получение сериализованного BLAS и offline RTPSO Microsoft показывает в образце OfflineRT. Его исходники отсутствуют в проверенном дереве установленного SDK. [BVH builders](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/documentation/GDKDocumentationMarkdown/features/graphics/newfeatures/raytracing/rt-bvhbuilders.md:20>) · [Offline RTPSO](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/documentation/GDKDocumentationMarkdown/features/graphics/newfeatures/raytracing/rt-offlinertpso.md:14>)
- `XGBVHComputer` проверяет сериализацию, выравнивание на 256 байт и версию SDK. CPU-декомпрессор принимает сведения о геометрии, а `ValidateDecompressedBVH` принимает готовый оригинал и результат декомпрессии. GPU-декомпрессия недоступна в desktop XG. В опубликованном интерфейсе отсутствует build. [Gen9 ABI](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/xg_xs.h:1017>) · [Отрицательная проверка Stage 4](../../../xorcist-data/evidence/runs/phase6-amd-stage4-rtx/gdkx-oracle/sdk-smoke.log)
- `BuildRaytracingAccelerationStructureFromCanonicalBVH` доступен в командном списке Xbox Series. Установленный `PhSO_xs.exe /?` перечисляет профили graphics, compute и mesh. Исследованные публичные точки входа desktop `xdxrofflinebvh.dll` включают Embree. Документированная точка получения сериализованного Xbox BLAS для этих инструментов пока не установлена. [Gen9 canonical build](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/documentation/GDKDocumentationMarkdown/gc/reference/graphics/d3d12_xs/interfaces/ID3D12GraphicsCommandList4/methods/id3d12graphicscommandlist4_buildraytracingaccelerationstructurefromcanonicalbvh.md:13>)
- Оригинальный CPU ShortStack исполнил синтетические in-memory Xbox BLAS и TLAS. Проверены семь лучей со смещённым экземпляром, включая hit/miss, маску, candidate без commit, barycentrics, primitive ID и candidate/committed `ObjectRayOrigin`. Desktop `XGBVHComputer::ValidateDecompressedBVH` вернул `S_OK` для копии BLAS и `S_FALSE` после изменения одной вершины. Режимы MSVC `/O2` и `/Od` дали одинаковый результат. Два луча по процедурному AABB со смещённым экземпляром дали по одному candidate. С явным commit получен процедурный hit с заданным t, без commit сохранился miss. Оба режима проверили primitive ID и object-space origin при ненулевом TMin. Положительная проверка сериализации, декомпрессии Xbox blob и физической Xbox остаётся открытой. [Gen9 CPU traversal](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/XDXRStandaloneTraverseShortStackCPU.hlsli:6689>) · [Эталонные входы](../../scripts/dxr-probe/gdkx-cpu-traversal.cpp) · [Журнал CPU и XG](../../../xorcist-data/evidence/runs/phase6-amd-stage5-rtx/gdkx-cpu-procedural-verified/traversal-O2.log)
- Для пары с Windows DXR оригинальный CPU ShortStack получил ту же геометрию, identity transform и сетку из 86 лучей на режим. В commit и observe результат CPU расходится со строгой границей RTX в 18 случаях на режим. Во всех 18 случаях `t == TMin`. Обе пробы исключили `t == TMax`. Это наблюдение о CPU oracle и RTX для данного входа. Для общей трансляции нужны отдельные проверки исходного Gen9 GPU traversal и процедурных hit. [CPU проверка границы](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/XDXRStandaloneTraverseShortStackCPU.hlsli:6603>) · [RTX explicit](../../../xorcist-data/evidence/runs/phase6-amd-stage5-rtx/rtx-triangle-O3.jsonl) · [RTX observe](../../../xorcist-data/evidence/runs/phase6-amd-stage5-rtx/rtx-triangle-observe-O3.jsonl)

`scripts/dxr-probe/run-gdkx-cpu.ps1 -ReportDirectory <external-directory>` компилирует и проверяет оба профиля с локальной установкой GDKX 261000. Репозиторий содержит тестовый код и синтетические входы. Заголовки, библиотека и бинарники пробы остаются локальными.

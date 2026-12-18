# AMD Stage 7 на RTX

Исходники диагностик и экспериментального lowering перенесены из `ad912c13` с сохранением авторства. Для эксперимента использованы RTX 4080 SUPER, Windows SDK 26100 и DXC 1.9.2602.17. RTX и WARP получали одни и те же бинарники Windows DXIL. В отчёте AMD зафиксирован DXC 1.8.2502.11. Байтовое равенство с DXIL, исполненным на Radeon, остаётся непроверенным. [Отчёт AMD](../amd-stage7-dxr.md) · [Команда и хеши mapped texture](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/rtx-mapped/command.json)

## Physical aliasing

Старый путь наследования D32 сравнивал отсортированное множество физических страниц. Два ресурса с переставленными тайлами могли получить одинаковый footprint для этого сравнения. Resource Ledger сохраняет прежний набор страниц для поиска конфликтов и теперь получает ещё упорядоченное описание из того же плана `UpdateTileMappings`. Копирование полного DSV допускается только при той же привязке каждого тайла к физической странице того же поколения секции, без приватных тайлов, и при совпадающем guest layout. Для частично пересекающихся несовместимых ресурсов требуется публикация физических байтов в guest layout с сохранением соседних диапазонов. Этот маршрут, writable depth BatchX и общий writable texture Shadow остаются открытыми. [Gen9 XG ABI](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/xg_xs.h:795>) · [План Windows mappings](../../crates/xorcist-gpu/src/alias_rt/gpu_tiles.rs) · [Runtime](../../crates/xorcist-gpu/src/alias_rt.rs) · [Регрессии](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/alias-tests.log)

## DXR snapshot и callback

| Стенд | Explicit triangle | Observe triangle | Procedural origin |
|---|---:|---:|---:|
| RTX, каждый профиль `-O3` / `-Od` | 0 / 86 | 0 / 86 | 0 / 36 |
| WARP, каждый профиль `-O3` / `-Od` | 34 / 86 | 34 / 86 | 0 / 36 |
| Radeon, Stage 7 | 26 / 86 | 26 / 86 | 0 / 36 |

Таблица содержит количество несовпадений с эталоном Windows-пробы. На RTX и WARP фактические слова каждого из трёх Snapshot-тестов совпали между профилями компиляции. [RTX](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/rtx-SnapshotTriangle-O3.jsonl) · [WARP](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/warp-SnapshotTriangle-O3.jsonl)

В оригинальном CPU ShortStack добавлена синтетическая сцена с двумя nonopaque треугольниками. Она дала callback для primitive 37 при `t=2`, затем для primitive 38 при `t=4`. Первый кандидат пропущен, второй записан как committed. Снимок первого кандидата дал бы неверное значение даже при успешном native commit. Повторяемые результаты `/O2` и `/Od` подтверждают последовательность этой сцены. Для lowering нужны отдельные SSA-значения кандидата и commit с версией состояния конкретного query. Граничный результат прошлого парного теста остаётся прежним. Gen9 CPU принимает `t == TMin` в 18 из 86 строк, где RTX отвергает попадание. Сохранение SSA-значений после Proceed оставляет это различие без изменений, поскольку отсутствующий кандидат не появляется в SSA. Сериализованный Xbox blob, проверка DecompressBVH и соответствие физической Xbox остаются открытыми. [Локальный исходный контракт ShortStack](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/XDXRStandaloneTraverseShortStackCPU.hlsli:6603>) · [Входы](../../scripts/dxr-probe/gdkx-cpu-traversal.cpp) · [Журнал эталона](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/gdkx-callback/traversal-O2.log)

## Shader CFG и mapped texture

RTX исполнила paired baseline и paired selective с проверкой 192 слов на каждом из 65 Dispatch на вариант. Native Wave64 прошёл DXIL validation и недоступен для исполнения на RTX. Selective расширил две области вместо трёх и убрал три завершающих fence, сохранив fence публикации. GPU p50 / p95 / p99 после пяти прогревочных Dispatch составили 3,072 / 6,144 / 7,168 мкс для paired baseline и 3,072 / 6,144 / 6,144 мкс для selective. Один прогон с квантованием около 1,024 мкс не устанавливает ускорение. Production pipeline сохраняет прежний путь. Эксперимент отклоняет lifted RayQuery с неподтверждённым callback schedule. [Измерение и результат refusal](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/isa-rtx.log) · [Проверка контура](../../crates/xorcist-shader/src/emit/wave_cfg.rs)

Mapped texture probe дал 160 / 160 корректных результатов на RTX и WARP. Проверены изменения шести texels и сохранность соседних subresources после ремапа и двух flights. На Radeon прежний mutable predication replay дал 29 / 40 неверных payload, три альтернативных маршрута прошли. Для RTX режим ExecuteIndirect занял 13,312 мкс по медиане, прочие варианты оказались у разрешения таймера. Это данные отдельного D3D12-теста. Для обобщения на writable textures в Xorcist остаются guest layout, право записи backing и fenced lifetime. [RTX](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/rtx-mapped/ab.json) · [WARP](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/warp-mapped/ab.json) · [Radeon](../amd-stage7-predication.md)

На RTX после исключения первых пяти samples использовано по 30 наблюдений на вариант. Время дано в мкс, p50 / p95 / p99.

| Вариант | CPU recording | CPU submit | GPU consumer |
|---|---|---|---|
| Replay | 0 / 0 / 0 | 0,7 / 1,1 / 1,2 | 0 / 1,024 / 1,024 |
| Fresh | 141,1 / 167,6 / 173,9 | 1,3 / 1,6 / 2,0 | 0 / 1,024 / 1,024 |
| Shader guard | 0 / 0 / 0 | 0,6 / 1,2 / 1,2 | 0 / 1,024 / 1,024 |
| ExecuteIndirect | 0 / 0 / 0 | 0,6 / 1,1 / 1,2 | 13,312 / 15,360 / 15,360 |

Таблица не включает подготовку Direct producer, remap, readback и часть ожиданий. PCIe traffic, per-process VRAM и queue overlap отдельной пробы в этих числах отсутствуют. [Необработанные наблюдения RTX](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/rtx-mapped/predication.jsonl)

Отдельный захват mapped texture без debug layer через Nsight Systems подтвердил отсутствие пересечений Direct/Compute в 343 валидных интервалах данного прогона. Окно GPU длилось 97,702 мс, объединение видимых GPU-интервалов процесса заняло 5,527 мс. Исключено одно невалидное событие. DX12 API содержит 184 регистрации `SetEventOnCompletion`. Эти регистрации не дают длительность ожидания потока. Проба включает readback для проверки и не измеряет загрузку всей видеокарты. [Сводка Nsight](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/mapped-texture-nsight-summary.json)

## Регрессии runtime

- Финальный `xorcist-gpu` с diagnostics дал 1697 PASS, 0 FAIL, 130 ignored. Отдельно прошли 36 alias-тестов, пять аппаратных Depth Twin и штатный native replay на Direct/Compute/Copy. Native replay сверил 256 байт после Compute producer и Direct ExecuteIndirect. [GPU suite](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/gpu-regression-final.log) · [Явные аппаратные прогоны](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/diagnostic-final.log)
- Portable hardware selection на свежих GPU/HLE test binaries дала 30 PASS и 1 UNSUPPORTED. Единственный UNSUPPORTED относится к нативной Wave64. [Результаты RTX](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/runtime-rtx/results.json)
- Отдельный проход подтвердил три volatile texture cases, которые расходились на Radeon, а также обычный ExecuteIndirect с двумя flights, ремапами и раздельной сверкой выходов в 1 МиБ. Эта нагрузка не подтверждает преобразуемые root arguments. [Точечный прогон](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/runtime-targeted.log)
- `emit::wave64_tests` дал 50 PASS, 0 FAIL, 4 ignored. Новый аппаратный CFG-тест и отказ для цикла без выхода дополнительно запущены явно. Полный workspace suite этой ревизии в этом отчёте не заявлен. [Регрессии Wave](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/shader-wave-regression.log) · [CFG](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/isa-rtx.log)

## BLAS/TLAS под нагрузкой

Отдельный AMD AS stress на RTX сверил 400 из 400 traversal для каждого профиля DXIL. Compute продвинулся при закрытом Direct gate в 13 epochs на профиль. Ещё в 12 epochs gate был снят до выдачи Compute. Физическое перекрытие в этой пробе не измерено. После выделения 512 МиБ нагрузочных буферов и построения AS замер DXGI показал 634 077 184 байт local usage при бюджете 16 021 192 704 байта. После освобождения ресурсов local usage составил 96 944 128 байт. Проба включает явный eviction/restore и не моделирует системное вытеснение у границы бюджета. [Методика AMD](../amd-stage6-as-stress.md) · [Актуальные наблюдения RTX](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/rtx-as-stress-O3.jsonl)

| Профиль | Build p50 / p95 / p99 | Update p50 / p95 / p99 | Traversal p50 / p95 / p99 |
|---|---|---|---|
| `-O3` | 576,896 / 609,568 / 609,568 | 194,496 / 210,112 / 210,112 | 31,744 / 33,504 / 33,696 |
| `-Od` | 574,592 / 587,840 / 587,840 | 198,464 / 206,016 / 206,016 | 32,544 / 33,664 / 33,664 |

Значения в мкс. Build и update охватывают партии из восьми пар BLAS/TLAS. Для traversal использованы средние значения каждого epoch. Запуск проверяет native residency и lifetime в синтетике. Production lifecycle для guest remap, refit и удержания всех версий TLAS остаётся открытым. [RTX `-Od`](../../../xorcist-data/evidence/runs/phase6-amd-stage7-rtx/rtx-as-stress-Od.jsonl)

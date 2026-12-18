# Измерение критического пути gameplay

Продолжение от `8f9e5778`. Этот этап заканчивает поиск синтетических NPU-нагрузок и оставляет инструменты для измерения реального кадра. Baseline и захваты привязаны к одному seed и одному маршруту. Основной графический runtime использует прежние пути. [Дифференциал и результаты NPU](NPU-SUBGRAPH-RD.md)

## Radeon 780M и RTX 4080 SUPER

Передать один и тот же diagnostics `xorcist.exe`, один title build и исходный каталог данных `Seed` с сохранением перед управляемым gameplay. На обеих машинах используется Series X, 1440p, ограничение 1000 FPS, DLSS off, штатный RT, исходный состав проходов и Frame Generation off. Пресет использует одинаковый сценарий ввода с движением и разворотами, прогрев 15 секунд и окно 60 секунд. Выход, копия сохранения, настройки и кеш остаются вне Git. Скрипт записывает SHA‑256 бинарников и файлов seed, параметры маршрута, версии драйвера и ОС, оборудование и фактически использованные runtime switches. [Раннер](../../scripts/npu-research/gameplay_bench.ps1) · [Общий запуск gameplay](../../scripts/bench.ps1)

```powershell
$params = @{
    Adapter = 'Radeon780M'                 # На втором стенде RTX4080SUPER
    Runtime = 'E:\bench\bin\xorcist.exe'
    Title = 'E:\title\game.exe'
    Seed = 'E:\bench\seed-data'
    EvidenceRoot = 'E:\bench\evidence'
    CacheRoot = 'E:\bench-cache'
    Replicates = 3
}
& .\scripts\npu-research\gameplay_bench.ps1 @params
& .\scripts\npu-research\gameplay_bench.ps1 @params -Run -StandApproved
```

Первый вызов проверяет пути и выводит манифест без запуска. Второй выполняется только в согласованное окно. Проверка процессов и общий research mutex защищают от известных локальных запусков. Окно остаётся занятым до полного завершения серии. Если gameplay на профиле не стартует, появляются пропущенные команды, потерянные строки, неполное окно, неожиданные статусы Present или расходятся подтверждённые настройки, результаты сохраняются с причиной отказа. Изолированные `home` и конфиг не используют пользовательские F1-настройки.

Сначала провести отдельный прогрев shader и PSO cache на каждом адаптере. Пометить холодную серию и хранить её отдельно. Для Baseline выполнить три A/A и записать median по прогонам, p50/p95/p99 интервалов реальных Present, пропущенные команды и состояние памяти. `rendered_fps` считается по числу принятых интервалов и их общей длительности. `present.csv` фиксирует возврат host Present, а не момент сканирования дисплеем. Для оценки вывода на экран отдельно сохранить PresentMon или DXGI/ETW с PID и swapchain. Оставить одинаковый режим вывода и драйверные ограничения. Подтвердить по кадрам или внешним маркерам, что маршрут дал сопоставимые позиции и повороты камеры, особенно при низком FPS. Запись ввода по времени сама по себе этого не устанавливает. Состояние `eligible` в автоматическом отчёте относится к целостности измерения, а визуальную сопоставимость проверяет оператор. [Семантика Present CSV](../../crates/xorcist-gpu/src/bench.rs) · [PresentMon](https://github.com/GameTechDev/PresentMon)

## Timestamps проходов и шейдеров

| Источник | Область применения | Что сохранять |
|---|---|---|
| Baseline и `XORCIST_CARD_METER` | Низкая стоимость наблюдения, нормальная отправка, GPU-суммы list/sync/check. Значения приходят позднее, их граница чтения указана в `card_read_upto_present` | `present.csv` и обычный лог. Границу списков хранить как окно, без назначения отдельному кадру по номеру строки |
| `-Mode Passes` и `XORCIST_CARD_METER_PIPELINES=1` | Timestamp интервал от PSO binding до следующей границы и агрегат `card program`. Подходит для отбора дорогих групп команд | Имя PSO и стадии, список и число binding/dispatch, интервал агрегации. При выводе только верхних строк пропуск хеша означает неизвестную стоимость |
| `-Mode Commands` и `XORCIST_GPU_TIMES=1` | Diagnostics timestamps команд при сохранении группировки отправки. Отдельный `XORCIST_GPU_TIMING=1` меняет отправку и пригоден для исследования дорогой команды в изоляции | Guest hash и stage, PSO, Direct/Compute/Copy, submission, list, ordinal, параметры indirect, границы timestamp. Интервал команды при соседних draw не является временем отдельной стадии шейдера |
| PIX **Timing Capture** | CPU threads, queue packets, GPU timelines, waits, CPU samples, file I/O и residency. Позволяет оценить реальное перекрытие на графическом и вычислительном движках при наличии данных драйвера | Захват с включённым GPU Timings и выбранными CPU/Residency/File I/O. Закрепить API Queues, открыть развёрнутые GPU интервалы, перенести Range Details для небольшого окна и сохранить источник каждого интервала |
| Полный `xorcist replay` или PIX GPU Capture | Разбор состояния и конкретного PSO, измерение на воспроизведённом workload, точная сверка вывода. Replay GPU Capture может сериализовать очереди | `notes.txt`, `--verify-queue-trace`, исходный hash/PSO и координаты команды, результаты `--timing detailed`, известный хеш изображения и актуальных ресурсов. Очерёдность и перекрытие сверять по живому Timing Capture |

При отборе команд сначала связать `present`/`pace_frame` с файлом `frame-*-ops.txt`, затем stage и исходный hash с binding и точным порядком в данном списке. Идентификаторы объектов действуют только в данном процессе. В DXR отдельно учитывать `BuildRaytracingAccelerationStructure`/обновление, барьер видимости, `DispatchRays` и RayQuery внутри draw/dispatch. Последний атрибутируется содержащему проходу, пока нет отдельного доказательства стоимости. Для A/B самого профилировщика сравнить одинаковый маршрут в Baseline и Passes/Commands. Измерять сбор отдельных captures в отдельном проходе, так как recorder сам дренирует очереди. [Card meter](../../crates/xorcist-gpu/src/cardmeter.rs) · [Режимы timing](../../crates/xorcist-gpu/src/host.rs:3645) · [Replay](../replay.md) · [PIX Timing Capture](https://devblogs.microsoft.com/pix/timing-captures-new/) · [Тайминг PIX GPU Capture](https://learn.microsoft.com/en-us/windows/pix/gpu-captures/collect-timing-data)

При наличии сырых D3D12 ticks взять `GetTimestampFrequency` и как минимум две пары `GetClockCalibration` **на каждой очереди** вокруг окна, измерить погрешность привязки и проверить её на промежуточных парах или соседних окнах. Timestamp query в D3D12 отмечает завершение предшествующей работы. Для Direct/Compute используется `TIMESTAMP`, для Copy проверяется `CopyQueueTimestampQueriesSupported` и нужен `COPY_QUEUE_TIMESTAMP`. Прочитать результат Resolve после fence. Если Copy timestamps отсутствуют, оставить области Copy неизвестными или использовать подтверждённые интервалы из live trace. CPU submit/wait задаёт зависимости и границы, но его длительность не является временем исполнения Copy. Ни readback, ни опрос fence не должны добавлять ожидание в рабочий gameplay ради тайминга. [D3D12 timing](https://learn.microsoft.com/en-us/windows/win32/direct3d12/timing) · [Синхронизация движков](https://learn.microsoft.com/en-us/windows/win32/direct3d12/user-mode-heap-synchronization)

## Офлайн-граф кадра

`frame_path.py` принимает нормализованный JSON. Данные могут быть уже в микросекундах единой QPC-шкалы (`clock: "qpc-us"`) или в сырых ticks (`clock: "qpc-ticks"`). Экспорт PIX Range Details и журналы графа требуют явного сведения. Абсолютный QPC не выводится из даты в логе, а из статистики card meter не восстанавливаются индивидуальные интервалы. Самостоятельного извлечения полного DAG из ETL или файлов PIX в текущей версии нет. [Анализатор](../../scripts/npu-research/frame_path.py)

1. Выбрать реальный Present и включить предшествующую работу предыдущих кадров, если зависимости проходят через границу. `origin_qpc` ставить перед самым ранним событием окна. `present_ms` тогда измеряет время от начала выбранного графа. Метрика FPS берётся из отдельных интервалов Present.
2. Собрать события `cpu`, `gpu`, `copy`, `compute`, `dxr`, `residency`, `streaming`, `sync` и `present`. `kind` обозначает выполняемую работу, `lane` — конкретный поток CPU либо очередь с идентичностью устройства. Указать `depends` для передачи ресурсов и завершившихся fences. Пример цепочки — CPU I/O → готовность MakeResident/EnqueueMakeResident → Copy → Compute → Direct draw → Present. Запись API `EnqueueMakeResident` и готовность fence отмечаются отдельно. Для `serial_lanes` передавать только доказанный порядок **неперекрывающихся** блоков. Внутреннее перекрытие команд одного списка не заменяется искусственными последовательными рёбрами.
3. Для wait сохранить идентичность fence, значение, `arrival`, `signal` и `resume`. Arrival и Signal представлены событиями, на которые явно зависит Resume. Длительность известного ожидания не добавляется поверх времени производителя. `release_us` и `release_qpc` задают независимое внешнее разрешение, например pacing. У необъяснённого простоя нет фиктивного `release` для подгонки.
4. Отметить полноту `coverage: "complete"`, `lost_events: 0` и `uncertainty_us` с известной точностью. Сверить реконструированные начала и концы со следом. Анализатор отклоняет несовместимую калибровку, экстраполяцию вне anchors, пропущенные рёбра при несовпадении интервалов и циклы. Перекрытие считается по наблюдаемым объединениям интервалов. Нижняя граница отбрасывает погрешность с обеих сторон каждого интервала. Оконные счётчики не входят в расчёт графа.
5. Сравнить `critical_path_kind_ms`, slack всех предков Present, интервалы fence wait и вклад фиксированного разрешения. При нескольких равных путях список показывает один, нулевой slack показывает остальные критические узлы. Для кандидата `replace_us` содержит полную новую длительность исходных событий, `contention_us` — прибавку к оставшимся событиям из-за конкуренции. Новый маршрут с дополнительными рёбрами моделировать новым графом. Нулевое время заменяемых событий даёт оптимистическую границу при исходных зависимостях. Прогноз не подменяет A/B gameplay.

Минимальный JSON для данных, уже приведённых к QPC. Для `qpc-ticks` вместо `start_us`/`end_us` задать `clock`, `start_tick`, `end_tick` у каждого события. В корень добавить `qpc_hz`, `origin_qpc`, `queue_clocks`, где ключ совпадает с `clock` и хранит `hz` и `anchors` в порядке времени, пары `[gpu_tick, qpc_tick]`. CPU-события используют `clock: "qpc"`. Необязательный `release_qpc` указывается в ticks QPC.

```json
{
  "clock": "qpc-us", "coverage": "complete", "lost_events": 0, "uncertainty_us": 10,
  "present": "p0",
  "events": [
    {"id":"io", "kind":"streaming", "lane":"cpu-io", "start_us":0, "end_us":350, "depends":[]},
    {"id":"copy", "kind":"copy", "lane":"gpu0-copy", "start_us":350, "end_us":650, "depends":["io"]},
    {"id":"as", "kind":"dxr", "lane":"gpu0-compute", "start_us":350, "end_us":800, "depends":["io"]},
    {"id":"draw", "kind":"gpu", "lane":"gpu0-direct", "start_us":800, "end_us":1500, "depends":["copy","as"]},
    {"id":"p0", "kind":"present", "lane":"cpu-present", "start_us":1500, "end_us":1530, "depends":["draw"]}
  ],
  "candidates": {"copy": {"replace_us": {"copy":150}}}
}
```

В примере Copy и построение AS перекрываются на 0,30 мс. У Copy 0,15 мс slack, поэтому сокращение его работы не сдвигает Present. Для реального анализа запустить `py -3 -B scripts/npu-research/frame_path.py <trace.json>`.

## Backing, повторная подготовка и кеши

`gameplay_profile.py` читает Present CSV и log. Интервальные суммы для `tex_refresh_read_mb`, upload, remade и copy описывают разные виды работы. Их нельзя использовать как одну полосу передачи. CPU lookup `shader_hits`/`shader_misses` даёт hit rate shader cache, `pipe_loaded`/`pipe_made` показывает события pipeline library и создания PSO. Ни один счётчик не является hit rate detile. `residency sample` показывает фактические sampled gauge для числа backing, размера ordinary allocations, очереди retirement, local/nonlocal budget и pending UAV. Минимальный headroom считается из пары usage/budget одной записи. На UMA и дискретной карте хранить сегменты раздельно, поскольку складывание категорий может повторно учитывать те же страницы. [Present-поля](../../crates/xorcist-gpu/src/bench.rs) · [Residency trace](../../crates/xorcist-gpu/src/residency.rs:1081) · [Windows Residency](https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency)

Для измерения подготовки по отдельному ресурсу собрать полный ограниченный журнал из replay, fixture или живого capture с однозначным provenance. Корень JSON содержит `coverage: "complete"`, `clock: "qpc-us"`, `lost_events: 0`, `prepared` и `uses`. Объекты обоих списков несут `key` с `resource`, физическим `backing`, `mapping_generation`, `content_generation`, `layout`, `subresource`, `offset`, `length`. У `prepared` задать `id`, идентичность диапазона выделения `allocation`, `allocated_bytes`, `begin_us`, `ready_us`, `retire_us`, `cause` (`cold`, `remap`, `write`, `eviction`, `layout`, `carry-in`, `unknown`). `preparation_read_bytes` и `preparation_write_bytes` добавляются только при наличии доказуемых счётчиков. У `uses` задать `id`, ссылку `prepared`, `request_us`, `consume_us`, `retire_us` после последнего consumer fence, `outcome` (`prepare`, `hit` готового результата, `join` к незавершённой подготовке) и при известном объёме `publication_bytes`.

Связывать remap по физическому backing, проверять alias-записи по диапазону, а смену layout или номера mip учитывать при сравнении ключа. Хранить как причины invalidation, так и очередь производителя и все consumer fences в первичном следе. Промежуток подготовки от begin до ready включает ожидания, поэтому в отчёте он назван wall time. Логические байты hit/join, измеренные read/write, последующая публикация и пик подготовленных байтов считаются отдельно. Из счётчиков обычного gameplay полные идентичности и fences для такого журнала сейчас не извлекаются. Поэтому отсутствие журнала оставляет точный detile hit rate неизвестным. [Схема проверки](../../scripts/npu-research/gameplay_profile.py) · [Побайтовый контроль поколений](NPU-SUBGRAPH-RD.md#переиспользование-и-очереди)

```powershell
py -3 -B scripts/npu-research/gameplay_profile.py --present E:\run\present.csv --log E:\run\xorcist.log --world-window 15 60 --shader 559d9f0184e15fe3
py -3 -B scripts/npu-research/gameplay_profile.py --backing E:\trace\backing.json
```

На сохранённой Radeon-серии `20261215-200758` офлайн-разбор обработал 2 747 интервалов Present и 276 residency samples. В 49 samples локальное использование превышало соответствующий бюджет, наибольшая разница около 853 МиБ. Сводка отметила фатальный отказ на sparse TextureCube и исключила серию из benchmark. Для `559d9f0184e15fe3` command timestamps в этом логе отсутствуют. Это проверка формата на старом захвате. [Локальная сводка](../../../xorcist-data/npu-rd/subgraphs-rd/gameplay-profile-archived.json) · [Исходный архив](../../../xorcist-data/world-entry-20261212/story000-targeted-classified-hwdev-paged-serial-guard-20261215-200758/summary.json)

## Статус ускорителей и возобновление

| Устройство | Подтверждённое ограничение | Условие возобновления |
|---|---|---|
| AMD XDNA Phoenix, отдельный NPU | Подтверждён обмен через UserPtr без явной копии полезных данных на CPU, с входной GPU-копией и XRT sync. Для проверенных размеров полный маршрут проигрывал D3D12. Измеренный PSNR и отдельный XG detile закрыты. Параллельность V9 измерена на синтетической графике, игрового A/B нет | Реальная точная независимая работа с положительным пределом выигрыша, подтверждённым обменом и живым A/B по времени кадра и бюджету |
| Intel NPU, отдельное устройство | Нет измеренного маршрута Xorcist. Поддержка F32 в примитивах и наличие remote tensor не устанавливают нужный порядок округления или импорт конкретной D3D12 allocation | Конкретный драйвер/стенд и реальный граф, побитовый тест, проверка backing и fence для конкретного handle либо измеряемый staging |
| AMD WMMA, матричные блоки GPU | Документированные узкие множители RDNA3 и FP32 accumulator не сохраняют проверенное FP32-вычисление | Реальный hotspot с доказанным диапазоном или другой точной реализацией, подтверждённое исполнение WMMA и замер общего прохода на Radeon |
| Intel XMX, матричные блоки GPU | DPAS не устанавливает требуемые FP32-множители и границы накопления. Аппаратной серии XMX не было | Реальный точный граф, объявленная форма joint_matrix, исполнение на GPU с XMX, замер packing и конкуренции |
| NVIDIA Tensor Cores, матричные блоки GPU | Узкие типы и порядок накопления PTX не дают побитового переноса проверенных групп. Same-LUID CUDA–D3D12 относится к одному GPU | Реальный граф с доказанным контрактом, подтверждение Tensor Core по ISA и точный A/B на 4080 SUPER с учётом GPU competition и fences |

Все 16 групп, совпавшие с 122 сохранёнными снимками, имеют упорядоченный `v_mul_f32 → v_mac_f32 → v_mac_f32`. Контрпримеры к сужению и перестановке уже получены. Возобновлять серию стоит только после динамической атрибуции реального CPU/GPU bottleneck, независимой проверки точности и подтверждения положительной экономии критического пути. Приёмка включает p95/p99 реальных Present, объём живой памяти, resize/remap/write/retirement и отсутствие ухудшения обязательных проходов. [Точность подграфов](NPU-SUBGRAPH-RD.md#дифференциал-и-граница-подграфа) · [Транспорт XDNA](NPU-SEMANTIC-RD.md) · [AMD WMMA](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html) · [Intel NPU](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html) · [Intel XMX](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/programming-intel-xmx-using-sycl-joint-matrix.html) · [NVIDIA PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions)

Для идентичности гостевых команд и версий backing применяются уже сверенные Gen9 261000 DispatchX, CopyPageMappingsBatchX, Gen9 `dxc.exe` и локальный `xg_xs` как независимый оракул layout. Офлайн-анализ использует штатные форматы диагностик, Windows D3D12 timestamp queries и собственную проверку графа. Нового гостевого контракта или зависимости от SDK-библиотек нет. [Решения по GDKX](NPU-SUBGRAPH-RD.md#сверка-gdkx)

Проверены CPU self-tests, разбор сохранённого Radeon-захвата и планы запуска для обоих GPU. Новый live capture, аппаратный A/A и межадаптерный benchmark ожидают свободного стенда и сопоставимого gameplay.

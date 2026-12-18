# AMD Stage 4 и независимая проверка на RTX

Сравнены `744bed27` и `1325420d`. Из AMD перенесены standalone D3D12 probe и его документация. Исходные коммиты 46e2a8b2, 07adc3ca, 25ccb008, 5ed32ee4 и 1325420d сохранены в истории источника, авторство переноса указано в коммите. Production-код AMD не переносился. [Исходный отчёт AMD](../amd-stage4-nvidia-parity.md).

## Predication

Программа собрана из файлов `1325420d` без изменения исходника. На RTX 4080 SUPER, драйвер 32.0.16.2140, проверено пять процессов. Каждый выполнил пять новых и пять повторных подач Compute-списка с upload predicate `0, 1, 0, 1, 0`. Каждая подача проверяла два слова отдельно, результат Dispatch и результат CopyBufferRegion. На RTX прошли все 50 подач. На Radeon 780M новые списки прошли все пять подач, переиспользованный список сохранял подавление обеих операций на третьей и пятой подачах. Это совпадает по характеру с тремя AMD texture FAIL после GPU-записи. [RTX readback](../../../xorcist-data/evidence/runs/phase6-amd-stage4-rtx/predicate-1.jsonl) · [AMD readback summary](../amd-stage4-nvidia-parity.md#reproduce-the-stale-texture-read).

Оба стенда использовали SDK 10.0.26100.0, но версии DXC различались. RTX использовал 1.9.2602.17, Radeon использовал 1.8.2502.11. SHA-256 RTX Predicate.dxil — `B98F0D8E865B8E1310C31D92C92BED36D0A954D80ADD374BCEF3F941342C6647`. Результат сравнивает один минимальный исходник на двух аппаратных трактах. Для изоляции версии компилятора нужны результаты обоих адаптеров с одним DXIL. На RTX также прошли три соответствующих runtime fixture с packed mip, array slice и сменой backing. В runtime predication сохранена. [RTX detile](../../../xorcist-data/evidence/runs/phase6-native-depth-inherit/texture-detile-reuse.log) · [RTX volatile](../../../xorcist-data/evidence/runs/phase6-native-depth-inherit/volatile_.log). [Исходник](../../scripts/dxr-probe/probe.cpp) · [Gen9 SetPredication](../../../xorcist-data/evidence/runs/gdkx-local-sdk-261000/chm/en-us/docs/gdk/id3d12graphicscommandlist_setpredication_public.html).

## DXR

| Проба | RTX на каждый профиль DXC | Radeon на каждый профиль DXC |
| --- | --- | --- |
| Triangle с явным commit | 86 из 86 | 32 расхождения из 86 |
| Triangle candidate observation | 86 из 86 | 26 расхождений из 86 |
| Procedural ray origin | 36 из 36 | 28 расхождений из 36 |
| BLAS/TLAS lifetime | 10 из 10 | 10 из 10 |
| Paired Wave32 callbacks | 512 lanes из 512 | 512 lanes из 512 |

RTX проверен с `-O3` и `-Od`. Максимальная hardware wave width RTX равна 32. Radeon также прошёл нативный Wave64 в обоих профилях. Тесты Windows D3D12 сопоставлялись с CPU-эталоном probe. [RTX origin](../../../xorcist-data/evidence/runs/phase6-amd-stage4-rtx/origin-O3.jsonl) · [RTX lifetime](../../../xorcist-data/evidence/runs/phase6-amd-stage4-rtx/lifetime-O3.jsonl) · [RTX paired Wave32](../../../xorcist-data/evidence/runs/phase6-amd-stage4-rtx/wave32-O3.jsonl) · [AMD extents](../amd-stage4-dxr-extents.md) · [AMD lifetime](../amd-stage4-dxr-lifetime.md) · [AMD Wave64](../amd-stage4-wave64.md).

Сверен CPU-вариант Gen9 ShortStack. Он хранит `RayTMin` отдельно от исходного origin. Candidate и committed origin получают преобразованный исходный world origin по своим instance pointers. Commit переносит текущую величину t из pending hit. Это результат чтения оригинальной реализации. Аппаратное исполнение Xbox и сквозной эталон XGBVHComputer ещё не проверены. Для XGBVHComputer сверены ABI, выравнивание serialized BVH и совместимость версии GDK при Deserialize, требования к входной геометрии при Decompress. В локальном devpctools XGCreateBVHComputer успешно создал объект. DeserializeBVH отклонил 256-байтно выровненный нулевой blob с E_INVALIDARG и вернул выходной адрес UINT64_MAX. Это отрицательный контроль, сквозной обход валидного Xbox BVH остаётся открытым. Доступны локальные devpctools с xdxrofflinebvh.dll и PhSO_pc_xs.dll. [XG smoke test](../../../xorcist-data/evidence/runs/phase6-amd-stage4-rtx/gdkx-oracle/sdk-smoke.log). [Gen9 origin](</C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/XDXRStandaloneTraverseShortStackCPU.hlsli:4238>) · [Gen9 commit](</C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/XDXRStandaloneTraverseShortStackCPU.hlsli:3933>) · [XGBVHComputer](</C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/devpctools/gen9/xg_xs.h:1039>).

## Изменение счётчика ignored

Сравнение `8208d932..744bed27` показало десять новых аппаратных fixtures и ни одного добавленного `#[ignore]` на ранее существующий тест. Группы включают четыре depth handoff/twin, три volatile raw и три volatile mapped texture. Все десять явно прошли на RTX. Текущий счётчик 130 включает ещё два новых аппаратных теста наследования D32. [Регрессии](../../../xorcist-data/evidence/runs/phase6-native-depth-inherit/gpu-regression.log). [Контрактные тесты](../../crates/xorcist-gpu/src/queue.rs:4393) · [Диагностический скрипт](../../scripts/run-hardware-diagnostics.ps1).

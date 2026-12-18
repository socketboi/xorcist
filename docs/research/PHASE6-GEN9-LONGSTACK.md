# Gen9 LongStack на RTX

Synth fixtures используют оригинальный GPU `XDXRStandaloneTraverseLongStack.hlsli` и CPU `XDXRStandaloneTraverseShortStackCPU.hlsli`. Отдельный вход строит и проверяет валидный BLAS через desktop Gen9 builder и `XGBVHComputer`. `xdxc` компилирует HLSL как `cs_6_6` с `-O3 -noacoprecompile`. Установленные заголовки и DLL используются локально. [GPU traversal](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/XDXRStandaloneTraverseLongStack.hlsli>) · [CPU ShortStack](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/XDXRStandaloneTraverseShortStackCPU.hlsli>) · [XGBVHComputer](<C:/Program Files (x86)/Microsoft GDK/261000/xbox/include/gen9/xg_xs.h>) · [Runner](../../scripts/dxr-probe/run-gen9.ps1)

Диагностический Paired Wave32 использует общий структурированный schedule для проверенного случая одного гостевого Wave64 на compute group. Анализ DXIL проверяет общие точки синхронизации, включая побочные ветвления, добавленные при lowering. Отказ для непрослеживаемой сходимости поднятого native RayQuery сохранён. Источник AMD `d1cc9cc4` и harness на `01144e6a` перенесены выборочно.

| Проверка | RTX 4080 SUPER в `dev/nvidia` |
|---|---|
| Leaf, offline BLAS, Box32, Box16, instances | 64 из 64 lanes по 16 слов в каждой из пяти сцен. Baseline и selective дали одинаковый DXIL. |
| Многоуровневый обход | 405 обращений к узлам совпали с эталонной трассой. |
| Waterfall callback | 105 событий в двух группах по 56 и 49 lanes. Проверены EXEC, descriptor index, первая активная lane, состояние стека и значения LDS atomics. |
| Ошибки при обращении к guest memory | Ноль во всех четырёх прогонах. |

[Аппаратный лог](../../../xorcist-data/evidence/runs/phase6-p04-native/run-main-gen9.log) · [Независимый подсчёт readback](../../../xorcist-data/evidence/runs/phase6-p04-native/verified-main-gen9.json)

Nested callback и native `CS_CollisionRaytraced` остаются открытыми. Сравнение отдельного native `CommittedRayT` дало совпадение на RTX при `-O3` и `-Od`. Идентичность DXIL с ранее проверенным Radeon не установлена из-за версий компилятора. [Standalone и версии компиляторов](../../../xorcist-data/evidence/runs/phase6-amd-stage16-rtx/rtx-acceptance.md)

# Сопоставление ReBAR и D3D12 GPU upload

Стенд запускается на x64 Windows с x64 Python 3.9+, драйвером NVIDIA,
`nvidia-smi` и системными DXGI/D3D12. Он выбирает уникальный физический
адаптер NVIDIA `10de:2702` (RTX 4080 SUPER). Для другой карты укажите
`--device-id` в hex. Системные параметры и настройки игры не изменяются.

Сохраните контрольный JSON вне репозитория и повторите тест с теми же
параметрами, когда большой BAR уже будет назначен операционной системой.

```powershell
py -3 benchmarks/rebar-capability/run.py --output "$env:TEMP/xorcist-rebar-before.json"
py -3 benchmarks/rebar-capability/run.py --compare "$env:TEMP/xorcist-rebar-before.json" --require-large-bar --output "$env:TEMP/xorcist-rebar-after.json"
```

Стенд проверяет три независимых результата.

1. Размер BAR1 сообщает NVIDIA. Windows CIM отдельно сообщает выделенные
   PCI memory windows. Для `large_bar_confirmed` стенд требует BAR1 больше
   256 МиБ и окно не меньше BAR1 по адресу от 4 ГиБ. Критерий
   подтверждает назначение PCI-апертуры.
2. Физический DXGI-адаптер проверяется через
   `CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16)`. JSON сохраняет
   HRESULT и `GPUUploadHeapSupported`.
3. Сначала создаётся обычный `UPLOAD`-буфер, затем отдельно тестируется
   `GPU_UPLOAD`. Для обоих сохраняются HRESULT создания и `Map`.
   Доступные буферы заполняются CPU. COPY-очередь копирует данные в
   `READBACK`, после fence проверяется каждый байт. Для каждого пути
   выполняются один прогрев и пять измерений по 4 МиБ. Параметры
   `--mib`, `--samples` и `--timeout-ms` настраиваются. [GPU upload heaps](https://github.com/microsoft/DirectX-Specs/blob/master/d3d/D3D12GPUUploadHeaps.md) · [D3D12 readback](https://learn.microsoft.com/en-us/windows/win32/direct3d12/readback-data-using-heaps)

Сравнение требует одинакового PCI device ID, параметров и схемы отчёта.
Изменение драйвера отражается в JSON. Время CPU охватывает запись одного
буфера. Время от отправки до fence включает вызовы CPU, постановку в
очередь, GPU-копирование и ожидание события Windows. Сопоставимы одинаковые
пути на свободной машине.

Отсутствие `GPU_UPLOAD` фиксируется как результат проверки возможностей.
Неудачный контрольный `UPLOAD`, сбой пути, который устройство отметило как
поддерживаемый, или невыполнение `--require-large-bar` дают ненулевой код.
Флаг `--require-large-bar` проверяет назначенную PCI-апертуру. Свойства
D3D12 и байтовая проверка по-прежнему проверяются отдельно.

При обычной конфигурации с BAR1 256 МиБ на RTX 4080 SUPER контрольный
`UPLOAD` прошёл. `OPTIONS16` вернул `S_OK`, сообщив
`GPUUploadHeapSupported=false`. Создание `GPU_UPLOAD` на 4 МиБ вернуло
`E_INVALIDARG`, его `Map` и проверка байтов неприменимы.

Проверка видимости байтов выполняется последовательно после fence.
Физическая резидентность под давлением памяти требует отдельного замера.
Данные Vulkan относятся к отдельной mappable device-local куче.
[Отдельная проверка Vulkan](../../research/VRAM_DIRECT_ACCESS.md)

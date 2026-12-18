# Проверка гипотез UMA

Область выводов — текущая Windows и физическая RTX 4080 SUPER с BAR1 256 MiB. Возможности программного адаптера отмечаются отдельно. Сведения о физических размещениях трактуются на уровне гарантий соответствующего API.

| № | Вопрос | Проверка или ограничение |
| ---: | --- | --- |
| 1 | Существенная доля гостевой памяти в VRAM | Локальные D3D12 DEFAULT и Vulkan device-local heaps доступны. CPU-visible device-local Vulkan heap имеет заявленный размер 214 MiB. Полноценный VRAM-first backing на гигабайты на этом хосте пока не подтверждён |
| 2 | Прямой доступ x86-64 к VRAM | D3D12 GPU_UPLOAD не поддерживается, Custom L1 WC/WB не создаются. На Vulkan type 4 реально выделен и отображён 4 MiB буфер. [Проба](VRAM_DIRECT_ACCESS.md) |
| 3 | Заданный гостевой CPU VA | `MapViewOfFile3` принимает адрес placeholder для backing секции. D3D12 `Map` и базовый `vkMapMemory` возвращают указатель. Опциональное `VK_EXT_map_memory_placed` позволяет запросить VA через `vkMapMemory2`, но драйвер этой RTX его не объявил |
| 4 | Несколько CPU VA для одного backing VRAM | Подтверждён алиасинг RAM секции. `vkMapMemory` не разрешает одновременно повторно отображать тот же `VkDeviceMemory`. Несколько GPU-адресов или descriptor views не дают несколько CPU VA |
| 5 | Одни байты доступны CPU и GPU | Vulkan подтвердил CPU запись → GPU копию внутри одного выделения → fence → полное совпадение при CPU чтении. CUDA подтвердила доступ к pinned host backing. Конфликтующий параллельный доступ требует отдельного контракта. [Vulkan](VRAM_DIRECT_ACCESS.md) · [CUDA](GPU_VIRTUAL_MEMORY.md) |
| 6 | Явная синхронизация | Завершение GPU до чтения CPU, видимость хостовых записей для команд и порядок между очередями требуют соответствующих fences/barriers. Persistent mapping не заменяет их |
| 7 | Атомики | CPU-атомики, GPU-атомики и совместные системные атомики являются разными проверками. `HOST_COHERENT` сам по себе не доказывает общий CPU/GPU atomic scope |
| 8 | Перепривязка без остановки всех потоков | CPU place/unplace требует существующей координации с читателями. Доступ несвязанных диапазонов можно проверять отдельно. Reserved/tiled ресурсы меняют GPU-домен |
| 9 | Устранение Unmap/Map | Возможно избежать операций для неизменного backing или переключать GPU tile mappings без изменения CPU адресов. Документированный атомарный обмен Windows CPU mappings для этих ресурсов не найден |
| 10 | Отсутствие дублей RAM и VRAM | Общее backing возможно для RAM upload и подходящих host-visible типов. Для DEFAULT при обязательном прямом гостевом CPU-доступе потребуется иной путь. Сравнение производительности отложено до прототипов |
| 11 | Миграция без изменения гостевых указателей | Win32 позволяет сохранить числовой CPU VA при замене view через placeholder, с промежутком без отображения. Отражение миграции GPU VA не обеспечивает автоматически сохранение CPU указателя |
| 12 | Универсальный адрес CPU и GPU | D3D12 разделяет CPU `Map` и `GetGPUVirtualAddress`. CUDA UVA относится к собственному API; одинаковое число в одном API не превращает его в гостевой указатель для Windows и D3D12 |
| 13 | Исчерпание VRAM | WDDM сообщает динамические бюджеты. Vulkan memory budget также может меняться. Проверка контролируемого давления и отказов относится к сравнительным экспериментам; размер heap не обещает свободный объём |
| 14 | Ограничения WDDM, драйвера, PCIe | Измеренный интерфейс Gen4 ×16, BAR1 256 MiB, различные допуски heap по API. Для решения важны отдельно CPU latency, bandwidth и фактическая GPU residency, а не только класс heap |

[D3D12 Map](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12resource-map) · [Win32 MapViewOfFile3](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile3) · [Vulkan vkMapMemory](https://registry.khronos.org/vulkan/specs/latest/man/html/vkMapMemory.html) · [Vulkan placed maps](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_map_memory_placed.html) · [DXGI budget](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo)

Публичный D3D12 зонд размера 64 KiB на RTX создал и отобразил `UPLOAD`, `READBACK`, `CUSTOM/L0/WC` и `CUSTOM/L0/WB`. `DEFAULT` создался, но его `Map` вернул `E_INVALIDARG`. Обе CPU-visible конфигурации `CUSTOM/L1` вернули `E_INVALIDARG` при создании. Внешний лог `runs/uma-phase2-custom-heaps-20261203-013839240/probe.log` содержит флаги устройства и все исходные HRESULT.

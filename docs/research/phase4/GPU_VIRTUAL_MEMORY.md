# GPU VA, CPU VA и внешняя память

D3D12 выделяет GPU VA для ресурсов, а `Map` возвращает CPU VA только для допускающего доступ ресурса. `UpdateTileMappings` меняет backing GPU-ресурса в порядке очереди. Vulkan аналогично разделяет CPU `vkMapMemory` и адрес буфера устройства. Возможность `VK_EXT_map_memory_placed` может менять CPU VA отдельно, на проверенной RTX она не объявлена. Ни один результат GPU mapping не подтверждает сохранность гостевых CPU aliases. [D3D12 Map](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12resource-map) · [D3D12 tile mappings](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-updatetilemappings) · [Vulkan memory](https://docs.vulkan.org/spec/latest/chapters/memory.html)

## CUDA на физической RTX

Зонд использовал заголовки CUDA 12.4 и драйверный API `13050`. Устройство сообщило поддержку UVA, VMM, mapped host memory, managed allocations, Windows handles и memory pools. Флаги concurrent managed access, pageable access, использования host page tables, прямого CPU-доступа к device-resident managed memory и native host atomics вернули 0. [CUDA driver VMM 12.4](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-driver-api/group__CUDA__VA.html)

| Проба | Наблюдение |
| --- | --- |
| `cuMemAddressReserve` → `cuMemCreate` → `cuMemMap` | GPU выделение 2 MiB прошло. После GPU memset чтение через CUDA вернуло ожидаемые байты. `VirtualQuery` для числового значения GPU VA сообщил `MEM_RESERVE`, без защиты CPU |
| `cuMemHostAlloc(DEVICEMAP)` | CUDA alias совпал с CPU указателем. CPU записал байт, CUDA прочитала его. `VirtualQuery` сообщил `MEM_COMMIT/PAGE_READWRITE` |

Первый путь доказывает GPU VMM для собственного выделения. Второй показывает доступ из обеих сторон к pinned **host** backing. Этим экспериментом не подтверждён прямой CPU map CUDA VRAM или перенос CUDA VMM на CPU-адрес произвольной гостевой страницы. Зонд, бинарник и вывод сохранены вне репозитория в `runs/uma-phase2-cuda-vmm`.

CUDA–D3D12 и CUDA–Vulkan interop требуют подходящих типов внешнего ресурса и handle, совпадения устройства и отдельной синхронизации, в том числе по LUID для D3D12 и UUID для Vulkan. Наличие API и поддержки Win32 handles не заменяет тест импортирования конкретного буфера с чтением после fence. Такие обмены пока не запускались. [CUDA Graphics interoperability](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-c-programming-guide/index.html#external-resource-interoperability)

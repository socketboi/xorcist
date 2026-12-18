# Прямой CPU-доступ к GPU-памяти

## Vulkan на RTX 4080 SUPER

Проверка 3 декабря 2026 года на физической RTX 4080 SUPER, PCI ID `10de:2702`, драйвер NVIDIA 621.40. `vulkaninfo --summary` и `vulkaninfo --text` завершились с кодом 0. Версия Vulkan 1.4.357. Присутствовали предупреждения загрузчика о недоступных манифестах необязательных Epic overlay layers. BAR1 в этой конфигурации составлял 256 МиБ. [Конфигурация адаптера](SDK_CAPABILITIES.md)

| Heap | Размер | Свойства типов памяти |
| --- | ---: | --- |
| 0 | 15,67 ГиБ | Тип 1, `0x1`, `DEVICE_LOCAL` |
| 1 | 47,93 ГиБ | Тип 0 без флагов, тип 2 `HOST_VISIBLE` и `HOST_COHERENT`, тип 3 с дополнительным `HOST_CACHED` |
| 2 | 214 МиБ | Тип 4, `0x7`, `DEVICE_LOCAL`, `HOST_VISIBLE`, `HOST_COHERENT` |

Бюджет heap 2 по `VK_EXT_memory_budget` в момент опроса составлял 205,93 МиБ. Для типа 4 в выводе `vulkaninfo` нет поддержки изображений `OPTIMAL`. Вывод о доступности относится к проверенному буферу. Флаги памяти и маска допустимых типов проверяются отдельно для каждого ресурса. [Флаги и отображение памяти Vulkan](https://github.com/KhronosGroup/Vulkan-Docs/blob/main/chapters/memory.adoc) · [Требования Vulkan к памяти ресурса](https://github.com/KhronosGroup/Vulkan-Docs/blob/main/chapters/resources.adoc)

## Проба с реальным GPU-копированием

1. Выбран физический дискретный адаптер `10de:2702` через публичный Vulkan loader.
2. Создан буфер 4 МиБ с `TRANSFER_SRC | TRANSFER_DST | STORAGE_BUFFER`. Требование к памяти составило 4 МиБ, выравнивание 16 байт, маска типов `0x1f`.
3. `vkAllocateMemory`, `vkBindBufferMemory` и `vkMapMemory` успешно выделили, привязали и отобразили память типа 4. CPU записал детерминированные 2 МиБ в первую половину и обнулил вторую.
4. `vkCmdCopyBuffer` скопировал данные между непересекающимися половинами одного буфера. После барьера `TRANSFER_WRITE → HOST_READ`, отправки и ожидания fence CPU сравнил все 2 МиБ второй половины. Данные совпали. [Правила синхронизации Vulkan](https://github.com/KhronosGroup/Vulkan-Docs/blob/main/chapters/synchronization.adoc)

Одно выделение было CPU-mappable и использовалось GPU-командой напрямую. Проба обходится без отдельного staging-буфера. GPU-копирование внутри самого выделения было операцией проверки данных. Время операций, пропускная способность, резидентность при давлении и производительность игры не измерялись.

Синтетический Python/ctypes-зонд и лог повторного запуска сохранены вне репозитория в `runs/uma-phase2-vulkan-bar`. Команда `py -3 -B <путь к зонду>` завершилась с кодом 0. Зонд использует системную `vulkan-1.dll`.

## Границы возможностей

- `VK_EXT_map_memory_placed` отсутствует у выбранного адаптера. `vkMapMemory` вернул указатель, выбранный реализацией. Проба не проверяла установку отображения по заданному гостевому CPU-адресу. [Vulkan map memory placed](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_map_memory_placed.html)
- Присутствуют `VK_EXT_external_memory_host`, `VK_EXT_memory_budget`, `VK_KHR_external_memory_win32` и `VK_KHR_external_semaphore_win32`. Само наличие расширений не доказывает импорт текущих XMem-секций или обмен с D3D12. Для обмена требуется отдельная проверка внешних свойств ресурса и типа handle, создание совместимого ресурса, синхронизация и проверка байтов. [Vulkan external memory](https://github.com/KhronosGroup/Vulkan-Docs/blob/main/chapters/memory.adoc)
- D3D12 на этом адаптере сообщил `GPUUploadHeapSupported=0`, а создание `GPU_UPLOAD`-буфера вернуло `E_INVALIDARG`. Vulkan type 4 и D3D12 `GPU_UPLOAD` проверяются независимо. [Результат D3D12](SDK_CAPABILITIES.md) · [Спецификация GPU upload heaps](https://github.com/microsoft/DirectX-Specs/blob/master/d3d/D3D12GPUUploadHeaps.md)
- CUDA Toolkit 12.4.99 обнаружен через `nvcc --version`. CUDA Virtual Memory Management задаёт собственные правила выделения, GPU VA и прав доступа. Эта Vulkan-проба не проверяла CUDA VMM, импорт CUDA/Win32 либо совместное использование с D3D12. [CUDA Virtual Memory Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html)

Подтверждена ограниченная публичная возможность выделить и отобразить собственный Vulkan-буфер в device-local куче RTX при текущем малом BAR. Этого результата недостаточно для прямого отображения произвольной VRAM в XMem или для замены D3D12-пути Xorcist.

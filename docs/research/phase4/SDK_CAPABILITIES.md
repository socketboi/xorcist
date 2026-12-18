# Phase 0. Конфигурация и доступность API

Проверка 3 декабря 2026 года. Windows 11 Pro 26300, Ryzen 9 5950X, 64 GiB DDR4, RTX 4080 SUPER с драйвером 621.40. `nvidia-smi` и PCI PnP подтвердили PCIe 4.0 ×16. NVIDIA сообщает 16 376 MiB общей VRAM, из которых 329 MiB зарезервировано. DXGI сообщает 16 047 MiB dedicated.

| Наблюдение | RTX 4080 SUPER | Microsoft Basic Render Driver |
| --- | --- | --- |
| DXGI software flag | 0 | 1 |
| `ARCHITECTURE1` | `UMA=0`, `CacheCoherentUMA=0`, `IsolatedMMU=1` | `UMA=1`, `CacheCoherentUMA=1`, `IsolatedMMU=0` |
| D3D12 tiled / resource heap tier, значения enum | 4 / 2 | 3 / 2 |
| `OPTIONS16` | `S_OK`, `GPUUploadHeapSupported=0` | `S_OK`, `GPUUploadHeapSupported=1` |
| Создание GPU upload buffer 64 KiB | `E_INVALIDARG` | `S_OK`, CPU `Map` вернул указатель |

BAR1 RTX — 256 MiB, три PCI-окна Windows находятся ниже 4 GiB. Большой framebuffer BAR в этой сессии не активен. Значения переключателей BIOS и драйвера отдельно не проверялись. Результат Basic Render Driver относится к программному адаптеру и не предоставляет сведения о физической VRAM или iGPU. [Спецификация GPU upload heaps](https://github.com/microsoft/DirectX-Specs/blob/master/d3d/D3D12GPUUploadHeaps.md) · [D3D12 UMA](https://learn.microsoft.com/en-us/windows/win32/direct3d12/default-texture-mapping)

Минимальный независимый C++ зонд и его лог сохранены вне репозитория в `runs/uma-phase0-adapter-20261203-013358849`. Использованы Windows SDK и системный D3D12. Изменений ReBAR, драйвера, BIOS или игровой конфигурации не делалось.

В Phase 4 второй независимый зонд подтвердил BAR1 **256 МиБ** и **`GPUUploadHeapSupported=0`**. Создание `GPU_UPLOAD` на 4 МиБ вернуло `E_INVALIDARG`, обычный `UPLOAD` прошёл побайтную проверку через COPY queue, READBACK и fence. Контрольный отчёт сохранён в `runs/uma-phase4-rebar-baseline-20261203-015156175/baseline-final.json`. После включения ReBAR запуск с `--compare` и `--require-large-bar` проверит назначенную PCI-апертуру, флаг D3D12 и фактическую работу буфера. [Команды повторной проверки](../benchmarks/rebar-capability/README.md)

Доступны public desktop DXC 1.9.2602.17, WPR, WPA, Nsight Systems 2025.6.3 и установленные D3D12 SDK Layers. Standalone PIX и Nsight Graphics в предыдущей проверке стандартных путей не найдены. Установленный GDKX 261000 версии 10.1.26100.9661 проверен по реестру и подписи. Использование закрытых компонентов не требовалось. [Инвентаризация GDKX](../docs/research/SDK_AUDIT.md)

`vulkaninfo --summary` сообщил Vulkan 1.4.357 и обнаружил физическую RTX 4080 SUPER. Команда вывела предупреждения о недоступных манифестах необязательных Epic overlay layers. `nvcc --version` подтвердил CUDA Toolkit 12.4.99. Драйверная библиотека `nvcuda.dll` присутствует. Эти проверки подтверждают окружение для отдельных экспериментов, а не возможности VMM или совместного использования памяти.

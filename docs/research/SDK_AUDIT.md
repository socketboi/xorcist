# Аудит GDK и GDKX

Проверка от 3 декабря 2026 года выполнена на Windows 11 Pro, сборка 26300, с Ryzen 9 5950X и RTX 4080 SUPER. Рабочая ветка Xorcist основана на `93aa9a92ac392784b8ee6114463711d98d94c52b` и содержит локальные изменения, включая остановленный эксперимент с очередью XMem. Данные SDK получены из регистрации продукта, метаданных файлов и проверки подписей.

| Наблюдение | Результат |
| --- | --- |
| Установленный продукт | Microsoft Game Development Kit (with Xbox Extensions) — 261000 (October 2026). Версия установщика `10.1.26100.9661`, издатель Microsoft Corporation |
| Общий пакет | Microsoft GDK x86 Common `10.1.26100.9661`, дата установки `20261130` |
| Установка | `C:\Program Files (x86)\Microsoft GDK`; `GameDKXboxLatest` указывает на каталог `261000` |
| Windows | У `261000/windows` есть отдельные каталоги инструментов, заголовков, библиотек и redistributable для Windows. В дереве SDK присутствуют упаковщик `makepkg.exe` и редактор конфигурации |
| Xbox | Отдельное дерево `261000/xbox` содержит компоненты нескольких поколений. `xbconnect`, `xbrun` и `xbstorage` работают с хоста и требуют целевой среды для соответствующих операций. `d3d12_xs.dll` для Gen9 по PE-метаданным обозначен как Offline PC, а `ShaderRecompiler.exe` как инструмент PIX. Пригодность этих компонентов для независимого слоя совместимости и условия их использования не подтверждены |
| Подписи | Кешированный `GDK.exe`, указанный зарегистрированным установщиком, соответствует версии `10.1.26100.9661` и имеет подпись `Valid` Microsoft Corporation с меткой времени. Такие же результаты подписи дали MakePkg, GameConfigEditor, три указанные Xbox-утилиты и выборка компонентов Scarlett. Проверка подписанта не устанавливает канал получения файла или полномочия пользователя |
| Публичные инструменты на хосте | Windows Performance Recorder в `C:\Windows\System32`, Windows Performance Analyzer в Windows Performance Toolkit. В реестре установлен Nsight Systems `25.6.3.541` и `23.4.4.54`. Windows SDK `10.0.26100.0` предоставляет отдельный Windows DXC. Доступность записи сеансов, PIX и Nsight Graphics проверяется в Phase 1 |

Microsoft разделяет общедоступный GDK для Windows и GDKX для разработки под Windows и консоли. Публичные материалы и образцы доступны без партнерского разрешения. Установка расширений сама по себе полномочий не устанавливает. Закрытая документация и компоненты GDKX в этом аудите не открывались и не запускались. Репозиторий и стенд используют независимые реализации и публичные контракты. [Октябрьские release notes](https://learn.microsoft.com/en-us/gaming/gdk/docs/gdk-dev/whatsnew/release-notes?view=gdk-2604) · [Условия доступа](https://learn.microsoft.com/en-us/gaming/gdk/docs/gdk-dev/development-downloads/access-resources?view=gdk-2604) · [Публичный Microsoft GDK](https://github.com/microsoft/GDK)

Для воспроизведения инвентаризации достаточно записей Uninstall в `HKLM`, `GameDKXboxLatest`, метаданных `VersionInfo` и выборочной проверки `Get-AuthenticodeSignature`. Для архитектуры и независимости сборки см. [матрицу](COMPATIBILITY_MATRIX.md).

### Phase 5. Практические проверки

Публичный эталон D3D12 WARP записал 4 096 байт в постоянный DEFAULT-буфер и заменил 1 117 байт со смещением 373 на очереди COPY. Очередь DIRECT дождалась fence и прочитала весь буфер. Все 4 096 байт совпали с CPU-эталоном. Публичный DXC 1.9.2602.17 подтвердил три DXIL-образца и отверг повреждённый контейнер. Тест переносим и использует публичные зависимости. Консольные API и закрытые инструменты GDKX требуют подтверждённого доступа. [Лог тестов](../../../xorcist-data/evidence/runs/phase5-public-contract-20261203-032254395/conformance.log) · [Документация Xbox](https://learn.microsoft.com/en-us/xbox/gdk/docs/gdk-dev/development-downloads/access-resources?view=gdk-2604) · [Контракт межочередной синхронизации D3D12](https://learn.microsoft.com/en-us/windows/win32/direct3d12/user-mode-heap-synchronization)

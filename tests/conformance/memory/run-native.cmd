@echo off
setlocal
call "%~1" >nul
if errorlevel 1 exit /b 1

pushd "%~2"
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /EHsc /W4 /WX "%~dp0reference.cpp" /Fe:memory-reference.exe /link onecore.lib
if errorlevel 1 exit /b 1
memory-reference.exe
if errorlevel 1 exit /b 1
popd

pushd "%~dp0..\..\.."
if errorlevel 1 exit /b 1
set "CARGO_TARGET_DIR=%~3"
set "VICTORY_REMAP_SAME=1"
cargo test --locked -p victory-hle --lib modules::xmem::tests:: -- --test-threads=1
exit /b %errorlevel%

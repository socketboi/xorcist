"""Compile owned HLSL with Windows SDK DXC and verify it with desktop dxil.dll."""

import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import tempfile
import uuid


FIXTURES = Path(__file__).resolve().parent
HRESULT = ctypes.c_int32
POINTER = ctypes.c_void_p
OUT_POINTER = ctypes.POINTER(POINTER)


def guid(text):
    return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


def succeeded(status, operation):
    if status < 0:
        raise RuntimeError(f"{operation} failed with 0x{status & 0xFFFFFFFF:08x}")


def method(interface, slot, result, *arguments):
    table = ctypes.cast(interface, ctypes.POINTER(ctypes.POINTER(POINTER))).contents
    return ctypes.WINFUNCTYPE(result, POINTER, *arguments)(table[slot])


def release(interface):
    if interface:
        method(interface, 2, ctypes.c_uint32)(interface)


def create(module, class_id, interface_id):
    factory = module.DxcCreateInstance
    factory.argtypes = [POINTER, POINTER, OUT_POINTER]
    factory.restype = HRESULT
    interface = POINTER()
    status = factory(guid(class_id), guid(interface_id), ctypes.byref(interface))
    succeeded(status, "DxcCreateInstance")
    if not interface:
        raise RuntimeError("DxcCreateInstance returned a null interface")
    return interface


def validate(sdk_bin, paths):
    # GUIDs and ABI slots are declared in the public Windows SDK dxcapi.h.
    compiler = ctypes.WinDLL(str(sdk_bin / "dxcompiler.dll"))
    dxil = ctypes.WinDLL(str(sdk_bin / "dxil.dll"))
    utils = validator = None
    try:
        utils = create(compiler, "6245D6AF-66E0-48FD-80B4-4D271796748C",
                       "4605C4CB-2019-492A-ADA4-65F20BB7D67F")
        validator = create(dxil, "8CA3E215-F728-4CF3-8CDD-88AF917587A1",
                           "A6E82BD2-1FD7-4826-9811-2857E797F49A")
        load = method(utils, 7, HRESULT, ctypes.c_wchar_p, POINTER, OUT_POINTER)
        check = method(validator, 3, HRESULT, POINTER, ctypes.c_uint32, OUT_POINTER)
        for path, should_pass in paths:
            blob = POINTER()
            result = POINTER()
            try:
                succeeded(load(utils, str(path), None, ctypes.byref(blob)), f"LoadFile({path.name})")
                status = check(validator, blob, 0, ctypes.byref(result))
                if status >= 0:
                    if not result:
                        raise RuntimeError("IDxcValidator returned a null operation result")
                    operation = HRESULT()
                    get_status = method(result, 3, HRESULT, ctypes.POINTER(HRESULT))
                    succeeded(get_status(result, ctypes.byref(operation)), "IDxcOperationResult::GetStatus")
                    status = operation.value
                if (status >= 0) != should_pass:
                    raise RuntimeError(f"{path.name}: unexpected validation status 0x{status & 0xFFFFFFFF:08x}")
                print(f"{path.name}: {'valid' if should_pass else 'correctly rejected'}")
            finally:
                release(result)
                release(blob)
    finally:
        release(validator)
        release(utils)


def windows_sdk():
    root = Path(os.environ["ProgramFiles(x86)"]) / "Windows Kits" / "10" / "bin"
    versions = (path for path in root.glob("10.*") if re.fullmatch(r"10\.\d+\.\d+\.\d+", path.name))
    versions = sorted(versions, key=lambda path: tuple(map(int, path.name.split("."))), reverse=True)
    for version in versions:
        sdk_bin = version / "x64"
        if all((sdk_bin / name).is_file() for name in ("dxc.exe", "dxcompiler.dll", "dxil.dll")):
            return sdk_bin
    raise RuntimeError(f"No desktop DXC installation found in {root}")


def dxc_call(dxc, *arguments):
    result = subprocess.run([str(dxc), *map(str, arguments)], capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"DXC exit {result.returncode}\n{result.stdout}{result.stderr}")
    return result.stdout


def main():
    if sysconfig.get_platform() != "win-amd64":
        raise RuntimeError("Run with x64 Python on Windows")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-bin", type=Path, help="directory with the public x64 Windows SDK DXC binaries")
    args = parser.parse_args()
    sdk_bin = args.sdk_bin.resolve() if args.sdk_bin else windows_sdk()
    dxc = sdk_bin / "dxc.exe"
    print(dxc_call(dxc, "--version").strip())

    cases = (
        ("compute.hlsl", "main", "cs_6_0", (), (
            r"\bcall\b[^\n]*@dx\.op\.waveActiveOp\.i32\(",
            r"atomicrmw add",
            r"\bcall\b[^\n]*@dx\.op\.barrier\(",
        )),
        ("raster.hlsl", "vs_main", "vs_6_0", (), (
            r"\bcall\b[^\n]*@dx\.op\.storeOutput\.f32\(",
        )),
        ("raster.hlsl", "ps_main", "ps_6_2", ("-enable-16bit-types",), (
            r"\bcall\b[^\n]*@dx\.op\.sampleLevel\.f32\(",
            r"\bfmul\b[^\n]*\bhalf\b",
        )),
    )
    temp = Path(tempfile.gettempdir()).resolve()
    if temp.is_relative_to(FIXTURES.parents[2]):
        raise RuntimeError(f"Temporary shader outputs must be outside the repository: {temp}")
    with tempfile.TemporaryDirectory(prefix="victory-conformance-shader-", dir=temp) as directory:
        paths = []
        for fixture, entry, profile, options, expected in cases:
            output = Path(directory) / f"{profile}.dxil"
            dxc_call(dxc, "-WX", "-E", entry, "-T", profile, "-Fo", output, *options, FIXTURES / fixture)
            dump = dxc_call(dxc, "-dumpbin", output)
            for pattern in expected:
                if not re.search(pattern, dump):
                    raise RuntimeError(f"{profile}: missing expected DXIL instruction {pattern}")
            paths.append((output, True))
        invalid = Path(directory) / "corrupt.dxil"
        valid = paths[0][0].read_bytes()
        if not valid.startswith(b"DXBC"):
            raise RuntimeError("DXC did not emit a DXIL container")
        invalid.write_bytes(b"BAD!" + valid[4:])
        validate(sdk_bin, [*paths, (invalid, False)])


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        sys.exit(f"Shader conformance failed: {error}")

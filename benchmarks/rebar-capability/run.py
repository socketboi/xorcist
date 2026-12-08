"""Audit BAR assignment and check mapped D3D12 uploads on a physical NVIDIA adapter."""

import argparse
import ctypes as c
import json
import statistics
import subprocess
import sys
import sysconfig
import time
import uuid
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path


PTR, U32, U64, HR = c.c_void_p, c.c_uint32, c.c_uint64, c.c_int32
OUT = c.POINTER(PTR)
MIB = 1024 ** 2
COPY = 3
GENERIC_READ = 0xAC3
COPY_DEST = 0x400
HEAP_UPLOAD, HEAP_READBACK, HEAP_GPU_UPLOAD = 2, 3, 5

# These public COM IIDs, layouts and vtable slots come from dxgi.h and d3d12.h.
IIDS = {
    "factory": "770aae78-f26f-4dba-a829-253c83d1b387",
    "device": "189819f1-1db6-4b57-be54-1821339b85f7",
    "resource": "696442be-a72e-4059-bc79-5b5c98040fad",
    "allocator": "6102dee4-af59-4b09-b999-b44d73f09b24",
    "list": "5b160d0f-ac1b-4185-8ba8-b3ae42a5a455",
    "queue": "0ec870a6-5d7e-4c22-8cfc-5baae07616ed",
    "fence": "0a753dcf-c4d8-4b91-adf6-be5a60d95a76",
}


class AdapterDesc(c.Structure):
    _fields_ = [
        ("name", c.c_wchar * 128), ("vendor", U32), ("device", U32),
        ("subsystem", U32), ("revision", U32), ("video", c.c_size_t),
        ("system_video", c.c_size_t), ("shared", c.c_size_t),
        ("luid_low", U32), ("luid_high", HR), ("flags", U32),
    ]


class HeapProperties(c.Structure):
    _fields_ = [(name, U32) for name in ("type", "cpu_page", "pool", "creation_node", "visible_node")]


class ResourceDesc(c.Structure):
    _fields_ = [
        ("dimension", U32), ("alignment", U64), ("width", U64), ("height", U32),
        ("depth", c.c_uint16), ("mips", c.c_uint16), ("format", U32),
        ("samples", U32), ("quality", U32), ("layout", U32), ("flags", U32),
    ]


class ByteRange(c.Structure):
    _fields_ = [("start", c.c_size_t), ("end", c.c_size_t)]


class QueueDesc(c.Structure):
    _fields_ = [("type", U32), ("priority", HR), ("flags", U32), ("node", U32)]


def iid(name):
    return (c.c_ubyte * 16).from_buffer_copy(uuid.UUID(IIDS[name]).bytes_le)


def com(obj, slot, result, *args):
    table = c.cast(obj, c.POINTER(c.POINTER(PTR))).contents
    return c.WINFUNCTYPE(result, PTR, *args)(table[slot])


def api(module, name, result, *args):
    function = getattr(module, name)
    function.restype, function.argtypes = result, args
    return function


def release(obj):
    com(obj, 2, U32)(obj)


def hex_hr(status):
    return f"0x{status & 0xFFFFFFFF:08X}"


def check(status, operation):
    if status < 0:
        raise RuntimeError(f"{operation}: {hex_hr(status)}")


def create(stack, call, interface, *args):
    obj = PTR()
    status = call(*args, iid(interface), c.byref(obj))
    if status >= 0:
        if not obj:
            raise RuntimeError(f"Creating {interface} returned a null object")
        stack.callback(release, obj)
    return status, obj


def adapter(stack, dxgi, device_id):
    make = api(dxgi, "CreateDXGIFactory1", HR, PTR, OUT)
    status, factory = create(stack, make, "factory")
    check(status, "CreateDXGIFactory1")
    enum = com(factory, 12, HR, U32, OUT)
    matches = []
    for index in range(64):
        obj = PTR()
        status = enum(factory, index, c.byref(obj))
        if hex_hr(status) == "0x887A0002":
            break
        check(status, "EnumAdapters1")
        stack.callback(release, obj)
        desc = AdapterDesc()
        check(com(obj, 10, HR, c.POINTER(AdapterDesc))(obj, c.byref(desc)), "GetDesc1")
        if desc.vendor == 0x10DE and desc.device == device_id and not desc.flags & 2:
            matches.append((obj, desc))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one physical NVIDIA adapter 10de:{device_id:04x}, found {len(matches)}")
    return matches[0]


def run_command(arguments):
    result = subprocess.run(arguments, capture_output=True, timeout=30, encoding="utf-8-sig", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{arguments[0]} exit {result.returncode}: {result.stderr.strip()}")
    return result.stdout.strip()


def pci_inventory(device_id):
    root = ET.fromstring(run_command(["nvidia-smi.exe", "-q", "-x"]))
    devices = [gpu for gpu in root.findall("gpu")
               if int(gpu.findtext("pci/pci_device_id", "0"), 16) == device_id << 16 | 0x10DE]
    if len(devices) != 1:
        raise RuntimeError(f"Expected one NVIDIA PCI entry, found {len(devices)}")
    gpu = devices[0]
    bar = int(gpu.findtext("bar1_memory_usage/total", "").split()[0])
    command = (
        "$ErrorActionPreference='Stop'; "
        f"$devices=@(Get-CimInstance Win32_PnPEntity | Where-Object PNPDeviceID -Like 'PCI\\VEN_10DE&DEV_{device_id:04X}*'); "
        "if ($devices.Count -ne 1) { throw 'Expected one Windows NVIDIA PCI device' }; "
        "$ranges=@(Get-CimAssociatedInstance -InputObject $devices[0] -Association Win32_PnPAllocatedResource "
        "-ResultClassName Win32_DeviceMemoryAddress | Select-Object StartingAddress,EndingAddress); "
        "ConvertTo-Json -InputObject $ranges -Compress"
    )
    ranges = json.loads(run_command(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]))
    windows = []
    for item in ranges:
        first, last = int(item["StartingAddress"]), int(item["EndingAddress"])
        windows.append({"start": first, "end": last, "bytes": last - first + 1})
    if not windows:
        raise RuntimeError("Windows did not enumerate any PCI memory windows")
    # Confirm a large BAR using observed aperture size and a matching high MMIO window.
    large = bar > 256 and any(item["start"] >= 2 ** 32 and item["bytes"] >= bar * MIB for item in windows)
    return {
        "driver": root.findtext("driver_version"),
        "bus_id": gpu.attrib["id"],
        "product": gpu.findtext("product_name"),
        "bar1_mib": bar,
        "windows": sorted(windows, key=lambda item: item["start"]),
        "large_bar_confirmed": large,
    }


def committed(stack, device, size, heap, state):
    call = com(device, 27, HR, c.POINTER(HeapProperties), U32, c.POINTER(ResourceDesc), U32, PTR, PTR, OUT)
    props = HeapProperties(heap, 0, 0, 1, 1)
    desc = ResourceDesc(1, 0, size, 1, 1, 1, 0, 1, 0, 1, 0)
    return create(stack, call, "resource", device, c.byref(props), 0, c.byref(desc), state, None)


def mapped(stack, resource, read, written):
    address = PTR()
    status = com(resource, 8, HR, U32, c.POINTER(ByteRange), OUT)(resource, 0, c.byref(read), c.byref(address))
    if status >= 0:
        if not address:
            raise RuntimeError("Map returned a null pointer")
        stack.callback(com(resource, 9, None, U32, c.POINTER(ByteRange)), resource, 0, c.byref(written))
    return status, address


def copy_test(device, kernel, size, samples, timeout, heap):
    with ExitStack() as stack:
        status, source = committed(stack, device, size, heap, GENERIC_READ)
        result = {"allocation_hresult": hex_hr(status), "map_hresult": None, "byte_check": None}
        if status < 0:
            return result
        status, source_data = mapped(stack, source, ByteRange(0, 0), ByteRange(0, size))
        result["map_hresult"] = hex_hr(status)
        if status < 0:
            return result
        status, destination = committed(stack, device, size, HEAP_READBACK, COPY_DEST)
        check(status, "CreateCommittedResource(READBACK)")
        status, destination_data = mapped(stack, destination, ByteRange(0, size), ByteRange(0, 0))
        check(status, "Map(READBACK)")

        make_queue = com(device, 8, HR, c.POINTER(QueueDesc), PTR, OUT)
        status, queue = create(stack, make_queue, "queue", device, c.byref(QueueDesc(COPY)))
        check(status, "CreateCommandQueue(COPY)")
        make_allocator = com(device, 9, HR, U32, PTR, OUT)
        status, allocator = create(stack, make_allocator, "allocator", device, COPY)
        check(status, "CreateCommandAllocator(COPY)")
        make_list = com(device, 12, HR, U32, U32, PTR, PTR, PTR, OUT)
        status, command_list = create(stack, make_list, "list", device, 0, COPY, allocator, None)
        check(status, "CreateCommandList(COPY)")
        com(command_list, 15, None, PTR, U64, PTR, U64, U64)(command_list, destination, 0, source, 0, size)
        check(com(command_list, 9, HR)(command_list), "Close(command list)")
        lists = (PTR * 1)(command_list)
        execute = com(queue, 10, None, U32, OUT)
        signal = com(queue, 14, HR, PTR, U64)
        make_fence = com(device, 36, HR, U64, U32, PTR, OUT)
        status, fence = create(stack, make_fence, "fence", device, 0, 0)
        check(status, "CreateFence")
        completed = com(fence, 8, U64)
        notify = com(fence, 9, HR, U64, PTR)
        wait = api(kernel, "WaitForSingleObject", U32, PTR, U32)
        event = api(kernel, "CreateEventW", PTR, PTR, U32, U32, c.c_wchar_p)(None, 0, 0, None)
        if not event:
            raise c.WinError()
        stack.callback(api(kernel, "CloseHandle", U32, PTR), event)
        cpu_times, gpu_times = [], []
        for value in range(1, samples + 2):
            payload = bytes([(value + 73) % 256]) * size
            start = time.perf_counter_ns()
            c.memmove(source_data, payload, size)
            cpu_end = time.perf_counter_ns()
            gpu_start = time.perf_counter_ns()
            execute(queue, 1, lists)
            try:
                check(signal(queue, fence, value), "COPY queue Signal")
                check(notify(fence, value, event), "SetEventOnCompletion")
                if wait(event, timeout) != 0:
                    raise RuntimeError("COPY fence timed out or its wait failed")
                reached = completed(fence)
                if not value <= reached < 2 ** 64 - 1:
                    raise RuntimeError(f"COPY fence ended with unexpected value {reached}")
            except RuntimeError:
                # The driver may still be using the COM objects. Leave cleanup
                # to process teardown; the caller will see a failed run.
                stack.pop_all()
                raise
            gpu_end = time.perf_counter_ns()
            if c.string_at(destination_data, size) != payload:
                result.update(byte_check=False, failed_sample=value)
                return result
            if value > 1:
                cpu_times.append((cpu_end - start) / 1e6)
                gpu_times.append((gpu_end - gpu_start) / 1e6)
        result.update(
            byte_check=True,
            cpu_write_ms=cpu_times,
            cpu_write_median_ms=statistics.median(cpu_times),
            submit_to_fence_ms=gpu_times,
            submit_to_fence_median_ms=statistics.median(gpu_times),
        )
        return result


def benchmark(args):
    dxgi = c.WinDLL("dxgi.dll", winmode=0x800)
    d3d = c.WinDLL("d3d12.dll", winmode=0x800)
    kernel = c.WinDLL("kernel32.dll", use_last_error=True)
    inventory = pci_inventory(args.device_id)
    with ExitStack() as stack:
        physical, desc = adapter(stack, dxgi, args.device_id)
        make = api(d3d, "D3D12CreateDevice", HR, PTR, U32, PTR, OUT)
        status, device = create(stack, make, "device", physical, 0xB000)
        check(status, "D3D12CreateDevice")
        options = (HR * 2)()
        query = com(device, 13, HR, U32, PTR, U32)
        status = query(device, 45, options, c.sizeof(options))
        size = args.mib * MIB
        report = {
            "schema": 1,
            "adapter": {"name": desc.name, "vendor_id": desc.vendor, "device_id": desc.device,
                        "dedicated_bytes": desc.video, "shared_bytes": desc.shared},
            "pci": inventory,
            "options16_hresult": hex_hr(status),
            "gpu_upload_heap_supported": bool(options[1]) if status >= 0 else None,
            "parameters": {"bytes": size, "samples": args.samples, "fence_timeout_ms": args.timeout_ms},
            "upload": copy_test(device, kernel, size, args.samples, args.timeout_ms, HEAP_UPLOAD),
            "gpu_upload": copy_test(device, kernel, size, args.samples, args.timeout_ms, HEAP_GPU_UPLOAD),
        }
    return report


def compare(current, baseline):
    if baseline["schema"] != current["schema"] or baseline["parameters"] != current["parameters"]:
        raise RuntimeError("Baseline schema, buffer size, sample count or timeout differs")
    if any(baseline["adapter"][name] != current["adapter"][name] for name in ("vendor_id", "device_id")):
        raise RuntimeError("Baseline and current adapters differ")
    comparison = {
        "baseline_bar1_mib": baseline["pci"]["bar1_mib"],
        "baseline_large_bar_confirmed": baseline["pci"]["large_bar_confirmed"],
        "driver_changed": baseline["pci"]["driver"] != current["pci"]["driver"],
        "baseline_options16_hresult": baseline["options16_hresult"],
        "baseline_gpu_upload_heap_supported": baseline["gpu_upload_heap_supported"],
        "baseline_gpu_upload_byte_check": baseline["gpu_upload"]["byte_check"],
        "baseline_gpu_upload_allocation_hresult": baseline["gpu_upload"]["allocation_hresult"],
    }
    for heap in ("upload", "gpu_upload"):
        old, new = baseline[heap], current[heap]
        comparison[f"{heap}_median_change_ms"] = {
            key: new[key] - old[key]
            for key in ("cpu_write_median_ms", "submit_to_fence_median_ms")
            if key in old and key in new
        }
    return comparison


def main():
    if sysconfig.get_platform() != "win-amd64":
        raise RuntimeError("Run with x64 Python on Windows")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=lambda value: int(value, 16), default=0x2702)
    parser.add_argument("--mib", type=int, default=4)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--timeout-ms", type=int, default=10000)
    parser.add_argument("--output", type=Path, help="write JSON outside the checkout")
    parser.add_argument("--compare", type=Path, help="earlier JSON report for matching parameters")
    parser.add_argument("--require-large-bar", action="store_true", help="fail if a large aperture is not observed")
    args = parser.parse_args()
    if not 0 <= args.device_id <= 0xFFFF:
        parser.error("--device-id must be a four-digit PCI device ID in hexadecimal")
    if not 1 <= args.mib <= 64 or not 1 <= args.samples <= 32 or not 1 <= args.timeout_ms <= 60000:
        parser.error("require --mib 1..64, --samples 1..32 and --timeout-ms 1..60000")
    if args.output and args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("write measured JSON outside the checkout")
    report = benchmark(args)
    if args.compare:
        report["comparison"] = compare(report, json.loads(args.compare.read_text(encoding="utf-8-sig")))
    content = json.dumps(report, indent=2)
    print(content)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    if not report["upload"]["byte_check"]:
        return 1
    gpu_bytes = report["gpu_upload"]["byte_check"]
    if gpu_bytes is False or (report["gpu_upload_heap_supported"] and gpu_bytes is None):
        return 1
    return int(args.require_large_bar and not report["pci"]["large_bar_confirmed"])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, ET.ParseError, subprocess.SubprocessError) as error:
        sys.exit(f"ReBAR capability test failed: {error}")

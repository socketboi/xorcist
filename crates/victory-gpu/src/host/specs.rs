//! The PC's parts for the stats panel (`VICTORY_PANEL_SPECS`): the CPU's name,
//! its clock now and its threads, the memory's size, speed and sticks, and the
//! card's name and memory. What does not change is read once; the CPU's clock
//! is read at each text, as Task Manager reads it (the processor's
//! performance against its base clock).

use std::sync::{Mutex, OnceLock};

/// What is read once.
struct Fixed {
    cpu: String,
    base_mhz: u32,
    threads: usize,
    ram_gb: f64,
    /// The memory's speed in MT/s (the configured one where the firmware
    /// gives it) and its sticks, from the firmware's SMBIOS tables.
    ram_speed: Option<(u32, u32)>,
}

fn fixed() -> &'static Fixed {
    static FIXED: OnceLock<Fixed> = OnceLock::new();
    FIXED.get_or_init(|| {
        let key = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0";
        let (_, total, _) = super::panel::pc_memory();
        Fixed {
            cpu: registry_string(key, "ProcessorNameString").map(|n| short_cpu(&n)).unwrap_or_else(|| "UNKNOWN".to_owned()),
            base_mhz: registry_dword(key, "~MHz").unwrap_or(0),
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
            ram_gb: total as f64 / (1u64 << 30) as f64,
            ram_speed: smbios_memory(),
        }
    })
}

/// The CPU's name as the panel's font can draw it, without the words every
/// name has.
fn short_cpu(name: &str) -> String {
    let mut s = name.to_ascii_uppercase();
    for cut in ["(R)", "(TM)", " CPU", " PROCESSOR", " WITH RADEON GRAPHICS", " W/ RADEON GRAPHICS"] {
        s = s.replace(cut, "");
    }
    if let Some(at) = s.find(" @ ") {
        s.truncate(at);
    }
    drawable(&s)
}

/// `s` in the font's characters, its runs of spaces made one.
pub(super) fn drawable(s: &str) -> String {
    let kept: String = s
        .to_ascii_uppercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || ".-/()+,_:%".contains(c) { c } else { ' ' })
        .collect();
    kept.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn registry_string(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let (key, value) = (wide(key), wide(value));
    let mut buffer = [0u16; 256];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: NUL-terminated names and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), value.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), buffer.as_mut_ptr().cast(), &mut bytes)
    };
    if status != 0 {
        return None;
    }
    let n = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..n]))
}

fn registry_dword(key: &str, value: &str) -> Option<u32> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW};
    let (key, value) = (wide(key), wide(value));
    let mut out = 0u32;
    let mut bytes = 4u32;
    // SAFETY: NUL-terminated names and room for a DWORD.
    let status = unsafe {
        RegGetValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), value.as_ptr(), RRF_RT_REG_DWORD, std::ptr::null_mut(), (&raw mut out).cast(), &mut bytes)
    };
    (status == 0).then_some(out)
}

/// The memory's speed (MT/s) and how many sticks, from the firmware's
/// SMBIOS tables (type 17, a memory device each).
fn smbios_memory() -> Option<(u32, u32)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemFirmwareTable, RSMB};
    // SAFETY: a size query, then a buffer of that size.
    let size = unsafe { GetSystemFirmwareTable(RSMB, 0, std::ptr::null_mut(), 0) };
    if size < 8 {
        return None;
    }
    let mut data = vec![0u8; size as usize];
    // SAFETY: as above.
    let got = unsafe { GetSystemFirmwareTable(RSMB, 0, data.as_mut_ptr(), size) };
    data.truncate(got.min(size) as usize);
    memory_devices(data.get(8..)?)
}

/// [`smbios_memory`] of the tables after the 8-byte header.
fn memory_devices(tables: &[u8]) -> Option<(u32, u32)> {
    let word = |s: &[u8], at: usize| s.get(at..at + 2).map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])));
    let (mut at, mut sticks, mut speed) = (0usize, 0u32, 0u32);
    while at + 4 <= tables.len() {
        let (kind, length) = (tables[at], usize::from(tables[at + 1]));
        if length < 4 || at + length > tables.len() {
            break;
        }
        let s = &tables[at..at + length];
        if kind == 17 {
            let size = word(s, 0x0C).unwrap_or(0);
            if size != 0 && size != 0xFFFF {
                sticks += 1;
                let configured = if length >= 0x22 { word(s, 0x20).unwrap_or(0) } else { 0 };
                let rated = word(s, 0x15).unwrap_or(0);
                let this = if configured != 0 && configured != 0xFFFF { configured } else { rated };
                if this != 0xFFFF {
                    speed = speed.max(this);
                }
            }
        }
        if kind == 127 {
            break;
        }
        // The strings after the formatted part end with two NULs.
        let mut end = at + length;
        while end + 1 < tables.len() && !(tables[end] == 0 && tables[end + 1] == 0) {
            end += 1;
        }
        at = end + 2;
    }
    (sticks > 0).then_some((speed, sticks))
}

/// The processors' performance now against their base clock, in percent
/// (`\Processor Information(_Total)\% Processor Performance`); none at the
/// first call, which starts the count.
fn performance() -> Option<f64> {
    use windows_sys::Win32::System::Performance::{
        PDH_FMT_COUNTERVALUE, PDH_FMT_DOUBLE, PdhAddEnglishCounterW, PdhCollectQueryData, PdhGetFormattedCounterValue, PdhOpenQueryW,
    };
    struct Query(usize, usize);
    static QUERY: OnceLock<Option<Mutex<Query>>> = OnceLock::new();
    let query = QUERY.get_or_init(|| {
        let (mut q, mut c) = (std::ptr::null_mut(), std::ptr::null_mut());
        let path = wide("\\Processor Information(_Total)\\% Processor Performance");
        // SAFETY: room for the handles; a NUL-terminated path.
        unsafe {
            if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 || PdhAddEnglishCounterW(q, path.as_ptr(), 0, &mut c) != 0 {
                return None;
            }
            PdhCollectQueryData(q);
        }
        Some(Mutex::new(Query(q as usize, c as usize)))
    });
    let q = query.as_ref()?.lock().ok()?;
    let mut value = PDH_FMT_COUNTERVALUE::default();
    // SAFETY: the query's own handles, kept for the process's life.
    unsafe {
        if PdhCollectQueryData(q.0 as _) != 0 {
            return None;
        }
        if PdhGetFormattedCounterValue(q.1 as _, PDH_FMT_DOUBLE, std::ptr::null_mut(), &mut value) != 0 || value.CStatus > 1 {
            return None;
        }
        Some(value.Anonymous.doubleValue)
    }
}

/// The card's name and its own memory in bytes.
fn card(host: &super::Host) -> Option<(String, u64)> {
    static CARD: OnceLock<Option<(String, u64)>> = OnceLock::new();
    CARD.get_or_init(|| {
        let adapter = host.adapter.as_ref()?;
        // SAFETY: a plain query.
        let desc = unsafe { adapter.GetDesc1() }.ok()?;
        let n = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..n]).to_ascii_uppercase();
        let name = name.replace("NVIDIA ", "").replace("AMD ", "").replace("(R)", "").replace("(TM)", "");
        Some((drawable(&name), desc.DedicatedVideoMemory as u64))
    })
    .clone()
}

/// The panel's lines of the PC's parts, each at most `columns` long.
pub(super) fn lines(host: &super::Host, columns: usize) -> Vec<String> {
    let f = fixed();
    let clock = match (performance(), f.base_mhz) {
        (Some(p), base) if base > 0 => format!("{:.2} GHZ", f64::from(base) * p / 100.0 / 1000.0),
        (_, base) if base > 0 => format!("BASE {:.2} GHZ", f64::from(base) / 1000.0),
        _ => String::new(),
    };
    let ram = match f.ram_speed {
        Some((speed, sticks)) if speed > 0 => format!("RAM {:.0} GB  {speed} MT/S  {sticks} STICKS", f.ram_gb),
        Some((_, sticks)) => format!("RAM {:.0} GB  {sticks} STICKS", f.ram_gb),
        None => format!("RAM {:.0} GB", f.ram_gb),
    };
    let gpu = match card(host) {
        Some((name, vram)) => format!("GPU {name}  {:.0} GB", vram as f64 / (1u64 << 30) as f64),
        None => "GPU UNKNOWN".to_owned(),
    };
    let mut out = vec![format!("CPU {}", f.cpu), format!("CPU {clock}  {} THREADS", f.threads), ram, gpu];
    for line in &mut out {
        line.truncate(columns);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_short_and_drawable() {
        assert_eq!(short_cpu("AMD Ryzen 7 7800X3D 8-Core Processor           "), "AMD RYZEN 7 7800X3D 8-CORE");
        assert_eq!(short_cpu("Intel(R) Core(TM) i9-14900K CPU @ 3.20GHz"), "INTEL CORE I9-14900K");
        assert_eq!(drawable("GeForce RTX 5090 [x]"), "GEFORCE RTX 5090 X");
    }

    #[test]
    fn memory_devices_of_a_table() {
        // two type-17 records (one empty slot), then the end record
        let mut t = Vec::new();
        for size in [16384u16, 0, 16384] {
            let mut s = vec![0u8; 0x28];
            s[0] = 17;
            s[1] = 0x28;
            s[0x0C..0x0E].copy_from_slice(&size.to_le_bytes());
            s[0x15..0x17].copy_from_slice(&6000u16.to_le_bytes());
            s[0x20..0x22].copy_from_slice(&5600u16.to_le_bytes());
            t.extend(s);
            t.extend([b'A', 0, 0]);
        }
        t.extend([127, 4, 0, 0, 0, 0]);
        assert_eq!(memory_devices(&t), Some((5600, 2)));
    }

    #[test]
    #[ignore = "reads this PC"]
    fn this_pc() {
        let f = fixed();
        eprintln!("{} {} MHz {} threads {:.1} GB {:?} perf {:?}", f.cpu, f.base_mhz, f.threads, f.ram_gb, f.ram_speed, performance());
    }
}

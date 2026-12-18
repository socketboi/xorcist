//! Execute the admission records of a captured queue segment in guest order.
//! Publication stops at the first failing command. These receipts witness
//! selector and descriptor admission independently of graphics replay.

use super::*;

const PUBLISH: &str = r#"
ByteAddressBuffer admitted : register(t0);
RWByteAddressBuffer receipts : register(u0);
cbuffer Bounds : register(b0) { uint first, count, command, prefixLo, prefixHi; }
[RootSignature("SRV(t0), UAV(u0), RootConstants(num32BitConstants=5,b0)")]
[numthreads(1,1,1)]
void main() {
    if (receipts.Load(0) != 0) return;
    for (uint i = 0; i < count; ++i) {
        uint row = first + i;
        uint4 result = admitted.Load4(16 * row);
        uint error = result.y;
        if (result.z != row || (error == 0 && result.x == 0xffffffff)) error = 8;
        if (error != 0) {
            receipts.Store4(0, uint4(command + 1, error, row, 0));
            return;
        }
    }
    receipts.Store4(16 * (command + 1), uint4(prefixLo, prefixHi, count, 1));
}
"#;

struct Programs {
    produce: Kernel,
    resolve: Kernel,
    publish: Kernel,
}

struct Storage {
    keys: ID3D12Resource,
    output: ID3D12Resource,
    receipts: ID3D12Resource,
    back: crate::texback::ReadBack,
    output_bytes: u64,
    receipt_bytes: u64,
}

impl Storage {
    fn new(host: &Host, workload: &Workload) -> Result<Self> {
        let output_bytes = workload.requests.len() as u64 * 16;
        let receipt_bytes = (workload.commands.len() as u64 + 1) * 16;
        let buffer = |bytes| host.uav_buffer_now(bytes).context("queue segment scratch");
        let keys = buffer(workload.requests.len() as u64 * 4)?;
        let output = buffer(output_bytes)?;
        let receipts = buffer(receipt_bytes)?;
        let back = host.read_back(output_bytes + receipt_bytes).context("queue segment readback")?;
        let list = host.new_list()?;
        let (upload, cpu) = host.upload_buffer_own(receipt_bytes).context("empty queue receipts")?;
        barrier(&list, &receipts, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: the upload and receipt buffer are sized for the same byte range.
        unsafe {
            std::ptr::write_bytes(cpu, 0, receipt_bytes as usize);
            list.list.CopyBufferRegion(&receipts, 0, &upload, 0, receipt_bytes);
        }
        barrier(&list, &receipts, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        submit(host, &list);
        Ok(Self { keys, output, receipts, back, output_bytes, receipt_bytes })
    }

    fn copy(&self, list: &HostList, buffer: &ID3D12Resource, source: u64, dest: u64, bytes: u64) {
        barrier(list, buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: callers select in-bounds rows of this arm's own buffers. The
        // readback is retained until all copies in this segment complete.
        unsafe { list.list.CopyBufferRegion(self.back.resource(), self.back.offset() + dest, buffer, source, bytes); }
        barrier(list, buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    }

    fn observe(&self, offset: u64, len: usize) -> &[Output] {
        // SAFETY: callers use the row-aligned range copied by the completed list.
        unsafe { std::slice::from_raw_parts(self.back.data().add(offset as usize).cast(), len) }
    }
}

fn record_command(list: &HostList, programs: &Programs, workload: &Workload, resident: &Resident,
    storage: &Storage, ordinal: usize, command: &Command) {
    let c = D3D12_RESOURCE_STATE_COMMON;
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let first = command.first as u32;
    let count = (command.end - command.first) as u32;
    let groups = count.div_ceil(WIDTH as u32);
    barrier(list, &storage.keys, c, uav);
    programs.produce.record(list, &[&resident.source], &storage.keys, &[count, first, workload.requests.len() as u32], groups);
    barrier(list, &storage.keys, uav, srv);
    barrier(list, &storage.output, c, uav);
    programs.resolve.record(list, &[&storage.keys, &resident.requests, &resident.records, &resident.versions],
        &storage.output, &[count, workload.snapshots.len() as u32, workload.rows.len() as u32,
            workload.versions.len() as u32, first], groups);
    barrier(list, &storage.keys, srv, c);
    barrier(list, &storage.output, uav, srv);
    barrier(list, &storage.receipts, c, uav);
    programs.publish.record(list, &[&storage.output], &storage.receipts,
        &[first, count, ordinal as u32, command.prefix as u32, (command.prefix >> 32) as u32], 1);
    // The following command can use these buffers only after publication.
    // The COMMON boundary works identically within or across Execute calls.
    barrier(list, &storage.receipts, uav, c);
    barrier(list, &storage.output, srv, c);
}

fn expected_receipts(workload: &Workload) -> Vec<Output> {
    let mut receipts = vec![[0; 4]; workload.commands.len() + 1];
    for (ordinal, command) in workload.commands.iter().enumerate() {
        if let Some(row) = (command.first..command.end).find(|&row| workload.expected[row][1] != 0) {
            receipts[0] = [(ordinal + 1) as u32, workload.expected[row][1], row as u32, 0];
            break;
        }
        receipts[ordinal + 1] = [command.prefix as u32, (command.prefix >> 32) as u32,
            (command.end - command.first) as u32, 1];
    }
    receipts
}

struct Sample {
    elapsed: Duration,
    submissions: u64,
    readbacks: usize,
    digest: blake3::Hash,
}

fn execute(host: &Host, programs: &Programs, workload: &Workload, resident: &Resident, serial: bool) -> Result<Sample> {
    let storage = Storage::new(host, workload)?;
    let receipts = expected_receipts(workload);
    let submissions = crate::host::submissions().0;
    let start = Instant::now();
    let mut readbacks = 0;
    let mut verified_rows = 0;
    let mut list = host.new_list()?;
    for (ordinal, command) in workload.commands.iter().enumerate() {
        record_command(&list, programs, workload, resident, &storage, ordinal, command);
        if serial {
            let first = command.first as u64 * 16;
            let bytes = (command.end - command.first) as u64 * 16;
            let receipt = (ordinal as u64 + 1) * 16;
            storage.copy(&list, &storage.output, first, first, bytes);
            storage.copy(&list, &storage.receipts, 0, storage.output_bytes, 16);
            storage.copy(&list, &storage.receipts, receipt, storage.output_bytes + receipt, 16);
            submit(host, &list);
            readbacks += 1;
            verified_rows = command.end;
            if storage.observe(storage.output_bytes, 1)[0][0] != 0 { break }
            if ordinal + 1 < workload.commands.len() { list = host.new_list()?; }
        }
    }
    if !serial {
        storage.copy(&list, &storage.output, 0, 0, storage.output_bytes);
        storage.copy(&list, &storage.receipts, 0, storage.output_bytes, storage.receipt_bytes);
        submit(host, &list);
        readbacks += 1;
        verified_rows = workload.expected.len();
    }
    let elapsed = start.elapsed();
    let rows = storage.observe(0, verified_rows);
    let receipt_count = if serial { readbacks + 1 } else { receipts.len() };
    let observed_receipts = storage.observe(storage.output_bytes, receipt_count);
    ensure!(rows == &workload.expected[..verified_rows], "selector bytes differ from the captured segment");
    ensure!(observed_receipts == &receipts[..receipt_count], "segment published a command out of order or after an error");
    let mut digest = blake3::Hasher::new();
    for word in rows.as_flattened().iter().chain(observed_receipts.as_flattened()) {
        digest.update(&word.to_le_bytes());
    }
    Ok(Sample { elapsed, submissions: crate::host::submissions().0 - submissions, readbacks, digest: digest.finalize() })
}

#[test]
#[ignore = "requires RTX or WARP with SM 6.6 and a captured queue segment"]
fn compiled_segment_replays_captured_admission_in_order() -> Result<()> {
    let path = std::env::var_os("XORCIST_QUEUE_SEGMENT_REPLAY").context("captured queue segment")?;
    let mut workload = Workload::read(Path::new(&path))?;
    ensure!((8..=256).contains(&workload.commands.len()) && workload.commands.windows(2).all(|pair| pair[0].prefix < pair[1].prefix),
        "expected one contiguous ordered segment from the capture");
    ensure!(workload.requests.len() <= u32::MAX as usize / 56 && workload.commands.iter().all(|command|
        (command.end - command.first).div_ceil(WIDTH) <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION as usize),
        "segment exceeds RAW addressing or dispatch limits");
    let host = crate::host::host().context("native Direct D3D12 host")?;
    let (adapter, _) = host.adapter_name().context("selected adapter")?;
    let programs = Programs {
        produce: Kernel::new(host, "capture segment selector producer", PRODUCE)?,
        resolve: Kernel::new(host, "capture segment resident resolver", RESOLVE)?,
        publish: Kernel::new(host, "capture segment ordered publication", PUBLISH)?,
    };
    let resident = Resident::stage(host, &workload)?;
    let mut serial_times = Vec::new();
    let mut compiled_times = Vec::new();
    let mut digest = None;
    for trial in 0..6 {
        let (serial, compiled) = if trial % 2 == 0 {
            (execute(host, &programs, &workload, &resident, true)?, execute(host, &programs, &workload, &resident, false)?)
        } else {
            let compiled = execute(host, &programs, &workload, &resident, false)?;
            (execute(host, &programs, &workload, &resident, true)?, compiled)
        };
        ensure!(serial.readbacks == workload.commands.len() && compiled.readbacks == 1);
        ensure!(serial.submissions == workload.commands.len() as u64 && compiled.submissions == 1);
        ensure!(serial.digest == compiled.digest && *digest.get_or_insert(serial.digest) == serial.digest,
            "admitted bytes changed across identical submissions");
        if trial != 0 {
            serial_times.push(serial.elapsed);
            compiled_times.push(compiled.elapsed);
        }
    }
    serial_times.sort_unstable();
    compiled_times.sort_unstable();
    let serial = serial_times[2];
    let compiled = compiled_times[2];
    let digest = digest.context("segment result digest")?;
    eprintln!("{adapter}: {} captured commands, {} request rows, {} observed selections, serial {serial:?}, compiled {compiled:?}, readbacks {} -> 1, bytes BLAKE3 {digest}",
        workload.commands.len(), workload.requests.len(), workload.observed, workload.commands.len());
    let failing_command = workload.commands.len() / 2;
    let invalid = workload.commands[failing_command].first;
    let before = workload.requests[invalid];
    workload.requests[invalid][7] ^= 1;
    workload.expected[invalid][0] = ABSENT;
    workload.expected[invalid][1] = 4;
    let resident = Resident::stage(host, &workload)?;
    ensure!(execute(host, &programs, &workload, &resident, true)?.readbacks == failing_command + 1);
    execute(host, &programs, &workload, &resident, false)?;

    let [isolated, overlaps] = Workload::physical_alias_decisions(host)?;
    ensure!(isolated && !overlaps);
    workload.requests[invalid] = before;
    workload.requests[invalid][13] = u32::from(overlaps);
    workload.expected[invalid][1] = 7;
    let resident = Resident::stage(host, &workload)?;
    ensure!(execute(host, &programs, &workload, &resident, true)?.readbacks == failing_command + 1);
    execute(host, &programs, &workload, &resident, false)?;
    ensure!(host.log_messages().is_none(), "D3D12 debug layer rejected the segment");
    Ok(())
}

//! A deliberately narrow proof of a 2D DispatchThreadID store. Closed control
//! flow and all resource-handle uses must be accounted for before giving a
//! Dispatch credit for initializing any bytes in a reserved buffer.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use anyhow::Context;

use super::{Index, call, code_line, index_from, is_ssa, number};

pub(in crate::replay::native) struct TextureStore {
    pub register: u32,
    pub space: u32,
    pub source: Index,
    threads: [u32; 3],
}

impl TextureStore {
    pub fn range(&self, groups: [u32; 3], dimensions: [u32; 2], offset: u64, buffer_len: u64) -> Option<Range<u64>> {
        let [width, height] = dimensions;
        if width == 0 || height == 0 || !offset.is_multiple_of(4)
            || groups[0].checked_mul(self.threads[0])? < width
            || groups[1].checked_mul(self.threads[1])? < height
            || groups[2].checked_mul(self.threads[2])? != 1
        {
            return None;
        }
        let bytes = u64::from(width).checked_mul(u64::from(height))?.checked_mul(4)?;
        let end = offset.checked_add(bytes)?;
        // DXIL computes a 32-bit byte offset, including on the last texel.
        (bytes <= 1u64 << u32::BITS && end <= buffer_len).then_some(offset..end)
    }
}

pub(super) fn prove(text: &str, psv: Option<&[u8]>, indices: &BTreeSet<Index>) -> Option<TextureStore> {
    if indices.len() != 1 {
        return None;
    }
    let source = *indices.first()?;
    let (entry, blocks) = function(text)?;
    let [start, write, done] = blocks.as_slice() else { return None };
    let [ret] = done.code.as_slice() else { return None };
    if *ret != "ret void" {
        return None;
    }
    let (guard, start_code) = start.code.split_last()?;
    let [outside, skip, execute] = fields(guard.strip_prefix("br i1 ")?)?;
    if label(skip)? != done.label || label(execute)? != write.label {
        return None;
    }
    let (next, write_code) = write.code.split_last()?;
    if label(next.strip_prefix("br ")?)? != done.label {
        return None;
    }
    let (store, write_code) = write_code.split_last()?;
    let store = call(store, "void", "rawBufferStore.i32").ok()?;
    let [opcode, uav, address, element, color, spare1, spare2, spare3, mask, align] = fields(store)?;
    if [opcode, element, spare1, spare2, spare3, mask, align]
        != ["i32 140", "i32 undef", "i32 undef", "i32 undef", "i32 undef", "i8 1", "i32 4"]
    {
        return None;
    }

    let mut defs = BTreeMap::new();
    for (position, line) in start_code.iter().chain(write_code).enumerate() {
        let (id, rhs) = line.split_once(" = ")?;
        if !is_ssa(id) || defs.insert(id, Def { rhs, position }).is_some() {
            return None;
        }
    }
    // At most a small acyclic color expression is interesting for this proof.
    if defs.len() > 64 {
        return None;
    }
    let mut proof = Proof { defs, seen: BTreeSet::new() };
    let guard = proof.get(outside, start_code.len())?;
    let compares = fields::<2>(guard.rhs.strip_prefix("or i1 ")?)?;
    let tests = [proof.compare(compares[0], guard.position)?, proof.compare(compares[1], guard.position)?];
    let [x, y] = match tests {
        [x, y] if x.axis == 0 && y.axis == 1 => [x, y],
        [y, x] if x.axis == 0 && y.axis == 1 => [x, y],
        _ => return None,
    };
    if x.dimensions != y.dimensions {
        return None;
    }
    let load = proof.get(x.dimensions, x.dimension_at.min(y.dimension_at))?;
    let ["i32 72", texture, "i32 0"] = fields(call(load.rhs, "%dx.types.Dimensions", "getDimensions").ok()?)?
        else { return None };
    let texture = texture.strip_prefix("%dx.types.Handle ")?;
    if proof.texture(texture, load.position)? != source {
        return None;
    }
    let at = start_code.len() + write_code.len();
    proof.address(address.strip_prefix("i32 ")?, at, x, y)?;
    let (register, space) = proof.uav(uav.strip_prefix("%dx.types.Handle ")?, at)?;
    proof.color(color.strip_prefix("i32 ")?, at, texture, x.thread, y.thread, 0)?;
    if proof.seen.len() != proof.defs.len() {
        return None;
    }

    let threads = thread_group(text, entry)?;
    (threads == psv_group(psv?)?).then_some(TextureStore { register, space, source, threads })
}

struct Block<'a> {
    label: &'a str,
    code: Vec<&'a str>,
}

fn function(text: &str) -> Option<(&str, Vec<Block<'_>>)> {
    let mut lines = text.lines();
    let entry = lines.find_map(|line| code_line(line).strip_prefix("define void @"))?
        .strip_suffix("() {")?;
    let mut blocks = vec![Block { label: "", code: Vec::new() }];
    for raw in lines {
        let line = code_line(raw);
        let name = raw.trim().strip_prefix("; <label>:").and_then(|block| block.split_whitespace().next())
            .or_else(|| line.strip_suffix(':'));
        if let Some(name) = name {
            if blocks.len() == 3 || name.is_empty() || blocks.iter().any(|block| block.label == name) {
                return None;
            }
            blocks.push(Block { label: name, code: Vec::new() });
        } else if line == "}" {
            return Some((entry, blocks));
        } else if !line.is_empty() {
            blocks.last_mut()?.code.push(line);
        }
    }
    None
}

fn fields<const N: usize>(text: &str) -> Option<[&str; N]> {
    let mut parts = text.split(", ");
    let result = std::array::from_fn(|_| parts.next().unwrap_or(""));
    (parts.next().is_none() && result.iter().all(|part| !part.is_empty())).then_some(result)
}

fn label(target: &str) -> Option<&str> {
    target.strip_prefix("label %")
}

#[derive(Clone, Copy)]
struct Def<'a> {
    rhs: &'a str,
    position: usize,
}

#[derive(Clone, Copy)]
struct Compare<'a> {
    axis: u32,
    thread: &'a str,
    dimension: &'a str,
    dimensions: &'a str,
    dimension_at: usize,
}

struct Proof<'a> {
    defs: BTreeMap<&'a str, Def<'a>>,
    seen: BTreeSet<&'a str>,
}

impl<'a> Proof<'a> {
    fn get(&mut self, id: &'a str, before: usize) -> Option<Def<'a>> {
        let def = *self.defs.get(id)?;
        if def.position >= before {
            return None;
        }
        self.seen.insert(id);
        Some(def)
    }

    fn annotation(&mut self, id: &'a str, before: usize, properties: &str) -> Option<(&'a str, usize)> {
        let def = self.get(id, before)?;
        let (handle, actual) = call(def.rhs, "%dx.types.Handle", "annotateHandle").ok()?
            .strip_prefix("i32 216, %dx.types.Handle ")?.split_once(", ")?;
        (actual == properties).then_some((handle, def.position))
    }

    fn texture(&mut self, id: &'a str, before: usize) -> Option<Index> {
        let (heap, before) = self.annotation(id, before, "%dx.types.ResourceProperties { i32 2, i32 1029 }")?;
        let def = self.get(heap, before)?;
        let ["i32 218", index, "i1 false", "i1 false" | "i1 true"] =
            fields(call(def.rhs, "%dx.types.Handle", "createHandleFromHeap").ok()?)? else { return None };
        // The existing descriptor-index proof visits a linear SSA chain
        // (shift, extract, load, annotate, static CBuffer binding).
        let mut before = def.position;
        index_from(index.strip_prefix("i32 ")?, |id| {
            let def = self.get(id, before).context("invalid texture-index SSA dependency")?;
            before = def.position;
            Ok(def.rhs)
        }).ok()
    }

    fn compare(&mut self, id: &'a str, before: usize) -> Option<Compare<'a>> {
        let comparison = self.get(id, before)?;
        let [thread, dimension] = fields(comparison.rhs.strip_prefix("icmp uge i32 ")?)?;
        let thread_id = self.get(thread, comparison.position)?;
        let ["i32 93", axis] = fields(call(thread_id.rhs, "i32", "threadId.i32").ok()?)? else { return None };
        let axis = number(axis.strip_prefix("i32 ")?).ok()?;
        if axis > 1 {
            return None;
        }
        let extract = self.get(dimension, comparison.position)?;
        let [dimensions, component] = fields(extract.rhs.strip_prefix("extractvalue %dx.types.Dimensions ")?)?;
        (number(component).ok()? == axis).then_some(Compare {
            axis, thread, dimension, dimensions, dimension_at: extract.position,
        })
    }

    fn address(&mut self, id: &'a str, before: usize, x: Compare<'a>, y: Compare<'a>) -> Option<()> {
        let offset = self.get(id, before)?;
        let [pixel, "2"] = fields(offset.rhs.strip_prefix("shl i32 ")?)? else { return None };
        let pixel = self.get(pixel, offset.position)?;
        let [a, b] = fields(pixel.rhs.strip_prefix("add i32 ")?)?;
        let row = if a == x.thread { b } else if b == x.thread { a } else { return None };
        self.get(x.thread, pixel.position)?;
        let row = self.get(row, pixel.position)?;
        let pair = fields(row.rhs.strip_prefix("mul i32 ")?)?;
        self.get(x.dimension, row.position)?;
        self.get(y.thread, row.position)?;
        (pair == [x.dimension, y.thread] || pair == [y.thread, x.dimension]).then_some(())
    }

    fn uav(&mut self, id: &'a str, before: usize) -> Option<(u32, u32)> {
        let (binding, before) = self.annotation(id, before, "%dx.types.ResourceProperties { i32 4107, i32 0 }")?;
        let binding = self.get(binding, before)?;
        let (range, suffix) = call(binding.rhs, "%dx.types.Handle", "createHandleFromBinding").ok()?
            .strip_prefix("i32 217, %dx.types.ResBind { ")?.split_once(" }, ")?;
        let [first, last, space, "i8 1"] = fields(range)? else { return None };
        let [index, "i1 false"] = fields(suffix)? else { return None };
        let register = number(first.strip_prefix("i32 ")?).ok()?;
        if number(last.strip_prefix("i32 ")?).ok()? != register
            || number(index.strip_prefix("i32 ")?).ok()? != register
        {
            return None;
        }
        Some((register, number(space.strip_prefix("i32 ")?).ok()?))
    }

    fn color(&mut self, value: &'a str, before: usize, texture: &str, x: &str, y: &str, depth: u8) -> Option<()> {
        if depth == 8 {
            return None;
        }
        if !is_ssa(value) {
            return number(value).ok().map(|_| ());
        }
        let def = self.get(value, before)?;
        if let Some(args) = def.rhs.strip_prefix("or i32 ") {
            let [a, b] = fields(args)?;
            self.color(a, def.position, texture, x, y, depth + 1)?;
            return self.color(b, def.position, texture, x, y, depth + 1);
        }
        if let Some(args) = def.rhs.strip_prefix("shl i32 ") {
            let [source, shift] = fields(args)?;
            if number(shift).ok()? >= u32::BITS {
                return None;
            }
            return self.color(source, def.position, texture, x, y, depth + 1);
        }
        let [texel, component] = fields(def.rhs.strip_prefix("extractvalue %dx.types.ResRet.i32 ")?)?;
        if number(component).ok()? >= 4 {
            return None;
        }
        let load = self.get(texel, def.position)?;
        let ["i32 66", handle, "i32 0", sx, sy, "i32 undef", "i32 undef", "i32 undef", "i32 undef"] =
            fields(call(load.rhs, "%dx.types.ResRet.i32", "textureLoad.i32").ok()?)? else { return None };
        let handle = handle.strip_prefix("%dx.types.Handle ")?;
        let sx = sx.strip_prefix("i32 ")?;
        let sy = sy.strip_prefix("i32 ")?;
        if handle != texture || sx != x || sy != y {
            return None;
        }
        self.get(handle, load.position)?;
        self.get(sx, load.position)?;
        self.get(sy, load.position)?;
        Some(())
    }
}

fn thread_group(text: &str, entry: &str) -> Option<[u32; 3]> {
    let mut nodes = BTreeMap::new();
    for line in text.lines().map(code_line) {
        if line.starts_with('!')
            && let Some((id, node)) = line.split_once(" = !{")
            && nodes.insert(id, node.strip_suffix('}')?).is_some()
        {
            return None;
        }
    }
    let [function, _, "null", _, props] = fields(nodes.get(nodes.get("!dx.entryPoints")?)?)? else { return None };
    if function.strip_prefix("void ()* @")? != entry {
        return None;
    }
    let ["i32 0", flags, "i32 4", shape] = fields(nodes.get(props)?)? else { return None };
    flags.strip_prefix("i64 ")?.parse::<u64>().ok()?;
    let [x, y, z] = fields(nodes.get(shape)?)?;
    let axes = [x, y, z].map(|axis| number(axis.strip_prefix("i32 ")?).ok());
    let [Some(x), Some(y), Some(z)] = axes else { return None };
    (x != 0 && y != 0 && z != 0 && x.checked_mul(y)?.checked_mul(z)? <= 1024).then_some([x, y, z])
}

fn psv_group(data: &[u8]) -> Option<[u32; 3]> {
    let at = |offset| Some(u32::from_le_bytes(data.get(offset..offset + 4)?.try_into().ok()?));
    // PSVRuntimeInfo2 adds per-dimension dispatch group size.
    let len = at(0)? as usize;
    (len >= 48 && len.checked_add(4)? <= data.len()).then_some([at(40)?, at(44)?, at(48)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASM: &str = r#"
define void @main() {
  %uav = call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, %dx.types.ResBind { i32 3, i32 3, i32 2, i8 1 }, i32 3, i1 false)
  %heap = call %dx.types.Handle @dx.op.createHandleFromHeap(i32 218, i32 17, i1 false, i1 false)
  %tex = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %heap, %dx.types.ResourceProperties { i32 2, i32 1029 })
  %dims = call %dx.types.Dimensions @dx.op.getDimensions(i32 72, %dx.types.Handle %tex, i32 0)
  %w = extractvalue %dx.types.Dimensions %dims, 0
  %h = extractvalue %dx.types.Dimensions %dims, 1
  %x = call i32 @dx.op.threadId.i32(i32 93, i32 0)
  %y = call i32 @dx.op.threadId.i32(i32 93, i32 1)
  %col = icmp uge i32 %x, %w
  %row = icmp uge i32 %y, %h
  %outside = or i1 %col, %row
  br i1 %outside, label %done, label %write

write:
  %sample = call %dx.types.ResRet.i32 @dx.op.textureLoad.i32(i32 66, %dx.types.Handle %tex, i32 0, i32 %x, i32 %y, i32 undef, i32 undef, i32 undef, i32 undef)
  %value = extractvalue %dx.types.ResRet.i32 %sample, 0
  %linear = mul i32 %w, %y
  %pixel = add i32 %linear, %x
  %byte = shl i32 %pixel, 2
  %out = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %uav, %dx.types.ResourceProperties { i32 4107, i32 0 })
  call void @dx.op.rawBufferStore.i32(i32 140, %dx.types.Handle %out, i32 %byte, i32 undef, i32 %value, i32 undef, i32 undef, i32 undef, i8 1, i32 4)
  br label %done

done:
  ret void
}
!dx.entryPoints = !{!1}
!1 = !{void ()* @main, !"main", null, !2, !3}
!3 = !{i32 0, i64 0, i32 4, !4}
!4 = !{i32 8, i32 8, i32 1}
"#;

    fn synthetic(text: &str) -> Option<TextureStore> {
        let mut psv = [0; 52];
        for (start, value) in [(0, 48u32), (40, 8), (44, 8), (48, 1)] {
            psv[start..start + 4].copy_from_slice(&value.to_le_bytes());
        }
        prove(text, Some(&psv), &BTreeSet::from([Index::Immediate(17)]))
    }

    #[test]
    fn must_write_covers_only_the_proved_texels() {
        let proof = synthetic(ASM).expect("a proven row-major store");
        assert_eq!((proof.register, proof.space, proof.source), (3, 2, Index::Immediate(17)));
        assert_eq!(proof.range([16, 16, 1], [127, 128], 0, 65536), Some(0..65024));
        assert_eq!(proof.range([16, 16, 1], [127, 128], 4, 65536), Some(4..65028));
        assert_eq!(proof.range([15, 16, 1], [127, 128], 0, 65536), None);
        assert_eq!(proof.range([16, 16, 2], [127, 128], 0, 65536), None);
        assert_eq!(proof.range([16, 16, 1], [127, 128], 0, 65023), None);
        assert_eq!(proof.range([8192, 8192, 1], [65536, 65536], 0, u64::MAX), None);
    }

    #[test]
    fn must_write_rejects_unproved_paths_and_other_uav_uses() {
        for (old, new) in [
            ("label %done, label %write", "label %write, label %done"),
            ("br label %done", "br label %write"),
            ("icmp uge i32 %y, %h", "icmp ugt i32 %y, %h"),
            ("mul i32 %w, %y", "mul i32 %h, %y"),
            ("shl i32 %pixel, 2", "shl i32 %pixel, 3"),
            ("i8 1, i32 4)", "i8 3, i32 4)"),
            ("i32 3, i1 false)", "i32 4, i1 false)"),
            ("write:", "write:\n  %extra = call i32 @dx.op.atomicBinOp.i32(i32 78, %dx.types.Handle %uav)"),
            ("i32 8, i32 8, i32 1", "i32 4, i32 8, i32 1"),
            ("void ()* @main", "void ()* @other"),
            ("i32 1029", "i32 1028"),
        ] {
            assert!(synthetic(&ASM.replace(old, new)).is_none(), "accepted {new}");
        }
    }

    #[test]
    fn installed_dxc_proves_a_texture_dispatch_without_running_it() -> anyhow::Result<()> {
        if crate::hlsl::dxc_library().is_err() {
            return Ok(());
        }
        let dxil = crate::hlsl::dxc_compile_for("replay UAV coverage proof", r#"
cbuffer Binding : register(b0) { uint descriptorOffset; }
RWByteAddressBuffer output : register(u0);
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID) {
    Texture2D<uint4> tex = ResourceDescriptorHeap[descriptorOffset / 32];
    uint width, height;
    tex.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    uint4 rgba = tex.Load(int3(id.xy, 0));
    output.Store((id.y * width + id.x) * 4, rgba.x | (rgba.y << 8) | (rgba.z << 16) | (rgba.w << 24));
}
"#, "main", "cs_6_6")?;
        let (indices, store) = super::super::prove_direct(&dxil)?;
        let proof = store.context("installed DXC did not prove the pure root UAV overwrite")?;
        assert_eq!(indices, BTreeSet::from([super::super::Binding {
            index: Index::RootDword { register: 0, space: 0, dword: 0, shift: 5 },
            addend: 0, view: super::super::ViewType::RgbaUint2D,
        }]));
        assert_eq!((proof.register, proof.space), (0, 0));
        assert_eq!(proof.range([16, 16, 1], [127, 128], 0, 65536), Some(0..65024));
        Ok(())
    }
}

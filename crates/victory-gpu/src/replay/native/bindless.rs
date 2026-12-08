//! Gen9 reference tooling d3d12_root_signature_flags_xs and d3d12shader_xs.h permit
//! shader instructions to address the physical resource heap directly.
//! Diagnostic replay uses the installed Windows DXC to prove the indices
//! of the subset it can reconstruct. Root flags and DXIL remain untouched.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use victory_shader::dxbc::{Container, FourCC};
use windows::Win32::Graphics::Direct3D::Dxc::{
    CLSID_DxcCompiler, DXC_OUT_DISASSEMBLY, DxcBuffer, IDxcBlobUtf8, IDxcCompiler3, IDxcResult,
};
use windows::Win32::System::LibraryLoader::GetProcAddress;
use windows::core::{GUID, HRESULT, Interface, s};

mod texture_store;
pub(super) use texture_store::TextureStore;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Index {
    Immediate(u32),
    RootDword { register: u32, space: u32, dword: usize, shift: u32 },
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum ViewType {
    RgbaUint2D,
    Depth { array: bool },
    Stencil { array: bool },
    DepthUav { array: bool },
    StencilUav { array: bool },
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Binding {
    pub index: Index,
    pub addend: u32,
    pub view: ViewType,
}

pub(super) fn prove_direct(shader: &[u8]) -> Result<(BTreeSet<Binding>, Option<TextureStore>)> {
    const LIMIT: usize = 4 << 20;
    ensure!(!shader.is_empty() && shader.len() <= LIMIT, "unsupported direct heap DXIL size");
    // The feature bits are identical in the Gen9 and Windows shader headers.
    const RESOURCE_HEAP_INDEXING: u64 = 0x0200_0000;
    const SAMPLER_HEAP_INDEXING: u64 = 0x0400_0000;
    let container = Container::parse(shader)?;
    let feature = container.part(FourCC::SFI0).context("direct heap DXIL lacks shader feature metadata")?;
    let feature = u64::from_le_bytes(feature.data.try_into().context("invalid DXIL shader feature metadata")?);
    ensure!(feature & SAMPLER_HEAP_INDEXING == 0, "direct sampler heap access is unsupported");
    type Create = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut std::ffi::c_void) -> HRESULT;
    static CREATE: OnceLock<windows::core::Result<Create>> = OnceLock::new();
    // SAFETY: the installed compiler's entry point is called with its documented
    // ABI. Shader and result blobs are live for all borrowed slices.
    unsafe {
        let create = CREATE.get_or_init(|| {
            let library = crate::hlsl::dxc_library()?;
            let address = GetProcAddress(library, s!("DxcCreateInstance")).ok_or_else(windows::core::Error::from_thread)?;
            Ok(std::mem::transmute::<unsafe extern "system" fn() -> isize, Create>(address))
        }).as_ref().map_err(Clone::clone).context("Windows DXC is required to prove direct heap indices")?;
        let mut raw = std::ptr::null_mut();
        create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut raw).ok()?;
        ensure!(!raw.is_null(), "DXC returned no compiler");
        let compiler = IDxcCompiler3::from_raw(raw);
        let buffer = DxcBuffer { Ptr: shader.as_ptr().cast(), Size: shader.len(), Encoding: 0 };
        let result: IDxcResult = compiler.Disassemble(&buffer)?;
        result.GetStatus()?.ok()?;
        let mut text: Option<IDxcBlobUtf8> = None;
        result.GetOutput(DXC_OUT_DISASSEMBLY, std::ptr::null_mut(), &mut text)?;
        let text = text.context("DXC did not produce direct heap disassembly")?;
        let len = text.GetStringLength();
        let pointer = text.GetStringPointer().as_ptr();
        ensure!((1..=LIMIT).contains(&len) && !pointer.is_null(), "unsupported direct heap DXIL disassembly");
        let text = std::slice::from_raw_parts(pointer, len);
        let text = std::str::from_utf8(text)?;
        let bindings = parse(text)?;
        ensure!(bindings.is_empty() == (feature & RESOURCE_HEAP_INDEXING == 0),
            "direct heap analysis disagrees with DXIL shader features");
        let store = if let Some(binding) = bindings.first().filter(|binding| bindings.len() == 1
            && binding.addend == 0 && binding.view == ViewType::RgbaUint2D)
        {
            texture_store::prove(text, container.part(FourCC::PSV0).map(|part| part.data), &BTreeSet::from([binding.index]))
        } else {
            None
        };
        Ok((bindings, store))
    }
}

const HEAP_OP: &str = "@dx.op.createHandleFromHeap";

fn parse(text: &str) -> Result<BTreeSet<Binding>> {
    let lines: Vec<_> = text.lines().map(code_line).collect();
    ensure!(lines.iter().filter(|line| line.starts_with("define ")).count() == 1,
        "direct heap analysis requires one DXIL function");
    let mut definitions = BTreeMap::new();
    for line in &lines {
        if let Some((id, rhs)) = line.split_once(" = ")
            && is_ssa(id)
        {
            ensure!(definitions.insert(id, rhs).is_none(), "ambiguous DXIL SSA value");
        }
    }
    let mut bindings = BTreeSet::new();
    for (count, line) in lines.iter().filter(|line| line.contains(HEAP_OP) && !line.starts_with("declare ")).enumerate() {
        ensure!(count < 256, "too many direct heap instructions");
        let (id, rhs) = line.split_once(" = ").filter(|(id, _)| is_ssa(id))
            .context("unsupported reference to direct heap intrinsic")?;
        let args = call(rhs, "%dx.types.Handle", "createHandleFromHeap")?;
        let mut args = args.split(", ");
        ensure!(args.next() == Some("i32 218"), "invalid direct heap opcode");
        let index = typed(args.next().context("missing direct heap index")?, "i32 ")?;
        ensure!(args.next() == Some("i1 false"), "direct sampler heap access is unsupported");
        ensure!(matches!(args.next(), Some("i1 true" | "i1 false")) && args.next().is_none(),
            "malformed direct heap intrinsic");
        let mut users = lines.iter().map(|line| line.split_once(" = ").map_or(*line, |(_, rhs)| rhs))
            .filter(|rhs| operands(rhs).any(|value| value == id));
        let user = users.next().context("missing descriptor type annotation")?;
        ensure!(users.next().is_none(), "direct heap handle escapes its descriptor type annotation");
        let annotation = call(user, "%dx.types.Handle", "annotateHandle")?;
        let (handle, properties) = annotation.strip_prefix("i32 216, %dx.types.Handle ")
            .and_then(|args| args.split_once(", ")).context("invalid direct heap descriptor annotation")?;
        ensure!(handle == id, "invalid direct heap texture annotation");
        let view = match properties {
            "%dx.types.ResourceProperties { i32 2, i32 1029 }" => ViewType::RgbaUint2D,
            "%dx.types.ResourceProperties { i32 2, i32 265 }" => ViewType::Depth { array: false },
            "%dx.types.ResourceProperties { i32 7, i32 265 }" => ViewType::Depth { array: true },
            "%dx.types.ResourceProperties { i32 2, i32 517 }" => ViewType::Stencil { array: false },
            "%dx.types.ResourceProperties { i32 7, i32 517 }" => ViewType::Stencil { array: true },
            "%dx.types.ResourceProperties { i32 4098, i32 265 }" => ViewType::DepthUav { array: false },
            "%dx.types.ResourceProperties { i32 4103, i32 265 }" => ViewType::DepthUav { array: true },
            "%dx.types.ResourceProperties { i32 4098, i32 261 }" => ViewType::StencilUav { array: false },
            "%dx.types.ResourceProperties { i32 4103, i32 261 }" => ViewType::StencilUav { array: true },
            _ => anyhow::bail!("unsupported direct heap descriptor type"),
        };
        let (index, addend) = binding_index(index, &definitions)?;
        bindings.insert(Binding { index, addend, view });
    }
    Ok(bindings)
}

/// A translated table lookup can add a bounded slot offset to the proven
/// base DWORD. The Player checks the sum before touching the physical heap.
fn binding_index(value: &str, definitions: &BTreeMap<&str, &str>) -> Result<(Index, u32)> {
    if let Some(rhs) = definitions.get(value).and_then(|rhs| rhs.strip_prefix("add ")) {
        let rhs = rhs.strip_prefix("nuw ").unwrap_or(rhs);
        let rhs = rhs.strip_prefix("nsw ").unwrap_or(rhs);
        let (base, offset) = rhs.strip_prefix("i32 ").and_then(|rhs| rhs.split_once(", "))
            .context("unsupported additive direct heap index")?;
        let addend = number(offset)?;
        ensure!(addend < D3D12_MAX_DIRECT_HEAP_ADDEND, "direct heap slot offset exceeds its bound");
        return Ok((parse_index(base, definitions)?, addend));
    }
    Ok((parse_index(value, definitions)?, 0))
}

const D3D12_MAX_DIRECT_HEAP_ADDEND: u32 =
    windows::Win32::Graphics::Direct3D12::D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_1;

fn code_line(line: &str) -> &str {
    let (mut quote, mut escaped) = (false, false);
    for (index, ch) in line.char_indices() {
        if escaped {
            escaped = false;
        } else if ch == '"' {
            quote = !quote;
        } else if ch == '\\' && quote {
            escaped = true;
        } else if ch == ';' && !quote {
            return line[..index].trim();
        }
    }
    line.trim()
}

fn is_ssa(id: &str) -> bool {
    id.strip_prefix('%').is_some_and(|id| !id.is_empty() && id.bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-')))
}

fn operands(rhs: &str) -> impl Iterator<Item = &str> {
    rhs.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '%' | '_' | '.' | '-')))
        .filter(|value| is_ssa(value))
}

fn call<'a>(rhs: &'a str, ty: &str, name: &str) -> Result<&'a str> {
    rhs.strip_prefix("call ").and_then(|rhs| rhs.strip_prefix(ty))
        .and_then(|rhs| rhs.strip_prefix(" @dx.op."))
        .and_then(|rhs| rhs.strip_prefix(name))
        .and_then(|rhs| rhs.strip_prefix('('))
        .and_then(|rhs| rhs.strip_suffix(')'))
        .with_context(|| format!("unsupported DXIL {name} instruction"))
}

fn typed<'a>(value: &'a str, ty: &str) -> Result<&'a str> {
    value.strip_prefix(ty).context("invalid direct heap operand type")
}

fn number(value: &str) -> Result<u32> {
    if let Some(negative) = value.strip_prefix('-') {
        let magnitude = negative.parse::<u32>()?;
        ensure!(magnitude != 0 && magnitude <= 1 << 31, "invalid negative DXIL i32 constant");
        Ok(0u32.wrapping_sub(magnitude))
    } else {
        value.parse().context("unsupported DXIL i32 operand")
    }
}

fn parse_index(value: &str, definitions: &BTreeMap<&str, &str>) -> Result<Index> {
    index_from(value, |ssa| definitions.get(ssa).copied().context("unproved direct heap SSA index"))
}

fn index_from<'a>(value: &'a str, mut lookup: impl FnMut(&'a str) -> Result<&'a str>) -> Result<Index> {
    if !is_ssa(value) {
        return Ok(Index::Immediate(number(value)?));
    }
    let rhs = lookup(value)?;
    let (extract, shift) = if let Some((source, shift)) = rhs.strip_prefix("lshr i32 ")
        .and_then(|args| args.split_once(", "))
    {
        let shift = number(shift)?;
        ensure!(shift < u32::BITS, "direct heap shift has undefined DXIL semantics");
        (lookup(source)?, shift)
    } else {
        (rhs, 0)
    };
    let (load, field) = extract.strip_prefix("extractvalue %dx.types.CBufRet.i32 ")
        .and_then(|args| args.split_once(", ")).context("direct heap index is neither immediate nor a root DWORD")?;
    let field = number(field)?;
    ensure!(field < 4, "invalid CBuffer load component");
    let (handle, vector) = call(lookup(load)?, "%dx.types.CBufRet.i32", "cbufferLoadLegacy.i32")?
        .strip_prefix("i32 59, %dx.types.Handle ").and_then(|args| args.split_once(", "))
        .context("invalid direct heap CBuffer load")?;
    let vector = number(typed(vector, "i32 ")?)?;
    let dword = vector.checked_mul(4).and_then(|base| base.checked_add(field))
        .context("direct heap root DWORD index overflow")? as usize;
    let (handle, props) = call(lookup(handle)?, "%dx.types.Handle", "annotateHandle")?
        .strip_prefix("i32 216, %dx.types.Handle ").and_then(|args| args.split_once(", "))
        .context("invalid direct heap CBuffer annotation")?;
    ensure!(props.starts_with("%dx.types.ResourceProperties { i32 13, i32 ") && props.ends_with(" }"),
        "direct heap DWORD is not read from a CBuffer");
    let (range, suffix) = call(lookup(handle)?, "%dx.types.Handle", "createHandleFromBinding")?
        .strip_prefix("i32 217, %dx.types.ResBind { ").and_then(|args| args.split_once(" }, "))
        .context("invalid direct heap CBuffer binding")?;
    let binding = suffix.strip_prefix("i32 ").and_then(|args| args.strip_suffix(", i1 false"))
        .context("dynamic CBuffer binding is unsupported")?;
    let mut range = range.split(", ");
    let mut word = || -> Result<u32> { number(typed(range.next().context("missing CBuffer binding field")?, "i32 ")?) };
    let (register, last, space) = (word()?, word()?, word()?);
    ensure!(register == last && number(binding)? == register && range.next() == Some("i8 2") && range.next().is_none(),
        "direct heap index requires a single CBuffer register");
    Ok(Index::RootDword { register, space, dword, shift })
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIRECT: &str = r#"
define void @main() {
  %1 = call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, %dx.types.ResBind { i32 3, i32 3, i32 2, i8 2 }, i32 3, i1 false)
  %2 = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %1, %dx.types.ResourceProperties { i32 13, i32 24 })
  %3 = call %dx.types.CBufRet.i32 @dx.op.cbufferLoadLegacy.i32(i32 59, %dx.types.Handle %2, i32 1)
  %4 = extractvalue %dx.types.CBufRet.i32 %3, 2
  %5 = lshr i32 %4, 5
  %6 = call %dx.types.Handle @dx.op.createHandleFromHeap(i32 218, i32 %5, i1 false, i1 false)
  %7 = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %6, %dx.types.ResourceProperties { i32 2, i32 1029 })
  ret void
}
"#;

    #[test]
    fn direct_dxil_proves_root_dword_or_immediate() -> Result<()> {
        assert_eq!(parse(DIRECT)?, BTreeSet::from([Binding {
            index: Index::RootDword { register: 3, space: 2, dword: 6, shift: 5 }, addend: 0, view: ViewType::RgbaUint2D,
        }]));
        assert_eq!(parse(&DIRECT.replace("i32 218, i32 %5", "i32 218, i32 173"))?,
            BTreeSet::from([Binding { index: Index::Immediate(173), addend: 0, view: ViewType::RgbaUint2D }]));
        Ok(())
    }

    #[test]
    fn direct_dxil_rejects_unproved_indices_and_handle_types() {
        for (old, new) in [
            ("lshr i32 %4, 5", "add i32 %4, %3"),
            ("lshr i32 %4, 5", "lshr i32 %4, 32"),
            ("i32 3, i32 3, i32 2, i8 2", "i32 3, i32 4, i32 2, i8 2"),
            ("}, i32 3, i1 false)", "}, i32 0, i1 false)"),
            ("i32 %5, i1 false, i1 false", "i32 %5, i1 true, i1 false"),
            ("i32 2, i32 1029", "i32 2, i32 1033"),
            ("%6 = call", "%\"m;hidden\" = call"),
            ("ret void", "%\"m;hidden\" = freeze %dx.types.Handle %6\n  ret void"),
        ] {
            assert!(parse(&DIRECT.replace(old, new)).is_err(), "accepted {new}");
        }
    }
}

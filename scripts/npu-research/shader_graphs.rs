//! Bounded semantic inventory over the translator's original Gen9 SSA.
//! Diagnostic recognition only. It never rewrites instructions or emits title code.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{BufReader, Read};
use xorcist_shader::gfx10::{Dpp, Fields, Operand, Valu};
use xorcist_shader::ir::{self, EXEC, Inst, Reg, Value};
use xorcist_shader::{Container, FourCC, native_programs};

type Mask = (Value, Option<Value>);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Atom {
    Register(Value, bool), // bool identifies a vector rather than scalar operand.
    Inline(u8),
    Literal(u32),
}

impl Atom {
    fn value(self) -> Option<Value> {
        match self {
            Self::Register(value, _) => Some(value),
            _ => None,
        }
    }

    fn is_zero(self) -> bool {
        matches!(self, Self::Inline(128) | Self::Literal(0 | 0x80000000))
    }
}

#[derive(Clone)]
struct Node {
    opcode: &'static str,
    args: Vec<Atom>,
    mask: Mask,
    modified: bool,
    dpp: Option<Dpp>,
}

fn atom(inst: &Inst, operand: Operand) -> Option<Atom> {
    Some(match operand {
        Operand::Scalar { code: code @ (0..=105 | 128..=255), dwords: 1 } => {
            Atom::Register(inst.read(Reg::S(code))?, false)
        }
        Operand::Vector { reg, dwords: 1 } => Atom::Register(inst.read(Reg::V(reg))?, true),
        Operand::Const(code @ (128..=208 | 240..=248)) => {
            Atom::Inline(code)
        }
        Operand::Literal(bits) => Atom::Literal(bits),
        _ => return None,
    })
}

fn math_node(inst: &Inst, wave64: bool) -> Option<(Value, Node)> {
    let Fields::Valu(v @ Valu { dst: Some(Operand::Vector { reg, dwords: 1 }), .. }) = &inst.fields else {
        return None;
    };
    let opcode = inst.name();
    let implicit = matches!(opcode, "v_fmac_f32" | "v_mac_f32" | "v_fmac_f16" | "v_mac_f16");
    let arity = match opcode {
        "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_mad_f32" | "v_madak_f32"
        | "v_madmk_f32" | "v_fma_f16" | "v_mad_f16" | "v_fma_mix_f32" | "v_fma_mixlo_f16"
        | "v_fma_mixhi_f16" | "v_pk_fma_f16" | "v_mad_u32_u24" | "v_mad_i32_i24" => 3,
        "v_mul_f32" | "v_mul_f16" | "v_mul_lo_u32" | "v_mul_u32_u24" | "v_mul_i32_i24"
        | "v_add_f32" | "v_add_f16" | "v_add_u32" | "v_add_nc_u32" | "v_add_i32"
        | "v_min_f32" | "v_max_f32" | "v_min_u32" | "v_max_u32" | "v_min_i32"
        | "v_max_i32" | "v_and_b32" | "v_or_b32" | "v_fmac_f32" | "v_mac_f32"
        | "v_fmac_f16" | "v_mac_f16" => 2,
        _ => return None,
    };
    if v.src.len() < arity || v.carry.is_some() {
        return None;
    }
    let mut args = v.src[..arity].iter().map(|&op| atom(inst, op)).collect::<Option<Vec<_>>>()?;
    if implicit {
        args.push(Atom::Register(inst.read(Reg::V(*reg))?, true));
    }
    let mask = (inst.read(Reg::S(EXEC))?, if wave64 { Some(inst.read(Reg::S(EXEC + 1))?) } else { None });
    let modified = v.neg | v.neg_hi | v.abs | v.opsel | v.opsel_hi | v.omod != 0
        || v.clamp || v.sdwa.is_some()
        || opcode.contains("mix") || opcode.starts_with("v_pk_");
    Some((inst.write(Reg::V(*reg))?, Node { opcode, args, mask, modified, dpp: v.dpp }))
}

type Nodes = HashMap<Value, Node>;

fn plain_at(nodes: &Nodes, input: Atom, mask: Mask) -> Option<&Node> {
    nodes.get(&input.value()?).filter(|node| node.mask == mask && !node.modified && node.dpp.is_none())
}

fn mul32(opcode: &str) -> bool {
    opcode == "v_mul_f32"
}

fn mac32(opcode: &str) -> bool {
    matches!(opcode, "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_fmac_f32"
        | "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mac_f32")
}

fn mac(node: &Node) -> bool {
    node.args.len() == 3 && !node.opcode.starts_with("v_dot")
}

/// Finds a same-mask spine seeded by a multiply or by explicit zero.
/// A separate multiply/add is recognised only with an unambiguous product operand.
fn dot<'a>(mut node: &'a Node, nodes: &'a Nodes) -> Option<Vec<[Atom; 2]>> {
    let mut terms = Vec::new();
    while terms.len() < 8 {
        if node.modified || node.dpp.is_some() {
            return None;
        }
        if mul32(node.opcode) {
            terms.push([node.args[0], node.args[1]]);
            break;
        }
        let acc = if mac32(node.opcode) {
            terms.push([node.args[0], node.args[1]]);
            node.args[2]
        } else if node.opcode == "v_add_f32" {
            let [a, b] = [node.args[0], node.args[1]];
            let first = plain_at(nodes, a, node.mask).filter(|n| mul32(n.opcode));
            let second = plain_at(nodes, b, node.mask).filter(|n| mul32(n.opcode));
            if let (Some(a), Some(b)) = (first, second) {
                terms.push([a.args[0], a.args[1]]);
                terms.push([b.args[0], b.args[1]]);
                break;
            }
            let (product, acc) = if let Some(product) = second { (product, a) } else { (first?, b) };
            terms.push([product.args[0], product.args[1]]);
            acc
        } else {
            return None;
        };
        if acc.is_zero() {
            break;
        }
        node = plain_at(nodes, acc, node.mask)?;
    }
    // At the limit an unterminated chain has no proved independent dot root.
    if !(2..8).contains(&terms.len()) {
        return None;
    }
    terms.reverse();
    Some(terms)
}

type Row = (Vec<Atom>, Vec<Atom>);

fn uniform_row(terms: &[[Atom; 2]]) -> Option<Row> {
    if !matches!(terms.len(), 3 | 4) {
        return None;
    }
    let (mut vector, mut coefficients) = (Vec::new(), Vec::new());
    for &[a,b] in terms {
        match (a, b) {
            (Atom::Register(_, true), Atom::Register(_, false)) => {
                vector.push(a);
                coefficients.push(b);
            }
            (Atom::Register(_, false), Atom::Register(_, true)) => {
                vector.push(b);
                coefficients.push(a);
            }
            _ => return None,
        }
    }
    if vector.iter().collect::<HashSet<_>>().len() != terms.len()
        || coefficients.iter().collect::<HashSet<_>>().len() != terms.len() {
        return None;
    }
    Some((vector, coefficients))
}

// Describe the restricted arithmetic program, with symbolic inputs. Keep the
// actual operand order even for two explicit multiplies under v_add.
fn row_recipe(root: Value, nodes: &Nodes, input: &[Atom], coefficients: &[Atom]) -> Option<String> {
    fn write(
        arg: Atom, nodes: &Nodes, mask: Mask, input: &[Atom], coefficients: &[Atom],
        tokens: &mut Vec<String>, depth: usize,
    ) -> Option<()> {
        if depth == 0 { return None; }
        if let Some(i) = input.iter().position(|&x| x == arg) {
            tokens.push(format!("x{i}"));
        } else if let Some(i) = coefficients.iter().position(|&x| x == arg) {
            tokens.push(format!("c{i}"));
        } else if arg.is_zero() {
            tokens.push(if arg == Atom::Literal(0x80000000) { "-0" } else { "+0" }.into());
        } else {
            let node = plain_at(nodes, arg, mask)?;
            if !mac32(node.opcode) && !mul32(node.opcode) && node.opcode != "v_add_f32" {
                return None;
            }
            for &operand in &node.args {
                write(operand, nodes, mask, input, coefficients, tokens, depth - 1)?;
            }
            tokens.push(node.opcode.into());
        }
        Some(())
    }

    let node = nodes.get(&root)?;
    let mut tokens = Vec::new();
    write(Atom::Register(root, true), nodes, node.mask, input, coefficients, &mut tokens, 10)?;
    Some(tokens.join(" "))
}

fn combine(opcode: &str) -> bool {
    opcode.starts_with("v_add_f") || matches!(opcode, "v_add_u32" | "v_add_nc_u32" | "v_add_i32")
        || opcode.starts_with("v_min_") || opcode.starts_with("v_max_")
        || matches!(opcode, "v_and_b32" | "v_or_b32")
}

fn add_tree(node: &Node, nodes: &Nodes, depth: usize) -> usize {
    if depth == 0 { return 1; }
    node.args.iter().map(|&arg| {
        plain_at(nodes, arg, node.mask).filter(|child| child.opcode == node.opcode)
            .map_or(1, |child| add_tree(child, nodes, depth - 1))
    }).sum()
}

fn row_step(node: &Node) -> Option<(u16, u16)> {
    let Some(Dpp::Row { ctrl, row_mask: 15, bank_mask: 15, .. }) = node.dpp else { return None };
    let stride = ctrl & 15;
    let direction = ctrl & !15;
    if !node.modified && combine(node.opcode) && node.args[0] == node.args[1]
        && matches!(direction, 0x100 | 0x110) && matches!(stride, 1 | 2 | 4 | 8) {
        Some((direction, stride))
    } else {
        None
    }
}

// Canonicalise a small ordered DAG. Literal bits, opcode, shared dependencies,
// repeated inputs and scalar/vector classes survive register renaming. Do not
// cross EXEC values, a block edge, or instruction modifiers.
fn shape(root: Value, node: &Node, nodes: &Nodes) -> Option<u64> {
    struct Shape<'a> {
        nodes: &'a Nodes,
        visited: HashMap<Atom, usize>,
        steps: usize,
        hash: DefaultHasher,
        mask: Mask,
    }
    impl Shape<'_> {
        fn write(&mut self, input: Atom) -> Option<()> {
            if let Some(id) = self.visited.get(&input) {
                (0u8, id).hash(&mut self.hash);
                return Some(());
            }
            self.visited.insert(input, self.visited.len());
            if let Some(node) = plain_at(self.nodes, input, self.mask) {
                if self.steps == 8 { return None; }
                self.steps += 1;
                (1u8, node.opcode, node.args.len()).hash(&mut self.hash);
                for &arg in &node.args {
                    self.write(arg)?;
                }
            } else {
                match input {
                    Atom::Register(_, vec) => (2u8, vec).hash(&mut self.hash),
                    Atom::Inline(bits) => (3u8, bits).hash(&mut self.hash),
                    Atom::Literal(bits) => (4u8, bits).hash(&mut self.hash),
                }
            }
            Some(())
        }
    }
    let mut state = Shape { nodes, visited: HashMap::new(), steps: 0, hash: DefaultHasher::new(), mask: node.mask };
    state.write(Atom::Register(root, true))?;
    (state.steps >= 3).then(|| state.hash.finish())
}

// All counts are observations in the original guest CFG. Closed arithmetic
// patterns deliberately stop at PHIs, loads, interpolants and unknown nodes.
const FIELDS: [&str; 17] = ["mac", "mac_link", "fp32_mac_link", "fp32_dot2_7", "fp32_dot3",
    "fp32_dot4", "uniform_batch", "uniform_matvec", "matvec_export_in_block", "reduction_tree",
    "dpp_step", "dpp_chain", "packed_or_mixed", "int_mac", "explicit_dot", "bounded_dag",
    "int_mac_to_mem_address"];

fn address_uses(inst: &Inst, live: &mut HashSet<Value>) {
    let mut add = |op| {
        let regs: Vec<Reg> = match op {
            Operand::Vector { reg, dwords } => (reg..reg + u16::from(dwords)).map(Reg::V).collect(),
            Operand::Scalar { code, dwords } => (code..code.saturating_add(dwords)).map(Reg::S).collect(),
            _ => Vec::new(),
        };
        live.extend(regs.into_iter().filter_map(|reg| inst.read(reg)));
    };
    match &inst.fields {
        Fields::Buffer { addr, soffset, .. } | Fields::Smem { base: addr, soffset, .. } => {
            add(*addr);
            add(*soffset);
        }
        Fields::Image { addr, .. } => addr.iter().for_each(|&op| add(op)),
        Fields::Flat { addr, saddr, .. } => addr.iter().chain(saddr).for_each(|&op| add(op)),
        Fields::Ds { addr, .. } => addr.iter().for_each(|&op| add(op)),
        _ => {}
    }
}

fn scan(
    program: &ir::Program, counts: &mut [usize; FIELDS.len()], signatures: &mut HashMap<u64, usize>,
    mut found: impl FnMut(usize, &[u32], usize, &str),
) {
    for block in &program.blocks {
        let mut nodes = Nodes::new();
        let mut exported = HashSet::new();
        for inst in &block.insts {
            if matches!(inst.fields, Fields::Exp { target: 12..=15, .. }) {
                if let Fields::Exp { src, .. } = &inst.fields {
                    exported.extend(src.iter().flatten().filter_map(|&op| atom(inst, op)?.value()));
                }
            }
            counts[12] += usize::from(inst.name().starts_with("v_pk_") || inst.name().starts_with("v_fma_mix"));
            counts[14] += usize::from(inst.name().starts_with("v_dot"));
            if let Some((value, node)) = math_node(inst, program.wave64) {
                nodes.insert(value, node);
            }
        }
        let mut address = HashSet::new();
        for inst in block.insts.iter().rev() {
            address_uses(inst, &mut address);
            if matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. })
                && inst.writes.iter().any(|(_, id)| address.contains(id)) {
                if matches!(inst.name(), "v_mad_u32_u24" | "v_mad_i32_i24") {
                    counts[16] += 1;
                }
                // Include guard/index reads conservatively. Do not travel through
                // a memory load, a call or a PHI; the loaded data is a new leaf.
                address.extend(inst.reads.iter().map(|&(_, value)| value));
            }
        }
        let mut dot_children = HashSet::new();
        let mut interior = HashSet::new();
        for node in nodes.values() {
            if mac(node) {
                counts[0] += 1;
                counts[13] += usize::from(node.opcode.ends_with("i24") || node.opcode.ends_with("u24"));
                if let Some(parent) = node.args[2].value().and_then(|value| nodes.get(&value))
                    && parent.mask == node.mask && mac(parent) {
                    counts[1] += 1;
                    counts[2] += usize::from(mac32(node.opcode) && mac32(parent.opcode));
                }
            }
            if node.modified || node.dpp.is_some() { continue; }
            for &arg in &node.args {
                if plain_at(&nodes, arg, node.mask).is_some() {
                    interior.extend(arg.value());
                }
            }
            if mac32(node.opcode) {
                dot_children.extend(node.args[2].value());
            } else if node.opcode == "v_add_f32" {
                dot_children.extend(node.args.iter().filter_map(|atom| atom.value()));
            }
        }
        let mut groups = HashMap::<(Mask, Vec<Atom>), HashMap<Vec<Atom>, (Value, bool)>>::new();
        for (&value, node) in &nodes {
            if (!dot_children.contains(&value) || exported.contains(&value))
                && let Some(terms) = dot(node, &nodes) {
                counts[3] += 1;
                counts[4] += usize::from(terms.len() == 3);
                counts[5] += usize::from(terms.len() == 4);
                if let Some((vector, coefficients)) = uniform_row(&terms) {
                    let is_export = exported.contains(&value);
                    let row = groups.entry((node.mask, vector)).or_default().entry(coefficients)
                        .or_insert((value, is_export));
                    if (is_export && !row.1) || (is_export == row.1 && value < row.0) {
                        *row = (value, is_export);
                    }
                }
            }
            if !interior.contains(&value) {
                if !node.modified && node.dpp.is_none() && combine(node.opcode)
                    && node.args.iter().all(|&arg| plain_at(&nodes, arg, node.mask).is_some_and(|p| p.opcode == node.opcode))
                    && add_tree(node, &nodes, 4) >= 4 {
                    counts[9] += 1;
                }
                if let Some(key) = shape(value, node, &nodes) {
                    counts[15] += 1;
                    *signatures.entry(key).or_default() += 1;
                }
            }
            if let Some((direction, stride)) = row_step(node) {
                counts[10] += 1;
                if node.args[0].value().and_then(|p| nodes.get(&p)).is_some_and(|parent|
                    parent.mask == node.mask && parent.opcode == node.opcode
                    && stride >= 2 && row_step(parent) == Some((direction, stride / 2))) {
                    counts[11] += 1;
                }
            }
        }
        for ((_, vector), rows) in groups {
            counts[6] += usize::from(rows.len() >= 2);
            counts[7] += usize::from(rows.len() >= 3);
            let exports = rows.values().filter(|&&(_, e)| e).count();
            counts[8] += usize::from(exports >= 3);
            if rows.len() >= 3 {
                let mut ordered: Vec<_> = rows.iter().collect();
                ordered.sort_by_key(|(_, (root, _))| *root);
                let roots: Vec<_> = ordered.iter().map(|(_, (root, _))| root.0).collect();
                let recipe = ordered.iter()
                    .map(|(coefficients, (root, _))| row_recipe(*root, &nodes, &vector, coefficients))
                    .collect::<Option<Vec<_>>>().map(|r| r.join(";")).unwrap_or_default();
                found(block.offset, &roots, exports, &recipe);
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("expected a local shader book")?;
    let dump = match args.next() {
        Some(arg) if arg == "--groups" => true,
        None => false,
        _ => return Err("only --groups is supported".into()),
    };
    let file = File::open(path)?;
    let mut remaining = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let mut rows = BTreeMap::<_, (usize, usize, [usize; FIELDS.len()], [usize; FIELDS.len()])>::new();
    let mut shapes = HashMap::<u64, (usize, usize)>::new();
    let mut rejected = BTreeMap::new();
    let mut entries = 0;
    while remaining > 0 {
        let mut header = [0; 37];
        reader.read_exact(&mut header)?;
        remaining -= header.len() as u64;
        let size = u32::from_le_bytes(header[33..].try_into()?) as usize;
        if size == 0 || size as u64 > remaining { return Err("invalid shader book record size".into()); }
        let mut bytes = vec![0; size];
        reader.read_exact(&mut bytes)?;
        remaining -= size as u64;
        entries += 1;
        let container = Container::parse(&bytes)?;
        let dxil = container.part(FourCC::DXIL).ok_or("missing DXIL part")?;
        let native = native_programs(dxil.data)?;
        if native.is_empty() { return Err("missing native program".into()); }
        for source in native {
            let (total, ssa, instances, programs) = rows.entry((header[0], u8::from(source.wave64))).or_default();
            *total += 1;
            match ir::build(&source.patched_code(), source.wave64, source.vgprs) {
                Ok(program) => {
                    *ssa += 1;
                    let mut signatures = HashMap::new();
                    let mut counts = [0; FIELDS.len()];
                    let mut groups = Vec::new();
                    scan(&program, &mut counts, &mut signatures, |offset, roots, exports, recipe| {
                        if dump { groups.push((offset, roots.to_owned(), exports, recipe.to_owned())); }
                    });
                    if dump {
                        let hash = header[1..9].iter().map(|b| format!("{b:02x}")).collect::<String>();
                        groups.sort_unstable();
                        for (offset, roots, exports, recipe) in groups {
                            let ids = roots.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
                            println!("group\t{hash}\t{}\t{offset}\t{ids}\t{}\t{exports}\t{recipe}", header[0], roots.len());
                        }
                    }
                    for (i, count) in counts.into_iter().enumerate() {
                        instances[i] += count;
                        programs[i] += usize::from(count != 0);
                    }
                    for (key, count) in signatures {
                        let (instances, programs) = shapes.entry(key).or_default();
                        *instances += count;
                        *programs += 1;
                    }
                }
                Err(error) => {
                    let reason = match error {
                        xorcist_shader::ShaderError::Unsupported { what, .. } => what,
                        xorcist_shader::ShaderError::Isa { reason, .. } => reason,
                        _ => "other SSA build error",
                    };
                    *rejected.entry(reason).or_insert(0_u64) += 1;
                }
            }
        }
    }
    println!("containers={entries}");
    println!("stage,wave,total,ssa,feature,sites,programs");
    for ((stage, wave), (total, ssa, sites, programs)) in rows {
        for (i, feature) in FIELDS.iter().enumerate() {
            println!("{stage},{},{total},{ssa},{feature},{},{}", 32 + wave * 32, sites[i], programs[i]);
        }
    }
    for (reason, count) in rejected { println!("ssa_rejected,{reason},{count}"); }
    println!("distinct_dags={}", shapes.len());
    println!("cross_program_dags={}", shapes.values().filter(|(_, programs)| *programs > 1).count());
    let mut ranked: Vec<_> = shapes.into_iter().collect();
    ranked.sort_unstable_by_key(|(id, (sites, programs))| (std::cmp::Reverse(*programs), std::cmp::Reverse(*sites), *id));
    for (id, (sites, programs)) in ranked.into_iter().take(12) {
        println!("dag,{id:016x},{sites},{programs}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(opcode: &'static str, args: Vec<Atom>) -> Node {
        Node { opcode, args, mask: (Value(0), None), modified: false, dpp: None }
    }

    fn v(i: u32) -> Atom { Atom::Register(Value(i), true) }
    fn s(i: u32) -> Atom { Atom::Register(Value(i), false) }

    #[test]
    fn dot_keeps_order_and_stops_at_other_exec() {
        let mut nodes = Nodes::from([
            (Value(10), node("v_mul_f32", vec![v(1), s(4)])),
            (Value(11), node("v_fmac_f32", vec![s(5), v(2), v(10)])),
            (Value(12), node("v_mad_f32", vec![v(3), s(6), v(11)])),
        ]);
        let terms = dot(&nodes[&Value(12)], &nodes).unwrap();
        let (inputs, coeff) = uniform_row(&terms).unwrap();
        assert!(inputs == [v(1), v(2), v(3)]);
        assert!(coeff == [s(4), s(5), s(6)]);
        assert_eq!(row_recipe(Value(12), &nodes, &inputs, &coeff).as_deref(),
            Some("x2 c2 c1 x1 x0 c0 v_mul_f32 v_fmac_f32 v_mad_f32"));
        nodes.get_mut(&Value(11)).unwrap().mask = (Value(20), None);
        assert!(dot(&nodes[&Value(12)], &nodes).is_none());
        assert!(row_recipe(Value(12), &nodes, &inputs, &coeff).is_none());
    }

    #[test]
    fn repeated_shapes_keep_operand_aliases_and_literal_bits() {
        fn graph(first: u32, leaf: u32, lit: u32) -> Nodes {
            Nodes::from([
                (Value(first), node("v_mul_f32", vec![v(leaf), Atom::Literal(lit)])),
                (Value(first + 1), node("v_add_f32", vec![v(first), v(leaf)])),
                (Value(first + 2), node("v_fma_f32", vec![v(first), s(1), v(first + 1)])),
            ])
        }
        let baseline = graph(10, 5, 0x3f800000);
        let renamed = graph(20, 7, 0x3f800000);
        let mut changed = graph(20, 7, 0x3f800000);
        let other_lit = graph(20, 7, 0x3f800001);
        let id = |nodes: &Nodes, root| shape(Value(root), &nodes[&Value(root)], nodes).unwrap();
        assert_eq!(id(&baseline, 12), id(&renamed, 22));
        assert_ne!(id(&baseline, 12), id(&other_lit, 22));
        changed.get_mut(&Value(21)).unwrap().args[1] = v(9);
        assert_ne!(id(&baseline, 12), id(&changed, 22));
    }
}

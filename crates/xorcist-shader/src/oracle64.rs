//! A lane-exact model of GFX10 compute code on the CPU, for checking the rewrites of console
//! wave64 programs ([`crate::fold`]) without a GPU: the console's code runs as one wave of 64
//! lanes, its folded form as one wave of 32, both on the same memory, and what they leave in
//! memory and LDS is compared word for word.
//!
//! The model is the ISA's for everything a rewrite can change: EXEC, VCC, SCC and every lane
//! mask, the scalar branches, the cross-lane operations (`v_readlane`, `v_readfirstlane`,
//! `v_writelane`, `v_mbcnt`, DPP16, DPP8, `v_permlanex16`), saveexec forms, LDS and memory
//! order. Arithmetic a rewrite only copies (floats, conversions, packed halves) needs only to
//! be the same function in both runs; it follows the ISA where that is short to write.
//! Memory reads give a fixed function of the address (or of the descriptor and the
//! coordinates) unless the program wrote there; stores, atomics and LDS are kept.

#![cfg(test)]

use std::collections::{BTreeMap, HashMap};

use crate::gfx10::{self, Dpp, Fields, Instruction, NULL, Operand, Valu};

const VCC: u8 = 106;
const M0: u8 = 124;
const EXEC: u8 = 126;

/// Memory both runs share the rules of: reads of what was never written give
/// [`World::value`] of the place; writes are kept by place.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Memory {
    /// (space, place) -> dword: space 0 is addresses (scalar loads), others a descriptor's
    /// hash with the coordinates folded in.
    pub words: BTreeMap<(u64, u64), u32>,
}

/// The inputs of one run: a seed for what memory and LDS hold.
#[derive(Debug, Clone, Copy)]
pub(crate) struct World {
    pub seed: u64,
}

pub(crate) fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

impl World {
    /// What a place never written holds: a float of a usual size, a small integer, zero or all
    /// ones, so that the programs' tests take both ways.
    pub fn value(&self, space: u64, place: u64) -> u32 {
        let h = mix(self.seed ^ mix(space ^ mix(place)));
        match h >> 60 {
            0 => 0,
            1 => u32::MAX,
            2..=5 => (h & 0xFF) as u32,
            6 => h as u32,
            _ => {
                // [-2, 6) in steps that keep the products exact enough
                // (every other world: sizes of a screen, [-2048, 6144), so bounds tests pass)
                let scale = if self.seed & 1 == 0 { 1.0 } else { 1024.0 };
                let f = (((h & 0xFFFF) as f32) / 8192.0 - 2.0) * scale;
                f.to_bits()
            }
        }
    }

    fn read(&self, mem: &Memory, space: u64, place: u64) -> u32 {
        mem.words.get(&(space, place)).copied().unwrap_or_else(|| self.value(space, place))
    }
}

/// The outcome of one run.
#[derive(Debug, Clone)]
pub(crate) struct Run {
    pub memory: Memory,
    pub lds: Vec<u32>,
    pub steps: u64,
    /// Lane values [`Poison`] spoilt.
    pub spoilt: u64,
    /// Runs of [`Poison::one_half`] instructions, and those with a lane of the other half.
    pub halved: u64,
    pub strays: u64,
    /// What [`Poison::watch`] saw: (offset, wave, EXEC).
    pub watched: Vec<(usize, usize, u64)>,
}

/// A program decoded for the model, by byte offset.
pub(crate) struct Program {
    list: Vec<Instruction>,
    at: HashMap<usize, usize>,
    wave64: bool,
}

impl Program {
    pub fn new(code: &[u8], wave64: bool) -> Result<Self, String> {
        let mut list = gfx10::decode(code).map_err(|e| format!("decode: {e}"))?;
        let bases: HashMap<usize, (u16, u16)> = crate::fold::vgpr_bases(code).into_iter().collect();
        for inst in &mut list {
            if let Some(&b) = bases.get(&inst.offset) {
                inst.vgpr_base = b;
            }
        }
        let at = list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
        Ok(Self { list, at, wave64 })
    }
}

/// Writes whose old value the lowering does not keep ([`crate::emit`]'s
/// `XORCIST_GUARD_LIVENESS`), for checking that no lane reads it: at each instruction of `at`
/// (by offset) the VGPRs listed get a value of no use (a hash) in the lanes it does not run
/// that the per-lane program has there. Those are known to be there when they ran an
/// instruction of the same IR block (`blocks`: the offsets the blocks start at) before it in
/// this pass: only those are spoilt.
#[derive(Debug, Clone, Default)]
pub(crate) struct Poison {
    pub at: HashMap<usize, Vec<u16>>,
    pub blocks: std::collections::HashSet<usize>,
    /// Instructions (by offset) that only lanes of one half of the wave may run (0: lanes
    /// 0..31, 1: 32..63): a run counts the times one ran with a lane of the other half.
    pub one_half: HashMap<usize, u8>,
    /// Branches (by offset) a form of the program leaves out: they fall through.
    pub fall: std::collections::HashSet<usize>,
    /// At the writes of `at`, every lane outside EXEC spoilt (not only those of `blocks`): more
    /// lanes than the per-lane program has there, so a run that still comes out the same
    /// shows those too do not need the value.
    pub every: bool,
    /// With `every`: only these lanes of each wave (0: all), and, if set, only the wave of
    /// this number in the group (for finding which lane's value is read).
    pub only: u64,
    pub wave: Option<usize>,
    /// Lanes of each wave in EXEC at the instructions of `watch` (by offset), as the run
    /// found them: (offset, wave, exec), the first few.
    pub watch: Vec<usize>,
}

/// Lanes of one wave.
struct Wave<'a> {
    p: &'a Program,
    lanes: usize,
    s: [u32; 128],
    scc: bool,
    /// VGPR r of lane l at `r * lanes + l`.
    v: Vec<u32>,
    world: World,
    poison: Option<&'a Poison>,
    /// With `poison`: lanes that ran an instruction of the IR block since it began.
    seen: u64,
    /// With `poison`: lane values spoilt.
    spoilt: u64,
    /// With `poison`: runs of a [`Poison::one_half`] instruction, and those with a lane of the
    /// other half.
    halved: u64,
    strays: u64,
    /// This wave's number in its group, and what [`Poison::watch`] saw.
    number: usize,
    watched: Vec<(usize, usize, u64)>,
}

/// Where [`Wave::run_to`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    End,
    Barrier,
}

const VGPRS: usize = 520;

type R<T> = Result<T, String>;

fn f(x: u32) -> f32 {
    f32::from_bits(x)
}
fn u(x: f32) -> u32 {
    x.to_bits()
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from(h >> 10 & 0x1F);
    let man = u32::from(h & 0x3FF);
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e as u32) << 23 | (m & 0x3FF) << 13
        }
    } else if exp == 31 {
        sign | 0xFF << 23 | man << 13 | if man != 0 { 1 << 22 } else { 0 }
    } else {
        sign | (exp + 127 - 15) << 23 | man << 13
    };
    f32::from_bits(bits)
}

pub(crate) fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = (b >> 23 & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut r = m >> shift;
        let rest = m & ((1 << shift) - 1);
        if rest > half || (rest == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = (e as u32) << 10 | man >> 13;
    let rest = man & 0x1FFF;
    if rest > 0x1000 || (rest == 0x1000 && r & 1 == 1) {
        r += 1;
    }
    sign | r as u16
}

fn inline(c: u8, f16: bool) -> u32 {
    match c {
        128..=192 => u32::from(c - 128),
        193..=208 => (-(i32::from(c) - 192)) as u32,
        240..=248 if f16 => u32::from(match c {
            240 => 0x3800u16,
            241 => 0xB800,
            242 => 0x3C00,
            243 => 0xBC00,
            244 => 0x4000,
            245 => 0xC000,
            246 => 0x4400,
            247 => 0xC400,
            _ => 0x3118,
        }),
        240 => u(0.5),
        241 => u(-0.5),
        242 => u(1.0),
        243 => u(-1.0),
        244 => u(2.0),
        245 => u(-2.0),
        246 => u(4.0),
        247 => u(-4.0),
        248 => 0x3E22_F983,
        _ => 0,
    }
}

fn is_f16(name: &str) -> bool {
    name.contains("f16") && !name.contains("_f32_f16") && !name.starts_with("v_fma_mix")
}

impl Wave<'_> {
    #[allow(dead_code)]
    fn mask_bits(&self) -> u64 {
        if self.lanes == 64 { u64::MAX } else { u64::from(u32::MAX) }
    }
    fn exec(&self) -> u64 {
        let lo = u64::from(self.s[EXEC as usize]);
        if self.lanes == 64 { lo | u64::from(self.s[EXEC as usize + 1]) << 32 } else { lo }
    }
    fn vcc(&self) -> u64 {
        let lo = u64::from(self.s[VCC as usize]);
        if self.lanes == 64 { lo | u64::from(self.s[VCC as usize + 1]) << 32 } else { lo }
    }
    fn on(&self, l: usize) -> bool {
        self.exec() >> l & 1 != 0
    }
    fn vr(&self, r: u16, l: usize) -> u32 {
        self.v[usize::from(r) * self.lanes + l]
    }
    fn vw(&mut self, r: u16, l: usize, x: u32) {
        let i = usize::from(r) * self.lanes + l;
        self.v[i] = x;
    }
    fn sread(&self, code: u8) -> u32 {
        match code {
            NULL => 0,
            c if usize::from(c) < 128 => self.s[usize::from(c)],
            _ => 0,
        }
    }
    fn swrite(&mut self, code: u8, x: u32) {
        if code != NULL && usize::from(code) < 128 {
            self.s[usize::from(code)] = x;
        }
    }

    /// A scalar operand's dword `k`.
    fn scalar(&self, op: &Operand, k: u8, f16: bool) -> R<u32> {
        Ok(match *op {
            Operand::Scalar { code, .. } => {
                if code == NULL {
                    0
                } else {
                    self.sread(code + k)
                }
            }
            Operand::Const(251) => u32::from(self.vcc() == 0),
            Operand::Const(252) => u32::from(self.exec() == 0),
            Operand::Const(253) => u32::from(self.scc),
            Operand::Const(c) => {
                let x = inline(c, f16);
                if k == 1 { if (193..=208).contains(&c) { u32::MAX } else { 0 } } else { x }
            }
            Operand::Literal(x) => {
                if k == 0 { x } else { 0 }
            }
            Operand::Vector { .. } => return Err("a vector operand where a scalar is read".into()),
            Operand::Attr { .. } => return Err("an attribute".into()),
        })
    }

    fn scalar64(&self, op: &Operand) -> R<u64> {
        Ok(u64::from(self.scalar(op, 0, false)?) | u64::from(self.scalar(op, 1, false)?) << 32)
    }

    fn write_mask(&mut self, op: &Operand, m: u64) -> R<()> {
        let Operand::Scalar { code, dwords } = *op else {
            return Err("a lane mask into a non-scalar".into());
        };
        if code == NULL {
            return Ok(());
        }
        self.swrite(code, m as u32);
        if dwords >= 2 {
            self.swrite(code + 1, (m >> 32) as u32);
        }
        Ok(())
    }

    /// A VALU source of lane `l`, dword `k`.
    fn lane_src(&self, op: &Operand, l: usize, k: u8, f16: bool) -> R<u32> {
        match *op {
            Operand::Vector { reg, .. } => Ok(self.vr(reg + u16::from(k), l)),
            _ => self.scalar(op, k, f16),
        }
    }
}

fn lane_mask_of(v: &Valu, i: usize, w: &Wave, l: usize) -> R<bool> {
    let op = v.src.get(i).ok_or("a missing mask operand")?;
    let m = match *op {
        Operand::Scalar { code, .. } if code != NULL => {
            let lo = u64::from(w.sread(code));
            if w.lanes == 64 { lo | u64::from(w.sread(code + 1)) << 32 } else { lo }
        }
        _ => w.scalar64(op)?,
    };
    Ok(m >> l & 1 != 0)
}

fn fmin(a: f32, b: f32) -> f32 {
    if a.is_nan() { b } else if b.is_nan() { a } else { a.min(b) }
}
fn fmax(a: f32, b: f32) -> f32 {
    if a.is_nan() { b } else if b.is_nan() { a } else { a.max(b) }
}
fn med3f(a: f32, b: f32, c: f32) -> f32 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return fmin(fmin(a, b), c);
    }
    let mx = a.max(b).max(c);
    if mx == a { b.max(c) } else if mx == b { a.max(c) } else { a.max(b) }
}
fn legacy_mul(a: f32, b: f32) -> f32 {
    if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
}
fn cvt_u32(x: f32) -> u32 {
    if x.is_nan() { 0 } else { x.clamp(0.0, u32::MAX as f32) as u32 }
}
fn cvt_i32(x: f32) -> u32 {
    if x.is_nan() { 0 } else { (x.clamp(i32::MIN as f32, i32::MAX as f32) as i32) as u32 }
}
fn rne(x: f32) -> f32 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { r }
}
fn class(x: f32, m: u32) -> bool {
    let bits = x.to_bits();
    let neg = bits >> 31 != 0;
    let k = if x.is_nan() {
        if bits & 0x40_0000 != 0 { 1 } else { 0 }
    } else if x.is_infinite() {
        if neg { 2 } else { 9 }
    } else if x == 0.0 {
        if neg { 5 } else { 6 }
    } else if x.is_subnormal() {
        if neg { 4 } else { 7 }
    } else if neg {
        3
    } else {
        8
    };
    m >> k & 1 != 0
}

/// A float compare by the opcode's condition token.
fn fcmp(cond: &str, a: f32, b: f32) -> bool {
    use std::cmp::Ordering::{Equal, Greater, Less};

    // None is the fourth comparison outcome: an unordered pair has a NaN.
    let order = a.partial_cmp(&b);
    match cond {
        "f" => false,
        "lt" => order == Some(Less),
        "eq" => order == Some(Equal),
        "le" => matches!(order, Some(Less | Equal)),
        "gt" => order == Some(Greater),
        "lg" => matches!(order, Some(Less | Greater)),
        "ge" => matches!(order, Some(Equal | Greater)),
        "o" => order.is_some(),
        "u" => order.is_none(),
        "nge" => matches!(order, None | Some(Less)),
        "nlg" => matches!(order, None | Some(Equal)),
        "ngt" => matches!(order, None | Some(Less | Equal)),
        "nle" => matches!(order, None | Some(Greater)),
        "neq" => order != Some(Equal),
        "nlt" => matches!(order, None | Some(Equal | Greater)),
        "tru" => true,
        _ => false,
    }
}
fn icmp<T: Ord>(cond: &str, a: T, b: T) -> bool {
    match cond {
        "f" => false,
        "lt" => a < b,
        "eq" => a == b,
        "le" => a <= b,
        "gt" => a > b,
        "ne" | "lg" => a != b,
        "ge" => a >= b,
        "t" => true,
        _ => false,
    }
}

/// The source lane a DPP16 control reads for lane `l`: `(lane, inside its row)`.
fn dpp_row_src(ctrl: u16, l: usize) -> R<(usize, bool)> {
    let row = l & !15;
    let pos = l & 15;
    let n = usize::from(ctrl & 15);
    Ok(match ctrl {
        0..=0xFF => ((l & !3) | (usize::from(ctrl) >> (2 * (l & 3)) & 3), true),
        0x101..=0x10F => (l + n, pos + n < 16),
        0x111..=0x11F => (l.wrapping_sub(n), pos >= n),
        0x121..=0x12F => (row | (pos.wrapping_sub(n) & 15), true),
        0x140 => (l ^ 15, true),
        0x141 => (l ^ 7, true),
        0x150..=0x15F => (row | n, true),
        0x160..=0x16F => (l ^ n, true),
        _ => return Err(format!("DPP control {ctrl:#x}")),
    })
}

/// Lane `l`'s src0 through DPP, or `None`: the lane keeps its old destination.
fn dpp_src0(w: &Wave, v: &Valu, l: usize, k: u8) -> R<Option<u32>> {
    let Some(dpp) = v.dpp else {
        return Ok(Some(w.lane_src(&v.src[0], l, k, false)?));
    };
    let read = |src: usize| w.lane_src(&v.src[0], src, k, false);
    match dpp {
        Dpp::Lanes { sel, fi } => {
            let src = (l & !7) | (sel >> (3 * (l & 7)) & 7) as usize;
            Ok(Some(if w.on(src) || fi { read(src)? } else { 0 }))
        }
        Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi } => {
            if row_mask >> (l >> 4 & 3) & 1 == 0 || bank_mask >> (l >> 2 & 3) & 1 == 0 {
                return Ok(None);
            }
            let (src, inside) = dpp_row_src(ctrl, l)?;
            if inside && src < w.lanes && (w.on(src) || fi) {
                Ok(Some(read(src)?))
            } else if bound_ctrl {
                Ok(Some(0))
            } else {
                Ok(None)
            }
        }
    }
}

/// SDWA source select of a dword.
fn sdwa_sel(x: u32, sel: u8, sext: bool) -> u32 {
    let (shift, bits) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        _ => return x,
    };
    let v = x >> shift & ((1u32 << bits) - 1);
    if sext && v >> (bits - 1) & 1 != 0 { v | !((1u32 << bits) - 1) } else { v }
}

fn sdwa_dst(old: u32, r: u32, sel: u8, unused: u8) -> u32 {
    let (shift, bits) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        _ => return r,
    };
    let m = ((1u32 << bits) - 1) << shift;
    let placed = (r << shift) & m;
    match unused {
        2 => old & !m | placed,
        1 => {
            // sign-extend the field upward, zeros below
            let top = placed >> (shift + bits - 1) & 1;
            let above = if shift + bits < 32 { !((1u32 << (shift + bits)) - 1) } else { 0 };
            placed | if top != 0 { above } else { 0 }
        }
        _ => placed,
    }
}

impl<'a> Wave<'a> {
    fn new(p: &'a Program, world: World) -> Self {
        Self {
            p,
            lanes: if p.wave64 { 64 } else { 32 },
            s: [0; 128],
            scc: false,
            v: vec![0; VGPRS * if p.wave64 { 64 } else { 32 }],
            world,
            poison: None,
            seen: 0,
            spoilt: 0,
            halved: 0,
            strays: 0,
            number: 0,
            watched: Vec::new(),
        }
    }

    /// Runs from `pc` to `s_endpgm` or past the next `s_barrier`; `budget` counts down.
    fn run_to(&mut self, pc: &mut usize, mem: &mut Memory, lds: &mut [u32], budget: &mut u64) -> R<Stop> {
        loop {
            if *budget == 0 {
                return Err("the instruction budget ran out".into());
            }
            *budget -= 1;
            let at = *pc;
            let i = *self.p.at.get(&at).ok_or_else(|| format!("no instruction at {at:#x}"))?;
            let inst = &self.p.list[i];
            let next = at + 4 * inst.words.len();
            let name = inst.name().ok_or_else(|| format!("unknown opcode at {at:#x}"))?;
            let fields = inst.fields(self.p.wave64);
            let exec = self.exec();
            if let Some(p) = self.poison {
                if p.blocks.contains(&at) {
                    self.seen = 0;
                }
                self.seen |= exec;
                if p.watch.contains(&at) && self.watched.len() < 64 {
                    self.watched.push((at, self.number, exec));
                }
                if let Some(&half) = p.one_half.get(&at) {
                    let other = if half == 0 { 0xFFFF_FFFF_0000_0000u64 } else { 0xFFFF_FFFF };
                    self.halved += 1;
                    if exec & other != 0 {
                        self.strays += 1;
                    }
                }
            }
            let mut jump = self.step(inst, name, &fields, next, mem, lds).map_err(|e| format!("{e} ({name} at {at:#x})"))?;
            if self.poison.is_some_and(|p| p.fall.contains(&at)) && name.starts_with("s_cbranch") {
                jump = Flow::Next;
            }
            if let Some(p) = self.poison
                && let Some(regs) = p.at.get(&at)
            {
                let all = if self.lanes >= 64 { u64::MAX } else { (1u64 << self.lanes) - 1 };
                let mut out = if p.every { all & !exec } else { self.seen & !exec };
                if p.every && p.only != 0 {
                    out &= p.only;
                }
                if p.wave.is_some_and(|w| w != self.number) {
                    out = 0;
                }
                for l in (0..self.lanes).filter(|&l| out >> l & 1 != 0) {
                    for &r in regs {
                        let x = mix(self.world.seed ^ (at as u64) << 20 ^ (l as u64) << 10 ^ u64::from(r)) as u32;
                        self.vw(r, l, x);
                        self.spoilt += 1;
                    }
                }
            }
            match jump {
                Flow::Next if name == "s_barrier" => {
                    *pc = next;
                    return Ok(Stop::Barrier);
                }
                Flow::Next => *pc = next,
                Flow::To(t) => *pc = t,
                Flow::End => return Ok(Stop::End),
            }
        }
    }

    fn step(&mut self, inst: &Instruction, name: &str, fields: &Fields, next: usize, mem: &mut Memory, lds: &mut [u32]) -> R<Flow> {
        match fields {
            Fields::Sopp { imm } => self.sopp(name, *imm, next),
            Fields::Sop { src, .. } if name == "s_setpc_b64" => {
                let to = self.scalar64(src.first().ok_or("a missing source")?)?;
                Ok(Flow::To(to as usize))
            }
            Fields::Sop { dst, src, imm } => {
                self.salu(name, dst, src, *imm, next)?;
                Ok(Flow::Next)
            }
            Fields::Smem { data, base, offset, soffset, .. } => {
                self.smem(name, data, base, *offset, soffset, mem)?;
                Ok(Flow::Next)
            }
            Fields::Valu(v) => {
                self.valu(inst, name, v)?;
                Ok(Flow::Next)
            }
            Fields::Ds { dst, addr, data, offset0, offset1, gds } => {
                if *gds {
                    return Err("GDS".into());
                }
                self.ds(name, dst, addr, data, *offset0, *offset1, lds)?;
                Ok(Flow::Next)
            }
            Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds: to_lds, cache, .. } => {
                if *to_lds {
                    return Err("buffer loads into LDS".into());
                }
                let _ = format;
                self.buffer(name, data, addr, rsrc, soffset, *offset, *offen, *idxen, cache.glc, mem)?;
                Ok(Flow::Next)
            }
            Fields::Image { data, addr, rsrc, sampler, dmask, d16, .. } => {
                self.image(name, data, addr, rsrc, sampler, *dmask, *d16, mem)?;
                Ok(Flow::Next)
            }
            _ => Err("an encoding the model does not run".into()),
        }
    }

    fn sopp(&mut self, name: &str, imm: u16, next: usize) -> R<Flow> {
        let target = || (next as i64 + 4 * i64::from(imm as i16)) as usize;
        let take = |c: bool| if c { Flow::To(target()) } else { Flow::Next };
        Ok(match name {
            "s_endpgm" | "s_code_end" | "s_endpgm_saved" => Flow::End,
            "s_branch" => Flow::To(target()),
            "s_cbranch_scc0" => take(!self.scc),
            "s_cbranch_scc1" => take(self.scc),
            "s_cbranch_vccz" => take(self.vcc() == 0),
            "s_cbranch_vccnz" => take(self.vcc() != 0),
            "s_cbranch_execz" => take(self.exec() == 0),
            "s_cbranch_execnz" => take(self.exec() != 0),
            "s_barrier" | "s_nop" | "s_inst_prefetch" | "s_setprio" | "s_sleep" | "s_clause" | "s_icache_inv"
            | "s_ttracedata" | "s_round_mode" | "s_denorm_mode" => Flow::Next,
            n if n.starts_with("s_waitcnt") => Flow::Next,
            _ => return Err(format!("SOPP {name}")),
        })
    }

    #[allow(clippy::too_many_lines)]
    fn salu(&mut self, name: &str, dst: &Option<Operand>, src: &[Operand], imm: Option<u16>, next: usize) -> R<()> {
        let d = match dst {
            Some(Operand::Scalar { code, .. }) => Some(*code),
            _ => None,
        };
        let s32 = |w: &Self, i: usize| -> R<u32> { w.scalar(src.get(i).ok_or("a missing source")?, 0, false) };
        let s64 = |w: &Self, i: usize| -> R<u64> { w.scalar64(src.get(i).ok_or("a missing source")?) };
        let put32 = |w: &mut Self, x: u32| {
            if let Some(d) = d {
                w.swrite(d, x);
            }
        };
        let put64 = |w: &mut Self, x: u64| {
            if let Some(d) = d {
                w.swrite(d, x as u32);
                w.swrite(d + 1, (x >> 32) as u32);
            }
        };
        let simm = imm.map(|i| i32::from(i as i16) as u32);
        // saveexec family
        if let Some(op) = name.strip_suffix("_saveexec_b64").or_else(|| name.strip_suffix("_saveexec_b32")) {
            let wide = name.ends_with("b64");
            let exec = if wide { self.scalar64(&Operand::Scalar { code: EXEC, dwords: 2 })? } else { u64::from(self.s[EXEC as usize]) };
            let s = if wide { s64(self, 0)? } else { u64::from(s32(self, 0)?) };
            let r = bitop(op.trim_start_matches("s_"), s, exec).ok_or_else(|| format!("saveexec {name}"))?;
            if wide { put64(self, exec) } else { put32(self, exec as u32) }
            self.s[EXEC as usize] = r as u32;
            if wide {
                self.s[EXEC as usize + 1] = (r >> 32) as u32;
            }
            self.scc = if wide { r != 0 } else { r as u32 != 0 };
            return Ok(());
        }
        if let Some(op) = name.strip_suffix("_wrexec_b64").or_else(|| name.strip_suffix("_wrexec_b32")) {
            let wide = name.ends_with("b64");
            let exec = if wide { self.scalar64(&Operand::Scalar { code: EXEC, dwords: 2 })? } else { u64::from(self.s[EXEC as usize]) };
            let s = if wide { s64(self, 0)? } else { u64::from(s32(self, 0)?) };
            let r = bitop(op.trim_start_matches("s_"), s, exec).ok_or_else(|| format!("wrexec {name}"))?;
            if wide { put64(self, r) } else { put32(self, r as u32) }
            self.s[EXEC as usize] = r as u32;
            if wide {
                self.s[EXEC as usize + 1] = (r >> 32) as u32;
            }
            self.scc = r != 0;
            return Ok(());
        }
        // bitwise two-source
        let op = name.trim_start_matches("s_");
        if let Some(base) = op.strip_suffix("_b64")
            && let Some(r) = bitop(base, 0, 0)
        {
            let _ = r;
            let r = bitop(base, s64(self, 0)?, s64(self, 1)?).expect("checked");
            put64(self, r);
            self.scc = r != 0;
            return Ok(());
        }
        if let Some(base) = op.strip_suffix("_b32")
            && bitop(base, 0, 0).is_some()
        {
            let r = bitop(base, u64::from(s32(self, 0)?), u64::from(s32(self, 1)?)).expect("checked") as u32;
            put32(self, r);
            self.scc = r != 0;
            return Ok(());
        }
        if let Some(rest) = op.strip_prefix("cmp_") {
            let (cond, ty) = rest.split_once('_').ok_or("a compare")?;
            self.scc = match ty {
                "i32" => icmp(cond, s32(self, 0)? as i32, s32(self, 1)? as i32),
                "u32" => icmp(cond, s32(self, 0)?, s32(self, 1)?),
                "u64" => icmp(cond, s64(self, 0)?, s64(self, 1)?),
                _ => return Err(format!("compare {name}")),
            };
            return Ok(());
        }
        if let Some(rest) = op.strip_prefix("cmpk_") {
            let (cond, ty) = rest.split_once('_').ok_or("a compare")?;
            let k = imm.ok_or("an immediate")?;
            self.scc = match ty {
                "i32" => icmp(cond, s32(self, 0)? as i32, i32::from(k as i16)),
                "u32" => icmp(cond, s32(self, 0)?, u32::from(k)),
                _ => return Err(format!("compare {name}")),
            };
            return Ok(());
        }
        match op {
            "mov_b32" => {
                let x = s32(self, 0)?;
                put32(self, x);
            }
            "mov_b64" => {
                let x = s64(self, 0)?;
                put64(self, x);
            }
            "cmov_b32" => {
                if self.scc {
                    let x = s32(self, 0)?;
                    put32(self, x);
                }
            }
            "cmov_b64" => {
                if self.scc {
                    let x = s64(self, 0)?;
                    put64(self, x);
                }
            }
            "movk_i32" => put32(self, simm.ok_or("an immediate")?),
            "cmovk_i32" => {
                if self.scc {
                    put32(self, simm.ok_or("an immediate")?);
                }
            }
            "addk_i32" => {
                let a = self.sread(d.ok_or("a destination")?);
                let (r, o) = (a as i32).overflowing_add(simm.ok_or("an immediate")? as i32);
                put32(self, r as u32);
                self.scc = o;
            }
            "mulk_i32" => {
                let a = self.sread(d.ok_or("a destination")?);
                put32(self, (a as i32).wrapping_mul(simm.ok_or("an immediate")? as i32) as u32);
            }
            "setreg_imm32_b32" | "setreg_b32" | "nop" => {}
            "getpc_b64" => put64(self, next as u64),
            "setpc_b64" => return Err("s_setpc_b64 (handled by the caller)".into()),
            "not_b32" => {
                let r = !s32(self, 0)?;
                put32(self, r);
                self.scc = r != 0;
            }
            "not_b64" => {
                let r = !s64(self, 0)?;
                put64(self, r);
                self.scc = r != 0;
            }
            "wqm_b32" | "wqm_b64" => {
                let x = if op.ends_with("64") { s64(self, 0)? } else { u64::from(s32(self, 0)?) };
                let mut r = 0u64;
                for q in 0..16 {
                    if x >> (4 * q) & 0xF != 0 {
                        r |= 0xF << (4 * q);
                    }
                }
                if op.ends_with("64") {
                    put64(self, r);
                } else {
                    put32(self, r as u32);
                }
                self.scc = r != 0;
            }
            "brev_b32" => {
                let x = s32(self, 0)?.reverse_bits();
                put32(self, x);
            }
            "brev_b64" => {
                let x = s64(self, 0)?.reverse_bits();
                put64(self, x);
            }
            "bcnt1_i32_b32" | "bcnt0_i32_b32" => {
                let x = s32(self, 0)?;
                let r = if op.starts_with("bcnt1") { x.count_ones() } else { x.count_zeros() };
                put32(self, r);
                self.scc = r != 0;
            }
            "bcnt1_i32_b64" | "bcnt0_i32_b64" => {
                let x = s64(self, 0)?;
                let r = if op.starts_with("bcnt1") { x.count_ones() } else { x.count_zeros() };
                put32(self, r);
                self.scc = r != 0;
            }
            "ff1_i32_b32" => {
                let x = s32(self, 0)?;
                put32(self, if x == 0 { u32::MAX } else { x.trailing_zeros() });
            }
            "ff1_i32_b64" => {
                let x = s64(self, 0)?;
                put32(self, if x == 0 { u32::MAX } else { x.trailing_zeros() });
            }
            "ff0_i32_b32" => {
                let x = !s32(self, 0)?;
                put32(self, if x == 0 { u32::MAX } else { x.trailing_zeros() });
            }
            "ff0_i32_b64" => {
                let x = !s64(self, 0)?;
                put32(self, if x == 0 { u32::MAX } else { x.trailing_zeros() });
            }
            "flbit_i32_b32" => {
                let x = s32(self, 0)?;
                put32(self, if x == 0 { u32::MAX } else { x.leading_zeros() });
            }
            "sext_i32_i8" => {
                let x = s32(self, 0)? as i8 as i32 as u32;
                put32(self, x);
            }
            "sext_i32_i16" => {
                let x = s32(self, 0)? as i16 as i32 as u32;
                put32(self, x);
            }
            "abs_i32" => {
                let x = (s32(self, 0)? as i32).wrapping_abs() as u32;
                put32(self, x);
                self.scc = x != 0;
            }
            "add_u32" => {
                let (r, c) = s32(self, 0)?.overflowing_add(s32(self, 1)?);
                put32(self, r);
                self.scc = c;
            }
            "addc_u32" => {
                let a = u64::from(s32(self, 0)?) + u64::from(s32(self, 1)?) + u64::from(self.scc);
                put32(self, a as u32);
                self.scc = a >> 32 != 0;
            }
            "sub_u32" => {
                let (a, b) = (s32(self, 0)?, s32(self, 1)?);
                put32(self, a.wrapping_sub(b));
                self.scc = b > a;
            }
            "subb_u32" => {
                let (a, b) = (u64::from(s32(self, 0)?), u64::from(s32(self, 1)?) + u64::from(self.scc));
                put32(self, a.wrapping_sub(b) as u32);
                self.scc = b > a;
            }
            "add_i32" => {
                let (r, o) = (s32(self, 0)? as i32).overflowing_add(s32(self, 1)? as i32);
                put32(self, r as u32);
                self.scc = o;
            }
            "sub_i32" => {
                let (r, o) = (s32(self, 0)? as i32).overflowing_sub(s32(self, 1)? as i32);
                put32(self, r as u32);
                self.scc = o;
            }
            "min_i32" | "max_i32" => {
                let (a, b) = (s32(self, 0)? as i32, s32(self, 1)? as i32);
                let pick_a = if op == "min_i32" { a < b } else { a > b };
                put32(self, if pick_a { a } else { b } as u32);
                self.scc = pick_a;
            }
            "min_u32" | "max_u32" => {
                let (a, b) = (s32(self, 0)?, s32(self, 1)?);
                let pick_a = if op == "min_u32" { a < b } else { a > b };
                put32(self, if pick_a { a } else { b });
                self.scc = pick_a;
            }
            "absdiff_i32" => {
                let r = (s32(self, 0)? as i32).wrapping_sub(s32(self, 1)? as i32).wrapping_abs() as u32;
                put32(self, r);
                self.scc = r != 0;
            }
            "cselect_b32" => {
                let x = if self.scc { s32(self, 0)? } else { s32(self, 1)? };
                put32(self, x);
            }
            "cselect_b64" => {
                let x = if self.scc { s64(self, 0)? } else { s64(self, 1)? };
                put64(self, x);
            }
            "lshl_b32" | "lshr_b32" | "ashr_i32" => {
                let (a, n) = (s32(self, 0)?, s32(self, 1)? & 31);
                let r = match op {
                    "lshl_b32" => a << n,
                    "lshr_b32" => a >> n,
                    _ => ((a as i32) >> n) as u32,
                };
                put32(self, r);
                self.scc = r != 0;
            }
            "lshl_b64" | "lshr_b64" | "ashr_i64" => {
                let (a, n) = (s64(self, 0)?, s32(self, 1)? & 63);
                let r = match op {
                    "lshl_b64" => a << n,
                    "lshr_b64" => a >> n,
                    _ => ((a as i64) >> n) as u64,
                };
                put64(self, r);
                self.scc = r != 0;
            }
            "lshl1_add_u32" | "lshl2_add_u32" | "lshl3_add_u32" | "lshl4_add_u32" => {
                let k = u32::from(op.as_bytes()[4] - b'0');
                let a = u64::from(s32(self, 0)?) << k;
                let r = a + u64::from(s32(self, 1)?);
                put32(self, r as u32);
                self.scc = r >> 32 != 0;
            }
            "bfe_u32" | "bfe_i32" => {
                let (a, ctl) = (s32(self, 0)?, s32(self, 1)?);
                let (off, width) = (ctl & 31, ctl >> 16 & 0x7F);
                let r = if width == 0 {
                    0
                } else {
                    let x = a >> off;
                    let w = width.min(32);
                    let m = if w >= 32 { u32::MAX } else { (1 << w) - 1 };
                    let v = x & m;
                    if op == "bfe_i32" && w < 32 && v >> (w - 1) & 1 != 0 { v | !m } else { v }
                };
                put32(self, r);
                self.scc = r != 0;
            }
            "bfm_b32" => {
                let (w, o) = (s32(self, 0)? & 31, s32(self, 1)? & 31);
                put32(self, (((1u64 << w) - 1) as u32) << o);
            }
            "mul_i32" => {
                let r = (s32(self, 0)? as i32).wrapping_mul(s32(self, 1)? as i32) as u32;
                put32(self, r);
            }
            "mul_hi_u32" => {
                let r = (u64::from(s32(self, 0)?) * u64::from(s32(self, 1)?)) >> 32;
                put32(self, r as u32);
            }
            "mul_hi_i32" => {
                let r = (i64::from(s32(self, 0)? as i32) * i64::from(s32(self, 1)? as i32)) >> 32;
                put32(self, r as u32);
            }
            "pack_ll_b32_b16" => {
                let r = s32(self, 0)? & 0xFFFF | s32(self, 1)? << 16;
                put32(self, r);
            }
            "pack_lh_b32_b16" => {
                let r = s32(self, 0)? & 0xFFFF | s32(self, 1)? & 0xFFFF_0000;
                put32(self, r);
            }
            "pack_hh_b32_b16" => {
                let r = s32(self, 0)? >> 16 | s32(self, 1)? & 0xFFFF_0000;
                put32(self, r);
            }
            // the destination's bit (source & 31, & 63) set or cleared; SCC unchanged
            "bitset0_b32" | "bitset1_b32" | "bitset0_b64" | "bitset1_b64" => {
                let d = d.ok_or("a bit set's destination")?;
                let wide = op.ends_with("64");
                let bit = s32(self, 0)? & if wide { 63 } else { 31 };
                let (lo, hi) = (self.sread(d), if wide { self.sread(d + 1) } else { 0 });
                let mut x = u64::from(lo) | u64::from(hi) << 32;
                if op.starts_with("bitset1") {
                    x |= 1 << bit;
                } else {
                    x &= !(1u64 << bit);
                }
                if wide {
                    put64(self, x);
                } else {
                    put32(self, x as u32);
                }
            }
            "bitcmp0_b32" | "bitcmp1_b32" => {
                let b = s32(self, 0)? >> (s32(self, 1)? & 31) & 1;
                self.scc = (b == 1) == (op == "bitcmp1_b32");
            }
            "quadmask_b32" | "quadmask_b64" => {
                let x = if op.ends_with("64") { s64(self, 0)? } else { u64::from(s32(self, 0)?) };
                let mut r = 0u64;
                for q in 0..16 {
                    if x >> (4 * q) & 0xF != 0 {
                        r |= 1 << q;
                    }
                }
                if op.ends_with("64") {
                    put64(self, r);
                } else {
                    put32(self, r as u32);
                }
                self.scc = r != 0;
            }
            _ => return Err(format!("SALU {name}")),
        }
        Ok(())
    }

    fn smem(&mut self, name: &str, data: &Option<Operand>, base: &Operand, offset: i32, soffset: &Operand, mem: &Memory) -> R<()> {
        let Some(Operand::Scalar { code, dwords }) = *data else {
            return Err("a scalar load without its destination".into());
        };
        let soff = match *soffset {
            Operand::Scalar { code, .. } if code == NULL => 0,
            ref o => self.scalar(o, 0, false)?,
        };
        let addr = if name.starts_with("s_buffer_load") {
            let b0 = self.scalar(base, 0, false)?;
            let b1 = self.scalar(base, 1, false)?;
            u64::from(b0) | u64::from(b1 & 0xFFFF) << 32
        } else if name.starts_with("s_load") {
            self.scalar64(base)? & 0xFFFF_FFFF_FFFF
        } else {
            return Err(format!("SMEM {name}"));
        };
        let at = addr.wrapping_add(offset as i64 as u64).wrapping_add(u64::from(soff)) & !3;
        for k in 0..dwords {
            let x = self.world.read(mem, 0, at + 4 * u64::from(k));
            self.swrite(code + k, x);
        }
        Ok(())
    }

    fn rsrc_key(&self, op: &Operand, dwords: u8) -> R<u64> {
        let mut h = 0x5151u64;
        for k in 0..dwords {
            h = mix(h ^ u64::from(self.scalar(op, k, false)?));
        }
        Ok(h)
    }

    #[allow(clippy::too_many_arguments)]
    fn buffer(&mut self, name: &str, data: &Option<Operand>, addr: &Operand, rsrc: &Operand, soffset: &Operand, offset: u16, offen: bool, idxen: bool, glc: bool, mem: &mut Memory) -> R<()> {
        let key = self.rsrc_key(rsrc, 4)?;
        let soff = self.scalar(soffset, 0, false)?;
        let Operand::Vector { reg: a, .. } = *addr else {
            return Err("a buffer address".into());
        };
        let Some(Operand::Vector { reg: d, dwords }) = *data else {
            return Err("a buffer access without data".into());
        };
        let place = |w: &Self, l: usize| -> u64 {
            let index = if idxen { w.vr(a, l) } else { 0 };
            let voff = if offen { w.vr(a + u16::from(idxen), l) } else { 0 };
            u64::from(index) << 32 | u64::from(voff.wrapping_add(soff).wrapping_add(u32::from(offset)))
        };
        let n = u64::from(dwords);
        for l in 0..self.lanes {
            if !self.on(l) {
                continue;
            }
            let at = place(self, l);
            if name.starts_with("buffer_load") {
                for k in 0..n {
                    let x = self.world.read(mem, key, at + 4 * k);
                    self.vw(d + k as u16, l, x);
                }
            } else if name.starts_with("buffer_store") {
                for k in 0..n {
                    let x = self.vr(d + k as u16, l);
                    mem.words.insert((key, at + 4 * k), x);
                }
            } else if let Some(op) = name.strip_prefix("buffer_atomic_") {
                let old = self.world.read(mem, key, at);
                let x = self.vr(d, l);
                let r = match op {
                    "add" => old.wrapping_add(x),
                    "sub" => old.wrapping_sub(x),
                    "or" => old | x,
                    "and" => old & x,
                    "xor" => old ^ x,
                    "umax" => old.max(x),
                    "umin" => old.min(x),
                    "smax" => (old as i32).max(x as i32) as u32,
                    "smin" => (old as i32).min(x as i32) as u32,
                    "swap" => x,
                    _ => return Err(format!("buffer atomic {op}")),
                };
                mem.words.insert((key, at), r);
                if glc {
                    self.vw(d, l, old);
                }
            } else {
                return Err(format!("buffer {name}"));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn image(&mut self, name: &str, data: &Operand, addr: &[Operand], rsrc: &Operand, sampler: &Option<Operand>, dmask: u8, d16: bool, mem: &mut Memory) -> R<()> {
        if d16 {
            return Err("d16 image data".into());
        }
        let rdwords = match *rsrc {
            Operand::Scalar { dwords, .. } => dwords,
            _ => return Err("an image descriptor".into()),
        };
        let mut key = self.rsrc_key(rsrc, rdwords)?;
        if let Some(s) = sampler {
            key = mix(key ^ self.rsrc_key(s, 4)?);
        }
        key = mix(key ^ name.len() as u64 ^ (u64::from(name.as_bytes()[6]) << 8));
        let Operand::Vector { reg: d, .. } = *data else {
            return Err("image data".into());
        };
        let coords = |w: &Self, l: usize| -> u64 {
            let mut h = 0u64;
            for op in addr {
                if let Operand::Vector { reg, dwords } = *op {
                    for k in 0..dwords {
                        h = mix(h ^ u64::from(w.vr(reg + u16::from(k), l)));
                    }
                }
            }
            h
        };
        let store = name.starts_with("image_store");
        let gather = name.starts_with("image_gather4");
        let atomic = name.starts_with("image_atomic");
        if atomic {
            return Err(format!("image {name}"));
        }
        let rkey = if name.starts_with("image_load") || store {
            // loads and stores of one image meet: the key leaves the opcode out
            self.rsrc_key(rsrc, rdwords)?
        } else {
            key
        };
        for l in 0..self.lanes {
            if !self.on(l) {
                continue;
            }
            let at = coords(self, l);
            if store {
                let mut k = 0u16;
                for c in 0..4u64 {
                    if dmask >> c & 1 != 0 {
                        let x = self.vr(d + k, l);
                        mem.words.insert((rkey, at.wrapping_add(c)), x);
                        k += 1;
                    }
                }
            } else if gather {
                for k in 0..4u16 {
                    let x = self.world.read(mem, key, at.wrapping_add(u64::from(k) << 8 | u64::from(dmask)));
                    self.vw(d + k, l, x);
                }
            } else {
                let mut k = 0u16;
                for c in 0..4u64 {
                    if dmask >> c & 1 != 0 {
                        let x = self.world.read(mem, rkey, at.wrapping_add(c));
                        self.vw(d + k, l, x);
                        k += 1;
                    }
                }
                if dmask == 0 {
                    let x = self.world.read(mem, rkey, at);
                    self.vw(d, l, x);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ds(&mut self, name: &str, dst: &Option<Operand>, addr: &Option<Operand>, data: &[Operand], o0: u8, o1: u8, lds: &mut [u32]) -> R<()> {
        let a = match addr {
            Some(Operand::Vector { reg, .. }) => *reg,
            _ => return Err("an LDS address".into()),
        };
        let vreg = |op: Option<&Operand>| match op {
            Some(Operand::Vector { reg, .. }) => Ok(*reg),
            _ => Err("an LDS operand".to_string()),
        };
        let size = lds.len() as u64 * 4;
        let rd = |lds: &[u32], at: u64| if at < size { lds[(at / 4) as usize] } else { 0 };
        let wr = |lds: &mut [u32], at: u64, x: u32| {
            if at < size {
                lds[(at / 4) as usize] = x;
            }
        };
        let off16 = u64::from(o0) | u64::from(o1) << 8;
        for l in 0..self.lanes {
            if !self.on(l) {
                continue;
            }
            let base = u64::from(self.vr(a, l));
            match name {
                "ds_read_b32" => {
                    let x = rd(lds, (base + off16) & !3);
                    self.vw(vreg(dst.as_ref())?, l, x);
                }
                "ds_read_b64" => {
                    let at = (base + off16) & !3;
                    let d = vreg(dst.as_ref())?;
                    let (x, y) = (rd(lds, at), rd(lds, at + 4));
                    self.vw(d, l, x);
                    self.vw(d + 1, l, y);
                }
                "ds_read2_b32" | "ds_read2st64_b32" => {
                    let k = if name.contains("st64") { 256 } else { 4 };
                    let d = vreg(dst.as_ref())?;
                    let (x, y) = (rd(lds, (base + k * u64::from(o0)) & !3), rd(lds, (base + k * u64::from(o1)) & !3));
                    self.vw(d, l, x);
                    self.vw(d + 1, l, y);
                }
                "ds_write_b32" => {
                    let x = self.vr(vreg(data.first())?, l);
                    wr(lds, (base + off16) & !3, x);
                }
                "ds_write_b64" => {
                    let s = vreg(data.first())?;
                    let at = (base + off16) & !3;
                    let (x, y) = (self.vr(s, l), self.vr(s + 1, l));
                    wr(lds, at, x);
                    wr(lds, at + 4, y);
                }
                "ds_write2_b32" | "ds_write2st64_b32" => {
                    let k = if name.contains("st64") { 256 } else { 4 };
                    let (x, y) = (self.vr(vreg(data.first())?, l), self.vr(vreg(data.get(1))?, l));
                    wr(lds, (base + k * u64::from(o0)) & !3, x);
                    wr(lds, (base + k * u64::from(o1)) & !3, y);
                }
                n if n.starts_with("ds_") && (n.ends_with("_u32") || n.ends_with("_b32") || n.ends_with("_i32")) => {
                    let op = n.trim_start_matches("ds_").trim_end_matches("_u32").trim_end_matches("_b32").trim_end_matches("_i32");
                    let (op, ret) = match op.strip_suffix("_rtn") {
                        Some(o) => (o, true),
                        None => (op, false),
                    };
                    let at = (base + off16) & !3;
                    let old = rd(lds, at);
                    let x = self.vr(vreg(data.first())?, l);
                    let r = match op {
                        "add" => old.wrapping_add(x),
                        "sub" => old.wrapping_sub(x),
                        "or" => old | x,
                        "and" => old & x,
                        "xor" => old ^ x,
                        "max" if n.ends_with("_u32") => old.max(x),
                        "min" if n.ends_with("_u32") => old.min(x),
                        "max" => (old as i32).max(x as i32) as u32,
                        "min" => (old as i32).min(x as i32) as u32,
                        "wrxchg" => x,
                        _ => return Err(format!("LDS {n}")),
                    };
                    wr(lds, at, r);
                    if ret {
                        self.vw(vreg(dst.as_ref())?, l, old);
                    }
                }
                _ => return Err(format!("LDS {name}")),
            }
        }
        Ok(())
    }
}

enum Flow {
    Next,
    To(usize),
    End,
}

/// A bitwise operation of the saveexec and two-source scalar families.
fn bitop(op: &str, a: u64, b: u64) -> Option<u64> {
    Some(match op {
        "and" => a & b,
        "or" => a | b,
        "xor" => a ^ b,
        "andn2" => a & !b,
        "orn2" => a | !b,
        "nand" => !(a & b),
        "nor" => !(a | b),
        "xnor" => !(a ^ b),
        "andn1" => !a & b,
        "orn1" => !a | b,
        _ => return None,
    })
}

/// What a source holds for an arithmetic operation, after DPP, SDWA and op_sel.
fn half_of(x: u32, high: bool) -> u16 {
    if high { (x >> 16) as u16 } else { x as u16 }
}

fn mods32(x: u32, i: usize, v: &Valu) -> f32 {
    let mut a = f(x);
    if v.abs >> i & 1 != 0 {
        a = a.abs();
    }
    if v.neg >> i & 1 != 0 {
        a = -a;
    }
    a
}

fn mods16(x: u16, i: usize, v: &Valu) -> f32 {
    let mut a = f16_to_f32(x);
    if v.abs >> i & 1 != 0 {
        a = a.abs();
    }
    if v.neg >> i & 1 != 0 {
        a = -a;
    }
    a
}

fn out32(mut r: f32, v: &Valu) -> u32 {
    r = match v.omod {
        1 => r * 2.0,
        2 => r * 4.0,
        3 => r * 0.5,
        _ => r,
    };
    if v.clamp {
        r = if r.is_nan() { 0.0 } else { r.clamp(0.0, 1.0) };
    }
    u(r)
}

fn out16(r: f32, v: &Valu) -> u16 {
    f32_to_f16(f(out32(r, v)))
}

fn i24(y: u32) -> i32 {
    ((y << 8) as i32) >> 8
}

impl Wave<'_> {
    #[allow(clippy::too_many_lines)]
    fn valu(&mut self, _inst: &Instruction, name: &str, v: &Valu) -> R<()> {
        let lanes = self.lanes;
        match name {
            "v_nop" | "v_pipeflush" | "v_clrexcp" => return Ok(()),
            "v_readlane_b32" => {
                let Some(Operand::Scalar { code, .. }) = v.dst else { return Err("a lane read's destination".into()) };
                let Operand::Vector { reg, .. } = v.src[0] else { return Err("a lane read's source".into()) };
                let lane = self.scalar(&v.src[1], 0, false)? as usize & (lanes - 1);
                let x = self.vr(reg, lane);
                self.swrite(code, x);
                return Ok(());
            }
            "v_readfirstlane_b32" => {
                let Some(Operand::Scalar { code, .. }) = v.dst else { return Err("a lane read's destination".into()) };
                let e = self.exec();
                let lane = if e == 0 { 0 } else { e.trailing_zeros() as usize };
                let x = self.lane_src(&v.src[0], lane, 0, false)?;
                self.swrite(code, x);
                return Ok(());
            }
            "v_writelane_b32" => {
                let Some(Operand::Vector { reg, .. }) = v.dst else { return Err("a lane write's destination".into()) };
                let x = self.scalar(&v.src[0], 0, false)?;
                let lane = self.scalar(&v.src[1], 0, false)? as usize & (lanes - 1);
                self.vw(reg, lane, x);
                return Ok(());
            }
            // relative register moves: M0 added to the destination's number, the source's, or both
            "v_movreld_b32" | "v_movrels_b32" | "v_movrelsd_b32" => {
                let Some(Operand::Vector { reg: d, .. }) = v.dst else { return Err("a relative move's destination".into()) };
                let m0 = self.s[M0 as usize] as u16;
                let to = if name == "v_movrels_b32" { d } else { d.wrapping_add(m0) };
                if usize::from(to) >= VGPRS {
                    return Err("a relative move past the registers".into());
                }
                let active: Vec<usize> = (0..lanes).filter(|&l| self.on(l)).collect();
                for l in active {
                    let x = match v.src[0] {
                        Operand::Vector { reg, .. } if name != "v_movreld_b32" => {
                            let from = reg.wrapping_add(m0);
                            if usize::from(from) >= VGPRS {
                                return Err("a relative move past the registers".into());
                            }
                            self.vr(from, l)
                        }
                        ref op => self.lane_src(op, l, 0, false)?,
                    };
                    self.vw(to, l, x);
                }
                return Ok(());
            }
            "v_permlanex16_b32" | "v_permlane16_b32" => {
                let Some(Operand::Vector { reg: d, .. }) = v.dst else { return Err("a permute's destination".into()) };
                let Operand::Vector { reg: s, .. } = v.src[0] else { return Err("a permute's source".into()) };
                let (lo, hi) = (self.scalar(&v.src[1], 0, false)?, self.scalar(&v.src[2], 0, false)?);
                let (fi, bc) = (v.opsel & 1 != 0, v.opsel & 2 != 0);
                let mut out = Vec::with_capacity(lanes);
                for l in 0..lanes {
                    let pos = l & 15;
                    let sel = (if pos < 8 { lo >> (4 * pos) } else { hi >> (4 * (pos - 8)) } & 15) as usize;
                    let src = if name == "v_permlanex16_b32" { (l & !31) | ((l >> 4 & 1) ^ 1) << 4 | sel } else { (l & !15) | sel };
                    let x = if self.on(src) || fi {
                        Some(self.vr(s, src))
                    } else if bc {
                        Some(0)
                    } else {
                        None
                    };
                    out.push(x);
                }
                for (l, x) in out.into_iter().enumerate() {
                    if self.on(l)
                        && let Some(x) = x
                    {
                        self.vw(d, l, x);
                    }
                }
                return Ok(());
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                let Some(Operand::Vector { reg: d, .. }) = v.dst else { return Err("a count's destination".into()) };
                for l in 0..lanes {
                    if !self.on(l) {
                        continue;
                    }
                    let m = self.lane_src(&v.src[0], l, 0, false)?;
                    let add = self.lane_src(&v.src[1], l, 0, false)?;
                    let below: u32 = if name == "v_mbcnt_lo_u32_b32" {
                        if l >= 32 { u32::MAX } else { (1u32 << l) - 1 }
                    } else if l < 32 {
                        0
                    } else {
                        (1u32 << (l - 32)) - 1
                    };
                    self.vw(d, l, (m & below).count_ones().wrapping_add(add));
                }
                return Ok(());
            }
            _ => {}
        }
        if let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) {
            let cmpx = name.starts_with("v_cmpx_");
            let (cond, ty) = rest.split_once('_').ok_or("a compare")?;
            let mut m = 0u64;
            for l in 0..lanes {
                if !self.on(l) {
                    continue;
                }
                let Some(a) = dpp_src0(self, v, l, 0)? else { continue };
                let b = self.lane_src(&v.src[1], l, 0, ty == "f16")?;
                let (a, b) = match v.sdwa {
                    Some(s) => (sdwa_sel(a, s.src_sel[0], s.sext & 1 != 0), sdwa_sel(b, s.src_sel[1], s.sext & 2 != 0)),
                    None => (a, b),
                };
                let bit = match ty {
                    "f32" if cond == "class" => class(mods32(a, 0, v), b),
                    "f32" => fcmp(cond, mods32(a, 0, v), mods32(b, 1, v)),
                    "f16" if cond == "class" => class(mods16(half_of(a, v.opsel & 1 != 0), 0, v), b),
                    "f16" => fcmp(cond, mods16(half_of(a, v.opsel & 1 != 0), 0, v), mods16(half_of(b, v.opsel & 2 != 0), 1, v)),
                    "u32" => icmp(cond, a, b),
                    "i32" => icmp(cond, a as i32, b as i32),
                    "u16" => icmp(cond, a as u16, b as u16),
                    "i16" => icmp(cond, a as i16, b as i16),
                    _ => return Err(format!("compare type {name}")),
                };
                if bit {
                    m |= 1 << l;
                }
            }
            if cmpx {
                self.s[EXEC as usize] = m as u32;
                if lanes == 64 {
                    self.s[EXEC as usize + 1] = (m >> 32) as u32;
                }
            } else {
                let dst = v.dst.ok_or("a compare's destination")?;
                self.write_mask(&dst, m)?;
            }
            return Ok(());
        }
        let Some(Operand::Vector { reg: d, dwords: dw }) = v.dst else {
            return Err(format!("VALU {name} without a vector destination"));
        };
        if dw != 1 {
            return Err(format!("VALU {name} of {dw} dwords"));
        }
        let f16op = is_f16(name);
        let mut results = Vec::with_capacity(lanes);
        for l in 0..lanes {
            if !self.on(l) {
                results.push(None);
                continue;
            }
            let Some(s0) = dpp_src0(self, v, l, 0)? else {
                results.push(None);
                continue;
            };
            let mut s: [u32; 3] = [s0, 0, 0];
            if v.dpp.is_none() {
                s[0] = self.lane_src(&v.src[0], l, 0, f16op)?;
            }
            for (i, op) in v.src.iter().enumerate().skip(1).take(2) {
                if name == "v_cndmask_b32" && i == 2 {
                    break;
                }
                s[i] = self.lane_src(op, l, 0, f16op)?;
            }
            if let Some(sd) = v.sdwa {
                s[0] = sdwa_sel(s[0], sd.src_sel[0], sd.sext & 1 != 0);
                s[1] = sdwa_sel(s[1], sd.src_sel[1], sd.sext & 2 != 0);
            }
            let old = self.vr(d, l);
            let mask_bit = if name == "v_cndmask_b32" { lane_mask_of(v, 2, self, l)? } else { false };
            let r = alu(name, v, s, old, mask_bit)?;
            let r = match v.sdwa {
                Some(sd) => sdwa_dst(old, r, sd.dst_sel, sd.dst_unused),
                None => r,
            };
            results.push(Some(r));
        }
        for (l, r) in results.into_iter().enumerate() {
            if let Some(r) = r {
                self.vw(d, l, r);
            }
        }
        Ok(())
    }
}

/// One lane's result of a VALU operation on its sources (`old`: the destination before).
#[allow(clippy::too_many_lines)]
fn alu(name: &str, v: &Valu, s: [u32; 3], old: u32, mask: bool) -> R<u32> {
    let a = |i: usize| mods32(s[i], i, v);
    let h = |i: usize| mods16(half_of(s[i], v.opsel >> i & 1 != 0), i, v);
    // a 16-bit result: in the upper half with op_sel bit 3, else in the lower half (upper zero)
    let put16 = |x: u16| if v.opsel & 8 != 0 { old & 0xFFFF | u32::from(x) << 16 } else { u32::from(x) };
    let r = match name.trim_start_matches("v_") {
        "mov_b32" => s[0],
        "cndmask_b32" => {
            let pick = |i: usize| {
                let mut x = s[i];
                if v.abs >> i & 1 != 0 {
                    x &= 0x7FFF_FFFF;
                }
                if v.neg >> i & 1 != 0 {
                    x ^= 0x8000_0000;
                }
                x
            };
            if mask { pick(1) } else { pick(0) }
        }
        // f32
        "add_f32" => out32(a(0) + a(1), v),
        "sub_f32" => out32(a(0) - a(1), v),
        "subrev_f32" => out32(a(1) - a(0), v),
        "mul_f32" => out32(a(0) * a(1), v),
        "mul_legacy_f32" => out32(legacy_mul(a(0), a(1)), v),
        "min_f32" => out32(fmin(a(0), a(1)), v),
        "max_f32" => out32(fmax(a(0), a(1)), v),
        "fma_f32" | "fmamk_f32" | "fmaak_f32" => out32(a(0).mul_add(a(1), a(2)), v),
        "mad_f32" | "madmk_f32" | "madak_f32" => out32(a(0) * a(1) + a(2), v),
        "mad_legacy_f32" => out32(legacy_mul(a(0), a(1)) + a(2), v),
        "fmac_f32" => out32(a(0).mul_add(a(1), f(old)), v),
        "mac_f32" => out32(a(0) * a(1) + f(old), v),
        "mac_legacy_f32" => out32(legacy_mul(a(0), a(1)) + f(old), v),
        "med3_f32" => out32(med3f(a(0), a(1), a(2)), v),
        "min3_f32" => out32(fmin(fmin(a(0), a(1)), a(2)), v),
        "max3_f32" => out32(fmax(fmax(a(0), a(1)), a(2)), v),
        "rcp_f32" | "rcp_iflag_f32" => out32(1.0 / a(0), v),
        "rsq_f32" => out32(1.0 / a(0).sqrt(), v),
        "sqrt_f32" => out32(a(0).sqrt(), v),
        "exp_f32" => out32(a(0).exp2(), v),
        "log_f32" => out32(a(0).log2(), v),
        "sin_f32" => out32((a(0) * std::f32::consts::TAU).sin(), v),
        "cos_f32" => out32((a(0) * std::f32::consts::TAU).cos(), v),
        "fract_f32" => out32(a(0) - a(0).floor(), v),
        "floor_f32" => out32(a(0).floor(), v),
        "ceil_f32" => out32(a(0).ceil(), v),
        "trunc_f32" => out32(a(0).trunc(), v),
        "rndne_f32" => out32(rne(a(0)), v),
        "ldexp_f32" => out32(a(0) * 2f32.powi(s[1] as i32), v),
        "cvt_f32_i32" => out32(s[0] as i32 as f32, v),
        "cvt_f32_u32" => out32(s[0] as f32, v),
        "cvt_u32_f32" => cvt_u32(a(0)),
        "cvt_i32_f32" => cvt_i32(a(0)),
        "cvt_flr_i32_f32" => cvt_i32(a(0).floor()),
        "cvt_rpi_i32_f32" => cvt_i32((a(0) + 0.5).floor()),
        "cvt_f32_ubyte0" => out32((s[0] & 0xFF) as f32, v),
        "cvt_f32_ubyte1" => out32((s[0] >> 8 & 0xFF) as f32, v),
        "cvt_f32_ubyte2" => out32((s[0] >> 16 & 0xFF) as f32, v),
        "cvt_f32_ubyte3" => out32((s[0] >> 24) as f32, v),
        "cvt_f32_f16" => out32(h(0), v),
        "cvt_f16_f32" => put16(out16(a(0), v)),
        "cvt_pkrtz_f16_f32" => u32::from(f32_to_f16(a(0))) | u32::from(f32_to_f16(a(1))) << 16,
        "cvt_pk_u8_f32" => {
            let byte = (s[1] & 3) * 8;
            let x = cvt_u32(a(0)).min(255);
            s[2] & !(0xFF << byte) | x << byte
        }
        "pack_b32_f16" => {
            let lo = f32_to_f16(h(0));
            let hi = f32_to_f16(h(1));
            u32::from(lo) | u32::from(hi) << 16
        }
        // f16
        "add_f16" => put16(out16(h(0) + h(1), v)),
        "sub_f16" => put16(out16(h(0) - h(1), v)),
        "subrev_f16" => put16(out16(h(1) - h(0), v)),
        "mul_f16" => put16(out16(h(0) * h(1), v)),
        "min_f16" => put16(out16(fmin(h(0), h(1)), v)),
        "max_f16" => put16(out16(fmax(h(0), h(1)), v)),
        "fma_f16" => put16(out16(h(0).mul_add(h(1), h(2)), v)),
        "fmac_f16" => put16(out16(h(0).mul_add(h(1), f16_to_f32(old as u16)), v)),
        "rcp_f16" => put16(out16(1.0 / h(0), v)),
        "sqrt_f16" => put16(out16(h(0).sqrt(), v)),
        "rsq_f16" => put16(out16(1.0 / h(0).sqrt(), v)),
        "fract_f16" => put16(out16(h(0) - h(0).floor(), v)),
        // VOP3P
        "pk_add_f16" | "pk_mul_f16" | "pk_fma_f16" | "pk_max_f16" | "pk_min_f16" => {
            let part = |i: usize, hi: bool| {
                let sel = if hi { v.opsel_hi >> i & 1 != 0 } else { v.opsel >> i & 1 != 0 };
                let x = f16_to_f32(half_of(s[i], sel));
                let neg = if hi { v.neg_hi >> i & 1 != 0 } else { v.neg >> i & 1 != 0 };
                if neg { -x } else { x }
            };
            let one = |hi: bool| {
                let (x, y) = (part(0, hi), part(1, hi));
                let r = match name {
                    "v_pk_add_f16" => x + y,
                    "v_pk_mul_f16" => x * y,
                    "v_pk_max_f16" => fmax(x, y),
                    "v_pk_min_f16" => fmin(x, y),
                    _ => x.mul_add(y, part(2, hi)),
                };
                let r = if v.clamp { r.clamp(0.0, 1.0) } else { r };
                f32_to_f16(r)
            };
            u32::from(one(false)) | u32::from(one(true)) << 16
        }
        "fma_mix_f32" | "fma_mixlo_f16" | "fma_mixhi_f16" => {
            let src = |i: usize| {
                let mut x = if v.opsel_hi >> i & 1 != 0 { f16_to_f32(half_of(s[i], v.opsel >> i & 1 != 0)) } else { f(s[i]) };
                if v.neg_hi >> i & 1 != 0 {
                    x = x.abs();
                }
                if v.neg >> i & 1 != 0 {
                    x = -x;
                }
                x
            };
            let mut r = src(0).mul_add(src(1), src(2));
            if v.clamp {
                r = r.clamp(0.0, 1.0);
            }
            match name {
                "v_fma_mix_f32" => u(r),
                "v_fma_mixlo_f16" => old & 0xFFFF_0000 | u32::from(f32_to_f16(r)),
                _ => old & 0xFFFF | u32::from(f32_to_f16(r)) << 16,
            }
        }
        // integers
        "add_nc_u32" | "add_u32" => s[0].wrapping_add(s[1]),
        "sub_nc_u32" | "sub_u32" => s[0].wrapping_sub(s[1]),
        "subrev_nc_u32" | "subrev_u32" => s[1].wrapping_sub(s[0]),
        "and_b32" => s[0] & s[1],
        "or_b32" => s[0] | s[1],
        "xor_b32" => s[0] ^ s[1],
        "xnor_b32" => !(s[0] ^ s[1]),
        "not_b32" => !s[0],
        "bfrev_b32" => s[0].reverse_bits(),
        "ffbh_u32" => {
            if s[0] == 0 { u32::MAX } else { s[0].leading_zeros() }
        }
        "ffbl_b32" => {
            if s[0] == 0 { u32::MAX } else { s[0].trailing_zeros() }
        }
        "lshlrev_b32" => s[1] << (s[0] & 31),
        "lshrrev_b32" => s[1] >> (s[0] & 31),
        "ashrrev_i32" => ((s[1] as i32) >> (s[0] & 31)) as u32,
        "lshrrev_b16" => put16((s[1] as u16) >> (s[0] & 15)),
        "lshlrev_b16" => put16((s[1] as u16) << (s[0] & 15)),
        "max_i32" => (s[0] as i32).max(s[1] as i32) as u32,
        "min_i32" => (s[0] as i32).min(s[1] as i32) as u32,
        "max_u32" => s[0].max(s[1]),
        "min_u32" => s[0].min(s[1]),
        "med3_i32" => {
            let mut t = [s[0] as i32, s[1] as i32, s[2] as i32];
            t.sort_unstable();
            t[1] as u32
        }
        "med3_u32" => {
            let mut t = s;
            t.sort_unstable();
            t[1]
        }
        "min3_i32" => (s[0] as i32).min(s[1] as i32).min(s[2] as i32) as u32,
        "max3_i32" => (s[0] as i32).max(s[1] as i32).max(s[2] as i32) as u32,
        "min3_u32" => s[0].min(s[1]).min(s[2]),
        "max3_u32" => s[0].max(s[1]).max(s[2]),
        "bfe_u32" | "bfe_i32" => {
            let (off, w) = (s[1] & 31, s[2] & 31);
            if w == 0 {
                0
            } else {
                let m = ((1u64 << w) - 1) as u32;
                let x = (s[0] >> off) & m;
                if name == "v_bfe_i32" && x >> (w - 1) & 1 != 0 { x | !m } else { x }
            }
        }
        "bfi_b32" => (s[0] & s[1]) | (!s[0] & s[2]),
        "bfm_b32" => (((1u64 << (s[0] & 31)) - 1) as u32) << (s[1] & 31),
        "alignbit_b32" => ((u64::from(s[0]) << 32 | u64::from(s[1])) >> (s[2] & 31)) as u32,
        "alignbyte_b32" => ((u64::from(s[0]) << 32 | u64::from(s[1])) >> (8 * (s[2] & 3))) as u32,
        "lshl_add_u32" => (s[0] << (s[1] & 31)).wrapping_add(s[2]),
        "add_lshl_u32" => s[0].wrapping_add(s[1]) << (s[2] & 31),
        "lshl_or_b32" => (s[0] << (s[1] & 31)) | s[2],
        "and_or_b32" => (s[0] & s[1]) | s[2],
        "or3_b32" => s[0] | s[1] | s[2],
        "xor3_b32" => s[0] ^ s[1] ^ s[2],
        "add3_u32" => s[0].wrapping_add(s[1]).wrapping_add(s[2]),
        "xad_u32" => (s[0] ^ s[1]).wrapping_add(s[2]),
        "mad_u32_u24" => (s[0] & 0xFF_FFFF).wrapping_mul(s[1] & 0xFF_FFFF).wrapping_add(s[2]),
        "mad_i32_i24" => i24(s[0]).wrapping_mul(i24(s[1])).wrapping_add(s[2] as i32) as u32,
        "mul_u32_u24" => (s[0] & 0xFF_FFFF).wrapping_mul(s[1] & 0xFF_FFFF),
        "mul_i32_i24" => i24(s[0]).wrapping_mul(i24(s[1])) as u32,
        "mul_lo_u32" | "mul_lo_i32" => s[0].wrapping_mul(s[1]),
        "mul_hi_u32" => ((u64::from(s[0]) * u64::from(s[1])) >> 32) as u32,
        "mul_hi_i32" => ((i64::from(s[0] as i32) * i64::from(s[1] as i32)) >> 32) as u32,
        "bcnt_u32_b32" => s[0].count_ones().wrapping_add(s[1]),
        "sad_u32" => s[0].abs_diff(s[1]).wrapping_add(s[2]),
        _ => return Err(format!("VALU {name}")),
    };
    Ok(r)
}

/// The inputs of one thread group: its id and the user SGPRs.
pub(crate) struct Dispatch {
    pub group: [u32; 3],
    pub user: Vec<u32>,
}

/// Runs one thread group of `native` (a compute program) on `world`.
pub(crate) fn run(native: &crate::native::NativeProgram, world: World, dispatch: &Dispatch, budget: u64) -> R<Run> {
    run_with(native, world, dispatch, budget, None)
}

/// [`run`], with `poison` spoiling what the lowering need not keep. A group of several waves runs
/// them in turn from one `s_barrier` to the next (wave 0 first), all on one LDS and memory.
pub(crate) fn run_with(
    native: &crate::native::NativeProgram,
    world: World,
    dispatch: &Dispatch,
    budget: u64,
    poison: Option<&Poison>,
) -> R<Run> {
    let crate::native::StageIo::Cs(cs) = &native.io else {
        return Err("not a compute program".into());
    };
    let code = native.patched_code();
    let p = Program::new(&code, native.wave64)?;
    let lanes = if native.wave64 { 64 } else { 32 };
    let [tx, ty, tz] = cs.threads;
    let group = (tx * ty * tz) as usize;
    if group > 16 * lanes {
        return Err(format!("{group} threads: more than 16 waves a group"));
    }
    let mut memory = Memory::default();
    let mut lds: Vec<u32> = (0..16384u64).map(|i| world.value(0x1D5, i)).collect();
    let mut waves = Vec::new();
    for wave in 0..group.div_ceil(lanes) {
        let mut w = Wave::new(&p, world);
        w.number = wave;
        w.poison = poison;
        for (i, x) in dispatch.user.iter().enumerate().take(cs.user_sgprs().into()) {
            w.s[i] = *x;
        }
        let (ids, info) = cs.system_sgprs();
        for (k, s) in ids.iter().enumerate() {
            if let Some(s) = s {
                w.s[usize::from(*s)] = dispatch.group[k];
            }
        }
        if let Some(s) = info {
            w.s[usize::from(s)] = group as u32;
        }
        let mut exec = 0u64;
        for l in 0..lanes {
            let flat = wave * lanes + l;
            if flat >= group {
                break;
            }
            exec |= 1 << l;
            let flat = flat as u32;
            let (x, y, z) = (flat % tx, flat / tx % ty, flat / (tx * ty));
            w.vw(0, l, x);
            w.vw(1, l, y);
            w.vw(2, l, z);
        }
        w.s[EXEC as usize] = exec as u32;
        if lanes == 64 {
            w.s[EXEC as usize + 1] = (exec >> 32) as u32;
        }
        w.s[M0 as usize] = u32::MAX;
        waves.push((w, 0usize, false));
    }
    let mut left = budget;
    loop {
        let mut live = 0;
        for (w, pc, done) in &mut waves {
            if *done {
                continue;
            }
            match w.run_to(pc, &mut memory, &mut lds, &mut left)? {
                Stop::End => *done = true,
                Stop::Barrier => live += 1,
            }
        }
        if live == 0 {
            break;
        }
    }
    let spoilt = waves.iter().map(|(w, ..)| w.spoilt).sum();
    let halved = waves.iter().map(|(w, ..)| w.halved).sum();
    let strays = waves.iter().map(|(w, ..)| w.strays).sum();
    let watched = waves.iter().flat_map(|(w, ..)| w.watched.iter().copied()).collect();
    Ok(Run { memory, lds, steps: budget - left, spoilt, halved, strays, watched })
}

/// The console programs refused today (no wave32 form under the wave-wide skip list), from a folder of `<hash>.compute.cdxil` containers
/// (`XORCIST_EXACT64_SHADERS`, else the bench folder).
const REFUSED: [&str; 3] = ["71883e40620a567a", "7168dd781ca7efb9", "34992f2b65a789a5"];

fn console(hash: &str) -> Option<crate::native::NativeProgram> {
    let dir = std::env::var_os("XORCIST_EXACT64_SHADERS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Projects\NovaGPT\projects\Xorcist\target\bench\shaders"));
    let bytes = std::fs::read(dir.join(format!("{hash}.compute.cdxil"))).ok()?;
    let c = crate::dxbc::Container::parse(&bytes).ok()?;
    let part = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC))?;
    crate::native_programs(part.data).ok()?.into_iter().find(|p| p.stage == crate::native::HwStage::Cs)
}

/// Console wave64 against its folded wave32 form on `seeds` random worlds: memory and LDS
/// word for word. Returns the runs compared (runs the console model cannot finish are left out).
pub(crate) fn check_fold(native: &crate::native::NativeProgram, seeds: u64) -> R<(usize, usize, u64)> {
    let (folded, _) = crate::fold::fold(native).map_err(|(at, why)| format!("fold: {why} at {at:#x}"))?;
    let crate::native::StageIo::Cs(cs) = &native.io else { return Err("not compute".into()) };
    let (mut compared, mut words, mut steps) = (0, 0, 0);
    for seed in 0..seeds {
        let world = World { seed: mix(seed) & !1 | seed & 1 };
        let user: Vec<u32> = (0..u64::from(cs.user_sgprs())).map(|i| world.value(0x5E9, i)).collect();
        let group = [(seed % 7) as u32, (seed / 7 % 5) as u32, (seed % 3) as u32];
        let d = Dispatch { group, user };
        let a = match run(native, world, &d, 2_000_000) {
            Ok(a) => a,
            Err(e) if e.contains("budget") => continue,
            Err(e) => return Err(format!("console run, seed {seed}: {e}")),
        };
        let b = run(&folded, world, &d, 4_000_000).map_err(|e| format!("folded run, seed {seed}: {e}"))?;
        if a.memory != b.memory {
            let diff: Vec<_> = a
                .memory
                .words
                .iter()
                .filter(|(k, v)| b.memory.words.get(k) != Some(v))
                .take(4)
                .map(|(k, v)| (*k, *v, b.memory.words.get(k).copied()))
                .collect();
            let extra = b.memory.words.keys().filter(|k| !a.memory.words.contains_key(k)).count();
            return Err(format!(
                "seed {seed}: memory differs ({} vs {} words, {extra} only folded): {diff:x?}",
                a.memory.words.len(),
                b.memory.words.len()
            ));
        }
        if let Some(i) = (0..a.lds.len()).find(|&i| a.lds[i] != b.lds[i]) {
            return Err(format!("seed {seed}: LDS dword {i} {:#x} vs {:#x}", a.lds[i], b.lds[i]));
        }
        compared += 1;
        words += a.memory.words.len();
        steps += a.steps;
    }
    Ok((compared, words, steps))
}

#[test]
fn halves_round_trip() {
    for h in [0u16, 0x3C00, 0xBC00, 0x7BFF, 0x0001, 0x03FF, 0x7C00, 0xFC00, 0x3555] {
        assert_eq!(f32_to_f16(f16_to_f32(h)), h, "{h:#x}");
    }
    assert!(f16_to_f32(0x7E00).is_nan());
}

#[test]
fn refused_programs_fold_exactly() {
    let mut seen = 0;
    for hash in REFUSED {
        let Some(native) = console(hash) else { continue };
        seen += 1;
        let (compared, words, steps) = check_fold(&native, 64).unwrap_or_else(|e| panic!("{hash}: {e}"));
        eprintln!("{hash}: {compared} worlds the same ({words} memory words written, {steps} console instructions)");
        assert!(compared > 0 && words > 0, "{hash}: no world finished or nothing written");
        // (the comparison sees a change: the folded form of the next thread group differs)
        let (folded, _) = crate::fold::fold(&native).expect("folded");
        let crate::native::StageIo::Cs(cs) = &native.io else { unreachable!() };
        let (a, b) = (1..64u64)
            .find_map(|seed| {
                let world = World { seed: mix(seed) | 1 };
                let user: Vec<u32> = (0..u64::from(cs.user_sgprs())).map(|i| world.value(0x5E9, i)).collect();
                let a = run(&native, world, &Dispatch { group: [1, 1, 0], user: user.clone() }, 2_000_000).ok()?;
                let b = run(&folded, world, &Dispatch { group: [2, 1, 0], user }, 4_000_000).ok()?;
                (!a.memory.words.is_empty()).then_some((a, b))
            })
            .expect("a world that writes");
        assert_ne!(a.memory, b.memory, "{hash}: another group's run compares the same");
    }
    eprintln!("{seen} of {} programs found", REFUSED.len());
}

/// The host forms of `emit::cost::Rewrite::LegacyMulForms` against this model's
/// `v_mul_legacy_f32` ([`legacy_mul`]), bit for bit: the square of every float, and the
/// product of every float with the finite constants of size over 1 the title's hottest
/// programs multiply by (`emit::card_cost_tests`; a few on every float, all on every float
/// of the three lowest exponents, both signs, which is where a product could round to 0,
/// and on a spread of the rest). The constant's form is checked twice: as written (a
/// product, then `+0`) and as a driver may fuse it (one FMA of the product and `+0`), where
/// only NaN payloads may differ (a host's FMA picks its own).
#[test]
fn legacy_mul_forms_match_samples() {
    verify_legacy_mul_forms(32_749, 1 << 11);
}

#[test]
#[ignore = "exhaustive float-domain sweep; run with the optimized Cargo release profile"]
fn legacy_mul_forms_are_exact() {
    verify_legacy_mul_forms(1, 1 << 20);
}

fn verify_legacy_mul_forms(stride: usize, samples: u32) {
    use crate::emit::cost::{LegacyForm, legacy_mul_form};
    let form = |k: f32| legacy_mul_form(true, false, Some(k));
    let check = |k: f32, x: f32| {
        let want = legacy_mul(k, x);
        assert_eq!(want.to_bits(), legacy_mul(x, k).to_bits());
        let written = k * x + 0.0;
        assert_eq!(written.to_bits(), want.to_bits(), "k {:#010x} x {:#010x}", k.to_bits(), x.to_bits());
        let fused = k.mul_add(x, 0.0);
        assert!(
            fused.to_bits() == want.to_bits() || fused.is_nan() && want.is_nan(),
            "fused: k {:#010x} x {:#010x}",
            k.to_bits(),
            x.to_bits()
        );
    };
    // every square
    assert_eq!(legacy_mul_form(true, true, None), LegacyForm::Plain);
    const CONSTANTS: [u32; 88] = [
        0x3F8020C5, 0x3F814AFD, 0x3F82FC67, 0x3F8B2164, 0x3F8E38E4, 0x3F908000, 0x3F93CD3A, 0x3F969696, 0x3FA00000,
        0x3FA2F983, 0x3FAAAAAB, 0x3FB72474, 0x3FB8AA3B, 0x3FC00000, 0x3FC4EC4F, 0x3FC90FDB, 0x3FCCCCCD, 0x3FE66666,
        0x3FF47645, 0x40008102, 0x40056042, 0x40060A92, 0x4019999A, 0x40200000, 0x402CF915, 0x403758B4, 0x40384A12,
        0x40400000, 0x40490FDB, 0x404BC226, 0x40555555, 0x40800000, 0x40818618, 0x40A00000, 0x40A00001, 0x40B2D2D8,
        0x40D55555, 0x40E00000, 0x41000000, 0x41039CE7, 0x41200000, 0x413F6CF1, 0x41480000, 0x414EB852, 0x41555555,
        0x41600000, 0x41700000, 0x41800000, 0x41840000, 0x419FFFFE, 0x41A00000, 0x41AC3006, 0x41C7FFFF, 0x41C80000,
        0x41C8000D, 0x41F80000, 0x42000000, 0x42055556, 0x42200000, 0x4253EE82, 0x427C0000, 0x42800000, 0x42880000,
        0x42C80000, 0x42C8000D, 0x42FE0000, 0x4348000D, 0x437A0000, 0x437EFFFF, 0x437F0000, 0x43A6AAAB, 0x43FA0000,
        0x4479FFFF, 0x447A0000, 0x44800000, 0x44FFE000, 0x45F09009, 0x46875104, 0x4F7FFFFE, 0x4F800000,
        0xBFB8AA3B, 0xBFBACD9F, 0xC0000000, 0xC038AA3B, 0xC1200000, 0xC4B4563E, 0xC61C4000, 0xC8F42400,
    ];
    // (and the ends of the range: just over 1 either side, the largest finite)
    let ends = [0x3F80_0001u32, 0xBF80_0001, 0x7F7F_FFFF, 0xFF7F_FFFF];
    enum Sweep {
        Squares(u32),
        NearZero(f32),
        Full(f32, u32),
    }
    // Each full domain consists of sixteen disjoint slices of 2^28 words.
    // Place long sweeps first so one such slice cannot hold up an idle pool.
    let slice = 1u32 << 28;
    let mut sweeps = Vec::new();
    for first in (0..=u32::MAX).step_by(slice as usize) {
        sweeps.push(Sweep::Squares(first));
        for k in [0x3F80_0001, 0xBF80_0001, 0x3F8020C5, 0x437F0000, 0x4F800000, 0x7F7F_FFFF] {
            sweeps.push(Sweep::Full(f(k), first));
        }
    }
    sweeps.extend(CONSTANTS.iter().chain(&ends).map(|&b| Sweep::NearZero(f(b))));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(sweeps.len());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while let Some(sweep) = sweeps.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    match *sweep {
                        Sweep::Squares(first) => {
                            for bits in (first..=first | (slice - 1)).step_by(stride) {
                                let x = f(bits);
                                assert_eq!((x * x).to_bits(), legacy_mul(x, x).to_bits(), "{bits:#010x}");
                            }
                        }
                        Sweep::Full(k, first) => {
                            for bits in (first..=first | (slice - 1)).step_by(stride) {
                                check(k, f(bits));
                            }
                        }
                        Sweep::NearZero(k) => {
                            assert_eq!(form(k), LegacyForm::PlusZero, "{:#010x}", k.to_bits());
                            for bits in (0..(3 * (1u32 << 23))).step_by(stride) {
                                check(k, f(bits));
                                check(k, f(bits | 0x8000_0000));
                            }
                            for i in 0..samples {
                                check(k, f((i as u64 * 0x9E37_79B9 % (1u64 << 32)) as u32));
                            }
                            for bits in [0, 1, 2, 0x007F_FFFF, 0x0080_0000, 0x0080_0001] {
                                check(k, f(bits));
                                check(k, f(bits | 0x8000_0000));
                            }
                            for bits in [0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0001, 0x7F80_0001, 0x7F7F_FFFF, 0xFF7F_FFFF] {
                                check(k, f(bits));
                            }
                        }
                    }
                }
            });
        }
    });
    // and where it would not be exact, the form is not taken: a half times the smallest
    // denormal rounds to 0 with its sign, which the legacy product keeps
    assert_eq!(form(-0.5), LegacyForm::Tested);
    assert_eq!(form(1.0), LegacyForm::Tested);
    assert_eq!(legacy_mul(-0.5, f(1)).to_bits(), 0x8000_0000);
    assert_ne!((-0.5 * f(1) + 0.0).to_bits(), 0x8000_0000);
}

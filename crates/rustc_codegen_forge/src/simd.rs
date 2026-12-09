//! Portable SIMD intrinsics (`simd_*`).
//!
//! Vectors of 8 or 16 bytes whose lanes fit a [`VecShape`] are lowered to the
//! IR's vector instructions (see [`try_vector_intrinsic`]); everything else is
//! emulated lane by lane through memory. As an SSA value a 16-byte vector is a
//! `v128` and an 8-byte vector an `f64` (same `d` register, bit-exact moves),
//! which matches the AAPCS64 short-vector convention used by LLVM. Vector ops
//! on 8-byte vectors run on a `v128` whose low half holds the vector.

use forge_ir::{BinaryOp, FloatCC, IntCC, MemFlags, Type, UnaryOp, Value, VecShape};
use rustc_abi::BackendRepr;
use rustc_middle::mir::ConstValue;
use rustc_middle::mir::interpret::{alloc_range, read_target_uint};
use rustc_middle::mir::{self, Operand};
use rustc_middle::ty::layout::{HasTypingEnv, TyAndLayout};
use rustc_middle::ty::{self, Ty};
use rustc_span::{Span, Spanned, Symbol};

use crate::base::{FunctionCx, codegen_operand};
use crate::place::{CPlace, CValue, Pointer};

/// IR type used to pass a SIMD vector of this layout in a register.
pub(crate) fn simd_abi_type(tcx: ty::TyCtxt<'_>, layout: TyAndLayout<'_>) -> Type {
    match layout.size.bytes() {
        8 => Type::F64,
        16 => Type::V128,
        n => tcx.dcx().fatal(format!(
            "rustc_codegen_forge: {n}-byte SIMD vectors ({}) are not supported yet",
            layout.ty
        )),
    }
}

struct Lanes<'tcx> {
    count: u64,
    layout: TyAndLayout<'tcx>,
    ty: Type,
}

fn lanes<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Lanes<'tcx> {
    let (count, lane_ty) = ty.simd_size_and_type(fx.tcx);
    let layout = fx.layout_of(lane_ty);
    let ir = match layout.backend_repr {
        BackendRepr::Scalar(_) if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
            && matches!(lane_ty.kind(), ty::Float(ty::FloatTy::F16)) => Type::I16,
        BackendRepr::Scalar(s) => fx.scalar_ty(s),
        _ => panic!("non-scalar SIMD lane"),
    };
    Lanes { count, layout, ty: ir }
}

fn lane_ptr(fx: &mut FunctionCx<'_, '_, '_>, base: Pointer, l: &Lanes<'_>, i: u64) -> Pointer {
    base.offset_i64(fx, (i * l.layout.size.bytes()) as i64)
}

fn read_lane(fx: &mut FunctionCx<'_, '_, '_>, base: Pointer, l: &Lanes<'_>, i: u64) -> Value {
    let p = lane_ptr(fx, base, l, i);
    p.load(fx, l.ty, MemFlags::default())
}

fn write_lane(fx: &mut FunctionCx<'_, '_, '_>, base: Pointer, l: &Lanes<'_>, i: u64, v: Value) {
    let p = lane_ptr(fx, base, l, i);
    p.store(fx, v, MemFlags::default())
}

fn mem<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>) -> Pointer {
    v.force_stack(fx).0
}

/// Destination memory for a SIMD result; writes go through a temporary if `ret` is not memory.
struct Dest<'tcx> {
    ret: CPlace<'tcx>,
    tmp: Option<CPlace<'tcx>>,
    ptr: Pointer,
}

fn dest<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>) -> Dest<'tcx> {
    match ret.try_to_ptr() {
        Some(ptr) => Dest { ret, tmp: None, ptr },
        None => {
            let tmp = CPlace::new_stack_slot(fx, ret.layout());
            Dest { ret, tmp: Some(tmp), ptr: tmp.to_ptr() }
        }
    }
}

fn finish_dest<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, d: Dest<'tcx>) {
    if let Some(tmp) = d.tmp {
        let v = tmp.to_cvalue(fx);
        d.ret.write_cvalue(fx, v);
    }
}

fn bool_to_mask(fx: &mut FunctionCx<'_, '_, '_>, b: Value, ty: Type) -> Value {
    let w = fx.bcx.int_cast(b, ty.as_int(), false);
    let m = fx.bcx.unary(UnaryOp::Ineg, ty.as_int(), w);
    fx.bitcast_to(m, ty)
}

fn is_signed(ty: Ty<'_>) -> bool {
    matches!(ty.kind(), ty::Int(_))
}

/// Extracts an integer constant value, looking through chains of integer casts
/// (`Trunc`, `Uext`, `Sext`). Returns `(bits_masked_to_width, width)`.
fn const_int_bits(func: &forge_ir::Function, v: Value) -> Option<(u64, u32)> {
    let mask = |bits: u32| if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    match *func.value_inst_data(v)? {
        forge_ir::InstData::Iconst { ty, imm } if ty.is_int() && ty.bits() <= 64 => {
            let bits = ty.bits();
            Some((imm as u64 & mask(bits), bits))
        }
        forge_ir::InstData::Unary { op: UnaryOp::Trunc, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let (val, _) = const_int_bits(func, arg)?;
            let bits = ty.bits();
            Some((val & mask(bits), bits))
        }
        forge_ir::InstData::Unary { op: UnaryOp::Uext, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let (val, _) = const_int_bits(func, arg)?;
            Some((val, ty.bits()))
        }
        forge_ir::InstData::Unary { op: UnaryOp::Sext, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let (val, from_bits) = const_int_bits(func, arg)?;
            let shift = 64 - from_bits;
            let sext = ((val << shift) as i64 >> shift) as u64;
            let bits = ty.bits();
            Some((sext & mask(bits), bits))
        }
        _ => None,
    }
}

/// Extracts an integer constant operand, looking through integer cast chains.
fn const_int_operand(func: &forge_ir::Function, v: Value) -> Option<i64> {
    const_int_bits(func, v).map(|(val, _)| val as i64)
}

/// Alignment flags for `simd_masked_load` / `simd_masked_store` from the
/// `const ALIGN: SimdAlign` generic argument (`0 = Unaligned`, `1 = Element`,
/// `2 = Vector`). Never sets `NOTRAP`: masked-off lanes may point anywhere.
fn simd_align_flags<'tcx>(args: crate::intrinsics::GenericArgs<'tcx>, idx: usize) -> MemFlags {
    #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_102)))]
    use rustc_middle::ty::consts::ConstExt;
    if args.len() <= idx {
        return MemFlags::default();
    }
    let discr = args.const_at(idx).to_value().to_branch()[0].to_leaf();
    match discr.to_bits(discr.size()) {
        1 | 2 => MemFlags::ALIGNED,
        _ => MemFlags::default(),
    }
}

fn const_operand_bytes<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, op: &Operand<'tcx>, len: u64) -> Option<Vec<u8>> {
    let c = op.constant()?;
    let cv = fx.monomorphize(c.const_);
    let val = cv.eval(fx.tcx, fx.typing_env(), c.span).ok()?;
    match val {
        ConstValue::Indirect { alloc_id, offset } => {
            let alloc = fx.tcx.global_alloc(alloc_id).unwrap_memory();
            let bytes = alloc
                .inner()
                .get_bytes_strip_provenance(fx, alloc_range(offset, rustc_abi::Size::from_bytes(len)))
                .ok()?;
            Some(bytes.to_vec())
        }
        ConstValue::Scalar(rustc_middle::mir::interpret::Scalar::Int(i)) => {
            let size = i.size().bytes();
            if len > size {
                return None;
            }
            Some(i.to_bits(i.size()).to_le_bytes()[..len as usize].to_vec())
        }
        _ => None,
    }
}

fn const_operand_u128<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, op: &Operand<'tcx>) -> Option<u128> {
    let c = op.constant()?;
    let cv = fx.monomorphize(c.const_);
    match cv.eval(fx.tcx, fx.typing_env(), c.span).ok()? {
        ConstValue::Scalar(rustc_middle::mir::interpret::Scalar::Int(i)) => Some(i.to_bits(i.size())),
        _ => None,
    }
}

fn shuffle_const_generic_indices<'tcx>(
    generic_args: crate::intrinsics::GenericArgs<'tcx>,
) -> Option<Vec<u32>> {
    #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_102)))]
    use rustc_middle::ty::consts::ConstExt;
    let c = generic_args.get(2)?.as_const()?;
    let val = c.to_value();
    let branch = val.to_branch();
    let mut out = Vec::with_capacity(branch.len());
    for elem in branch {
        out.push(elem.to_leaf().to_u32());
    }
    Some(out)
}

/// The memory index of `llvm.wasm.memory.{size,grow}`, if a constant.
fn wasm_memory_index<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, op: &Operand<'tcx>) -> Option<u128> {
    let c = op.constant()?;
    let cv = fx.monomorphize(c.const_);
    match cv.eval(fx.tcx, fx.typing_env(), c.span).ok()? {
        ConstValue::Scalar(rustc_middle::mir::interpret::Scalar::Int(i)) => Some(i.to_bits(i.size())),
        _ => None,
    }
}

/// A SIMD type that maps onto (the low half of) one `v128` register.
#[derive(Clone, Copy, PartialEq, Eq)]
struct VecTy {
    shape: VecShape,
    count: u64,
    /// 8 or 16.
    bytes: u64,
    signed: bool,
}

fn vec_ty<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<VecTy> {
    if !ty.is_simd() {
        return None;
    }
    let (count, lane_ty) = ty.simd_size_and_type(fx.tcx);
    if !matches!(lane_ty.kind(), ty::Int(_) | ty::Uint(_) | ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64)) {
        return None;
    }
    let lane = fx.layout_of(lane_ty);
    let bytes = fx.layout_of(ty).size.bytes();
    if (bytes != 8 && bytes != 16) || count * lane.size.bytes() != bytes {
        return None;
    }
    let BackendRepr::Scalar(s) = lane.backend_repr else { return None };
    let shape = VecShape::from_lane(fx.scalar_ty(s))?;
    Some(VecTy { shape, count, bytes, signed: is_signed(lane_ty) })
}

/// The vector as a `v128` (8-byte vectors are duplicated into both halves).
fn load_v<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>, vt: VecTy) -> Value {
    let s = v.load_scalar(fx);
    if vt.bytes == 16 {
        return s;
    }
    let d = fx.bitcast_to(s, Type::F64);
    fx.bcx.splat(VecShape::F64x2, d)
}

fn store_v<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, v: Value, vt: VecTy) {
    let s = if vt.bytes == 16 { v } else { fx.bcx.extract_lane(VecShape::F64x2, v, 0) };
    ret.write_cvalue(fx, CValue::by_val(s, ret.layout()));
}

/// `FORGE_NO_VECTOR_SIMD=1` forces lane-by-lane emulation (for A/B checks).
fn vector_simd_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::env_flag("FORGE_NO_VECTOR_SIMD"))
}

/// `FORGE_NO_WIDE_SIMD=1` keeps lane-by-lane emulation for vectors of more
/// than 16 bytes (for A/B checks).
fn wide_vector_simd_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::env_flag("FORGE_NO_WIDE_SIMD"))
}

/// `FORGE_SIMD_LOG=1` reports every SIMD intrinsic call that is emulated lane
/// by lane (to find the ones worth a vector lowering).
fn log_emulated<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, name: &str, args: &[Spanned<Operand<'tcx>>]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| crate::env_flag("FORGE_SIMD_LOG")) {
        let tys: Vec<String> = rustc_middle::ty::print::with_no_trimmed_paths!(
            args.iter().map(|a| fx.monomorphize(a.node.ty(fx.mir, fx.tcx)).to_string()).collect()
        );
        eprintln!("forge: emulated SIMD intrinsic {name}({})", tys.join(", "));
    }
}

/// A SIMD type of several times 16 bytes (AVX2, AVX-512 and wide portable
/// vectors, up to 64 chunks) whose 16-byte chunks each map onto a `v128`:
/// the type of a chunk and the number of chunks.
fn wide_ty<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<(VecTy, u64)> {
    if !ty.is_simd() {
        return None;
    }
    let (count, lane_ty) = ty.simd_size_and_type(fx.tcx);
    if !matches!(lane_ty.kind(), ty::Int(_) | ty::Uint(_) | ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64)) {
        return None;
    }
    let lane = fx.layout_of(lane_ty);
    let bytes = fx.layout_of(ty).size.bytes();
    if !(32..=1024).contains(&bytes) || bytes % 16 != 0 || count * lane.size.bytes() != bytes {
        return None;
    }
    let BackendRepr::Scalar(s) = lane.backend_repr else { return None };
    let shape = VecShape::from_lane(fx.scalar_ty(s))?;
    let chunks = bytes / 16;
    Some((VecTy { shape, count: count / chunks, bytes: 16, signed: is_signed(lane_ty) }, chunks))
}

/// The 16-byte chunks of a wide vector, each as a `v128`.
fn load_chunks<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>, chunks: u64) -> Vec<Value> {
    let p = mem(fx, v);
    (0..chunks).map(|h| p.offset_i64(fx, 16 * h as i64).load(fx, Type::V128, MemFlags::default())).collect()
}

fn store_chunks<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, vals: &[Value]) {
    let d = dest(fx, ret);
    for (h, &v) in vals.iter().enumerate() {
        d.ptr.offset_i64(fx, 16 * h as i64).store(fx, v, MemFlags::default());
    }
    finish_dest(fx, d);
}

fn is_x86_64(fx: &FunctionCx<'_, '_, '_>) -> bool {
    fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
}

fn has_x86_feature(fx: &FunctionCx<'_, '_, '_>, feat: &str) -> bool {
    is_x86_64(fx)
        && fx.tcx.asm_target_features(fx.instance.def_id()).iter().any(|f| f.as_str() == feat)
}

fn is_aarch64(fx: &FunctionCx<'_, '_, '_>) -> bool {
    fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64
}

fn is_wasm32(fx: &FunctionCx<'_, '_, '_>) -> bool {
    fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32
}

fn wasm_simd_enabled(fx: &FunctionCx<'_, '_, '_>) -> bool {
    !is_wasm32(fx)
        || fx.mcx.module.decls.wasm_simd
        || fx.tcx.asm_target_features(fx.instance.def_id()).iter().any(|f| f.as_str() == "simd128")
}

fn wasm_supports_vbinary(op: BinaryOp, shape: VecShape) -> bool {
    let float = shape.is_float();
    match op {
        BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => true,
        BinaryOp::Swizzle => shape == VecShape::I8x16,
        BinaryOp::Iadd | BinaryOp::Isub => !float,
        BinaryOp::Imul => matches!(shape, VecShape::I16x8 | VecShape::I32x4 | VecShape::I64x2),
        BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
            matches!(shape, VecShape::I8x16 | VecShape::I16x8 | VecShape::I32x4)
        }
        BinaryOp::Sqrdmulh => shape == VecShape::I16x8,
        BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv | BinaryOp::Fmin | BinaryOp::Fmax => float,
        _ => false,
    }
}

fn wasm_supports_vunary(op: UnaryOp, shape: VecShape) -> bool {
    let float = shape.is_float();
    match op {
        UnaryOp::Bnot => true,
        UnaryOp::Ineg => !float,
        UnaryOp::Popcnt => shape == VecShape::I8x16,
        UnaryOp::Fabs
        | UnaryOp::Fneg
        | UnaryOp::Sqrt
        | UnaryOp::Ceil
        | UnaryOp::Floor
        | UnaryOp::FTrunc
        | UnaryOp::Nearest => float,
        UnaryOp::SToF | UnaryOp::UToF => shape == VecShape::F32x4,
        UnaryOp::FToSSat | UnaryOp::FToUSat => shape == VecShape::I32x4,
        _ => false,
    }
}

fn wasm_supports_vicmp(cc: IntCC, shape: VecShape) -> bool {
    !shape.is_float()
        && (shape != VecShape::I64x2
            || matches!(cc, IntCC::Eq | IntCC::Ne | IntCC::Slt | IntCC::Sgt | IntCC::Sle | IntCC::Sge))
}

fn wasm_supports_vfcmp(cc: FloatCC, shape: VecShape) -> bool {
    shape.is_float()
        && matches!(cc, FloatCC::Eq | FloatCC::Ne | FloatCC::Lt | FloatCC::Gt | FloatCC::Le | FloatCC::Ge)
}

fn wasm_supports_vreduce(op: BinaryOp, shape: VecShape) -> bool {
    match op {
        BinaryOp::Iadd => !shape.is_float(),
        BinaryOp::Fadd => shape.is_float(),
        _ => false,
    }
}

/// Encoding of the NEON saturating add or subtract of whole registers with
/// `bits`-wide lanes. "Three same": 0 Q U 01110 size 1 Rm opcode 1 Rn Rd.
fn saturating_word(add: bool, signed: bool, bits: u32) -> u32 {
    let opcode = if add { 0b00001 } else { 0b00101 };
    0x4E20_0400 | (u32::from(!signed) << 29) | ((bits.trailing_zeros() - 3) << 22) | (opcode << 11)
}

/// Lane-wise saturating addition or subtraction, if the target does it
/// without going through scalars.
fn saturating<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, n: &str, vt: VecTy) -> Option<impl Fn(&mut FunctionCx<'_, '_, 'tcx>, Value, Value) -> Value + use<'tcx>> {
    let neon = is_aarch64(fx);
    if vt.shape.is_float() || (!neon && vt.shape.lane_bits() > 32) {
        return None;
    }
    let add = n == "simd_saturating_add";
    let VecTy { shape, signed, .. } = vt;
    Some(move |fx: &mut FunctionCx<'_, '_, 'tcx>, a, b| {
        if neon {
            let name = format!("__forge_a64_raw_{:08x}_Dnm_v128v128v128", saturating_word(add, signed, shape.lane_bits()));
            return fx.lib_call(&name, &[Type::V128; 2], &[Type::V128], &[a, b])[0];
        }
        saturating_ops(&mut fx.bcx, shape, add, signed, a, b)
    })
}

/// [`saturating`] in terms of other vector operations.
fn saturating_ops(bcx: &mut forge_ir::builder::FunctionBuilder<'_>, shape: VecShape, add: bool, signed: bool, a: Value, b: Value) -> Value {
    use BinaryOp::{Band, Bxor, Iadd, Isub, Umin};
    match (signed, add) {
        // a + min(b, MAX - a)
        (false, true) => {
            let room = bcx.vunary(UnaryOp::Bnot, shape, a);
            let b = bcx.vbinary(Umin, shape, b, room);
            bcx.vbinary(Iadd, shape, a, b)
        }
        // a - min(a, b)
        (false, false) => {
            let b = bcx.vbinary(Umin, shape, a, b);
            bcx.vbinary(Isub, shape, a, b)
        }
        // Overflow: the result's sign differs from the first operand's, and
        // the operands' signs are equal (add) or differ (sub). It is then
        // opposite to the exact result's.
        (true, _) => {
            let r = bcx.vbinary(if add { Iadd } else { Isub }, shape, a, b);
            let ar = bcx.vbinary(Bxor, shape, a, r);
            let other = bcx.vbinary(Bxor, shape, b, if add { r } else { a });
            let of = bcx.vbinary(Band, shape, ar, other);
            let zero = bcx.vconst(0);
            let of = bcx.vicmp(IntCC::Slt, shape, of, zero);
            let negative = bcx.vicmp(IntCC::Slt, shape, r, zero);
            let lane = shape.lane_ty();
            let min = bcx.iconst(lane, 1i64 << (lane.bits() - 1));
            let min = bcx.splat(shape, min);
            let sat = bcx.vbinary(Bxor, shape, negative, min);
            bcx.vselect(of, sat, r)
        }
    }
}

/// `a * b + c` per lane, rounded once (NEON `fmla`, on baseline AArch64).
fn fused_multiply_add(fx: &mut FunctionCx<'_, '_, '_>, shape: VecShape, a: Value, b: Value, c: Value) -> Value {
    let word = fused_word(shape);
    // The accumulator goes last, as the tied operand.
    let name = format!("__forge_a64_raw_{word:08x}_Dnmt_v128v128v128v128");
    fx.lib_call(&name, &[Type::V128; 3], &[Type::V128], &[a, b, c])[0]
}

/// Float "three same": 0 Q U 01110 a sz 1 Rm opcode 1 Rn Rd.
fn fused_word(shape: VecShape) -> u32 {
    0x4E20_CC00 | (u32::from(shape == VecShape::F64x2) << 22)
}

/// Encoding of NEON `sli` / `sri` (shift left/right and insert, immediate).
/// Vector: `0 Q 1 011110 immh immb opcode 1 Rn Rd`.
/// Scalar (64-bit, single lane): `0 1 1 111110 immh immb opcode 1 Rn Rd`.
fn shift_insert_word(left: bool, lane: u32, bytes: u64, amount: u32) -> u32 {
    let opcode = if left { 0b01010 } else { 0b01000 };
    let imm = if left { lane + amount } else { 2 * lane - amount };
    let scalar = lane == 64 && bytes == 8;
    let q = u32::from(bytes == 16 || scalar);
    0x2F00_0400 | (q << 30) | (u32::from(scalar) << 28) | (imm << 16) | (opcode << 11)
}

#[cfg(test)]
#[test]
fn neon_words() {
    // Register fields zero: op v0, v0, v0.
    assert_eq!(saturating_word(true, true, 8), 0x4E20_0C00); // sqadd.16b
    assert_eq!(saturating_word(true, false, 8), 0x6E20_0C00); // uqadd.16b
    assert_eq!(saturating_word(false, true, 16), 0x4E60_2C00); // sqsub.8h
    assert_eq!(saturating_word(false, false, 64), 0x6EE0_2C00); // uqsub.2d
    assert_eq!(fused_word(VecShape::F32x4), 0x4E20_CC00); // fmla.4s
    assert_eq!(fused_word(VecShape::F64x2), 0x4E60_CC00); // fmla.2d

    // SLI vector & scalar encodings (register fields zero: sli v0/d0, v0/d0, #imm).
    assert_eq!(shift_insert_word(true, 8, 8, 0), 0x2F08_5400); // sli.8b #0
    assert_eq!(shift_insert_word(true, 8, 8, 3), 0x2F0B_5400); // sli.8b #3
    assert_eq!(shift_insert_word(true, 8, 8, 7), 0x2F0F_5400); // sli.8b #7
    assert_eq!(shift_insert_word(true, 8, 16, 0), 0x6F08_5400); // sli.16b #0
    assert_eq!(shift_insert_word(true, 8, 16, 5), 0x6F0D_5400); // sli.16b #5
    assert_eq!(shift_insert_word(true, 16, 8, 0), 0x2F10_5400); // sli.4h #0
    assert_eq!(shift_insert_word(true, 16, 8, 15), 0x2F1F_5400); // sli.4h #15
    assert_eq!(shift_insert_word(true, 16, 16, 1), 0x6F11_5400); // sli.8h #1
    assert_eq!(shift_insert_word(true, 32, 8, 0), 0x2F20_5400); // sli.2s #0
    assert_eq!(shift_insert_word(true, 32, 8, 31), 0x2F3F_5400); // sli.2s #31
    assert_eq!(shift_insert_word(true, 32, 16, 12), 0x6F2C_5400); // sli.4s #12
    assert_eq!(shift_insert_word(true, 64, 16, 0), 0x6F40_5400); // sli.2d #0
    assert_eq!(shift_insert_word(true, 64, 16, 63), 0x6F7F_5400); // sli.2d #63
    assert_eq!(shift_insert_word(true, 64, 8, 0), 0x7F40_5400); // sli d0, d0, #0
    assert_eq!(shift_insert_word(true, 64, 8, 1), 0x7F41_5400); // sli d0, d0, #1
    assert_eq!(shift_insert_word(true, 64, 8, 63), 0x7F7F_5400); // sli d0, d0, #63

    // SRI vector & scalar encodings (register fields zero: sri v0/d0, v0/d0, #imm).
    assert_eq!(shift_insert_word(false, 8, 8, 1), 0x2F0F_4400); // sri.8b #1
    assert_eq!(shift_insert_word(false, 8, 8, 8), 0x2F08_4400); // sri.8b #8
    assert_eq!(shift_insert_word(false, 8, 16, 3), 0x6F0D_4400); // sri.16b #3
    assert_eq!(shift_insert_word(false, 16, 8, 1), 0x2F1F_4400); // sri.4h #1
    assert_eq!(shift_insert_word(false, 16, 8, 16), 0x2F10_4400); // sri.4h #16
    assert_eq!(shift_insert_word(false, 16, 16, 7), 0x6F19_4400); // sri.8h #7
    assert_eq!(shift_insert_word(false, 32, 8, 1), 0x2F3F_4400); // sri.2s #1
    assert_eq!(shift_insert_word(false, 32, 8, 32), 0x2F20_4400); // sri.2s #32
    assert_eq!(shift_insert_word(false, 32, 16, 13), 0x6F33_4400); // sri.4s #13
    assert_eq!(shift_insert_word(false, 64, 16, 1), 0x6F7F_4400); // sri.2d #1
    assert_eq!(shift_insert_word(false, 64, 16, 64), 0x6F40_4400); // sri.2d #64
    assert_eq!(shift_insert_word(false, 64, 8, 1), 0x7F7F_4400); // sri d0, d0, #1
    assert_eq!(shift_insert_word(false, 64, 8, 64), 0x7F40_4400); // sri d0, d0, #64
}

#[cfg(test)]
#[test]
fn const_int_operand_unwraps_casts() {
    use forge_ir::builder::{FunctionBuilder, SsaState};
    use forge_ir::{Function, Signature};
    let sig = Signature::new(&[Type::I32], &[]);
    let mut f = Function::new("const_cast".to_owned(), sig);
    let mut ssa = SsaState::default();
    let mut bcx = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = bcx.create_block();
    let param = bcx.append_block_param(entry, Type::I32);
    bcx.switch_to_block(entry);
    bcx.seal_block(entry);

    let c_pos = bcx.iconst(Type::I32, 0x15);
    let trunc_pos = bcx.int_cast(c_pos, Type::I8, false);
    let uext_pos = bcx.int_cast(trunc_pos, Type::I32, false);

    let c_hi = bcx.iconst(Type::I32, 0x185);
    let trunc_hi = bcx.int_cast(c_hi, Type::I8, false); // 0x85 (133)
    let uext_hi = bcx.int_cast(trunc_hi, Type::I32, false); // 0x0000_0085
    let sext_hi = bcx.int_cast(trunc_hi, Type::I32, true); // 0xFFFF_FF85
    let sext_trunc = bcx.int_cast(sext_hi, Type::I8, false); // 0x85
    let sext_64 = bcx.int_cast(trunc_hi, Type::I64, true); // -123i64
    let param_trunc = bcx.int_cast(param, Type::I8, false);

    assert_eq!(const_int_operand(bcx.func, c_pos), Some(0x15));
    assert_eq!(const_int_operand(bcx.func, trunc_pos), Some(0x15));
    assert_eq!(const_int_operand(bcx.func, uext_pos), Some(0x15));
    assert_eq!(const_int_operand(bcx.func, trunc_hi), Some(0x85));
    assert_eq!(const_int_operand(bcx.func, uext_hi), Some(0x85));
    assert_eq!(const_int_operand(bcx.func, sext_hi), Some(0xFFFF_FF85u32 as i64));
    assert_eq!(const_int_operand(bcx.func, sext_trunc), Some(0x85));
    assert_eq!(const_int_operand(bcx.func, sext_64), Some(-123i64));
    assert_eq!(const_int_operand(bcx.func, param), None);
    assert_eq!(const_int_operand(bcx.func, param_trunc), None);
}

#[cfg(all(test, feature = "backend"))]
#[test]
fn saturating_ops_compile_on_x86() {
    use forge_ir::builder::{FunctionBuilder, SsaState};
    use forge_ir::{Function, Linkage, Module, Signature};
    let mut m = Module::new();
    for shape in [VecShape::I8x16, VecShape::I16x8, VecShape::I32x4] {
        for (add, signed) in [(false, false), (false, true), (true, false), (true, true)] {
            let name = format!("{}_{add}_{signed}", shape.name());
            let sig = Signature::new(&[Type::V128; 2], &[Type::V128]);
            let id = m.declare_func(&name, sig.clone(), Linkage::Export);
            let mut f = Function::new(name, sig);
            let mut ssa = SsaState::default();
            let mut bcx = FunctionBuilder::new(&mut f, &mut ssa);
            let entry = bcx.create_block();
            let [a, b] = [(); 2].map(|_| bcx.append_block_param(entry, Type::V128));
            bcx.switch_to_block(entry);
            bcx.seal_block(entry);
            let v = saturating_ops(&mut bcx, shape, add, signed, a, b);
            bcx.ret(&[v]);
            bcx.finalize();
            m.define_func(id, f);
        }
    }
    for opt_level in [forge::OptLevel::O0, forge::OptLevel::O3] {
        let triple = "x86_64-apple-darwin".to_owned();
        let options = forge::CompileOptions { triple, opt_level, verify: true, ..Default::default() };
        assert!(!forge::compile_module(m.clone(), &options).unwrap().is_empty());
    }
}

#[cfg(test)]
#[test]
fn wasm_simd_support_predicates() {
    assert!(wasm_supports_vbinary(BinaryOp::Iadd, VecShape::I32x4));
    assert!(wasm_supports_vbinary(BinaryOp::Imul, VecShape::I64x2));
    assert!(!wasm_supports_vbinary(BinaryOp::Imul, VecShape::I8x16));
    assert!(!wasm_supports_vbinary(BinaryOp::Ishl, VecShape::I32x4));
    assert!(!wasm_supports_vbinary(BinaryOp::Sshr, VecShape::I64x2));
    assert!(!wasm_supports_vbinary(BinaryOp::Ushr, VecShape::I32x4));
    assert!(wasm_supports_vbinary(BinaryOp::Smin, VecShape::I32x4));
    assert!(!wasm_supports_vbinary(BinaryOp::Umin, VecShape::I64x2));
    assert!(wasm_supports_vbinary(BinaryOp::Swizzle, VecShape::I8x16));
    assert!(!wasm_supports_vbinary(BinaryOp::Swizzle, VecShape::I32x4));
    assert!(wasm_supports_vbinary(BinaryOp::Sqrdmulh, VecShape::I16x8));
    assert!(!wasm_supports_vbinary(BinaryOp::Sqrdmulh, VecShape::I32x4));
    assert!(wasm_supports_vbinary(BinaryOp::Fmin, VecShape::F64x2));

    assert!(wasm_supports_vunary(UnaryOp::Bnot, VecShape::I64x2));
    assert!(wasm_supports_vunary(UnaryOp::Ineg, VecShape::I64x2));
    assert!(!wasm_supports_vunary(UnaryOp::Ineg, VecShape::F32x4));
    assert!(wasm_supports_vunary(UnaryOp::Popcnt, VecShape::I8x16));
    assert!(!wasm_supports_vunary(UnaryOp::Popcnt, VecShape::I32x4));
    assert!(!wasm_supports_vunary(UnaryOp::Round, VecShape::F32x4));
    assert!(wasm_supports_vunary(UnaryOp::Nearest, VecShape::F64x2));
    assert!(wasm_supports_vunary(UnaryOp::SToF, VecShape::F32x4));
    assert!(!wasm_supports_vunary(UnaryOp::UToF, VecShape::F64x2));
    assert!(wasm_supports_vunary(UnaryOp::FToUSat, VecShape::I32x4));
    assert!(!wasm_supports_vunary(UnaryOp::FToSSat, VecShape::I64x2));

    assert!(wasm_supports_vicmp(IntCC::Ult, VecShape::I32x4));
    assert!(wasm_supports_vicmp(IntCC::Slt, VecShape::I64x2));
    assert!(!wasm_supports_vicmp(IntCC::Ult, VecShape::I64x2));
    assert!(!wasm_supports_vicmp(IntCC::Eq, VecShape::F32x4));

    assert!(wasm_supports_vfcmp(FloatCC::Lt, VecShape::F64x2));
    assert!(!wasm_supports_vfcmp(FloatCC::Eq, VecShape::I32x4));

    assert!(wasm_supports_vreduce(BinaryOp::Iadd, VecShape::I32x4));
    assert!(wasm_supports_vreduce(BinaryOp::Fadd, VecShape::F64x2));
    assert!(!wasm_supports_vreduce(BinaryOp::Smin, VecShape::I32x4));
    assert!(!wasm_supports_vreduce(BinaryOp::Fmax, VecShape::F32x4));
}

#[cfg(all(test, feature = "backend"))]
#[test]
fn wasm_simd_ops_compile_and_reject_unsupported() {
    use forge_ir::builder::{FunctionBuilder, SsaState};
    use forge_ir::{Function, Linkage, Module, Signature};

    let options = forge::CompileOptions {
        triple: "wasm32-unknown-unknown".to_owned(),
        opt_level: forge::OptLevel::O0,
        verify: true,
        ..Default::default()
    };

    let mut m = Module::new();
    m.decls.ptr_32 = true;
    m.decls.wasm_simd = true;
    for shape in [VecShape::I8x16, VecShape::I16x8, VecShape::I32x4] {
        for (add, signed) in [(false, false), (false, true), (true, false), (true, true)] {
            let name = format!("sat_{}_{add}_{signed}", shape.name());
            let sig = Signature::new(&[Type::V128; 2], &[Type::V128]);
            let id = m.declare_func(&name, sig.clone(), Linkage::Export);
            let mut f = Function::new_with_ptr(name, sig, true);
            let mut ssa = SsaState::default();
            let mut bcx = FunctionBuilder::new(&mut f, &mut ssa);
            let entry = bcx.create_block();
            let [a, b] = [(); 2].map(|_| bcx.append_block_param(entry, Type::V128));
            bcx.switch_to_block(entry);
            bcx.seal_block(entry);
            let v = saturating_ops(&mut bcx, shape, add, signed, a, b);
            bcx.ret(&[v]);
            bcx.finalize();
            m.define_func(id, f);
        }
    }
    {
        let sig = Signature::new(&[Type::V128, Type::V128], &[Type::I32]);
        let id = m.declare_func("supported_ops", sig.clone(), Linkage::Export);
        let mut func = Function::new_with_ptr("supported_ops", sig, true);
        let mut ssa = SsaState::default();
        let mut bcx = FunctionBuilder::new(&mut func, &mut ssa);
        let entry = bcx.create_block();
        let a = bcx.append_block_param(entry, Type::V128);
        let b = bcx.append_block_param(entry, Type::V128);
        bcx.switch_to_block(entry);
        bcx.seal_block(entry);
        let mul = bcx.vbinary(BinaryOp::Imul, VecShape::I32x4, a, b);
        let fmin = bcx.vbinary(BinaryOp::Fmin, VecShape::F32x4, a, b);
        let fv = bcx.vunary(UnaryOp::SToF, VecShape::F32x4, mul);
        let fv = bcx.vbinary(BinaryOp::Fadd, VecShape::F32x4, fv, fmin);
        let iv = bcx.vunary(UnaryOp::FToSSat, VecShape::I32x4, fv);
        let ic = bcx.vicmp(IntCC::Slt, VecShape::I64x2, a, b);
        let fc = bcx.vfcmp(FloatCC::Lt, VecShape::F64x2, a, b);
        let sel = bcx.vselect(ic, iv, fc);
        let sum = bcx.vreduce(BinaryOp::Iadd, VecShape::I32x4, sel);
        bcx.ret(&[sum]);
        bcx.finalize();
        m.define_func(id, func);
    }
    assert!(!forge::compile_module(m, &options).unwrap().is_empty());

    let compile_one = |ret_ty: Type, build: &dyn Fn(&mut FunctionBuilder<'_>, Value, Value) -> Value| {
        let mut m = Module::new();
        m.decls.ptr_32 = true;
        m.decls.wasm_simd = true;
        let sig = Signature::new(&[Type::V128, Type::V128], &[ret_ty]);
        let id = m.declare_func("bad", sig.clone(), Linkage::Export);
        let mut f = Function::new_with_ptr("bad", sig, true);
        let mut ssa = SsaState::default();
        let mut bcx = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = bcx.create_block();
        let a = bcx.append_block_param(entry, Type::V128);
        let b = bcx.append_block_param(entry, Type::V128);
        bcx.switch_to_block(entry);
        bcx.seal_block(entry);
        let v = build(&mut bcx, a, b);
        bcx.ret(&[v]);
        bcx.finalize();
        m.define_func(id, f);
        forge::compile_module(m, &options)
    };

    assert!(!wasm_supports_vreduce(BinaryOp::Smin, VecShape::I32x4));
    assert!(compile_one(Type::I32, &|bcx, a, _| bcx.vreduce(BinaryOp::Smin, VecShape::I32x4, a)).unwrap_err().to_string().contains("unsupported"));

    assert!(!wasm_supports_vbinary(BinaryOp::Ishl, VecShape::I32x4));
    assert!(compile_one(Type::V128, &|bcx, a, b| bcx.vbinary(BinaryOp::Ishl, VecShape::I32x4, a, b)).unwrap_err().to_string().contains("unsupported"));

    assert!(!wasm_supports_vbinary(BinaryOp::Imul, VecShape::I8x16));
    assert!(compile_one(Type::V128, &|bcx, a, b| bcx.vbinary(BinaryOp::Imul, VecShape::I8x16, a, b)).unwrap_err().to_string().contains("unsupported"));

    assert!(!wasm_supports_vunary(UnaryOp::Round, VecShape::F32x4));
    assert!(compile_one(Type::V128, &|bcx, a, _| bcx.vunary(UnaryOp::Round, VecShape::F32x4, a)).unwrap_err().to_string().contains("unsupported"));

    assert!(!wasm_supports_vunary(UnaryOp::SToF, VecShape::F64x2));
    assert!(compile_one(Type::V128, &|bcx, a, _| bcx.vunary(UnaryOp::SToF, VecShape::F64x2, a)).unwrap_err().to_string().contains("unsupported"));

    assert!(!wasm_supports_vunary(UnaryOp::FToSSat, VecShape::I64x2));
    assert!(compile_one(Type::V128, &|bcx, a, _| bcx.vunary(UnaryOp::FToSSat, VecShape::I64x2, a)).unwrap_err().to_string().contains("unsupported"));

    assert!(!wasm_supports_vicmp(IntCC::Ult, VecShape::I64x2));
    assert!(compile_one(Type::V128, &|bcx, a, b| bcx.vicmp(IntCC::Ult, VecShape::I64x2, a, b)).unwrap_err().to_string().contains("unsupported"));
}

/// Wide operations are legal inside an AVX2 function or when the
/// compilation explicitly targets AVX2. The default executable stays portable.
fn win_avx2(fx: &FunctionCx<'_, '_, '_>) -> bool {
    let sess = fx.tcx.sess;
    if !crate::is_win64(&sess.target) { return false }
    if fx.tcx.asm_target_features(fx.instance.def_id()).iter().any(|f| f.as_str() == "avx2") { return true }
    let mut enabled = false;
    #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
    if sess.opts.cg.target_cpu.as_deref() == Some("native") {
        enabled = std::is_x86_feature_detected!("avx2");
    }
    for flag in sess.opts.cg.target_feature.split(',') {
        match flag {
            "+avx2" => enabled = true,
            "-avx2" | "-avx" => enabled = false,
            _ => {}
        }
    }
    enabled
}

fn avx2_binary<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, op: &str, a: CValue<'tcx>, b: CValue<'tcx>, ret: CPlace<'tcx>) {
    let (a, b) = (load_chunks(fx, a, 2), load_chunks(fx, b, 2));
    let values = fx.lib_call(op, &[Type::V128; 4], &[Type::V128; 2], &[a[0], a[1], b[0], b[1]]);
    store_chunks(fx, ret, &values);
}

/// Lane-wise operations on vectors of several 16-byte chunks: one `v128` operation
/// per 16-byte chunk instead of scalar code per lane (a compare of 32 bytes
/// is two `pcmpeqb`, not 32 compares and stores). Every chunk of the
/// operands is loaded before the result is stored. Returns false (having
/// emitted nothing) for anything else.
fn try_wide_vector_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    n: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let ret_ty = ret.layout().ty;
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    match n {
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            let (Some((vt, k)), Some((rt, rk))) = (wide_ty(fx, arg_ty(fx, 0)), wide_ty(fx, ret_ty)) else { return false };
            if rk != k || rt.count != vt.count || rt.shape.lane_bits() != vt.shape.lane_bits() || rt.shape.is_float() {
                return false;
            }
            if vt.shape.is_float() {
                let cc = match n {
                    "simd_eq" => FloatCC::Eq,
                    "simd_ne" => FloatCC::Ne,
                    "simd_lt" => FloatCC::Lt,
                    "simd_le" => FloatCC::Le,
                    "simd_gt" => FloatCC::Gt,
                    _ => FloatCC::Ge,
                };
                if is_wasm32(fx) && !wasm_supports_vfcmp(cc, vt.shape) {
                    return false;
                }
                let (x, y) = (op(fx, 0), op(fx, 1));
                let (a, b) = (load_chunks(fx, x, k), load_chunks(fx, y, k));
                let m: Vec<Value> = (0..k as usize).map(|h| fx.bcx.vfcmp(cc, vt.shape, a[h], b[h])).collect();
                store_chunks(fx, ret, &m);
            } else {
                let cc = match (n, vt.signed) {
                    ("simd_eq", _) => IntCC::Eq,
                    ("simd_ne", _) => IntCC::Ne,
                    ("simd_lt", true) => IntCC::Slt,
                    ("simd_lt", false) => IntCC::Ult,
                    ("simd_le", true) => IntCC::Sle,
                    ("simd_le", false) => IntCC::Ule,
                    ("simd_gt", true) => IntCC::Sgt,
                    ("simd_gt", false) => IntCC::Ugt,
                    (_, true) => IntCC::Sge,
                    (_, false) => IntCC::Uge,
                };
                if is_wasm32(fx) && !wasm_supports_vicmp(cc, vt.shape) {
                    return false;
                }
                let (x, y) = (op(fx, 0), op(fx, 1));
                if n == "simd_eq" && k == 2 && win_avx2(fx) {
                    let name = format!("__forge_x86_avx2_eq{}", vt.shape.lane_bits());
                    avx2_binary(fx, &name, x, y, ret);
                    return true;
                }
                let (a, b) = (load_chunks(fx, x, k), load_chunks(fx, y, k));
                let m: Vec<Value> = (0..k as usize).map(|h| fx.bcx.vicmp(cc, vt.shape, a[h], b[h])).collect();
                store_chunks(fx, ret, &m);
            }
        }
        "simd_add" | "simd_sub" | "simd_and" | "simd_or" | "simd_xor" | "simd_shl" | "simd_shr" => {
            let Some((vt, k)) = wide_ty(fx, arg_ty(fx, 0)) else { return false };
            if wide_ty(fx, arg_ty(fx, 1)) != Some((vt, k)) || wide_ty(fx, ret_ty) != Some((vt, k)) {
                return false;
            }
            let bop = match (n, vt.shape.is_float()) {
                ("simd_add", true) => BinaryOp::Fadd,
                ("simd_sub", true) => BinaryOp::Fsub,
                ("simd_add", false) => BinaryOp::Iadd,
                ("simd_sub", false) => BinaryOp::Isub,
                ("simd_and", false) => BinaryOp::Band,
                ("simd_or", false) => BinaryOp::Bor,
                ("simd_xor", false) => BinaryOp::Bxor,
                ("simd_shl", false) => BinaryOp::Ishl,
                ("simd_shr", false) if vt.signed => BinaryOp::Sshr,
                ("simd_shr", false) => BinaryOp::Ushr,
                _ => return false,
            };
            if is_wasm32(fx) && !wasm_supports_vbinary(bop, vt.shape) {
                return false;
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            if k == 2 && !vt.shape.is_float() && win_avx2(fx) {
                let code = match n {
                    "simd_and" => Some("and".to_owned()), "simd_or" => Some("or".to_owned()),
                    "simd_xor" => Some("xor".to_owned()),
                    "simd_add" | "simd_sub" => Some(format!("{}{}", &n[5..], vt.shape.lane_bits())),
                    _ => None,
                };
                if let Some(code) = code {
                    avx2_binary(fx, &format!("__forge_x86_avx2_{code}"), x, y, ret);
                    return true;
                }
            }
            let (a, b) = (load_chunks(fx, x, k), load_chunks(fx, y, k));
            let v: Vec<Value> = (0..k as usize).map(|h| fx.bcx.vbinary(bop, vt.shape, a[h], b[h])).collect();
            store_chunks(fx, ret, &v);
        }
        "simd_saturating_add" | "simd_saturating_sub" => {
            let Some((vt, k)) = wide_ty(fx, arg_ty(fx, 0)) else { return false };
            let Some(sat) = saturating(fx, n, vt) else { return false };
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_chunks(fx, x, k), load_chunks(fx, y, k));
            let v: Vec<Value> = a.into_iter().zip(b).map(|(a, b)| sat(fx, a, b)).collect();
            store_chunks(fx, ret, &v);
        }
        "simd_fma" => {
            let Some((vt, k)) = wide_ty(fx, arg_ty(fx, 0)) else { return false };
            if !vt.shape.is_float() || !is_aarch64(fx) {
                return false;
            }
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (a, b, c) = (load_chunks(fx, x, k), load_chunks(fx, y, k), load_chunks(fx, z, k));
            let v: Vec<Value> = (0..k as usize).map(|h| fused_multiply_add(fx, vt.shape, a[h], b[h], c[h])).collect();
            store_chunks(fx, ret, &v);
        }
        "simd_shuffle" => {
            // Each 16-byte chunk of the result picks its bytes from at most
            // two 16-byte chunks of the operands: one two-input byte shuffle
            // (`_mm256_alignr_epi8`, `_mm256_permute2x128_si256`, wide
            // portable-SIMD swizzles).
            let chunks = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>| {
                wide_ty(fx, ty).or_else(|| vec_ty(fx, ty).filter(|v| v.bytes == 16).map(|v| (v, 1)))
            };
            let (Some((vt, k)), Some((rt, rk))) = (chunks(fx, arg_ty(fx, 0)), chunks(fx, ret_ty)) else { return false };
            if (k < 2 && rk < 2) || rt.shape != vt.shape || chunks(fx, arg_ty(fx, 1)) != Some((vt, k)) {
                return false;
            }
            let lb = (vt.shape.lane_bits() / 8) as u64;
            let total = rt.count * rk;
            let Some(bytes) = const_operand_bytes(fx, &args[2].node, total * 4) else {
                return false;
            };
            let mut plan: Vec<([usize; 2], [u8; 16])> = Vec::with_capacity(rk as usize);
            for h in 0..rk {
                let mut srcs: smallvec::SmallVec<[usize; 2]> = smallvec::SmallVec::new();
                let mut idx = [0u8; 16];
                for i in 0..rt.count {
                    let lane = (h * rt.count + i) as usize;
                    let Ok(kk) = read_target_uint(fx.tcx.data_layout.endian, &bytes[lane * 4..lane * 4 + 4]) else {
                        return false;
                    };
                    let kk = kk as u64;
                    if kk >= 2 * vt.count * k {
                        return false;
                    }
                    let (c, o) = ((kk * lb / 16) as usize, kk * lb % 16);
                    let sidx = match srcs.iter().position(|&x| x == c) {
                        Some(p) => p,
                        None if srcs.len() < 2 => {
                            srcs.push(c);
                            srcs.len() - 1
                        }
                        None => return false,
                    };
                    for b in 0..lb {
                        idx[(i * lb + b) as usize] = (sidx as u64 * 16 + o + b) as u8;
                    }
                }
                let first = srcs[0];
                plan.push(([first, srcs.get(1).copied().unwrap_or(first)], idx));
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_chunks(fx, x, k), load_chunks(fx, y, k));
            let all: Vec<Value> = a.into_iter().chain(b).collect();
            let v: Vec<Value> = plan.iter().map(|&([p, q], idx)| fx.bcx.shuffle(all[p], all[q], idx)).collect();
            store_chunks(fx, ret, &v);
        }
        "simd_splat" => {
            let Some((rt, k)) = wide_ty(fx, ret_ty) else { return false };
            let x = op(fx, 0);
            let e = x.load_scalar(fx);
            let v = fx.bcx.splat(rt.shape, e);
            store_chunks(fx, ret, &vec![v; k as usize]);
        }
        "simd_bitmask" => {
            // The chunks' masks, each above the one before.
            let Some((vt, k)) = wide_ty(fx, arg_ty(fx, 0)) else { return false };
            let BackendRepr::Scalar(s) = ret.layout().backend_repr else { return false };
            let rty = fx.scalar_ty(s);
            if !rty.is_int() || (rty.bits() as u64) < vt.count * k {
                return false;
            }
            let x = op(fx, 0);
            if vt.shape == VecShape::I8x16 && k == 2 && win_avx2(fx) {
                let halves = load_chunks(fx, x, 2);
                let mask = fx.lib_call("__forge_x86_avx2_mask8", &[Type::V128; 2], &[Type::I32], &halves)[0];
                let m = fx.bcx.int_cast(mask, rty, false);
                ret.write_cvalue(fx, CValue::by_val(m, ret.layout()));
                return true;
            }
            let v = load_chunks(fx, x, k);
            let mut acc = None;
            for h in 0..k {
                let m = fx.bcx.vbitmask(vt.shape, v[h as usize]);
                let mut m = fx.bcx.int_cast(m, rty, false);
                if h > 0 {
                    let sh = fx.bcx.iconst(rty, (h * vt.count) as i64);
                    m = fx.bcx.ishl(m, sh);
                }
                acc = Some(match acc {
                    None => m,
                    Some(a) => fx.bcx.bor(a, m),
                });
            }
            ret.write_cvalue(fx, CValue::by_val(acc.unwrap(), ret.layout()));
        }
        _ => return false,
    }
    true
}

/// Lowers `name` with vector instructions when the types allow it. Returns
/// false (having emitted nothing) to fall back to lane-by-lane emulation.
fn try_vector_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    n: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    if !vector_simd_enabled() || !wasm_simd_enabled(fx) {
        return false;
    }
    if args.is_empty() {
        return false;
    }
    if wide_vector_simd_enabled() && try_wide_vector_intrinsic(fx, n, args, ret) {
        return true;
    }
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let ret_ty = ret.layout().ty;
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let const_lane = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize, count: u64| -> Option<u8> {
        let c = args[i].node.constant()?;
        let cv = fx.monomorphize(c.const_);
        let v = cv.try_eval_scalar_int(fx.tcx, fx.typing_env())?;
        let idx = v.to_bits(v.size()) as u64;
        (idx < count).then_some(idx as u8)
    };
    match n {
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            let (Some(vt), Some(rt)) = (vec_ty(fx, arg_ty(fx, 0)), vec_ty(fx, ret_ty)) else { return false };
            if rt.count != vt.count || rt.shape.lane_bits() != vt.shape.lane_bits() || rt.shape.is_float() {
                return false;
            }
            let m = if vt.shape.is_float() {
                let cc = match n {
                    "simd_eq" => FloatCC::Eq,
                    "simd_ne" => FloatCC::Ne,
                    "simd_lt" => FloatCC::Lt,
                    "simd_le" => FloatCC::Le,
                    "simd_gt" => FloatCC::Gt,
                    _ => FloatCC::Ge,
                };
                if is_wasm32(fx) && !wasm_supports_vfcmp(cc, vt.shape) {
                    return false;
                }
                let (x, y) = (op(fx, 0), op(fx, 1));
                let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
                fx.bcx.vfcmp(cc, vt.shape, a, b)
            } else {
                let cc = match (n, vt.signed) {
                    ("simd_eq", _) => IntCC::Eq,
                    ("simd_ne", _) => IntCC::Ne,
                    ("simd_lt", true) => IntCC::Slt,
                    ("simd_lt", false) => IntCC::Ult,
                    ("simd_le", true) => IntCC::Sle,
                    ("simd_le", false) => IntCC::Ule,
                    ("simd_gt", true) => IntCC::Sgt,
                    ("simd_gt", false) => IntCC::Ugt,
                    (_, true) => IntCC::Sge,
                    (_, false) => IntCC::Uge,
                };
                if is_wasm32(fx) && !wasm_supports_vicmp(cc, vt.shape) {
                    return false;
                }
                let (x, y) = (op(fx, 0), op(fx, 1));
                let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
                fx.bcx.vicmp(cc, vt.shape, a, b)
            };
            store_v(fx, ret, m, rt);
        }
        "simd_bitmask" => {
            // A full 16-byte vector and an integer result: one `vbitmask`
            // (`pmovmskb`, `movmskps`, `movmskpd` on x86-64).
            let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
            let BackendRepr::Scalar(s) = ret.layout().backend_repr else { return false };
            let rty = fx.scalar_ty(s);
            if vt.bytes != 16 || !rty.is_int() {
                return false;
            }
            let x = op(fx, 0);
            let v = load_v(fx, x, vt);
            let m = fx.bcx.vbitmask(vt.shape, v);
            let m = fx.bcx.int_cast(m, rty, false);
            ret.write_cvalue(fx, CValue::by_val(m, ret.layout()));
        }
        "simd_saturating_add" | "simd_saturating_sub" => {
            let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
            let Some(sat) = saturating(fx, n, vt) else { return false };
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let v = sat(fx, a, b);
            store_v(fx, ret, v, vt);
        }
        "simd_fma" if is_aarch64(fx) => {
            let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
            if !vt.shape.is_float() {
                return false;
            }
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (a, b, c) = (load_v(fx, x, vt), load_v(fx, y, vt), load_v(fx, z, vt));
            let v = fused_multiply_add(fx, vt.shape, a, b, c);
            store_v(fx, ret, v, vt);
        }
        "simd_relaxed_fma" => {
            // Fusing is optional for the relaxed form; mul + add is a valid result.
            let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
            if !vt.shape.is_float() {
                return false;
            }
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (a, b, c) = (load_v(fx, x, vt), load_v(fx, y, vt), load_v(fx, z, vt));
            let m = fx.bcx.vbinary(BinaryOp::Fmul, vt.shape, a, b);
            let v = fx.bcx.vbinary(BinaryOp::Fadd, vt.shape, m, c);
            store_v(fx, ret, v, vt);
        }
        "simd_add" | "simd_sub" | "simd_mul" | "simd_div" | "simd_shl" | "simd_shr" | "simd_and" | "simd_or"
        | "simd_xor" | "simd_fmin" | "simd_fmax" | "simd_minimum_number_nsz" | "simd_maximum_number_nsz" => {
            let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
            let bop = if vt.shape.is_float() {
                match n {
                    "simd_add" => BinaryOp::Fadd,
                    "simd_sub" => BinaryOp::Fsub,
                    "simd_mul" => BinaryOp::Fmul,
                    "simd_div" => BinaryOp::Fdiv,
                    "simd_fmin" | "simd_minimum_number_nsz" => BinaryOp::Fmin,
                    "simd_fmax" | "simd_maximum_number_nsz" => BinaryOp::Fmax,
                    _ => return false,
                }
            } else {
                match (n, vt.signed) {
                    ("simd_add", _) => BinaryOp::Iadd,
                    ("simd_sub", _) => BinaryOp::Isub,
                    ("simd_mul", _) => BinaryOp::Imul,
                    ("simd_shl", _) => BinaryOp::Ishl,
                    ("simd_shr", true) => BinaryOp::Sshr,
                    ("simd_shr", false) => BinaryOp::Ushr,
                    ("simd_and", _) => BinaryOp::Band,
                    ("simd_or", _) => BinaryOp::Bor,
                    ("simd_xor", _) => BinaryOp::Bxor,
                    _ => return false,
                }
            };
            if is_wasm32(fx) && !wasm_supports_vbinary(bop, vt.shape) {
                return false;
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let v = fx.bcx.vbinary(bop, vt.shape, a, b);
            store_v(fx, ret, v, vt);
        }
        "simd_neg" | "simd_fabs" | "simd_fsqrt" | "simd_ceil" | "simd_floor" | "simd_round" | "simd_trunc"
        | "simd_round_ties_even" | "simd_ctpop" => {
            let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
            let uop = match (n, vt.shape.is_float()) {
                ("simd_neg", true) => UnaryOp::Fneg,
                ("simd_neg", false) => UnaryOp::Ineg,
                ("simd_fabs", true) => UnaryOp::Fabs,
                ("simd_fsqrt", true) => UnaryOp::Sqrt,
                ("simd_ceil", true) => UnaryOp::Ceil,
                ("simd_floor", true) => UnaryOp::Floor,
                ("simd_round", true) => UnaryOp::Round,
                ("simd_trunc", true) => UnaryOp::FTrunc,
                ("simd_round_ties_even", true) => UnaryOp::Nearest,
                ("simd_ctpop", false) if vt.shape == VecShape::I8x16 => UnaryOp::Popcnt,
                _ => return false,
            };
            if is_wasm32(fx) && !wasm_supports_vunary(uop, vt.shape) {
                return false;
            }
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let v = fx.bcx.vunary(uop, vt.shape, a);
            store_v(fx, ret, v, vt);
        }
        "simd_cast" | "simd_as" => {
            let (Some(vt), Some(rt)) = (vec_ty(fx, arg_ty(fx, 0)), vec_ty(fx, ret_ty)) else { return false };
            if rt.count == vt.count
                && !vt.shape.is_float()
                && !rt.shape.is_float()
                && vt.bytes == 16
                && rt.bytes == 8
                && rt.shape.lane_bits() * 2 == vt.shape.lane_bits()
            {
                // Integer truncation to half-width lanes (`xtn`): keep the low
                // half of every lane. `uzp1(a, a)` byte pattern.
                let (lb, sb) = ((rt.shape.lane_bits() / 8) as u8, (vt.shape.lane_bits() / 8) as u8);
                let mut idx = [0u8; 16];
                for i in 0..16u8 {
                    let (lane, byte) = (i / lb, i % lb);
                    idx[i as usize] = (lane * sb + byte) % 16 + if i >= 8 { 16 } else { 0 };
                }
                let x = op(fx, 0);
                let a = load_v(fx, x, vt);
                let v = fx.bcx.shuffle(a, a, idx);
                store_v(fx, ret, v, rt);
                return true;
            }
            if rt.count == vt.count
                && !vt.shape.is_float()
                && !rt.shape.is_float()
                && vt.bytes == 8
                && rt.bytes == 16
                && rt.shape.lane_bits() == 2 * vt.shape.lane_bits()
            {
                // Integer widening to double-width lanes (`uxtl` / `sxtl`):
                // interleave the lanes with zeros, or with themselves and
                // shift the copy out arithmetically.
                if vt.signed && is_wasm32(fx) && !wasm_supports_vbinary(BinaryOp::Sshr, rt.shape) {
                    return false;
                }
                let lb = (vt.shape.lane_bits() / 8) as u8;
                let mut idx = [0u8; 16];
                for i in 0..16u8 {
                    let (lane, byte) = (i / (2 * lb), i % (2 * lb));
                    idx[i as usize] = if byte < lb { lane * lb + byte } else { 16 + lane * lb + byte - lb };
                }
                let x = op(fx, 0);
                let a = load_v(fx, x, vt);
                let v = if vt.signed {
                    let d = fx.bcx.shuffle(a, a, idx);
                    let k = fx.bcx.iconst(rt.shape.lane_ty(), vt.shape.lane_bits() as i64);
                    let k = fx.bcx.splat(rt.shape, k);
                    fx.bcx.vbinary(BinaryOp::Sshr, rt.shape, d, k)
                } else {
                    let z = fx.bcx.vconst(0);
                    fx.bcx.shuffle(a, z, idx)
                };
                store_v(fx, ret, v, rt);
                return true;
            }
            if rt.count != vt.count || rt.shape.lane_bits() != vt.shape.lane_bits() {
                return false;
            }
            let conv = match (vt.shape.is_float(), rt.shape.is_float()) {
                (false, false) | (true, true) => None,
                (false, true) => Some(if vt.signed { UnaryOp::SToF } else { UnaryOp::UToF }),
                (true, false) => {
                    if !matches!(rt.shape, VecShape::I32x4 | VecShape::I64x2) {
                        return false;
                    }
                    // `simd_cast` is UB out of range; the saturating `as` semantics are a refinement.
                    Some(if rt.signed { UnaryOp::FToSSat } else { UnaryOp::FToUSat })
                }
            };
            if let Some(u) = conv
                && is_wasm32(fx)
                && !wasm_supports_vunary(u, rt.shape)
            {
                return false;
            }
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let v = match conv {
                Some(u) => fx.bcx.vunary(u, rt.shape, a),
                None => a,
            };
            store_v(fx, ret, v, rt);
        }
        "simd_extract" => {
            let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
            let Some(lane) = const_lane(fx, 1, vt.count) else { return false };
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let v = fx.bcx.extract_lane(vt.shape, a, lane);
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        }
        "simd_insert" => {
            let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
            let Some(lane) = const_lane(fx, 1, vt.count) else { return false };
            let (x, e) = (op(fx, 0), op(fx, 2));
            let a = load_v(fx, x, vt);
            let e = e.load_scalar(fx);
            let v = fx.bcx.insert_lane(vt.shape, a, lane, e);
            store_v(fx, ret, v, vt);
        }
        "simd_splat" => {
            let Some(rt) = vec_ty(fx, ret_ty) else { return false };
            let x = op(fx, 0);
            let e = x.load_scalar(fx);
            let v = fx.bcx.splat(rt.shape, e);
            store_v(fx, ret, v, rt);
        }
        "simd_select" => {
            let (Some(mt), Some(vt)) = (vec_ty(fx, arg_ty(fx, 0)), vec_ty(fx, arg_ty(fx, 1))) else { return false };
            if mt.count != vt.count || mt.shape.lane_bits() != vt.shape.lane_bits() {
                return false;
            }
            // Mask lanes are all ones or all zeros (UB otherwise), so a bitwise select is exact.
            let (m, x, y) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (m, a, b) = (load_v(fx, m, mt), load_v(fx, x, vt), load_v(fx, y, vt));
            let v = fx.bcx.vselect(m, a, b);
            store_v(fx, ret, v, vt);
        }
        "simd_shuffle" => {
            let (Some(vt), Some(rt)) = (vec_ty(fx, arg_ty(fx, 0)), vec_ty(fx, ret_ty)) else { return false };
            if rt.shape != vt.shape {
                return false;
            }
            let Some(bytes) = const_operand_bytes(fx, &args[2].node, rt.count * 4) else {
                return false;
            };
            let lb = (vt.shape.lane_bits() / 8) as u64;
            let mut idx = [0u8; 16];
            for i in 0..rt.count {
                let k = read_target_uint(fx.tcx.data_layout.endian, &bytes[i as usize * 4..i as usize * 4 + 4]).unwrap()
                    as u64;
                let base = if k < vt.count { k * lb } else { 16 + (k - vt.count) * lb };
                for b in 0..lb {
                    idx[(i * lb + b) as usize] = (base + b) as u8;
                }
            }
            // An 8-byte result only uses the low half; repeat it in the high half.
            if rt.bytes == 8 {
                let (lo, hi) = idx.split_at_mut(8);
                hi.copy_from_slice(lo);
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let v = fx.bcx.shuffle(a, b, idx);
            store_v(fx, ret, v, rt);
        }
        "simd_reduce_add_unordered" | "simd_reduce_add_ordered" | "simd_reduce_min" | "simd_reduce_max"
        | "simd_reduce_any" | "simd_reduce_all" => {
            let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
            // The high half of an 8-byte vector is a copy of the low half:
            // neutral for min/max/any/all, not for add.
            let float = vt.shape.is_float();
            let (rop, shape) = match n {
                "simd_reduce_add_unordered" if vt.bytes == 16 => {
                    (if float { BinaryOp::Fadd } else { BinaryOp::Iadd }, vt.shape)
                }
                "simd_reduce_add_ordered" if vt.bytes == 16 && !float => (BinaryOp::Iadd, vt.shape),
                "simd_reduce_min" => (
                    if float {
                        BinaryOp::Fmin
                    } else if vt.signed {
                        BinaryOp::Smin
                    } else {
                        BinaryOp::Umin
                    },
                    vt.shape,
                ),
                "simd_reduce_max" => (
                    if float {
                        BinaryOp::Fmax
                    } else if vt.signed {
                        BinaryOp::Smax
                    } else {
                        BinaryOp::Umax
                    },
                    vt.shape,
                ),
                "simd_reduce_any" if !float => (BinaryOp::Umax, vt.shape),
                "simd_reduce_all" if !float => (BinaryOp::Umin, vt.shape),
                _ => return false,
            };
            if is_wasm32(fx) && !wasm_supports_vreduce(rop, shape) {
                return false;
            }
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let mut r = fx.bcx.vreduce(rop, shape, a);
            if n == "simd_reduce_add_ordered" {
                let init = op(fx, 1).load_scalar(fx);
                r = fx.bcx.binary(BinaryOp::Iadd, init, r);
            }
            if n == "simd_reduce_any" || n == "simd_reduce_all" {
                let z = fx.bcx.iconst(shape.lane_ty(), 0);
                r = fx.bcx.icmp(IntCC::Ne, r, z);
            }
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        _ => return false,
    }
    true
}

/// Validates SIMD intrinsic monomorphization types before lowering, emitting
/// `E0511` diagnostics rather than panicking on invalid types or indices.
fn validate_simd_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: Symbol,
    generic_args: crate::intrinsics::GenericArgs<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret_ty: Ty<'tcx>,
    span: Span,
) -> bool {
    #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_102)))]
    use rustc_middle::ty::consts::ConstExt;
    use crate::intrinsics::emit_invalid_monomorphization as err;
    let n = name.as_str();
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let is_int = |t: Ty<'tcx>| matches!(t.kind(), ty::Int(_) | ty::Uint(_));
    let check_scalar_lane = |fx: &FunctionCx<'_, '_, 'tcx>, vec_ty: Ty<'tcx>, elem: Ty<'tcx>| {
        if matches!(fx.layout_of(elem).backend_repr, BackendRepr::Scalar(_)) {
            true
        } else {
            err(fx, span, name, format_args!("unsupported operation on `{vec_ty}` with element `{elem}`"));
            false
        }
    };
    let require_simd = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>, role: &str| -> Option<(u64, Ty<'tcx>)> {
        if !ty.is_simd() {
            err(fx, span, name, format_args!("expected SIMD {role} type, found non-SIMD `{ty}`"));
            return None;
        }
        let (len, elem) = ty.simd_size_and_type(fx.tcx);
        if !check_scalar_lane(fx, ty, elem) {
            return None;
        }
        Some((len, elem))
    };

    if n == "simd_select_bitmask" {
        let Some((len, _)) = require_simd(fx, arg_ty(fx, 1), "argument") else { return false };
        let expected_int_bits = len.max(8).next_power_of_two();
        let expected_bytes = len.div_ceil(8);
        let mask_ty = arg_ty(fx, 0);
        let ok = match mask_ty.kind() {
            ty::Int(i) => i.bit_width() == Some(expected_int_bits),
            ty::Uint(i) => i.bit_width() == Some(expected_int_bits),
            ty::Array(elem, alen) => {
                matches!(elem.kind(), ty::Uint(ty::UintTy::U8))
                    && alen.try_to_target_usize(fx.tcx) == Some(expected_bytes)
            }
            _ => false,
        };
        if !ok {
            err(
                fx,
                span,
                name,
                format_args!("invalid bitmask `{mask_ty}`, expected `u{expected_int_bits}` or `[u8; {expected_bytes}]`"),
            );
            return false;
        }
        return require_simd(fx, ret_ty, "return").is_some();
    }

    if n == "simd_splat" {
        let Some((_, out_elem)) = require_simd(fx, ret_ty, "return") else { return false };
        let in_ty = arg_ty(fx, 0);
        if in_ty != out_elem {
            err(
                fx,
                span,
                name,
                format_args!("expected element type `{out_elem}` of vector type `{ret_ty}`, found `{in_ty}`"),
            );
            return false;
        }
        return true;
    }

    if args.is_empty() {
        return true;
    }
    let in_ty = arg_ty(fx, 0);
    let Some((in_len, in_elem)) = require_simd(fx, in_ty, "input") else { return false };

    match n {
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            let Some((out_len, out_ty)) = require_simd(fx, ret_ty, "return") else { return false };
            if in_len != out_len {
                err(
                    fx,
                    span,
                    name,
                    format_args!(
                        "expected return type with length {in_len} (same as input type `{in_ty}`), found `{ret_ty}` with length {out_len}"
                    ),
                );
                return false;
            }
            if !is_int(out_ty) {
                err(
                    fx,
                    span,
                    name,
                    format_args!("expected return type with integer elements, found `{ret_ty}` with non-integer `{out_ty}`"),
                );
                return false;
            }
        }
        "simd_shuffle" => {
            let idx_ty = arg_ty(fx, 2);
            let idx_len = if idx_ty.is_simd() && matches!(idx_ty.simd_size_and_type(fx.tcx).1.kind(), ty::Uint(ty::UintTy::U32)) {
                idx_ty.simd_size_and_type(fx.tcx).0
            } else {
                err(fx, span, name, format_args!("simd_shuffle index must be a SIMD vector of `u32`, got `{idx_ty}`"));
                return false;
            };
            let Some((out_len, out_ty)) = require_simd(fx, ret_ty, "return") else { return false };
            if out_len != idx_len {
                err(
                    fx,
                    span,
                    name,
                    format_args!("expected return type of length {idx_len}, found `{ret_ty}` with length {out_len}"),
                );
                return false;
            }
            if in_elem != out_ty {
                err(
                    fx,
                    span,
                    name,
                    format_args!(
                        "expected return element type `{in_elem}` (element of input `{in_ty}`), found `{ret_ty}` with element type `{out_ty}`"
                    ),
                );
                return false;
            }
            let Some(bytes) = const_operand_bytes(fx, &args[2].node, idx_len * 4) else {
                fx.tcx.dcx().span_err(span, "could not evaluate shuffle_indices at compile time");
                return false;
            };
            let total_len = u128::from(in_len) * 2;
            for i in 0..idx_len {
                let Some(idx) = read_target_uint(fx.tcx.data_layout.endian, &bytes[i as usize * 4..i as usize * 4 + 4]).ok() else {
                    return false;
                };
                if idx >= total_len {
                    err(fx, span, name, format_args!("SIMD index #{i} is out of bounds (limit {total_len})"));
                    return false;
                }
            }
        }
        "simd_shuffle_const_generic" => {
            let Some(indices) = shuffle_const_generic_indices(generic_args) else {
                fx.tcx.dcx().span_err(span, "could not evaluate shuffle_indices at compile time");
                return false;
            };
            let idx_len = indices.len() as u64;
            let Some((out_len, out_ty)) = require_simd(fx, ret_ty, "return") else { return false };
            if out_len != idx_len {
                err(
                    fx,
                    span,
                    name,
                    format_args!("expected return type of length {idx_len}, found `{ret_ty}` with length {out_len}"),
                );
                return false;
            }
            if in_elem != out_ty {
                err(
                    fx,
                    span,
                    name,
                    format_args!(
                        "expected return element type `{in_elem}` (element of input `{in_ty}`), found `{ret_ty}` with element type `{out_ty}`"
                    ),
                );
                return false;
            }
            let total_len = u128::from(in_len) * 2;
            let mut ok = true;
            for (i, &idx) in indices.iter().enumerate() {
                if u128::from(idx) >= total_len {
                    err(fx, span, name, format_args!("SIMD index #{i} is out of bounds (limit {total_len})"));
                    ok = false;
                }
            }
            return ok;
        }
        "simd_insert" | "simd_insert_dyn" => {
            let out_ty = arg_ty(fx, 2);
            if in_elem != out_ty {
                err(
                    fx,
                    span,
                    name,
                    format_args!("expected inserted type `{in_elem}` (element of input `{in_ty}`), found `{out_ty}`"),
                );
                return false;
            }
            if n == "simd_insert"
                && let Some(idx) = const_operand_u128(fx, &args[1].node)
                && idx >= u128::from(in_len)
            {
                err(fx, span, name, format_args!("SIMD index #1 is out of bounds (limit {in_len})"));
                return false;
            }
        }
        "simd_extract" | "simd_extract_dyn" => {
            if ret_ty != in_elem {
                err(
                    fx,
                    span,
                    name,
                    format_args!("expected return type `{in_elem}` (element of input `{in_ty}`), found `{ret_ty}`"),
                );
                return false;
            }
            if n == "simd_extract"
                && let Some(idx) = const_operand_u128(fx, &args[1].node)
                && idx >= u128::from(in_len)
            {
                err(fx, span, name, format_args!("SIMD index #1 is out of bounds (limit {in_len})"));
                return false;
            }
        }
        "simd_select" => {
            let Some((v_len, _)) = require_simd(fx, arg_ty(fx, 1), "argument") else { return false };
            if in_len != v_len {
                err(
                    fx,
                    span,
                    name,
                    format_args!("mismatched lengths: mask length `{in_len}` != other vector length `{v_len}`"),
                );
                return false;
            }
            if !is_int(in_elem) {
                err(fx, span, name, format_args!("expected mask element type to be an integer, found `{in_elem}`"));
                return false;
            }
            if require_simd(fx, ret_ty, "return").is_none() {
                return false;
            }
        }
        "simd_bitmask" => {
            if !is_int(in_elem) {
                err(fx, span, name, format_args!("expected mask element type to be an integer, found `{in_elem}`"));
                return false;
            }
            let expected_int_bits = in_len.max(8).next_power_of_two();
            let expected_bytes = in_len.div_ceil(8);
            let ok = match ret_ty.kind() {
                ty::Uint(i) => i.bit_width() == Some(expected_int_bits),
                ty::Array(elem, alen) => {
                    matches!(elem.kind(), ty::Uint(ty::UintTy::U8))
                        && alen.try_to_target_usize(fx.tcx) == Some(expected_bytes)
                }
                _ => false,
            };
            if !ok {
                err(
                    fx,
                    span,
                    name,
                    format_args!("cannot return `{ret_ty}`, expected `u{expected_int_bits}` or `[u8; {expected_bytes}]`"),
                );
                return false;
            }
        }
        "simd_cast" | "simd_as" => {
            let Some((out_len, _)) = require_simd(fx, ret_ty, "return") else { return false };
            if in_len != out_len {
                err(
                    fx,
                    span,
                    name,
                    format_args!(
                        "expected return type with length {in_len} (same as input type `{in_ty}`), found `{ret_ty}` with length {out_len}"
                    ),
                );
                return false;
            }
        }
        "simd_masked_load" => {
            let values_ty = arg_ty(fx, 2);
            let Some((values_len, _)) = require_simd(fx, values_ty, "third") else { return false };
            if require_simd(fx, ret_ty, "return").is_none() {
                return false;
            }
            if values_len != in_len {
                err(
                    fx,
                    span,
                    name,
                    format_args!(
                        "expected third argument with length {in_len} (same as input type `{in_ty}`), found `{values_ty}` with length {values_len}"
                    ),
                );
                return false;
            }
            if !is_int(in_elem) {
                err(fx, span, name, format_args!("expected mask element type to be an integer, found `{in_elem}`"));
                return false;
            }
        }
        "simd_masked_store" => {
            let values_ty = arg_ty(fx, 2);
            let Some((values_len, _)) = require_simd(fx, values_ty, "third") else { return false };
            if values_len != in_len {
                err(
                    fx,
                    span,
                    name,
                    format_args!(
                        "expected third argument with length {in_len} (same as input type `{in_ty}`), found `{values_ty}` with length {values_len}"
                    ),
                );
                return false;
            }
            if !is_int(in_elem) {
                err(fx, span, name, format_args!("expected mask element type to be an integer, found `{in_elem}`"));
                return false;
            }
        }
        _ if n.starts_with("simd_reduce_") => {}
        _ => {
            if !ret_ty.is_unit() && require_simd(fx, ret_ty, "return").is_none() {
                return false;
            }
        }
    }
    true
}

pub(crate) fn codegen_simd_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: Symbol,
    generic_args: crate::intrinsics::GenericArgs<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    if !validate_simd_intrinsic(fx, name, generic_args, args, ret.layout().ty, span) {
        return;
    }
    let n = name.as_str();
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 {
        // Half lanes use i16 storage only for bit-preserving shuffles and
        // explicit float conversions. Never feed their bits to integer math.
        let half_lanes = |t: Ty<'tcx>| t.is_simd() && matches!(t.simd_size_and_type(fx.tcx).1.kind(), ty::Float(ty::FloatTy::F16));
        let from = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
        let half_in = half_lanes(from);
        let half_out = half_lanes(ret.layout().ty);
        if half_in || half_out {
            if n == "simd_cast" || n == "simd_as" {
                let other = if half_in { ret.layout().ty } else { from };
                let (_, lane) = other.simd_size_and_type(fx.tcx);
                if !half_in || half_out
                    || !matches!(lane.kind(), ty::Float(ty::FloatTy::F32))
                {
                    fx.tcx.dcx().span_fatal(span, "half SIMD casts currently support x86-64 f16 to f32");
                }
                let x = codegen_operand(fx, &args[0].node);
                let input = CPlace::new_stack_slot(fx, x.layout());
                input.write_cvalue(fx, x);
                let src = input.to_ptr().get_addr(fx);
                let d = dest(fx, ret);
                let dst = d.ptr.get_addr(fx);
                crate::asm::x86_f16_convert(fx, half_in, from.simd_size_and_type(fx.tcx).0, 0, src, dst);
                finish_dest(fx, d);
                return;
            }
            if n != "simd_shuffle" {
                fx.tcx.dcx().span_fatal(span, format!("{n} on half SIMD lanes is not supported"));
            }
        }
    }
    if try_vector_intrinsic(fx, n, args, ret) {
        return;
    }
    log_emulated(fx, n, args);
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    match n {
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let signed = is_signed(l.layout.ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let c = if l.ty.is_float() {
                    let cc = match n {
                        "simd_eq" => FloatCC::Eq,
                        "simd_ne" => FloatCC::Ne,
                        "simd_lt" => FloatCC::Lt,
                        "simd_le" => FloatCC::Le,
                        "simd_gt" => FloatCC::Gt,
                        _ => FloatCC::Ge,
                    };
                    fx.bcx.fcmp(cc, a, b)
                } else {
                    let cc = match (n, signed) {
                        ("simd_eq", _) => IntCC::Eq,
                        ("simd_ne", _) => IntCC::Ne,
                        ("simd_lt", true) => IntCC::Slt,
                        ("simd_lt", false) => IntCC::Ult,
                        ("simd_le", true) => IntCC::Sle,
                        ("simd_le", false) => IntCC::Ule,
                        ("simd_gt", true) => IntCC::Sgt,
                        ("simd_gt", false) => IntCC::Ugt,
                        (_, true) => IntCC::Sge,
                        (_, false) => IntCC::Uge,
                    };
                    fx.bcx.icmp(cc, a, b)
                };
                let m = bool_to_mask(fx, c, rl.ty);
                write_lane(fx, d.ptr, &rl, i, m);
            }
            finish_dest(fx, d);
        }
        "simd_add" | "simd_sub" | "simd_mul" | "simd_div" | "simd_rem" | "simd_shl" | "simd_shr" | "simd_and"
        | "simd_or" | "simd_xor" | "simd_fmin" | "simd_fmax" | "simd_minimum_number_nsz" | "simd_maximum_number_nsz"
        | "simd_saturating_add" | "simd_saturating_sub" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let signed = is_signed(l.layout.ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let v = if n == "simd_saturating_add" || n == "simd_saturating_sub" {
                    let la = CValue::by_val(a, l.layout);
                    let lb = CValue::by_val(b, l.layout);
                    let bop = if n == "simd_saturating_add" { mir::BinOp::Add } else { mir::BinOp::Sub };
                    crate::num::codegen_saturating_int_binop(fx, bop, la, lb).load_scalar(fx)
                } else {
                    let bop = if l.ty.is_float() {
                        match n {
                            "simd_add" => BinaryOp::Fadd,
                            "simd_sub" => BinaryOp::Fsub,
                            "simd_mul" => BinaryOp::Fmul,
                            "simd_div" => BinaryOp::Fdiv,
                            "simd_fmin" | "simd_minimum_number_nsz" => BinaryOp::Fmin,
                            "simd_fmax" | "simd_maximum_number_nsz" => BinaryOp::Fmax,
                            _ => fx.tcx.dcx().span_fatal(span, format!("{n} on float lanes is not supported")),
                        }
                    } else {
                        match (n, signed) {
                            ("simd_add", _) => BinaryOp::Iadd,
                            ("simd_sub", _) => BinaryOp::Isub,
                            ("simd_mul", _) => BinaryOp::Imul,
                            ("simd_div", true) => BinaryOp::Sdiv,
                            ("simd_div", false) => BinaryOp::Udiv,
                            ("simd_rem", true) => BinaryOp::Srem,
                            ("simd_rem", false) => BinaryOp::Urem,
                            ("simd_shl", _) => BinaryOp::Ishl,
                            ("simd_shr", true) => BinaryOp::Sshr,
                            ("simd_shr", false) => BinaryOp::Ushr,
                            ("simd_and", _) => BinaryOp::Band,
                            ("simd_or", _) => BinaryOp::Bor,
                            ("simd_xor", _) => BinaryOp::Bxor,
                            _ => fx.tcx.dcx().span_fatal(span, format!("{n} on integer lanes is not supported")),
                        }
                    };
                    fx.bcx.binary(bop, a, b)
                };
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_neg" | "simd_fabs" | "simd_fsqrt" | "simd_ceil" | "simd_floor" | "simd_round" | "simd_trunc"
        | "simd_round_ties_even" | "simd_bswap" | "simd_bitreverse" | "simd_ctlz" | "simd_cttz" | "simd_ctpop" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let px = mem(fx, x);
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let uop = match n {
                    "simd_neg" => {
                        if l.ty.is_float() {
                            UnaryOp::Fneg
                        } else {
                            UnaryOp::Ineg
                        }
                    }
                    "simd_fabs" => UnaryOp::Fabs,
                    "simd_fsqrt" => UnaryOp::Sqrt,
                    "simd_ceil" => UnaryOp::Ceil,
                    "simd_floor" => UnaryOp::Floor,
                    "simd_round" => UnaryOp::Round,
                    "simd_trunc" => UnaryOp::FTrunc,
                    "simd_round_ties_even" => UnaryOp::Nearest,
                    "simd_bswap" => UnaryOp::Bswap,
                    "simd_bitreverse" => UnaryOp::Bitrev,
                    "simd_ctlz" => UnaryOp::Clz,
                    "simd_cttz" => UnaryOp::Ctz,
                    _ => UnaryOp::Popcnt,
                };
                let v = if uop == UnaryOp::Bswap && l.ty == Type::I8 { a } else { fx.bcx.unary(uop, l.ty, a) };
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_fma" | "simd_relaxed_fma" => {
            let (x, y, z) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let l = lanes(fx, x.layout().ty);
            let (px, py, pz) = (mem(fx, x), mem(fx, y), mem(fx, z));
            let d = dest(fx, ret);
            let name = if l.ty == Type::F32 { "fmaf" } else { "fma" };
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let c = read_lane(fx, pz, &l, i);
                let v = fx.lib_call(name, &[l.ty; 3], &[l.ty], &[a, b, c])[0];
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_fsin" | "simd_fcos" | "simd_fexp" | "simd_fexp2" | "simd_flog" | "simd_flog2" | "simd_flog10" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let base = &n["simd_f".len()..];
            let name = match l.ty {
                Type::F32 => format!("{base}f"),
                Type::F64 => base.to_string(),
                _ => fx.tcx.dcx().span_fatal(span, format!("{n} on {:?} lanes is not supported", l.ty)),
            };
            let px = mem(fx, x);
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let v = fx.lib_call(&name, &[l.ty], &[l.ty], &[a])[0];
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_cast" | "simd_as" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let (fs, ts) = (is_signed(l.layout.ty), is_signed(rl.layout.ty));
            let px = mem(fx, x);
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let v = crate::num::int_or_float_cast(fx, a, fs, rl.ty, ts);
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_extract" | "simd_extract_dyn" => {
            let (v, idx) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, v.layout().ty);
            let pv = mem(fx, v);
            let idx = idx.load_scalar(fx);
            let lane = if let Some(c) = const_int_operand(fx.bcx.func, idx) {
                read_lane(fx, pv, &l, c as u64 & 0xffff_ffff)
            } else {
                let i = fx.bcx.int_cast(idx, fx.ptr_ty(), false);
                let off = fx.bcx.imul_imm(i, l.layout.size.bytes() as i64);
                pv.offset_value(fx, off).load(fx, l.ty, MemFlags::default())
            };
            ret.write_cvalue(fx, CValue::by_val(lane, l.layout));
        }
        "simd_insert" | "simd_insert_dyn" => {
            let (v, idx, val) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let l = lanes(fx, v.layout().ty);
            let d = dest(fx, ret);
            d_copy(fx, &d, v);
            let idx = idx.load_scalar(fx);
            let x = val.load_scalar(fx);
            if let Some(c) = const_int_operand(fx.bcx.func, idx) {
                write_lane(fx, d.ptr, &l, c as u64 & 0xffff_ffff, x);
            } else {
                let i = fx.bcx.int_cast(idx, fx.ptr_ty(), false);
                let off = fx.bcx.imul_imm(i, l.layout.size.bytes() as i64);
                d.ptr.offset_value(fx, off).store(fx, x, MemFlags::default());
            }
            finish_dest(fx, d);
        }
        "simd_splat" => {
            let x = op(fx, 0);
            let rl = lanes(fx, ret.layout().ty);
            let v = x.load_scalar(fx);
            let d = dest(fx, ret);
            for i in 0..rl.count {
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_select" => {
            let (m, a, b) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let ml = lanes(fx, m.layout().ty);
            let l = lanes(fx, a.layout().ty);
            let (pm, pa, pb) = (mem(fx, m), mem(fx, a), mem(fx, b));
            let d = dest(fx, ret);
            for i in 0..l.count {
                let mv = read_lane(fx, pm, &ml, i);
                let mv = fx.bitcast_to(mv, ml.ty.as_int());
                let z = fx.bcx.iconst(ml.ty.as_int(), 0);
                let c = fx.bcx.icmp(IntCC::Ne, mv, z);
                let av = read_lane(fx, pa, &l, i);
                let bv = read_lane(fx, pb, &l, i);
                let v = fx.bcx.select(c, av, bv);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_select_bitmask" => {
            let (m, a, b) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let l = lanes(fx, a.layout().ty);
            let (pa, pb) = (mem(fx, a), mem(fx, b));
            let d = dest(fx, ret);
            if matches!(m.layout().backend_repr, BackendRepr::Scalar(_)) {
                let mv = m.load_scalar(fx);
                let mt = fx.bcx.ty(mv);
                let one = fx.bcx.iconst(mt, 1);
                for i in 0..l.count {
                    let sh = fx.bcx.iconst(mt, i as i64);
                    let bit = fx.bcx.ushr(mv, sh);
                    let bit = fx.bcx.band(bit, one);
                    let av = read_lane(fx, pa, &l, i);
                    let bv = read_lane(fx, pb, &l, i);
                    let v = fx.bcx.select(bit, av, bv);
                    write_lane(fx, d.ptr, &l, i, v);
                }
            } else {
                let pm = mem(fx, m);
                let one = fx.bcx.iconst(Type::I8, 1);
                let mut byte = fx.bcx.iconst(Type::I8, 0);
                for i in 0..l.count {
                    if i % 8 == 0 {
                        byte = pm.offset_i64(fx, (i / 8) as i64).load(fx, Type::I8, MemFlags::default());
                    }
                    let sh = fx.bcx.iconst(Type::I8, (i % 8) as i64);
                    let bit = fx.bcx.ushr(byte, sh);
                    let bit = fx.bcx.band(bit, one);
                    let av = read_lane(fx, pa, &l, i);
                    let bv = read_lane(fx, pb, &l, i);
                    let v = fx.bcx.select(bit, av, bv);
                    write_lane(fx, d.ptr, &l, i, v);
                }
            }
            finish_dest(fx, d);
        }
        "simd_bitmask" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let px = mem(fx, x);
            let it = l.ty.as_int();
            let sh = fx.bcx.iconst(it, (l.ty.bits() - 1) as i64);
            if let BackendRepr::Scalar(s) = ret.layout().backend_repr {
                let rty = fx.scalar_ty(s);
                let mut acc = fx.bcx.iconst(rty, 0);
                for i in 0..l.count {
                    let a = read_lane(fx, px, &l, i);
                    let a = fx.bitcast_to(a, it);
                    let msb = fx.bcx.ushr(a, sh);
                    let msb = fx.bcx.int_cast(msb, rty, false);
                    let pos = fx.bcx.iconst(rty, i as i64);
                    let msb = fx.bcx.ishl(msb, pos);
                    acc = fx.bcx.bor(acc, msb);
                }
                ret.write_cvalue(fx, CValue::by_val(acc, ret.layout()));
            } else {
                let d = dest(fx, ret);
                let nbytes = ret.layout().size.bytes();
                for byte_idx in 0..nbytes {
                    let mut acc = fx.bcx.iconst(Type::I8, 0);
                    for bit in 0..8u64 {
                        let lane = byte_idx * 8 + bit;
                        if lane >= l.count {
                            break;
                        }
                        let a = read_lane(fx, px, &l, lane);
                        let a = fx.bitcast_to(a, it);
                        let msb = fx.bcx.ushr(a, sh);
                        let msb = fx.bcx.int_cast(msb, Type::I8, false);
                        let msb = if bit == 0 {
                            msb
                        } else {
                            let pos = fx.bcx.iconst(Type::I8, bit as i64);
                            fx.bcx.ishl(msb, pos)
                        };
                        acc = fx.bcx.bor(acc, msb);
                    }
                    d.ptr.offset_i64(fx, byte_idx as i64).store(fx, acc, MemFlags::default());
                }
                finish_dest(fx, d);
            }
        }
        _ if n.starts_with("simd_reduce_") => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let signed = is_signed(l.layout.ty);
            let px = mem(fx, x);
            let kind = n.trim_start_matches("simd_reduce_");
            let mut acc = read_lane(fx, px, &l, 0);
            let (start, has_init) = match kind {
                "add_ordered" | "mul_ordered" => (0, true),
                _ => (1, false),
            };
            if has_init {
                acc = op(fx, 1).load_scalar(fx);
            }
            for i in start..l.count {
                let a = read_lane(fx, px, &l, i);
                acc = match kind {
                    "add_ordered" | "add_unordered" => {
                        fx.bcx.binary(if l.ty.is_float() { BinaryOp::Fadd } else { BinaryOp::Iadd }, acc, a)
                    }
                    "mul_ordered" | "mul_unordered" => {
                        fx.bcx.binary(if l.ty.is_float() { BinaryOp::Fmul } else { BinaryOp::Imul }, acc, a)
                    }
                    "and" | "all" => fx.bcx.band(acc, a),
                    "or" | "any" => fx.bcx.bor(acc, a),
                    "xor" => fx.bcx.bxor(acc, a),
                    "max" => fx.bcx.binary(
                        if l.ty.is_float() {
                            BinaryOp::Fmax
                        } else if signed {
                            BinaryOp::Smax
                        } else {
                            BinaryOp::Umax
                        },
                        acc,
                        a,
                    ),
                    "min" => fx.bcx.binary(
                        if l.ty.is_float() {
                            BinaryOp::Fmin
                        } else if signed {
                            BinaryOp::Smin
                        } else {
                            BinaryOp::Umin
                        },
                        acc,
                        a,
                    ),
                    _ => fx.tcx.dcx().span_fatal(span, format!("{n} is not supported")),
                };
            }
            if kind == "all" || kind == "any" {
                let z = fx.bcx.iconst(l.ty, 0);
                let c = fx.bcx.icmp(IntCC::Ne, acc, z);
                ret.write_cvalue(fx, CValue::by_val(c, ret.layout()));
            } else {
                ret.write_cvalue(fx, CValue::by_val(acc, l.layout));
            }
        }
        "simd_shuffle" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let Some(bytes) = const_operand_bytes(fx, &args[2].node, rl.count * 4) else {
                fx.tcx.dcx().span_err(span, "could not evaluate shuffle_indices at compile time");
                return;
            };
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for i in 0..rl.count {
                let idx = read_target_uint(fx.tcx.data_layout.endian, &bytes[i as usize * 4..i as usize * 4 + 4]).unwrap() as u64;
                let v = if idx < l.count { read_lane(fx, px, &l, idx) } else { read_lane(fx, py, &l, idx - l.count) };
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_shuffle_const_generic" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let Some(indices) = shuffle_const_generic_indices(generic_args) else {
                fx.tcx.dcx().span_err(span, "could not evaluate shuffle_indices at compile time");
                return;
            };
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for (i, &idx) in indices.iter().enumerate() {
                let idx = u64::from(idx);
                let v = if idx < l.count { read_lane(fx, px, &l, idx) } else { read_lane(fx, py, &l, idx - l.count) };
                write_lane(fx, d.ptr, &rl, i as u64, v);
            }
            finish_dest(fx, d);
        }
        "simd_masked_load" => {
            let (mask, ptr, default) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let base_ptr = ptr.load_scalar(fx);
            let ml = lanes(fx, mask.layout().ty);
            let l = lanes(fx, ret.layout().ty);
            let (pm, pd) = (mem(fx, mask), mem(fx, default));
            let flags = simd_align_flags(generic_args, 3);
            let elem_size = l.layout.size.bytes();
            // Read every mask and default lane before touching `ret` (which may alias inputs).
            let mut inputs = Vec::with_capacity(l.count as usize);
            for i in 0..l.count {
                let mv = read_lane(fx, pm, &ml, i);
                let mv = fx.bitcast_to(mv, ml.ty.as_int());
                let z = fx.bcx.iconst(ml.ty.as_int(), 0);
                let active = fx.bcx.icmp(IntCC::Ne, mv, z);
                let def = read_lane(fx, pd, &l, i);
                inputs.push((active, def));
            }
            let mut results = Vec::with_capacity(l.count as usize);
            for (i, (active, def)) in inputs.into_iter().enumerate() {
                let load_block = fx.bcx.create_block();
                let next = fx.bcx.create_block();
                let lane_val = fx.bcx.append_block_param(next, l.ty);
                fx.bcx.brif(active, load_block, &[], next, &[def]);
                fx.bcx.seal_block(load_block);
                fx.bcx.switch_to_block(load_block);
                let loaded = fx.bcx.load(l.ty, flags, base_ptr, (i as u64 * elem_size) as i32);
                fx.bcx.jump(next, &[loaded]);
                fx.bcx.seal_block(next);
                fx.bcx.switch_to_block(next);
                results.push(lane_val);
            }
            let d = dest(fx, ret);
            for (i, v) in results.into_iter().enumerate() {
                write_lane(fx, d.ptr, &l, i as u64, v);
            }
            finish_dest(fx, d);
        }
        "simd_masked_store" => {
            let (mask, ptr, val) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let base_ptr = ptr.load_scalar(fx);
            let ml = lanes(fx, mask.layout().ty);
            let l = lanes(fx, val.layout().ty);
            let (pm, pv) = (mem(fx, mask), mem(fx, val));
            let flags = simd_align_flags(generic_args, 3);
            let elem_size = l.layout.size.bytes();
            // Read every mask and value lane before writing to `ptr` (which may alias inputs).
            let mut inputs = Vec::with_capacity(l.count as usize);
            for i in 0..l.count {
                let mv = read_lane(fx, pm, &ml, i);
                let mv = fx.bitcast_to(mv, ml.ty.as_int());
                let z = fx.bcx.iconst(ml.ty.as_int(), 0);
                let active = fx.bcx.icmp(IntCC::Ne, mv, z);
                let v = read_lane(fx, pv, &l, i);
                inputs.push((active, v));
            }
            for (i, (active, v)) in inputs.into_iter().enumerate() {
                let store_block = fx.bcx.create_block();
                let next = fx.bcx.create_block();
                fx.bcx.brif(active, store_block, &[], next, &[]);
                fx.bcx.seal_block(store_block);
                fx.bcx.switch_to_block(store_block);
                fx.bcx.store(flags, v, base_ptr, (i as u64 * elem_size) as i32);
                fx.bcx.jump(next, &[]);
                fx.bcx.seal_block(next);
                fx.bcx.switch_to_block(next);
            }
        }
        "simd_cast_ptr" | "simd_expose_provenance" | "simd_with_exposed_provenance" => {
            // Thin pointers and `usize` lanes share one representation.
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let px = mem(fx, x);
            let d = dest(fx, ret);
            for i in 0..l.count {
                let v = read_lane(fx, px, &l, i);
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_arith_offset" => {
            let (p, off) = (op(fx, 0), op(fx, 1));
            let (count, lane_ty) = p.layout().ty.simd_size_and_type(fx.tcx);
            let pointee = lane_ty.builtin_deref(true).unwrap_or_else(|| fx.tcx.dcx().span_fatal(span, "simd_arith_offset on non-pointer lanes"));
            let size = fx.layout_of(pointee).size.bytes() as i64;
            let l = lanes(fx, p.layout().ty);
            let ol = lanes(fx, off.layout().ty);
            let (pp, po) = (mem(fx, p), mem(fx, off));
            let d = dest(fx, ret);
            for i in 0..count {
                let base = read_lane(fx, pp, &l, i);
                let o = read_lane(fx, po, &ol, i);
                let o = fx.bcx.imul_imm(o, size);
                let v = fx.bcx.iadd(base, o);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        "simd_gather" => {
            let (default, ptrs, mask) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let l = lanes(fx, default.layout().ty);
            let pl = lanes(fx, ptrs.layout().ty);
            let ml = lanes(fx, mask.layout().ty);
            let (pd, pp, pm) = (mem(fx, default), mem(fx, ptrs), mem(fx, mask));
            // Read every input lane before touching `ret` (which may alias them).
            let mut inputs = Vec::with_capacity(l.count as usize);
            for i in 0..l.count {
                let mv = read_lane(fx, pm, &ml, i);
                let z = fx.bcx.iconst(ml.ty, 0);
                let active = fx.bcx.icmp(IntCC::Ne, mv, z);
                inputs.push((active, read_lane(fx, pp, &pl, i), read_lane(fx, pd, &l, i)));
            }
            let mut results = Vec::with_capacity(l.count as usize);
            for (active, addr, def) in inputs {
                let load_block = fx.bcx.create_block();
                let next = fx.bcx.create_block();
                let lane_val = fx.bcx.append_block_param(next, l.ty);
                fx.bcx.brif(active, load_block, &[], next, &[def]);
                fx.bcx.seal_block(load_block);
                fx.bcx.switch_to_block(load_block);
                let loaded = fx.bcx.load(l.ty, MemFlags::default(), addr, 0);
                fx.bcx.jump(next, &[loaded]);
                fx.bcx.seal_block(next);
                fx.bcx.switch_to_block(next);
                results.push(lane_val);
            }
            let d = dest(fx, ret);
            for (i, v) in results.into_iter().enumerate() {
                write_lane(fx, d.ptr, &l, i as u64, v);
            }
            finish_dest(fx, d);
        }
        "simd_scatter" => {
            let (vals, ptrs, mask) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let l = lanes(fx, vals.layout().ty);
            let pl = lanes(fx, ptrs.layout().ty);
            let ml = lanes(fx, mask.layout().ty);
            let (pv, pp, pm) = (mem(fx, vals), mem(fx, ptrs), mem(fx, mask));
            let mut inputs = Vec::with_capacity(l.count as usize);
            for i in 0..l.count {
                let mv = read_lane(fx, pm, &ml, i);
                let z = fx.bcx.iconst(ml.ty, 0);
                let active = fx.bcx.icmp(IntCC::Ne, mv, z);
                inputs.push((active, read_lane(fx, pp, &pl, i), read_lane(fx, pv, &l, i)));
            }
            // Lanes are stored in order, so the highest active lane wins when two pointers are equal.
            for (active, addr, v) in inputs {
                let store_block = fx.bcx.create_block();
                let next = fx.bcx.create_block();
                fx.bcx.brif(active, store_block, &[], next, &[]);
                fx.bcx.seal_block(store_block);
                fx.bcx.switch_to_block(store_block);
                fx.bcx.store(MemFlags::default(), v, addr, 0);
                fx.bcx.jump(next, &[]);
                fx.bcx.seal_block(next);
                fx.bcx.switch_to_block(next);
            }
        }
        _ => fx.tcx.dcx().span_fatal(span, format!("SIMD intrinsic `{n}` is not supported by rustc_codegen_forge yet")),
    }
}

fn d_copy<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, d: &Dest<'tcx>, v: CValue<'tcx>) {
    let place = CPlace::for_ptr(d.ptr, v.layout());
    place.write_cvalue(fx, v);
}

/// `llvm.aarch64.*` intrinsics called by `core::arch` (declared with
/// `#[link_name = "llvm..."]`). Common families are emulated lane by lane;
/// anything else is a fatal "unsupported" error.
pub(crate) fn codegen_llvm_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    if name == "llvm.prefetch.p0" {
        let values: Vec<_> = (0..args.len()).map(|i| op(fx, i).load_scalar(fx)).collect();
        // llvm.prefetch is an optional, non-trapping hint (LLVM LangRef).
        // Preserve computed hint operands until instruction selection: stdarch
        // forms them with integer operations on const-generic parameters.
        if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 {
            fx.lib_call("__forge_x86_prefetch", &[Type::PTR, Type::I32, Type::I32, Type::I32], &[], &values);
        }
        return;
    }
    // `core::arch::wasm32::memory_{size,grow}` (dlmalloc, std's allocator
    // on wasm32-unknown-unknown): imports the wasm backend lowers to the
    // instructions. Memory 0: Forge does not target multi-memory, so the
    // memory index (a const generic, LLVM's `immarg`) must be 0.
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32
        && let Some(lib) = match name {
            "llvm.wasm.memory.size.i32" => Some(crate::WASM_MEMORY_SIZE),
            "llvm.wasm.memory.grow.i32" => Some(crate::WASM_MEMORY_GROW),
            _ => None,
        }
    {
        match args.first().map(|a| wasm_memory_index(fx, &a.node)) {
            Some(Some(0)) => {}
            Some(Some(m)) => fx.tcx.dcx().span_fatal(span, format!("`{name}` of memory {m}: rustc_codegen_forge only supports memory 0")),
            _ => fx.tcx.dcx().span_fatal(span, format!("`{name}` needs a constant memory index")),
        }
        let values: Vec<_> = (1..args.len()).map(|i| op(fx, i).load_scalar(fx)).collect();
        let params = vec![Type::I32; values.len()];
        let r = fx.lib_call(lib, &params, &[Type::I32], &values)[0];
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    if is_wasm32(fx) && let Some(rest) = name.strip_prefix("llvm.wasm.") {
        codegen_wasm_simd128(fx, name, rest, args, ret, span);
        return;
    }
    // x86: spin-loop hint and fences.
    match name {
        "llvm.x86.sse2.pause" => return,
        "llvm.x86.sse2.mfence" | "llvm.x86.sse2.lfence" | "llvm.x86.sse.sfence" => {
            fx.bcx.fence(forge_ir::AtomicOrdering::SeqCst);
            return;
        }
        // `_addcarry_u{32,64}` / `_subborrow_u{32,64}`: baseline `adc`/`sbb`,
        // called without feature detection (num-bigint). Returns `(carry, sum)`.
        "llvm.x86.addcarry.32" | "llvm.x86.addcarry.64" | "llvm.x86.subborrow.32" | "llvm.x86.subborrow.64" => {
            let kind = if name.contains("addcarry") { forge_ir::OverflowOp::Uadd } else { forge_ir::OverflowOp::Usub };
            let c_in = op(fx, 0).load_scalar(fx);
            let (a, b) = (op(fx, 1).load_scalar(fx), op(fx, 2).load_scalar(fx));
            let ty = fx.bcx.ty(a);
            let c_in = fx.bcx.icmp_imm(IntCC::Ne, c_in, 0);
            let c_in = fx.bcx.int_cast(c_in, ty, false);
            let (partial, first) = fx.bcx.overflow(kind, a, b);
            let (result, second) = fx.bcx.overflow(kind, partial, c_in);
            let carry = fx.bcx.bor(first, second);
            let carry_place = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(0));
            let carry_layout = carry_place.layout();
            carry_place.write_cvalue(fx, CValue::by_val(carry, carry_layout));
            let result_place = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(1));
            let result_layout = result_place.layout();
            result_place.write_cvalue(fx, CValue::by_val(result, result_layout));
            return;
        }
        _ => {}
    }
    if name.starts_with("llvm.x86.") {
        return codegen_x86_intrinsic_call(fx, name, args, ret, span);
    }
    // Round to nearest, ties to even, of whole vectors (`vrndnq_f32`; `rint`
    // and `nearbyint` are the same in the default rounding mode).
    if ["llvm.roundeven.v", "llvm.rint.v", "llvm.nearbyint.v"].iter().any(|p| name.starts_with(p)) {
        let at = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
        if let (Some(vt), Some(rt)) = (vec_ty(fx, at), vec_ty(fx, ret.layout().ty))
            && vt.shape.is_float()
            && vt == rt
        {
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let v = fx.bcx.vunary(UnaryOp::Nearest, rt.shape, a);
            store_v(fx, ret, v, rt);
            return;
        }
    }
    // Saturating float -> integer conversions of whole vectors (`vcvtq_u32_f32`).
    if name.starts_with("llvm.fptoui.sat.v") || name.starts_with("llvm.fptosi.sat.v") {
        let at = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
        if let (Some(vt), Some(rt)) = (vec_ty(fx, at), vec_ty(fx, ret.layout().ty))
            && vt.shape.is_float()
            && matches!(rt.shape, VecShape::I32x4 | VecShape::I64x2)
            && rt.count == vt.count
            && rt.shape.lane_bits() == vt.shape.lane_bits()
        {
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let conv = if name.starts_with("llvm.fptoui") { UnaryOp::FToUSat } else { UnaryOp::FToSSat };
            let v = fx.bcx.vunary(conv, rt.shape, a);
            store_v(fx, ret, v, rt);
            return;
        }
    }
    let Some(rest) = name.strip_prefix("llvm.aarch64.") else {
        fx.tcx.dcx().span_fatal(span, format!("LLVM intrinsic `{name}` is not supported by rustc_codegen_forge"));
    };
    let base = rest.trim_start_matches("neon.").trim_start_matches("crypto.").split('.').next().unwrap_or("");
    if try_native_a64(fx, base, args, ret) || try_native_neon(fx, base, args, ret) || try_vector_llvm(fx, base, args, ret) {
        return;
    }
    log_emulated(fx, name, args);
    match base {
        "dmb" | "dsb" | "isb" => {
            fx.bcx.fence(forge_ir::AtomicOrdering::SeqCst);
        }
        "hint" | "yield" => {}
        // Structured loads return an aggregate of vectors. Use the actual
        // field layout (including padding), and read only the requested lanes.
        // ldN de-interleaves; ld1xN reads N consecutive vectors.
        "ld2" | "ld3" | "ld4" | "ld1x2" | "ld1x3" | "ld1x4" => {
            let n = base.as_bytes()[base.len() - 1] - b'0';
            let addr = op(fx, 0).load_scalar(fx);
            let src = Pointer::new(addr);
            // Stage the entire result before writing ret, which may alias src.
            let tmp = CPlace::new_stack_slot(fx, ret.layout());
            for field in 0..n {
                let dst = tmp.place_field(fx, rustc_abi::FieldIdx::from_usize(field as usize));
                let l = lanes(fx, dst.layout().ty);
                for i in 0..l.count {
                    let index = if base.starts_with("ld1x") {
                        u64::from(field) * l.count + i
                    } else {
                        i * u64::from(n) + u64::from(field)
                    };
                    let v = read_lane(fx, src, &l, index);
                    write_lane(fx, dst.to_ptr(), &l, i, v);
                }
            }
            let value = tmp.to_cvalue(fx);
            ret.write_cvalue(fx, value);
        }
        // LLVM passes the vectors first and the destination pointer last.
        "st2" | "st3" | "st4" => {
            let n = args.len() - 1;
            let addr = op(fx, n).load_scalar(fx);
            let dst = Pointer::new(addr);
            // Load all operands before writing memory, including when the
            // destination overlaps the memory holding an operand.
            let mut values = Vec::new();
            for field in 0..n {
                let v = op(fx, field);
                let l = lanes(fx, v.layout().ty);
                let src = mem(fx, v);
                for i in 0..l.count {
                    let value = read_lane(fx, src, &l, i);
                    values.push((l.layout.size.bytes(), i * n as u64 + field as u64, value));
                }
            }
            for (size, index, value) in values {
                dst.offset_i64(fx, (index * size) as i64).store(fx, value, MemFlags::default());
            }
        }
        // Stores of 2..4 vectors one after the other (`vst1q_u16_x2`): the
        // last operand is the address, with no alignment beyond a lane's.
        "st1x2" | "st1x3" | "st1x4" => {
            let n = args.len() - 1;
            let addr = op(fx, n).load_scalar(fx);
            let mut offset = 0;
            for i in 0..n {
                let v = op(fx, i);
                let size = v.layout().size.bytes() as i64;
                let src = mem(fx, v).get_addr(fx);
                let dst = fx.bcx.iadd_imm(addr, offset);
                let len = fx.bcx.iconst(fx.ptr_ty(), size);
                fx.bcx.memop(forge_ir::MemOpKind::Copy, dst, src, len);
                offset += size;
            }
        }
        // Pairwise: result = [op(x0,x1), op(x2,x3), .., op(y0,y1), ..]
        "umaxp" | "smaxp" | "uminp" | "sminp" | "addp" | "fmaxp" | "fminp" | "faddp" | "fmaxnmp" | "fminnmp" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let half = l.count / 2;
            for i in 0..l.count {
                let (src, j) = if i < half { (px, 2 * i) } else { (py, 2 * (i - half)) };
                let a = read_lane(fx, src, &l, j);
                let b = read_lane(fx, src, &l, j + 1);
                let v = lane_binop(fx, base.trim_end_matches('p'), l.ty, a, b, span);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // Across-lane reductions to a scalar (result may be wider, e.g. i32 for u8 lanes).
        "umaxv" | "smaxv" | "uminv" | "sminv" | "uaddv" | "saddv" | "fmaxv" | "fminv" | "fmaxnmv" | "fminnmv"
        | "faddv" | "uaddlv" | "saddlv" => {
            let x = op(fx, 0);
            let l = lanes(fx, x.layout().ty);
            let px = mem(fx, x);
            let rty = match ret.layout().backend_repr {
                BackendRepr::Scalar(s) => fx.scalar_ty(s),
                _ => fx.tcx.dcx().span_fatal(span, format!("unexpected result of `{name}`")),
            };
            let widen = base.ends_with("lv") || (l.ty.is_int() && rty.bits() > l.ty.bits());
            let signed = base.starts_with('s');
            let acc_ty = if widen { rty } else { l.ty };
            let mut acc = read_lane(fx, px, &l, 0);
            if widen {
                acc = fx.bcx.int_cast(acc, acc_ty, signed);
            }
            let kind = base.trim_end_matches('v').trim_end_matches('l');
            for i in 1..l.count {
                let mut a = read_lane(fx, px, &l, i);
                if widen {
                    a = fx.bcx.int_cast(a, acc_ty, signed);
                }
                acc = lane_binop(fx, kind, acc_ty, acc, a, span);
            }
            let acc = if acc_ty == rty { acc } else { fx.bcx.int_cast(acc, rty, signed) };
            ret.write_cvalue(fx, CValue::by_val(acc, ret.layout()));
        }
        // Pairwise widening add: result[i] = ext(x[2i]) + ext(x[2i+1]),
        // for `uadalp`/`sadalp` added to the accumulator's lane.
        "uaddlp" | "saddlp" | "uadalp" | "sadalp" => {
            let acc = base.contains("adalp");
            let x = op(fx, usize::from(acc));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let px = mem(fx, x);
            let pa = if acc {
                let a = op(fx, 0);
                Some(mem(fx, a))
            } else {
                None
            };
            let d = dest(fx, ret);
            let signed = base.starts_with('s');
            for i in 0..rl.count {
                let a = read_lane(fx, px, &l, 2 * i);
                let b = read_lane(fx, px, &l, 2 * i + 1);
                let a = fx.bcx.int_cast(a, rl.ty, signed);
                let b = fx.bcx.int_cast(b, rl.ty, signed);
                let mut v = fx.bcx.iadd(a, b);
                if let Some(pa) = pa {
                    let s = read_lane(fx, pa, &rl, i);
                    v = fx.bcx.iadd(v, s);
                }
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        // Widening multiply: result[i] = ext(x[i]) * ext(y[i]).
        "umull" | "smull" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let signed = base.starts_with('s');
            for i in 0..rl.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let a = fx.bcx.int_cast(a, rl.ty, signed);
                let b = fx.bcx.int_cast(b, rl.ty, signed);
                let v = fx.bcx.imul(a, b);
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        // Absolute difference: max(x, y) - min(x, y) per lane.
        "uabd" | "sabd" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let (mx, mn) = if base.starts_with('s') { ("smax", "smin") } else { ("umax", "umin") };
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let hi = lane_binop(fx, mx, l.ty, a, b, span);
                let lo = lane_binop(fx, mn, l.ty, a, b, span);
                let v = fx.bcx.isub(hi, lo);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // Saturating (rounding) doubling multiply returning high half:
        // sat((2*a*b [+ 2^(n-1)]) >> n) per lane (i16/i32 lanes).
        "sqdmulh" | "sqrdmulh" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let n = l.ty.bits();
            let wide = Type::int(n * 2).unwrap_or(Type::I64);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let min = fx.iconst_bits(l.ty, 1u128 << (n - 1));
            let max = fx.iconst_bits(l.ty, (1u128 << (n - 1)) - 1);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let wa = fx.bcx.int_cast(a, wide, true);
                let wb = fx.bcx.int_cast(b, wide, true);
                let mut p = fx.bcx.imul(wa, wb);
                if base == "sqrdmulh" {
                    p = fx.bcx.iadd_imm(p, 1i64 << (n - 2));
                }
                let sh = fx.bcx.iconst(wide, (n - 1) as i64);
                let hi = fx.bcx.sshr(p, sh);
                let hi = fx.bcx.int_cast(hi, l.ty, true);
                // Only MIN * MIN overflows: saturate to MAX.
                let am = fx.bcx.icmp(IntCC::Eq, a, min);
                let bm = fx.bcx.icmp(IntCC::Eq, b, min);
                let both = fx.bcx.band(am, bm);
                let v = fx.bcx.select(both, max, hi);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // Table lookup in 1..=4 16-byte tables: `tblN` returns 0 for
        // out-of-range indices; `tbxN` keeps the corresponding lane of the
        // first operand (default).
        "tbl1" | "tbl2" | "tbl3" | "tbl4" | "tbx1" | "tbx2" | "tbx3" | "tbx4" => {
            let ext = base.starts_with("tbx");
            let n = (base.as_bytes()[3] - b'0') as usize;
            let start = usize::from(ext);
            let pdef = if ext {
                let def = op(fx, 0);
                Some(mem(fx, def))
            } else {
                None
            };
            let mut tables = Vec::with_capacity(n);
            for k in 0..n {
                let t = op(fx, start + k);
                tables.push(mem(fx, t).get_addr(fx));
            }
            let idx = op(fx, start + n);
            let il = lanes(fx, idx.layout().ty);
            let pi = mem(fx, idx);
            let d = dest(fx, ret);
            for i in 0..il.count {
                let k = read_lane(fx, pi, &il, i);
                let k64 = fx.bcx.int_cast(k, fx.ptr_ty(), false);
                let mut v = match pdef {
                    Some(pd) => read_lane(fx, pd, &il, i),
                    None => fx.bcx.iconst(Type::I8, 0),
                };
                for (t_idx, &tbase) in tables.iter().enumerate() {
                    let off = fx.bcx.iadd_imm(k64, -((t_idx * 16) as i64));
                    let inb = fx.bcx.icmp_imm(IntCC::Ult, off, 16);
                    let clamped = fx.bcx.band_imm(off, 15);
                    let a = fx.bcx.iadd(tbase, clamped);
                    let loaded = fx.bcx.load(Type::I8, MemFlags::NOTRAP, a, 0);
                    v = fx.bcx.select(inb, loaded, v);
                }
                write_lane(fx, d.ptr, &il, i, v);
            }
            finish_dest(fx, d);
        }
        _ => fx.tcx.dcx().span_fatal(span, format!("LLVM intrinsic `{name}` is not supported by rustc_codegen_forge yet")),
    }
}

/// CRC32 and crypto extension intrinsics (`__crc32d`, `vsha256hq_u32`,
/// `vaeseq_u8`, `vmull_p64`, ...): single instructions without an IR
/// operation. Each becomes a call to `__forge_a64_<mnemonic>`, which the
/// aarch64 backend replaces by the instruction; the optimizer sees an
/// opaque external call. Returns false (having emitted nothing) for other
/// intrinsics or unexpected operand types.
fn try_native_a64<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    const V: Type = Type::V128;
    // `eor3s.v16i8` / `eor3u.v2i64`, `bcaxs` / `bcaxu`: one instruction each.
    let base = match base {
        "eor3s" | "eor3u" => "eor3",
        "bcaxs" | "bcaxu" => "bcax",
        b => b,
    };
    let (params, result): (&[Type], Type) = match base {
        "crc32b" | "crc32h" | "crc32w" | "crc32cb" | "crc32ch" | "crc32cw" => (&[Type::I32, Type::I32], Type::I32),
        "crc32x" | "crc32cx" => (&[Type::I32, Type::I64], Type::I32),
        "sha256h" | "sha256h2" | "sha256su1" | "sha1su0" | "sha512h" | "sha512h2" | "sha512su1" | "eor3" | "bcax" => (&[V, V, V], V),
        "sha256su0" | "sha1su1" | "aese" | "aesd" | "sha512su0" | "rax1" => (&[V, V], V),
        "aesmc" | "aesimc" => (&[V], V),
        "sha1c" | "sha1p" | "sha1m" => (&[V, Type::I32, V], V),
        "sha1h" => (&[Type::I32], Type::I32),
        "pmull64" => (&[Type::I64, Type::I64], V),
        _ => return false,
    };
    let scalar_ty = |fx: &FunctionCx<'_, '_, 'tcx>, layout: rustc_abi::TyAndLayout<'tcx, Ty<'tcx>>| match layout.backend_repr {
        BackendRepr::Scalar(s) => Some(fx.scalar_ty(s)),
        BackendRepr::SimdVector { .. } if layout.size.bytes() == 16 => Some(V),
        _ => None,
    };
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.layout_of(fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx)));
    if args.len() != params.len()
        || (0..args.len()).any(|i| scalar_ty(fx, arg_ty(fx, i)) != Some(params[i]))
        || scalar_ty(fx, ret.layout()) != Some(result)
    {
        return false;
    }
    let vals: Vec<Value> = args.iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
    let name = format!("__forge_a64_{base}");
    let r = fx.lib_call(&name, params, &[result], &vals)[0];
    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
    true
}

/// NEON `llvm.aarch64.neon.vsli.*` and `llvm.aarch64.neon.vsri.*` (shift
/// left/right and insert by an immediate): `sli` / `sri` with the first
/// operand as the tied destination register. Covers every standard NEON
/// integer vector (`v8i8`, `v16i8`, `v4i16`, `v8i16`, `v2i32`, `v4i32`,
/// `v1i64`, `v2i64`) as well as scalar `i64`.
fn try_native_shift_insert<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    base: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    let left = match base {
        "vsli" => true,
        "vsri" => false,
        _ => return false,
    };
    if args.len() != 3 {
        return false;
    }
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let (at0, at1, rty) = (arg_ty(fx, 0), arg_ty(fx, 1), ret.layout().ty);
    let is_scalar_i64 = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>| {
        !ty.is_simd() && matches!(fx.layout_of(ty).backend_repr, BackendRepr::Scalar(s) if fx.scalar_ty(s) == Type::I64)
    };
    let (lane, bytes, scalar_i64, vec_tys) = if is_scalar_i64(fx, rty) && is_scalar_i64(fx, at0) && is_scalar_i64(fx, at1) {
        (64u32, 8u64, true, None)
    } else {
        let (Some(rt), Some(t0), Some(t1)) = (vec_ty(fx, rty), vec_ty(fx, at0), vec_ty(fx, at1)) else {
            return false;
        };
        let lane = rt.shape.lane_bits();
        if rt.shape.is_float()
            || t0.shape.is_float()
            || t1.shape.is_float()
            || t0.shape.lane_bits() != lane
            || t1.shape.lane_bits() != lane
            || t0.bytes != rt.bytes
            || t1.bytes != rt.bytes
        {
            return false;
        }
        (lane, rt.bytes, false, Some((rt, t0, t1)))
    };
    let imm_val = codegen_operand(fx, &args[2].node);
    if !imm_val.layout().backend_repr.is_scalar() {
        return false;
    }
    let imm_scalar = imm_val.load_scalar(fx);
    let Some(amount) = const_int_operand(fx.bcx.func, imm_scalar) else {
        return false;
    };
    let valid = if left { (0..lane as i64).contains(&amount) } else { (1..=lane as i64).contains(&amount) };
    if !valid {
        return false;
    }
    let word = shift_insert_word(left, lane, bytes, amount as u32);
    if lane == 64 && bytes == 8 {
        // Scalar `sli`/`sri d, d, #imm` covers both `v1i64` and scalar `i64`.
        let dst = codegen_operand(fx, &args[0].node).load_scalar(fx);
        let src = codegen_operand(fx, &args[1].node).load_scalar(fx);
        let dst = fx.bitcast_to(dst, Type::F64);
        let src = fx.bitcast_to(src, Type::F64);
        let name = format!("__forge_a64_raw_{word:08x}_Dnt_f64f64f64");
        let r = fx.lib_call(&name, &[Type::F64; 2], &[Type::F64], &[src, dst])[0];
        let r = if scalar_i64 { fx.bitcast_to(r, Type::I64) } else { r };
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
    } else {
        let (rt, t0, t1) = vec_tys.unwrap();
        let a = codegen_operand(fx, &args[0].node);
        let b = codegen_operand(fx, &args[1].node);
        let dst = load_v(fx, a, t0);
        let src = load_v(fx, b, t1);
        let name = format!("__forge_a64_raw_{word:08x}_Dnt_v128v128v128");
        let r = fx.lib_call(&name, &[Type::V128; 2], &[Type::V128], &[src, dst])[0];
        store_v(fx, ret, r, rt);
    }
    true
}

/// NEON intrinsics that are one instruction on integer vectors of one
/// shape (halving and saturating arithmetic, shifts by a vector, absolute
/// values), a saturating narrowing (also after a shift by a constant), a
/// widening multiply / absolute difference of the low halves, or float
/// min/max/estimates: emitted as that instruction through
/// a `__forge_a64_raw_*` call (see `asm.rs`), with the arrangement taken
/// from the vector type. Returns false (having emitted nothing) otherwise.
fn try_native_neon<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    if try_native_shift_insert(fx, base, args, ret) {
        return true;
    }
    // "Three same": 0 Q U 01110 size 1 Rm opcode 1 Rn Rd.
    let three = |u: u32, opcode: u32| 0x0E20_0400 | (u << 29) | (opcode << 11);
    // "Two-register miscellaneous": 0 Q U 01110 size 10000 opcode 10 Rn Rd.
    let two = |u: u32, opcode: u32| 0x0E20_0800 | (u << 29) | (opcode << 12);
    // "Three different", long: 0 0 U 01110 size 1 Rm opcode 00 Rn Rd.
    let long = |u: u32, opcode: u32| 0x0E20_0000 | (u << 29) | (opcode << 12);
    // Result lanes as wide as the operands', half as wide, or twice as wide.
    #[derive(Clone, Copy, PartialEq)]
    enum Kind {
        Same,
        Narrow,
        Long,
        /// Float lanes, result of the operands' shape.
        Float,
        /// Narrowing right shift by a constant (the last operand).
        NarrowShift,
        /// `Same` with the first operand updated in place.
        Accum,
        /// Float lanes to integer lanes of the same width.
        FloatToInt,
    }
    // Float "three same": 0 Q U 01110 a sz 1 Rm opcode 1 Rn Rd.
    let fthree = |u: u32, a: u32, opcode: u32| 0x0E20_0400 | (u << 29) | (a << 23) | (opcode << 11);
    // Shift by immediate: 0 Q U 011110 immh immb opcode 1 Rn Rd.
    let shift = |u: u32, opcode: u32| 0x0F00_0400 | (u << 29) | (opcode << 11);
    // (word, operands, kind, widest operand lane)
    let (word, nargs, kind, max_lane) = match base {
        "shadd" => (three(0, 0b00000), 2, Kind::Same, 32),
        "uhadd" => (three(1, 0b00000), 2, Kind::Same, 32),
        "srhadd" => (three(0, 0b00010), 2, Kind::Same, 32),
        "urhadd" => (three(1, 0b00010), 2, Kind::Same, 32),
        "shsub" => (three(0, 0b00100), 2, Kind::Same, 32),
        "uhsub" => (three(1, 0b00100), 2, Kind::Same, 32),
        "sqadd" => (three(0, 0b00001), 2, Kind::Same, 64),
        "uqadd" => (three(1, 0b00001), 2, Kind::Same, 64),
        "sqsub" => (three(0, 0b00101), 2, Kind::Same, 64),
        "uqsub" => (three(1, 0b00101), 2, Kind::Same, 64),
        "sshl" => (three(0, 0b01000), 2, Kind::Same, 64),
        "ushl" => (three(1, 0b01000), 2, Kind::Same, 64),
        "sqshl" => (three(0, 0b01001), 2, Kind::Same, 64),
        "uqshl" => (three(1, 0b01001), 2, Kind::Same, 64),
        "srshl" => (three(0, 0b01010), 2, Kind::Same, 64),
        "urshl" => (three(1, 0b01010), 2, Kind::Same, 64),
        "sqrshl" => (three(0, 0b01011), 2, Kind::Same, 64),
        "uqrshl" => (three(1, 0b01011), 2, Kind::Same, 64),
        "pmul" => (three(1, 0b10011), 2, Kind::Same, 8),
        "abs" => (two(0, 0b01011), 1, Kind::Same, 64),
        "sqabs" => (two(0, 0b00111), 1, Kind::Same, 64),
        "sqneg" => (two(1, 0b00111), 1, Kind::Same, 64),
        "cls" => (two(0, 0b00100), 1, Kind::Same, 32),
        "sqxtn" => (two(0, 0b10100), 1, Kind::Narrow, 32),
        "uqxtn" => (two(1, 0b10100), 1, Kind::Narrow, 32),
        "sqxtun" => (two(1, 0b10010), 1, Kind::Narrow, 32),
        "smull" => (long(0, 0b1100), 2, Kind::Long, 32),
        "umull" => (long(1, 0b1100), 2, Kind::Long, 32),
        "sqdmull" => (long(0, 0b1101), 2, Kind::Long, 32),
        "sabdl" => (long(0, 0b0111), 2, Kind::Long, 32),
        "uabdl" => (long(1, 0b0111), 2, Kind::Long, 32),
        "pmull" => (long(0, 0b1110), 2, Kind::Long, 8),
        "fmaxnm" => (fthree(0, 0, 0b11000), 2, Kind::Float, 64),
        "fminnm" => (fthree(0, 1, 0b11000), 2, Kind::Float, 64),
        "fmulx" => (fthree(0, 0, 0b11011), 2, Kind::Float, 64),
        "fmax" => (fthree(0, 0, 0b11110), 2, Kind::Float, 64),
        "fmin" => (fthree(0, 1, 0b11110), 2, Kind::Float, 64),
        "frecps" => (fthree(0, 0, 0b11111), 2, Kind::Float, 64),
        "frsqrts" => (fthree(0, 1, 0b11111), 2, Kind::Float, 64),
        "fabd" => (fthree(1, 1, 0b11010), 2, Kind::Float, 64),
        "frecpe" => (0x0EA1_D800, 1, Kind::Float, 64),
        "frsqrte" => (0x2EA1_D800, 1, Kind::Float, 64),
        "sqshrun" => (shift(1, 0b10000), 2, Kind::NarrowShift, 32),
        "sqrshrun" => (shift(1, 0b10001), 2, Kind::NarrowShift, 32),
        "sqshrn" => (shift(0, 0b10010), 2, Kind::NarrowShift, 32),
        "uqshrn" => (shift(1, 0b10010), 2, Kind::NarrowShift, 32),
        "sqrshrn" => (shift(0, 0b10011), 2, Kind::NarrowShift, 32),
        "uqrshrn" => (shift(1, 0b10011), 2, Kind::NarrowShift, 32),
        "rshrn" => (shift(0, 0b10001), 2, Kind::NarrowShift, 32),
        // Float to integer with a rounding mode: 0 Q U 01110 a sz 10000 opcode 10 Rn Rd.
        "fcvtns" => (0x0E21_A800, 1, Kind::FloatToInt, 64),
        "fcvtnu" => (0x2E21_A800, 1, Kind::FloatToInt, 64),
        "fcvtms" => (0x0E21_B800, 1, Kind::FloatToInt, 64),
        "fcvtmu" => (0x2E21_B800, 1, Kind::FloatToInt, 64),
        "fcvtas" => (0x0E21_C800, 1, Kind::FloatToInt, 64),
        "fcvtau" => (0x2E21_C800, 1, Kind::FloatToInt, 64),
        "fcvtps" => (0x0EA1_A800, 1, Kind::FloatToInt, 64),
        "fcvtpu" => (0x2EA1_A800, 1, Kind::FloatToInt, 64),
        "saba" => (three(0, 0b01111), 3, Kind::Accum, 32),
        "uaba" => (three(1, 0b01111), 3, Kind::Accum, 32),
        // 0 Q 1 01110 size 0 Rm 1000 S 1 Rn Rd
        "sqrdmlah" => (0x2E00_8400, 3, Kind::Accum, 32),
        "sqrdmlsh" => (0x2E00_8C00, 3, Kind::Accum, 32),
        _ => return false,
    };
    if args.len() != nargs {
        return false;
    }
    let Some(rt) = vec_ty(fx, ret.layout().ty) else { return false };
    // The shift amount of a narrowing shift must be a constant.
    let mut amount = 0;
    let args = if kind == Kind::NarrowShift {
        let v = codegen_operand(fx, &args[1].node);
        if !v.layout().backend_repr.is_scalar() {
            return false;
        }
        let v = v.load_scalar(fx);
        let Some(&forge_ir::InstData::Iconst { imm, .. }) = fx.bcx.func.value_inst_data(v) else { return false };
        amount = imm;
        &args[..1]
    } else {
        args
    };
    let mut ats = Vec::new();
    for a in args {
        let Some(vt) = vec_ty(fx, fx.monomorphize(a.node.ty(fx.mir, fx.tcx))) else { return false };
        ats.push(vt);
    }
    // Lane width of the operands.
    let lane = ats[0].shape.lane_bits();
    let float = matches!(kind, Kind::Float | Kind::FloatToInt);
    let ints = rt.shape.is_float() == (kind == Kind::Float)
        && ats.iter().all(|a| a.shape.is_float() == float && a.shape.lane_bits() == lane && a.bytes == ats[0].bytes);
    let ok = ints
        && rt.count > 1
        && ats[0].count > 1
        && match kind {
            Kind::Same | Kind::Accum => {
                lane <= max_lane && rt.bytes == ats[0].bytes && rt.shape.lane_bits() == lane && (base.starts_with("sqrdml") <= (lane >= 16))
            }
            // The source lanes are twice the result's: at most 64 bits.
            Kind::Narrow => lane <= 2 * max_lane && rt.bytes == 8 && ats[0].bytes == 16 && 2 * rt.shape.lane_bits() == lane,
            Kind::Long => lane <= max_lane && rt.bytes == 16 && ats[0].bytes == 8 && rt.shape.lane_bits() == 2 * lane,
            Kind::Float | Kind::FloatToInt => rt.bytes == ats[0].bytes && rt.shape.lane_bits() == lane,
            Kind::NarrowShift => {
                lane <= 2 * max_lane
                    && rt.bytes == 8
                    && ats[0].bytes == 16
                    && 2 * rt.shape.lane_bits() == lane
                    && (1..=(lane / 2) as i64).contains(&amount)
            }
        };
    if !ok {
        return false;
    }
    // The size field is the narrower lane's.
    let size = if kind == Kind::Narrow { lane / 2 } else { lane }.trailing_zeros().saturating_sub(3);
    let q = u32::from(matches!(kind, Kind::Same | Kind::Float | Kind::Accum | Kind::FloatToInt) && rt.bytes == 16);
    let word = match kind {
        // sz: 0 for f32 lanes, 1 for f64 lanes.
        Kind::Float | Kind::FloatToInt => word | (q << 30) | (u32::from(lane == 64) << 22),
        // immh:immb = source lane width - shift amount.
        Kind::NarrowShift => word | ((lane - amount as u32) << 16),
        _ => word | (q << 30) | (size << 22),
    };
    let vals: Vec<Value> = args.iter().zip(&ats).map(|(a, &vt)| {
        let v = codegen_operand(fx, &a.node);
        load_v(fx, v, vt)
    }).collect();
    let mut vals = vals;
    let (fields, types) = match (kind, vals.len()) {
        (Kind::Accum, _) => {
            // The accumulator goes last, as the tied operand.
            vals.rotate_left(1);
            ("Dnmt", "v128v128v128v128")
        }
        (_, 2) => ("Dnm", "v128v128v128"),
        _ => ("Dn", "v128v128"),
    };
    let name = format!("__forge_a64_raw_{word:08x}_{fields}_{types}");
    let params = vec![Type::V128; vals.len()];
    let r = fx.lib_call(&name, &params, &[Type::V128], &vals)[0];
    store_v(fx, ret, r, rt);
    true
}

/// Vector-instruction lowering of the common `llvm.aarch64.neon.*` families
/// (same contract as [`try_vector_intrinsic`]).
fn try_vector_llvm<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, base: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    if !vector_simd_enabled() || args.is_empty() {
        return false;
    }
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let Some(vt) = vec_ty(fx, arg_ty(fx, 0)) else { return false };
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let float = vt.shape.is_float();
    let bop = |kind: &str| -> Option<BinaryOp> {
        Some(match (kind, float) {
            ("umax", false) => BinaryOp::Umax,
            ("smax", false) => BinaryOp::Smax,
            ("umin", false) => BinaryOp::Umin,
            ("smin", false) => BinaryOp::Smin,
            ("add", false) => BinaryOp::Iadd,
            ("fadd", true) => BinaryOp::Fadd,
            ("fmaxnm", true) => BinaryOp::Fmax,
            ("fminnm", true) => BinaryOp::Fmin,
            _ => return None,
        })
    };
    match base {
        // Pairwise: [op(x0,x1), op(x2,x3), .., op(y0,y1), ..] = op(uzp1(x,y), uzp2(x,y)).
        "umaxp" | "smaxp" | "uminp" | "sminp" | "addp" | "faddp" | "fmaxnmp" | "fminnmp" if vt.bytes == 16 => {
            let Some(o) = bop(base.trim_end_matches('p')) else { return false };
            let lb = (vt.shape.lane_bits() / 8) as u8;
            let (mut even, mut odd) = ([0u8; 16], [0u8; 16]);
            for i in 0..16u8 {
                let (lane, byte) = (i / lb, i % lb);
                even[i as usize] = 2 * lane * lb + byte;
                odd[i as usize] = (2 * lane + 1) * lb + byte;
            }
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let e = fx.bcx.shuffle(a, b, even);
            let o2 = fx.bcx.shuffle(a, b, odd);
            let v = fx.bcx.vbinary(o, vt.shape, e, o2);
            store_v(fx, ret, v, vt);
        }
        // Across-lane min/max (duplicated high half of 8-byte vectors is neutral)
        // and 16-byte add; the result may be a wider integer.
        "umaxv" | "smaxv" | "uminv" | "sminv" | "fmaxnmv" | "fminnmv" | "uaddv" | "saddv" => {
            let kind = match base {
                "uaddv" | "saddv" => "add",
                k => k.trim_end_matches('v'),
            };
            if kind == "add" && vt.bytes != 16 {
                return false;
            }
            let Some(o) = bop(kind) else { return false };
            let BackendRepr::Scalar(s) = ret.layout().backend_repr else { return false };
            let rty = fx.scalar_ty(s);
            let lane = vt.shape.lane_ty();
            if rty.is_float() != float || rty.bits() < lane.bits() {
                return false;
            }
            let x = op(fx, 0);
            let a = load_v(fx, x, vt);
            let mut r = fx.bcx.vreduce(o, vt.shape, a);
            if rty != lane {
                r = fx.bcx.int_cast(r, rty, base.starts_with('s'));
            }
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        "sqdmulh" | "sqrdmulh" if matches!(vt.shape, VecShape::I16x8 | VecShape::I32x4) => {
            let o = if base == "sqdmulh" { BinaryOp::Sqdmulh } else { BinaryOp::Sqrdmulh };
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let v = fx.bcx.vbinary(o, vt.shape, a, b);
            store_v(fx, ret, v, vt);
        }
        // Table lookup in 1..=4 16-byte tables: `tblN` zeros out-of-range
        // indices; `tbxN` preserves the first operand's lane. Because
        // `Swizzle` zeros indices >= 16 (unsigned) and `idx - 16*k` (mod 256)
        // falls in 0..16 for at most one `k` in 0..4, OR-ing the per-table
        // lookups is exact for every byte index 0..=255.
        "tbl1" | "tbl2" | "tbl3" | "tbl4" | "tbx1" | "tbx2" | "tbx3" | "tbx4" => {
            let ext = base.starts_with("tbx");
            let n = (base.as_bytes()[3] - b'0') as usize;
            let start = usize::from(ext);
            if args.len() != start + n + 1 {
                return false;
            }
            let Some(it) = vec_ty(fx, arg_ty(fx, start + n)) else { return false };
            let Some(rt) = vec_ty(fx, ret.layout().ty) else { return false };
            if it.shape != VecShape::I8x16 || rt.shape != VecShape::I8x16 || it.bytes != rt.bytes {
                return false;
            }
            if ext && (vt.shape != VecShape::I8x16 || vt.bytes != it.bytes) {
                return false;
            }
            let mut tts = Vec::with_capacity(n);
            for k in 0..n {
                let Some(tt) = vec_ty(fx, arg_ty(fx, start + k)) else { return false };
                if tt.shape != VecShape::I8x16 || tt.bytes != 16 {
                    return false;
                }
                tts.push(tt);
            }
            let def = if ext {
                let d = op(fx, 0);
                Some(load_v(fx, d, vt))
            } else {
                None
            };
            let tables: Vec<Value> = tts.into_iter().enumerate().map(|(k, tt)| {
                let t = op(fx, start + k);
                load_v(fx, t, tt)
            }).collect();
            let idx_op = op(fx, start + n);
            let idx = load_v(fx, idx_op, it);
            let mut acc = fx.bcx.vbinary(BinaryOp::Swizzle, VecShape::I8x16, tables[0], idx);
            for (k, &table) in tables.iter().enumerate().skip(1) {
                let off = fx.bcx.iconst(Type::I8, (16 * k) as i64);
                let off = fx.bcx.splat(VecShape::I8x16, off);
                let shifted = fx.bcx.vbinary(BinaryOp::Isub, VecShape::I8x16, idx, off);
                let part = fx.bcx.vbinary(BinaryOp::Swizzle, VecShape::I8x16, table, shifted);
                acc = fx.bcx.vbinary(BinaryOp::Bor, VecShape::I8x16, acc, part);
            }
            let v = if let Some(def) = def {
                let limit = fx.bcx.iconst(Type::I8, (16 * n) as i64);
                let limit = fx.bcx.splat(VecShape::I8x16, limit);
                let inb = fx.bcx.vicmp(IntCC::Ult, VecShape::I8x16, idx, limit);
                fx.bcx.vselect(inb, acc, def)
            } else {
                acc
            };
            store_v(fx, ret, v, it);
        }
        _ => return false,
    }
    true
}

fn lane_binop(fx: &mut FunctionCx<'_, '_, '_>, kind: &str, ty: Type, a: Value, b: Value, span: Span) -> Value {
    let op = match (kind, ty.is_float()) {
        ("umax", false) => BinaryOp::Umax,
        ("smax", false) => BinaryOp::Smax,
        ("umin", false) => BinaryOp::Umin,
        ("smin", false) => BinaryOp::Smin,
        ("add" | "uadd" | "sadd", false) => BinaryOp::Iadd,
        ("add" | "fadd", true) => BinaryOp::Fadd,
        ("fmax" | "fmaxnm", true) => BinaryOp::Fmax,
        ("fmin" | "fminnm", true) => BinaryOp::Fmin,
        _ => fx.tcx.dcx().span_fatal(span, format!("unsupported lane operation `{kind}` on {ty}")),
    };
    fx.bcx.binary(op, a, b)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CpuidReg {
    Eax,
    Ebx,
    Ecx,
    Edx,
}

/// Optional extra feature group enabled via the internal test-only
/// `FORGE_X86_EXPOSE` switch (off by default).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum X86ExposeGroup {
    /// Always exposed (x86-64 baseline + Phase 1).
    Always,
    /// Exposed when `FORGE_X86_EXPOSE` includes `avx` (alongside XSAVE/OSXSAVE).
    Avx,
    /// Exposed when `FORGE_X86_EXPOSE` includes `avx2`.
    Avx2,
    /// Exposed when `FORGE_X86_EXPOSE` includes `fma`.
    Fma,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct X86Expose {
    avx: bool,
    avx2: bool,
    fma: bool,
}

impl X86Expose {
    const DEFAULT: Self = Self { avx: false, avx2: false, fma: false };

    fn parse(raw: &str) -> Self {
        let mut out = Self::DEFAULT;
        for token in raw.split(',').map(str::trim) {
            if token.eq_ignore_ascii_case("avx") {
                out.avx = true;
            } else if token.eq_ignore_ascii_case("avx2") {
                out.avx2 = true;
            } else if token.eq_ignore_ascii_case("fma") {
                out.fma = true;
            }
        }
        out
    }

    const fn includes(self, group: X86ExposeGroup) -> bool {
        match group {
            X86ExposeGroup::Always => true,
            X86ExposeGroup::Avx => self.avx,
            X86ExposeGroup::Avx2 => self.avx2,
            X86ExposeGroup::Fma => self.fma,
        }
    }
}

/// Internal test-only switch (`FORGE_X86_EXPOSE=avx,avx2,fma`, off by default)
/// allowing Phase 2 tests to exercise AVX/AVX2/FMA codegen before global unmasking.
fn x86_expose() -> X86Expose {
    static EXPOSE: std::sync::OnceLock<X86Expose> = std::sync::OnceLock::new();
    *EXPOSE.get_or_init(|| {
        std::env::var("FORGE_X86_EXPOSE")
            .map(|v| X86Expose::parse(&v))
            .unwrap_or(X86Expose::DEFAULT)
    })
}

/// One CPUID feature bit and its matching `std_detect` feature identifier.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct X86KeptFeature {
    leaf: u32,
    subleaf: u32,
    reg: CpuidReg,
    bit: u8,
    /// `std_detect::detect::arch::x86::Feature` variant name, or `None` for
    /// architectural prerequisite bits with no direct variant (e.g. `osxsave`).
    feature: Option<&'static str>,
    group: X86ExposeGroup,
}

const fn kept(
    leaf: u32,
    subleaf: u32,
    reg: CpuidReg,
    bit: u8,
    feature: Option<&'static str>,
    group: X86ExposeGroup,
) -> X86KeptFeature {
    X86KeptFeature { leaf, subleaf, reg, bit, feature, group }
}

/// Single source of truth for x86-64 CPUID keep bitmasks and `std_detect`
/// feature masking so they can never drift apart.
const X86_KEPT: &[X86KeptFeature] = &[
    // Leaf 1 EDX (x86-64 baseline; passed through untouched by `codegen_cpuid`,
    // listed here so `std_detect` masking derives from the same table).
    kept(1, 0, CpuidReg::Edx, 4, Some("tsc"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Edx, 23, Some("mmx"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Edx, 24, Some("fxsr"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Edx, 25, Some("sse"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Edx, 26, Some("sse2"), X86ExposeGroup::Always),
    // Leaf 1 ECX (Phase 1 exposed).
    kept(1, 0, CpuidReg::Ecx, 0, Some("sse3"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 1, Some("pclmulqdq"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 9, Some("ssse3"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 19, Some("sse4_1"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 20, Some("sse4_2"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 23, Some("popcnt"), X86ExposeGroup::Always),
    kept(1, 0, CpuidReg::Ecx, 25, Some("aes"), X86ExposeGroup::Always),
    // Leaf 7 subleaf 0 EBX (Phase 1 exposed).
    kept(7, 0, CpuidReg::Ebx, 3, Some("bmi1"), X86ExposeGroup::Always),
    kept(7, 0, CpuidReg::Ebx, 8, Some("bmi2"), X86ExposeGroup::Always),
    kept(7, 0, CpuidReg::Ebx, 29, Some("sha"), X86ExposeGroup::Always),
    // Leaf 0x8000_0001 ECX (Phase 1 exposed).
    kept(0x8000_0001, 0, CpuidReg::Ecx, 5, Some("lzcnt"), X86ExposeGroup::Always),
    // Phase 2 test-only opt-in (`FORGE_X86_EXPOSE=avx,avx2,fma`, off by default).
    kept(1, 0, CpuidReg::Ecx, 12, Some("fma"), X86ExposeGroup::Fma),
    kept(1, 0, CpuidReg::Ecx, 26, Some("xsave"), X86ExposeGroup::Avx),
    kept(1, 0, CpuidReg::Ecx, 27, None, X86ExposeGroup::Avx), // osxsave
    kept(1, 0, CpuidReg::Ecx, 28, Some("avx"), X86ExposeGroup::Avx),
    kept(0x0d, 1, CpuidReg::Eax, 0, Some("xsaveopt"), X86ExposeGroup::Avx),
    kept(0x0d, 1, CpuidReg::Eax, 1, Some("xsavec"), X86ExposeGroup::Avx),
    kept(0x0d, 1, CpuidReg::Eax, 3, Some("xsaves"), X86ExposeGroup::Avx),
    kept(7, 0, CpuidReg::Ebx, 5, Some("avx2"), X86ExposeGroup::Avx2),
];

/// Computes the CPUID keep bitmask for `(leaf, subleaf, reg)` from [`X86_KEPT`].
const fn x86_cpuid_keep_mask_for(leaf: u32, subleaf: u32, reg: CpuidReg, expose: X86Expose) -> u32 {
    let mut mask = 0u32;
    let mut i = 0;
    while i < X86_KEPT.len() {
        let e = X86_KEPT[i];
        if e.leaf == leaf && e.subleaf == subleaf && e.reg as u8 == reg as u8 && expose.includes(e.group) {
            mask |= 1u32 << e.bit;
        }
        i += 1;
    }
    mask
}

/// `core::arch::x86_64::__cpuid_count` (`mov {0:r}, rbx; cpuid; xchg {0:r},
/// rbx` with `eax`, `ecx` in and `eax`, `ecx`, `edx` and the scratch
/// register out): the `cpuid` instruction, so vendor, family and cache data
/// are the CPU's. The feature bits are another matter: code behind run-time
/// detection (`is_x86_feature_detected!`, memchr's dispatch) is compiled by
/// Forge, which exposes only 128-bit and scalar extensions lowered natively
/// (see `codegen_x86_intrinsic_call`), while hiding wider/unimplemented
/// features as a hypervisor masks them:
///
/// * leaf 1: `ecx` keeps SSE3, PCLMULQDQ, SSSE3, SSE4.1, SSE4.2, POPCNT, and
///   AES-NI (FMA, XSAVE/OSXSAVE, AVX, F16C, RDRAND, ... are hidden; `edx`,
///   the x86-64 baseline, is untouched);
/// * leaf 7: subleaf 0 `ebx` keeps BMI1, BMI2, and SHA-NI (AVX2, AVX-512*,
///   VAES, VPCLMULQDQ, GFNI, subleaf 1+ SHA-512/SM3/SM4, ... are hidden);
/// * leaf 0x8000_0001: `ecx` keeps LZCNT only.
///
/// Returns false, having written nothing, for another operand shape.
pub(crate) fn codegen_cpuid<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, operands: &[mir::InlineAsmOperand<'tcx>]) -> bool {
    use mir::InlineAsmOperand as Op;
    use rustc_target::asm::{InlineAsmReg, InlineAsmRegOrRegClass, X86InlineAsmReg};
    // Index of eax, ebx (the scratch register class operand), ecx, edx.
    let index = |reg: &InlineAsmRegOrRegClass| match reg {
        InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)) => Some(0),
        InlineAsmRegOrRegClass::RegClass(_) => Some(1),
        InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::cx)) => Some(2),
        InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)) => Some(3),
        _ => None,
    };
    let mut ins: [Option<&Operand<'tcx>>; 4] = [None; 4];
    let mut outs: [Option<mir::Place<'tcx>>; 4] = [None; 4];
    for op in operands {
        let (reg, input, output) = match op {
            Op::In { reg, value } => (reg, Some(value), None),
            Op::Out { reg, place, .. } => (reg, None, *place),
            Op::InOut { reg, in_value, out_place, .. } => (reg, Some(in_value), *out_place),
            _ => return false,
        };
        let Some(k) = index(reg) else { return false };
        if (input.is_some() && ins[k].is_some()) || (output.is_some() && outs[k].is_some()) {
            return false;
        }
        ins[k] = input.or(ins[k]);
        outs[k] = output.or(outs[k]);
    }
    let [Some(leaf), None, Some(sub), None] = ins else { return false };
    let is_u32 = |fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>| fx.layout_of(fx.monomorphize(ty)).size.bytes() == 4;
    if !is_u32(fx, leaf.ty(fx.mir, fx.tcx))
        || !is_u32(fx, sub.ty(fx.mir, fx.tcx))
        || outs.iter().flatten().any(|p| !is_u32(fx, p.ty(fx.mir, fx.tcx).ty))
    {
        return false;
    }
    let leaf = codegen_operand(fx, leaf).load_scalar(fx);
    let sub = codegen_operand(fx, sub).load_scalar(fx);
    let r = fx.lib_call("__forge_x86_cpuid", &[Type::I32, Type::I32], &[Type::I64, Type::I64], &[leaf, sub]);
    let k32 = fx.bcx.iconst(Type::I64, 32);
    let (hi0, hi1) = (fx.bcx.ushr(r[0], k32), fx.bcx.ushr(r[1], k32));
    let [eax, ebx, ecx, edx] = [r[0], hi0, r[1], hi1].map(|v| fx.bcx.int_cast(v, Type::I32, false));
    let is = |fx: &mut FunctionCx<'_, '_, 'tcx>, k: u32| {
        let c = fx.bcx.iconst(Type::I32, k as i64);
        fx.bcx.icmp(IntCC::Eq, leaf, c)
    };
    let (is1, is7, isx) = (is(fx, 1), is(fx, 7), is(fx, 0x8000_0001));
    let zero = fx.bcx.iconst(Type::I32, 0);
    let is_sub0 = fx.bcx.icmp(IntCC::Eq, sub, zero);
    let is7_sub0 = fx.bcx.band(is7, is_sub0);
    let keep = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: Value, bits: u32| {
        let m = fx.bcx.iconst(Type::I32, bits as i64);
        fx.bcx.band(v, m)
    };
    let expose = x86_expose();
    let leaf1_ecx = keep(fx, ecx, x86_cpuid_keep_mask_for(1, 0, CpuidReg::Ecx, expose));
    let leaf7_sub0_ebx = keep(fx, ebx, x86_cpuid_keep_mask_for(7, 0, CpuidReg::Ebx, expose));
    let ext1_ecx = keep(fx, ecx, x86_cpuid_keep_mask_for(0x8000_0001, 0, CpuidReg::Ecx, expose));
    let ecx = fx.bcx.select(is7, zero, ecx);
    let ecx = fx.bcx.select(isx, ext1_ecx, ecx);
    let ecx = fx.bcx.select(is1, leaf1_ecx, ecx);
    let eax = fx.bcx.select(is7, zero, eax);
    let ebx = fx.bcx.select(is7, zero, ebx);
    let ebx = fx.bcx.select(is7_sub0, leaf7_sub0_ebx, ebx);
    let edx = fx.bcx.select(is7, zero, edx);
    for (v, place) in [eax, ebx, ecx, edx].into_iter().zip(outs) {
        if let Some(place) = place {
            let p = crate::base::codegen_place(fx, place);
            p.write_cvalue(fx, CValue::by_val(v, p.layout()));
        }
    }
    true
}

/// Calls an assembled one-instruction helper `__forge_sys_<name>` so the real
/// instruction (with its side effects) runs. `ops` is Intel syntax; `{p}` and
/// `{q}` are the first and second argument registers of the host ABI. Results
/// come back in `rax`.
fn x86_sys_call(fx: &mut FunctionCx<'_, '_, '_>, name: &str, ops: &str, args: &[Value], returns: &[Type]) -> Option<Value> {
    let sym = format!("__forge_sys_{name}");
    if !fx.mcx.asm.iter().any(|(n, _)| *n == sym) {
        let win64 = crate::is_win64(&fx.tcx.sess.target);
        let (p, start, end) = if win64 {
            ("rcx", "\t.seh_endprologue\n", "")
        } else {
            ("rdi", "\t.cfi_startproc\n", "\t.cfi_endproc\n")
        };
        let q = if win64 { "rdx" } else { "rsi" };
        let ops = ops.replace("{p}", p).replace("{q}", q);
        let w = format!("\t.intel_syntax noprefix\n{start}{ops}\tret\n{end}\t.att_syntax prefix\n");
        let text = if win64 {
            format!("\t.section .text${sym},\"xr\"\n\t.linkonce discard\n\t.globl {sym}\n\t.p2align 4\n\t.seh_proc {sym}\n{sym}:\n{w}\n\t.seh_endproc\n")
        } else if fx.tcx.sess.target.is_like_darwin {
            format!("\t.section __TEXT,__text,regular,pure_instructions\n\t.globl _{sym}\n\t.private_extern _{sym}\n\t.weak_definition _{sym}\n\t.p2align 4\n_{sym}:\n{w}")
        } else {
            format!("\t.section .text.{sym},\"axG\",@progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},@function\n\t.p2align 4\n{sym}:\n{w}\t.size {sym}, .-{sym}\n")
        };
        fx.mcx.asm.push((sym.clone(), text));
    }
    let params = vec![Type::PTR; args.len()];
    fx.lib_call(&sym, &params, returns, args).first().copied()
}

fn x86_cpuid_kept_feature_with(name: &str, expose: X86Expose) -> bool {
    X86_KEPT.iter().any(|entry| expose.includes(entry.group) && entry.feature == Some(name))
}

fn x86_cpuid_kept_feature(name: &str) -> bool {
    x86_cpuid_kept_feature_with(name, x86_expose())
}

fn x86_std_detect_kept_mask<'tcx>(tcx: rustc_middle::ty::TyCtxt<'tcx>, detect_mod: rustc_hir::def_id::DefId) -> Option<u128> {
    let feature_did = tcx
        .module_children(detect_mod)
        .iter()
        .find(|child| child.ident.as_str() == "Feature")
        .and_then(|child| child.res.opt_def_id())?;
    let adt = tcx.adt_def(feature_did);
    let mut mask = 0u128;
    for (vid, variant) in adt.variants().iter_enumerated() {
        if x86_cpuid_kept_feature(variant.name.as_str()) {
            let bit = adt.discriminant_for_variant(tcx, vid).val as u32;
            if bit < 128 {
                mask |= 1u128 << bit;
            }
        }
    }
    Some(mask)
}

/// Masks `std::is_x86_feature_detected!` against prebuilt `libstd` so runtime dispatch matches `codegen_cpuid`.
pub(crate) fn codegen_x86_std_detect_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    instance: rustc_middle::ty::Instance<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret_place: CPlace<'tcx>,
    target: Option<forge_ir::Block>,
) -> bool {
    if fx.tcx.sess.target.arch != rustc_target::spec::Arch::X86_64 || crate::is_win64(&fx.tcx.sess.target) {
        return false;
    }
    let did = instance.def_id();
    if did.is_local() || fx.tcx.crate_name(did.krate).as_str() != "std_detect" {
        return false;
    }
    let finish_false = |fx: &mut FunctionCx<'_, '_, 'tcx>| {
        let z = fx.bcx.iconst(Type::I8, 0);
        ret_place.write_cvalue(fx, CValue::by_val(z, ret_place.layout()));
        match target {
            Some(t) => fx.bcx.jump(t, &[]),
            None => fx.bcx.trap(1),
        }
    };
    let parent = fx.tcx.parent(did);
    let parent_path = fx.tcx.def_path(parent).to_string_no_crate_verbose();
    if parent_path == "::detect::arch::x86::__is_feature_detected" {
        if !x86_cpuid_kept_feature(fx.tcx.item_name(did).as_str()) {
            finish_false(fx);
            return true;
        }
        return false;
    }
    let Some(name) = fx.tcx.opt_item_name(did) else { return false };
    let detect_mod = match (parent_path.as_str(), name.as_str()) {
        ("::detect::cache", "test") => fx.tcx.parent(parent),
        ("::detect", "check_for") => parent,
        _ => return false,
    };
    if args.len() != 1 {
        return false;
    }
    let mask = *fx.mcx.x86_detect_kept_mask.get_or_insert_with(|| x86_std_detect_kept_mask(fx.tcx, detect_mod));
    let Some(mask) = mask else { return false };
    let raw = codegen_operand(fx, &args[0].node).load_scalar(fx);
    if let Some(k) = const_int_operand(fx.bcx.func, raw) {
        let bit = if fx.bcx.ty(raw) == Type::I8 { u64::from(k as u8) } else { u64::from(k as u32) };
        if bit >= 128 || (mask & (1u128 << bit)) == 0 {
            finish_false(fx);
            return true;
        }
        return false;
    }
    let bit32 = if fx.bcx.ty(raw) == Type::I32 { raw } else { fx.bcx.int_cast(raw, Type::I32, false) };
    let in_lo = fx.bcx.icmp_imm(IntCC::Ult, bit32, 64);
    let in_hi_lo = fx.bcx.icmp_imm(IntCC::Uge, bit32, 64);
    let in_hi_hi = fx.bcx.icmp_imm(IntCC::Ult, bit32, 128);
    let in_hi = fx.bcx.band(in_hi_lo, in_hi_hi);
    let sh_lo = fx.bcx.int_cast(bit32, Type::I64, false);
    let c64 = fx.bcx.iconst(Type::I64, 64);
    let sh_hi = fx.bcx.isub(sh_lo, c64);
    let lo = fx.bcx.iconst(Type::I64, mask as u64 as i64);
    let hi = fx.bcx.iconst(Type::I64, (mask >> 64) as u64 as i64);
    let lo_shifted = fx.bcx.ushr(lo, sh_lo);
    let hi_shifted = fx.bcx.ushr(hi, sh_hi);
    let lo_bit = fx.bcx.band_imm(lo_shifted, 1);
    let hi_bit = fx.bcx.band_imm(hi_shifted, 1);
    let zero64 = fx.bcx.iconst(Type::I64, 0);
    let sel_hi = fx.bcx.select(in_hi, hi_bit, zero64);
    let kept = fx.bcx.select(in_lo, lo_bit, sel_hi);
    let allowed = fx.bcx.icmp_imm(IntCC::Ne, kept, 0);
    let call_block = fx.bcx.create_block();
    let false_block = fx.bcx.create_block();
    fx.bcx.brif(allowed, call_block, &[], false_block, &[]);
    fx.bcx.seal_block(false_block);
    fx.bcx.switch_to_block(false_block);
    finish_false(fx);
    fx.bcx.seal_block(call_block);
    fx.bcx.switch_to_block(call_block);
    false
}

const GF2P8_LOW_BITS: i64 = 0x0101_0101_0101_0101;

fn gf2p8_shr(fx: &mut FunctionCx<'_, '_, '_>, v: Value, n: i64) -> Value {
    let n = fx.bcx.iconst(Type::I64, n);
    fx.bcx.ushr(v, n)
}

fn gf2p8_shl(fx: &mut FunctionCx<'_, '_, '_>, v: Value, n: i64) -> Value {
    let n = fx.bcx.iconst(Type::I64, n);
    fx.bcx.ishl(v, n)
}

/// The multiplicative inverses in GF(2^8) modulo x^8 + x^4 + x^3 + x + 1,
/// with 0 mapped to 0.
fn gf2p8_inverses() -> [u8; 256] {
    let mul = |mut a: u8, mut b: u8| {
        let mut r = 0;
        while b != 0 {
            if b & 1 != 0 {
                r ^= a;
            }
            a = (a << 1) ^ if a & 0x80 != 0 { 0x1b } else { 0 };
            b >>= 1;
        }
        r
    };
    let mut inv = [0u8; 256];
    for a in 1..=255u8 {
        inv[a as usize] = (1..=255u8).find(|&b| mul(a, b) == 1).unwrap();
    }
    inv
}

/// GF(2^8) products of the eight bytes of `a` and `b`.
fn gf2p8_mul(fx: &mut FunctionCx<'_, '_, '_>, mut a: Value, b: Value) -> Value {
    let mut acc = fx.bcx.iconst(Type::I64, 0);
    for i in 0..8 {
        let bits = gf2p8_shr(fx, b, i);
        let bits = fx.bcx.band_imm(bits, GF2P8_LOW_BITS);
        let mask = fx.bcx.imul_imm(bits, 0xff);
        let term = fx.bcx.band(a, mask);
        acc = fx.bcx.bxor(acc, term);
        if i < 7 {
            // a *= x, reducing the bytes that overflow.
            let high = fx.bcx.band_imm(a, 0x8080_8080_8080_8080u64 as i64);
            let low = fx.bcx.band_imm(a, 0x7f7f_7f7f_7f7f_7f7f);
            let low = gf2p8_shl(fx, low, 1);
            let carry = gf2p8_shr(fx, high, 7);
            let reduce = fx.bcx.imul_imm(carry, 0x1b);
            a = fx.bcx.bxor(low, reduce);
        }
    }
    acc
}

/// The affine transform of the eight bytes of `x` by the bit matrix `m`:
/// bit `i` of a result byte is the parity of `x & m.byte[7 - i]`, XOR bit
/// `i` of `imm` (already copied into every byte).
fn gf2p8_affine(fx: &mut FunctionCx<'_, '_, '_>, x: Value, m: Value, imm: Value) -> Value {
    let mut acc = imm;
    for i in 0..8 {
        let row = gf2p8_shr(fx, m, 8 * (7 - i));
        let row = fx.bcx.band_imm(row, 0xff);
        let row = fx.bcx.imul_imm(row, GF2P8_LOW_BITS);
        let mut t = fx.bcx.band(x, row);
        for s in [4, 2, 1] {
            let folded = gf2p8_shr(fx, t, s);
            t = fx.bcx.bxor(t, folded);
        }
        let parity = fx.bcx.band_imm(t, GF2P8_LOW_BITS);
        let bit = gf2p8_shl(fx, parity, i);
        acc = fx.bcx.bxor(acc, bit);
    }
    acc
}

/// GFNI (`vgf2p8mulb`, `vgf2p8affineqb` and `vgf2p8affineinvqb` of every
/// width): each 64-bit lane is computed eight bytes at a time.
fn codegen_x86_gfni<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    enum GfniOp {
        Mul,
        Affine { inverse: bool },
    }
    let op = match rest {
        "vgf2p8mulb.128" | "vgf2p8mulb.256" | "vgf2p8mulb.512" => GfniOp::Mul,
        "vgf2p8affineqb.128" | "vgf2p8affineqb.256" | "vgf2p8affineqb.512" => GfniOp::Affine { inverse: false },
        "vgf2p8affineinvqb.128" | "vgf2p8affineinvqb.256" | "vgf2p8affineinvqb.512" => {
            GfniOp::Affine { inverse: true }
        }
        _ => return false,
    };
    let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
    let (px, py) = (mem(fx, x), mem(fx, y));
    let imm = match op {
        GfniOp::Mul => None,
        GfniOp::Affine { .. } => {
            let imm = codegen_operand(fx, &args[2].node).load_scalar(fx);
            let imm = fx.bcx.int_cast(imm, Type::I64, false);
            let imm = fx.bcx.band_imm(imm, 0xff);
            Some(fx.bcx.imul_imm(imm, GF2P8_LOW_BITS))
        }
    };
    let inverses = matches!(op, GfniOp::Affine { inverse: true }).then(|| {
        let name = "__forge_x86_gf2p8_inv";
        let id = match fx.mcx.module.decls.data_by_name(name) {
            Some(id) => id,
            None => {
                let id = fx.mcx.module.declare_data(name, forge_ir::Linkage::Local, forge_ir::DataKind::ReadOnly);
                fx.mcx.module.decls.define_data(id, 1, gf2p8_inverses().to_vec(), Vec::new());
                id
            }
        };
        fx.symbol_addr(forge_ir::Symbol::Data(id))
    });
    // The result may share memory with an operand: store after all reads.
    let mut out = Vec::new();
    for offset in (0..ret.layout().size.bytes() as i64).step_by(8) {
        let mut a = px.offset_i64(fx, offset).load(fx, Type::I64, MemFlags::default());
        let b = py.offset_i64(fx, offset).load(fx, Type::I64, MemFlags::default());
        let r = match imm {
            None => gf2p8_mul(fx, a, b),
            Some(imm) => {
                if let Some(table) = inverses {
                    let mut inv = fx.bcx.iconst(Type::I64, 0);
                    for k in 0..8 {
                        let byte = gf2p8_shr(fx, a, 8 * k);
                        let byte = fx.bcx.int_cast(byte, Type::I8, false);
                        let v = aes_sub_byte(fx, table, byte);
                        let v = fx.bcx.int_cast(v, Type::I64, false);
                        let v = gf2p8_shl(fx, v, 8 * k);
                        inv = fx.bcx.bor(inv, v);
                    }
                    a = inv;
                }
                gf2p8_affine(fx, a, b, imm)
            }
        };
        out.push(r);
    }
    let d = dest(fx, ret);
    for (i, r) in out.into_iter().enumerate() {
        d.ptr.offset_i64(fx, 8 * i as i64).store(fx, r, MemFlags::default());
    }
    finish_dest(fx, d);
    true
}

/// VNNI dot products (`vpdp{b,w}{ss,su,us,uu}d[s]` of every width): dword
/// `i` of the result is `src[i]` plus the products of the four bytes (or two
/// words) of dword `i` of `a` and `b`, with the signedness of each operand
/// given by `form`. The `s` forms saturate the exact sum to a signed dword,
/// or to an unsigned one when both operands are unsigned.
fn codegen_x86_vnni<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    form: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    let Some((op, width)) = form.split_once('.') else {
        return false;
    };
    if !matches!(width, "128" | "256" | "512")
        || !matches!(
            op,
            "busd"
                | "busds"
                | "wssd"
                | "wssds"
                | "bssd"
                | "bssds"
                | "bsud"
                | "bsuds"
                | "buud"
                | "buuds"
                | "wsud"
                | "wsuds"
                | "wusd"
                | "wusds"
                | "wuud"
                | "wuuds"
        )
    {
        return false;
    }
    let f = op.as_bytes();
    let (elem, per) = if f[0] == b'w' { (Type::I16, 2) } else { (Type::I8, 4) };
    let (a_signed, b_signed) = (f[1] == b's', f[2] == b's');
    let saturate = op.ends_with("ds");
    let unsigned = !a_signed && !b_signed;
    let src = codegen_operand(fx, &args[0].node);
    let (x, y) = (codegen_operand(fx, &args[1].node), codegen_operand(fx, &args[2].node));
    let (ps, px, py) = (mem(fx, src), mem(fx, x), mem(fx, y));
    let width = elem.bytes() as i64;
    // The result may share memory with an operand: store after all reads.
    let mut out = Vec::new();
    for lane in 0..ret.layout().size.bytes() as i64 / 4 {
        let acc = ps.offset_i64(fx, 4 * lane).load(fx, Type::I32, MemFlags::default());
        let mut sum = fx.bcx.int_cast(acc, Type::I64, !unsigned);
        for k in 0..per {
            let offset = 4 * lane + width * k;
            let a = px.offset_i64(fx, offset).load(fx, elem, MemFlags::default());
            let b = py.offset_i64(fx, offset).load(fx, elem, MemFlags::default());
            let a = fx.bcx.int_cast(a, Type::I64, a_signed);
            let b = fx.bcx.int_cast(b, Type::I64, b_signed);
            let p = fx.bcx.imul(a, b);
            sum = fx.bcx.iadd(sum, p);
        }
        if saturate {
            let (min, max) = if unsigned { (0, u32::MAX as i64) } else { (i32::MIN as i64, i32::MAX as i64) };
            let (min, max) = (fx.bcx.iconst(Type::I64, min), fx.bcx.iconst(Type::I64, max));
            sum = fx.bcx.binary(BinaryOp::Smax, sum, min);
            sum = fx.bcx.binary(BinaryOp::Smin, sum, max);
        }
        out.push(fx.bcx.int_cast(sum, Type::I32, false));
    }
    let d = dest(fx, ret);
    for (i, r) in out.into_iter().enumerate() {
        d.ptr.offset_i64(fx, 4 * i as i64).store(fx, r, MemFlags::default());
    }
    finish_dest(fx, d);
    true
}

/// The f32 bits of the binary16 value in the low 16 bits of `h` (an i32):
/// exact, with subnormals normalized and NaN payloads kept.
fn f16_bits_to_f32_bits(fx: &mut FunctionCx<'_, '_, '_>, h: Value) -> Value {
    let i32c = |fx: &mut FunctionCx<'_, '_, '_>, v: i64| fx.bcx.iconst(Type::I32, v);
    let sign = fx.bcx.band_imm(h, 0x8000);
    let sixteen = i32c(fx, 16);
    let sign = fx.bcx.ishl(sign, sixteen);
    let mag = fx.bcx.band_imm(h, 0x7fff);
    let thirteen = i32c(fx, 13);
    let shifted = fx.bcx.ishl(mag, thirteen);
    // Normal: rebias the exponent from 15 to 127.
    let normal = fx.bcx.iadd_imm(shifted, 112 << 23);
    // Infinity or NaN: all-ones exponent, payload moved up, and a signaling
    // NaN quieted as `vcvtph2ps` does.
    let m = fx.bcx.band_imm(h, 0x3ff);
    let payload = fx.bcx.ishl(m, thirteen);
    let inf = i32c(fx, 0x7f80_0000);
    let special = fx.bcx.bor(payload, inf);
    let quiet_bit = i32c(fx, 0x0040_0000);
    let quiet = fx.bcx.bor(special, quiet_bit);
    let is_nan = fx.bcx.icmp_imm(IntCC::Ugt, mag, 0x7c00);
    let special = fx.bcx.select(is_nan, quiet, special);
    // Subnormal (m * 2^-24): with the leading one at bit p, the exponent is
    // p + 103 and the rest of `m` moves up by 23 - p.
    let lz = fx.bcx.unary(UnaryOp::Clz, Type::I32, m);
    let (c31, c23) = (i32c(fx, 31), i32c(fx, 23));
    let p = fx.bcx.isub(c31, lz);
    let exp = fx.bcx.iadd_imm(p, 103);
    let exp = fx.bcx.ishl(exp, c23);
    let up = fx.bcx.isub(c23, p);
    let frac = fx.bcx.ishl(m, up);
    let frac = fx.bcx.band_imm(frac, 0x7f_ffff);
    let sub = fx.bcx.bor(exp, frac);
    let is_special = fx.bcx.icmp_imm(IntCC::Uge, mag, 0x7c00);
    let is_sub = fx.bcx.icmp_imm(IntCC::Ult, mag, 0x400);
    let is_zero = fx.bcx.icmp_imm(IntCC::Eq, mag, 0);
    let zero = i32c(fx, 0);
    let r = fx.bcx.select(is_special, special, normal);
    let r = fx.bcx.select(is_sub, sub, r);
    let r = fx.bcx.select(is_zero, zero, r);
    fx.bcx.bor(r, sign)
}

/// The bf16 bits (low 16 bits of an i32) of the f32 bits `x`, as
/// `vcvtneps2bf16` rounds: to nearest even, with zero and subnormal inputs
/// flushed to a signed zero and NaNs truncated and quieted.
fn f32_bits_to_bf16_bits(fx: &mut FunctionCx<'_, '_, '_>, x: Value) -> Value {
    let sixteen = fx.bcx.iconst(Type::I32, 16);
    let high = fx.bcx.ushr(x, sixteen);
    let lsb = fx.bcx.band_imm(high, 1);
    let bias = fx.bcx.iadd_imm(lsb, 0x7fff);
    let rounded = fx.bcx.iadd(x, bias);
    let rounded = fx.bcx.ushr(rounded, sixteen);
    let quiet_bit = fx.bcx.iconst(Type::I32, 0x40);
    let quiet = fx.bcx.bor(high, quiet_bit);
    let signed_zero = fx.bcx.band_imm(high, 0x8000);
    let mag = fx.bcx.band_imm(x, 0x7fff_ffff);
    let is_nan = fx.bcx.icmp_imm(IntCC::Ugt, mag, 0x7f80_0000);
    let is_inf = fx.bcx.icmp_imm(IntCC::Eq, mag, 0x7f80_0000);
    let is_small = fx.bcx.icmp_imm(IntCC::Ult, mag, 0x0080_0000);
    let r = fx.bcx.select(is_inf, high, rounded);
    let r = fx.bcx.select(is_nan, quiet, r);
    fx.bcx.select(is_small, signed_zero, r)
}

/// The f32 bits `x` with a subnormal value replaced by a zero of the same sign.
fn f32_bits_flush_denormal(fx: &mut FunctionCx<'_, '_, '_>, x: Value) -> Value {
    let exp = fx.bcx.band_imm(x, 0x7f80_0000);
    let is_denormal = fx.bcx.icmp_imm(IntCC::Eq, exp, 0);
    let signed_zero = fx.bcx.band_imm(x, i32::MIN as i64);
    fx.bcx.select(is_denormal, signed_zero, x)
}

/// AVX-NE-CONVERT: `vbcstne{bf16,sh}2ps` and `vcvtne{e,o}{bf16,ph}2ps` read
/// bf16/f16 elements from memory (one broadcast element, or the even or odd
/// elements) and widen them to f32; `vcvtneps2bf16` narrows f32 lanes to
/// bf16 in the low half of the result and zeroes the rest.
fn codegen_x86_avx_ne_convert<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    enum WidenKind {
        Broadcast,
        Even,
        Odd,
    }
    enum AvxNeOp {
        NarrowBf16,
        Widen { half: bool, kind: WidenKind },
    }
    let op = match rest {
        "vcvtneps2bf16128" | "vcvtneps2bf16256" => AvxNeOp::NarrowBf16,
        "vbcstnebf162ps128" | "vbcstnebf162ps256" => AvxNeOp::Widen { half: false, kind: WidenKind::Broadcast },
        "vbcstnesh2ps128" | "vbcstnesh2ps256" => AvxNeOp::Widen { half: true, kind: WidenKind::Broadcast },
        "vcvtneebf162ps128" | "vcvtneebf162ps256" => AvxNeOp::Widen { half: false, kind: WidenKind::Even },
        "vcvtneeph2ps128" | "vcvtneeph2ps256" => AvxNeOp::Widen { half: true, kind: WidenKind::Even },
        "vcvtneobf162ps128" | "vcvtneobf162ps256" => AvxNeOp::Widen { half: false, kind: WidenKind::Odd },
        "vcvtneoph2ps128" | "vcvtneoph2ps256" => AvxNeOp::Widen { half: true, kind: WidenKind::Odd },
        _ => return false,
    };
    let size = ret.layout().size.bytes() as i64;
    let mut out = Vec::new();
    match op {
        AvxNeOp::NarrowBf16 => {
            let x = codegen_operand(fx, &args[0].node);
            let px = mem(fx, x);
            let lanes = x.layout().size.bytes() as i64 / 4;
            for i in 0..lanes {
                let v = px.offset_i64(fx, 4 * i).load(fx, Type::I32, MemFlags::default());
                let h = f32_bits_to_bf16_bits(fx, v);
                out.push(fx.bcx.int_cast(h, Type::I16, false));
            }
            let zero = fx.bcx.iconst(Type::I16, 0);
            out.resize((size / 2) as usize, zero);
        }
        AvxNeOp::Widen { half, kind } => {
            let addr = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let src = Pointer::new(addr);
            let offset = |i: i64| match kind {
                WidenKind::Broadcast => 0,
                WidenKind::Even => 4 * i,
                WidenKind::Odd => 4 * i + 2,
            };
            for i in 0..size / 4 {
                let h = src.offset_i64(fx, offset(i)).load(fx, Type::I16, MemFlags::default());
                let h = fx.bcx.int_cast(h, Type::I32, false);
                out.push(if half {
                    f16_bits_to_f32_bits(fx, h)
                } else {
                    let sixteen = fx.bcx.iconst(Type::I32, 16);
                    fx.bcx.ishl(h, sixteen)
                });
            }
        }
    }
    let d = dest(fx, ret);
    let step = size / out.len() as i64;
    for (i, v) in out.into_iter().enumerate() {
        d.ptr.offset_i64(fx, step * i as i64).store(fx, v, MemFlags::default());
    }
    finish_dest(fx, d);
    true
}

/// AVX512-BF16: `cvtne2ps2bf16` (the bf16 of the second operand in the low
/// half of the result, of the first in the high half), `cvtneps2bf16` (the
/// 128-bit form is merge-masked and zeroes the upper half) and `dpbf16ps`.
fn codegen_x86_avx512_bf16<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    form: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    enum Bf16Op {
        DotProduct,
        CvtNe2,
        CvtNe { masked: bool },
    }
    let op = match form {
        "dpbf16ps.128" | "dpbf16ps.256" | "dpbf16ps.512" => Bf16Op::DotProduct,
        "cvtne2ps2bf16.128" | "cvtne2ps2bf16.256" | "cvtne2ps2bf16.512" => Bf16Op::CvtNe2,
        "mask.cvtneps2bf16.128" => Bf16Op::CvtNe { masked: true },
        "cvtneps2bf16.256" | "cvtneps2bf16.512" => Bf16Op::CvtNe { masked: false },
        _ => return false,
    };
    let size = ret.layout().size.bytes() as i64;
    let operands: Vec<_> = args.iter().map(|a| codegen_operand(fx, &a.node)).collect();
    let mut out = Vec::new();
    match op {
        Bf16Op::DotProduct => {
            // Per lane: acc += a[2i+1] * b[2i+1], then acc += a[2i] * b[2i], each a
            // fused multiply-add rounded to nearest even with denormal inputs read
            // as zero and tiny results flushed to zero. The bf16 product is exact
            // in f64, and f64 has more than 2 * 24 + 2 bits, so rounding the f64
            // sum to f32 is the single rounding of the fused operation.
            let (pacc, pa, pb) = (mem(fx, operands[0]), mem(fx, operands[1]), mem(fx, operands[2]));
            let widen = |fx: &mut FunctionCx<'_, '_, '_>, bits: Value| {
                let bits = f32_bits_flush_denormal(fx, bits);
                let f = fx.bitcast_to(bits, Type::F32);
                fx.bcx.unary(UnaryOp::FPromote, Type::F64, f)
            };
            for i in 0..size / 4 {
                let mut acc = pacc.offset_i64(fx, 4 * i).load(fx, Type::I32, MemFlags::default());
                for half in [1, 0] {
                    let off = 4 * i + 2 * half;
                    let mut factors = [pa, pb].map(|p| p.offset_i64(fx, off).load(fx, Type::I16, MemFlags::default()));
                    for f in &mut factors {
                        let w = fx.bcx.int_cast(*f, Type::I32, false);
                        let sixteen = fx.bcx.iconst(Type::I32, 16);
                        let bits = fx.bcx.ishl(w, sixteen);
                        *f = widen(fx, bits);
                    }
                    let product = fx.bcx.binary(BinaryOp::Fmul, factors[0], factors[1]);
                    let wide_acc = widen(fx, acc);
                    // Put `product` first so source NaN precedence matches Intel SDM Table 5-4.
                    let sum = fx.bcx.binary(BinaryOp::Fadd, product, wide_acc);
                    // x86 detects tininess after rounding: below this bound the sum
                    // rounds (with an unbounded exponent) to less than 2^-126.
                    let sum_bits = fx.bitcast_to(sum, Type::I64);
                    let mag = fx.bcx.band_imm(sum_bits, i64::MAX);
                    let tiny = fx.bcx.icmp_imm(IntCC::Ult, mag, (2f64.powi(-126) - 2f64.powi(-151)).to_bits() as i64);
                    let narrow = fx.bcx.unary(UnaryOp::FDemote, Type::F32, sum);
                    let narrow = fx.bitcast_to(narrow, Type::I32);
                    let signed_zero = fx.bcx.band_imm(narrow, i32::MIN as i64);
                    acc = fx.bcx.select(tiny, signed_zero, narrow);
                }
                out.push(acc);
            }
        }
        Bf16Op::CvtNe2 | Bf16Op::CvtNe { .. } => {
            // The f32 sources of the result words, in order.
            let mut sources = Vec::new();
            let first: &[usize] = if matches!(op, Bf16Op::CvtNe2) { &[1, 0] } else { &[0] };
            for &k in first {
                let p = mem(fx, operands[k]);
                for i in 0..operands[k].layout().size.bytes() as i64 / 4 {
                    sources.push(p.offset_i64(fx, 4 * i));
                }
            }
            // `mask.cvtneps2bf16.128(a, src, k)` keeps `src` words where `k` is clear.
            let merge = matches!(op, Bf16Op::CvtNe { masked: true })
                .then(|| (mem(fx, operands[1]), operands[2].load_scalar(fx)));
            for (i, p) in sources.into_iter().enumerate() {
                let x = p.load(fx, Type::I32, MemFlags::default());
                let h = f32_bits_to_bf16_bits(fx, x);
                let mut h = fx.bcx.int_cast(h, Type::I16, false);
                if let Some((src, k)) = merge {
                    let old = src.offset_i64(fx, 2 * i as i64).load(fx, Type::I16, MemFlags::default());
                    let k = fx.bcx.int_cast(k, Type::I32, false);
                    let shift = fx.bcx.iconst(Type::I32, i as i64);
                    let bit = fx.bcx.ushr(k, shift);
                    let bit = fx.bcx.band_imm(bit, 1);
                    let keep = fx.bcx.icmp_imm(IntCC::Eq, bit, 0);
                    h = fx.bcx.select(keep, old, h);
                }
                out.push(h);
            }
            let zero = fx.bcx.iconst(Type::I16, 0);
            out.resize((size / 2) as usize, zero);
        }
    }
    let d = dest(fx, ret);
    let step = size / out.len() as i64;
    for (i, v) in out.into_iter().enumerate() {
        d.ptr.offset_i64(fx, step * i as i64).store(fx, v, MemFlags::default());
    }
    finish_dest(fx, d);
    true
}

/// The AES S-box (or its inverse): the multiplicative inverse in GF(2^8)
/// followed by the affine transform.
fn aes_sbox(inverse: bool) -> [u8; 256] {
    let mut sbox = [0u8; 256];
    sbox[0] = 0x63;
    let (mut p, mut q) = (1u8, 1u8);
    loop {
        // p *= 3 and q /= 3 in GF(2^8); q is then the inverse of p.
        p = p ^ (p << 1) ^ if p & 0x80 != 0 { 0x1b } else { 0 };
        q ^= q << 1;
        q ^= q << 2;
        q ^= q << 4;
        if q & 0x80 != 0 {
            q ^= 0x09;
        }
        sbox[p as usize] = q ^ q.rotate_left(1) ^ q.rotate_left(2) ^ q.rotate_left(3) ^ q.rotate_left(4) ^ 0x63;
        if p == 1 {
            break;
        }
    }
    if !inverse {
        return sbox;
    }
    let mut inv = [0u8; 256];
    for (i, &s) in sbox.iter().enumerate() {
        inv[s as usize] = i as u8;
    }
    inv
}

fn aes_table(fx: &mut FunctionCx<'_, '_, '_>, inverse: bool) -> Value {
    let name = if inverse { "__forge_x86_aes_inv_sbox" } else { "__forge_x86_aes_sbox" };
    let id = match fx.mcx.module.decls.data_by_name(name) {
        Some(id) => id,
        None => {
            let id = fx.mcx.module.declare_data(name, forge_ir::Linkage::Local, forge_ir::DataKind::ReadOnly);
            fx.mcx.module.decls.define_data(id, 1, aes_sbox(inverse).to_vec(), Vec::new());
            id
        }
    };
    fx.symbol_addr(forge_ir::Symbol::Data(id))
}

fn aes_sub_byte(fx: &mut FunctionCx<'_, '_, '_>, table: Value, b: Value) -> Value {
    let ptr = fx.ptr_ty();
    let idx = fx.bcx.int_cast(b, ptr, false);
    let addr = fx.bcx.iadd(table, idx);
    fx.bcx.load(Type::I8, MemFlags::NOTRAP, addr, 0)
}

/// Substitutes each byte of an `i32` word.
fn aes_sub_word(fx: &mut FunctionCx<'_, '_, '_>, table: Value, w: Value) -> Value {
    let mut out = fx.bcx.iconst(Type::I32, 0);
    for r in 0..4 {
        let sh = fx.bcx.iconst(Type::I32, 8 * r);
        let b = fx.bcx.ushr(w, sh);
        let b = fx.bcx.int_cast(b, Type::I8, false);
        let b = aes_sub_byte(fx, table, b);
        let b = fx.bcx.int_cast(b, Type::I32, false);
        let b = fx.bcx.ishl(b, sh);
        out = fx.bcx.bor(out, b);
    }
    out
}

/// Multiplies each byte of a word by 2 in GF(2^8).
fn aes_xtime(fx: &mut FunctionCx<'_, '_, '_>, w: Value) -> Value {
    let low = fx.bcx.band_imm(w, 0x7f7f_7f7f);
    let one = fx.bcx.iconst(Type::I32, 1);
    let doubled = fx.bcx.ishl(low, one);
    let high = fx.bcx.band_imm(w, 0x8080_8080);
    let seven = fx.bcx.iconst(Type::I32, 7);
    let high = fx.bcx.ushr(high, seven);
    let reduce = fx.bcx.imul_imm(high, 0x1b);
    fx.bcx.bxor(doubled, reduce)
}

fn aes_rotr(fx: &mut FunctionCx<'_, '_, '_>, w: Value, bits: i64) -> Value {
    let n = fx.bcx.iconst(Type::I32, bits);
    fx.bcx.binary(BinaryOp::Rotr, w, n)
}

/// MixColumns of one column: byte i becomes 2*a[i] ^ 3*a[i+1] ^ a[i+2] ^ a[i+3].
fn aes_mix_column(fx: &mut FunctionCx<'_, '_, '_>, w: Value) -> Value {
    let (w1, w2, w3) = (aes_rotr(fx, w, 8), aes_rotr(fx, w, 16), aes_rotr(fx, w, 24));
    let sum = fx.bcx.bxor(w, w1);
    let t = aes_xtime(fx, sum);
    let t = fx.bcx.bxor(t, w1);
    let t = fx.bcx.bxor(t, w2);
    fx.bcx.bxor(t, w3)
}

/// InvMixColumns of one column (coefficients 14, 11, 13, 9): MixColumns after
/// adding 4 * (a[i] ^ a[i+2]) to each byte.
fn aes_inv_mix_column(fx: &mut FunctionCx<'_, '_, '_>, w: Value) -> Value {
    let w2 = aes_rotr(fx, w, 16);
    let d = fx.bcx.bxor(w, w2);
    let d = aes_xtime(fx, d);
    let d = aes_xtime(fx, d);
    let w = fx.bcx.bxor(w, d);
    aes_mix_column(fx, w)
}

fn codegen_x86_aes<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    base: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) {
    let x = codegen_operand(fx, &args[0].node);
    if base == "aeskeygenassist" {
        let imm = codegen_operand(fx, &args[1].node).load_scalar(fx);
        if is_x86_64(fx)
            && let Some(c) = const_int_operand(fx.bcx.func, imm)
            && let Some(vt) = vec_ty(fx, ret.layout().ty)
            && vt.bytes == 16
        {
            let a = load_v(fx, x, vt);
            let name = format!("__forge_x86_aeskeygenassist_{}", c as u8);
            let r = fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0];
            store_v(fx, ret, r, vt);
            return;
        }
        // [SubWord(X1), RotWord(SubWord(X1)) ^ rcon, SubWord(X3), RotWord(SubWord(X3)) ^ rcon]
        // where X1 and X3 are dwords 1 and 3 and RotWord rotates right by 8 bits.
        let px = mem(fx, x);
        let d = dest(fx, ret);
        let rcon = fx.bcx.int_cast(imm, Type::I32, false);
        let table = aes_table(fx, false);
        for (src, dst) in [(4, 0), (12, 8)] {
            let w = px.offset_i64(fx, src).load(fx, Type::I32, MemFlags::default());
            let sub = aes_sub_word(fx, table, w);
            let rot = aes_rotr(fx, sub, 8);
            let rot = fx.bcx.bxor(rot, rcon);
            d.ptr.offset_i64(fx, dst).store(fx, sub, MemFlags::default());
            d.ptr.offset_i64(fx, dst + 4).store(fx, rot, MemFlags::default());
        }
        finish_dest(fx, d);
        return;
    }
    if is_x86_64(fx) {
        let name = format!("__forge_x86_{base}");
        if base == "aesimc" {
            if let Some(vt) = vec_ty(fx, ret.layout().ty)
                && vt.bytes == 16
            {
                let a = load_v(fx, x, vt);
                let r = fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0];
                store_v(fx, ret, r, vt);
            } else {
                let chunks = ret.layout().size.bytes() / 16;
                let xs = load_chunks(fx, x, chunks);
                let out: Vec<Value> = xs
                    .into_iter()
                    .map(|a| fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0])
                    .collect();
                store_chunks(fx, ret, &out);
            }
            return;
        }
        let k = codegen_operand(fx, &args[1].node);
        if let Some(vt) = vec_ty(fx, ret.layout().ty)
            && vt.bytes == 16
        {
            let (a, b) = (load_v(fx, x, vt), load_v(fx, k, vt));
            let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
            store_v(fx, ret, r, vt);
        } else {
            let chunks = ret.layout().size.bytes() / 16;
            let (xs, ks) = (load_chunks(fx, x, chunks), load_chunks(fx, k, chunks));
            let out: Vec<Value> = xs
                .into_iter()
                .zip(ks)
                .map(|(a, b)| fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0])
                .collect();
            store_chunks(fx, ret, &out);
        }
        return;
    }
    let px = mem(fx, x);
    let size = ret.layout().size.bytes() as i64;
    let d = dest(fx, ret);
    let inverse = matches!(base, "aesdec" | "aesdeclast" | "aesimc");
    let last = matches!(base, "aesenclast" | "aesdeclast");
    let key = if base == "aesimc" {
        None
    } else {
        let k = codegen_operand(fx, &args[1].node);
        Some(mem(fx, k))
    };
    let table = if base == "aesimc" { None } else { Some(aes_table(fx, inverse)) };
    for block in (0..size).step_by(16) {
        // The result may share memory with an operand: store after all reads.
        let mut words = Vec::with_capacity(4);
        for col in 0..4i64 {
            let w = if let Some(table) = table {
                // (Inv)ShiftRows rotates row r by r columns; it commutes with SubBytes.
                let mut w = fx.bcx.iconst(Type::I32, 0);
                for row in 0..4i64 {
                    let src_col = if inverse { (col + 4 - row) % 4 } else { (col + row) % 4 };
                    let b = px.offset_i64(fx, block + 4 * src_col + row).load(fx, Type::I8, MemFlags::default());
                    let b = aes_sub_byte(fx, table, b);
                    let b = fx.bcx.int_cast(b, Type::I32, false);
                    let sh = fx.bcx.iconst(Type::I32, 8 * row);
                    let b = fx.bcx.ishl(b, sh);
                    w = fx.bcx.bor(w, b);
                }
                w
            } else {
                px.offset_i64(fx, block + 4 * col).load(fx, Type::I32, MemFlags::default())
            };
            let mut w = match (last, inverse) {
                (true, _) => w,
                (false, false) => aes_mix_column(fx, w),
                (false, true) => aes_inv_mix_column(fx, w),
            };
            if let Some(key) = key {
                let k = key.offset_i64(fx, block + 4 * col).load(fx, Type::I32, MemFlags::default());
                w = fx.bcx.bxor(w, k);
            }
            words.push(w);
        }
        for (col, w) in words.into_iter().enumerate() {
            d.ptr.offset_i64(fx, block + 4 * col as i64).store(fx, w, MemFlags::default());
        }
    }
    finish_dest(fx, d);
}

fn sha_rotl(fx: &mut FunctionCx<'_, '_, '_>, v: Value, n: i64) -> Value {
    let n = fx.bcx.iconst(Type::I32, n);
    fx.bcx.binary(BinaryOp::Rotl, v, n)
}

fn sha_rotr(fx: &mut FunctionCx<'_, '_, '_>, v: Value, n: i64) -> Value {
    let n = fx.bcx.iconst(Type::I32, n);
    fx.bcx.binary(BinaryOp::Rotr, v, n)
}

/// `(x ror a) ^ (x ror b) ^ (x ror c)` on an i64, or `x >> c` for the last
/// term if `shift`.
fn sha512_sigma(fx: &mut FunctionCx<'_, '_, '_>, x: Value, [a, b, c]: [i64; 3], shift: bool) -> Value {
    let rotr = |fx: &mut FunctionCx<'_, '_, '_>, n: i64| {
        let n = fx.bcx.iconst(Type::I64, n);
        fx.bcx.binary(BinaryOp::Rotr, x, n)
    };
    let (ra, rb) = (rotr(fx, a), rotr(fx, b));
    let rc = if shift {
        let n = fx.bcx.iconst(Type::I64, c);
        fx.bcx.ushr(x, n)
    } else {
        rotr(fx, c)
    };
    let r = fx.bcx.bxor(ra, rb);
    fx.bcx.bxor(r, rc)
}

/// SHA512 (`vsha512msg1`, `vsha512msg2`, `vsha512rnds2`) on the 64-bit words
/// of the operands, as in the SDM pseudo-code.
fn codegen_x86_sha512<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, rest: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let words = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| {
        let v = codegen_operand(fx, &args[i].node);
        let n = v.layout().size.bytes() as i64 / 8;
        let p = mem(fx, v);
        (0..n).map(|j| p.offset_i64(fx, 8 * j).load(fx, Type::I64, MemFlags::default())).collect::<Vec<_>>()
    };
    let (x, y) = (words(fx, 0), words(fx, 1));
    let out: Vec<Value> = match rest {
        "vsha512msg1" => {
            // w[i] + s0(w[i + 1]), with w[4] the low qword of the second operand.
            let next = [x[1], x[2], x[3], y[0]];
            (0..4)
                .map(|i| {
                    let s = sha512_sigma(fx, next[i], [1, 8, 7], true);
                    fx.bcx.iadd(x[i], s)
                })
                .collect()
        }
        "vsha512msg2" => {
            // w[16 + i] = x[i] + s1(w[14 + i]), with w[14], w[15] from the second operand.
            let mut w = vec![y[2], y[3]];
            for i in 0..4 {
                let s = sha512_sigma(fx, w[i], [19, 61, 6], true);
                w.push(fx.bcx.iadd(x[i], s));
            }
            w.split_off(2)
        }
        _ => {
            let wk = words(fx, 2);
            let ones = fx.bcx.iconst(Type::I64, -1);
            let [mut a, mut b, mut e, mut f] = [y[3], y[2], y[1], y[0]];
            let [mut c, mut d, mut g, mut h] = [x[3], x[2], x[1], x[0]];
            for &k in &wk[..2] {
                // t1 = CH(e, f, g) + SIGMA1(e) + wk + h
                let ef = fx.bcx.band(e, f);
                let not_e = fx.bcx.bxor(e, ones);
                let ge = fx.bcx.band(g, not_e);
                let ch = fx.bcx.bxor(ef, ge);
                let s1 = sha512_sigma(fx, e, [14, 18, 41], false);
                let t1 = fx.bcx.iadd(ch, s1);
                let t1 = fx.bcx.iadd(t1, k);
                let t1 = fx.bcx.iadd(t1, h);
                // t2 = MAJ(a, b, c) + SIGMA0(a)
                let ab = fx.bcx.band(a, b);
                let ac = fx.bcx.band(a, c);
                let bc = fx.bcx.band(b, c);
                let maj = fx.bcx.bxor(ab, ac);
                let maj = fx.bcx.bxor(maj, bc);
                let s0 = sha512_sigma(fx, a, [28, 34, 39], false);
                let t2 = fx.bcx.iadd(maj, s0);
                let new_a = fx.bcx.iadd(t1, t2);
                let new_e = fx.bcx.iadd(t1, d);
                (h, g, f, e, d, c, b, a) = (g, f, e, new_e, c, b, a, new_a);
            }
            vec![f, e, b, a]
        }
    };
    let d = dest(fx, ret);
    for (i, v) in out.into_iter().enumerate() {
        d.ptr.offset_i64(fx, 8 * i as i64).store(fx, v, MemFlags::default());
    }
    finish_dest(fx, d);
}

/// The SM4 S-box (GB/T 32907-2016).
#[rustfmt::skip]
const SM4_SBOX: [u8; 256] = [
    0xd6, 0x90, 0xe9, 0xfe, 0xcc, 0xe1, 0x3d, 0xb7, 0x16, 0xb6, 0x14, 0xc2, 0x28, 0xfb, 0x2c, 0x05,
    0x2b, 0x67, 0x9a, 0x76, 0x2a, 0xbe, 0x04, 0xc3, 0xaa, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
    0x9c, 0x42, 0x50, 0xf4, 0x91, 0xef, 0x98, 0x7a, 0x33, 0x54, 0x0b, 0x43, 0xed, 0xcf, 0xac, 0x62,
    0xe4, 0xb3, 0x1c, 0xa9, 0xc9, 0x08, 0xe8, 0x95, 0x80, 0xdf, 0x94, 0xfa, 0x75, 0x8f, 0x3f, 0xa6,
    0x47, 0x07, 0xa7, 0xfc, 0xf3, 0x73, 0x17, 0xba, 0x83, 0x59, 0x3c, 0x19, 0xe6, 0x85, 0x4f, 0xa8,
    0x68, 0x6b, 0x81, 0xb2, 0x71, 0x64, 0xda, 0x8b, 0xf8, 0xeb, 0x0f, 0x4b, 0x70, 0x56, 0x9d, 0x35,
    0x1e, 0x24, 0x0e, 0x5e, 0x63, 0x58, 0xd1, 0xa2, 0x25, 0x22, 0x7c, 0x3b, 0x01, 0x21, 0x78, 0x87,
    0xd4, 0x00, 0x46, 0x57, 0x9f, 0xd3, 0x27, 0x52, 0x4c, 0x36, 0x02, 0xe7, 0xa0, 0xc4, 0xc8, 0x9e,
    0xea, 0xbf, 0x8a, 0xd2, 0x40, 0xc7, 0x38, 0xb5, 0xa3, 0xf7, 0xf2, 0xce, 0xf9, 0x61, 0x15, 0xa1,
    0xe0, 0xae, 0x5d, 0xa4, 0x9b, 0x34, 0x1a, 0x55, 0xad, 0x93, 0x32, 0x30, 0xf5, 0x8c, 0xb1, 0xe3,
    0x1d, 0xf6, 0xe2, 0x2e, 0x82, 0x66, 0xca, 0x60, 0xc0, 0x29, 0x23, 0xab, 0x0d, 0x53, 0x4e, 0x6f,
    0xd5, 0xdb, 0x37, 0x45, 0xde, 0xfd, 0x8e, 0x2f, 0x03, 0xff, 0x6a, 0x72, 0x6d, 0x6c, 0x5b, 0x51,
    0x8d, 0x1b, 0xaf, 0x92, 0xbb, 0xdd, 0xbc, 0x7f, 0x11, 0xd9, 0x5c, 0x41, 0x1f, 0x10, 0x5a, 0xd8,
    0x0a, 0xc1, 0x31, 0x88, 0xa5, 0xcd, 0x7b, 0xbd, 0x2d, 0x74, 0xd0, 0x12, 0xb8, 0xe5, 0xb4, 0xb0,
    0x89, 0x69, 0x97, 0x4a, 0x0c, 0x96, 0x77, 0x7e, 0x65, 0xb9, 0xf1, 0x09, 0xc5, 0x6e, 0xc6, 0x84,
    0x18, 0xf0, 0x7d, 0xec, 0x3a, 0xdc, 0x4d, 0x20, 0x79, 0xee, 0x5f, 0x3e, 0xd7, 0xcb, 0x39, 0x48,
];

/// `x ^ (x rol r0) ^ (x rol r1) ^ ...` on an i32.
fn rol_xor(fx: &mut FunctionCx<'_, '_, '_>, x: Value, rots: &[i64]) -> Value {
    let mut r = x;
    for &n in rots {
        let t = sha_rotl(fx, x, n);
        r = fx.bcx.bxor(r, t);
    }
    r
}

/// SM3 (`vsm3msg1`, `vsm3msg2`, `vsm3rnds2`) and SM4 (`vsm4key4*`,
/// `vsm4rnds4*`, four key-expansion or cipher rounds per 128-bit lane) on the
/// 32-bit words of the operands, as in the SDM pseudo-code.
fn codegen_x86_sm3_sm4<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, rest: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let words = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| {
        let v = codegen_operand(fx, &args[i].node);
        let n = v.layout().size.bytes() as i64 / 4;
        let p = mem(fx, v);
        (0..n).map(|j| p.offset_i64(fx, 4 * j).load(fx, Type::I32, MemFlags::default())).collect::<Vec<_>>()
    };
    let (x, y) = (words(fx, 0), words(fx, 1));
    let out: Vec<Value> = match rest {
        "vsm3msg1" => {
            // P1(x[i] ^ z[i] ^ (y[i] rol 15)), without the y term for the top word.
            let z = words(fx, 2);
            (0..4)
                .map(|i| {
                    let mut t = fx.bcx.bxor(x[i], z[i]);
                    if i < 3 {
                        let r = sha_rotl(fx, y[i], 15);
                        t = fx.bcx.bxor(t, r);
                    }
                    rol_xor(fx, t, &[15, 23])
                })
                .collect()
        }
        "vsm3msg2" => {
            let z = words(fx, 2);
            let mut w: Vec<Value> = (0..4)
                .map(|i| {
                    let r = sha_rotl(fx, y[i], 7);
                    let t = fx.bcx.bxor(r, z[i]);
                    fx.bcx.bxor(t, x[i])
                })
                .collect();
            let (r6, r15, r30) = (sha_rotl(fx, w[0], 6), sha_rotl(fx, w[0], 15), sha_rotl(fx, w[0], 30));
            let t = fx.bcx.bxor(w[3], r6);
            let t = fx.bcx.bxor(t, r15);
            w[3] = fx.bcx.bxor(t, r30);
            w
        }
        "vsm3rnds2" => {
            let wv = words(fx, 2);
            // The round (imm8 & 0x3e) may not be a constant here: MIR can keep
            // the const generic in a local, so it is used as a value.
            let imm = codegen_operand(fx, &args[3].node).load_scalar(fx);
            let imm = fx.bcx.int_cast(imm, Type::I32, false);
            let round = fx.bcx.band_imm(imm, 0x3e);
            let early = fx.bcx.icmp_imm(IntCC::Ult, round, 16);
            let (k0, k1) = (fx.bcx.iconst(Type::I32, 0x79cc4519), fx.bcx.iconst(Type::I32, 0x7a879d8au32 as i32 as i64));
            let k = fx.bcx.select(early, k0, k1);
            let mut k = fx.bcx.binary(BinaryOp::Rotl, k, round);
            let (mut a, mut b, mut e, mut f) = (y[3], y[2], y[1], y[0]);
            let (mut c, mut d) = (sha_rotl(fx, x[3], 9), sha_rotl(fx, x[2], 9));
            let (mut g, mut h) = (sha_rotl(fx, x[1], 19), sha_rotl(fx, x[0], 19));
            let ones = fx.bcx.iconst(Type::I32, -1);
            for i in 0..2 {
                let a12 = sha_rotl(fx, a, 12);
                let s1 = fx.bcx.iadd(a12, e);
                let s1 = fx.bcx.iadd(s1, k);
                let s1 = sha_rotl(fx, s1, 7);
                let s2 = fx.bcx.bxor(s1, a12);
                // Rounds 0..16 use parity, later ones majority and choose.
                let parity_abc = fx.bcx.bxor(a, b);
                let parity_abc = fx.bcx.bxor(parity_abc, c);
                let parity_efg = fx.bcx.bxor(e, f);
                let parity_efg = fx.bcx.bxor(parity_efg, g);
                let (ab, ac, bc) = (fx.bcx.band(a, b), fx.bcx.band(a, c), fx.bcx.band(b, c));
                let maj = fx.bcx.bor(ab, ac);
                let maj = fx.bcx.bor(maj, bc);
                let ef = fx.bcx.band(e, f);
                let not_e = fx.bcx.bxor(e, ones);
                let ng = fx.bcx.band(not_e, g);
                let ch = fx.bcx.bor(ef, ng);
                let ff = fx.bcx.select(early, parity_abc, maj);
                let gg = fx.bcx.select(early, parity_efg, ch);
                let w_prime = fx.bcx.bxor(wv[i], wv[i + 2]);
                let t1 = fx.bcx.iadd(ff, d);
                let t1 = fx.bcx.iadd(t1, s2);
                let t1 = fx.bcx.iadd(t1, w_prime);
                let t2 = fx.bcx.iadd(gg, h);
                let t2 = fx.bcx.iadd(t2, s1);
                let t2 = fx.bcx.iadd(t2, wv[i]);
                let b9 = sha_rotl(fx, b, 9);
                let f19 = sha_rotl(fx, f, 19);
                let p0 = rol_xor(fx, t2, &[9, 17]);
                (d, c, b, a) = (c, b9, a, t1);
                (h, g, f, e) = (g, f19, e, p0);
                k = sha_rotl(fx, k, 1);
            }
            vec![f, e, b, a]
        }
        _ => {
            // vsm4key4 / vsm4rnds4: per 128-bit lane, C[j] = P[j] ^ L(tau(P[j+1] ^ P[j+2] ^ P[j+3] ^ rk[j])).
            let key = rest.starts_with("vsm4key4");
            let rots: &[i64] = if key { &[13, 23] } else { &[2, 10, 18, 24] };
            let name = "__forge_x86_sm4_sbox";
            let id = match fx.mcx.module.decls.data_by_name(name) {
                Some(id) => id,
                None => {
                    let id = fx.mcx.module.declare_data(name, forge_ir::Linkage::Local, forge_ir::DataKind::ReadOnly);
                    fx.mcx.module.decls.define_data(id, 1, SM4_SBOX.to_vec(), Vec::new());
                    id
                }
            };
            let table = fx.symbol_addr(forge_ir::Symbol::Data(id));
            let mut out = Vec::with_capacity(x.len());
            for lane in (0..x.len()).step_by(4) {
                let mut p = x[lane..lane + 4].to_vec();
                for j in 0..4 {
                    let t = fx.bcx.bxor(p[j + 1], p[j + 2]);
                    let t = fx.bcx.bxor(t, p[j + 3]);
                    let t = fx.bcx.bxor(t, y[lane + j]);
                    let t = aes_sub_word(fx, table, t);
                    let t = rol_xor(fx, t, rots);
                    p.push(fx.bcx.bxor(p[j], t));
                }
                out.extend_from_slice(&p[4..]);
            }
            out
        }
    };
    let d = dest(fx, ret);
    for (i, v) in out.into_iter().enumerate() {
        d.ptr.offset_i64(fx, 4 * i as i64).store(fx, v, MemFlags::default());
    }
    finish_dest(fx, d);
}

/// SSE4a `extrq`/`extrqi`/`insertq`/`insertqi` on the low qword; the upper
/// qword (undefined after the instruction) keeps the first operand's.
fn codegen_x86_sse4a<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, op: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let qwords = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| {
        let v = codegen_operand(fx, &args[i].node);
        let p = mem(fx, v);
        [0, 8].map(|off| p.offset_i64(fx, off).load(fx, Type::I64, MemFlags::default()))
    };
    let field = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: Value| {
        let v = fx.bcx.int_cast(v, Type::I64, false);
        fx.bcx.band_imm(v, 63)
    };
    let x = qwords(fx, 0);
    // Length and index fields: from bits 5:0 and 13:8 of a control qword, or
    // from the two immediate operands.
    let (y, len, idx) = match op {
        "extrq" | "insertq" => {
            let y = qwords(fx, 1);
            let ctl = if op == "extrq" { y[0] } else { y[1] };
            let len = fx.bcx.band_imm(ctl, 63);
            let eight = fx.bcx.iconst(Type::I64, 8);
            let idx = fx.bcx.ushr(ctl, eight);
            let idx = fx.bcx.band_imm(idx, 63);
            (y, len, idx)
        }
        "extrqi" | "insertqi" => {
            let first = if op == "extrqi" { 1 } else { 2 };
            let y = if op == "insertqi" { qwords(fx, 1) } else { x };
            let len = codegen_operand(fx, &args[first].node).load_scalar(fx);
            let idx = codegen_operand(fx, &args[first + 1].node).load_scalar(fx);
            (y, field(fx, len), field(fx, idx))
        }
        _ => crate::place::bug(format_args!("unknown SSE4a intrinsic {op}")),
    };
    // A length of 0 means 64: the mask is all ones shifted right by (-len) & 63.
    let ones = fx.bcx.iconst(Type::I64, -1);
    let zero = fx.bcx.iconst(Type::I64, 0);
    let neg = fx.bcx.isub(zero, len);
    let neg = fx.bcx.band_imm(neg, 63);
    let mask = fx.bcx.ushr(ones, neg);
    let low = if op.starts_with("extrq") {
        let v = fx.bcx.ushr(x[0], idx);
        fx.bcx.band(v, mask)
    } else {
        let m = fx.bcx.ishl(mask, idx);
        let keep = fx.bcx.bxor(m, ones);
        let keep = fx.bcx.band(x[0], keep);
        let ins = fx.bcx.ishl(y[0], idx);
        let ins = fx.bcx.band(ins, m);
        fx.bcx.bor(keep, ins)
    };
    let d = dest(fx, ret);
    d.ptr.store(fx, low, MemFlags::default());
    d.ptr.offset_i64(fx, 8).store(fx, x[1], MemFlags::default());
    finish_dest(fx, d);
}

/// IFMA `vpmadd52{l,h}uq` (AVX512-IFMA and AVX-IFMA): per qword, multiply the
/// low 52 bits of the second and third operands and add the low (`high` =
/// false) or high 52 bits of the 104-bit product to the first operand.
fn codegen_x86_madd52<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    high: bool,
    width: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) {
    let lanes: i64 = match width {
        "128" => 2,
        "256" => 4,
        "512" => 8,
        _ => crate::place::bug(format_args!("unknown vpmadd52 width {width}")),
    };
    let ptrs: Vec<Pointer> = (0..3)
        .map(|i| {
            let v = codegen_operand(fx, &args[i].node);
            mem(fx, v)
        })
        .collect();
    let mut out = Vec::with_capacity(lanes as usize);
    for lane in 0..lanes {
        let [z, x, y] = [0, 1, 2].map(|i| ptrs[i].offset_i64(fx, 8 * lane).load(fx, Type::I64, MemFlags::default()));
        let mask = fx.bcx.iconst(Type::I64, (1 << 52) - 1);
        let (x, y) = (fx.bcx.band(x, mask), fx.bcx.band(y, mask));
        let lo = fx.bcx.imul(x, y);
        let part = if high {
            // Bits 103:52 of the product: (hi << 12) | (lo >> 52).
            let hi = fx.bcx.binary(BinaryOp::Umulhi, x, y);
            let (n12, n52) = (fx.bcx.iconst(Type::I64, 12), fx.bcx.iconst(Type::I64, 52));
            let hi = fx.bcx.ishl(hi, n12);
            let lo = fx.bcx.ushr(lo, n52);
            fx.bcx.bor(hi, lo)
        } else {
            fx.bcx.band(lo, mask)
        };
        out.push(fx.bcx.iadd(z, part));
    }
    let d = dest(fx, ret);
    for (i, v) in out.into_iter().enumerate() {
        d.ptr.offset_i64(fx, 8 * i as i64).store(fx, v, MemFlags::default());
    }
    finish_dest(fx, d);
}

/// `llvm.wasm.*` SIMD128 intrinsics of `core::arch::wasm32` (`u8x16_bitmask`,
/// `i8x16_swizzle`, `v128_any_true`, ...; memchr's simd128 path uses
/// `bitmask`). The ones the wasm backend has an instruction for become that
/// instruction; the others are computed lane by lane.
fn codegen_wasm_simd128<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: &str,
    rest: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let arg_vt = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| {
        let t = fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
        vec_ty(fx, t).filter(|vt| vt.bytes == 16)
    };
    let (base, _) = rest.split_once(".v").unwrap_or((rest, ""));
    match base {
        "bitmask" | "anytrue" | "alltrue" => {
            let Some(vt) = arg_vt(fx, 0) else { fx.tcx.dcx().span_fatal(span, format!("unexpected operand of `{name}`")) };
            let x = op(fx, 0);
            let v = load_v(fx, x, vt);
            let m = match base {
                "bitmask" => fx.bcx.vbitmask(vt.shape, v),
                _ => {
                    // A lane is true when it is not zero.
                    let zero = fx.bcx.vconst(0);
                    let is_zero = fx.bcx.vicmp(IntCC::Eq, vt.shape, v, zero);
                    let zeros = fx.bcx.vbitmask(vt.shape, is_zero);
                    let all = (1i64 << vt.count) - 1;
                    let cc = if base == "anytrue" { IntCC::Ne } else { IntCC::Eq };
                    let c = fx.bcx.icmp_imm(cc, zeros, if base == "anytrue" { all } else { 0 });
                    fx.bcx.int_cast(c, Type::I32, false)
                }
            };
            ret.write_cvalue(fx, CValue::by_val(m, ret.layout()));
        }
        "swizzle" | "bitselect" => {
            let Some(vt) = arg_vt(fx, 0) else { fx.tcx.dcx().span_fatal(span, format!("unexpected operand of `{name}`")) };
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
            let v = if base == "swizzle" {
                fx.bcx.vbinary(BinaryOp::Swizzle, VecShape::I8x16, a, b)
            } else {
                // Bits of `a` where `c` is set, of `b` elsewhere.
                let z = op(fx, 2);
                let c = load_v(fx, z, vt);
                let t = fx.bcx.vbinary(BinaryOp::Band, vt.shape, a, c);
                let nc = fx.bcx.vunary(UnaryOp::Bnot, vt.shape, c);
                let f = fx.bcx.vbinary(BinaryOp::Band, vt.shape, b, nc);
                fx.bcx.vbinary(BinaryOp::Bor, vt.shape, t, f)
            };
            store_v(fx, ret, v, vt);
        }
        "avgr.unsigned" | "extadd.pairwise.signed" | "extadd.pairwise.unsigned" | "q15mulr.sat.signed" | "dot" => {
            // Lanes are computed in `i32` (the `i64` of products for `dot`
            // fits: two `i16 * i16` products wrap like `i32x4.dot_i16x8_s`).
            let x = op(fx, 0);
            let al = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let pa = mem(fx, x);
            let pb = if args.len() > 1 {
                let y = op(fx, 1);
                Some(mem(fx, y))
            } else {
                None
            };
            let signed = !base.ends_with("unsigned");
            let d = dest(fx, ret);
            let wide = |fx: &mut FunctionCx<'_, '_, 'tcx>, p: Pointer, i: u64| {
                let v = read_lane(fx, p, &al, i);
                fx.bcx.int_cast(v, Type::I32, signed)
            };
            for i in 0..rl.count {
                let v = match base {
                    "avgr.unsigned" => {
                        let (a, b) = (wide(fx, pa, i), wide(fx, pb.unwrap(), i));
                        let s = fx.bcx.iadd(a, b);
                        let s = fx.bcx.iadd_imm(s, 1);
                        let one = fx.bcx.iconst(Type::I32, 1);
                        fx.bcx.ushr(s, one)
                    }
                    "q15mulr.sat.signed" => {
                        let (a, b) = (wide(fx, pa, i), wide(fx, pb.unwrap(), i));
                        let p = fx.bcx.imul(a, b);
                        let p = fx.bcx.iadd_imm(p, 0x4000);
                        let fifteen = fx.bcx.iconst(Type::I32, 15);
                        let p = fx.bcx.sshr(p, fifteen);
                        // Only `-32768 * -32768` overflows.
                        let over = fx.bcx.icmp_imm(IntCC::Sgt, p, 0x7fff);
                        let max = fx.bcx.iconst(Type::I32, 0x7fff);
                        fx.bcx.select(over, max, p)
                    }
                    "dot" => {
                        let pb = pb.unwrap();
                        let (a0, b0) = (wide(fx, pa, 2 * i), wide(fx, pb, 2 * i));
                        let (a1, b1) = (wide(fx, pa, 2 * i + 1), wide(fx, pb, 2 * i + 1));
                        let p0 = fx.bcx.imul(a0, b0);
                        let p1 = fx.bcx.imul(a1, b1);
                        fx.bcx.iadd(p0, p1)
                    }
                    _ => {
                        let (a0, a1) = (wide(fx, pa, 2 * i), wide(fx, pa, 2 * i + 1));
                        fx.bcx.iadd(a0, a1)
                    }
                };
                let v = fx.bcx.int_cast(v, rl.ty, false);
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        _ => fx.tcx.dcx().span_fatal(span, format!("LLVM intrinsic `{name}` is not supported by rustc_codegen_forge")),
    }
}

fn sha_not(fx: &mut FunctionCx<'_, '_, '_>, v: Value) -> Value {
    let ones = fx.bcx.iconst(Type::I32, -1);
    fx.bcx.bxor(v, ones)
}

/// `(x ror a) ^ (x ror b) ^ (x ror c)`, or `x >> c` for the last term if `shift`.
fn sha256_sigma(fx: &mut FunctionCx<'_, '_, '_>, x: Value, [a, b, c]: [i64; 3], shift: bool) -> Value {
    let (ra, rb) = (sha_rotr(fx, x, a), sha_rotr(fx, x, b));
    let rc = if shift {
        let n = fx.bcx.iconst(Type::I32, c);
        fx.bcx.ushr(x, n)
    } else {
        sha_rotr(fx, x, c)
    };
    let t = fx.bcx.bxor(ra, rb);
    fx.bcx.bxor(t, rc)
}

/// `(e & f) ^ (!e & g)`.
fn sha_ch(fx: &mut FunctionCx<'_, '_, '_>, e: Value, f: Value, g: Value) -> Value {
    let ef = fx.bcx.band(e, f);
    let ne = sha_not(fx, e);
    let ng = fx.bcx.band(ne, g);
    fx.bcx.bxor(ef, ng)
}

/// `(a & b) ^ (a & c) ^ (b & c)`.
fn sha_maj(fx: &mut FunctionCx<'_, '_, '_>, a: Value, b: Value, c: Value) -> Value {
    let (ab, ac, bc) = (fx.bcx.band(a, b), fx.bcx.band(a, c), fx.bcx.band(b, c));
    let t = fx.bcx.bxor(ab, ac);
    fx.bcx.bxor(t, bc)
}

/// SHA-NI instructions (`sha1*`, `sha256*`). Dword 3 is the highest dword of
/// each operand, as in the SDM pseudo-code. `sha256rnds2` takes the two
/// round words from the low qword of its third operand (XMM0).
fn codegen_x86_sha<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) {
    let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
    let mut sha1rnds4_control = None;
    if is_x86_64(fx)
        && let Some(vt) = vec_ty(fx, ret.layout().ty)
        && vt.bytes == 16
    {
        match rest {
            "sha1nexte" | "sha1msg1" | "sha1msg2" | "sha256msg1" | "sha256msg2" => {
                let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
                let name = format!("__forge_x86_{rest}");
                let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
                store_v(fx, ret, r, vt);
                return;
            }
            "sha256rnds2" => {
                let z = codegen_operand(fx, &args[2].node);
                let (a, b, c) = (load_v(fx, x, vt), load_v(fx, y, vt), load_v(fx, z, vt));
                let r = fx.lib_call("__forge_x86_sha256rnds2", &[Type::V128, Type::V128, Type::V128], &[Type::V128], &[a, b, c])[0];
                store_v(fx, ret, r, vt);
                return;
            }
            "sha1rnds4" => {
                let control = codegen_operand(fx, &args[2].node).load_scalar(fx);
                if let Some(imm) = const_int_operand(fx.bcx.func, control) {
                    let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
                    let name = format!("__forge_x86_sha1rnds4_{}", imm & 3);
                    let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
                    store_v(fx, ret, r, vt);
                    return;
                }
                sha1rnds4_control = Some(control);
            }
            _ => unreachable!(),
        }
    }
    let l = lanes(fx, x.layout().ty);
    let (px, py) = (mem(fx, x), mem(fx, y));
    let a: Vec<Value> = (0..4).map(|i| read_lane(fx, px, &l, i)).collect();
    let b: Vec<Value> = (0..4).map(|i| read_lane(fx, py, &l, i)).collect();
    let mut r = [a[0]; 4];
    match rest {
        // r = (a[3] ^ a[1], a[2] ^ a[0], a[1] ^ b[3], a[0] ^ b[2]), high to low.
        "sha1msg1" => {
            r[3] = fx.bcx.bxor(a[3], a[1]);
            r[2] = fx.bcx.bxor(a[2], a[0]);
            r[1] = fx.bcx.bxor(a[1], b[3]);
            r[0] = fx.bcx.bxor(a[0], b[2]);
        }
        // W16..W19: each is (a[i] ^ earlier word) rol 1, the last one using W16.
        "sha1msg2" => {
            for (i, w) in [(3, b[2]), (2, b[1]), (1, b[0])] {
                let t = fx.bcx.bxor(a[i], w);
                r[i] = sha_rotl(fx, t, 1);
            }
            let t = fx.bcx.bxor(a[0], r[3]);
            r[0] = sha_rotl(fx, t, 1);
        }
        // b with its top dword increased by a[3] rol 30.
        "sha1nexte" => {
            let e = sha_rotl(fx, a[3], 30);
            r = [b[0], b[1], b[2], fx.bcx.iadd(b[3], e)];
        }
        // Four SHA-1 rounds on state (A, B, C, D) = a[3..0] with E + W0 in b[3]
        // and W1..W3 in b[2..0]; imm8[1:0] selects the logic function and K.
        "sha1rnds4" => {
            let control = sha1rnds4_control.unwrap_or_else(|| codegen_operand(fx, &args[2].node).load_scalar(fx));
            let imm = const_int_operand(fx.bcx.func, control);
            let sel = fx.bcx.int_cast(control, Type::I32, false);
            let sel = fx.bcx.band_imm(sel, 3);
            let k = [0x5a827999u32, 0x6ed9eba1, 0x8f1bbcdc, 0xca62c1d6].map(|k| fx.bcx.iconst(Type::I32, k as i64));
            let (mut sa, mut sb, mut sc, mut sd) = (a[3], a[2], a[1], a[0]);
            let mut e = None;
            for i in 0..4 {
                let ch = sha_ch(fx, sb, sc, sd);
                let parity = {
                    let t = fx.bcx.bxor(sb, sc);
                    fx.bcx.bxor(t, sd)
                };
                let maj = sha_maj(fx, sb, sc, sd);
                let (f, k) = match imm.map(|i| i & 3) {
                    Some(0) => (ch, k[0]),
                    Some(2) => (maj, k[2]),
                    Some(n) => (parity, k[n as usize]),
                    None => {
                        let (is0, is1, is2) = (
                            fx.bcx.icmp_imm(IntCC::Eq, sel, 0),
                            fx.bcx.icmp_imm(IntCC::Eq, sel, 1),
                            fx.bcx.icmp_imm(IntCC::Eq, sel, 2),
                        );
                        let f = fx.bcx.select(is2, maj, parity);
                        let f = fx.bcx.select(is0, ch, f);
                        let c = fx.bcx.select(is2, k[2], k[3]);
                        let c = fx.bcx.select(is1, k[1], c);
                        (f, fx.bcx.select(is0, k[0], c))
                    }
                };
                let mut t = sha_rotl(fx, sa, 5);
                t = fx.bcx.iadd(t, f);
                t = fx.bcx.iadd(t, b[3 - i]);
                t = fx.bcx.iadd(t, k);
                if let Some(e) = e {
                    t = fx.bcx.iadd(t, e);
                }
                e = Some(sd);
                sd = sc;
                sc = sha_rotl(fx, sb, 30);
                sb = sa;
                sa = t;
            }
            r = [sd, sc, sb, sa];
        }
        // r[i] = a[i] + sigma0(a[i + 1]) with a[4] = b[0].
        "sha256msg1" => {
            for i in 0..4 {
                let next = if i == 3 { b[0] } else { a[i + 1] };
                let s = sha256_sigma(fx, next, [7, 18, 3], true);
                r[i] = fx.bcx.iadd(a[i], s);
            }
        }
        // r[0..2] = a + sigma1(b[2], b[3]); r[2..4] = a + sigma1(r[0], r[1]).
        "sha256msg2" => {
            for (i, w) in [(0, b[2]), (1, b[3])] {
                let s = sha256_sigma(fx, w, [17, 19, 10], true);
                r[i] = fx.bcx.iadd(a[i], s);
            }
            for i in 2..4 {
                let s = sha256_sigma(fx, r[i - 2], [17, 19, 10], true);
                r[i] = fx.bcx.iadd(a[i], s);
            }
        }
        // Two SHA-256 rounds: a = (C, D, G, H), b = (A, B, E, F) from dword 3
        // down; the result is the new (A, B, E, F).
        "sha256rnds2" => {
            let z = codegen_operand(fx, &args[2].node);
            let pz = mem(fx, z);
            let wk: Vec<Value> = (0..2).map(|i| read_lane(fx, pz, &l, i)).collect();
            let (mut sa, mut sb, mut sc, mut sd) = (b[3], b[2], a[3], a[2]);
            let (mut se, mut sf, mut sg, mut sh) = (b[1], b[0], a[1], a[0]);
            for w in wk {
                let ch = sha_ch(fx, se, sf, sg);
                let s1 = sha256_sigma(fx, se, [6, 11, 25], false);
                let maj = sha_maj(fx, sa, sb, sc);
                let s0 = sha256_sigma(fx, sa, [2, 13, 22], false);
                let mut t = fx.bcx.iadd(ch, s1);
                t = fx.bcx.iadd(t, w);
                t = fx.bcx.iadd(t, sh);
                let new_e = fx.bcx.iadd(t, sd);
                let m = fx.bcx.iadd(maj, s0);
                let new_a = fx.bcx.iadd(t, m);
                (sh, sg, sf, se) = (sg, sf, se, new_e);
                (sd, sc, sb, sa) = (sc, sb, sa, new_a);
            }
            r = [sf, se, sb, sa];
        }
        _ => unreachable!(),
    }
    let d = dest(fx, ret);
    for (i, v) in r.into_iter().enumerate() {
        write_lane(fx, d.ptr, &l, i as u64, v);
    }
    finish_dest(fx, d);
}

/// The low `n` bits of `v` (all of `v` when `n` is at least its width).
/// IR shifts take the amount modulo the width, so the wide case is a select.
fn low_bits(fx: &mut FunctionCx<'_, '_, '_>, v: Value, n: Value) -> Value {
    let ty = fx.bcx.ty(v);
    let one = fx.bcx.iconst(ty, 1);
    let bit = fx.bcx.ishl(one, n);
    let mask = fx.bcx.isub(bit, one);
    let low = fx.bcx.band(v, mask);
    let all = fx.bcx.icmp_imm(IntCC::Uge, n, i64::from(ty.bits()));
    fx.bcx.select(all, v, low)
}

/// VCMPPS/PD/SS/SD with an AVX predicate (0..32): all-ones lanes where the
/// predicate holds. Predicates 16..32 repeat 0..16 and only differ in which
/// NaNs signal, which Forge does not model. The scalar forms compare lane 0
/// and copy the other lanes of the first operand.
fn avx_compare<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, x: CValue<'tcx>, y: CValue<'tcx>, predicate: u8, scalar: bool, ret: CPlace<'tcx>) {
    let p = predicate & 15;
    // Ordered compare (false on NaN), optionally negated; `None` = false.
    // 8 (EQ_UQ) and 12 (NEQ_OQ) are "unordered or equal" and its negation.
    let cc = match p {
        0 | 4 => Some(FloatCC::Eq),
        1 | 5 => Some(FloatCC::Lt),
        2 | 6 => Some(FloatCC::Le),
        3 => Some(FloatCC::Uno),
        7 => Some(FloatCC::Ord),
        9 | 13 => Some(FloatCC::Ge),
        10 | 14 => Some(FloatCC::Gt),
        _ => None,
    };
    let negate = matches!(p, 4 | 5 | 6 | 9 | 10 | 12 | 15);
    let l = lanes(fx, x.layout().ty);
    let (px, py) = (mem(fx, x), mem(fx, y));
    let d = dest(fx, ret);
    for i in 0..l.count {
        if scalar && i > 0 {
            let v = read_lane(fx, px, &l, i);
            write_lane(fx, d.ptr, &l, i, v);
            continue;
        }
        let (a, b) = (read_lane(fx, px, &l, i), read_lane(fx, py, &l, i));
        let hit = match (p, cc) {
            (8 | 12, _) => {
                let uno = fx.bcx.fcmp(FloatCC::Uno, a, b);
                let eq = fx.bcx.fcmp(FloatCC::Eq, a, b);
                fx.bcx.bor(uno, eq)
            }
            (_, Some(cc)) => fx.bcx.fcmp(cc, a, b),
            (_, None) => fx.bcx.iconst(Type::I8, 0),
        };
        let hit = if negate {
            let one = fx.bcx.iconst(Type::I8, 1);
            fx.bcx.bxor(hit, one)
        } else {
            hit
        };
        let mask = bool_to_mask(fx, hit, l.ty);
        write_lane(fx, d.ptr, &l, i, mask);
    }
    finish_dest(fx, d);
}

/// Whether an `llvm.x86.<rest>` intrinsic belongs to a CPU feature family
/// exposed at run time by `codegen_cpuid` and `codegen_x86_std_detect_call`.
///
/// Any unhandled intrinsic in an exposed family must fail compilation with
/// `span_fatal` rather than silently lowering to a runtime `abort()`.
fn x86_family_exposed(rest: &str) -> bool {
    // 256-bit / 512-bit variants (e.g. VPCLMULQDQ, VAES) belong to wider
    // families that remain hidden behind CPUID masking.
    if rest.ends_with(".256") || rest.ends_with(".512") {
        return false;
    }
    rest.starts_with("sse.")
        || rest.starts_with("sse2.")
        || rest.starts_with("sse3.")
        || rest.starts_with("ssse3.")
        || rest.starts_with("sse41.")
        || rest.starts_with("sse42.")
        || rest == "pclmulqdq"
        || rest.starts_with("pclmulqdq.")
        || rest.starts_with("aesni.")
        || rest.starts_with("sha1")
        || rest.starts_with("sha256")
        || rest.starts_with("bmi.")
        || rest.starts_with("bmi2.")
}

/// Lowers `llvm.x86.*` intrinsics called by `core::arch`.
///
/// Feature families exposed at run time by `codegen_cpuid` and
/// `codegen_x86_std_detect_call` (baseline SSE/SSE2 plus Phase 1 SSE3, SSSE3,
/// SSE4.1, SSE4.2, PCLMULQDQ, AES-NI, SHA-NI, and BMI1/BMI2; see `X86_KEPT`
/// and `x86_family_exposed`) are lowered natively via `__forge_x86_*` backend
/// pseudo-ops or IR sequences, and any unhandled intrinsic in an exposed family
/// fails compilation with `span_fatal`.
///
/// Wider and unimplemented families hidden behind CPUID masking (AVX, AVX2,
/// FMA, AVX-512, VAES, VPCLMULQDQ, GFNI, SHA-512, SM3/SM4, etc.) are lowered
/// where supported and otherwise fall back to a runtime `abort()`, since
/// run-time feature detection does not select them.
fn codegen_x86_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let rest = name.strip_prefix("llvm.x86.").unwrap();
    if matches!(
        rest,
        "sha1msg1" | "sha1msg2" | "sha1nexte" | "sha1rnds4" | "sha256msg1" | "sha256msg2" | "sha256rnds2"
    ) {
        codegen_x86_sha(fx, rest, args, ret);
        return;
    }
    if rest.starts_with("vgf2p8") && codegen_x86_gfni(fx, rest, args, ret) {
        return;
    }
    if let Some(form) = rest.strip_prefix("avx512.vpdp").or_else(|| rest.strip_prefix("avx2.vpdp"))
        && codegen_x86_vnni(fx, form, args, ret)
    {
        return;
    }
    if (rest.starts_with("vbcstne") || rest.starts_with("vcvtne"))
        && codegen_x86_avx_ne_convert(fx, rest, args, ret)
    {
        return;
    }
    if let Some(form) = rest.strip_prefix("avx512bf16.")
        && codegen_x86_avx512_bf16(fx, form, args, ret)
    {
        return;
    }
    if matches!(rest, "vsha512msg1" | "vsha512msg2" | "vsha512rnds2") {
        codegen_x86_sha512(fx, rest, args, ret);
        return;
    }
    if rest.starts_with("vsm3") || rest.starts_with("vsm4") {
        codegen_x86_sm3_sm4(fx, rest, args, ret);
        return;
    }
    if let Some(op) = rest.strip_prefix("sse4a.") {
        codegen_x86_sse4a(fx, op, args, ret);
        return;
    }
    if let Some(width) = rest.strip_prefix("avx512.vpmadd52l.uq.") {
        codegen_x86_madd52(fx, false, width, args, ret);
        return;
    }
    if let Some(width) = rest.strip_prefix("avx512.vpmadd52h.uq.") {
        codegen_x86_madd52(fx, true, width, args, ret);
        return;
    }
    if matches!(rest, "pclmulqdq" | "pclmulqdq.256" | "pclmulqdq.512") {
        // The wider instructions perform the same carry-less multiply
        // independently in each 128-bit lane.
        let control = op(fx, 2).load_scalar(fx);
        let imm = const_int_operand(fx.bcx.func, control);
        let name = format!("__forge_x86_pclmulqdq_{}", imm.unwrap_or(0) & 0x11);
        let (x, y) = (op(fx, 0), op(fx, 1));
        let (mut px, mut py) = (mem(fx, x), mem(fx, y));
        if imm.is_none() {
            // MIR can keep the const-generic control in a local. Select the
            // corresponding qword of each operand and use immediate zero.
            let control = fx.bcx.int_cast(control, Type::PTR, false);
            let lo = fx.bcx.band_imm(control, 1);
            let ax = fx.bcx.imul_imm(lo, 8);
            let hi = fx.bcx.band_imm(control, 16);
            let one = fx.bcx.iconst(Type::PTR, 1);
            let by = fx.bcx.ushr(hi, one);
            px = px.offset_value(fx, ax);
            py = py.offset_value(fx, by);
        }
        let d = dest(fx, ret);
        for offset in (0..ret.layout().size.bytes() as i64).step_by(16) {
            let mut input = |ptr: Pointer| {
                let p = ptr.offset_i64(fx, offset);
                if imm.is_some() {
                    p.load(fx, Type::V128, MemFlags::default())
                } else {
                    let half = p.load(fx, Type::I64, MemFlags::default());
                    fx.bcx.splat(VecShape::I64x2, half)
                }
            };
            let (a, b) = (input(px), input(py));
            let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
            d.ptr.offset_i64(fx, offset).store(fx, r, MemFlags::default());
        }
        finish_dest(fx, d);
        return;
    }
    if matches!(rest, "vcvtps2ph.128" | "vcvtps2ph.256") {
        let x = op(fx, 0);
        let count = x.layout().ty.simd_size_and_type(fx.tcx).0;
        let round = op(fx, 1).load_scalar(fx);
        let Some(round) = const_int_operand(fx.bcx.func, round).and_then(|r| u8::try_from(r).ok()) else {
            fx.tcx.dcx().span_fatal(span, "F16C rounding mode must be an immediate byte");
        };
        let input = CPlace::new_stack_slot(fx, x.layout());
        input.write_cvalue(fx, x);
        let src = input.to_ptr().get_addr(fx);
        let d = dest(fx, ret);
        let dst = d.ptr.get_addr(fx);
        // The 128-bit form returns four half lanes and clears the upper
        // four lanes of its i16x8 result.
        let z = fx.bcx.iconst(Type::I8, 0);
        let len = fx.bcx.iconst(fx.ptr_ty(), ret.layout().size.bytes() as i64);
        fx.bcx.memop(forge_ir::MemOpKind::Set, dst, z, len);
        crate::asm::x86_f16_convert(fx, false, count, round, src, dst);
        finish_dest(fx, d);
        return;
    }
    if matches!(rest, "sse2.psll.w" | "sse2.psll.d" | "sse2.psll.q"
        | "sse2.psrl.w" | "sse2.psrl.d" | "sse2.psrl.q" | "sse2.psra.w" | "sse2.psra.d"
        | "avx2.psll.w" | "avx2.psll.d" | "avx2.psll.q"
        | "avx2.psrl.w" | "avx2.psrl.d" | "avx2.psrl.q" | "avx2.psra.w" | "avx2.psra.d")
    {
        let (x, count) = (op(fx, 0), op(fx, 1));
        let ct = vec_ty(fx, count.layout().ty).unwrap();
        let (_, instruction) = rest.split_once('.').unwrap();
        let name = format!("__forge_x86_{}", instruction.replace('.', ""));
        if ret.layout().size.bytes() == 32 {
            // The AVX2 forms shift both 128-bit halves by the same count
            // (the low 64 bits of the 128-bit count operand).
            let (a, b) = (load_chunks(fx, x, 2), load_v(fx, count, ct));
            let v: Vec<_> = a.into_iter().map(|a| {
                fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0]
            }).collect();
            store_chunks(fx, ret, &v);
            return;
        }
        let vt = vec_ty(fx, x.layout().ty).unwrap();
        let (a, b) = (load_v(fx, x, vt), load_v(fx, count, ct));
        let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
        store_v(fx, ret, r, vt);
        return;
    }
    if matches!(rest, "sse.cmp.ps" | "sse.cmp.ss" | "sse2.cmp.pd" | "sse2.cmp.sd" | "avx.cmp.ps.256" | "avx.cmp.pd.256") {
        let predicate = op(fx, 2).load_scalar(fx);
        let predicate = const_int_operand(fx.bcx.func, predicate);
        if rest.starts_with("avx.") || predicate.is_some_and(|p| (8..32).contains(&p)) {
            let Some(predicate) = predicate.filter(|p| (0..32).contains(p)) else {
                fx.tcx.dcx().span_fatal(span, "AVX comparison predicate must be an immediate in 0..32");
            };
            let scalar = matches!(rest, "sse.cmp.ss" | "sse2.cmp.sd");
            let (x, y) = (op(fx, 0), op(fx, 1));
            avx_compare(fx, x, y, predicate as u8, scalar, ret);
            return;
        }
        let (x, y) = (op(fx, 0), op(fx, 1));
        let vt = vec_ty(fx, x.layout().ty).unwrap();
        let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
        let Some(predicate) = predicate.filter(|&p| (0..8).contains(&p)) else {
            fx.tcx.dcx().span_fatal(span, "legacy SSE comparison predicate must be an immediate in 0..8");
        };
        let (_, instruction) = rest.split_once('.').unwrap();
        let name = format!("__forge_x86_{}_{predicate}", instruction.replace('.', ""));
        let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
        store_v(fx, ret, r, vt);
        return;
    }
    // (U)COMISS/(U)COMISD compare lane 0 and return 0 or 1. Unordered
    // operands give 0 for every predicate except `neq`, which gives 1.
    if let Some(predicate) = rest
        .strip_prefix("sse.")
        .or_else(|| rest.strip_prefix("sse2."))
        .and_then(|i| i.strip_prefix("comi").or_else(|| i.strip_prefix("ucomi")))
    {
        let cc = match predicate.split_once('.').map_or(predicate, |(p, _)| p) {
            "eq" => FloatCC::Eq,
            "lt" => FloatCC::Lt,
            "le" => FloatCC::Le,
            "gt" => FloatCC::Gt,
            "ge" => FloatCC::Ge,
            "neq" => FloatCC::Ne,
            _ => fx.tcx.dcx().span_fatal(span, format!("LLVM intrinsic `{name}` is not supported by rustc_codegen_forge")),
        };
        let (x, y) = (op(fx, 0), op(fx, 1));
        let l = lanes(fx, x.layout().ty);
        let (px, py) = (mem(fx, x), mem(fx, y));
        let (a, b) = (read_lane(fx, px, &l, 0), read_lane(fx, py, &l, 0));
        let c = fx.bcx.fcmp(cc, a, b);
        let r = fx.bcx.int_cast(c, Type::I32, false);
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    // 256-bit AVX forms of lane-wise SSE helpers: the 128-bit helper on each
    // half. ps2dq keeps the lane count; pd2dq narrows four f64 to four i32,
    // so each half yields two i32 in its low 64 bits.
    let half = match rest {
        "avx.min.ps.256" => Some(("minps", 2)),
        "avx.max.ps.256" => Some(("maxps", 2)),
        "avx.min.pd.256" => Some(("minpd", 2)),
        "avx.max.pd.256" => Some(("maxpd", 2)),
        "avx.rcp.ps.256" => Some(("rcpps", 1)),
        "avx.rsqrt.ps.256" => Some(("rsqrtps", 1)),
        "avx.cvt.ps2dq.256" => Some(("cvtps2dq", 1)),
        "avx.cvtt.ps2dq.256" => Some(("cvttps2dq", 1)),
        "avx.cvt.pd2dq.256" => Some(("cvtpd2dq", 1)),
        "avx.cvtt.pd2dq.256" => Some(("cvttpd2dq", 1)),
        _ => None,
    };
    if let Some((helper, arity)) = half {
        let name = format!("__forge_x86_{helper}");
        let inputs: Vec<Vec<Value>> = (0..arity).map(|i| { let v = op(fx, i); load_chunks(fx, v, 2) }).collect();
        let params = vec![Type::V128; arity];
        let halves: Vec<Value> = (0..2).map(|h| {
            let args: Vec<Value> = inputs.iter().map(|chunks| chunks[h]).collect();
            fx.lib_call(&name, &params, &[Type::V128], &args)[0]
        }).collect();
        if helper.ends_with("pd2dq") {
            let d = dest(fx, ret);
            for (h, &v) in halves.iter().enumerate() {
                let low = fx.bcx.extract_lane(VecShape::I64x2, v, 0);
                d.ptr.offset_i64(fx, 8 * h as i64).store(fx, low, MemFlags::default());
            }
            finish_dest(fx, d);
        } else {
            store_chunks(fx, ret, &halves);
        }
        return;
    }
    if matches!(rest, "sse.rcp.ps" | "sse.rcp.ss" | "sse.rsqrt.ps" | "sse.rsqrt.ss") {
        let x = op(fx, 0);
        let vt = vec_ty(fx, x.layout().ty).unwrap();
        let a = load_v(fx, x, vt);
        let (_, instruction) = rest.split_once('.').unwrap();
        let name = format!("__forge_x86_{}", instruction.replace('.', ""));
        let r = fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0];
        store_v(fx, ret, r, vt);
        return;
    }
    if matches!(rest, "sse2.cvtps2dq" | "sse2.cvttps2dq" | "sse2.cvtpd2dq" | "sse2.cvttpd2dq") {
        let x = op(fx, 0);
        let vt = vec_ty(fx, x.layout().ty).unwrap();
        let rt = vec_ty(fx, ret.layout().ty).unwrap();
        let a = load_v(fx, x, vt);
        let (_, instruction) = rest.split_once('.').unwrap();
        let name = format!("__forge_x86_{instruction}");
        let r = fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0];
        store_v(fx, ret, r, rt);
        return;
    }
    if matches!(
        rest,
        "sse.cvtss2si" | "sse.cvttss2si" | "sse.cvtss2si64" | "sse.cvttss2si64"
            | "sse2.cvtsd2si" | "sse2.cvttsd2si" | "sse2.cvtsd2si64" | "sse2.cvttsd2si64"
    ) {
        let x = op(fx, 0);
        let vt = vec_ty(fx, x.layout().ty).unwrap();
        let a = load_v(fx, x, vt);
        let (_, instruction) = rest.split_once('.').unwrap();
        let name = format!("__forge_x86_{instruction}");
        let ret_ty = if instruction.ends_with("64") { Type::I64 } else { Type::I32 };
        let r = fx.lib_call(&name, &[Type::V128], &[ret_ty], &[a])[0];
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    if matches!(rest, "sse.min.ps" | "sse.max.ps" | "sse.min.ss" | "sse.max.ss"
        | "sse2.min.pd" | "sse2.max.pd" | "sse2.min.sd" | "sse2.max.sd")
    {
        let vt = vec_ty(fx, ret.layout().ty).unwrap();
        let (x, y) = (op(fx, 0), op(fx, 1));
        let (a, b) = (load_v(fx, x, vt), load_v(fx, y, vt));
        let (_, instruction) = rest.split_once('.').unwrap();
        let name = format!("__forge_x86_{}", instruction.replace('.', ""));
        let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
        store_v(fx, ret, r, vt);
        return;
    }
    let (feature, base) = rest.split_once('.').unwrap_or((rest, ""));
    let base = base.trim_end_matches(".128").trim_end_matches(".256");
    // `_mm256_zeroupper`/`_mm256_zeroall` only avoid SSE/AVX transition
    // penalties; no Rust value depends on them, so they compile to nothing.
    // On Win64, `std_detect` reports AVX, so code guarded by it (rand_chacha,
    // ...) reaches them at run time.
    if matches!(rest, "avx.vzeroupper" | "avx.vzeroall") {
        return;
    }
    if rest == "xgetbv" {
        let xcr = op(fx, 0).load_scalar(fx);
        let r = fx.lib_call("__forge_x86_xgetbv", &[Type::I32], &[Type::I64], &[xcr]);
        ret.write_cvalue(fx, CValue::by_val(r[0], ret.layout()));
        return;
    }
    // RDTSC: the 64-bit time-stamp counter (EDX:EAX combined).
    if rest == "rdtsc" {
        let r = x86_sys_call(fx, "rdtsc", "\trdtsc\n\tshl rdx, 32\n\tor rax, rdx\n", &[], &[Type::I64]).unwrap();
        ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        return;
    }
    // RDTSCP: returns (tsc, IA32_TSC_AUX); the helper stores ECX through its pointer.
    if rest == "rdtscp" {
        let slot = fx.create_stack_slot(4, 4);
        let addr = slot.get_addr(fx);
        let ops = "\tmov r10, {p}\n\trdtscp\n\tshl rdx, 32\n\tor rax, rdx\n\tmov dword ptr [r10], ecx\n";
        let tsc = x86_sys_call(fx, "rdtscp", ops, &[addr], &[Type::I64]).unwrap();
        let aux = slot.load(fx, Type::I32, MemFlags::default());
        let f0 = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(0));
        let f1 = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(1));
        f0.write_cvalue(fx, CValue::by_val(tsc, f0.layout()));
        f1.write_cvalue(fx, CValue::by_val(aux, f1.layout()));
        return;
    }
    // RDRAND/RDSEED: returns (value, CF); the value is zero when CF is clear.
    // The helper returns the value in rax and stores CF as an i32 through its pointer.
    if let Some(width) = rest.strip_prefix("rdrand.").or_else(|| rest.strip_prefix("rdseed."))
        && matches!(width, "16" | "32" | "64")
    {
        let insn = &rest[..6];
        let (reg, ty) = match width {
            "16" => ("ax", Type::I16),
            "32" => ("eax", Type::I32),
            _ => ("rax", Type::I64),
        };
        let slot = fx.create_stack_slot(4, 4);
        let addr = slot.get_addr(fx);
        let ops = format!("\tmov r10, {{p}}\n\t{insn} {reg}\n\tsetc dl\n\tmovzx edx, dl\n\tmov dword ptr [r10], edx\n");
        let v = x86_sys_call(fx, &format!("{insn}{width}"), &ops, &[addr], &[Type::I64]).unwrap();
        let v = if ty == Type::I64 { v } else { fx.bcx.int_cast(v, ty, false) };
        let cf = slot.load(fx, Type::I32, MemFlags::default());
        let f0 = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(0));
        let f1 = ret.place_field(fx, rustc_abi::FieldIdx::from_usize(1));
        f0.write_cvalue(fx, CValue::by_val(v, f0.layout()));
        f1.write_cvalue(fx, CValue::by_val(cf, f1.layout()));
        return;
    }
    // FXSAVE/FXRSTOR (and the 64-bit REX.W forms): save or restore the x87/MMX/XMM/MXCSR
    // state of a 512-byte, 16-byte aligned area.
    if matches!(rest, "fxsave" | "fxsave64" | "fxrstor" | "fxrstor64") {
        let p = op(fx, 0).load_scalar(fx);
        x86_sys_call(fx, rest, &format!("\t{rest} [{{p}}]\n"), &[p], &[]);
        return;
    }
    // XSAVE family, (area, hi, lo): save or restore the state components
    // selected by EDX:EAX = hi:lo (ANDed with XCR0) at a 64-byte aligned area.
    // XSETBV, (xcr, hi, lo): ECX = xcr, EDX:EAX = hi:lo (ring 0 only).
    // The helper takes the address (or xcr) and the 64-bit mask hi:lo.
    if matches!(
        rest,
        "xsave" | "xsave64" | "xrstor" | "xrstor64" | "xsaveopt" | "xsaveopt64"
            | "xsavec" | "xsavec64" | "xsaves" | "xsaves64" | "xrstors" | "xrstors64" | "xsetbv"
    ) {
        let first = op(fx, 0).load_scalar(fx);
        let first = fx.bcx.int_cast(first, Type::I64, false);
        let hi = op(fx, 1).load_scalar(fx);
        let lo = op(fx, 2).load_scalar(fx);
        let hi = fx.bcx.int_cast(hi, Type::I64, false);
        let lo = fx.bcx.int_cast(lo, Type::I64, false);
        let k32 = fx.bcx.iconst(Type::I64, 32);
        let hi = fx.bcx.ishl(hi, k32);
        let mask = fx.bcx.bor(hi, lo);
        let ops = if rest == "xsetbv" {
            "\tmov rax, {q}\n\tmov rdx, {q}\n\tshr rdx, 32\n\tmov rcx, {p}\n\txsetbv\n".to_string()
        } else {
            format!("\tmov rax, {{q}}\n\tmov rdx, {{q}}\n\tshr rdx, 32\n\t{rest} [{{p}}]\n")
        };
        x86_sys_call(fx, rest, &ops, &[first, mask], &[]);
        return;
    }
    let packed = match base {
        "pshuf.b" => Some(("__forge_x86_pshufb", true)),
        "pmulhu.w" => Some(("__forge_x86_pmulhuw", true)),
        "pmulh.w" => Some(("__forge_x86_pmulhw", true)),
        "psign.b" => Some(("__forge_x86_psignb", false)),
        "psign.w" => Some(("__forge_x86_psignw", false)),
        "psign.d" => Some(("__forge_x86_psignd", false)),
        "pmadd.ub.sw" => Some(("__forge_x86_pmaddubsw", false)),
        "pmul.hr.sw" => Some(("__forge_x86_pmulhrsw", false)),
        "packusdw" => Some(("__forge_x86_packusdw", false)),
        _ => None,
    };
    if is_x86_64(fx)
        && let Some((instruction, has_avx2)) = packed
        && matches!(ret.layout().size.bytes(), 16 | 32)
    {
        // AVX2 applies these operations independently to each 128-bit half.
        let (x, y) = (op(fx, 0), op(fx, 1));
        if has_avx2 && ret.layout().size.bytes() == 32 && win_avx2(fx) {
            avx2_binary(fx, &format!("__forge_x86_avx2_{}", &instruction["__forge_x86_".len()..]), x, y, ret);
            return;
        }
        let arguments = &[Type::V128, Type::V128];
        if ret.layout().size.bytes() == 16 {
            let (a, b) = (x.load_scalar(fx), y.load_scalar(fx));
            let v = fx.lib_call(instruction, arguments, &[Type::V128], &[a, b])[0];
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        } else {
            let (a, b) = (load_chunks(fx, x, 2), load_chunks(fx, y, 2));
            let v: Vec<_> = a.into_iter().zip(b).map(|(x, y)| {
                fx.lib_call(instruction, arguments, &[Type::V128], &[x, y])[0]
            }).collect();
            store_chunks(fx, ret, &v);
        }
        return;
    }
    match base {
        // PACK{US,SS}{WB,DW} saturate signed lanes to half-width lanes. In
        // each 128-bit half, the first operand supplies the low half of the
        // result and the second the rest (AVX2 packs each half on its own).
        "packuswb" | "packsswb" | "packusdw" | "packssdw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let input = lanes(fx, x.layout().ty);
            let output = lanes(fx, ret.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let bits = output.ty.bits();
            let (min, max) = if base.starts_with("packus") {
                (0, (1i64 << bits) - 1)
            } else {
                (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
            };
            let min = fx.bcx.iconst(input.ty, min);
            let max = fx.bcx.iconst(input.ty, max);
            let per_half = 16 / input.layout.size.bytes();
            for group in 0..input.count / per_half {
                for (side, source) in [(0, px), (per_half, py)] {
                    for i in 0..per_half {
                        let value = read_lane(fx, source, &input, group * per_half + i);
                        let raised = fx.bcx.binary(BinaryOp::Smax, value, min);
                        let clamped = fx.bcx.binary(BinaryOp::Smin, raised, max);
                        let narrow = fx.bcx.int_cast(clamped, output.ty, false);
                        write_lane(fx, d.ptr, &output, 2 * group * per_half + side + i, narrow);
                    }
                }
            }
            finish_dest(fx, d);
        }
        // Per-lane variable shifts: a count of the lane width or more gives 0
        // (sign fill for psrav).
        "psllv.d" | "psllv.q" | "psrlv.d" | "psrlv.q" | "psrav.d" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let bits = i64::from(l.ty.bits());
            let top = fx.bcx.iconst(l.ty, bits - 1);
            let zero = fx.bcx.iconst(l.ty, 0);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let n = read_lane(fx, py, &l, i);
                let wide = fx.bcx.icmp_imm(IntCC::Uge, n, bits);
                let in_range = fx.bcx.select(wide, top, n);
                let v = match base {
                    "psllv.d" | "psllv.q" => fx.bcx.ishl(a, in_range),
                    "psrav.d" => fx.bcx.sshr(a, in_range),
                    _ => fx.bcx.ushr(a, in_range),
                };
                let v = if base == "psrav.d" { v } else { fx.bcx.select(wide, zero, v) };
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // High half of the 16x16 product.
        "pmulhu.w" | "pmulh.w" => {
            let signed = base == "pmulh.w";
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let wa = fx.bcx.int_cast(a, Type::I32, signed);
                let wb = fx.bcx.int_cast(b, Type::I32, signed);
                let p = fx.bcx.imul(wa, wb);
                let sh = fx.bcx.iconst(Type::I32, 16);
                let hi = fx.bcx.ushr(p, sh);
                let v = fx.bcx.int_cast(hi, l.ty, false);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // r[i] = a[2i] * b[2i] + a[2i+1] * b[2i+1] (i16 lanes -> i32 lanes).
        "pmadd.wd" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for i in 0..rl.count {
                let mut sum = fx.bcx.iconst(Type::I32, 0);
                for j in [2 * i, 2 * i + 1] {
                    let a = read_lane(fx, px, &l, j);
                    let b = read_lane(fx, py, &l, j);
                    let wa = fx.bcx.int_cast(a, Type::I32, true);
                    let wb = fx.bcx.int_cast(b, Type::I32, true);
                    let p = fx.bcx.imul(wa, wb);
                    sum = fx.bcx.iadd(sum, p);
                }
                write_lane(fx, d.ptr, &rl, i, sum);
            }
            finish_dest(fx, d);
        }
        // r[i] = b[i] < 0 ? -a[i] : b[i] == 0 ? 0 : a[i] (wrapping negation).
        "psign.b" | "psign.w" | "psign.d" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let zero = fx.bcx.iconst(l.ty, 0);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let negated = fx.bcx.isub(zero, a);
                let negative = fx.bcx.icmp_imm(IntCC::Slt, b, 0);
                let is_zero = fx.bcx.icmp_imm(IntCC::Eq, b, 0);
                let v = fx.bcx.select(negative, negated, a);
                let v = fx.bcx.select(is_zero, zero, v);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // r[i] = (a[i] + b[i] + 1) >> 1, unsigned, without overflow.
        "pavg.b" | "pavg.w" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let wa = fx.bcx.int_cast(a, Type::I32, false);
                let wb = fx.bcx.int_cast(b, Type::I32, false);
                let s = fx.bcx.iadd(wa, wb);
                let s = fx.bcx.iadd_imm(s, 1);
                let one = fx.bcx.iconst(Type::I32, 1);
                let s = fx.bcx.ushr(s, one);
                let v = fx.bcx.int_cast(s, l.ty, false);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // r[i] = sat_i16(ua[2i] * sb[2i] + ua[2i+1] * sb[2i+1]): unsigned bytes
        // of the first operand times signed bytes of the second.
        "pmadd.ub.sw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let (min, max) = (fx.bcx.iconst(Type::I32, -32768), fx.bcx.iconst(Type::I32, 32767));
            for i in 0..rl.count {
                let mut sum = fx.bcx.iconst(Type::I32, 0);
                for j in [2 * i, 2 * i + 1] {
                    let a = read_lane(fx, px, &l, j);
                    let b = read_lane(fx, py, &l, j);
                    let wa = fx.bcx.int_cast(a, Type::I32, false);
                    let wb = fx.bcx.int_cast(b, Type::I32, true);
                    let p = fx.bcx.imul(wa, wb);
                    sum = fx.bcx.iadd(sum, p);
                }
                let sum = fx.bcx.binary(BinaryOp::Smax, sum, min);
                let sum = fx.bcx.binary(BinaryOp::Smin, sum, max);
                let v = fx.bcx.int_cast(sum, rl.ty, false);
                write_lane(fx, d.ptr, &rl, i, v);
            }
            finish_dest(fx, d);
        }
        // r[i] = ((a[i] * b[i] >> 14) + 1) >> 1: the rounded high half.
        "pmul.hr.sw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let (fourteen, one) = (fx.bcx.iconst(Type::I32, 14), fx.bcx.iconst(Type::I32, 1));
            for i in 0..l.count {
                let a = read_lane(fx, px, &l, i);
                let b = read_lane(fx, py, &l, i);
                let wa = fx.bcx.int_cast(a, Type::I32, true);
                let wb = fx.bcx.int_cast(b, Type::I32, true);
                let p = fx.bcx.imul(wa, wb);
                let p = fx.bcx.sshr(p, fourteen);
                let p = fx.bcx.iadd_imm(p, 1);
                let p = fx.bcx.sshr(p, one);
                let v = fx.bcx.int_cast(p, l.ty, false);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // Lane permutes by a run-time index vector (second operand):
        // permd/permps pick from all 8 lanes (index & 7); vpermilvar picks
        // within the result lane's own 128-bit half (ps: index & 3, pd: bit 1).
        "permd" | "permps" | "vpermilvar.ps" | "vpermilvar.pd" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let il = lanes(fx, y.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let ptr = fx.ptr_ty();
            let size = l.layout.size.bytes();
            let per_half = 16 / size;
            let data = px.get_addr(fx);
            for i in 0..l.count {
                let k = read_lane(fx, py, &il, i);
                let k = fx.bcx.int_cast(k, ptr, false);
                let k = match base {
                    "permd" | "permps" => fx.bcx.band_imm(k, 7),
                    "vpermilvar.ps" => fx.bcx.band_imm(k, 3),
                    _ => {
                        let one = fx.bcx.iconst(ptr, 1);
                        let k = fx.bcx.ushr(k, one);
                        fx.bcx.band_imm(k, 1)
                    }
                };
                let k = if base.starts_with("perm") { k } else { fx.bcx.iadd_imm(k, (i / per_half * per_half) as i64) };
                let offset = fx.bcx.imul_imm(k, size as i64);
                let at = fx.bcx.iadd(data, offset);
                let v = fx.bcx.load(l.ty, MemFlags::NOTRAP, at, 0);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // PTEST/VTEST flags: ZF = (a & b) == 0, CF = (!a & b) == 0, over all
        // bits (ptest) or only the lanes' sign bits (vtest). testz returns ZF,
        // testc CF, testnzc !ZF && !CF.
        "ptestnzc" | "vtestz.ps" | "vtestc.ps" | "vtestnzc.ps" | "vtestz.pd" | "vtestc.pd" | "vtestnzc.pd" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let size = x.layout().size.bytes();
            let (px, py) = (mem(fx, x), mem(fx, y));
            let bits: i64 = if base.ends_with(".ps") {
                0x8000_0000_8000_0000_u64 as i64
            } else if base.ends_with(".pd") {
                i64::MIN
            } else {
                -1
            };
            let (mut and, mut andn) = (fx.bcx.iconst(Type::I64, 0), fx.bcx.iconst(Type::I64, 0));
            for off in (0..size).step_by(8) {
                let a = px.offset_i64(fx, off as i64).load(fx, Type::I64, MemFlags::default());
                let b = py.offset_i64(fx, off as i64).load(fx, Type::I64, MemFlags::default());
                let b = fx.bcx.band_imm(b, bits);
                let both = fx.bcx.band(a, b);
                and = fx.bcx.bor(and, both);
                let ones = fx.bcx.iconst(Type::I64, -1);
                let not_a = fx.bcx.bxor(a, ones);
                let only_b = fx.bcx.band(not_a, b);
                andn = fx.bcx.bor(andn, only_b);
            }
            let zf = fx.bcx.icmp_imm(IntCC::Eq, and, 0);
            let cf = fx.bcx.icmp_imm(IntCC::Eq, andn, 0);
            let flag = if base.starts_with("vtestz") {
                zf
            } else if base.starts_with("vtestc") {
                cf
            } else {
                let nz = fx.bcx.icmp_imm(IntCC::Ne, and, 0);
                let nc = fx.bcx.icmp_imm(IntCC::Ne, andn, 0);
                fx.bcx.band(nz, nc)
            };
            let r = fx.bcx.int_cast(flag, Type::I32, false);
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        // r[0] = min of the eight u16 lanes, r[1] = its lowest index, rest 0.
        "phminposuw" => {
            let x = op(fx, 0);
            if is_x86_64(fx) && ret.layout().size.bytes() == 16 {
                let a = x.load_scalar(fx);
                let r = fx.lib_call("__forge_x86_phminposuw", &[Type::V128], &[Type::V128], &[a])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                return;
            }
            let l = lanes(fx, x.layout().ty);
            let px = mem(fx, x);
            let d = dest(fx, ret);
            let mut min = read_lane(fx, px, &l, 0);
            let mut index = fx.bcx.iconst(l.ty, 0);
            for i in 1..l.count {
                let v = read_lane(fx, px, &l, i);
                let lower = fx.bcx.icmp(IntCC::Ult, v, min);
                min = fx.bcx.select(lower, v, min);
                let at = fx.bcx.iconst(l.ty, i as i64);
                index = fx.bcx.select(lower, at, index);
            }
            write_lane(fx, d.ptr, &l, 0, min);
            write_lane(fx, d.ptr, &l, 1, index);
            let zero = fx.bcx.iconst(l.ty, 0);
            for i in 2..l.count {
                write_lane(fx, d.ptr, &l, i, zero);
            }
            finish_dest(fx, d);
        }
        // Sum of absolute differences of each group of 8 bytes (-> u64 lanes).
        "psad.bw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let rl = lanes(fx, ret.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for i in 0..rl.count {
                let mut sum = fx.bcx.iconst(Type::I64, 0);
                for j in 8 * i..8 * i + 8 {
                    let a = read_lane(fx, px, &l, j);
                    let b = read_lane(fx, py, &l, j);
                    let hi = fx.bcx.binary(BinaryOp::Umax, a, b);
                    let lo = fx.bcx.binary(BinaryOp::Umin, a, b);
                    let diff = fx.bcx.isub(hi, lo);
                    let w = fx.bcx.int_cast(diff, Type::I64, false);
                    sum = fx.bcx.iadd(sum, w);
                }
                write_lane(fx, d.ptr, &rl, i, sum);
            }
            finish_dest(fx, d);
        }
        // Byte shuffle within each 16-byte group:
        // r[i] = idx[i] & 0x80 ? 0 : a[group + (idx[i] & 15)].
        // A loop over the bytes, not one copy of the body per byte (SSSE3
        // and AVX2 code is only reached with those features enabled, which
        // `cpuid` hides; unrolled, they were 7% of an x86-64 regex binary).
        "pshuf.b" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let (tbase, kbase, dbase) = (px.get_addr(fx), py.get_addr(fx), d.ptr.get_addr(fx));
            let head = fx.bcx.create_block();
            let ptr = fx.ptr_ty();
            let i = fx.bcx.append_block_param(head, ptr);
            let exit = fx.bcx.create_block();
            let start = fx.bcx.iconst(ptr, 0);
            fx.bcx.jump(head, &[start]);
            fx.bcx.switch_to_block(head);
            let ka = fx.bcx.iadd(kbase, i);
            let k = fx.bcx.load(Type::I8, MemFlags::NOTRAP, ka, 0);
            let k64 = fx.bcx.int_cast(k, Type::PTR, false);
            let zero = fx.bcx.icmp_imm(IntCC::Ugt, k64, 127);
            let low = fx.bcx.band_imm(k64, 15);
            let group = fx.bcx.band_imm(i, !15);
            let a = fx.bcx.iadd(tbase, group);
            let a = fx.bcx.iadd(a, low);
            let v = fx.bcx.load(Type::I8, MemFlags::NOTRAP, a, 0);
            let z = fx.bcx.iconst(Type::I8, 0);
            let v = fx.bcx.select(zero, z, v);
            let da = fx.bcx.iadd(dbase, i);
            fx.bcx.store(MemFlags::default(), v, da, 0);
            let next = fx.bcx.iadd_imm(i, 1);
            let more = fx.bcx.icmp_imm(IntCC::Ult, next, l.count as i64);
            fx.bcx.brif(more, head, &[next], exit, &[]);
            fx.bcx.switch_to_block(exit);
            finish_dest(fx, d);
        }
        // MPSADBW: in each 128-bit half, word j (0..8) is the sum over k < 4 of
        // |a[4 * imm[2] + j + k] - b[4 * imm[1:0] + k]|. The AVX2 form uses
        // imm[2:0] for the low half and imm[5:3] for the high half.
        "mpsadbw" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let control = op(fx, 2).load_scalar(fx);
            let imm = const_int_operand(fx.bcx.func, control);
            if is_x86_64(fx)
                && let Some(imm) = imm
                && matches!(ret.layout().size.bytes(), 16 | 32)
            {
                let args_ty = &[Type::V128, Type::V128];
                if ret.layout().size.bytes() == 16 {
                    let (a, b) = (x.load_scalar(fx), y.load_scalar(fx));
                    let name = format!("__forge_x86_mpsadbw_{}", (imm as u8) & 7);
                    let r = fx.lib_call(&name, args_ty, &[Type::V128], &[a, b])[0];
                    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                } else {
                    let (a, b) = (load_chunks(fx, x, 2), load_chunks(fx, y, 2));
                    let v: Vec<_> = a.into_iter().zip(b).enumerate().map(|(half, (a, b))| {
                        let m = ((imm as u64) >> (3 * half)) & 7;
                        let name = format!("__forge_x86_mpsadbw_{m}");
                        fx.lib_call(&name, args_ty, &[Type::V128], &[a, b])[0]
                    }).collect();
                    store_chunks(fx, ret, &v);
                }
                return;
            }
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            for half in 0..ret.layout().size.bytes() as i64 / 16 {
                let (mut pa, mut pb) = (px.offset_i64(fx, 16 * half), py.offset_i64(fx, 16 * half));
                if let Some(imm) = imm {
                    let m = ((imm as u64) >> (3 * half)) & 7;
                    pa = pa.offset_i64(fx, (m & 4) as i64);
                    pb = pb.offset_i64(fx, (m & 3) as i64 * 4);
                } else {
                    let c = fx.bcx.int_cast(control, Type::PTR, false);
                    let shift = fx.bcx.iconst(Type::PTR, 3 * half);
                    let c = fx.bcx.ushr(c, shift);
                    let a_off = fx.bcx.band_imm(c, 4);
                    let b_off = fx.bcx.band_imm(c, 3);
                    let b_off = fx.bcx.imul_imm(b_off, 4);
                    pa = pa.offset_value(fx, a_off);
                    pb = pb.offset_value(fx, b_off);
                }
                let a: Vec<Value> = (0..11).map(|i| pa.offset_i64(fx, i).load(fx, Type::I8, MemFlags::default())).collect();
                let b: Vec<Value> = (0..4).map(|i| pb.offset_i64(fx, i).load(fx, Type::I8, MemFlags::default())).collect();
                for j in 0..8usize {
                    let mut sum = fx.bcx.iconst(Type::I16, 0);
                    for k in 0..4usize {
                        let hi = fx.bcx.binary(BinaryOp::Umax, a[j + k], b[k]);
                        let lo = fx.bcx.binary(BinaryOp::Umin, a[j + k], b[k]);
                        let diff = fx.bcx.isub(hi, lo);
                        let w = fx.bcx.int_cast(diff, Type::I16, false);
                        sum = fx.bcx.iadd(sum, w);
                    }
                    d.ptr.offset_i64(fx, 16 * half + 2 * j as i64).store(fx, sum, MemFlags::default());
                }
            }
            finish_dest(fx, d);
        }
        // LDDQU (`sse3.ldu.dq`, `avx.ldu.dq.256`): an unaligned load.
        "ldu.dq" => {
            let addr = op(fx, 0).load_scalar(fx);
            let bytes = ret.layout().size.bytes();
            if bytes == 16 {
                let v = fx.bcx.load(Type::V128, MemFlags::default(), addr, 0);
                ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
            } else if bytes == 32 {
                let lo = fx.bcx.load(Type::V128, MemFlags::default(), addr, 0);
                let hi = fx.bcx.load(Type::V128, MemFlags::default(), addr, 16);
                store_chunks(fx, ret, &[lo, hi]);
            } else {
                let d = dest(fx, ret);
                let dst = d.ptr.get_addr(fx);
                let len = fx.bcx.iconst(fx.ptr_ty(), bytes as i64);
                fx.bcx.memop(forge_ir::MemOpKind::Copy, dst, addr, len);
                finish_dest(fx, d);
            }
        }
        // LDMXCSR: loads the SSE control/status register from a 32-bit memory operand.
        "ldmxcsr" if feature == "sse" => {
            let p = op(fx, 0).load_scalar(fx);
            x86_sys_call(fx, "ldmxcsr", "\tldmxcsr dword ptr [{p}]\n", &[p], &[]);
        }
        // STMXCSR: stores the SSE control/status register to a 32-bit memory operand.
        "stmxcsr" if feature == "sse" => {
            let p = op(fx, 0).load_scalar(fx);
            x86_sys_call(fx, "stmxcsr", "\tstmxcsr dword ptr [{p}]\n", &[p], &[]);
        }
        // CLFLUSH: flushes the cache line containing the address; no architectural data change.
        "clflush" if feature == "sse2" => {
            let p = op(fx, 0).load_scalar(fx);
            x86_sys_call(fx, "clflush", "\tclflush byte ptr [{p}]\n", &[p], &[]);
        }
        // MASKMOVDQU (a, mask, ptr): byte i of `a` is stored to ptr[i] iff the
        // top bit of mask byte i is set; unselected bytes are left untouched.
        "maskmov.dqu" if feature == "sse2" => {
            let (x, m) = (op(fx, 0), op(fx, 1));
            let dst = op(fx, 2).load_scalar(fx);
            let (px, pm) = (mem(fx, x), mem(fx, m));
            let (abase, mbase) = (px.get_addr(fx), pm.get_addr(fx));
            let ptr = fx.ptr_ty();
            let head = fx.bcx.create_block();
            let i = fx.bcx.append_block_param(head, ptr);
            let store = fx.bcx.create_block();
            let next = fx.bcx.create_block();
            let exit = fx.bcx.create_block();
            let start = fx.bcx.iconst(ptr, 0);
            fx.bcx.jump(head, &[start]);
            fx.bcx.switch_to_block(head);
            let ma = fx.bcx.iadd(mbase, i);
            let k = fx.bcx.load(Type::I8, MemFlags::NOTRAP, ma, 0);
            let k64 = fx.bcx.int_cast(k, ptr, false);
            let selected = fx.bcx.icmp_imm(IntCC::Ugt, k64, 127);
            fx.bcx.brif(selected, store, &[], next, &[]);
            fx.bcx.switch_to_block(store);
            let aa = fx.bcx.iadd(abase, i);
            let v = fx.bcx.load(Type::I8, MemFlags::NOTRAP, aa, 0);
            let da = fx.bcx.iadd(dst, i);
            fx.bcx.store(MemFlags::default(), v, da, 0);
            fx.bcx.jump(next, &[]);
            fx.bcx.switch_to_block(next);
            let n = fx.bcx.iadd_imm(i, 1);
            let more = fx.bcx.icmp_imm(IntCC::Ult, n, 16);
            fx.bcx.brif(more, head, &[n], exit, &[]);
            fx.bcx.switch_to_block(exit);
        }
        // BEXTR (BMI1, and TBM's BEXTRI with an immediate control): the
        // `len` bits of `x` from bit `start`, start = ctl[7:0],
        // len = ctl[15:8]; bits past the operand width read as zero.
        "bextr.32" | "bextr.64" | "bextri.u32" | "bextri.u64" => {
            let x = op(fx, 0).load_scalar(fx);
            let ctl = op(fx, 1).load_scalar(fx);
            let ty = fx.bcx.ty(x);
            if has_x86_feature(fx, "bmi1") && matches!(ty, Type::I32 | Type::I64) {
                let ctl = if fx.bcx.ty(ctl) == ty { ctl } else { fx.bcx.int_cast(ctl, ty, false) };
                let name = if ty == Type::I64 { "__forge_x86_bextr_64" } else { "__forge_x86_bextr_32" };
                let r = fx.lib_call(name, &[ty, ty], &[ty], &[x, ctl])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                return;
            }
            let width = i64::from(ty.bits());
            let start = fx.bcx.band_imm(ctl, 0xFF);
            let eight = fx.bcx.iconst(ty, 8);
            let len = fx.bcx.ushr(ctl, eight);
            let len = fx.bcx.band_imm(len, 0xFF);
            let zero = fx.bcx.iconst(ty, 0);
            let shifted = fx.bcx.ushr(x, start);
            let past = fx.bcx.icmp_imm(IntCC::Uge, start, width);
            let shifted = fx.bcx.select(past, zero, shifted);
            let r = low_bits(fx, shifted, len);
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        // BZHI (BMI2): `x` with the bits from index n = idx[7:0] up cleared.
        "bzhi.32" | "bzhi.64" => {
            let x = op(fx, 0).load_scalar(fx);
            let idx = op(fx, 1).load_scalar(fx);
            let ty = fx.bcx.ty(x);
            if has_x86_feature(fx, "bmi2") && matches!(ty, Type::I32 | Type::I64) {
                let idx = if fx.bcx.ty(idx) == ty { idx } else { fx.bcx.int_cast(idx, ty, false) };
                let name = if ty == Type::I64 { "__forge_x86_bzhi_64" } else { "__forge_x86_bzhi_32" };
                let r = fx.lib_call(name, &[ty, ty], &[ty], &[x, idx])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                return;
            }
            let n = fx.bcx.band_imm(idx, 0xFF);
            let r = low_bits(fx, x, n);
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        // PDEP / PEXT (BMI2): a loop over the mask's bit positions. PDEP puts
        // the next low bit of `x` at each set mask bit; PEXT gathers the bits
        // of `x` under the mask into the low bits of the result.
        "pdep.32" | "pdep.64" | "pext.32" | "pext.64" => {
            let x = op(fx, 0).load_scalar(fx);
            let mask = op(fx, 1).load_scalar(fx);
            let ty = fx.bcx.ty(x);
            let deposit = base.starts_with("pdep");
            if has_x86_feature(fx, "bmi2") && matches!(ty, Type::I32 | Type::I64) {
                let mask = if fx.bcx.ty(mask) == ty { mask } else { fx.bcx.int_cast(mask, ty, false) };
                let name = match (deposit, ty == Type::I64) {
                    (true, false) => "__forge_x86_pdep_32",
                    (true, true) => "__forge_x86_pdep_64",
                    (false, false) => "__forge_x86_pext_32",
                    (false, true) => "__forge_x86_pext_64",
                };
                let r = fx.lib_call(name, &[ty, ty], &[ty], &[x, mask])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                return;
            }
            let head = fx.bcx.create_block();
            let i = fx.bcx.append_block_param(head, ty);
            let acc = fx.bcx.append_block_param(head, ty);
            let k = fx.bcx.append_block_param(head, ty);
            let exit = fx.bcx.create_block();
            let r = fx.bcx.append_block_param(exit, ty);
            let zero = fx.bcx.iconst(ty, 0);
            fx.bcx.jump(head, &[zero, zero, zero]);
            fx.bcx.switch_to_block(head);
            let m = fx.bcx.ushr(mask, i);
            let selected = fx.bcx.band_imm(m, 1);
            let (from, to) = if deposit { (k, i) } else { (i, k) };
            let bit = fx.bcx.ushr(x, from);
            let bit = fx.bcx.band(bit, selected);
            let bit = fx.bcx.ishl(bit, to);
            let acc = fx.bcx.bor(acc, bit);
            let k = fx.bcx.iadd(k, selected);
            let next = fx.bcx.iadd_imm(i, 1);
            let more = fx.bcx.icmp_imm(IntCC::Ult, next, i64::from(ty.bits()));
            fx.bcx.brif(more, head, &[next, acc, k], exit, &[acc]);
            fx.bcx.switch_to_block(exit);
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        // ROUNDPS/PD/SS/SD: imm[1:0] = nearest-even, floor, ceil, truncate;
        // imm[2] = use MXCSR.RC instead, which Rust code runs with at its
        // default, round to nearest even. imm[3] only masks the precision
        // exception. The scalar forms round lane 0 of the second operand and
        // copy the other lanes of the first.
        "round.ps" | "round.pd" | "round.ss" | "round.sd" => {
            let scalar = matches!(base, "round.ss" | "round.sd");
            let (x, src, imm) = if scalar { (op(fx, 0), op(fx, 1), op(fx, 2)) } else { (op(fx, 0), op(fx, 0), op(fx, 1)) };
            let imm = imm.load_scalar(fx);
            let imm_const = const_int_operand(fx.bcx.func, imm);
            if is_x86_64(fx)
                && let Some(c) = imm_const
                && (ret.layout().size.bytes() == 16 || (!scalar && ret.layout().size.bytes() == 32))
            {
                let suffix = &base["round.".len()..];
                let name = format!("__forge_x86_round{suffix}_{}", c as u8);
                if scalar {
                    let (a, b) = (x.load_scalar(fx), src.load_scalar(fx));
                    let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
                    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                } else if ret.layout().size.bytes() == 16 {
                    let a = x.load_scalar(fx);
                    let r = fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0];
                    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                } else {
                    let a = load_chunks(fx, x, 2);
                    let v: Vec<_> = a.into_iter().map(|a| {
                        fx.lib_call(&name, &[Type::V128], &[Type::V128], &[a])[0]
                    }).collect();
                    store_chunks(fx, ret, &v);
                }
                return;
            }
            let imm = fx.bcx.int_cast(imm, Type::I32, false);
            // Mode index 0..4 into `modes`; with imm[2] set, 0 (nearest even).
            let mode = match imm_const {
                Some(i) => Err(if i & 4 != 0 { 0 } else { (i & 3) as usize }),
                None => {
                    let low = fx.bcx.band_imm(imm, 3);
                    let bit = fx.bcx.band_imm(imm, 4);
                    let mxcsr = fx.bcx.icmp_imm(IntCC::Ne, bit, 0);
                    let zero = fx.bcx.iconst(Type::I32, 0);
                    Ok(fx.bcx.select(mxcsr, zero, low))
                }
            };
            let modes = [UnaryOp::Nearest, UnaryOp::Floor, UnaryOp::Ceil, UnaryOp::FTrunc];
            let l = lanes(fx, x.layout().ty);
            let (px, ps) = (mem(fx, x), mem(fx, src));
            let d = dest(fx, ret);
            for i in 0..l.count {
                if scalar && i > 0 {
                    let v = read_lane(fx, px, &l, i);
                    write_lane(fx, d.ptr, &l, i, v);
                    continue;
                }
                let v = read_lane(fx, ps, &l, i);
                let r = match mode {
                    Err(k) => fx.bcx.unary(modes[k], l.ty, v),
                    Ok(mode) => {
                        let mut r = fx.bcx.unary(modes[0], l.ty, v);
                        for (k, &u) in modes.iter().enumerate().skip(1) {
                            let rounded = fx.bcx.unary(u, l.ty, v);
                            let hit = fx.bcx.icmp_imm(IntCC::Eq, mode, k as i64);
                            r = fx.bcx.select(hit, rounded, r);
                        }
                        r
                    }
                };
                write_lane(fx, d.ptr, &l, i, r);
            }
            finish_dest(fx, d);
        }
        // CVTSD2SS: lane 0 is the second operand's low double rounded to
        // f32 (MXCSR's default, nearest even); the other lanes are the first's.
        "cvtsd2ss" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let (l, yl) = (lanes(fx, x.layout().ty), lanes(fx, y.layout().ty));
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let low = read_lane(fx, py, &yl, 0);
            let low = fx.bcx.unary(UnaryOp::FDemote, Type::F32, low);
            write_lane(fx, d.ptr, &l, 0, low);
            for i in 1..l.count {
                let v = read_lane(fx, px, &l, i);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // INSERTPS: b[imm[7:6]] replaces a[imm[5:4]], then the lanes set in
        // imm[3:0] become +0.0.
        "insertps" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let imm = op(fx, 2).load_scalar(fx);
            if is_x86_64(fx)
                && let Some(c) = const_int_operand(fx.bcx.func, imm)
                && ret.layout().size.bytes() == 16
            {
                let (a, b) = (x.load_scalar(fx), y.load_scalar(fx));
                let name = format!("__forge_x86_insertps_{}", c as u8);
                let r = fx.lib_call(&name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                return;
            }
            let imm = fx.bcx.int_cast(imm, Type::I32, false);
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let six = fx.bcx.iconst(Type::I32, 6);
            let from = fx.bcx.ushr(imm, six);
            let from = fx.bcx.band_imm(from, 3);
            let four = fx.bcx.iconst(Type::I32, 4);
            let to = fx.bcx.ushr(imm, four);
            let to = fx.bcx.band_imm(to, 3);
            let mut picked = read_lane(fx, py, &l, 0);
            for k in 1..l.count {
                let v = read_lane(fx, py, &l, k);
                let hit = fx.bcx.icmp_imm(IntCC::Eq, from, k as i64);
                picked = fx.bcx.select(hit, v, picked);
            }
            let zero = fx.bcx.f32const(0.0);
            for i in 0..l.count {
                let v = read_lane(fx, px, &l, i);
                let here = fx.bcx.icmp_imm(IntCC::Eq, to, i as i64);
                let v = fx.bcx.select(here, picked, v);
                let cleared = imm_bit(fx, imm, i as i64);
                let v = fx.bcx.select(cleared, zero, v);
                write_lane(fx, d.ptr, &l, i, v);
            }
            finish_dest(fx, d);
        }
        // DPPS/DPPD (and VDPPS per 128-bit half): the products of the lanes
        // set in imm[7:4] (+0.0 for the others) are summed pairwise,
        // (p0 + p1) + (p2 + p3); the sum goes to the lanes set in imm[3:0]
        // and +0.0 to the rest.
        "dpps" | "dppd" | "dp.ps" => {
            let (x, y) = (op(fx, 0), op(fx, 1));
            let imm = op(fx, 2).load_scalar(fx);
            if is_x86_64(fx)
                && let Some(c) = const_int_operand(fx.bcx.func, imm)
                && (ret.layout().size.bytes() == 16 || (base != "dppd" && ret.layout().size.bytes() == 32))
            {
                let helper = if base == "dppd" { "dppd" } else { "dpps" };
                let name = format!("__forge_x86_{helper}_{}", c as u8);
                let args_ty = &[Type::V128, Type::V128];
                if ret.layout().size.bytes() == 16 {
                    let (a, b) = (x.load_scalar(fx), y.load_scalar(fx));
                    let r = fx.lib_call(&name, args_ty, &[Type::V128], &[a, b])[0];
                    ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
                } else {
                    let (a, b) = (load_chunks(fx, x, 2), load_chunks(fx, y, 2));
                    let v: Vec<_> = a.into_iter().zip(b).map(|(a, b)| {
                        fx.lib_call(&name, args_ty, &[Type::V128], &[a, b])[0]
                    }).collect();
                    store_chunks(fx, ret, &v);
                }
                return;
            }
            let imm = fx.bcx.int_cast(imm, Type::I32, false);
            let l = lanes(fx, x.layout().ty);
            let (px, py) = (mem(fx, x), mem(fx, y));
            let d = dest(fx, ret);
            let group = if l.ty == Type::F64 { 2 } else { 4 };
            let zero = if l.ty == Type::F64 { fx.bcx.f64const(0.0) } else { fx.bcx.f32const(0.0) };
            for start in (0..l.count).step_by(group as usize) {
                let mut products = Vec::new();
                for k in 0..group {
                    let a = read_lane(fx, px, &l, start + k);
                    let b = read_lane(fx, py, &l, start + k);
                    let p = fx.bcx.binary(BinaryOp::Fmul, a, b);
                    let used = imm_bit(fx, imm, 4 + k as i64);
                    products.push(fx.bcx.select(used, p, zero));
                }
                while products.len() > 1 {
                    products = products.chunks(2).map(|p| fx.bcx.binary(BinaryOp::Fadd, p[0], p[1])).collect();
                }
                for k in 0..group {
                    let written = imm_bit(fx, imm, k as i64);
                    let v = fx.bcx.select(written, products[0], zero);
                    write_lane(fx, d.ptr, &l, start + k, v);
                }
            }
            finish_dest(fx, d);
        }
        // AES-NI (VAES: the same per 128-bit lane): one AES round, InvMixColumns
        // or the key-schedule assist, on state bytes in column-major order.
        _ if feature == "aesni" && matches!(
            base.trim_end_matches(".512"),
            "aesenc" | "aesenclast" | "aesdec" | "aesdeclast" | "aesimc" | "aeskeygenassist"
        ) => {
            codegen_x86_aes(fx, base.trim_end_matches(".512"), args, ret);
        }
        // AVX2 gathers, (src, base, offsets, mask, scale): lane i is
        // [base + sext(offsets[i]) * scale] if the sign bit of mask[i] is set,
        // else src[i]. Only min(result, offset lanes) lanes take part, the rest
        // of the result is zero. Masked-off lanes are not loaded.
        "gather.d.d" | "gather.d.q" | "gather.q.d" | "gather.q.q"
        | "gather.d.ps" | "gather.d.pd" | "gather.q.ps" | "gather.q.pd" => {
            let (src, offsets, mask) = (op(fx, 0), op(fx, 2), op(fx, 3));
            let base_ptr = op(fx, 1).load_scalar(fx);
            let scale = op(fx, 4).load_scalar(fx);
            let ptr_ty = fx.ptr_ty();
            let scale = fx.bcx.int_cast(scale, ptr_ty, false);
            let rl = lanes(fx, ret.layout().ty);
            let il = lanes(fx, offsets.layout().ty);
            let n = rl.count.min(il.count);
            let esz = rl.layout.size.bytes();
            let et = if esz == 4 { Type::I32 } else { Type::I64 };
            let (ps, po, pm) = (mem(fx, src), mem(fx, offsets), mem(fx, mask));
            let d = dest(fx, ret);
            // Read every input before the first store to the result.
            let mut gathered = Vec::new();
            for i in 0..n {
                let off = po.offset_i64(fx, (i * il.layout.size.bytes()) as i64).load(fx, il.ty, MemFlags::default());
                let off = fx.bcx.int_cast(off, ptr_ty, true);
                let off = fx.bcx.imul(off, scale);
                let addr = fx.bcx.iadd(base_ptr, off);
                let m = pm.offset_i64(fx, (i * esz) as i64).load(fx, et, MemFlags::default());
                let take = fx.bcx.icmp_imm(IntCC::Slt, m, 0);
                let s = ps.offset_i64(fx, (i * esz) as i64).load(fx, et, MemFlags::default());
                gathered.push((addr, take, s));
            }
            let zero = fx.bcx.iconst(et, 0);
            for i in n..rl.count {
                d.ptr.offset_i64(fx, (i * esz) as i64).store(fx, zero, MemFlags::default());
            }
            for (i, (addr, take, s)) in gathered.into_iter().enumerate() {
                let at = (i as u64 * esz) as i64;
                d.ptr.offset_i64(fx, at).store(fx, s, MemFlags::default());
                let load_block = fx.bcx.create_block();
                let next = fx.bcx.create_block();
                fx.bcx.brif(take, load_block, &[], next, &[]);
                fx.bcx.seal_block(load_block);
                fx.bcx.switch_to_block(load_block);
                let v = fx.bcx.load(et, MemFlags::default(), addr, 0);
                d.ptr.offset_i64(fx, at).store(fx, v, MemFlags::default());
                fx.bcx.jump(next, &[]);
                fx.bcx.seal_block(next);
                fx.bcx.switch_to_block(next);
            }
            finish_dest(fx, d);
        }
        // SSE4.2 packed string compares (`pcmp{i,e}str{i,m,a,c,o,s,z}128`).
        _ if feature == "sse42" && base.starts_with("pcmp") => {
            codegen_x86_pcmpstr(fx, base.trim_end_matches("128"), args, ret, span);
        }
        // CRC-32C (Castagnoli, reflected polynomial 0x82F63B78) of the low
        // 8/16/32/64 bits of `v`.
        "crc32.32.8" | "crc32.32.16" | "crc32.32.32" | "crc32.64.64" => {
            let crc = op(fx, 0).load_scalar(fx);
            let v = op(fx, 1).load_scalar(fx);
            if is_x86_64(fx) {
                let (name, acc_ty, src_ty) = match base {
                    "crc32.32.8" => ("__forge_x86_crc32_8", Type::I32, Type::I8),
                    "crc32.32.16" => ("__forge_x86_crc32_16", Type::I32, Type::I16),
                    "crc32.32.32" => ("__forge_x86_crc32_32", Type::I32, Type::I32),
                    _ => ("__forge_x86_crc32_64", Type::I64, Type::I64),
                };
                let crc = if fx.bcx.ty(crc) == acc_ty { crc } else { fx.bcx.int_cast(crc, acc_ty, false) };
                let v = if fx.bcx.ty(v) == src_ty { v } else { fx.bcx.int_cast(v, src_ty, false) };
                let r = fx.lib_call(name, &[acc_ty, src_ty], &[acc_ty], &[crc, v])[0];
                ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
            } else {
                let bits = fx.bcx.ty(v).bits();
                let wide = if bits == 64 { Type::I64 } else { Type::I32 };
                let v = fx.bcx.int_cast(v, wide, false);
                let crc = fx.bcx.int_cast(crc, wide, false);
                let crc = if wide == Type::I64 { fx.bcx.band_imm(crc, 0xFFFF_FFFF) } else { crc };
                let mut c = fx.bcx.bxor(crc, v);
                let (one, poly, zero) = (fx.bcx.iconst(wide, 1), fx.bcx.iconst(wide, 0x82F6_3B78), fx.bcx.iconst(wide, 0));
                for _ in 0..bits {
                    let low = fx.bcx.band(c, one);
                    let set = fx.bcx.icmp_imm(IntCC::Ne, low, 0);
                    let shifted = fx.bcx.ushr(c, one);
                    let mask = fx.bcx.select(set, poly, zero);
                    c = fx.bcx.bxor(shifted, mask);
                }
                if wide == Type::I64 {
                    // The upper 32 bits of the 64-bit form are zero.
                    c = fx.bcx.band_imm(c, 0xFFFF_FFFF);
                }
                ret.write_cvalue(fx, CValue::by_val(c, ret.layout()));
            }
        }
        _ if x86_family_exposed(rest) => {
            fx.tcx.dcx().span_fatal(span, format!("LLVM intrinsic `{name}` is not supported by rustc_codegen_forge"));
        }
        // Hidden behind CPUID masking: never selected at run time.
        _ => {
            for i in 0..args.len() {
                op(fx, i);
            }
            let abort = fx.mcx.lib_func("abort", &[], &[]);
            fx.bcx.call(abort, &[], &[]);
        }
    }
}

/// Whether bit `bit` of the i32 immediate `imm` is set.
fn imm_bit(fx: &mut FunctionCx<'_, '_, '_>, imm: Value, bit: i64) -> Value {
    let masked = fx.bcx.band_imm(imm, 1 << bit);
    fx.bcx.icmp_imm(IntCC::Ne, masked, 0)
}

/// `pcmp{i,e}str{i,m,a,c,o,s,z}` (`base` without the `128`): IntRes2 of the
/// SDM's packed string compare as a bit mask over the elements of `b`, built
/// from one vector compare per element of `a`, then the selected result.
fn codegen_x86_pcmpstr<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    base: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let spec = base.strip_prefix("pcmp").unwrap_or("");
    let explicit = spec.starts_with('e');
    let kind = spec.chars().last().unwrap_or('i');
    let arg = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let (ia, ib, iimm) = if explicit { (0, 2, 4) } else { (0, 1, 2) };
    let imm = arg(fx, iimm).load_scalar(fx);
    let Some(imm) = const_int_operand(fx.bcx.func, imm).map(|v| v as u8) else {
        fx.tcx.dcx().span_fatal(span, "SSE4.2 string compare control must be an immediate byte");
    };
    let (a, b) = (arg(fx, ia).load_scalar(fx), arg(fx, ib).load_scalar(fx));
    let (words, signed, mode, polarity) = (imm & 1 != 0, imm & 2 != 0, (imm >> 2) & 3, (imm >> 4) & 3);
    let n: i64 = if words { 8 } else { 16 };
    let full: i64 = (1 << n) - 1;
    let (shape, lane_ty) = if words { (VecShape::I16x8, Type::I16) } else { (VecShape::I8x16, Type::I8) };
    let c32 = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: i64| fx.bcx.iconst(Type::I32, v);

    // Number of valid elements: up to the first zero, or |length| saturated.
    let mut lengths = [c32(fx, 0); 2];
    for (k, (v, len_arg)) in [(a, ia + 1), (b, ib + 1)].into_iter().enumerate() {
        lengths[k] = if explicit {
            let len = arg(fx, len_arg).load_scalar(fx);
            let negative = fx.bcx.icmp_imm(IntCC::Slt, len, 0);
            let negated = fx.bcx.unary(UnaryOp::Ineg, Type::I32, len);
            let abs = fx.bcx.select(negative, negated, len);
            let limit = c32(fx, n);
            fx.bcx.binary(BinaryOp::Umin, abs, limit)
        } else {
            let zero = fx.bcx.vconst(0);
            let is_zero = fx.bcx.vicmp(IntCC::Eq, shape, v, zero);
            let m = fx.bcx.vbitmask(shape, is_zero);
            let end = c32(fx, 1 << n);
            let m = fx.bcx.bor(m, end);
            fx.bcx.unary(UnaryOp::Ctz, Type::I32, m)
        };
    }
    let [la, lb] = lengths;
    let one = c32(fx, 1);
    let valid = |fx: &mut FunctionCx<'_, '_, 'tcx>, len: Value| {
        let bit = fx.bcx.ishl(one, len);
        fx.bcx.isub(bit, one)
    };
    let (av, bv) = (valid(fx, la), valid(fx, lb));
    let (full_c, all_ones) = (c32(fx, full), c32(fx, -1));
    // All ones if element `i` of `a` is valid, else zero.
    let a_valid = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: i64| {
        let k = c32(fx, i);
        let s = fx.bcx.ushr(av, k);
        let bit = fx.bcx.band_imm(s, 1);
        fx.bcx.unary(UnaryOp::Ineg, Type::I32, bit)
    };
    let splat_a = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: i64| {
        let lane = fx.bcx.extract_lane(shape, a, i as u8);
        fx.bcx.splat(shape, lane)
    };
    let cmp = |fx: &mut FunctionCx<'_, '_, 'tcx>, cc: IntCC, x: Value, y: Value| {
        let m = fx.bcx.vicmp(cc, shape, x, y);
        fx.bcx.vbitmask(shape, m)
    };
    let (ge, le) = if signed { (IntCC::Sge, IntCC::Sle) } else { (IntCC::Uge, IntCC::Ule) };

    let mut r1 = c32(fx, 0);
    match mode {
        // Equal any: some valid element of `a` equals the valid element of `b`.
        0 => {
            for i in 0..n {
                let s = splat_a(fx, i);
                let m = cmp(fx, IntCC::Eq, s, b);
                let m = fx.bcx.band(m, bv);
                let ok = a_valid(fx, i);
                let m = fx.bcx.band(m, ok);
                r1 = fx.bcx.bor(r1, m);
            }
        }
        // Ranges: a[i] <= b[j] <= a[i + 1] for a pair of valid elements.
        1 => {
            for i in (0..n).step_by(2) {
                let (lo, hi) = (splat_a(fx, i), splat_a(fx, i + 1));
                let (g, l) = (cmp(fx, ge, b, lo), cmp(fx, le, b, hi));
                let m = fx.bcx.band(g, l);
                let m = fx.bcx.band(m, bv);
                let (v0, v1) = (a_valid(fx, i), a_valid(fx, i + 1));
                let ok = fx.bcx.band(v0, v1);
                let m = fx.bcx.band(m, ok);
                r1 = fx.bcx.bor(r1, m);
            }
        }
        // Equal each: equal where both are valid, true where both are invalid.
        2 => {
            let e = cmp(fx, IntCC::Eq, a, b);
            let both = fx.bcx.band(av, bv);
            let e = fx.bcx.band(e, both);
            let (na, nb) = (fx.bcx.bxor(av, full_c), fx.bcx.bxor(bv, full_c));
            let neither = fx.bcx.band(na, nb);
            r1 = fx.bcx.bor(e, neither);
        }
        // Equal ordered: `a` (up to its length) occurs in `b` at offset j. An
        // invalid element of `a` matches anything; a valid one needs a valid `b`.
        _ => {
            r1 = full_c;
            for i in 0..n {
                let s = splat_a(fx, i);
                let m = cmp(fx, IntCC::Eq, s, b);
                let m = fx.bcx.band(m, bv);
                let ok = a_valid(fx, i);
                let m = fx.bcx.band(m, ok);
                let not_ok = fx.bcx.bxor(ok, all_ones);
                let free = fx.bcx.band(not_ok, full_c);
                let m = fx.bcx.bor(m, free);
                let k = c32(fx, i);
                let m = fx.bcx.ushr(m, k);
                // Offsets j with j + i >= n are not compared.
                let beyond = c32(fx, full & !((1 << (n - i)) - 1));
                let m = fx.bcx.bor(m, beyond);
                r1 = fx.bcx.band(r1, m);
            }
        }
    }
    let r2 = match polarity {
        1 => fx.bcx.bxor(r1, full_c),
        3 => fx.bcx.bxor(r1, bv),
        _ => r1,
    };

    let flag = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: Value| {
        let v = fx.bcx.int_cast(v, Type::I32, false);
        ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
    };
    let nonzero = fx.bcx.icmp_imm(IntCC::Ne, r2, 0);
    match kind {
        // Index of the first (or last) set bit, or the element count.
        'i' => {
            let first = fx.bcx.unary(UnaryOp::Ctz, Type::I32, r2);
            let pick = if imm & 0x40 != 0 {
                let lz = fx.bcx.unary(UnaryOp::Clz, Type::I32, r2);
                let top = c32(fx, 31);
                fx.bcx.isub(top, lz)
            } else {
                first
            };
            let count = c32(fx, n);
            let idx = fx.bcx.select(nonzero, pick, count);
            ret.write_cvalue(fx, CValue::by_val(idx, ret.layout()));
        }
        // The bits of IntRes2, or each expanded to a whole element.
        'm' => {
            let d = dest(fx, ret);
            let zero = fx.bcx.vconst(0);
            d.ptr.store(fx, zero, MemFlags::default());
            if imm & 0x40 == 0 {
                let bits = fx.bcx.int_cast(r2, Type::I16, false);
                d.ptr.store(fx, bits, MemFlags::default());
            } else {
                let size = lane_ty.bits() as i64 / 8;
                for k in 0..n {
                    let kc = c32(fx, k);
                    let s = fx.bcx.ushr(r2, kc);
                    let bit = fx.bcx.band_imm(s, 1);
                    let m = fx.bcx.unary(UnaryOp::Ineg, Type::I32, bit);
                    let m = fx.bcx.int_cast(m, lane_ty, false);
                    d.ptr.offset_i64(fx, k * size).store(fx, m, MemFlags::default());
                }
            }
            finish_dest(fx, d);
        }
        // CF: IntRes2 is not zero.
        'c' => flag(fx, nonzero),
        // OF: IntRes2[0].
        'o' => {
            let bit = fx.bcx.band_imm(r2, 1);
            flag(fx, bit);
        }
        // SF: `a` is shorter than the element count.
        's' => {
            let cn = c32(fx, n);
            let short = fx.bcx.icmp(IntCC::Ult, la, cn);
            flag(fx, short);
        }
        // ZF: `b` is shorter than the element count.
        'z' => {
            let cn = c32(fx, n);
            let short = fx.bcx.icmp(IntCC::Ult, lb, cn);
            flag(fx, short);
        }
        // "Above": CF and ZF both clear.
        _ => {
            let cn = c32(fx, n);
            let long = fx.bcx.icmp(IntCC::Uge, lb, cn);
            let zero = fx.bcx.icmp_imm(IntCC::Eq, r2, 0);
            let above = fx.bcx.band(long, zero);
            flag(fx, above);
        }
    }
}

#[cfg(test)]
mod x86_cpuid_tests {
    use super::{
        CpuidReg, X86_KEPT, X86Expose, X86ExposeGroup, x86_cpuid_keep_mask_for,
        x86_cpuid_kept_feature_with, x86_family_exposed,
    };

    /// Pure reference of the masking applied by `codegen_cpuid` to `(eax, ebx, ecx, edx)`.
    fn mask_cpuid(leaf: u32, sub: u32, [eax, ebx, ecx, edx]: [u32; 4], expose: X86Expose) -> [u32; 4] {
        match leaf {
            1 => [eax, ebx, ecx & x86_cpuid_keep_mask_for(1, 0, CpuidReg::Ecx, expose), edx],
            7 if sub == 0 => [0, ebx & x86_cpuid_keep_mask_for(7, 0, CpuidReg::Ebx, expose), 0, 0],
            7 => [0, 0, 0, 0],
            0x8000_0001 => [eax, ebx, ecx & x86_cpuid_keep_mask_for(0x8000_0001, 0, CpuidReg::Ecx, expose), edx],
            _ => [eax, ebx, ecx, edx],
        }
    }

    #[test]
    fn cpuid_masks_keep_phase1_and_hide_unsupported() {
        let all = [u32::MAX; 4];
        let def = X86Expose::DEFAULT;

        // Leaf 0 (max leaf / vendor) and brand leaves are untouched.
        assert_eq!(mask_cpuid(0, 0, all, def), all);
        assert_eq!(mask_cpuid(0x8000_0002, 0, all, def), all);

        // Leaf 1: ecx keeps SSE3 (0), PCLMULQDQ (1), SSSE3 (9), SSE4.1 (19),
        // SSE4.2 (20), POPCNT (23), AES-NI (25); edx untouched.
        let l1 = mask_cpuid(1, 0, all, def);
        let expected_l1_ecx = (1 << 0) | (1 << 1) | (1 << 9) | (1 << 19) | (1 << 20) | (1 << 23) | (1 << 25);
        assert_eq!(l1[0], u32::MAX);
        assert_eq!(l1[1], u32::MAX);
        assert_eq!(l1[2], expected_l1_ecx);
        assert_eq!(l1[3], u32::MAX);
        // FMA (12), XSAVE (26), OSXSAVE (27), AVX (28), F16C (29), RDRAND (30) remain masked.
        for bit in [12u32, 26, 27, 28, 29, 30] {
            assert_eq!(l1[2] & (1 << bit), 0, "leaf 1 ecx bit {bit} must be masked");
        }

        // Leaf 7 subleaf 0: ebx keeps BMI1 (3), BMI2 (8), SHA-NI (29); eax/ecx/edx zeroed.
        let l7_0 = mask_cpuid(7, 0, all, def);
        let expected_l7_ebx = (1 << 3) | (1 << 8) | (1 << 29);
        assert_eq!(l7_0, [0, expected_l7_ebx, 0, 0]);
        // AVX2 (5), AVX-512F (16), AVX-512DQ (17), RDSEED (18), ADX (19),
        // AVX-512IFMA (21), AVX-512CD (28), AVX-512BW (30), AVX-512VL (31) remain masked.
        for bit in [5u32, 16, 17, 18, 19, 21, 28, 30, 31] {
            assert_eq!(l7_0[1] & (1 << bit), 0, "leaf 7 subleaf 0 ebx bit {bit} must be masked");
        }

        // Leaf 7 subleaf 1+ (SHA-512, SM3, SM4, AVX-VNNI, AMX, APX): completely zeroed.
        assert_eq!(mask_cpuid(7, 1, all, def), [0, 0, 0, 0]);
        assert_eq!(mask_cpuid(7, 2, all, def), [0, 0, 0, 0]);

        // Leaf 0x8000_0001: ecx keeps LZCNT (bit 5) only.
        let ext1 = mask_cpuid(0x8000_0001, 0, all, def);
        assert_eq!(ext1, [u32::MAX, u32::MAX, 1 << 5, u32::MAX]);
    }

    #[test]
    fn std_detect_kept_features_match_cpuid_masks() {
        use std::collections::HashSet;

        let all = [u32::MAX; 4];
        let def = X86Expose::DEFAULT;
        let phase2 = X86Expose::parse("avx,avx2,fma");
        let mut seen_bits = HashSet::new();
        let mut seen_names = HashSet::new();

        for entry in X86_KEPT {
            assert!(entry.bit < 32, "invalid CPUID bit {} for {:?}", entry.bit, entry);
            assert!(
                seen_bits.insert((entry.leaf, entry.subleaf, entry.reg as u8, entry.bit)),
                "duplicate CPUID bit in X86_KEPT: {:?}",
                entry
            );
            if let Some(name) = entry.feature {
                assert!(seen_names.insert(name), "duplicate feature `{name}` in X86_KEPT");
            }

            let reg_idx = match entry.reg {
                CpuidReg::Eax => 0,
                CpuidReg::Ebx => 1,
                CpuidReg::Ecx => 2,
                CpuidReg::Edx => 3,
            };
            let bit_mask = 1u32 << entry.bit;
            let is_always = entry.group == X86ExposeGroup::Always;

            if let Some(name) = entry.feature {
                assert_eq!(
                    x86_cpuid_kept_feature_with(name, def),
                    is_always,
                    "default std_detect disagreement for `{name}`"
                );
                assert!(
                    x86_cpuid_kept_feature_with(name, phase2),
                    "phase2 std_detect should keep `{name}`"
                );
            }

            // Verify round-trip agreement with masked CPUID registers.
            let is_masked_reg = matches!(
                (entry.leaf, entry.subleaf, entry.reg),
                (1, 0, CpuidReg::Ecx) | (7, 0, CpuidReg::Ebx) | (0x8000_0001, 0, CpuidReg::Ecx)
            );
            if is_masked_reg {
                let def_reg = mask_cpuid(entry.leaf, entry.subleaf, all, def)[reg_idx];
                assert_eq!(
                    def_reg & bit_mask != 0,
                    is_always,
                    "default CPUID mask disagreement for {:?}",
                    entry
                );
                let p2_reg = mask_cpuid(entry.leaf, entry.subleaf, all, phase2)[reg_idx];
                assert_ne!(
                    p2_reg & bit_mask,
                    0,
                    "phase2 CPUID mask should expose {:?}",
                    entry
                );
            }
        }

        for masked in [
            "avx",
            "avx2",
            "avx512f",
            "avx512bw",
            "avx512dq",
            "avx512vl",
            "vaes",
            "vpclmulqdq",
            "gfni",
            "sha512",
            "sm3",
            "sm4",
            "fma",
            "f16c",
            "rdrand",
            "rdseed",
            "xsave",
            "xsaveopt",
            "xsavec",
            "xsaves",
        ] {
            assert!(!x86_cpuid_kept_feature_with(masked, def), "{masked} should stay masked by default");
        }
    }

    #[test]
    fn forge_x86_expose_toggles_avx_avx2_fma_cleanly() {
        let all = [u32::MAX; 4];
        let def = X86Expose::DEFAULT;
        assert_eq!(X86Expose::parse(""), def);
        assert_eq!(X86Expose::parse("unknown,bogus"), def);

        let expose = X86Expose::parse("avx,avx2,fma");
        assert_eq!(X86Expose::parse(" AVX , avx2 , Fma "), expose);

        let def_l1 = mask_cpuid(1, 0, all, def)[2];
        let exp_l1 = mask_cpuid(1, 0, all, expose)[2];
        assert_eq!(exp_l1 ^ def_l1, (1 << 12) | (1 << 26) | (1 << 27) | (1 << 28));
        // F16C (29) and RDRAND (30) stay masked.
        assert_eq!(exp_l1 & ((1 << 29) | (1 << 30)), 0);

        let def_l7 = mask_cpuid(7, 0, all, def)[1];
        let exp_l7 = mask_cpuid(7, 0, all, expose)[1];
        assert_eq!(exp_l7 ^ def_l7, 1 << 5);
        // AVX-512 bits stay masked.
        for bit in [16u32, 17, 21, 28, 30, 31] {
            assert_eq!(exp_l7 & (1 << bit), 0, "leaf 7 ebx bit {bit} must stay masked");
        }

        for enabled in ["avx", "avx2", "fma", "xsave", "xsaveopt", "xsavec", "xsaves"] {
            assert!(x86_cpuid_kept_feature_with(enabled, expose), "{enabled} should be exposed");
        }
        for still_masked in [
            "f16c",
            "avx512f",
            "avx512bw",
            "avx512dq",
            "avx512vl",
            "avx512cd",
            "vaes",
            "vpclmulqdq",
            "gfni",
            "sha512",
            "sm3",
            "sm4",
        ] {
            assert!(!x86_cpuid_kept_feature_with(still_masked, expose), "{still_masked} must stay masked");
        }

        // Individual opt-ins only toggle their own family.
        let avx_only = X86Expose::parse("avx");
        assert_eq!(mask_cpuid(1, 0, all, avx_only)[2] ^ def_l1, (1 << 26) | (1 << 27) | (1 << 28));
        assert_eq!(mask_cpuid(7, 0, all, avx_only)[1], def_l7);
        assert!(x86_cpuid_kept_feature_with("avx", avx_only));
        assert!(!x86_cpuid_kept_feature_with("avx2", avx_only));
        assert!(!x86_cpuid_kept_feature_with("fma", avx_only));
    }

    #[test]
    fn x86_family_exposed_guards_phase1_and_allows_hidden_abort() {
        for exposed in [
            "sse.add.ps",
            "sse2.pause",
            "sse3.hadd.ps",
            "ssse3.pshuf.b.128",
            "sse41.pblendvb",
            "sse42.pcmpistri128",
            "sse42.crc32.32.8",
            "pclmulqdq",
            "pclmulqdq.128",
            "aesni.aesenc",
            "sha1rnds4",
            "sha1msg1",
            "sha256msg1",
            "sha256rnds2",
            "bmi.bextr.32",
            "bmi2.pdep.64",
        ] {
            assert!(x86_family_exposed(exposed), "`{exposed}` should be treated as exposed");
        }
        for hidden in [
            "avx.hadd.ps.256",
            "avx2.pshuf.b",
            "avx512.mask.add.ps.512",
            "fma.vfmadd.ps",
            "pclmulqdq.256",
            "pclmulqdq.512",
            "aesni.aesenc.256",
            "aesni.aesenc.512",
            "sha512msg1",
            "vsha512msg1",
            "sm3msg1",
            "vsm3msg1",
            "vsm4key4",
            "vaesdec",
            "vgf2p8affineqb.128",
            "vcvtps2ph.128",
            "sse4a.extrq",
        ] {
            assert!(!x86_family_exposed(hidden), "`{hidden}` should remain hidden");
        }
    }

    /// Direct end-to-end execution test of x86-64 `codegen_cpuid` masking and
    /// native AES-NI / SHA-NI / CRC32C lowering compiled with Forge.
    ///
    /// Runs natively on x86-64 Unix and under Rosetta 2 on Apple Silicon when
    /// the `x86_64-apple-darwin` target stdlib is installed.
    #[cfg(unix)]
    #[test]
    fn x86_cpuid_aes_sha_crc32_end_to_end() {
        use std::path::PathBuf;
        use std::process::Command;

        let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let lib_name = format!("librustc_codegen_forge.{ext}");
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
        let plugin = std::env::var_os("FORGE_BACKEND")
            .map(PathBuf::from)
            .or_else(|| {
                let exe = std::env::current_exe().ok()?;
                exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
            })
            .or_else(|| {
                let p = workspace_root.join("target-plugin/release").join(&lib_name);
                p.is_file().then_some(p)
            });
        let Some(plugin) = plugin.filter(|p| p.is_file()) else {
            eprintln!("skipped: {lib_name} not built yet");
            return;
        };

        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let target: Option<&str> = if cfg!(target_arch = "x86_64") {
            None
        } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            let libdir = Command::new(&rustc)
                .args(["--print", "target-libdir", "--target", "x86_64-apple-darwin"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()));
            let has_std = libdir.is_some_and(|d| {
                std::fs::read_dir(d)
                    .ok()
                    .into_iter()
                    .flatten()
                    .filter_map(Result::ok)
                    .any(|e| e.file_name().to_string_lossy().starts_with("libstd-"))
            });
            let has_rosetta = Command::new("arch")
                .args(["-x86_64", "/usr/bin/true"])
                .status()
                .is_ok_and(|s| s.success());
            if has_std && has_rosetta {
                Some("x86_64-apple-darwin")
            } else {
                eprintln!("skipped: x86_64-apple-darwin target or Rosetta 2 unavailable");
                return;
            }
        } else {
            eprintln!("skipped: not an x86-64 host");
            return;
        };

        let src = workspace_root.join("tests/rust/x86_cpuid_crypto.rs");
        let dir = std::env::temp_dir().join(format!("forge-x86-cpuid-crypto-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        #[cfg_attr(not(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64"))), allow(unused_mut))]
        let mut run_args = vec!["--assert-forge-mask"];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("aes") {
                run_args.push("--require-aes");
            }
            if std::is_x86_feature_detected!("sha") {
                run_args.push("--require-sha");
            }
            if std::is_x86_feature_detected!("sse4.2") {
                run_args.push("--run-crc32c");
            }
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // Rosetta 2 on Apple Silicon supports AES-NI and SSE4.2 (CRC32C), not SHA-NI.
            run_args.push("--require-aes");
            run_args.push("--run-crc32c");
        }

        for opt in ["0", "2"] {
            let bin = dir.join(format!("x86_cpuid_crypto_O{opt}"));
            let mut cmd = Command::new(&rustc);
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg("--edition=2021")
                .arg(format!("-Copt-level={opt}"));
            if let Some(t) = target {
                cmd.args(["--target", t]);
            }
            let out = cmd.arg(&src).arg("-o").arg(&bin).output().unwrap();
            assert!(
                out.status.success(),
                "rustc -O{opt} failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let run = Command::new(&bin).args(&run_args).output().unwrap();
            assert!(
                run.status.success(),
                "binary -O{opt} failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

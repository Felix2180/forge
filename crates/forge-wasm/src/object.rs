//! Relocatable WebAssembly object file writer (`.o` / Linking Convention v2)
//! compatible with `wasm-ld` and `rust-lld -flavor wasm`.

use forge_codegen::{CompiledFunction, LibCall, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::{DataId, DataKind, FuncId, Linkage, ModuleDecls, Symbol};
use rustc_hash::FxHashMap;

use crate::abi::{WasmFuncType, align_up, ir_type_to_wasm, libcall_sig, lower_decl_sig, lower_sig, multivalue_returns};
use crate::encode::{
    ValType, op, patch_sleb32_padded5, patch_uleb32_padded5, sec, sleb32, uleb32, write_custom_section,
    write_section, write_str,
};

// Linking section v2 constants (WebAssembly Tool Conventions).
const LINKING_VERSION: u32 = 2;
const WASM_SEGMENT_INFO: u8 = 5;
const WASM_SYMBOL_TABLE: u8 = 8;

const SYMTAB_FUNCTION: u8 = 0;
const SYMTAB_DATA: u8 = 1;
const SYMTAB_GLOBAL: u8 = 2;
const SYMTAB_TABLE: u8 = 5;

const WASM_SYM_BINDING_WEAK: u32 = 0x01;
const WASM_SYM_BINDING_LOCAL: u32 = 0x02;
const WASM_SYM_VISIBILITY_HIDDEN: u32 = 0x04;
const WASM_SYM_UNDEFINED: u32 = 0x10;
const WASM_SYM_EXPLICIT_NAME: u32 = 0x40;
const WASM_SYM_NO_STRIP: u32 = 0x80;

#[inline]
fn raw_symbol_name(name: &str) -> &str {
    name.strip_prefix('\x01').unwrap_or(name)
}

/// Whether `decl` is a C-style `int main(void)` (`main: () -> i32`)
/// that LLVM's WebAssembly backend (`WebAssemblyFixFunctionBitcasts`) renames
/// to `__original_main` (with a `main: (i32, i32) -> i32` wrapper when defined)
/// so `wasm-ld` and `wasm-bindgen` observe the standard C `(argc, argv)` signature.
fn is_void_main(decl: &forge_ir::FuncDecl) -> bool {
    raw_symbol_name(&decl.name) == "main"
        && decl.wasm_import.is_none()
        && decl.sig.variadic_from.is_none()
        && decl.sig.params.is_empty()
        && decl.sig.returns.len() == 1
        && decl.sig.returns[0].ty == forge_ir::Type::I32
}

/// Choose an unused symbol name for the renamed 0-arg `main`, matching LLVM's
/// `__original_main` (or `__original_main.1`, ...) when already taken.
fn original_main_name(decls: &ModuleDecls) -> String {
    let taken = |cand: &str| {
        decls.funcs.iter().any(|f| raw_symbol_name(&f.name) == cand)
            || decls.datas.iter().any(|d| raw_symbol_name(&d.name) == cand)
    };
    if !taken("__original_main") {
        return "__original_main".to_string();
    }
    for n in 1u32.. {
        let cand = format!("__original_main.{n}");
        if !taken(&cand) {
            return cand;
        }
    }
    unreachable!()
}

/// WebAssembly treats `.init_array` / `.init_array.*` as linear-memory
/// initializer sections rather than custom sections, matching rustc/LLVM.
#[inline]
fn is_wasm_init_array(name: &str) -> bool {
    name == ".init_array" || name.starts_with(".init_array.")
}

/// Custom section names owned by the relocatable object format itself;
/// emitting a user custom section with one of these names would corrupt
/// the `.o` metadata read by `wasm-ld`.
#[inline]
fn is_reserved_object_custom_section(name: &str) -> bool {
    matches!(name, "linking" | "target_features") || name.starts_with("reloc.")
}

// Relocation types.
const R_WASM_FUNCTION_INDEX_LEB: u8 = 0;
const R_WASM_TABLE_INDEX_SLEB: u8 = 1;
const R_WASM_TABLE_INDEX_I32: u8 = 2;
const R_WASM_MEMORY_ADDR_LEB: u8 = 3;
const R_WASM_MEMORY_ADDR_SLEB: u8 = 4;
const R_WASM_MEMORY_ADDR_I32: u8 = 5;
const R_WASM_TYPE_INDEX_LEB: u8 = 6;
const R_WASM_GLOBAL_INDEX_LEB: u8 = 7;
const R_WASM_TABLE_NUMBER_LEB: u8 = 20;

#[derive(Clone)]
enum SymEntry {
    Func { flags: u32, wasm_index: u32, name: Option<String> },
    DataDefined { flags: u32, name: String, seg_index: u32, offset: u32, size: u32 },
    DataUndefined { flags: u32, name: String },
    Global { flags: u32, wasm_index: u32 },
    Table { flags: u32, wasm_index: u32 },
}

#[derive(Copy, Clone)]
struct WasmReloc {
    kind: u8,
    offset: u32,
    index: u32,
    addend: Option<i32>,
}

struct SegInfo {
    name: String,
    p2align: u32,
    flags: u32,
    vaddr: u32,
    data_id: DataId,
}

fn linkage_flags(linkage: Linkage) -> u32 {
    match linkage {
        Linkage::Export => 0,
        Linkage::Hidden => WASM_SYM_VISIBILITY_HIDDEN,
        Linkage::Local => WASM_SYM_BINDING_LOCAL,
        Linkage::Weak => WASM_SYM_BINDING_WEAK,
        Linkage::Import => WASM_SYM_UNDEFINED,
        Linkage::WeakImport => WASM_SYM_UNDEFINED | WASM_SYM_BINDING_WEAK,
    }
}

/// Identical code folding decided by the caller (`forge-object`'s
/// partition refinement): per entry of `funcs` and per data declaration,
/// the index of the entry it is emitted as (itself when not folded; a
/// representative always comes first).
#[derive(Clone, Copy, Debug)]
pub struct Folding<'a> {
    pub funcs: &'a [u32],
    pub datas: &'a [u32],
}

/// The WebAssembly function type of each entry of `funcs`, as a small
/// integer: two functions with the same code fold only when their types
/// are the same (the body does not encode its own type). For local
/// multi-value functions, the IR return types are included too so two
/// functions with different `sret` store layouts (e.g. `(i8, i8)` vs
/// `(i32, i32)`) never share an `sret` thunk.
pub fn func_type_tags(decls: &ModuleDecls, funcs: &[(FuncId, CompiledFunction)]) -> Result<Vec<u32>, String> {
    let mut map: FxHashMap<(WasmFuncType, Vec<forge_ir::Type>), u32> = FxHashMap::default();
    funcs
        .iter()
        .map(|(fid, _)| {
            let decl = decls.func(*fid);
            let ty = lower_decl_sig(decl).map_err(|e| e.to_string())?.wasm_type;
            let sret_returns = if multivalue_returns(decl) {
                decl.sig.returns.iter().map(|p| p.ty).collect()
            } else {
                Vec::new()
            };
            let n = map.len() as u32;
            Ok(*map.entry((ty, sret_returns)).or_insert(n))
        })
        .collect()
}

/// Write a relocatable WebAssembly object file (`.o`) for `decls` and `funcs`.
///
/// With `fold`, a folded function's body is not emitted: references to it
/// name its representative, and a non-local folded function stays an
/// alias symbol of the representative's code. A folded constant's segment
/// is dropped and references to it name the representative's.
pub fn write(
    _triple: &Triple,
    decls: &ModuleDecls,
    all_funcs: &[(FuncId, CompiledFunction)],
    fold: Option<Folding<'_>>,
) -> Result<Vec<u8>, String> {
    if !decls.ptr_32 {
        return Err("wasm32 requires 32-bit module pointers".into());
    }
    // 0. Folding: what is emitted, and what every reference names.
    let mut func_canon: Vec<FuncId> = (0..decls.funcs.len()).map(FuncId::new).collect();
    let mut data_canon: Vec<DataId> = (0..decls.datas.len()).map(DataId::new).collect();
    let mut func_aliases: Vec<(FuncId, FuncId)> = Vec::new();
    let mut keep: Vec<bool> = vec![true; all_funcs.len()];
    if let Some(f) = fold
        && f.funcs.len() == all_funcs.len()
        && f.datas.len() == decls.datas.len()
    {
        for (k, &(fid, _)) in all_funcs.iter().enumerate() {
            let rep = all_funcs[f.funcs[k] as usize].0;
            if rep != fid {
                keep[k] = false;
                func_canon[fid.index()] = rep;
                func_aliases.push((fid, rep));
            }
        }
        for (i, &c) in f.datas.iter().enumerate() {
            data_canon[i] = DataId::new(c as usize);
        }
    }
    let funcs: Vec<(FuncId, &CompiledFunction)> =
        all_funcs.iter().zip(&keep).filter(|(_, k)| **k).map(|((fid, cf), _)| (*fid, cf)).collect();
    let cfunc = |fid: FuncId| func_canon[fid.index()];
    let cdata = |did: DataId| data_canon[did.index()];
    // If this object defines `main() -> i32` (such as rustc's entry wrapper on
    // `wasm32-unknown-unknown`, where `main_needs_argc_argv` is false), rename
    // that definition to `__original_main` and synthesize a `main(i32, i32) -> i32`
    // wrapper calling it, matching LLVM's WebAssembly backend.
    let void_main: Option<(FuncId, String)> = all_funcs
        .iter()
        .map(|&(fid, _)| fid)
        .find(|&fid| is_void_main(decls.func(fid)))
        .map(|fid| (fid, original_main_name(decls)));
    // 1. Scan functions & data to determine needed imports, features, and address-taken functions.
    let mut defined_func_pos: FxHashMap<FuncId, usize> = FxHashMap::default();
    for (i, &(fid, _)) in funcs.iter().enumerate() {
        defined_func_pos.insert(fid, i);
    }

    let mut uses_stack_pointer = false;
    let mut uses_indirect_table = false;
    let mut uses_simd = false;
    let mut uses_umulhi64 = false;
    let mut ref_funcs: Vec<FuncId> = Vec::new();
    let mut ref_funcs_seen: FxHashMap<FuncId, ()> = FxHashMap::default();
    let mut ref_libcalls: Vec<LibCall> = Vec::new();
    let mut ref_libcalls_seen: FxHashMap<LibCall, ()> = FxHashMap::default();
    let mut ref_datas: Vec<DataId> = Vec::new();
    let mut ref_datas_seen: FxHashMap<DataId, ()> = FxHashMap::default();
    let mut addr_taken_funcs: Vec<FuncId> = Vec::new();
    let mut addr_taken_map: FxHashMap<FuncId, u32> = FxHashMap::default();
    // Defined functions called by their runtime-library name, with the
    // library's signature.
    let mut libcall_funcs: Vec<FuncId> = Vec::new();

    let mut note_func = |fid: FuncId, addr_taken: bool| {
        if ref_funcs_seen.insert(fid, ()).is_none() {
            ref_funcs.push(fid);
        }
        if addr_taken && !addr_taken_map.contains_key(&fid) {
            let slot = (addr_taken_funcs.len() as u32) + 1; // slot 0 is reserved for null
            addr_taken_map.insert(fid, slot);
            addr_taken_funcs.push(fid);
        }
    };

    for &(_, cf) in &funcs {
        if let UnwindInfo::Wasm { uses_stack_pointer: sp, uses_indirect_table: tbl, uses_simd: simd, .. } = &cf.unwind {
            uses_stack_pointer |= *sp;
            uses_indirect_table |= *tbl;
            uses_simd |= *simd;
        }
        for r in &cf.relocs {
            match r.target {
                RelocTarget::Func(fid) => {
                    note_func(cfunc(fid), r.kind == RelocKind::WasmTableIndexSleb);
                }
                RelocTarget::Data(did) => {
                    let did = cdata(did);
                    if ref_datas_seen.insert(did, ()).is_none() {
                        ref_datas.push(did);
                    }
                }
                RelocTarget::LibCall(lc) => {
                    if let Some(fid) = decls.func_by_name(lc.symbol_name()) {
                        note_func(cfunc(fid), false);
                        if !libcall_funcs.contains(&cfunc(fid)) {
                            libcall_funcs.push(cfunc(fid));
                        }
                    } else if ref_libcalls_seen.insert(lc, ()).is_none() {
                        ref_libcalls.push(lc);
                    }
                }
                RelocTarget::WasmStackPointer => uses_stack_pointer = true,
                RelocTarget::WasmIndirectTable => uses_indirect_table = true,
                RelocTarget::WasmType(_) => {}
                RelocTarget::WasmUmulhi64 => uses_umulhi64 = true,
            }
        }
    }

    // Collect defined data objects & scan their relocations.
    let mut defined_datas: Vec<DataId> = Vec::new();
    for (i, d) in decls.datas.iter().enumerate() {
        let did = DataId::new(i);
        if d.linkage.is_definition() && cdata(did) == did {
            defined_datas.push(did);
            for rel in &d.relocs {
                match rel.target {
                    Symbol::Func(fid) => {
                        uses_indirect_table = true;
                        note_func(cfunc(fid), true);
                    }
                    Symbol::Data(tdid) => {
                        let tdid = cdata(tdid);
                        if ref_datas_seen.insert(tdid, ()).is_none() {
                            ref_datas.push(tdid);
                        }
                    }
                }
            }
        }
    }

    // 2. Build deduplicated Type table.
    let mut types: Vec<WasmFuncType> = Vec::new();
    let mut type_map: FxHashMap<WasmFuncType, u32> = FxHashMap::default();
    let mut intern_type = |ft: WasmFuncType| -> u32 {
        if let Some(&idx) = type_map.get(&ft) {
            return idx;
        }
        let idx = types.len() as u32;
        type_map.insert(ft.clone(), idx);
        types.push(ft);
        idx
    };

    // 3. Assign Wasm function indices: imported functions first, then defined functions.
    let mut imported_funcs: Vec<(&str, &str, u32)> = Vec::new(); // (module, import name, type index)
    let mut func_wasm_idx: FxHashMap<FuncId, u32> = FxHashMap::default();
    let mut libcall_wasm_idx: FxHashMap<LibCall, u32> = FxHashMap::default();

    for &fid in &ref_funcs {
        if defined_func_pos.contains_key(&fid) {
            continue;
        }
        let fdecl = decls.func(fid);
        let tidx = intern_type(lower_decl_sig(fdecl).map_err(|e| e.to_string())?.wasm_type);
        let widx = imported_funcs.len() as u32;
        func_wasm_idx.insert(fid, widx);
        let import_name = if is_void_main(fdecl) {
            "__original_main"
        } else {
            raw_symbol_name(&fdecl.name)
        };
        let (module, name) = fdecl.wasm_import.as_ref().map_or(
            ("env", import_name),
            |import| (import.module.as_str(), raw_symbol_name(&import.name)),
        );
        imported_funcs.push((module, name, tidx));
    }
    for &lc in &ref_libcalls {
        let tidx = intern_type(lower_sig(&libcall_sig(lc)).map_err(|e| e.to_string())?.wasm_type);
        let widx = imported_funcs.len() as u32;
        libcall_wasm_idx.insert(lc, widx);
        imported_funcs.push(("env", lc.symbol_name(), tidx));
    }

    let num_imported_funcs = imported_funcs.len() as u32;
    let mut defined_func_types: Vec<u32> = Vec::with_capacity(funcs.len());
    for (i, &(fid, cf)) in funcs.iter().enumerate() {
        let fdecl = decls.func(fid);
        let tidx = intern_type(lower_decl_sig(fdecl).map_err(|e| e.to_string())?.wasm_type);
        defined_func_types.push(tidx);
        func_wasm_idx.insert(fid, num_imported_funcs + i as u32);
        if let UnwindInfo::Wasm { indirect_sigs, .. } = &cf.unwind {
            for sig in indirect_sigs {
                intern_type(lower_sig(sig).map_err(|e| e.to_string())?.wasm_type);
            }
        }
    }

    // 3b. A function that returns its results on the operand stack
    // (`abi::multivalue_returns`) has, for its address (the table) and its
    // runtime-library name, a thunk with the sret convention that calls it.
    let mut thunks: Vec<FuncId> = Vec::new();
    let mut thunk_of: FxHashMap<FuncId, usize> = FxHashMap::default();
    for &fid in addr_taken_funcs.iter().chain(&libcall_funcs) {
        if defined_func_pos.contains_key(&fid) && multivalue_returns(decls.func(fid)) && !thunk_of.contains_key(&fid) {
            thunk_of.insert(fid, thunks.len());
            thunks.push(fid);
        }
    }
    let mut thunk_wasm_idx: Vec<u32> = Vec::with_capacity(thunks.len());
    for (t, &fid) in thunks.iter().enumerate() {
        let tidx = intern_type(lower_sig(&decls.func(fid).sig).map_err(|e| e.to_string())?.wasm_type);
        defined_func_types.push(tidx);
        thunk_wasm_idx.push(num_imported_funcs + (funcs.len() + t) as u32);
    }
    let umulhi_wasm_idx: Option<u32> = if uses_umulhi64 {
        let tidx = intern_type(WasmFuncType {
            params: vec![ValType::I64, ValType::I64],
            results: vec![ValType::I64],
        });
        let widx = num_imported_funcs + defined_func_types.len() as u32;
        defined_func_types.push(tidx);
        Some(widx)
    } else {
        None
    };
    let main_wrapper_wasm_idx: Option<u32> = if void_main.is_some() {
        let tidx = intern_type(WasmFuncType {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        });
        let widx = num_imported_funcs + defined_func_types.len() as u32;
        defined_func_types.push(tidx);
        Some(widx)
    } else {
        None
    };

    // 4. Layout Data segments (virtual offsets inside object), build segment info,
    //    and collect WebAssembly custom sections from `#[link_section]` statics.
    let mut segs: Vec<SegInfo> = Vec::with_capacity(defined_datas.len());
    let mut data_seg_idx: FxHashMap<DataId, u32> = FxHashMap::default();
    let mut data_vaddr_map: FxHashMap<DataId, u32> = FxHashMap::default();
    let mut custom_sections: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut custom_section_idx: FxHashMap<&str, usize> = FxHashMap::default();
    let mut cur_vaddr = 0u32;
    for &did in &defined_datas {
        let d = decls.data(did);
        if let Some(sec_name) = d.section.as_deref() {
            if d.kind == DataKind::ThreadLocal {
                return Err(format!(
                    "link_section \"{sec_name}\" on `{}`: not supported on a thread-local static",
                    d.name
                ));
            }
            if !is_wasm_init_array(sec_name) {
                if is_reserved_object_custom_section(sec_name) {
                    return Err(format!(
                        "link_section \"{sec_name}\" on `{}`: conflicts with WebAssembly relocatable object metadata section",
                        d.name
                    ));
                }
                if !d.relocs.is_empty() {
                    return Err(format!(
                        "link_section \"{sec_name}\" on `{}`: WebAssembly custom sections cannot contain relocations",
                        d.name
                    ));
                }
                let idx = *custom_section_idx.entry(sec_name).or_insert_with(|| {
                    let idx = custom_sections.len();
                    custom_sections.push((sec_name, Vec::new()));
                    idx
                });
                // Concatenate statics in the same custom section tightly with no
                // alignment padding (matching rustc/LLVM `!wasm.custom_sections`).
                custom_sections[idx].1.extend_from_slice(&d.bytes);
                // Unreferenced, non-`#[used]`, module-local custom-section statics
                // (such as `wasm-bindgen`'s `__wasm_bindgen_unstable` metadata) only
                // live in the custom section and do not need a linear-memory segment.
                if d.linkage == Linkage::Local && !d.used && !ref_datas_seen.contains_key(&did) {
                    continue;
                }
            }
        }
        let align = d.align.max(1).next_power_of_two();
        cur_vaddr = align_up(cur_vaddr, align);
        let seg_index = segs.len() as u32;
        data_seg_idx.insert(did, seg_index);
        data_vaddr_map.insert(did, cur_vaddr);
        let seg_name = match &d.section {
            Some(sec_name) => sec_name.clone(),
            None => {
                let prefix = match d.kind {
                    DataKind::ReadOnly => ".rodata.",
                    DataKind::Zeroed => ".bss.",
                    DataKind::Writable | DataKind::ThreadLocal | DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => ".data.",
                };
                format!("{prefix}{}", raw_symbol_name(&d.name))
            }
        };
        segs.push(SegInfo {
            name: seg_name,
            p2align: align.trailing_zeros(),
            flags: 0,
            vaddr: cur_vaddr,
            data_id: did,
        });
        cur_vaddr = cur_vaddr.wrapping_add(d.bytes.len() as u32);
    }

    // 5. Build WASM_SYMBOL_TABLE entries and symbol index lookup maps.
    let mut syms: Vec<SymEntry> = Vec::new();
    let mut func_sym_idx: FxHashMap<FuncId, u32> = FxHashMap::default();
    let mut libcall_sym_idx: FxHashMap<LibCall, u32> = FxHashMap::default();
    let mut data_sym_idx: FxHashMap<DataId, u32> = FxHashMap::default();

    // Defined functions.
    for &(fid, _) in &funcs {
        let fdecl = decls.func(fid);
        let widx = func_wasm_idx[&fid];
        let sidx = syms.len() as u32;
        func_sym_idx.insert(fid, sidx);
        let sym_name = match &void_main {
            Some((mfid, orig)) if *mfid == fid => orig.clone(),
            _ => raw_symbol_name(&fdecl.name).to_string(),
        };
        syms.push(SymEntry::Func {
            flags: linkage_flags(fdecl.linkage),
            wasm_index: widx,
            name: Some(sym_name),
        });
    }
    // Folded functions that other objects may name: aliases of the code
    // they fold into. A local one has no symbol (every reference here
    // names its representative).
    for &(fid, rep) in &func_aliases {
        let fdecl = decls.func(fid);
        if fdecl.linkage == Linkage::Local {
            continue;
        }
        let sym_name = match &void_main {
            Some((mfid, orig)) if *mfid == fid => orig.clone(),
            _ => raw_symbol_name(&fdecl.name).to_string(),
        };
        syms.push(SymEntry::Func {
            flags: linkage_flags(fdecl.linkage),
            wasm_index: func_wasm_idx[&rep],
            name: Some(sym_name),
        });
    }
    let mut thunk_sym_idx: Vec<u32> = Vec::with_capacity(thunks.len());
    for (t, &fid) in thunks.iter().enumerate() {
        thunk_sym_idx.push(syms.len() as u32);
        syms.push(SymEntry::Func {
            flags: WASM_SYM_BINDING_LOCAL,
            wasm_index: thunk_wasm_idx[t],
            name: Some(format!("{}.sret", raw_symbol_name(&decls.func(fid).name))),
        });
    }
    let umulhi_sym_idx: Option<u32> = umulhi_wasm_idx.map(|widx| {
        let sidx = syms.len() as u32;
        syms.push(SymEntry::Func {
            flags: WASM_SYM_BINDING_LOCAL,
            wasm_index: widx,
            name: Some("__forge_umulhi64".into()),
        });
        sidx
    });
    if let (Some((mfid, _)), Some(widx)) = (&void_main, main_wrapper_wasm_idx) {
        let fdecl = decls.func(*mfid);
        syms.push(SymEntry::Func {
            flags: linkage_flags(fdecl.linkage),
            wasm_index: widx,
            name: Some("main".to_string()),
        });
    }
    // Imported functions (from decls.funcs).
    for &fid in &ref_funcs {
        if func_sym_idx.contains_key(&fid) {
            continue;
        }
        let fdecl = decls.func(fid);
        let widx = func_wasm_idx[&fid];
        let sidx = syms.len() as u32;
        func_sym_idx.insert(fid, sidx);
        let (explicit_flag, name) = if fdecl.wasm_import.is_some() {
            (WASM_SYM_EXPLICIT_NAME, Some(raw_symbol_name(&fdecl.name).to_string()))
        } else {
            (0, None)
        };
        let flags = linkage_flags(fdecl.linkage) | WASM_SYM_UNDEFINED | explicit_flag;
        syms.push(SymEntry::Func { flags, wasm_index: widx, name });
    }
    // Imported libcalls.
    for &lc in &ref_libcalls {
        let widx = libcall_wasm_idx[&lc];
        let sidx = syms.len() as u32;
        libcall_sym_idx.insert(lc, sidx);
        syms.push(SymEntry::Func {
            flags: WASM_SYM_UNDEFINED,
            wasm_index: widx,
            name: None,
        });
    }
    // Defined data objects.
    for (seg_idx, seg) in segs.iter().enumerate() {
        let did = seg.data_id;
        let d = decls.data(did);
        let sidx = syms.len() as u32;
        data_sym_idx.insert(did, sidx);
        let mut flags = linkage_flags(d.linkage);
        if d.used {
            flags |= WASM_SYM_NO_STRIP;
        }
        syms.push(SymEntry::DataDefined {
            flags,
            name: raw_symbol_name(&d.name).to_string(),
            seg_index: seg_idx as u32,
            offset: 0,
            size: d.bytes.len() as u32,
        });
    }
    // Undefined (imported) data objects referenced by code or data.
    for &did in &ref_datas {
        if data_sym_idx.contains_key(&did) {
            continue;
        }
        let d = decls.data(did);
        let sidx = syms.len() as u32;
        data_sym_idx.insert(did, sidx);
        syms.push(SymEntry::DataUndefined {
            flags: linkage_flags(d.linkage) | WASM_SYM_UNDEFINED,
            name: raw_symbol_name(&d.name).to_string(),
        });
    }
    // Special global `__stack_pointer`.
    let sp_sym_idx = if uses_stack_pointer {
        let sidx = syms.len() as u32;
        syms.push(SymEntry::Global { flags: WASM_SYM_UNDEFINED, wasm_index: 0 });
        Some(sidx)
    } else {
        None
    };
    // Special table `__indirect_function_table`.
    let table_sym_idx = if uses_indirect_table {
        let sidx = syms.len() as u32;
        syms.push(SymEntry::Table {
            flags: WASM_SYM_UNDEFINED | WASM_SYM_NO_STRIP,
            wasm_index: 0,
        });
        Some(sidx)
    } else {
        None
    };

    // What the table and a runtime-library call name for a function.
    let table_func = |fid: FuncId| match thunk_of.get(&fid) {
        Some(&t) => (thunk_sym_idx[t], thunk_wasm_idx[t]),
        None => (func_sym_idx[&fid], func_wasm_idx[&fid]),
    };

    // 6. Encode Type section (id = 1).
    let mut type_payload = Vec::new();
    uleb32(&mut type_payload, types.len() as u32);
    for ft in &types {
        type_payload.push(0x60);
        uleb32(&mut type_payload, ft.params.len() as u32);
        for &p in &ft.params {
            type_payload.push(p as u8);
        }
        uleb32(&mut type_payload, ft.results.len() as u32);
        for &r in &ft.results {
            type_payload.push(r as u8);
        }
    }

    // 7. Encode Import section (id = 2).
    let num_imports = 1 // __linear_memory
        + usize::from(uses_stack_pointer)
        + usize::from(uses_indirect_table)
        + imported_funcs.len();
    let mut import_payload = Vec::new();
    uleb32(&mut import_payload, num_imports as u32);

    // Memory import: env.__linear_memory (min = 0).
    write_str(&mut import_payload, "env");
    write_str(&mut import_payload, "__linear_memory");
    import_payload.push(0x02); // memory
    import_payload.push(0x00); // limits: min only
    uleb32(&mut import_payload, 0);

    if uses_stack_pointer {
        write_str(&mut import_payload, "env");
        write_str(&mut import_payload, "__stack_pointer");
        import_payload.push(0x03); // global
        import_payload.push(ValType::I32 as u8);
        import_payload.push(0x01); // mutable
    }

    if uses_indirect_table {
        write_str(&mut import_payload, "env");
        write_str(&mut import_payload, "__indirect_function_table");
        import_payload.push(0x01); // table
        import_payload.push(0x70); // funcref
        import_payload.push(0x00); // limits: min only
        uleb32(&mut import_payload, (addr_taken_funcs.len() as u32) + 1);
    }

    for (module, name, tidx) in imported_funcs {
        write_str(&mut import_payload, module);
        write_str(&mut import_payload, name);
        import_payload.push(0x00); // func
        uleb32(&mut import_payload, tidx);
    }

    // 8. Encode Function section (id = 3).
    let mut func_payload = Vec::new();
    uleb32(&mut func_payload, defined_func_types.len() as u32);
    for &tidx in &defined_func_types {
        uleb32(&mut func_payload, tidx);
    }

    // 9. Encode Element section (id = 9) if any functions are address-taken.
    let mut elem_payload = Vec::new();
    if !addr_taken_funcs.is_empty() {
        uleb32(&mut elem_payload, 1); // 1 active segment
        elem_payload.push(0x00); // table 0, active
        elem_payload.push(0x41); // i32.const 1
        sleb32(&mut elem_payload, 1);
        elem_payload.push(0x0B); // end
        uleb32(&mut elem_payload, addr_taken_funcs.len() as u32);
        for &fid in &addr_taken_funcs {
            uleb32(&mut elem_payload, table_func(fid).1);
        }
    }

    // 10. Encode DataCount section (id = 12) if any data segments exist.
    let mut datacount_payload = Vec::new();
    if !segs.is_empty() {
        uleb32(&mut datacount_payload, segs.len() as u32);
    }

    // 11. Encode Code section (id = 10) + collect reloc.CODE entries.
    let mut code_payload = Vec::new();
    let mut code_relocs: Vec<WasmReloc> = Vec::new();
    if !funcs.is_empty() {
        uleb32(
            &mut code_payload,
            (funcs.len()
                + thunks.len()
                + usize::from(umulhi_wasm_idx.is_some())
                + usize::from(main_wrapper_wasm_idx.is_some())) as u32,
        );
        for &(_, cf) in &funcs {
            uleb32(&mut code_payload, cf.code.len() as u32);
            let body_base = code_payload.len();
            code_payload.extend_from_slice(&cf.code);

            let indirect_sigs = match &cf.unwind {
                UnwindInfo::Wasm { indirect_sigs, .. } => indirect_sigs.as_slice(),
                _ => &[],
            };

            for r in &cf.relocs {
                let abs_off = body_base + r.offset as usize;
                match r.kind {
                    RelocKind::WasmFunctionIndexLeb => {
                        let (sidx, widx) = match r.target {
                            RelocTarget::Func(fid) => {
                                let fid = cfunc(fid);
                                (func_sym_idx[&fid], func_wasm_idx[&fid])
                            }
                            RelocTarget::LibCall(lc) => {
                                if let Some(fid) = decls.func_by_name(lc.symbol_name()) {
                                    table_func(cfunc(fid))
                                } else {
                                    (libcall_sym_idx[&lc], libcall_wasm_idx[&lc])
                                }
                            }
                            RelocTarget::WasmUmulhi64 => {
                                (
                                    umulhi_sym_idx.ok_or_else(|| "missing __forge_umulhi64 symbol".to_string())?,
                                    umulhi_wasm_idx.ok_or_else(|| "missing __forge_umulhi64 index".to_string())?,
                                )
                            }
                            other => return Err(format!("unexpected func reloc target {other:?}")),
                        };
                        patch_uleb32_padded5(&mut code_payload, abs_off, widx);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_FUNCTION_INDEX_LEB,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                    RelocKind::WasmTableIndexSleb => {
                        let RelocTarget::Func(fid) = r.target else {
                            return Err(format!("unexpected table-index reloc target {:?}", r.target));
                        };
                        let fid = cfunc(fid);
                        let sidx = table_func(fid).0;
                        let elem_slot = addr_taken_map[&fid];
                        patch_sleb32_padded5(&mut code_payload, abs_off, elem_slot as i32);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_TABLE_INDEX_SLEB,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                    RelocKind::WasmMemoryAddrLeb | RelocKind::WasmMemoryAddrSleb => {
                        let RelocTarget::Data(did) = r.target else {
                            return Err(format!("unexpected memory-addr reloc target {:?}", r.target));
                        };
                        let did = cdata(did);
                        let sidx = data_sym_idx[&did];
                        let base_vaddr = data_vaddr_map.get(&did).copied().unwrap_or(0);
                        let addend = r.addend as i32;
                        let patched = base_vaddr.wrapping_add(addend as u32);
                        let wkind = if r.kind == RelocKind::WasmMemoryAddrLeb {
                            patch_uleb32_padded5(&mut code_payload, abs_off, patched);
                            R_WASM_MEMORY_ADDR_LEB
                        } else {
                            patch_sleb32_padded5(&mut code_payload, abs_off, patched as i32);
                            R_WASM_MEMORY_ADDR_SLEB
                        };
                        code_relocs.push(WasmReloc {
                            kind: wkind,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: Some(addend),
                        });
                    }
                    RelocKind::WasmTypeIndexLeb => {
                        let RelocTarget::WasmType(sig_local_idx) = r.target else {
                            return Err(format!("unexpected type reloc target {:?}", r.target));
                        };
                        let sig = &indirect_sigs[sig_local_idx as usize];
                        let tidx = type_map[&lower_sig(sig).map_err(|e| e.to_string())?.wasm_type];
                        patch_uleb32_padded5(&mut code_payload, abs_off, tidx);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_TYPE_INDEX_LEB,
                            offset: abs_off as u32,
                            index: tidx,
                            addend: None,
                        });
                    }
                    RelocKind::WasmGlobalIndexLeb => {
                        let sidx = sp_sym_idx.ok_or_else(|| "missing __stack_pointer symbol".to_string())?;
                        patch_uleb32_padded5(&mut code_payload, abs_off, 0);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_GLOBAL_INDEX_LEB,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                    RelocKind::WasmTableNumberLeb => {
                        let sidx = table_sym_idx.ok_or_else(|| "missing __indirect_function_table symbol".to_string())?;
                        patch_uleb32_padded5(&mut code_payload, abs_off, 0);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_TABLE_NUMBER_LEB,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                    other => return Err(format!("unsupported Wasm relocation kind {other:?}")),
                }
            }
        }
    }
    for &fid in &thunks {
        let (body, call_at) = sret_thunk(decls.func(fid))?;
        uleb32(&mut code_payload, body.len() as u32);
        let abs_off = code_payload.len() + call_at;
        code_payload.extend_from_slice(&body);
        patch_uleb32_padded5(&mut code_payload, abs_off, func_wasm_idx[&fid]);
        code_relocs.push(WasmReloc { kind: R_WASM_FUNCTION_INDEX_LEB, offset: abs_off as u32, index: func_sym_idx[&fid], addend: None });
    }
    if umulhi_wasm_idx.is_some() {
        let body = umulhi64_helper();
        uleb32(&mut code_payload, body.len() as u32);
        code_payload.extend_from_slice(&body);
    }
    if let Some((mfid, _)) = &void_main {
        let target = cfunc(*mfid);
        let (body, call_at) = main_argc_argv_wrapper();
        uleb32(&mut code_payload, body.len() as u32);
        let abs_off = code_payload.len() + call_at;
        code_payload.extend_from_slice(&body);
        patch_uleb32_padded5(&mut code_payload, abs_off, func_wasm_idx[&target]);
        code_relocs.push(WasmReloc {
            kind: R_WASM_FUNCTION_INDEX_LEB,
            offset: abs_off as u32,
            index: func_sym_idx[&target],
            addend: None,
        });
    }
    code_relocs.sort_by_key(|r| r.offset);

    // 12. Encode Data section (id = 11) + collect reloc.DATA entries.
    let mut data_payload = Vec::new();
    let mut data_relocs: Vec<WasmReloc> = Vec::new();
    if !segs.is_empty() {
        uleb32(&mut data_payload, segs.len() as u32);
        for seg in &segs {
            let d = decls.data(seg.data_id);
            data_payload.push(0x00); // active segment, memory 0
            data_payload.push(0x41); // i32.const vaddr
            sleb32(&mut data_payload, seg.vaddr as i32);
            data_payload.push(0x0B); // end
            uleb32(&mut data_payload, d.bytes.len() as u32);
            let seg_base = data_payload.len();
            data_payload.extend_from_slice(&d.bytes);

            for rel in &d.relocs {
                let abs_off = seg_base + rel.offset as usize;
                if abs_off + 4 > data_payload.len() {
                    return Err(format!("data reloc out of bounds in `{}` at offset {}", d.name, rel.offset));
                }
                match rel.target {
                    Symbol::Data(tdid) => {
                        let tdid = cdata(tdid);
                        let sidx = data_sym_idx[&tdid];
                        let base_vaddr = data_vaddr_map.get(&tdid).copied().unwrap_or(0);
                        let addend = rel.addend as i32;
                        let patched = base_vaddr.wrapping_add(addend as u32);
                        data_payload[abs_off..abs_off + 4].copy_from_slice(&patched.to_le_bytes());
                        data_relocs.push(WasmReloc {
                            kind: R_WASM_MEMORY_ADDR_I32,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: Some(addend),
                        });
                    }
                    Symbol::Func(fid) => {
                        if rel.addend != 0 {
                            return Err(format!("wasm32 function-pointer relocation in `{}` has nonzero addend {}", d.name, rel.addend));
                        }
                        let fid = cfunc(fid);
                        let sidx = table_func(fid).0;
                        let elem_slot = addr_taken_map[&fid];
                        data_payload[abs_off..abs_off + 4].copy_from_slice(&elem_slot.to_le_bytes());
                        data_relocs.push(WasmReloc {
                            kind: R_WASM_TABLE_INDEX_I32,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                }
            }
        }
    }
    data_relocs.sort_by_key(|r| r.offset);

    // 13. Assemble Wasm module binary, tracking 0-based section indices.
    let custom_bytes: usize = custom_sections.iter().map(|(n, p)| n.len() + p.len() + 8).sum();
    let mut out = Vec::with_capacity(code_payload.len() + data_payload.len() + custom_bytes + 256);
    out.extend_from_slice(b"\0asm\x01\x00\x00\x00");

    let mut sec_count = 0u32;

    if !types.is_empty() {
        write_section(&mut out, sec::TYPE, &type_payload);
        sec_count += 1;
    }
    write_section(&mut out, sec::IMPORT, &import_payload);
    sec_count += 1;

    if !defined_func_types.is_empty() {
        write_section(&mut out, sec::FUNCTION, &func_payload);
        sec_count += 1;
    }
    if !elem_payload.is_empty() {
        write_section(&mut out, sec::ELEMENT, &elem_payload);
        sec_count += 1;
    }
    if !datacount_payload.is_empty() {
        write_section(&mut out, sec::DATA_COUNT, &datacount_payload);
        sec_count += 1;
    }
    let code_sec_idx = sec_count;
    if !code_payload.is_empty() {
        write_section(&mut out, sec::CODE, &code_payload);
        sec_count += 1;
    }
    let data_sec_idx = sec_count;
    if !data_payload.is_empty() {
        write_section(&mut out, sec::DATA, &data_payload);
    }

    // 13b. User custom sections from `#[link_section]` statics, emitted after
    //      DATA and before 'linking' / 'reloc.*' / 'target_features' so
    //      `code_sec_idx` and `data_sec_idx` are unchanged.
    for (name, payload) in &custom_sections {
        write_custom_section(&mut out, name, payload);
    }

    // 14. Custom section: 'linking' (v2).
    let mut linking = Vec::new();
    uleb32(&mut linking, LINKING_VERSION);

    // Subsection 8: WASM_SYMBOL_TABLE.
    if !syms.is_empty() {
        let mut symtab = Vec::new();
        uleb32(&mut symtab, syms.len() as u32);
        for sym in &syms {
            match sym {
                SymEntry::Func { flags, wasm_index, name } => {
                    symtab.push(SYMTAB_FUNCTION);
                    uleb32(&mut symtab, *flags);
                    uleb32(&mut symtab, *wasm_index);
                    if let Some(n) = name {
                        write_str(&mut symtab, n);
                    }
                }
                SymEntry::DataDefined { flags, name, seg_index, offset, size } => {
                    symtab.push(SYMTAB_DATA);
                    uleb32(&mut symtab, *flags);
                    write_str(&mut symtab, name);
                    uleb32(&mut symtab, *seg_index);
                    uleb32(&mut symtab, *offset);
                    uleb32(&mut symtab, *size);
                }
                SymEntry::DataUndefined { flags, name } => {
                    symtab.push(SYMTAB_DATA);
                    uleb32(&mut symtab, *flags);
                    write_str(&mut symtab, name);
                }
                SymEntry::Global { flags, wasm_index } => {
                    symtab.push(SYMTAB_GLOBAL);
                    uleb32(&mut symtab, *flags);
                    uleb32(&mut symtab, *wasm_index);
                }
                SymEntry::Table { flags, wasm_index } => {
                    symtab.push(SYMTAB_TABLE);
                    uleb32(&mut symtab, *flags);
                    uleb32(&mut symtab, *wasm_index);
                }
            }
        }
        linking.push(WASM_SYMBOL_TABLE);
        uleb32(&mut linking, symtab.len() as u32);
        linking.extend_from_slice(&symtab);
    }

    // Subsection 5: WASM_SEGMENT_INFO.
    if !segs.is_empty() {
        let mut seginfo = Vec::new();
        uleb32(&mut seginfo, segs.len() as u32);
        for seg in &segs {
            write_str(&mut seginfo, &seg.name);
            uleb32(&mut seginfo, seg.p2align);
            uleb32(&mut seginfo, seg.flags);
        }
        linking.push(WASM_SEGMENT_INFO);
        uleb32(&mut linking, seginfo.len() as u32);
        linking.extend_from_slice(&seginfo);
    }

    write_custom_section(&mut out, "linking", &linking);

    // 15. Custom sections: 'reloc.CODE' and 'reloc.DATA'.
    if !code_relocs.is_empty() {
        let body = encode_reloc_section(code_sec_idx, &code_relocs);
        write_custom_section(&mut out, "reloc.CODE", &body);
    }
    if !data_relocs.is_empty() {
        let body = encode_reloc_section(data_sec_idx, &data_relocs);
        write_custom_section(&mut out, "reloc.DATA", &body);
    }

    // 16. Custom section: 'target_features'.
    let mut features: Vec<&str> = vec![
        "call-indirect-overlong",
        "mutable-globals",
        "nontrapping-fptoint",
        "reference-types",
        "sign-ext",
    ];
    if !decls.wasm_no_bulk_memory {
        features.insert(0, "bulk-memory");
    }
    if uses_simd {
        features.push("simd128");
    }
    if types.iter().any(|t| t.results.len() > 1) {
        features.push("multivalue");
    }
    let mut tf = Vec::new();
    uleb32(&mut tf, features.len() as u32 + 2);
    // Forge lowers atomics to ordinary memory operations on wasm32.
    for feature in ["atomics", "shared-mem"] {
        tf.push(b'-');
        write_str(&mut tf, feature);
    }
    for feat in features {
        tf.push(b'+');
        write_str(&mut tf, feat);
    }
    write_custom_section(&mut out, "target_features", &tf);

    Ok(out)
}

/// The body of the sret-convention thunk of `decl` (a function whose
/// results are on the operand stack): it calls the function with its
/// arguments and stores the results where its hidden first parameter
/// points. Also returns the offset of the `call`'s function index.
fn sret_thunk(decl: &forge_ir::FuncDecl) -> Result<(Vec<u8>, usize), String> {
    let sret = lower_sig(&decl.sig).map_err(|e| e.to_string())?;
    let layout = sret.sret.as_ref().ok_or("sret thunk of a function without sret")?;
    let num_params = sret.wasm_type.params.len() as u32;
    let results: Vec<ValType> = decl.sig.returns.iter().flat_map(|r| ir_type_to_wasm(r.ty)).collect();
    let mut body = Vec::with_capacity(32 + 8 * results.len());
    // Locals: one per result slot, in runs.
    let mut runs: Vec<(u32, ValType)> = Vec::new();
    for &vt in &results {
        match runs.last_mut() {
            Some(last) if last.1 == vt => last.0 += 1,
            _ => runs.push((1, vt)),
        }
    }
    uleb32(&mut body, runs.len() as u32);
    for (n, vt) in runs {
        uleb32(&mut body, n);
        body.push(vt as u8);
    }
    for p in 1..num_params {
        body.push(op::LOCAL_GET);
        uleb32(&mut body, p);
    }
    body.push(op::CALL);
    let call_at = body.len();
    body.extend_from_slice(&[0x80, 0x80, 0x80, 0x80, 0x00]);
    for k in (0..results.len() as u32).rev() {
        body.push(op::LOCAL_SET);
        uleb32(&mut body, num_params + k);
    }
    let mut slot = num_params;
    let mut store = |body: &mut Vec<u8>, opc: u8, prefixed: bool, align: u32, off: u32| {
        body.push(op::LOCAL_GET);
        uleb32(body, 0);
        body.push(op::LOCAL_GET);
        uleb32(body, slot);
        slot += 1;
        if prefixed {
            body.push(0xFD);
            uleb32(body, u32::from(opc));
        } else {
            body.push(opc);
        }
        uleb32(body, align);
        uleb32(body, off);
    };
    for &(off, ty) in &layout.fields {
        match ty {
            forge_ir::Type::I8 => store(&mut body, op::I32_STORE8, false, 0, off),
            forge_ir::Type::I16 | forge_ir::Type::F16 => store(&mut body, op::I32_STORE16, false, 1, off),
            forge_ir::Type::I32 => store(&mut body, op::I32_STORE, false, 2, off),
            forge_ir::Type::F32 => store(&mut body, op::F32_STORE, false, 2, off),
            forge_ir::Type::I64 => store(&mut body, op::I64_STORE, false, 3, off),
            forge_ir::Type::F64 => store(&mut body, op::F64_STORE, false, 3, off),
            forge_ir::Type::I128 => {
                store(&mut body, op::I64_STORE, false, 3, off);
                store(&mut body, op::I64_STORE, false, 3, off + 8);
            }
            forge_ir::Type::V128 => store(&mut body, op::FD_V128_STORE as u8, true, 4, off),
            forge_ir::Type::V256 => {
                return Err("256-bit vectors (v256) are not supported on wasm32".into());
            }
        }
    }
    body.push(op::END);
    Ok((body, call_at))
}

/// Object-local unsigned 64x64->high64 multiply helper: `(a: i64, b: i64) -> i64`.
fn umulhi64_helper() -> Vec<u8> {
    use crate::encode::sleb64;
    let mut b = Vec::with_capacity(96);
    // 1 local run: 6 x i64 (2=al, 3=ah, 4=bl, 5=bh, 6=p1, 7=p2)
    b.extend_from_slice(&[1, 6, ValType::I64 as u8]);
    let emit_const = |b: &mut Vec<u8>, v: i64| {
        b.push(op::I64_CONST);
        sleb64(b, v);
    };
    // al = a & 0xffffffff; ah = a >>u 32
    b.extend_from_slice(&[op::LOCAL_GET, 0]);
    emit_const(&mut b, 0xFFFF_FFFF);
    b.extend_from_slice(&[op::I64_AND, op::LOCAL_SET, 2]);
    b.extend_from_slice(&[op::LOCAL_GET, 0, op::I64_CONST, 32, op::I64_SHR_U, op::LOCAL_SET, 3]);
    // bl = b & 0xffffffff; bh = b >>u 32
    b.extend_from_slice(&[op::LOCAL_GET, 1]);
    emit_const(&mut b, 0xFFFF_FFFF);
    b.extend_from_slice(&[op::I64_AND, op::LOCAL_SET, 4]);
    b.extend_from_slice(&[op::LOCAL_GET, 1, op::I64_CONST, 32, op::I64_SHR_U, op::LOCAL_SET, 5]);
    // p1 = al * bh; p2 = ah * bl
    b.extend_from_slice(&[op::LOCAL_GET, 2, op::LOCAL_GET, 5, op::I64_MUL, op::LOCAL_SET, 6]);
    b.extend_from_slice(&[op::LOCAL_GET, 3, op::LOCAL_GET, 4, op::I64_MUL, op::LOCAL_SET, 7]);
    // (ah * bh) + (p1 >>u 32) + (p2 >>u 32)
    b.extend_from_slice(&[op::LOCAL_GET, 3, op::LOCAL_GET, 5, op::I64_MUL]);
    b.extend_from_slice(&[op::LOCAL_GET, 6, op::I64_CONST, 32, op::I64_SHR_U, op::I64_ADD]);
    b.extend_from_slice(&[op::LOCAL_GET, 7, op::I64_CONST, 32, op::I64_SHR_U, op::I64_ADD]);
    // + ((((al * bl) >>u 32) + (p1 & 0xffffffff) + (p2 & 0xffffffff)) >>u 32)
    b.extend_from_slice(&[op::LOCAL_GET, 2, op::LOCAL_GET, 4, op::I64_MUL, op::I64_CONST, 32, op::I64_SHR_U]);
    b.extend_from_slice(&[op::LOCAL_GET, 6]);
    emit_const(&mut b, 0xFFFF_FFFF);
    b.extend_from_slice(&[op::I64_AND, op::I64_ADD]);
    b.extend_from_slice(&[op::LOCAL_GET, 7]);
    emit_const(&mut b, 0xFFFF_FFFF);
    b.extend_from_slice(&[op::I64_AND, op::I64_ADD]);
    b.extend_from_slice(&[op::I64_CONST, 32, op::I64_SHR_U, op::I64_ADD, op::END]);
    b
}

/// Body of the C `int main(int argc, char **argv)` wrapper around a 0-arg
/// `__original_main() -> i32`: ignores `(argc, argv)` and returns the result
/// of calling `__original_main()`. Returns `(body, call_immediate_offset)`.
fn main_argc_argv_wrapper() -> ([u8; 8], usize) {
    // 0 local runs, `call <5-byte padded func index>`, `end`.
    ([0x00, op::CALL, 0x80, 0x80, 0x80, 0x80, 0x00, op::END], 2)
}

fn encode_reloc_section(target_sec_idx: u32, relocs: &[WasmReloc]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + relocs.len() * 8);
    uleb32(&mut buf, target_sec_idx);
    uleb32(&mut buf, relocs.len() as u32);
    for r in relocs {
        buf.push(r.kind);
        uleb32(&mut buf, r.offset);
        uleb32(&mut buf, r.index);
        if let Some(addend) = r.addend {
            sleb32(&mut buf, addend);
        }
    }
    buf
}

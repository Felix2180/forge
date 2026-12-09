//! `rustc_codegen_forge`: a rustc codegen backend that lowers MIR to Forge IR
//! and compiles it with the Forge backend.
//!
//! Usage:
//! ```text
//! RUSTFLAGS="-Zcodegen-backend=/path/to/librustc_codegen_forge.dylib -Cpanic=abort" cargo +nightly build
//! ```
//!
//! Environment knobs:
//! * `FORGE_DUMP_IR=1`      print the Forge IR of every function to stderr (before optimization)
//! * `FORGE_DUMP_FILTER=s`  only dump functions whose symbol contains `s`
//! * `FORGE_VERIFY=1`       run the IR verifier (always on in debug builds of this crate)
//! * `FORGE_OPT=0..3`       override the optimization level
//! * `FORGE_TIME=1`         print per-CGU timings
//! * `FORGE_TIMINGS_LOG=f`  append this crate's backend phases to `f` (`forge timings`)
//! * `FORGE_NO_ALLOC_REDIRECT=1`   an executable calls the `__rust_alloc` shim, not `__rdl_alloc`
//! * `FORGE_NO_ALLOC_FAST_PATH=1`  no direct `malloc`/`free`/`realloc` (64-bit Apple and Linux GNU/musl targets)
//! * `FORGE_EXPORT_RUST_SYMBOLS=1`  Mach-O executables keep exporting mangled Rust names
//! * `FORGE_KEEP_LOCAL_LABELS=1`    Mach-O executables keep std's `GCC_except_table` labels and the aliases of folded functions
//! * `FORGE_PGO_GEN=<dir>`          instrument compiled modules with MST edge counters writing `.fprof` profiles into `<dir>`
//! * `FORGE_PGO_ATOMIC=1`           use atomic counter increments during `FORGE_PGO_GEN`
//! * `FORGE_PGO_USE=<file-or-dir>`  consume merged `.fprof` profile(s) for C³/HFSort hot/cold layout

#![feature(rustc_private)]
#![allow(clippy::too_many_arguments)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_const_eval;
extern crate rustc_data_structures;
extern crate rustc_errors;
#[cfg(windows)]
extern crate rustc_fs_util;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
#[cfg(forge_rustc_1_100)]
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

// Prevents duplicating functions and statics that are already part of the host rustc process.
#[allow(unused_extern_crates)]
extern crate rustc_driver;

mod abi;
mod asm;
mod backend;
mod base;
mod constant;
mod driver;
mod intrinsics;
mod lto;
mod num;
mod place;
mod shims;
mod simd;
mod timings;

use std::any::Any;

use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo, TargetConfig};
use rustc_data_structures::unord::UnordSet;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::OutputFilenames;
#[cfg(forge_rustc_1_100)]
use rustc_session::{CodegenBackendInit, EarlySession, IncrCompSession, Session};
#[cfg(not(forge_rustc_1_100))]
use rustc_session::{IncrCompSession, Session};
use rustc_span::{Symbol, sym};
use rustc_target::spec::{Arch, Env, Os};

#[cfg(forge_rustc_1_100)]
pub(crate) use rustc_structures::{CrateType, NativeLibKind};
#[cfg(not(forge_rustc_1_100))]
pub(crate) use rustc_session::config::CrateType;
#[cfg(not(forge_rustc_1_100))]
pub(crate) use rustc_attr_ir::NativeLibKind;

#[cfg(forge_rustc_1_100)]
pub(crate) type InitSession = EarlySession;
#[cfg(not(forge_rustc_1_100))]
pub(crate) type InitSession = Session;

pub struct ForgeCodegenBackend {
    #[cfg(not(forge_rustc_1_100))]
    thin_lto: std::sync::atomic::AtomicBool,
}

impl ForgeCodegenBackend {
    fn new() -> Self {
        ForgeCodegenBackend {
            #[cfg(not(forge_rustc_1_100))]
            thin_lto: std::sync::atomic::AtomicBool::new(driver::crate_wide_opt(false)),
        }
    }
}

/// Import name for `llvm.wasm.memory.size.i32`. The wasm backend
/// (`forge_wasm::lower`) emits `memory.size` in place of calls to it.
pub(crate) const WASM_MEMORY_SIZE: &str = "__forge_wasm_memory_size";
/// Import name for `llvm.wasm.memory.grow.i32`. The wasm backend
/// (`forge_wasm::lower`) emits `memory.grow` in place of calls to it.
pub(crate) const WASM_MEMORY_GROW: &str = "__forge_wasm_memory_grow";

/// Whether `target` uses the x86-64 Win64 ABI and COFF format (`x86_64-pc-windows-gnu`
/// or `x86_64-pc-windows-msvc`).
pub(crate) fn is_win64(target: &rustc_target::spec::Target) -> bool {
    target.arch == Arch::X86_64 && target.is_like_windows
}

#[inline]
pub(crate) fn layout_align(layout: rustc_middle::ty::layout::TyAndLayout<'_>) -> rustc_abi::Align {
    #[cfg(forge_rustc_1_102)]
    {
        layout.align
    }
    #[cfg(not(forge_rustc_1_102))]
    {
        *layout.align
    }
}

fn init_common(sess: &InitSession) {
    use rustc_session::config::LtoCli;
    #[cfg(forge_rustc_1_100)]
    let lto = sess.early_lto();
    #[cfg(not(forge_rustc_1_100))]
    let lto = sess.opts.cg.lto;
    // `-C lto` (cargo's `lto = true`, "fat", "thin") is Forge's
    // whole-program mode (see `lto`): the crate that links reads the
    // Forge IR its dependencies wrote next to their rlibs (cargo builds
    // them with `-C linker-plugin-lto`) and links what has none (the
    // prebuilt std) from its rlib.
    match (sess.target.requires_lto, lto) {
        (true, _) => sess.dcx().fatal("rustc_codegen_forge does not support targets that require LTO"),
        (false, LtoCli::Yes | LtoCli::Fat | LtoCli::NoParam | LtoCli::Thin) if sess.opts.incremental.is_some() => {
            sess.dcx().fatal("rustc_codegen_forge: `-C lto` needs a non-incremental build (set `incremental = false` in the profile)")
        }
        (false, _) => {}
    }
    // Refuse targets Forge has no ABI / object format for before any
    // code is generated.
    if let Err(e) = backend::check_target(&sess.target.llvm_target) {
        sess.dcx().fatal(format!("rustc_codegen_forge: {e}"));
    }
    if sess.target.arch == Arch::Wasm32 {
        if sess.opts.cg.panic.unwrap_or(sess.target.panic_strategy).unwinds() {
            sess.dcx().fatal("rustc_codegen_forge: wasm32 panic=unwind requires LLVM; use -Cpanic=abort with Forge");
        }
        let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
        let atomics = sess.target.features
            .split(',')
            .chain(sess.opts.cg.target_feature.split(','))
            .rev()
            .find_map(|f| match f {
                "+atomics" => Some(true),
                "-atomics" => Some(false),
                _ => None,
            })
            .unwrap_or(cpu == "bleeding-edge");
        if atomics {
            sess.dcx().fatal("rustc_codegen_forge: wasm32 +atomics requires LLVM; Forge only supports unshared memory");
        }
    }
    // Exploit mitigations Forge does not implement must not vanish
    // silently: say which ones the code compiled here lacks.
    for missing in unsupported_mitigations(&sess.opts) {
        sess.dcx().warn(format!(
            "rustc_codegen_forge: {missing} is not implemented by the Forge backend; this crate's code is built without it (use `forge build --llvm`, or drop the flag)"
        ));
    }
    // Validate PGO environment configuration once per rustc process.
    if let Err(e) = pgo_mode() {
        sess.dcx().fatal(format!("rustc_codegen_forge: {e}"));
    }
    // rustc's jobserver client (`jobserver::Proxy`) has installed the
    // `jobserver` crate's `SIGUSR1` handler, which neither restarts
    // reads nor resets itself: macOS cannot report that, so say it.
    backend::ir::threads::trust_existing_sigusr1();
}

impl CodegenBackend for ForgeCodegenBackend {
    fn name(&self) -> &'static str {
        "forge"
    }

    #[cfg(forge_rustc_1_100)]
    fn init(&mut self, sess: &EarlySession) -> CodegenBackendInit {
        init_common(sess);
        CodegenBackendInit {
            global_backend_features: vec![],
            replaced_intrinsics: vec![],
            fallback_intrinsics: vec![sym::type_id_eq],
            thin_lto_supported: driver::crate_wide_opt(sess.opts.incremental.is_some()),
        }
    }

    #[cfg(not(forge_rustc_1_100))]
    fn init(&self, sess: &Session) {
        init_common(sess);
        self.thin_lto.store(driver::crate_wide_opt(sess.opts.incremental.is_some()), std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(not(forge_rustc_1_100))]
    fn fallback_intrinsics(&self) -> Vec<Symbol> {
        vec![sym::type_id_eq]
    }

    #[cfg(not(forge_rustc_1_100))]
    fn thin_lto_supported(&self) -> bool {
        self.thin_lto.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn target_config(&self, sess: &InitSession) -> TargetConfig {
        let target_features = match sess.target.arch {
            Arch::AArch64 => match &sess.target.os {
                Os::MacOs => vec![sym::neon, sym::aes, sym::sha2, sym::sha3, Symbol::intern("fp-armv8"), Symbol::intern("fp16"), Symbol::intern("lse")],
                Os::IOs | Os::TvOs | Os::WatchOs | Os::VisionOs => {
                    let mut features = vec![sym::neon, sym::aes, sym::sha2, Symbol::intern("fp-armv8")];
                    if sess.target.env == Env::Sim || sess.target.os == Os::VisionOs {
                        features.push(Symbol::intern("lse"));
                    }
                    features
                }
                Os::None => vec![],
                _ => vec![sym::neon, Symbol::intern("fp-armv8")],
            },
            // The x86-64 baseline. (The backend itself uses up to SSE4.2,
            // but `core::arch` code selected by wider features would call
            // LLVM intrinsics the frontend does not know.)
            Arch::X86_64 => vec![Symbol::intern("x87"), Symbol::intern("fxsr"), Symbol::intern("sse"), sym::sse2],
            Arch::Wasm32 => {
                let mut features = vec![
                    Symbol::intern("multivalue"),
                    Symbol::intern("mutable-globals"),
                    Symbol::intern("nontrapping-fptoint"),
                    Symbol::intern("reference-types"),
                    Symbol::intern("sign-ext"),
                ];
                if wasm_bulk_memory_enabled(sess) {
                    features.push(Symbol::intern("bulk-memory"));
                }
                // One answer for `cfg(target_feature = "simd128")` and the
                // vectorizers (`base.rs` reads it back from the session).
                if wasm_simd_enabled(sess) {
                    features.push(Symbol::intern("simd128"));
                }
                features
            }
            _ => vec![],
        };
        TargetConfig {
            internal_target_features: UnordSet::from_iter(target_features),
            has_reliable_f16: false,
            has_reliable_f16_math: false,
            #[cfg(forge_rustc_1_100)]
            has_reliable_f16b: false,
            has_reliable_f128: false,
            has_reliable_f128_math: false,
        }
    }

    fn print_version(&self) {
        println!("Forge backend version: {}", env!("CARGO_PKG_VERSION"));
    }

    fn has_mnemonic(&self, _sess: &Session, mnemonic: &str) -> bool {
        mnemonic == "ret"
    }

    fn provide(&self, providers: &mut rustc_middle::util::Providers) {
        let _ = DEFAULT_PARTITION.set(providers.queries.collect_and_partition_mono_items);
        providers.queries.collect_and_partition_mono_items = partition_mono_items;
    }

    fn target_cpu(&self, sess: &Session) -> String {
        match sess.opts.cg.target_cpu {
            Some(ref name) => name,
            None => sess.target.cpu.as_ref(),
        }
        .to_owned()
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        if let Err(e) = lto::check_cli_crate_types(tcx.sess, tcx.crate_types()) {
            tcx.dcx().fatal(e);
        }
        if let Err(e) = lto::check_dylib_exports() {
            tcx.dcx().fatal(e);
        }
        // For the tests of what `forge` does when the plugin panics.
        if std::env::var("FORGE_TEST_PANIC").is_ok_and(|c| c == tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str()) {
            panic!("FORGE_TEST_PANIC: asked to panic in this crate");
        }
        if timings::enabled() {
            timings::backend_started(tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str());
        }
        driver::note_deferred_deps(tcx);
        if let lto::Role::Link { paths, .. } = driver::lto_role(tcx)
            && std::env::var_os("FORGE_LTO_ONLY").is_none() {
                // The crate's source, as rustc hashed it while reading: all
                // the cache needs to guess that nothing changed.
                let mut hint = lto::Key::new();
                for f in tcx.sess.source_map().files().iter().filter(|f| f.cnum == rustc_hir::def_id::LOCAL_CRATE) {
                    hint.field(format!("{:?}", f.src_hash).as_bytes());
                }
                let program = format!("{:x}", tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64());
                lto::prefetch(paths, hint.hex(), program);
            }
        driver::lower_ahead(tcx);
        Box::new(rustc_codegen_ssa::base::codegen_crate(driver::ForgeDriver, tcx))
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&IncrCompSession>,
        outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        let (mut modules, products) = ongoing_codegen
            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<driver::ForgeDriver>>()
            .unwrap()
            .join(sess, incr_comp_session, crate_info);
        // The native code of the dependencies that left it to this link.
        match driver::deferred_objects(outputs) {
            Ok(more) => modules.modules.extend(more),
            Err(e) => lto::missing_native_code(sess, e),
        }
        match driver::lto_assembly_objects(outputs) {
            Ok(more) => modules.modules.extend(more),
            Err(e) => sess.dcx().fatal(e),
        }
        timings::backend_done();
        (modules, products)
    }

    fn link(
        &self,
        sess: &Session,
        compiled_modules: CompiledModules,
        mut crate_info: CrateInfo,
        metadata: rustc_metadata::EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        let link_started = timings::enabled().then(|| (crate_info.local_crate_name.to_string(), timings::now_us()));
        hide_rust_symbols_of_executable(sess, &mut crate_info);
        let linked_drop_sidecars = lto::filter_dylib_link_exports(sess, &mut crate_info, &compiled_modules);
        lto::relink_upstream_objects(sess, &mut crate_info);
        let strip_list = strip_local_labels(sess, &mut crate_info, &compiled_modules, outputs);
        #[cfg(forge_sectioned_std)]
        let _sectioned = windows_std_archive(sess, &mut crate_info);
        let wasm_outputs = wasm_shrink_targets(sess, &crate_info, outputs);
        rustc_codegen_ssa::back::link::link_binary(
            sess,
            &rustc_codegen_ssa::back::archive::ArArchiveBuilderBuilder,
            compiled_modules,
            crate_info,
            metadata,
            outputs,
            self.name(),
        );
        for (obj_path, drop_path) in linked_drop_sidecars {
            if !obj_path.exists() {
                let _ = std::fs::remove_file(drop_path);
            }
        }
        if let Some(p) = strip_list {
            let _ = std::fs::remove_file(p);
        }
        shrink_wasm_outputs(sess, &wasm_outputs);
        if let Some((krate, start)) = link_started {
            timings::linked(&krate, start);
        }
    }
}

/// The linked `.wasm` files to shrink after `link_binary`: executables and
/// cdylibs of an optimized `wasm32` build, unless `FORGE_NO_WASM_SHRINK=1`.
fn wasm_shrink_targets(sess: &Session, crate_info: &CrateInfo, outputs: &OutputFilenames) -> Vec<std::path::PathBuf> {
    if !cfg!(feature = "backend")
        || !sess.target.is_like_wasm
        || sess.opts.optimize == rustc_session::config::OptLevel::No
        || env_flag("FORGE_NO_WASM_SHRINK")
    {
        return Vec::new();
    }
    crate_info
        .crate_types
        .iter()
        .filter(|&&t| matches!(t, CrateType::Executable | CrateType::Cdylib))
        .filter_map(|&t| {
            match rustc_session::output::out_filename(sess, t, outputs, crate_info.local_crate_name) {
                rustc_session::config::OutFileName::Real(p) => Some(p),
                rustc_session::config::OutFileName::Stdout => None,
            }
        })
        .collect()
}

/// Re-encode the padded LEB128s `wasm-ld` leaves in each linked module
/// (`forge_wasm::shrink`). A module that fails to parse, or whose shrunk
/// copy fails the structural check against it
/// (`forge_wasm::shrink::check_shrunk`), is left as linked.
fn shrink_wasm_outputs(sess: &Session, paths: &[std::path::PathBuf]) {
    #[cfg(feature = "backend")]
    for p in paths {
        let Ok(bytes) = std::fs::read(p) else { continue };
        match forge_wasm::shrink::shrink_wasm(&bytes) {
            Ok(out) if out.len() < bytes.len() => {
                if let Err(e) = forge_wasm::shrink::check_shrunk(&bytes, &out) {
                    sess.dcx().warn(format!("rustc_codegen_forge: not shrinking {}: the result fails its check: {e}", p.display()));
                    continue;
                }
                if let Err(e) = std::fs::write(p, out) {
                    sess.dcx().fatal(format!("rustc_codegen_forge: writing {}: {e}", p.display()));
                }
            }
            Ok(_) => {}
            Err(e) => sess.dcx().warn(format!("rustc_codegen_forge: not shrinking {}: {e}", p.display())),
        }
    }
    #[cfg(not(feature = "backend"))]
    let _ = (sess, paths);
}

/// The hardening flags of `opts` whose code generation Forge lacks. The
/// linker-level ones (`relro-level`, PIE, NX stack, `/DYNAMICBASE`,
/// `/NXCOMPAT`) are rustc's linker arguments and apply as with LLVM;
/// overflow checks and debug assertions are MIR, which Forge compiles.
fn unsupported_mitigations(opts: &rustc_session::config::Options) -> Vec<&'static str> {
    use rustc_session::config::{CFGuard, CFProtection};
    // `-Z stack-protector` is implemented (`forge_codegen::stack_protect`).
    let mut missing = Vec::new();
    if opts.cg.control_flow_guard != CFGuard::Disabled {
        missing.push("-C control-flow-guard");
    }
    if opts.unstable_opts.cf_protection != CFProtection::None {
        missing.push("-Z cf-protection");
    }
    if opts.unstable_opts.branch_protection.is_some() {
        missing.push("-Z branch-protection");
    }
    if !opts.unstable_opts.sanitizer.is_empty() {
        missing.push("-Z sanitizer");
    }
    missing
}

/// For optimized, stripped executables, use the archive prepared from the
/// exact same sysroot at backend build time. The original rlib remains the
/// source of types, crate metadata and native library declarations.
#[cfg(forge_sectioned_std)]
fn windows_std_archive(sess: &Session, info: &mut CrateInfo) -> Option<impl Drop + use<>> {
    use rustc_middle::middle::dependency_format::Linkage;
    use rustc_session::config::{DebugInfo, OptLevel, Strip};
    use std::hash::Hasher;

    if sess.target.llvm_target != "x86_64-pc-windows-gnu"
        || info.crate_types != [CrateType::Executable]
        || sess.opts.optimize == OptLevel::No
        || sess.opts.debuginfo != DebugInfo::None
        || sess.opts.cg.strip == Strip::None
        || sess.opts.cg.linker_plugin_lto.enabled()
        || sess.opts.cg.link_dead_code == Some(true)
        || sess.opts.unstable_opts.export_executable_symbols
    {
        return None;
    }
    // Each same-toolchain archive is prepared independently. A custom-built
    // sysroot crate can coexist with the others.
    const ARCHIVES: &[(&str, u64, &[u8])] = include!(concat!(env!("OUT_DIR"), "/native-archives.rs"));
    let formats = info.dependency_formats.get(&CrateType::Executable)?;
    let dir = rustc_fs_util::TempDirBuilder::new().prefix("forge-std-").tempdir_in(std::env::temp_dir()).ok()?;
    for &c in &info.used_crates {
        if formats.get(c) != Some(&Linkage::Static) { continue }
        let Some(src) = info.used_crate_source.get_mut(&c) else { continue };
        let Some(path) = src.rlib.as_ref() else { continue };
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        let Some(&(_, id, bytes)) = ARCHIVES.iter().find(|entry| entry.0 == name) else { continue };
        let Ok(input) = std::fs::File::open(path) else { continue };
        // A compiler input is immutable for the duration of the link.
        let Ok(map) = (unsafe { rustc_data_structures::memmap::Mmap::map(input) }) else { continue };
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        hash.write(&map);
        if hash.finish() != id { continue }
        let replacement = dir.path().join(name);
        if std::fs::write(&replacement, bytes).is_ok() {
            std::sync::Arc::make_mut(src).rlib = Some(replacement);
        }
    }
    Some(dir)
}

/// Symbols the symbol table of an executable does not need; the linker is
/// given a strip list for them (`-non_global_symbols_strip_list`, names
/// and wildcard patterns):
///
/// * The LLVM-built objects (std's) name every LSDA with a local
///   `GCC_except_tableN` label, and ld copies each into the executable's
///   symbol table: about 36 bytes of `__LINKEDIT` per table, naming no
///   code (backtraces only use function names). Forge's own tables are
///   linker-private already.
/// * A function folded into an identical one keeps its name as an alias
///   when other objects can reference it: a second name for one address,
///   about 120 bytes each ([`folded_aliases`]).
///
/// Executables on Mach-O only, and not when the user passes strip options;
/// `FORGE_KEEP_LOCAL_LABELS=1` keeps them. Returns the list file, to
/// remove after the link.
fn strip_local_labels(
    sess: &Session,
    crate_info: &mut CrateInfo,
    compiled_modules: &CompiledModules,
    outputs: &OutputFilenames,
) -> Option<std::path::PathBuf> {
    if !sess.target.is_like_darwin
        || crate_info.crate_types.is_empty()
        || crate_info.crate_types.iter().any(|&t| t != CrateType::Executable)
        || env_flag("FORGE_KEEP_LOCAL_LABELS")
        || sess.opts.cg.link_args.iter().any(|a| a.contains("strip_list"))
    {
        return None;
    }
    let path = outputs.with_extension("forge-strip-list");
    let mut list = b"GCC_except_table*\n".to_vec();
    for name in folded_aliases(crate_info, compiled_modules) {
        list.extend_from_slice(&name);
        list.push(b'\n');
    }
    // `-Wl,` splits at commas.
    if path.to_str().is_none_or(|p| p.contains(',')) || std::fs::write(&path, list).is_err() {
        return None;
    }
    for arg in ["-non_global_symbols_strip_list", path.to_str().unwrap()] {
        crate_info.used_libraries.push(rustc_codegen_ssa::NativeLib {
            kind: NativeLibKind::LinkArg,
            name: Symbol::intern(arg),
            cfg: None,
            verbatim: false,
            dll_imports: Vec::new(),
        });
    }
    Some(path)
}

/// The names identical code folding left as aliases in the objects of this
/// link (the crate's own and its dependencies', std's included: LLVM
/// merges functions too): text symbols other objects can reference, at the
/// address of an earlier symbol of their object. Reading the symbol tables
/// takes 1 to 2 ms (`FORGE_TIME=1` prints it). A backtrace names that
/// address once whichever name the table has. A name that is also a local
/// function of some object (a private copy of the same item) is kept: the
/// list goes by name.
fn folded_aliases(crate_info: &CrateInfo, compiled_modules: &CompiledModules) -> Vec<Vec<u8>> {
    use object::read::archive::ArchiveFile;
    use object::{Object as _, ObjectSymbol as _, SymbolKind};
    use rustc_data_structures::fx::FxHashSet as Set;
    use std::hash::Hasher as _;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h = rustc_hash::FxHasher::default();
        h.write(bytes);
        h.finish()
    }

    fn scan(data: &[u8], aliases: &mut Vec<Vec<u8>>, local_hashes: &mut Set<u64>) {
        let Ok(file) = object::File::parse(data) else { return };
        let mut seen: Set<(Option<object::SectionIndex>, u64)> = Set::default();
        for s in file.symbols() {
            // A weak definition is not folded, and the linker may take
            // another object's: it is no alias, and keeps no address named.
            if !s.is_definition() || s.kind() != SymbolKind::Text || s.is_weak() {
                continue;
            }
            let Ok(name) = s.name_bytes() else { continue };
            // Linker-private and assembler-local names are not in the
            // linked table: they keep no address named.
            if name.is_empty() || name[0] == b'l' || name[0] == b'L' {
                continue;
            }
            let first = seen.insert((s.section_index(), s.address()));
            if s.is_local() {
                local_hashes.insert(hash_bytes(name));
            } else if !first && !name.iter().any(|c| b"*?[\\\n".contains(c)) {
                aliases.push(name.to_vec());
            }
        }
    }

    fn scan_exact_locals(data: &[u8], suspect: &Set<&[u8]>, confirmed: &mut Set<Vec<u8>>) {
        let Ok(file) = object::File::parse(data) else { return };
        for s in file.symbols() {
            if !s.is_definition() || s.kind() != SymbolKind::Text || s.is_weak() || !s.is_local() {
                continue;
            }
            let Ok(name) = s.name_bytes() else { continue };
            if name.is_empty() || name[0] == b'l' || name[0] == b'L' {
                continue;
            }
            if suspect.contains(name) {
                confirmed.insert(name.to_vec());
            }
        }
    }

    let map = |p: &std::path::Path| {
        let file = std::fs::File::open(p).ok()?;
        // The file is an input of this link: nothing writes to it now.
        unsafe { rustc_data_structures::memmap::Mmap::map(file) }.ok()
    };

    let start = std::time::Instant::now();
    // `(is_rlib, path)` in deterministic order.
    let mut inputs: Vec<(bool, &std::path::Path)> = Vec::with_capacity(
        compiled_modules.modules.len() + crate_info.used_crates.len(),
    );
    for m in &compiled_modules.modules {
        if let Some(p) = m.object.as_deref() {
            inputs.push((false, p));
        }
    }
    for &cnum in &crate_info.used_crates {
        if let Some(rlib) = crate_info.used_crate_source.get(&cnum).and_then(|s| s.rlib.as_ref()) {
            inputs.push((true, rlib.as_path()));
        }
    }

    let scan_input = |(is_rlib, path): (bool, &std::path::Path)| -> (Vec<Vec<u8>>, Set<u64>) {
        let mut aliases = Vec::new();
        let mut local_hashes = Set::default();
        let Some(data) = map(path) else { return (aliases, local_hashes) };
        if !is_rlib {
            scan(&data, &mut aliases, &mut local_hashes);
        } else if let Ok(archive) = ArchiveFile::parse(&*data) {
            for member in archive.members().flatten() {
                if member.name().ends_with(b".o")
                    && let Ok(obj) = member.data(&*data)
                {
                    scan(obj, &mut aliases, &mut local_hashes);
                }
            }
        }
        (aliases, local_hashes)
    };

    type ScanResult = (Vec<Vec<u8>>, Set<u64>);
    let results: Vec<ScanResult> = if inputs.len() >= 2 && forge_ir::threads::limit() > 1 {
        let n = inputs.len();
        let slots: Vec<std::sync::Mutex<Option<ScanResult>>> =
            (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        forge_ir::threads::run(n, || loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                break;
            }
            let res = scan_input(inputs[k]);
            *slots[k].lock().unwrap() = Some(res);
        });
        slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
    } else {
        inputs.iter().copied().map(scan_input).collect()
    };

    let mut aliases = Vec::new();
    let mut local_hashes = Set::default();
    for (a, lh) in &results {
        aliases.extend(a.iter().cloned());
        local_hashes.extend(lh.iter().copied());
    }

    // Only verify exact byte equality for aliases whose 64-bit hash matched a
    // local text symbol, avoiding heap allocations for the tens of thousands of
    // non-matching local symbols across std and dependencies.
    let suspect_hashes: Set<u64> = aliases
        .iter()
        .map(|n| hash_bytes(n))
        .filter(|h| local_hashes.contains(h))
        .collect();
    if !suspect_hashes.is_empty() {
        let suspect: Set<&[u8]> = aliases
            .iter()
            .filter(|n| suspect_hashes.contains(&hash_bytes(n)))
            .map(Vec::as_slice)
            .collect();
        let mut confirmed = Set::default();
        for (&(is_rlib, path), (_, lh)) in inputs.iter().zip(&results) {
            if !suspect_hashes.iter().any(|h| lh.contains(h)) {
                continue;
            }
            let Some(data) = map(path) else { continue };
            if !is_rlib {
                scan_exact_locals(&data, &suspect, &mut confirmed);
            } else if let Ok(archive) = ArchiveFile::parse(&*data) {
                for member in archive.members().flatten() {
                    if member.name().ends_with(b".o")
                        && let Ok(obj) = member.data(&*data)
                    {
                        scan_exact_locals(obj, &suspect, &mut confirmed);
                    }
                }
            }
        }
        aliases.retain(|n| !confirmed.contains(n));
    }

    if env_flag("FORGE_TIME") {
        eprintln!("forge: {} folded aliases found in {:?}", aliases.len(), start.elapsed());
    }
    aliases
}

/// A Mach-O executable exports every external symbol it defines: each
/// mangled Rust name gets a node in the export trie although nothing can
/// import it (fat LTO makes them all internal). The linker is told not to
/// export Rust-mangled names; they stay in the symbol table, as local
/// symbols, so backtraces still name them. Unmangled names (`main`,
/// `#[no_mangle]`, C and C++ symbols) stay exported.
fn hide_rust_symbols_of_executable(sess: &Session, crate_info: &mut CrateInfo) {
    if !sess.target.is_like_darwin
        || crate_info.crate_types.is_empty()
        || crate_info.crate_types.iter().any(|&t| t != CrateType::Executable)
        || sess.opts.unstable_opts.export_executable_symbols
        || env_flag("FORGE_EXPORT_RUST_SYMBOLS")
    {
        return;
    }
    // Whoever passes export options of their own decides.
    if sess.opts.cg.link_args.iter().any(|a| a.contains("export") || a.contains("rdynamic")) {
        return;
    }
    // v0: `_R` then the first tag of the path; legacy: `_ZN..17h<hash>E`,
    // the hash being 16 hexadecimal characters.
    let patterns = ["__R[CMXYNIB]*".to_string(), format!("__ZN*17h{}E", "[0-9a-f]".repeat(16))];
    for p in patterns {
        for arg in ["-unexported_symbol", &p] {
            crate_info.used_libraries.push(rustc_codegen_ssa::NativeLib {
                kind: NativeLibKind::LinkArg,
                name: Symbol::intern(arg),
                cfg: None,
                verbatim: false,
                dll_imports: Vec::new(),
            });
        }
    }
}

/// Entry point for a hot-plugged codegen backend (`-Zcodegen-backend=...`).
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(ForgeCodegenBackend::new())
}

/// Whether wasm32 code may use SIMD128: `-Ctarget-feature=+simd128` (or
/// `+relaxed-simd`, or `-Ctarget-cpu=bleeding-edge`), the last of
/// `+simd128`/`-simd128` winning, as with LLVM. Off by default, like the
/// wasm32 targets' base features. `FORGE_WASM_SIMD=1`/`0` overrides it.
pub(crate) fn wasm_simd_enabled(sess: &InitSession) -> bool {
    if let Some(v) = std::env::var_os("FORGE_WASM_SIMD") {
        return !v.is_empty() && v != "0";
    }
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    let mut on = cpu == "bleeding-edge";
    for f in sess.target.features.split(',').chain(sess.opts.cg.target_feature.split(',')) {
        match f.trim() {
            "+simd128" | "+relaxed-simd" => on = true,
            "-simd128" => on = false,
            _ => {}
        }
    }
    on
}

/// wasm32 `bulk-memory` (what `cfg(target_feature)` sees): on unless
/// `-Ctarget-cpu=mvp` or `-Ctarget-feature=-bulk-memory` turns it off, the
/// last of `+bulk-memory`/`-bulk-memory` winning, as with LLVM.
pub(crate) fn wasm_bulk_memory_enabled(sess: &InitSession) -> bool {
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    wasm_bulk_memory(cpu, &sess.target.features, &sess.opts.cg.target_feature).0
}

/// Whether wasm32 copies and fills may use `memory.copy`/`memory.fill`:
/// `bulk-memory` or `bulk-memory-opt` is on. As with LLVM, `-bulk-memory`
/// alone leaves `bulk-memory-opt` (on by default) on; without either, copies
/// and fills call `memcpy`/`memmove`/`memset`.
pub(crate) fn wasm_bulk_memory_ops_enabled(sess: &Session) -> bool {
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    let (bulk, opt) = wasm_bulk_memory(cpu, &sess.target.features, &sess.opts.cg.target_feature);
    bulk || opt
}

/// `(bulk-memory, bulk-memory-opt)`. `+bulk-memory` implies `bulk-memory-opt`.
fn wasm_bulk_memory(cpu: &str, target_features: &str, cg_features: &str) -> (bool, bool) {
    let (mut bulk, mut opt) = (cpu != "mvp", cpu != "mvp");
    for f in target_features.split(',').chain(cg_features.split(',')) {
        match f.trim() {
            "+bulk-memory" => (bulk, opt) = (true, true),
            "-bulk-memory" => bulk = false,
            "+bulk-memory-opt" => opt = true,
            "-bulk-memory-opt" => opt = false,
            _ => {}
        }
    }
    (bulk, opt)
}

pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Validates that `FORGE_PGO_GEN` specifies an output directory (not an explicit
/// `.fprof` file path or an existing non-directory file), preventing silent
/// cross-module/cross-crate overwrites when multiple modules flush at exit.
pub(crate) fn validate_pgo_gen_dir(output_path: &str) -> Result<(), String> {
    let path = std::path::Path::new(output_path);
    if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("fprof")) {
        return Err(format!(
            "FORGE_PGO_GEN expects an output directory, not a `.fprof` file path (`{output_path}`); each instrumented module writes its own `.fprof` file into that directory"
        ));
    }
    if let Ok(meta) = std::fs::metadata(path)
        && !meta.is_dir()
    {
        return Err(format!(
            "FORGE_PGO_GEN expects an output directory, but `{output_path}` already exists and is not a directory"
        ));
    }
    Ok(())
}

/// Active native Forge PGO mode for this rustc process, loaded and merged once
/// (cached in a `OnceLock` so `FORGE_PGO_USE` is never re-read per CGU).
pub(crate) fn pgo_mode() -> Result<crate::backend::PgoMode, String> {
    static PGO: std::sync::OnceLock<Result<crate::backend::PgoMode, String>> = std::sync::OnceLock::new();
    PGO.get_or_init(|| {
        let gen_path = std::env::var("FORGE_PGO_GEN").ok().filter(|v| !v.trim().is_empty());
        let use_path = std::env::var("FORGE_PGO_USE").ok().filter(|v| !v.trim().is_empty());
        match (gen_path, use_path) {
            (Some(_), Some(_)) => Err("FORGE_PGO_GEN and FORGE_PGO_USE cannot be set at the same time".to_string()),
            (Some(output_path), None) => {
                validate_pgo_gen_dir(&output_path)?;
                Ok(crate::backend::PgoMode::Gen {
                    output_path,
                    atomic: env_flag("FORGE_PGO_ATOMIC"),
                })
            }
            (None, Some(path)) => {
                let t0 = std::time::Instant::now();
                let profile = crate::backend::ir::pgo::PgoProfile::load(std::path::Path::new(&path))?;
                if env_flag("FORGE_TIME") {
                    eprintln!(
                        "[forge] pgo: loaded {} fns from {} file(s) ({} ignored) at `{path}` in {:?}",
                        profile.len(),
                        profile.files_loaded(),
                        profile.files_ignored(),
                        t0.elapsed()
                    );
                }
                Ok(crate::backend::PgoMode::Use(std::sync::Arc::new(profile)))
            }
            (None, None) => Ok(crate::backend::PgoMode::Off),
        }
    })
    .clone()
}

#[allow(dead_code)]
pub(crate) fn sym_name(s: Symbol) -> String {
    s.as_str().to_string()
}

/// Canonicalizes a `rustc` symbol name for Forge IR.
///
/// Rust/LLVM marks verbatim object symbol names (notably `bindgen`'s
/// `#[link_name = "\u{1}__ZN..."]` on Mach-O, `"\u{1}_ZN..."` on ELF, and
/// `"\u{1}?..."` on Windows MSVC) with a leading `\x01` byte so the target's
/// leading-underscore prefix is not applied.
///
/// * On targets without a leading underscore (ELF, 64-bit COFF, Wasm), `\x01`
///   is stripped directly so `\x01foo` and `foo` unify to one IR symbol.
/// * On Mach-O (which prepends `_` to normal symbols), `\x01_foo` unifies with
///   normal symbol `foo` (both emit `_foo`), while `\x01foo` without a leading
///   underscore keeps its `\x01` marker so `forge-object` emits `foo` verbatim.
pub(crate) fn canonical_symbol_name_for_target(name: &str, darwin: bool) -> &str {
    let Some(raw) = name.strip_prefix('\x01') else {
        return name;
    };
    if darwin {
        raw.strip_prefix('_').unwrap_or(name)
    } else {
        raw
    }
}

pub(crate) fn canonical_symbol_name<'a>(tcx: TyCtxt<'_>, name: &'a str) -> &'a str {
    canonical_symbol_name_for_target(name, tcx.sess.target.is_like_darwin)
}

/// Canonical Forge IR symbol name of a monomorphized instance.
#[inline]
pub(crate) fn instance_symbol_name<'tcx>(tcx: TyCtxt<'tcx>, instance: rustc_middle::ty::Instance<'tcx>) -> &'tcx str {
    canonical_symbol_name(tcx, tcx.symbol_name(instance).name)
}

/// Assembler spelling of a canonical Forge IR symbol name.
#[inline]
pub(crate) fn asm_symbol_name(name: &str, darwin: bool) -> String {
    if let Some(raw) = name.strip_prefix('\x01') {
        raw.to_string()
    } else if darwin {
        format!("_{name}")
    } else {
        name.to_string()
    }
}

type PartitionFn = for<'tcx> fn(TyCtxt<'tcx>, ()) -> rustc_middle::mono::MonoItemPartitions<'tcx>;

/// rustc's `collect_and_partition_mono_items`.
static DEFAULT_PARTITION: std::sync::OnceLock<PartitionFn> = std::sync::OnceLock::new();

/// rustc's partitioning, except for a library that writes its module for
/// the whole-program mode (see `lto`) while rustc will not link its CGUs
/// into one (`-C linker-plugin-lto`, what cargo passes the dependencies of
/// a `lto = true` profile): its CGUs become one, so that the module holds
/// the whole crate (and is optimized as one, as without the flag).
fn partition_mono_items(tcx: TyCtxt<'_>, (): ()) -> rustc_middle::mono::MonoItemPartitions<'_> {
    use rustc_middle::mono::{CodegenUnit, MonoItemPartitions};
    let parts = DEFAULT_PARTITION.get().expect("rustc's partitioning")(tcx, ());
    let sess = tcx.sess;
    if parts.codegen_units.len() <= 1
        || !sess.opts.cg.linker_plugin_lto.enabled()
        || !matches!(driver::lto_role(tcx), lto::Role::Write(_))
    {
        return parts;
    }
    let mut one = CodegenUnit::new(parts.codegen_units[0].name());
    for cgu in parts.codegen_units {
        one.items_mut().extend(cgu.items().iter().map(|(k, v)| (*k, *v)));
    }
    one.compute_size_estimate();
    one.make_primary();
    MonoItemPartitions { codegen_units: tcx.arena.alloc_from_iter([one]), all_mono_items: parts.all_mono_items }
}

#[cfg(test)]
mod symbol_name_tests {
    use super::{asm_symbol_name, canonical_symbol_name_for_target};

    #[test]
    fn canonical_symbol_name_handles_x01_across_targets() {
        // Darwin / Mach-O: `\x01_foo` unifies with `foo` (both emit `_foo`),
        // `\x01__ZN...` unifies with `_ZN...` (both emit `__ZN...`), and
        // `\x01raw` keeps `\x01` so the object writer omits the `_` prefix.
        assert_eq!(canonical_symbol_name_for_target("\x01__ZN7SkPaint8setColorEj", true), "_ZN7SkPaint8setColorEj");
        assert_eq!(canonical_symbol_name_for_target("\x01_objc_msgSend", true), "objc_msgSend");
        assert_eq!(canonical_symbol_name_for_target("\x01raw_no_underscore", true), "\x01raw_no_underscore");
        assert_eq!(canonical_symbol_name_for_target("_plain_with_us", true), "_plain_with_us");
        assert_eq!(canonical_symbol_name_for_target("plain", true), "plain");

        // ELF / COFF / Wasm: `\x01` is always stripped.
        assert_eq!(canonical_symbol_name_for_target("\x01_ZN7SkPaint8setColorEj", false), "_ZN7SkPaint8setColorEj");
        assert_eq!(canonical_symbol_name_for_target("\x01?setColor@SkPaint@@QEAAXI@Z", false), "?setColor@SkPaint@@QEAAXI@Z");
        assert_eq!(canonical_symbol_name_for_target("\x01raw", false), "raw");
        assert_eq!(canonical_symbol_name_for_target("plain", false), "plain");
    }

    #[test]
    fn validate_pgo_gen_dir_rejects_fprof_and_regular_files() {
        use super::validate_pgo_gen_dir;

        let dir = std::env::temp_dir().join(format!("forge-pgo-gen-validate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let existing_file = dir.join("already_a_file");
        std::fs::write(&existing_file, b"hello").unwrap();

        // Explicit `.fprof` file path (non-existent or existing, case-insensitive) must be rejected.
        let err = validate_pgo_gen_dir(&dir.join("out.fprof").to_string_lossy()).unwrap_err();
        assert!(err.contains("output directory"), "{err}");
        let err_upper = validate_pgo_gen_dir(&dir.join("out.FPROF").to_string_lossy()).unwrap_err();
        assert!(err_upper.contains("output directory"), "{err_upper}");

        // Existing regular file at the path must be rejected.
        let err_file = validate_pgo_gen_dir(&existing_file.to_string_lossy()).unwrap_err();
        assert!(err_file.contains("not a directory"), "{err_file}");

        // Existing directory and non-existent directory path are accepted.
        assert!(validate_pgo_gen_dir(&dir.to_string_lossy()).is_ok());
        assert!(validate_pgo_gen_dir(&dir.join("new_prof_dir").to_string_lossy()).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn asm_symbol_name_handles_x01_across_targets() {
        assert_eq!(asm_symbol_name("_ZN7SkPaint8setColorEj", true), "__ZN7SkPaint8setColorEj");
        assert_eq!(asm_symbol_name("\x01raw_no_underscore", true), "raw_no_underscore");
        assert_eq!(asm_symbol_name("\x01__ZN7SkPaint8setColorEj", true), "__ZN7SkPaint8setColorEj");
        assert_eq!(asm_symbol_name("_ZN7SkPaint8setColorEj", false), "_ZN7SkPaint8setColorEj");
        assert_eq!(asm_symbol_name("\x01_ZN7SkPaint8setColorEj", false), "_ZN7SkPaint8setColorEj");
    }

    /// End-to-end Rust + C++ link test for `#[link_name = "\u{1}..."]`
    /// (functions and statics, as emitted by `bindgen` for `skia-bindings`)
    /// compiled through `rustc -Zcodegen-backend=librustc_codegen_forge`.
    #[cfg(unix)]
    #[test]
    fn rust_x01_link_name_links_against_cpp_end_to_end() {
        use std::path::PathBuf;
        use std::process::Command;

        let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let lib_name = format!("librustc_codegen_forge.{ext}");
        let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
            let exe = std::env::current_exe().ok()?;
            exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
        });
        let Some(plugin) = plugin.filter(|p| p.is_file()) else {
            eprintln!("skipped: {lib_name} not built yet");
            return;
        };
        if !Command::new("c++").arg("--version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("skipped: c++ compiler not available");
            return;
        }

        let dir = std::env::temp_dir().join(format!("forge-x01-link-name-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cpp_path = dir.join("paint.cpp");
        let obj_path = dir.join("paint.o");
        let lib_path = dir.join("libpaint.a");
        let rs_path = dir.join("main.rs");
        let bin_path = dir.join("main");

        std::fs::write(
            &cpp_path,
            r#"
#include <cstdint>
struct SkPaintLike {
    uint32_t color;
    static const uint32_t kDefaultColor;
    void setColor(uint32_t c);
    uint32_t getColor() const;
};
const uint32_t SkPaintLike::kDefaultColor = 0x11223340u;
void SkPaintLike::setColor(uint32_t c) { color = c; }
uint32_t SkPaintLike::getColor() const { return color; }
"#,
        )
        .unwrap();

        let cxx = Command::new("c++")
            .args(["-std=c++17", "-c"])
            .arg(&cpp_path)
            .arg("-o")
            .arg(&obj_path)
            .output()
            .unwrap();
        assert!(cxx.status.success(), "c++ failed:\n{}", String::from_utf8_lossy(&cxx.stderr));

        let ar = Command::new("ar").args(["rcs"]).arg(&lib_path).arg(&obj_path).output().unwrap();
        assert!(ar.status.success(), "ar failed:\n{}", String::from_utf8_lossy(&ar.stderr));

        let prefix = if cfg!(target_os = "macos") { "_" } else { "" };
        let cpp_std = if cfg!(target_os = "macos") { "c++" } else { "stdc++" };
        let raw_asm = if cfg!(target_arch = "aarch64") {
            r#"core::arch::global_asm!(".globl forge_raw_no_prefix", "forge_raw_no_prefix:", "mov w0, #77", "ret");"#
        } else {
            r#"core::arch::global_asm!(".globl forge_raw_no_prefix", "forge_raw_no_prefix:", "mov eax, 77", "ret");"#
        };
        std::fs::write(
            &rs_path,
            format!(
                r#"
{raw_asm}

#[repr(C)]
struct SkPaintLike {{ color: u32 }}

#[unsafe(no_mangle)]
pub extern "C" fn forge_unified_fn() -> u32 {{ 99 }}

unsafe extern "C" {{
    #[link_name = "\u{{1}}{prefix}_ZN11SkPaintLike13kDefaultColorE"]
    static DEFAULT_COLOR: u32;
    #[link_name = "\u{{1}}{prefix}_ZN11SkPaintLike8setColorEj"]
    fn paint_set_color(this: *mut SkPaintLike, c: u32);
    #[link_name = "\u{{1}}{prefix}_ZNK11SkPaintLike8getColorEv"]
    fn paint_get_color(this: *const SkPaintLike) -> u32;
    #[link_name = "\u{{1}}{prefix}forge_unified_fn"]
    fn unified_alias() -> u32;
    #[link_name = "\u{{1}}forge_raw_no_prefix"]
    fn raw_no_prefix() -> u32;
}}

fn main() {{
    unsafe {{
        let mut p = SkPaintLike {{ color: 0 }};
        paint_set_color(&mut p, DEFAULT_COLOR + 5);
        assert_eq!(paint_get_color(&p), 0x11223345);
        assert_eq!(unified_alias(), 99);
        assert_eq!(raw_no_prefix(), 77);
    }}
}}
"#
            ),
        )
        .unwrap();

        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        for opt in ["0", "2"] {
            let out = Command::new(&rustc)
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg("--edition=2024")
                .arg(format!("-Copt-level={opt}"))
                .arg("-L")
                .arg(format!("native={}", dir.display()))
                .args(["-l", "static=paint", "-l", cpp_std])
                .arg(&rs_path)
                .arg("-o")
                .arg(&bin_path)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "rustc -O{opt} failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let run = Command::new(&bin_path).output().unwrap();
            assert!(run.status.success(), "binary -O{opt} failed:\n{}", String::from_utf8_lossy(&run.stderr));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn find_plugin_for_tests() -> Option<std::path::PathBuf> {
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else if cfg!(windows) {
            "dll"
        } else {
            "so"
        };
        let lib_name = if cfg!(windows) {
            format!("rustc_codegen_forge.{ext}")
        } else {
            format!("librustc_codegen_forge.{ext}")
        };
        std::env::var_os("FORGE_BACKEND")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                let exe = std::env::current_exe().ok()?;
                exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
            })
            .filter(|p| p.is_file())
    }

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_temp_dir(tag: &str) -> TempDirGuard {
        let dir = std::env::temp_dir().join(format!("forge-ui-reg-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDirGuard(dir)
    }

    #[cfg(forge_rustc_1_102)]
    fn rustc_is_nightly(rustc: &std::ffi::OsStr) -> bool {
        std::process::Command::new(rustc)
            .arg("--version")
            .output()
            .ok()
            .is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("nightly"))
    }

    fn exe_path(dir: &std::path::Path, stem: &str) -> std::path::PathBuf {
        if cfg!(windows) {
            dir.join(format!("{stem}.exe"))
        } else {
            dir.join(stem)
        }
    }

    #[test]
    fn duplicate_main_emits_diagnostic_without_ice() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("dupe-main");
        let rs = dir.0.join("dupe.rs");
        let bin = exe_path(&dir.0, "dupe");
        std::fs::write(
            &rs,
            r#"
fn main() {
    extern "Rust" {
        fn main();
    }
    unsafe { main(); }
}
"#,
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(&rs)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected compilation error");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("entry symbol `main` declared multiple times"), "{stderr}");
        assert!(!stderr.contains("panicked at") && !stderr.contains("internal compiler error"), "{stderr}");
    }

    #[test]
    fn transmute_scalar_pair_differing_field_widths() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("niche-transmute");
        let rs = dir.0.join("t.rs");
        let bin = exe_path(&dir.0, "t");
        std::fs::write(
            &rs,
            r#"
#[allow(dead_code)]
enum Foo { A, B }
#[allow(dead_code)]
struct Bar { a: usize, b: usize }

fn main() {
    let v0: Option<(usize, Foo)> = unsafe { std::mem::transmute(Bar { a: 0, b: 0 }) };
    let v1: Option<(usize, Foo)> = unsafe { std::mem::transmute(Bar { a: 1, b: 0 }) };
    assert!(matches!(v0, Some((0, Foo::A))));
    assert!(matches!(v1, Some((1, Foo::A))));
}
"#,
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("-Cdebug-assertions")
            .arg(&rs)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(out.status.success(), "compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "run failed:\n{}", String::from_utf8_lossy(&run.stderr));
    }

    #[test]
    fn anon_constants_deduplicated_at_o0() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("anon-dedup-o0");
        let rs = dir.0.join("t.rs");
        let bin = exe_path(&dir.0, "t");
        std::fs::write(
            &rs,
            r#"
#![allow(ambiguous_wide_pointer_comparisons)]
use std::sync::Arc;
use std::task::{Wake, Waker};

trait Foo { fn id(&self) -> usize; }
impl<T> Foo for T { fn id(&self) -> usize { std::mem::size_of::<T>() } }

#[inline(never)]
fn simple_eq(a: *const dyn Foo, b: *const dyn Foo) -> bool { a == b }

fn main() {
    assert!(simple_eq(&0u8 as *const _, &0u8 as *const _));
    assert!(!simple_eq(&0u8 as *const _, &1u8 as *const _));

    const A: [u8; 2] = [b'h', b'i'];
    const B: &'static [u8; 2] = &A;
    const C: *const u8 = B as *const u8;
    assert_eq!(&A as *const u8, C);

    struct NoopWaker;
    impl Wake for NoopWaker { fn wake(self: Arc<Self>) {} }
    let w = Waker::from(Arc::new(NoopWaker));
    let c = w.clone();
    assert!(w.will_wake(&c));
    assert!(c.will_wake(&w));
}
"#,
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("-Copt-level=0")
            .arg(&rs)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(out.status.success(), "compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "run failed:\n{}", String::from_utf8_lossy(&run.stderr));
    }

    #[cfg(forge_rustc_1_102)]
    #[test]
    fn nightly_ui_fixes_end_to_end() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        if !rustc_is_nightly(&rustc) {
            return;
        }
        let dir = test_temp_dir("nightly-ui-fixes");

        // 1. Invalid SIMD and integer intrinsic monomorphizations emit E0511 without ICE.
        let bad_rs = dir.0.join("bad_mono.rs");
        std::fs::write(
            &bad_rs,
            r#"
#![feature(repr_simd, core_intrinsics)]
#![crate_type = "rlib"]
use std::intrinsics;
use std::intrinsics::simd::{simd_add, simd_cast, simd_select, simd_shuffle};

#[derive(Copy, Clone)]
pub struct Foo(i64);

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct U32x4([u32; 4]);

pub unsafe fn bad(x: Foo, v: U32x4) {
    let _ = intrinsics::cttz(x);
    let _ = simd_add(0i32, 1i32);
    let _ = simd_add(x, x);
    let _: i32 = simd_cast(0i32);
    let _ = simd_select(v, 0u32, 1u32);
    let _: U32x4 = simd_shuffle(v, v, const { [0u32; 4] });
}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(&bad_rs)
            .arg("-o")
            .arg(dir.0.join("libbad_mono.rlib"))
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected E0511 errors");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("E0511"), "{stderr}");
        assert!(!stderr.contains("panicked at") && !stderr.contains("internal compiler error"), "{stderr}");

        // 2. Async drop of sync gen block compiles without `ArgAbi left behind` panic.
        let async_rs = dir.0.join("async_gen.rs");
        std::fs::write(
            &async_rs,
            r#"
#![feature(async_drop, gen_blocks)]
#![allow(incomplete_features, unused)]
#![crate_type = "lib"]
pub async fn html() {
    async gen {
        gen { yield };
        yield
    };
}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("--edition=2024")
            .arg(&async_rs)
            .arg("-o")
            .arg(dir.0.join("libasync_gen.rlib"))
            .output()
            .unwrap();
        assert!(out.status.success(), "async_gen failed:\n{}", String::from_utf8_lossy(&out.stderr));

        // 3. `#[rustc_align(4096)]` on dyn trait methods + `asm!(..., options(may_unwind))` + const static merge.
        let run_rs = dir.0.join("runtime_fixes.rs");
        let run_bin = exe_path(&dir.0, "runtime_fixes");
        let call_inst = if cfg!(target_arch = "aarch64") { "bl {}" } else { "call {}" };
        std::fs::write(
            &run_rs,
            format!(
                r#"
#![feature(rustc_attrs, fn_align, asm_unwind, adt_const_params, unsized_const_params)]
#![allow(incomplete_features)]
use std::arch::asm;
use std::panic::{{catch_unwind, resume_unwind, AssertUnwindSafe}};

trait Aligned {{
    #[rustc_align(4096)]
    fn foo(&self);
}}

struct DropFlag<'a>(&'a mut bool);
impl Drop for DropFlag<'_> {{
    fn drop(&mut self) {{ *self.0 = false; }}
}}

extern "C-unwind" fn panicky() {{ resume_unwind(Box::new(())); }}

static FOO: usize = 42;
const BAR: &usize = &FOO;
fn check_const<const X: &'static usize>() {{
    assert_eq!(cfg!(opt_mode), std::ptr::eq(X, &FOO));
}}

fn main() {{
    assert_eq!((<dyn Aligned>::foo as fn(_) as usize & !1) % 4096, 0);

    let mut flag = true;
    catch_unwind(AssertUnwindSafe(|| {{
        let _guard = DropFlag(&mut flag);
        unsafe {{
            asm!("{call_inst}", sym panicky, clobber_abi("C"), options(may_unwind));
        }}
    }})).expect_err("expected unwind");
    assert!(!flag, "drop did not run on asm may_unwind");

    check_const::<BAR>();
}}
"#
            ),
        )
        .unwrap();
        for (opt, extra_cfg) in [("0", None), ("2", Some("opt_mode"))] {
            let mut cmd = std::process::Command::new(&rustc);
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .arg("-Cpanic=unwind")
                .arg(&run_rs)
                .arg("-o")
                .arg(&run_bin);
            if let Some(cfg) = extra_cfg {
                cmd.args(["--cfg", cfg]);
            }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "runtime_fixes -O{opt} failed:\n{}", String::from_utf8_lossy(&out.stderr));
            let run = std::process::Command::new(&run_bin).output().unwrap();
            assert!(run.status.success(), "runtime_fixes -O{opt} run failed:\n{}", String::from_utf8_lossy(&run.stderr));
        }

        // 4. Identical inline-asm template used with and without `may_unwind` across
        //    16 codegen units must keep distinct wrapper symbols so `nounwind` never
        //    clobbers `may_unwind` during module merging.
        let cgu_rs = dir.0.join("asm_may_unwind_cgu.rs");
        let cgu_bin = exe_path(&dir.0, "asm_may_unwind_cgu");
        let call_reg = if cfg!(target_arch = "aarch64") { "blr {0}" } else { "call {0}" };
        std::fs::write(
            &cgu_rs,
            format!(
                r#"
#![feature(asm_unwind)]
use std::arch::asm;
use std::panic::{{catch_unwind, resume_unwind, AssertUnwindSafe}};

struct Guard<'a>(&'a mut bool);
impl Drop for Guard<'_> {{
    fn drop(&mut self) {{ *self.0 = true; }}
}}

extern "C" fn noop() {{}}
extern "C-unwind" fn do_unwind() {{ resume_unwind(Box::new(())); }}

mod plain_cgu {{
    use super::asm;
    #[inline(never)]
    pub fn call_plain(f: extern "C" fn()) {{
        unsafe {{ asm!("{call_reg}", in(reg) f, clobber_abi("C")); }}
    }}
}}

mod unwind_cgu {{
    use super::asm;
    #[inline(never)]
    pub fn call_unwind(f: extern "C-unwind" fn()) {{
        unsafe {{ asm!("{call_reg}", in(reg) f, clobber_abi("C"), options(may_unwind)); }}
    }}
}}

fn main() {{
    plain_cgu::call_plain(noop);
    let mut dropped = false;
    catch_unwind(AssertUnwindSafe(|| {{
        let _g = Guard(&mut dropped);
        unwind_cgu::call_unwind(do_unwind);
    }})).expect_err("expected unwind across 16 CGUs");
    assert!(dropped, "Drop guard must run when identical asm template has a plain sibling CGU");
}}
"#
            ),
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("-Copt-level=2")
            .arg("-Ccodegen-units=16")
            .arg("-Cpanic=unwind")
            .arg(&cgu_rs)
            .arg("-o")
            .arg(&cgu_bin)
            .output()
            .unwrap();
        assert!(out.status.success(), "asm_may_unwind_cgu compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&cgu_bin).output().unwrap();
        assert!(run.status.success(), "asm_may_unwind_cgu run failed:\n{}", String::from_utf8_lossy(&run.stderr));
    }
}

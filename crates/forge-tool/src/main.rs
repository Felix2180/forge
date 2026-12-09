//! `forge` command-line driver.
//!
//! Cargo front-end (see `front.rs`, `wrapper.rs`, `store.rs`):
//!
//! ```text
//! forge build | run | test | check | ... [cargo args] [--llvm] [--unwind] [--no-store] [--explain-misses] [--host-macros]
//!             [--no-llvm-fallback] [--power auto|eco|max]
//! forge <any other cargo command>    # passed to cargo unchanged
//! forge watch [-x CMD]... [-w PATH]  # run forge commands again when sources change
//! forge test --fast [-j N] ...       # every test in its own process, in parallel
//! forge store status | gc | verify | explain | path | config | s3 check  # the shared build store
//! forge worktree seed [FROM]         # reuse another worktree's target dir
//! forge du [DIR]...                  # real disk use of target dirs
//! forge dist [--targets LIST]        # release archives + SHA256SUMS per target
//! forge cross TARGET [build|test|..] # a cargo command for another target
//! forge setup [--backend PATH]       # install plugin + binary in ~/.forge
//! forge doctor                       # check that installation
//! forge self-update [--version V | --nightly] [--check]  # install a GitHub release
//! forge --forge-version              # Forge's version, commit and channel
//! forge audit [--licenses] [--sbom cyclonedx|spdx]   # RustSec advisories, licenses, SBOM
//! forge unused [--workspace]         # dependencies no source file names
//! forge outdated [--root-deps-only]  # newer releases on crates.io
//! forge size [PATH] [--crates] [--diff BASE]  # what takes the space in a binary (alias: bloat)
//! forge timings [--html PATH] [-- ARGS]       # where a build's time goes
//! forge docker init | build          # Dockerfile with cached dependency layers, compiled by Forge
//! forge docker prepare | cook        # its two steps (recipe.json, then dependencies)
//! ```
//!
//! Forge IR tools (like llc/opt):
//!
//! ```text
//! forge compile in.fir -o out.o [-O0|-O1|-O2|-O3] [--verify] [--target TRIPLE] [-j N]
//! forge disasm  in.fir [-O..]        # compile and print llvm-objdump output
//! forge opt     in.fir -O2           # print optimized IR
//! forge bench   in.fir [-O..] [-n ITERS] [-j N]
//! forge gen     out.fir [N] [--big] # N functions, or N diamond segments in one function with --big
//! ```

mod audit;
mod child;
mod deps;
mod dist;
mod docker;
mod doctor;
mod explain;
#[cfg(target_os = "macos")]
mod framework;
mod front;
#[cfg(test)]
mod fuzz;
mod hash;
mod install;
#[cfg(unix)]
mod native_cache;
#[cfg(unix)]
mod native_objects;
mod power;
mod private_tmp;
mod s3;
mod scheduler;
mod self_update;
mod semver;
mod sha256;
mod size;
mod store;
mod test_runner;
mod timings;
#[cfg(unix)]
mod trust;
mod watch;
#[cfg(unix)]
mod worktree;
mod wrapper;

use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use forge::{CompileOptions, OptLevel};

/// Collapse parent components without resolving symbolic links.
fn normalized_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => drop(out.pop()),
            part => out.push(part),
        }
    }
    out
}

struct Args {
    cmd: String,
    input: Option<String>,
    output: Option<String>,
    opt: OptLevel,
    verify: bool,
    triple: Option<String>,
    threads: usize,
    iters: usize,
    rest: Vec<String>,
}

fn usage() -> ExitCode {
    eprintln!(
        "forge: cargo, with the Forge backend and a shared build store\n\n\
         usage:\n  forge build | run | test | check | install | doc | clippy ... [cargo args]\n\
         \x20     --llvm       compile with LLVM instead of the Forge backend\n\
         \x20     --unwind     compile the units without panic=abort with Forge too (the default\n\
         \x20                  unless the profile says panic = \"abort\"; wasm32 units that unwind\n\
         \x20                  stay on LLVM)\n\
         \x20     --no-store   do not read or write the shared store\n\
         \x20     --explain-misses  record what went into the key of each unit stored or reused, and end\n\
         \x20                  with why units were compiled instead of taken from the store (also\n\
         \x20                  FORGE_EXPLAIN_MISSES=1; off by default, and then free)\n\
         \x20     --host-macros  compile proc-macros and host libraries with Forge too (macOS\n\
         \x20                  and Linux glibc hosts; also FORGE_HOST_MACROS=1; one that rustc cannot\n\
         \x20                  load goes back to LLVM)\n\
         \x20     --no-llvm-fallback  fail instead of compiling target code with LLVM (also\n\
         \x20                  FORGE_NO_LLVM_FALLBACK=1; for CI and release gates)\n\
         \x20     --power auto|eco|max  how much of the machine to use (also FORGE_POWER): auto leaves up to\n\
         \x20                  4 cores free on AC, and is eco on battery: half the P-cores, low clocks\n\
         \x20 forge <any other cargo command>   (passed to cargo unchanged)\n\
         \x20 forge watch [-x CMD]... [-s SHELL]... [-w PATH]... [-i GLOB]... [--debounce-ms N] [--clear]\n\
         \x20             [--postpone] [--once] [--poll] [--no-vcs-ignores] [-- ARGS]   run `forge CMD` (default: check) again\n\
         \x20                  when the sources change (forge watch --help)\n\
         \x20 forge test --fast [-j N] [--retries N] [--timeout SECS] [--no-fail-fast] [--junit PATH]\n\
         \x20             [--filter SUBSTR] [--ignored | --include-ignored] [--list] [--no-capture]\n\
         \x20             [--slow SECS] [--build-jobs N]\n\
         \x20                  every test in its own process, in parallel (forge test --fast --help)\n\
         \x20 forge store status | gc [--older-than DAYS] [--max-size N[K|M|G]] [--all] | verify [--dry-run] | path | s3 check\n\
         \x20 forge store explain PACKAGE[@VERSION]   how the stored variants of a package differ (key records\n\
         \x20                  of --explain-misses builds)\n\
         \x20 forge store config [set [--project [DIR]] PATH | unset [--project [DIR]]]\n\
         \x20 forge store config set --max-size N[K|M|G] | unset --max-size   collect the store after builds\n\
         \x20 forge du [DIR]...                  real disk use of target dirs (default: target)\n\
         \x20 forge worktree seed [FROM] [--force]   clone another worktree's dependencies into target (Unix)\n\
         \x20 forge dist [--targets LIST] [--out-dir DIR] [--format auto|tar.gz|zip|none] [--dry-run] [--json]\n\
         \x20                                    build the package for each target (macos-arm64, linux-x64,\n\
         \x20                                    windows-x64, wasi, all-desktop, a triple...) and pack the\n\
         \x20                                    release archives with SHA256SUMS (forge dist --help)\n\
         \x20 forge cross TARGET [build|check|test|...]   that cargo command for the target (linux-x64, wasm32...)\n\
         \x20 forge setup [--backend PATH]       install the plugin and forge under ~/.forge\n\
         \x20 forge doctor                       check the installation (exits with 1 if it is broken)\n\
         \x20 forge self-update [--version vX.Y.Z | --nightly] [--check] [--force]\n\
         \x20                                    install the latest (or that) release from GitHub in ~/.forge\n\
         \x20 forge --forge-version              Forge's version, commit and release channel\n\
         \x20 forge audit [--lockfile P] [--db DIR] [--no-fetch] [--ignore ID].. [--deny-warnings]\n\
         \x20             [--licenses] [--sbom cyclonedx|spdx] [--sbom-out P] [--json]\n\
         \x20                                  RustSec advisories, licenses and SBOMs for Cargo.lock\n\
         \x20 forge unused [--manifest-path P] [--workspace] [--json]\n\
         \x20                                  dependencies that no source file names\n\
         \x20 forge outdated [--manifest-path P] [--workspace] [--root-deps-only] [--offline] [--json]\n\
         \x20                                  newer releases on crates.io (Compat and Latest)\n\
         \x20 forge size [PATH] [--release] [--bin NAME] [--target T] [--crates] [--sections] [-n TOP]\n\
         \x20            [--filter S] [--diff BASELINE_OR_BIN] [--save-baseline FILE] [--json]\n\
         \x20                                    sections, crates and functions of a binary (alias: bloat;\n\
         \x20                                    builds the project's binary without PATH)\n\
         \x20 forge timings [--release] [--html PATH] [--json] [--top N] [-- cargo build args]\n\
         \x20                                    build with per-crate timings: store hits, phases, critical path\n\
         \x20 forge docker init [--target musl|gnu|T] [--base scratch|distroless|alpine|debian] [--bin N]\n\
         \x20                  [--port P] [--llvm] [--output PATH] [--force]\n\
         \x20                                    multi-stage Dockerfile + .dockerignore, compiled in the image\n\
         \x20                                    by the Forge backend (--llvm: by LLVM)\n\
         \x20 forge docker build [-t TAG] [-f FILE] [--platform P] [--forge-src DIR] [CONTEXT] [-- docker args]\n\
         \x20 forge docker prepare [--recipe-path recipe.json]   the manifests and lockfile, no sources\n\
         \x20 forge docker cook [--recipe-path recipe.json] [--release] [--target T] [build args]\n\
         \x20                  compile the recipe's dependencies only\n\n\
         environment: FORGE_STORE (overrides $FORGE_HOME/config.toml; default ~/.forge/store), FORGE_HOME, FORGE_BACKEND, FORGE_THREADS,\n\
         \x20 FORGE_JOBS (cargo's -j), FORGE_CODEGEN_THREADS (per rustc), FORGE_SCHEDULER=0 (do not\n\
         \x20 share the CPU budget with the other builds of the machine),\n\
         \x20 FORGE_BUILD_STD=1 (build and run: compile std with Forge too, once per toolchain and flags)\n\
         \x20 FORGE_NATIVE_CACHE=0 (do not cache C/C++ objects; 1: use the built-in cache even when ccache is installed),\n\
         \x20 FORGE_STORE_VERIFY=1 (quarantine store entries that fail verification, and say so),\n\
         \x20 FORGE_ALLOW_UNTRUSTED_BACKEND=1 (load a plugin that other users could have replaced)\n\n\
         IR tools:\n  forge compile in.fir -o out.o [-O0..-O3] [--verify] [--target T] [-j N]\n  forge disasm in.fir [-O..]\n  forge opt in.fir [-O..]          (print optimized IR)\n  forge bench in.fir [-O..] [-n ITERS] [-j N]\n  forge gen out.fir [N] [--big]  (N functions; --big: N diamond segments in one function)"
    );
    ExitCode::from(2)
}

fn parse_args(mut it: impl Iterator<Item = String>) -> Option<Args> {
    let cmd = it.next()?;
    let mut a = Args {
        cmd,
        input: None,
        output: None,
        opt: OptLevel::O0,
        verify: false,
        triple: None,
        threads: 1,
        iters: 5,
        rest: Vec::new(),
    };
    while let Some(s) = it.next() {
        match s.as_str() {
            "-o" => a.output = Some(it.next()?),
            "-O0" => a.opt = OptLevel::O0,
            "-O1" => a.opt = OptLevel::O1,
            "-O2" => a.opt = OptLevel::O2,
            "-O3" => a.opt = OptLevel::O3,
            "--verify" => a.verify = true,
            "--target" => a.triple = Some(it.next()?),
            _ if s.starts_with("--target=") => a.triple = Some(s["--target=".len()..].to_string()),
            "-j" => a.threads = it.next()?.parse().ok()?,
            "-n" => a.iters = it.next()?.parse().ok()?,
            "--big" => a.rest.push(s),
            // An option is not a path: `forge gen --help` must not write a
            // file named `--help`.
            _ if s.len() > 1 && s.starts_with('-') => return None,
            _ if a.input.is_none() => a.input = Some(s),
            _ => a.rest.push(s),
        }
    }
    Some(a)
}

#[test]
fn ir_tool_options_are_not_taken_for_paths() {
    let parse = |items: &[&str]| parse_args(items.iter().map(|s| s.to_string()));
    for argv in [&["gen", "--help"][..], &["opt", "-h"], &["compile", "--bogus", "in.fir"], &["gen", "out.fir", "--size", "5"]] {
        assert!(parse(argv).is_none(), "{argv:?}");
    }
    let a = parse(&["gen", "--big", "out.fir", "20"]).unwrap();
    assert_eq!((a.input.as_deref(), a.rest.as_slice()), (Some("out.fir"), &["--big".to_string(), "20".to_string()][..]));
    let a = parse(&["compile", "in.fir", "-o", "-", "-O2", "--target=x86_64-unknown-linux-gnu"]).unwrap();
    assert_eq!((a.input.as_deref(), a.output.as_deref()), (Some("in.fir"), Some("-")));
}

fn load(path: &str) -> Result<forge::ir::Module, String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    forge::ir::parse::parse_module(&src).map_err(|e| format!("{path}:{e}"))
}

fn options(a: &Args) -> CompileOptions {
    let mut o = CompileOptions { opt_level: a.opt, verify: a.verify, threads: a.threads, ..Default::default() };
    if let Some(t) = &a.triple {
        o.triple = t.clone();
    }
    o
}

/// The llvm-tools binary beside an active rustc's target libraries.
fn toolchain_objdump(target_libdir: &Path) -> Option<PathBuf> {
    let tool = target_libdir
        .parent()?
        .join("bin")
        .join(format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX));
    tool.is_file().then_some(tool)
}

fn objdump() -> Option<PathBuf> {
    if let Ok(out) = Command::new("rustc").args(["--print", "target-libdir"]).output()
        && out.status.success()
        && let Some(tool) = toolchain_objdump(Path::new(String::from_utf8_lossy(&out.stdout).trim()))
    {
        return Some(tool);
    }
    Command::new("llvm-objdump").arg("--version").output().ok().filter(|o| o.status.success()).map(|_| "llvm-objdump".into())
}

#[test]
fn objdump_is_found_beside_the_active_target_libraries() {
    let root = store::test_dir("toolchain-objdump");
    let target = root.join("lib/rustlib/example-target");
    let libdir = target.join("lib");
    std::fs::create_dir_all(&libdir).unwrap();
    assert_eq!(toolchain_objdump(&libdir), None);
    let bin = target.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let tool = bin.join(format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&tool, b"").unwrap();
    assert_eq!(toolchain_objdump(&libdir), Some(tool));
    std::fs::remove_dir_all(root).unwrap();
}

fn run(a: Args) -> Result<(), String> {
    match a.cmd.as_str() {
        "compile" => {
            let input = a.input.clone().ok_or("missing input")?;
            let out = a.output.clone().unwrap_or_else(|| input.trim_end_matches(".fir").to_string() + ".o");
            let m = load(&input)?;
            let obj = forge::compile_module(m, &options(&a)).map_err(|e| e.to_string())?;
            std::fs::write(&out, obj).map_err(|e| format!("{out}: {e}"))
        }
        "disasm" => {
            let input = a.input.clone().ok_or("missing input")?;
            let m = load(&input)?;
            let obj = forge::compile_module(m, &options(&a)).map_err(|e| e.to_string())?;
            let od = objdump().ok_or("llvm-objdump not found")?;
            // In a fresh private directory: a path in a shared `/tmp` could
            // be a symlink planted by another user. Removed on drop.
            let dir = private_tmp::PrivateDir::new("disasm").map_err(|e| e.to_string())?;
            dir.create_file("out.o").and_then(|mut f| std::io::Write::write_all(&mut f, &obj)).map_err(|e| e.to_string())?;
            let result = Command::new(od).args(["-d", "-r", "--no-show-raw-insn"]).arg(dir.path().join("out.o")).output();
            drop(dir);
            let o = result.map_err(|e| e.to_string())?;
            if !o.status.success() { return Err(String::from_utf8_lossy(&o.stderr).into_owned()); }
            print!("{}", String::from_utf8_lossy(&o.stdout));
            Ok(())
        }
        "opt" => {
            // Print the optimized IR (like `opt -S`).
            let input = a.input.clone().ok_or("missing input")?;
            let mut m = load(&input)?;
            forge::optimize_module(&mut m, a.opt);
            print!("{}", forge::ir::print::module_to_string(&m));
            Ok(())
        }
        "bench" => {
            let input = a.input.clone().ok_or("missing input")?;
            let m = load(&input)?;
            bench(m, &a)
        }
        "gen" => {
            let out = a.input.clone().ok_or("missing output path")?;
            let n: usize = a.rest.first().and_then(|s| s.parse().ok()).unwrap_or(1000);
            let text = if a.rest.iter().any(|s| s == "--big") { gen_big(n) } else { gen_module(n) };
            std::fs::write(&out, text).map_err(|e| e.to_string())
        }
        _ => Err(format!("unknown command {}", a.cmd)),
    }
}

/// CPU time of the calling thread (robust against machine load).
#[cfg(windows)]
fn thread_cpu_secs() -> f64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn GetThreadTimes(thread: *mut std::ffi::c_void, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    }
    let (mut created, mut exited, mut kernel, mut user) = (0, 0, 0, 0);
    // FILETIMEs are pairs of 32-bit words counting 100 ns ticks.
    unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    (kernel + user) as f64 * 1e-7
}

#[cfg(unix)]
fn thread_cpu_secs() -> f64 {
    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clk: u32, ts: *mut Timespec) -> i32;
    }
    #[cfg(target_os = "macos")]
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    #[cfg(not(target_os = "macos"))]
    const CLOCK_THREAD_CPUTIME_ID: u32 = 3;
    let mut ts = Timespec { sec: 0, nsec: 0 };
    unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.sec as f64 + ts.nsec as f64 * 1e-9
}

fn bench(m: forge::ir::Module, a: &Args) -> Result<(), String> {
    let opts = options(a);
    let isa = forge::lookup_isa(&opts.triple).map_err(|e| e.to_string())?;
    // Optimize once (the optimizer is measured separately).
    let mut m2 = m.clone();
    let t0 = Instant::now();
    forge_opt_optimize(&mut m2, opts.opt_level);
    let opt_time = t0.elapsed();
    let mut best = f64::MAX;
    let mut best_cpu = f64::MAX;
    let mut stats = None;
    for _ in 0..a.iters.max(1) {
        let t = Instant::now();
        let c0 = thread_cpu_secs();
        let (funcs, st) = forge::compile_functions(&*isa, &m2, opts.threads).map_err(|e| e.to_string())?;
        let dt = t.elapsed().as_secs_f64();
        best_cpu = best_cpu.min(thread_cpu_secs() - c0);
        best = best.min(dt);
        std::hint::black_box(&funcs);
        stats = Some(st);
    }
    let st = stats.unwrap();
    let t = Instant::now();
    let (funcs, _) = forge::compile_functions(&*isa, &m2, opts.threads).map_err(|e| e.to_string())?;
    let obj = forge::codegen_object(&*isa, &m2, &funcs);
    let obj_time = t.elapsed().as_secs_f64() - best;
    println!(
        "{} functions, {} IR insts -> {} machine insts, {} code bytes",
        st.functions, st.ir_insts, st.machine_insts, st.code_bytes_or(&funcs)
    );
    println!("optimizer ({:?}): {:.2} ms", opts.opt_level, opt_time.as_secs_f64() * 1e3);
    println!(
        "codegen (isel+regalloc+emit, {} thread(s)): {:.2} ms = {:.2} M IR insts/s",
        st.threads_used,
        best * 1e3,
        st.ir_insts as f64 / best / 1e6
    );
    if st.threads_used == 1 {
        println!(
            "codegen thread CPU time: {:.2} ms = {:.2} M IR insts/s per thread",
            best_cpu * 1e3,
            st.ir_insts as f64 / best_cpu / 1e6
        );
    }
    println!("object writing: ~{:.2} ms ({} bytes)", obj_time.max(0.0) * 1e3, obj.len());
    Ok(())
}

#[test]
fn bench_reports_an_unsupported_target() {
    let m = forge::ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n").unwrap();
    let a = parse_args(["bench", "f.fir", "--target", "bogus-tgt"].into_iter().map(str::to_string)).unwrap();
    let err = bench(m, &a).unwrap_err();
    assert!(err.contains("unsupported architecture"), "{err}");
}

fn forge_opt_optimize(m: &mut forge::ir::Module, level: OptLevel) {
    forge::optimize_module(m, level);
}

/// Synthetic module: a mix of arithmetic, loops, calls, memory and
/// branches, sized to look like real compiled Rust.
fn gen_module(n: usize) -> String {
    let mut s = String::new();
    s.push_str("decl @ext(i64, i64) -> i64 import\n");
    for k in 0..n {
        s.push_str(&format!(
            r#"func @f{k}(i64, i64, i64) -> i64 export {{
  ss0 = slot 64 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  v4 = iconst.i64 {c1}
  jump block1(v3, v0)
block1(v5: i64, v6: i64):
  v7 = imul v6, v4
  v8 = iadd v7, v1
  v9 = ushr v8, v4
  v10 = bxor v8, v9
  v11 = iconst.i64 7
  v12 = band v5, v11
  v13 = ishl v12, v11
  v14 = stack_addr ss0
  v15 = iadd v14, v13
  store v10, v14+8
  v16 = load.i64 v14+8
  v17 = iadd v16, v5
  v18 = iconst.i64 1
  v19 = iadd v5, v18
  v20 = icmp ult v19, v2
  brif v20, block1(v19, v17), block2
block2:
  v21 = icmp eq v17, v3
  brif v21, block3, block4
block3:
  v22 = call @ext(v17, v1)
  v23 = iadd v22, v0
  return v23
block4:
  v24 = sdiv v17, v4
  v25 = select v21, v24, v6
  v26 = smax v25, v1
  return v26
}}
"#,
            c1 = 3 + k % 7
        ));
    }
    s
}

/// One big function: `n` diamond segments; each segment uses values defined
/// in earlier segments (long live ranges across many blocks), plus calls.
fn gen_big(n: usize) -> String {
    let mut s = String::from("decl @ext(i64, i64) -> i64 import\nfunc @big(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n");
    let mut vals: Vec<String> = vec!["a".into(), "b".into()];
    let mut blk = 0;
    let mut x = 12345u64;
    let mut rnd = |m: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % m as u64) as usize
    };
    for k in 0..n {
        let p = vals[vals.len() - 1 - rnd(vals.len().min(40))].clone();
        let q = vals[vals.len() - 1 - rnd(vals.len().min(200))].clone();
        s += &format!("  c{k} = iconst.i64 {}\n  m{k} = imul {p}, c{k}\n  x{k} = bxor m{k}, {q}\n", k % 97 + 3);
        s += &format!("  t{k} = icmp ult x{k}, {p}\n");
        let (bt, be, bj) = (blk + 1, blk + 2, blk + 3);
        blk += 3;
        s += &format!("  brif t{k}, block{bt}, block{be}\nblock{bt}:\n  y{k} = iadd x{k}, {q}\n  jump block{bj}(y{k})\n");
        if k % 8 == 0 {
            s += &format!("block{be}:\n  z{k} = call @ext(x{k}, {p})\n  jump block{bj}(z{k})\n");
        } else {
            s += &format!("block{be}:\n  z{k} = isub x{k}, {q}\n  jump block{bj}(z{k})\n");
        }
        s += &format!("block{bj}(w{k}: i64):\n");
        vals.push(format!("x{k}"));
        vals.push(format!("w{k}"));
    }
    let mut acc = "a".to_string();
    for k in (0..n).step_by((n / 50).max(1)) {
        s += &format!("  r{k} = iadd {acc}, w{k}\n");
        acc = format!("r{k}");
    }
    s += &format!("  return {acc}\n}}\n");
    s
}

fn rustc_like(arg: &str) -> bool {
    let name = std::path::Path::new(arg).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if cfg!(windows) {
        name.eq_ignore_ascii_case("rustc.exe") || name.eq_ignore_ascii_case("clippy-driver.exe")
    } else {
        matches!(name, "rustc" | "clippy-driver")
    }
}

#[test]
fn wrapper_recognizes_native_compiler_names() {
    assert!(rustc_like(&format!("bin/rustc{}", std::env::consts::EXE_SUFFIX)));
    assert_eq!(rustc_like("bin/Rustc.EXE"), cfg!(windows));
    assert_eq!(rustc_like("bin/CLIPPY-driver.Exe"), cfg!(windows));
    assert!(!rustc_like("bin/rustc.exe.bak"));
}

fn child_exit_code(code: i32) -> ExitCode {
    #[cfg(windows)]
    {
        use std::os::windows::process::ExitCodeExt;
        // ExitStatus::code exposes the DWORD as i32, including NTSTATUS
        // failures with the high bit set. Preserve all 32 bits for Cargo.
        ExitCode::from_raw(code as u32)
    }
    #[cfg(not(windows))]
    {
        ExitCode::from(code.clamp(0, 255) as u8)
    }
}

#[cfg(windows)]
#[test]
fn child_status_preserves_the_windows_exit_code() {
    use std::os::windows::process::ExitCodeExt;
    for raw in [0, 101, 256, 0xc000_0005, 0xc000_0409] {
        assert_eq!(child_exit_code(raw as i32), ExitCode::from_raw(raw));
    }
}

fn dist_or_cross_args(argv: &[String]) -> Option<(&str, Vec<String>)> {
    match argv {
        [cmd, rest @ ..] if matches!(cmd.as_str(), "dist" | "cross") => {
            Some((cmd.as_str(), rest.to_vec()))
        }
        [tc, cmd, rest @ ..] if tc.len() > 1 && tc.starts_with('+') && matches!(cmd.as_str(), "dist" | "cross") => {
            let mut args = Vec::with_capacity(rest.len() + 1);
            args.push(tc.clone());
            args.extend(rest.iter().cloned());
            Some((cmd.as_str(), args))
        }
        _ => None,
    }
}

#[test]
fn prefixed_toolchain_reaches_dist_and_cross() {
    let args = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    assert_eq!(
        dist_or_cross_args(&args(&["+nightly-2026-11-13", "dist", "--dry-run"])),
        Some(("dist", args(&["+nightly-2026-11-13", "--dry-run"])))
    );
    assert_eq!(
        dist_or_cross_args(&args(&["+1.100.1", "cross", "linux-x64", "check"])),
        Some(("cross", args(&["+1.100.1", "linux-x64", "check"])))
    );
    assert_eq!(
        dist_or_cross_args(&args(&["dist", "--json"])),
        Some(("dist", args(&["--json"])))
    );
    assert_eq!(dist_or_cross_args(&args(&["+nightly", "build"])), None);
    assert_eq!(dist_or_cross_args(&args(&["+", "dist"])), None);
}

fn main() -> ExitCode {
    let mut args = std::env::args_os();
    let argv0 = args.next();
    #[cfg(unix)]
    if let Some(status) = argv0.as_deref().and_then(|name| native_cache::run(name, &mut args)) {
        return ExitCode::from(status);
    }
    let mut args = args.peekable();
    // Cargo starts rustdoc with options, and rustc wrappers with the compiler path.
    if let Some(rustdoc) = std::env::var_os("__FORGE_RUSTDOC")
        && args.peek().is_some_and(|arg| arg.as_encoded_bytes().starts_with(b"-"))
    {
        return child_exit_code(wrapper::run_rustdoc(&rustdoc, args.collect()));
    }
    let valid_name = argv0.as_deref().is_none_or(|name| name.to_str().is_some());
    let Some(argv) = valid_name.then(|| args.map(|arg| arg.into_string().ok()).collect::<Option<Vec<String>>>()).flatten() else {
        // An argument that is not Unicode: nothing here can parse or key
        // it. Run what we stand in for (rustc as a wrapper, cargo otherwise).
        let mut args = std::env::args_os().skip(1);
        let compiler = if std::env::var_os("__FORGE_WRAPPER").is_some() { args.next() } else { None };
        let status = Command::new(compiler.as_deref().unwrap_or(std::ffi::OsStr::new("cargo"))).args(args).status();
        return child_exit_code(status.ok().and_then(|s| s.code()).unwrap_or(1));
    };
    // Cargo runs us as `forge <rustc> <args>` during a `forge build`.
    if std::env::var_os("__FORGE_WRAPPER").is_some() && argv.first().is_some_and(|arg| rustc_like(arg)) {
        return child_exit_code(wrapper::run(&argv));
    }
    if let Some((cmd, args)) = dist_or_cross_args(&argv) {
        return child_exit_code(match cmd {
            "dist" => dist::dist_cmd(&args),
            "cross" => dist::cross_cmd(&args),
            _ => unreachable!(),
        });
    }
    match argv.first().map(String::as_str) {
        None | Some("-h" | "--help") => return usage(),
        Some("help") if argv.len() == 1 => return usage(),
        Some("compile" | "disasm" | "opt" | "gen") => {}
        // `forge bench x.fir` benchmarks the code generator; `forge bench`
        // is `cargo bench`.
        Some("bench") if argv.get(1).is_some_and(|a| a.ends_with(".fir")) => {}
        Some("store") => return child_exit_code(front::store_cmd(&argv[1..])),
        #[cfg(unix)]
        Some("worktree") => return child_exit_code(worktree::cmd(&argv[1..])),
        // Not cargo's either: cargo would only say it has no such command.
        #[cfg(not(unix))]
        Some("worktree") => {
            eprintln!("forge: `forge worktree seed` is only available on Unix");
            return ExitCode::FAILURE;
        }
        Some("du") => return child_exit_code(front::du_cmd(&argv[1..])),
        Some("doctor") => return child_exit_code(doctor::run(&argv[1..])),
        Some("audit") => return child_exit_code(audit::run(&argv[1..])),
        Some("unused") => return child_exit_code(deps::unused_cmd(&argv[1..])),
        Some("outdated") => return child_exit_code(deps::outdated_cmd(&argv[1..])),
        Some("docker") => return child_exit_code(docker::cmd(&argv[1..])),
        Some("self-update") => return child_exit_code(self_update::cmd(&argv[1..])),
        Some("--forge-version") => {
            println!("{}", self_update::BuildInfo::current().describe());
            return ExitCode::SUCCESS;
        }
        Some("setup") => return child_exit_code(front::setup_cmd(&argv[1..])),
        Some("size" | "bloat") => return child_exit_code(size::cmd(&argv[1..])),
        Some(tc) if tc.len() > 1 && tc.starts_with('+') && matches!(argv.get(1).map(String::as_str), Some("size" | "bloat")) => {
            return child_exit_code(size::cmd_with_toolchain(Some(tc), &argv[2..]));
        }
        Some("timings") => return child_exit_code(timings::cmd(&argv[1..])),
        Some(tc) if tc.len() > 1 && tc.starts_with('+') && argv.get(1).map(String::as_str) == Some("timings") => {
            let args: Vec<String> = std::iter::once(tc.to_string()).chain(argv[2..].iter().cloned()).collect();
            return child_exit_code(timings::cmd(&args));
        }
        Some("watch") => return child_exit_code(watch::cmd(&argv[1..])),
        Some(_) if test_runner::wanted(&argv) => return child_exit_code(test_runner::run(&argv)),
        Some(_) => return child_exit_code(front::cargo(&argv)),
    }
    let Some(a) = parse_args(argv.into_iter()) else { return usage() };
    match run(a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("forge: {e}");
            ExitCode::FAILURE
        }
    }
}

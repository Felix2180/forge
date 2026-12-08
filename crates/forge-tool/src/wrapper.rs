//! `forge` as cargo's `RUSTC_WRAPPER`: every rustc invocation of a
//! `forge build` goes through [`run`].
//!
//! For each compilation it
//!
//! 1. picks the backend: Forge for target code (`-C panic=abort`, not a
//!    proc-macro), LLVM for what runs inside the compiler or needs unwinding
//!    (with `FORGE_HOST_MACROS`, Forge for proc-macros and the host
//!    libraries too: see "Host code" below);
//! 2. computes a key from everything that determines the output;
//! 3. on a hit, clones the outputs from the store into `--out-dir` and
//!    replays rustc's messages; on a miss, runs rustc and stores the result.
//!
//! ## The key
//!
//! Level 1 (`K1`), known before compiling: rustc version, backend (plugin
//! content hash) and whether this unit uses it, the working directory, every
//! argument (features and cfgs, opt flags, `-C metadata`, RUSTFLAGS, ...),
//! the environment cargo sets (`CARGO_PKG_*`, ...), the contents of the
//! build script's `OUT_DIR`, and the identity of every `--extern`.
//!
//! Level 2: the source files and `env!` variables rustc actually read. They
//! are only known after a compilation (from its dep-info), so each stored
//! unit keeps that list in its manifest, and a lookup re-hashes the files of
//! every manifest under `K1` until one matches. A crate is never identified
//! by its name or version: only by the bytes rustc read.
//!
//! ## Dependency identity
//!
//! Next to a Rust dependency artifact `F` the wrapper leaves a small id file holding
//! `K1` and `sha256(F)`. A dependent verifies the bytes before using
//! `H(K1, sha256(F))` as the id of its `--extern`. Since
//! `K1` contains the ids of the unit's own dependencies, an id covers the
//! whole dependency graph below it, object code included; that is what
//! makes caching a link step (a binary, a proc-macro) sound. An extern
//! without a valid id file (built by plain cargo, or modified since) is
//! hashed by content instead, and nothing linking against it is cached.
//!
//! What rustc printed is replayed as it was, so a unit that printed
//! diagnostics is stored under `K1` and the flags they were rendered with
//! (`--color`, `--diagnostic-width`; see [`rendered_key`]). Its id stays
//! `K1`'s: the width of a terminal does not change what dependents read.
//!
//! Paths inside the project's target directory are replaced by placeholders
//! in keys, dep-info and messages, so a unit built in one project is found
//! from another. An output that embeds the target directory's path is not
//! stored.
//!
//! ## Clippy
//!
//! Cargo runs `forge clippy-driver rustc <args>` for the crates of the
//! workspace ([`split_compiler`]). These units are stored like any other,
//! under a key that also holds the driver, the environment it reads and its
//! configuration files ([`clippy_key`]).
//!
//! ## Workspace crates
//!
//! The front-end names the workspace root (`__FORGE_WORKSPACE_ROOT`, unless
//! `FORGE_RELOCATE_WORKSPACE=0`). In the key of a unit that can be stored,
//! the root becomes [`WORKSPACE`] in the working directory, the manifest
//! path and the source path, and rustc is told to do the same in what it
//! writes (`--remap-path-prefix`): another checkout of the workspace (a git
//! worktree) finds the unit, and gets dep-info and diagnostics with its own
//! paths. Three things keep a unit in its checkout:
//!
//! * an output that still holds the root's path is not stored;
//! * a crate that read `env!("CARGO_MANIFEST_DIR")` has the value in its
//!   manifest, which no other checkout matches;
//! * so does a crate that could load a proc-macro which looks for the
//!   package's directory itself ([`Invocation::loads_manifest_reader`]): the
//!   files it read are in no dep-info.
//!
//! ## Host code (`FORGE_HOST_MACROS`, opt-in)
//!
//! A proc-macro is code rustc loads and runs while it compiles another
//! crate, so a bad one does not fail where it was compiled. With the
//! option, Forge compiles the proc-macros and the libraries of the host
//! side ([`Invocation::host_code`]), and the wrapper keeps, next to each
//! such artifact, a record of the unit and of what it links
//! ([`HostRecord`]). When rustc then fails on a crate that can load such a
//! proc-macro, three failures make one a suspect ([`note_host_failure`]):
//!
//! * rustc says it cannot load the proc-macro: that one;
//! * rustc crashes before macro expansion is over (no dep-info yet), and
//!   crashes again when the wrapper runs it a second time: the ones its
//!   backtrace names, or every Forge-compiled proc-macro it could load;
//! * the proc-macro does not link: that one.
//!
//! A suspect goes back to LLVM with every host library Forge compiled for
//! it (their LLVM-only markers, as for a crate the backend cannot
//! compile), and the front-end runs cargo again with another configuration
//! id: cargo holds those units for up to date, they did compile. The
//! second attempt decides. The crate that failed gets further with LLVM's
//! proc-macros: the fallback stays, and later builds say so. It fails the
//! same way: Forge was not to blame, the markers are removed, and rustc's
//! failure is the build's.
//!
//! A panic or an error of the proc-macro is its own behavior, and what
//! rustc says of it goes to the user as it is.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::sha256::{self, Sha256};
use crate::store::{self, Manifest, Method, Output, Store};

#[cfg(not(any(
    all(windows, target_arch = "x86_64", any(target_env = "gnu", target_env = "msvc")),
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "macos", target_arch = "x86_64"),
)))]
pub const HOST_TARGET: &str = "aarch64-apple-darwin";
// Not a plugin host, but a Forge built by an x86_64 toolchain (under
// Rosetta on Apple silicon) must still name the host it runs on.
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
pub const HOST_TARGET: &str = "x86_64-apple-darwin";

// On macOS the fallback above must not stand for a Mac of the other
// architecture: doctor and the toolchain checks would name the wrong host.
#[cfg(target_os = "macos")]
const _: () = assert!(starts_with(HOST_TARGET, std::env::consts::ARCH), "HOST_TARGET names another architecture");

#[cfg(target_os = "macos")]
const fn starts_with(s: &str, prefix: &str) -> bool {
    let (s, prefix) = (s.as_bytes(), prefix.as_bytes());
    if s.len() < prefix.len() {
        return false;
    }
    let mut i = 0;
    while i < prefix.len() {
        if s[i] != prefix[i] {
            return false;
        }
        i += 1;
    }
    true
}
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
pub const HOST_TARGET: &str = "aarch64-unknown-linux-gnu";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
pub const HOST_TARGET: &str = "x86_64-unknown-linux-gnu";
#[cfg(all(windows, target_arch = "x86_64", target_env = "gnu"))]
pub const HOST_TARGET: &str = "x86_64-pc-windows-gnu";
#[cfg(all(windows, target_arch = "x86_64", target_env = "msvc"))]
pub const HOST_TARGET: &str = "x86_64-pc-windows-msvc";

/// Rust target names accepted by both the front-end and the per-crate wrapper.
pub const FORGE_TARGETS: &[&str] = &[
    "aarch64-apple-darwin", "x86_64-apple-darwin",
    "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-musl", "x86_64-unknown-linux-musl",
    "aarch64-linux-android",
    "aarch64-apple-ios", "aarch64-apple-ios-sim", "aarch64-apple-ios-macabi",
    "aarch64-apple-tvos", "aarch64-apple-tvos-sim",
    "aarch64-apple-watchos", "aarch64-apple-watchos-sim",
    "aarch64-apple-visionos", "aarch64-apple-visionos-sim",
    "wasm32-unknown-unknown", "wasm32-wasip1",
];

/// Linux musl targets that ship self-contained CRT/libc/libunwind in rustup
/// and can be cross-linked directly with `rust-lld`.
pub const LINUX_MUSL_TARGETS: &[&str] = &[
    "aarch64-unknown-linux-musl",
    "x86_64-unknown-linux-musl",
];

/// Accepted with `FORGE_EXPERIMENTAL_WINDOWS=1` only.
pub const WINDOWS_GNU: &str = "x86_64-pc-windows-gnu";
pub const WINDOWS_MSVC: &str = "x86_64-pc-windows-msvc";
pub const WINDOWS_OPT_IN: &str = "enable the experimental x64 Windows backend with FORGE_EXPERIMENTAL_WINDOWS=1";

pub fn is_experimental_windows(target: &str) -> bool {
    matches!(target, WINDOWS_GNU | WINDOWS_MSVC)
}

pub(super) fn is_wasm32(target: &str) -> bool {
    target.starts_with("wasm32-")
}

pub(super) fn allows_forge_unwind(target: &str, panic_abort: bool, force_unwind: bool) -> bool {
    panic_abort || (!is_wasm32(target) && (target != WINDOWS_MSVC || force_unwind))
}

/// Hosts the Forge plugin runs on: rustc for that machine loads it.
/// Apple Arm64 and glibc Linux (Arm64, x64) natively; x64 Windows behind
/// `FORGE_EXPERIMENTAL_WINDOWS=1`.
pub const NATIVE_HOSTS: &[&str] = &["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"];

/// Can the plugin be loaded by a rustc whose host is `host`?
pub fn host_supported(host: &str) -> bool {
    NATIVE_HOSTS.contains(&host) || is_experimental_windows(host)
}

pub fn is_linux_gnu_host(host: &str) -> bool {
    matches!(host, "aarch64-unknown-linux-gnu" | "x86_64-unknown-linux-gnu")
}

pub fn supported_target(target: &str) -> bool {
    FORGE_TARGETS.contains(&target)
        || (is_experimental_windows(target) && std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() == Ok("1"))
}

/// What the `forge` front-end decided, passed through the environment.
#[derive(Clone)]
pub struct Ctx {
    pub store_root: PathBuf,
    pub no_store: bool,
    pub rustc_id: String,
    /// The Forge plugin, when this build uses it.
    pub backend: Option<String>,
    pub backend_id: String,
    /// The build unwinds on panic (cargo's default profile, tests,
    /// benches): units without `-C panic=abort` go through Forge too.
    /// When false, such units are host code of a `panic = "abort"` build
    /// (build scripts, proc-macro dependencies) and stay on LLVM.
    pub unwind: bool,
    /// Explicit opt-in via `--unwind`, including for experimental targets.
    pub force_unwind: bool,
    pub cross: bool,
    /// Host triple reported by `rustc -vV` (defaults to [`HOST_TARGET`]).
    pub host: String,
    /// `FORGE_HOST_MACROS`: proc-macros and host libraries go through Forge
    /// too (see the module doc).
    pub host_macros: bool,
    /// Value for `-Zthreads`, if the front-end wants the parallel frontend.
    pub threads: Option<String>,
    /// The same for a unit LLVM generates code for.
    pub llvm_threads: Option<String>,
    pub session: Option<PathBuf>,
    /// The canonical workspace root, when its crates are shared between
    /// checkouts.
    pub workspace_root: Option<PathBuf>,
    /// The first build of a target directory: nothing to reuse from an
    /// incremental cache, so units are compiled without one and stored.
    pub cold: bool,
    /// Set `RUSTC_BOOTSTRAP=1` ONLY on the wrapped `rustc` invocation that
    /// passes `-Zcodegen-backend=...` (when compiling with a stable toolchain
    /// that matches a Forge plugin).
    pub rustc_bootstrap: bool,
}

/// Whether the caller explicitly disabled unstable `-Z` flags via
/// `RUSTC_BOOTSTRAP=-1` (which forces even a nightly `rustc` to act like
/// stable and reject `-Zcodegen-backend` / `-Zthreads`).
pub(crate) fn rustc_bootstrap_disabled() -> bool {
    std::env::var("RUSTC_BOOTSTRAP").as_deref() == Ok("-1")
}

impl Ctx {
    pub fn from_env() -> Option<Ctx> {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let bootstrap_disabled = rustc_bootstrap_disabled();
        Some(Ctx {
            store_root: PathBuf::from(var("__FORGE_STORE")?),
            no_store: var("__FORGE_NO_STORE").is_some(),
            rustc_id: var("__FORGE_RUSTC_ID")?,
            backend: (!bootstrap_disabled).then(|| var("__FORGE_BACKEND")).flatten(),
            backend_id: if bootstrap_disabled { "llvm".into() } else { var("__FORGE_BACKEND_ID").unwrap_or_else(|| "llvm".into()) },
            unwind: var("__FORGE_UNWIND").is_some(),
            force_unwind: var("__FORGE_FORCE_UNWIND").is_some(),
            cross: var("__FORGE_CROSS").is_some(),
            host: var("__FORGE_HOST").unwrap_or_else(|| HOST_TARGET.to_string()),
            host_macros: var("__FORGE_HOST_MACROS").is_some(),
            threads: (!bootstrap_disabled).then(|| var("__FORGE_THREADS")).flatten(),
            llvm_threads: (!bootstrap_disabled).then(|| var("__FORGE_LLVM_THREADS")).flatten(),
            session: var("__FORGE_SESSION").map(PathBuf::from),
            workspace_root: var("__FORGE_WORKSPACE_ROOT").map(PathBuf::from),
            cold: var("__FORGE_COLD_TARGET").is_some(),
            rustc_bootstrap: !bootstrap_disabled && var("__FORGE_RUSTC_BOOTSTRAP").is_some(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extern<'a> {
    /// `name` or `opts:name`.
    pub spec: &'a str,
    pub path: Option<&'a str>,
}

/// One rustc compilation, as cargo asked for it.
#[derive(Debug, Clone)]
pub struct Invocation<'a> {
    pub crate_name: &'a str,
    pub crate_types: Vec<&'a str>,
    pub emit: Vec<&'a str>,
    pub out_dir: &'a Path,
    pub extra_filename: &'a str,
    pub externs: Vec<Extern<'a>>,
    /// `-L` directories other than `dependency=` ones: (kind, path).
    pub search_dirs: Vec<(&'a str, &'a str)>,
    /// The `-L dependency=` directories: where rustc finds the crates no
    /// `--extern` names (a proc-macro another crate re-exports).
    pub dep_dirs: Vec<&'a str>,
    pub target: Option<&'a str>,
    pub panic_abort: bool,
    pub is_test: bool,
    /// Every argument that goes into the key verbatim, as (flag, value).
    pub hashed: Vec<(&'a str, &'a str)>,
    /// The flags that only change how diagnostics are printed.
    pub rendering: Vec<(&'a str, &'a str)>,
    /// Why this unit must not be stored, if so.
    pub uncacheable: Option<&'static str>,
}

/// Matches a `-C` / `-Z` option name against a hyphenated canonical name,
/// accepting `_` in `actual` wherever `canonical_dash` has `-` (as rustc does).
fn same_flag_name(actual: &str, canonical_dash: &str) -> bool {
    actual.len() == canonical_dash.len()
        && actual.bytes().zip(canonical_dash.bytes()).all(|(a, b)| a == b || (a == b'_' && b == b'-'))
}

const LONG_WITH_VALUE: &[&str] = &[
    "--cfg", "--check-cfg", "--crate-name", "--crate-type", "--edition", "--emit", "--print", "--extern", "--sysroot",
    "--error-format", "--json", "--color", "--diagnostic-width", "--remap-path-prefix", "--cap-lints", "--codegen",
    "--out-dir", "--explain", "--target", "--allow", "--warn", "--deny", "--forbid", "--force-warn", "--env-set",
];

impl<'a> Invocation<'a> {
    /// `None` when `args` is not a compilation the wrapper understands
    /// (`rustc -vV`, `--print`, stdin input, ...): those run untouched.
    pub fn parse(args: impl IntoIterator<Item = &'a str>) -> Option<Self> {
        let mut args = args.into_iter();
        let mut inv = Invocation {
            crate_name: "",
            crate_types: Vec::new(),
            emit: Vec::new(),
            out_dir: Path::new(""),
            extra_filename: "",
            externs: Vec::new(),
            search_dirs: Vec::new(),
            dep_dirs: Vec::new(),
            target: None,
            panic_abort: false,
            is_test: false,
            hashed: Vec::with_capacity(args.size_hint().0),
            rendering: Vec::new(),
            uncacheable: None,
        };
        let mut input = None;
        let mut incremental = false;
        while let Some(a) = args.next() {
            if a.starts_with('@') || a == "-" {
                return None;
            }
            if !a.starts_with('-') {
                if input.replace(a).is_some() {
                    return None;
                }
                inv.hashed.push(("input", a));
                continue;
            }
            let (flag, value) = if a.starts_with("--") {
                match a.split_once('=') {
                    Some(pair) => pair,
                    None if LONG_WITH_VALUE.contains(&a) => (a, args.next()?),
                    None => (a, ""),
                }
            } else {
                let (f, rest) = a.split_at_checked(2)?;
                if !rest.is_empty() {
                    (f, rest)
                } else if matches!(f, "-C" | "-Z" | "-L" | "-l" | "-A" | "-W" | "-D" | "-F" | "-o") {
                    (f, args.next()?)
                } else {
                    (f, "")
                }
            };
            match flag {
                "--print" | "--explain" | "--version" | "-V" | "-h" | "--help" | "-o" => return None,
                "--crate-name" => inv.crate_name = value,
                "--crate-type" => inv.crate_types.extend(value.split(',')),
                "--emit" => {
                    if value.contains('=') {
                        return None;
                    }
                    inv.emit.extend(value.split(','));
                }
                "--target" => inv.target = Some(value),
                "--test" => inv.is_test = true,
                "--out-dir" => {
                    inv.out_dir = Path::new(value);
                    continue;
                }
                "--extern" => {
                    let (spec, path) = match value.split_once('=') {
                        Some((s, p)) => (s, Some(p)),
                        None => (value, None),
                    };
                    inv.externs.push(Extern { spec, path });
                    continue;
                }
                "-L" => {
                    let (kind, path) = match value.split_once('=') {
                        Some((k, p)) => (k, p),
                        None => ("all", value),
                    };
                    // The crates found through `dependency=` directories are
                    // covered by the ids of the `--extern`s (see module doc).
                    if kind != "dependency" {
                        inv.search_dirs.push((kind, path));
                    } else {
                        inv.dep_dirs.push(path);
                    }
                    continue;
                }
                "--diagnostic-width" | "--color" => {
                    inv.rendering.push((flag, value));
                    continue;
                }
                "-C" | "--codegen" => {
                    let (k, v) = value.split_once('=').unwrap_or((value, ""));
                    match k {
                        _ if same_flag_name(k, "extra-filename") => inv.extra_filename = v,
                        "panic" => inv.panic_abort = v == "abort",
                        "incremental" => {
                            // The incremental directory is per project.
                            incremental = true;
                            continue;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            inv.hashed.push((flag, value));
        }
        input?;
        if inv.crate_name.is_empty() || inv.out_dir.as_os_str().is_empty() || !inv.out_dir.is_absolute() {
            return None;
        }
        // How incremental compilation splits the code makes the objects
        // depend on the previous builds. Metadata has no such part.
        if incremental && !inv.is_check() {
            inv.uncacheable = Some("incremental");
        }
        if !inv.emit.contains(&"dep-info") {
            inv.uncacheable = Some("no dep-info");
        }
        Some(inv)
    }

    /// Does this unit only check (`cargo check`, `cargo clippy`)? It writes
    /// metadata and messages, and generates no code.
    fn is_check(&self) -> bool {
        self.emit.contains(&"metadata") && self.emit.iter().all(|e| matches!(*e, "dep-info" | "metadata"))
    }

    /// Does this unit run the linker (so its output depends on the object
    /// code of every crate below it, not just their metadata)?
    pub fn is_link(&self) -> bool {
        let links = self.is_test || self.crate_types.is_empty() || self.crate_types.iter().any(|t| !matches!(*t, "lib" | "rlib"));
        links && self.emit.contains(&"link")
    }

    fn effective_target(&self) -> &str {
        self.target.unwrap_or(HOST_TARGET)
    }

    fn panic_allows_forge(&self, ctx: &Ctx) -> bool {
        allows_forge_unwind(self.effective_target(), self.panic_abort, ctx.force_unwind)
    }

    fn has_explicit_linker(&self) -> bool {
        has_linker_or_flavor(self.hashed.iter().copied())
    }

    fn has_explicit_codegen_backend(&self) -> bool {
        self.hashed.iter().any(|(flag, value)| {
            *flag == "-Z" && same_flag_name(value.split_once('=').map_or(*value, |(name, _)| name), "codegen-backend")
        })
    }

    fn link_cache_blocker(&self, lib: Option<&OsStr>) -> Option<&'static str> {
        // The linker can use LIB to resolve both explicit inputs and
        // /DEFAULTLIB directives embedded in objects or archives.
        (self.effective_target() == WINDOWS_MSVC && self.is_link() && lib.is_some())
            .then_some("MSVC LIB search paths are not tracked")
    }

    /// Should a cold `dev` build strip Cargo's `-C incremental=<dir>` so this
    /// unit can populate and hit the shared store?
    ///
    /// Keep `-C incremental` only when the target is already blocked from
    /// caching (e.g. MSVC links with `LIB` set). Storable units — including
    /// libraries, proc-macros, tests, build scripts, and binaries — drop cold
    /// incremental state so another checkout gets a store hit.
    fn strip_cold_incremental(&self, lib: Option<&OsStr>) -> bool {
        self.link_cache_blocker(lib).is_none()
    }

    /// Can a library of this unit's side of the build be without native
    /// code (the plugin's "libraries without native code": its object is a
    /// stub, and the crate that links compiles the module written next to
    /// the rlib)? Only under the automatic whole-program mode
    /// (`FORGE_LTO=auto`, where executables compile their dependencies'
    /// modules anyway), and `FORGE_LAZY_LIBS=0` turns it off.
    ///
    /// A unit LLVM links cannot make that code: proc-macros and build
    /// scripts are LLVM's, and link the libraries cargo shares between the
    /// host and the target sides. Where cargo gives each unit its own
    /// output directory ([`Invocation::per_unit_dirs`]), what such a unit
    /// links is known when it is compiled
    /// ([`Invocation::links_deferred`]) and the build goes back to whole
    /// libraries then; in the one-directory layout only the units no host
    /// code can link qualify: the ones compiled with `--target` or
    /// `-C panic=abort`.
    pub fn deferred_side(&self) -> bool {
        self.deferred_side_with(std::env::var("FORGE_LTO").ok().as_deref(), std::env::var("FORGE_LAZY_LIBS").ok().as_deref())
    }

    /// [`Invocation::deferred_side`], given `FORGE_LTO` and `FORGE_LAZY_LIBS`.
    fn deferred_side_with(&self, lto: Option<&str>, lazy_libs: Option<&str>) -> bool {
        (self.target.is_some() || self.panic_abort || self.per_unit_dirs()) && lto == Some("auto") && lazy_libs != Some("0")
    }

    /// Cargo's layout with one output directory per unit
    /// (`<profile>/build/<package>/<hash>/out`): the `-L dependency=`
    /// directories and the `--extern` files of a unit are then exactly the
    /// crates it can link. (The older layout has one `deps` directory for
    /// every unit of a side.)
    pub fn per_unit_dirs(&self) -> bool {
        self.out_dir.file_name().is_some_and(|n| n == "out")
            && self.out_dir.parent().and_then(Path::parent).and_then(Path::parent).and_then(Path::file_name).is_some_and(|n| n == "build")
    }

    /// Does this unit link a library without native code? Check the archive
    /// itself so a missing sidecar also leads to a native rebuild. Used with
    /// [`Invocation::per_unit_dirs`].
    pub fn links_deferred(&self) -> bool {
        let dirs = self.dep_dirs.iter().map(Path::new).chain(self.externs.iter().filter_map(|e| Path::new(e.path?).parent()));
        let mut seen = HashSet::new();
        for dir in dirs.filter(|d| seen.insert(*d)) {
            let Ok(rd) = fs::read_dir(dir) else { continue };
            for e in rd.flatten() {
                if Path::new(&e.file_name()).extension().is_some_and(|x| x == "rlib") && forge::deferred_symbol(&e.path(), None).is_some() {
                    return true;
                }
            }
        }
        false
    }

    /// LLVM links this unit: must the libraries of the build keep their
    /// native code? `marked`: the plugin gave up on this unit (the other
    /// units LLVM links are host code).
    fn llvm_link_needs_whole_libraries(&self, marked: bool) -> bool {
        if !self.is_link() || !self.deferred_side() {
            return false;
        }
        if self.per_unit_dirs() { self.links_deferred() } else { marked }
    }

    /// A library Forge compiles without native code (see
    /// [`Invocation::deferred_side`]): a plain rlib, not a test.
    pub fn deferred_library(&self, uses_forge: bool) -> bool {
        self.plain_library(uses_forge) && self.deferred_side()
    }

    fn plain_library(&self, uses_forge: bool) -> bool {
        uses_forge
            && !self.is_test
            && !self.crate_types.is_empty()
            && self.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib"))
    }

    /// Target code goes through Forge; proc-macros (dylibs loaded by rustc)
    /// stay on LLVM, and so does the host code of a `panic = "abort"`
    /// build (build scripts, proc-macro dependencies). With
    /// `FORGE_HOST_MACROS`, [`Invocation::host_code`] goes through Forge.
    pub fn uses_forge(&self, ctx: &Ctx) -> bool {
        let target_code = (!ctx.cross || self.target.is_some())
            && (self.panic_abort || ctx.unwind)
            && !self.crate_types.contains(&"proc-macro");
        ctx.backend.is_some()
            // rustc lets a later `-Zcodegen-backend` replace an earlier one.
            // Respect the unit's existing choice instead of overriding it.
            && !self.has_explicit_codegen_backend()
            && self.panic_allows_forge(ctx)
            && (target_code || (ctx.host_macros && self.host_code(ctx)))
            // With `-Zbuild-std`: its build script enables the `f16` and
            // `f128` routines from the cfgs of rustc's default backend;
            // wasm32 does not have either type yet.
            && !(self.crate_name == "compiler_builtins" && self.target.is_some_and(|t| t.starts_with("wasm32")))
            // `proc_macro`, which `-Zbuild-std=std` always builds for the
            // target too: `Literal::f16_suffixed` takes an `f16`, which
            // Forge only has on AArch64. Nothing links it into the
            // program (proc-macros load the host's), so LLVM's is as good.
            && !(self.crate_name == "proc_macro" && self.target.is_some_and(|t| !t.starts_with("aarch64") && !t.starts_with("arm64")))
            && self.target.is_none_or(supported_target)
            && self.emit.contains(&"link")
    }

    /// The host code `FORGE_HOST_MACROS` is about: a proc-macro, or a
    /// library of the host side of the build. Cargo compiles both for the
    /// machine that builds, without `--target`, and never with
    /// `-C panic=abort`; the libraries of an unwinding build for this
    /// machine are shared with the target side, and Forge's already. Not
    /// build scripts (executables: they stay on LLVM, and link the host
    /// libraries whoever compiled them), not the test harness of a
    /// proc-macro crate, not a host `dylib`.
    pub fn host_code(&self, ctx: &Ctx) -> bool {
        let proc_macro = self.crate_types.contains(&"proc-macro");
        let library = !self.crate_types.is_empty() && self.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib"));
        let host_side = ctx.cross || !(self.panic_abort || ctx.unwind);
        self.target.is_none() && !self.is_test && (proc_macro || (library && host_side))
    }

    /// Can this unit load a proc-macro that looks for the package's
    /// directory when it runs (`std::env::var("CARGO_MANIFEST_DIR")`: the
    /// name is in its dylib)? It can then read files rustc knows nothing
    /// about, which may be different in another checkout.
    fn loads_manifest_reader(&self) -> bool {
        let dylib = |p: &Path| p.extension().is_some_and(|x| x == "dylib" || x == "so" || x == "dll");
        let mut files: Vec<PathBuf> = self.externs.iter().filter_map(|e| e.path.map(PathBuf::from)).filter(|p| dylib(p)).collect();
        for dir in &self.dep_dirs {
            if let Ok(rd) = fs::read_dir(dir) {
                files.extend(rd.flatten().map(|e| e.path()).filter(|p| dylib(p)));
            }
        }
        files.sort_unstable();
        files.dedup();
        files.iter().any(|p| dylib_reads_manifest(p))
    }

    /// Can a downstream crate pass this unit's outputs via `--extern`?
    /// Binaries, test harnesses, and build scripts cannot be `--extern`ed.
    fn can_be_extern(&self) -> bool {
        !self.is_test && self.crate_types.iter().any(|t| matches!(*t, "lib" | "rlib" | "proc-macro" | "dylib"))
    }

    fn output_stem(&self) -> String {
        format!("{}{}", self.crate_name, self.extra_filename)
    }
}

/// What the workspace root is called in keys and in rustc's outputs.
const WORKSPACE: &str = "/forge-workspace";

/// The root of the workspace a shareable unit belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Workspace {
    /// Its path without symbolic links, as rustc sees it in the working
    /// directory.
    pub real: String,
    /// As cargo spells it (`/var/...` for `/private/var/...` on macOS).
    pub spelled: String,
    /// `CARGO_MANIFEST_DIR` of the unit.
    pub manifest_dir: String,
}

impl Workspace {
    /// The workspace of the unit, if it can be shared between checkouts:
    /// the package and the working directory are below the root, and
    /// nobody else decides how paths are written.
    fn of(ctx: &Ctx, inv: &Invocation, cwd: &Path, manifest_dir: Option<&str>) -> Option<Workspace> {
        let root = ctx.workspace_root.as_deref()?;
        if inv.uncacheable.is_some() || root.parent().is_none() {
            return None;
        }
        // The user's (or cargo's) own mapping decides; a coverage report
        // looks for the sources where the binary says they are.
        let decided = |(flag, value): &(&str, &str)| {
            let key = value.split_once('=').map_or(*value, |(k, _)| k);
            match *flag {
                "--remap-path-prefix" | "--remap-path-scope" => true,
                "-C" | "--codegen" => same_flag_name(key, "instrument-coverage"),
                "-Z" => same_flag_name(key, "remap-cwd-prefix"),
                _ => false,
            }
        };
        if inv.hashed.iter().any(decided) {
            return None;
        }
        let manifest = Path::new(manifest_dir?);
        if !manifest.is_absolute() || !manifest.canonicalize().ok()?.starts_with(root) || !cwd.canonicalize().ok()?.starts_with(root) {
            return None;
        }
        let spelled = if manifest.starts_with(root) { root } else { manifest.ancestors().find(|a| a.canonicalize().is_ok_and(|c| c == root))? };
        let workspace = Workspace { real: root.to_str()?.to_owned(), spelled: spelled.to_str()?.to_owned(), manifest_dir: manifest_dir?.to_owned() };
        (template_safe_path(&workspace.real) && template_safe_path(&workspace.spelled)).then_some(workspace)
    }

    /// The spellings of the root, the ones that can hold another first.
    fn spellings(&self) -> impl Iterator<Item = (&str, &'static str)> {
        let spelled = (self.spelled != self.real).then_some((self.spelled.as_str(), "$FORGE{WORKSPACE}"));
        let real = (self.real.as_str(), if spelled.is_some() { "$FORGE{WORKSPACE_REAL}" } else { "$FORGE{WORKSPACE}" });
        let (first, second) = match spelled {
            Some(s) if s.0.len() > real.0.len() => (s, Some(real)),
            _ => (real, spelled),
        };
        std::iter::once(first).chain(second)
    }

    /// `path` below the root, relative to it (empty, or with its leading
    /// separator).
    fn relative<'a>(&self, path: &'a str) -> Option<&'a str> {
        self.spellings().find_map(|(root, _)| path.strip_prefix(root).filter(|rest| rest.is_empty() || rest.starts_with(std::path::is_separator)))
    }

    /// Does this output or text still hold the path of the checkout?
    fn leaks_into(&self, data: &[u8]) -> bool {
        self.spellings().any(|(root, _)| {
            contains(data, root.as_bytes()) || (cfg!(windows) && root.contains('\\') && contains(data, root.replace('\\', r"\\").as_bytes()))
        })
    }

    fn remap_args(&self) -> impl Iterator<Item = String> {
        self.spellings().map(|(root, _)| format!("--remap-path-prefix={root}={WORKSPACE}"))
    }
}

/// The paths that differ from one project to the next, and their
/// placeholders.
pub struct Paths {
    pub target_dir: String,
    pub out_dir: String,
    /// The build script's `OUT_DIR`, and what it is remapped to in outputs.
    pub build_out: Option<(String, String)>,
    /// Set for a unit that can be shared between checkouts.
    pub workspace: Option<Workspace>,
}

impl Paths {
    /// What rustc writes for a directory that is remapped for a unit of the
    /// workspace, and the directory. (The outputs of other packages are not
    /// in cargo's fingerprints, and their diagnostics are not shown.)
    fn remapped(&self) -> impl Iterator<Item = (&str, &str)> {
        let out = self.build_out.as_ref().map(|(real, remapped)| (remapped.as_str(), real.as_str()));
        let ws = self.workspace.as_ref().map(|ws| (WORKSPACE, ws.spelled.as_str()));
        out.into_iter().chain(ws)
    }

    /// rustc's text with the real paths again: a message about a file only
    /// helps if the file is there, and cargo looks for the sources that
    /// dep-info lists.
    fn unmap<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let json = text.trim_start().starts_with('{');
        self.remapped().fold(Cow::Borrowed(text), |text, (from, to)| {
            let to = if json && to.contains('\\') { Cow::Owned(to.replace('\\', r"\\")) } else { Cow::Borrowed(to) };
            replace_path_in(text, from, &to, Text::Message)
        })
    }

    fn unmap_depinfo(&self, text: &str) -> String {
        let dirs: Vec<_> = self.remapped().map(|(from, to)| (from, to.replace(' ', r"\ "))).collect();
        text.split_inclusive('\n').map(|line| {
            let dirs = if line.starts_with('#') { &[][..] } else { &dirs };
            dirs.iter().fold(Cow::Borrowed(line), |line, (from, to)| replace_path_in(line, from, to, Text::Inputs))
        }).collect()
    }

    /// A path of the workspace as it goes into the key.
    fn norm_workspace<'a>(&self, path: &'a str) -> Cow<'a, str> {
        match (self.norm(path), &self.workspace) {
            (Cow::Borrowed(path), Some(ws)) => match ws.relative(path) {
                Some(rest) => Cow::Owned(format!("{WORKSPACE}{rest}")),
                None => Cow::Borrowed(path),
            },
            (other, _) => other,
        }
    }

    fn norm<'a>(&self, s: &'a str) -> Cow<'a, str> {
        replace_if_present(s, &self.target_dir, "$TARGET")
    }

    fn norm_input<'a>(&self, path: &'a str) -> Cow<'a, str> {
        if let Some((real, remapped)) = &self.build_out {
            for prefix in [real, remapped] {
                if let Some(rest) = path.strip_prefix(prefix.as_str()) {
                    return Cow::Owned(format!("$OUT_DIR{rest}"));
                }
            }
        }
        match (self.norm(path), &self.workspace) {
            (Cow::Borrowed(path), Some(ws)) => match ws.relative(path) {
                Some(rest) => Cow::Owned(format!("$WORKSPACE{rest}")),
                None => Cow::Borrowed(path),
            },
            (other, _) => other,
        }
    }

    fn resolve_input<'a>(&self, stored: &'a str) -> Option<Cow<'a, Path>> {
        if let Some(rest) = stored.strip_prefix("$OUT_DIR") {
            return Some(Cow::Owned(PathBuf::from(format!("{}{rest}", self.build_out.as_ref()?.0))));
        }
        if let Some(rest) = stored.strip_prefix("$WORKSPACE") {
            return Some(Cow::Owned(PathBuf::from(format!("{}{rest}", self.workspace.as_ref()?.spelled))));
        }
        Some(match replace_if_present(stored, "$TARGET", &self.target_dir) {
            Cow::Borrowed(path) => Cow::Borrowed(Path::new(path)),
            Cow::Owned(path) => Cow::Owned(PathBuf::from(path)),
        })
    }

    /// Text with this project's paths replaced by placeholders, or `None`
    /// if the text cannot be made relocatable.
    fn to_template<'a>(&self, text: &'a str) -> Option<Cow<'a, str>> {
        if text.contains("$FORGE{") {
            return None;
        }
        Some(self.template_paths(text, false, Text::Message))
    }

    /// `None` if a placeholder has no value here.
    fn expand_template<'a>(&self, text: &'a str) -> Option<Cow<'a, str>> {
        Some(self.template_paths(text, true, Text::Message)).filter(|text| !text.contains("$FORGE{"))
    }

    /// rustc writes raw output paths and space-escaped input paths. Make the
    /// same distinction when restoring old manifests into a path with spaces.
    /// `None` if the text cannot be relocated, or names a place that does
    /// not exist here.
    fn depinfo_paths<'a>(&self, text: &'a str, expand: bool) -> Option<Cow<'a, str>> {
        if !expand && text.contains("$FORGE{") {
            return None;
        }
        let whole = |text: &str| !expand || !text.contains("$FORGE{");
        if !self.out_dir.contains(' ') && !self.build_out.as_ref().is_some_and(|b| b.0.contains(' ')) && self.workspace.is_none() {
            return Some(self.template_paths(text, expand, Text::Message)).filter(|text| whole(text));
        }
        let mut result = String::with_capacity(text.len());
        for line in text.split_inclusive('\n') {
            if line.starts_with('#') {
                result.push_str(&self.template_paths(line, expand, Text::Message));
            } else if let Some((output, inputs)) = line.split_once(": ") {
                // A literal ": " in an output name is ambiguous. Compiling
                // this unit normally is preferable to replaying a wrong rule.
                if inputs.contains(": ") {
                    return None;
                }
                result.push_str(&self.template_paths(output, expand, Text::Output));
                result.push_str(": ");
                result.push_str(&self.template_paths(inputs, expand, Text::Inputs));
            } else if line.trim_end_matches(['\r', '\n']).ends_with(':') {
                result.push_str(&self.template_paths(line, expand, Text::Inputs));
            } else {
                result.push_str(line);
            }
        }
        Some(Cow::Owned(result)).filter(|text| whole(text))
    }

    fn template_paths<'a>(&self, text: &'a str, expand: bool, kind: Text) -> Cow<'a, str> {
        let make_input = kind == Text::Inputs;
        let mut result = Cow::Borrowed(text);
        // Replace narrower directories before the target root. Windows paths
        // appear literally in dep-info and escaped in rustc's JSON messages.
        let mut path = |real: &str, [raw, json, slash]: [&str; 3]| {
            let mut replace = |spelling: &str, marker: &str| {
                let spelling = if make_input { replace_if_present(spelling, " ", r"\ ") } else { Cow::Borrowed(spelling) };
                let (from, to) = if expand { (marker, spelling.as_ref()) } else { (spelling.as_ref(), marker) };
                if let Cow::Owned(replaced) = replace_if_present(&result, from, to) {
                    result = Cow::Owned(replaced);
                }
            };
            if cfg!(windows) && real.contains('\\') {
                replace(&real.replace('\\', r"\\"), json);
                replace(&real.replace('\\', "/"), slash);
            }
            replace(real, raw);
        };
        path(&self.out_dir, ["$FORGE{OUT}", "$FORGE{OUT_JSON}", "$FORGE{OUT_SLASH}"]);
        if let Some((real, _)) = &self.build_out {
            path(real, ["$FORGE{BUILD_OUT}", "$FORGE{BUILD_OUT_JSON}", "$FORGE{BUILD_OUT_SLASH}"]);
        }
        path(&self.target_dir, ["$FORGE{TARGET}", "$FORGE{TARGET_JSON}", "$FORGE{TARGET_SLASH}"]);
        // Last: the target directory is usually below the workspace.
        if let Some(ws) = &self.workspace {
            let escape = |root| if make_input { replace_if_present(root, " ", r"\ ") } else { Cow::Borrowed(root) };
            let json_marker = |marker| if marker == "$FORGE{WORKSPACE}" { "$FORGE{WORKSPACE_JSON}" } else { "$FORGE{WORKSPACE_REAL_JSON}" };
            if expand {
                // The checkout that stored the text may have had two
                // spellings of the root where this one has one.
                for (root, marker) in [(&ws.spelled, "$FORGE{WORKSPACE}"), (&ws.real, "$FORGE{WORKSPACE_REAL}")] {
                    if cfg!(windows)
                        && root.contains('\\')
                        && let Cow::Owned(replaced) = replace_if_present(&result, json_marker(marker), &root.replace('\\', r"\\"))
                    {
                        result = Cow::Owned(replaced);
                    }
                    if let Cow::Owned(replaced) = replace_if_present(&result, marker, &escape(root)) {
                        result = Cow::Owned(replaced);
                    }
                }
            } else {
                for (root, marker) in ws.spellings() {
                    if cfg!(windows) && kind == Text::Message && root.contains('\\') {
                        result = replace_path_in(result, &root.replace('\\', r"\\"), json_marker(marker), kind);
                    }
                    result = replace_path_in(result, &escape(root), marker, kind);
                }
            }
        }
        result
    }
}

/// Where a path is written: what can be next to it depends on that.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Text {
    /// rustc's messages (JSON), and the comments of dep-info.
    Message,
    /// The output of a dep-info rule, as it is.
    Output,
    /// Dep-info's inputs: separated by spaces, their own spaces escaped.
    Inputs,
}

impl Text {
    /// Can a path start after `before`?
    fn starts_after(self, before: &str) -> bool {
        let Some(last) = before.chars().next_back() else { return true };
        match self {
            Text::Output => false,
            Text::Inputs => last.is_whitespace() && !before.ends_with(r"\ "),
            Text::Message => {
                let backslashes = |s: &str| s.len() - s.trim_end_matches('\\').len();
                // `\n`, and the end of a color (`\u001b[0m`).
                let escape = || {
                    let (line, color) = (before.trim_end_matches(['n', 'r', 't']), before.strip_suffix('m'));
                    (before.len() - line.len() == 1 && backslashes(line) % 2 == 1)
                        || color.is_some_and(|c| c.trim_end_matches(|c: char| c.is_ascii_digit() || c == ';').ends_with(r"\u001b["))
                };
                last.is_whitespace() || "\"'`([{<=:,;|>".contains(last) || escape()
            }
        }
    }

    /// Is a path complete, or at the end of a component, before `after`?
    fn ends_before(self, after: &str) -> bool {
        let Some(first) = after.chars().next() else { return true };
        if std::path::is_separator(first) && !(first == '\\' && self == Text::Inputs && after.starts_with(r"\ ")) {
            return true;
        }
        match self {
            Text::Output => false,
            Text::Inputs => first.is_whitespace() || (first == ':' && after[1..].chars().next().is_none_or(char::is_whitespace)),
            Text::Message => {
                matches!(first, '\n' | '\r' | '"' | '\'' | '`') || ["\\\"", r"\n", r"\r", r"\t", r"\u001b"].iter().any(|e| after.starts_with(e))
            }
        }
    }
}

/// [`replace_if_present`] for whole paths: not `/a/proj` in `/a/proj-2`,
/// `/a/proj~2` or `/b/a/proj`.
fn replace_path<'a>(text: &'a str, from: &str, to: &str, kind: Text) -> Cow<'a, str> {
    let mut out = String::new();
    let mut done = 0;
    for (at, _) in text.match_indices(from) {
        let end = at + from.len();
        if kind.starts_after(&text[..at]) && kind.ends_before(&text[end..]) {
            out.push_str(&text[done..at]);
            out.push_str(to);
            done = end;
        }
    }
    if done == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[done..]);
    Cow::Owned(out)
}

fn replace_path_in<'a>(text: Cow<'a, str>, from: &str, to: &str, kind: Text) -> Cow<'a, str> {
    match replace_path(&text, from, to, kind) {
        Cow::Owned(replaced) => Cow::Owned(replaced),
        Cow::Borrowed(_) => text,
    }
}

fn replace_if_present<'a>(text: &'a str, from: &str, to: &str) -> Cow<'a, str> {
    if text.contains(from) { Cow::Owned(text.replace(from, to)) } else { Cow::Borrowed(text) }
}

/// Cargo marks the root of a target directory with `CACHEDIR.TAG`.
pub(crate) fn find_target_dir(out_dir: &Path) -> Option<PathBuf> {
    if let Some(tagged) = out_dir.ancestors().skip(1).take(8).find(|d| d.join("CACHEDIR.TAG").is_file()) {
        return Some(tagged.to_owned());
    }
    // Cargo only tags directories it creates. A target selected by an
    // argument or config file need not appear in the wrapper's environment.
    let cwd = std::env::current_dir().ok()?;
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR")?);
    untagged_target(out_dir, &cwd, &manifest)
}

fn untagged_target(out: &Path, cwd: &Path, manifest: &Path) -> Option<PathBuf> {
    if !out.is_absolute() {
        return None;
    }
    // Both Cargo layouts put rustc outputs in profile/deps or under
    // profile/build. Identify the profile with Cargo's own bookkeeping.
    let profile = out.ancestors().take(6).find_map(|dir| {
        let name = dir.file_name()?;
        if name != "build" && name != "deps" {
            return None;
        }
        let profile = dir.parent()?;
        (profile.join(".cargo-lock").is_file()
            && (profile.join(".cargo-build-lock").is_file() || profile.join(".fingerprint").is_dir()))
            .then_some(profile)
    })?;
    let root = profile.parent()?;
    let canonical = root.canonicalize().ok()?;
    if canonical.parent().is_none()
        || cwd.canonicalize().ok()?.starts_with(&canonical)
        || manifest.canonicalize().ok()?.starts_with(&canonical)
    {
        return None;
    }
    // Rustc's arguments and dep-info use Cargo's original path spelling.
    Some(root.to_owned())
}

/// Is `s` safe to substitute textually in dep-info (which escapes spaces)
/// and JSON (which escapes quotes and backslashes)?
fn template_safe_path(s: &str) -> bool {
    !s.is_empty() && !s.contains(": ") && !s.chars().any(|c| (c.is_whitespace() && c != ' ') || c.is_control() || matches!(c, '"' | '$' | '#') || (c == '\\' && !cfg!(windows)))
}

/// Inputs to Apple's object writer and linker. Cargo can set them via [env]
/// after the Forge front-end starts.
pub(super) const APPLE_TOOL_ENV: &[&str] = &[
    "SDKROOT", "DEVELOPER_DIR", "MACOSX_DEPLOYMENT_TARGET", "IPHONEOS_DEPLOYMENT_TARGET",
    "TVOS_DEPLOYMENT_TARGET", "WATCHOS_DEPLOYMENT_TARGET", "XROS_DEPLOYMENT_TARGET",
];

/// Settings the front-end has already acted on before cargo runs the
/// wrapper. The plugin does not know them, and they are not in the key.
const FRONT_END_ONLY_ENV: &[&str] = &["FORGE_RELOCATE_WORKSPACE", "FORGE_HOST_MACROS"];

/// The environment variables that go into the key: what cargo sets for the
/// crate, what the linker reads, and the Forge plugin's knobs.
pub(super) fn tracks_env(name: &str) -> bool {
    const EXACT: &[&str] = &[
        "CARGO_CRATE_NAME", "CARGO_BIN_NAME", "CARGO_MANIFEST_DIR", "CARGO_MANIFEST_PATH", "CARGO_MANIFEST_LINKS",
        "CARGO_PRIMARY_PACKAGE", "OUT_DIR", "RUSTC_BOOTSTRAP", "SOURCE_DATE_EPOCH", "ZERO_AR_DATE",
    ];
    const PREFIX: &[&str] = &["CARGO_PKG_", "CARGO_CFG_", "CARGO_FEATURE_", "CARGO_BIN_EXE_", "FORGE_"];
    // The front-end's own settings (FORGE_THREADS reaches the key as the
    // flag it becomes), and how many threads the plugin uses (what it
    // compiles does not depend on it).
    const NOT: &[&str] =
        &["FORGE_STORE", "FORGE_STORE_NO_CLONE", "FORGE_HOME", "FORGE_BACKEND", "FORGE_CARGO", "FORGE_RUSTC", "FORGE_THREADS", "FORGE_VERBOSE", "FORGE_KEY_TRACE", "FORGE_NO_PROBE_CACHE", "FORGE_NATIVE_CACHE", "FORGE_HOST_MACROS",
          "FORGE_POWER", "FORGE_JOBS", "FORGE_SCHEDULER", "FORGE_CODEGEN_THREADS", "FORGE_RELOCATE_WORKSPACE",
          "FORGE_STORE_VERIFY", "FORGE_ALLOW_UNTRUSTED_BACKEND", "FORGE_OFFLINE",
          // Where `forge timings` collects events: what is built does not depend on it.
          crate::timings::ENV];
    (EXACT.contains(&name) || APPLE_TOOL_ENV.contains(&name) || PREFIX.iter().any(|p| name.starts_with(p))) && !NOT.contains(&name)
}

fn file_sha(path: &Path) -> Option<String> {
    fs::read(path).ok().map(|d| sha256::hex_of(&d))
}

/// One entry below a hashed directory: a link's spelling, or a file.
enum TreeEntry {
    File(PathBuf, fs::Metadata),
    Link(String),
}

/// Every file and link below `dir`, in the order they are hashed. `None` for
/// a tree that cannot be identified (a cycle, a socket, an unreadable entry).
fn tree_entries(dir: &Path) -> Option<Vec<(String, TreeEntry)>> {
    fn walk(dir: PathBuf, rel: &str, parents: &mut Vec<PathBuf>, out: &mut Vec<(String, TreeEntry)>) -> Option<()> {
        if parents.contains(&dir) {
            return None;
        }
        let entries = fs::read_dir(&dir).ok()?;
        parents.push(dir);
        for entry in entries {
            let e = entry.ok()?;
            let name = format!("{rel}/{}", e.file_name().to_str()?);
            let mut path = e.path();
            let mut md = e.metadata().ok()?;
            if md.is_symlink() {
                let target = fs::read_link(&path).ok()?;
                out.push((name.clone(), TreeEntry::Link(format!("link:{target:?}"))));
                // The linker reads through the link. Its spelling alone
                // cannot identify a generated archive or library directory.
                path = match fs::canonicalize(path) {
                    Ok(p) => p,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(_) => return None,
                };
                md = fs::metadata(&path).ok()?;
            }
            if md.is_dir() {
                walk(path, &name, parents, out)?;
            } else if md.is_file() {
                out.push((name, TreeEntry::File(path, md)));
            } else {
                return None;
            }
        }
        parents.pop();
        Some(())
    }
    let mut entries = Vec::new();
    walk(dir.to_owned(), "", &mut Vec::new(), &mut entries)?;
    // A link and the file behind it share a name.
    entries.sort_by(|a, b| (&a.0, matches!(a.1, TreeEntry::Link(_))).cmp(&(&b.0, matches!(b.1, TreeEntry::Link(_)))));
    Some(entries)
}

/// Hash of the names and contents of every file below `dir`.
#[cfg(all(test, unix))]
fn tree_hash(dir: &Path) -> Option<String> {
    memoized_tree_hash(dir, None)
}

#[cfg(all(test, unix))]
fn memoized_tree_hash(dir: &Path, memo: Option<&Path>) -> Option<String> {
    memoized_tree_state(dir, memo).and_then(|(d, ok)| ok.then_some(d))
}

/// Hash a directory tree, reading its contents once per build: every crate above a
/// `-sys` crate gets its `-L native=` directory. `memo` is the build's
/// directory of answers. An answer is named after the directory and the
/// identity, size and times of everything below it, so a change of any file
/// asks for another one. Only where files have an identity and a change
/// time: a size and a modification time alone do not tell a file from another.
fn memoized_tree_state(dir: &Path, memo: Option<&Path>) -> Option<(String, bool)> {
    let dir = fs::canonicalize(dir).ok()?;
    let started = SystemTime::now();
    let entries = tree_entries(&dir)?;
    let memo = memo.filter(|_| cfg!(unix)).map(|memo| memo.join(format!("tree-{}", tree_stamp(&dir, &entries))));
    if let Some(text) = memo.as_ref().and_then(|file| fs::read_to_string(file).ok())
        && text.len() == 64
    {
        return Some((text, true));
    }
    let mut h = Sha256::new();
    let mut complete = true;
    for (name, entry) in &entries {
        h.field(name);
        match entry {
            TreeEntry::File(path, _) => {
                let bytes = fs::read(path).ok()?;
                if is_linker_script_or_thin_archive(path, name, &bytes) {
                    complete = false;
                }
                h.field(sha256::hex_of(&bytes));
            }
            TreeEntry::Link(target) => h.field(target),
        }
    }
    let digest = h.hex();
    // A file written while it was read, or so recently that another write
    // could leave the same times, has no answer to remember yet.
    let settled = entries.iter().all(|(_, e)| !matches!(e, TreeEntry::File(_, md) if !store::settled(md, started)));
    if let Some(file) = memo
        && complete
        && settled
        && tree_entries(&dir).is_some_and(|now| file.ends_with(format!("tree-{}", tree_stamp(&dir, &now))))
    {
        let _ = write_artifact_record(&file, &digest);
    }
    Some((digest, complete))
}

fn is_linker_script_or_thin_archive(path: &Path, name: &str, bytes: &[u8]) -> bool {
    if bytes.starts_with(b"!<thin>\n") {
        return true;
    }
    let script_name = |p: &Path| {
        p.extension().and_then(|e| e.to_str()).is_some_and(|ext| matches!(ext, "a" | "so" | "ld" | "lds" | "x"))
            || p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(".so."))
    };
    if !(script_name(path) || script_name(Path::new(name))) {
        return false;
    }
    if bytes.starts_with(b"!<arch>\n") || bytes.starts_with(b"\x7fELF") {
        return false;
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    if text.contains("/* GNU ld script") {
        return true;
    }
    ["GROUP", "INPUT", "INCLUDE"].iter().any(|kw| {
        text.match_indices(kw).any(|(idx, _)| {
            text[..idx].chars().next_back().is_none_or(|c| c.is_whitespace() || c == ';')
                && text[idx + kw.len()..].chars().next().is_some_and(|c| c.is_whitespace() || c == '(')
        })
    })
}

fn tree_stamp(dir: &Path, entries: &[(String, TreeEntry)]) -> String {
    let mut h = Sha256::new();
    h.field("forge-tree-v1");
    h.field(dir.as_os_str().as_encoded_bytes());
    for (name, entry) in entries {
        h.field(name);
        match entry {
            TreeEntry::File(path, md) => {
                h.field(path.as_os_str().as_encoded_bytes());
                h.field(stamp(md));
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    // Unlike the modification time, a program cannot set
                    // the change time.
                    for n in [md.dev(), md.ino(), md.ctime() as u64, md.ctime_nsec() as u64] {
                        h.field(n.to_le_bytes());
                    }
                }
            }
            TreeEntry::Link(target) => h.field(target),
        }
    }
    h.hex()
}

/// What the processes of one build remember for each other, next to the
/// session log. The front-end removes it when the build is over.
pub fn memo_dir(session: &Path) -> PathBuf {
    session.with_extension("memo")
}

/// A flat external archive directory can be keyed exactly. Other search
/// paths can contain linker scripts, thin archives with external members,
/// or an entire SDK. Let rustc resolve those on each build.
fn external_archive_dir(dir: &Path) -> Option<String> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let path = entry.path();
        if !path.is_file() { return None; }
        let bytes = fs::read(&path).ok()?;
        if !bytes.starts_with(b"!<arch>\n") { return None; }
        entries.push((entry.file_name(), sha256::hex_of(&bytes)));
    }
    entries.sort_unstable();
    let mut h = Sha256::new();
    for (name, digest) in entries {
        h.field(name.as_encoded_bytes());
        h.field(digest);
    }
    Some(h.hex())
}

fn build_script_directives(text: &str) -> String {
    let mut directives = String::new();
    for line in text.lines() {
        let Some(directive) = line.trim_ascii_start().strip_prefix("cargo:") else { continue };
        let instruction = directive.strip_prefix(':').unwrap_or(directive);
        // Cargo has already run the script when the wrapper sees this unit.
        // Watches select the next script run. Only its results affect rustc.
        if instruction.starts_with("rerun-if-changed=") || instruction.starts_with("rerun-if-env-changed=") {
            continue;
        }
        // Linker arguments and other directives can depend on their order.
        directives.push_str(line);
        directives.push('\n');
    }
    directives
}

/// Existing files named in a flag's value (`link-arg=-Wl,-T,script.ld`,
/// `profile-use=/x/merged.profdata`, ...).
fn mentioned_files<'a>(value: &'a str, cwd: &'a Path) -> impl Iterator<Item = PathBuf> + 'a {
    value
        .split([',', '='])
        .flat_map(|piece| piece.split_whitespace().chain(piece.contains(char::is_whitespace).then_some(piece)))
        .flat_map(|piece| [Some(piece), piece.strip_prefix("-T"), piece.strip_prefix("-L")])
        .flatten()
        .filter(|piece| piece.contains(['/', '.']) && !piece.starts_with('-'))
        .map(move |p| cwd.join(p))
        .filter(|p| p.is_file())
}

fn msvc_definition_file(arg: &str) -> Option<&str> {
    fn unquote(arg: &str) -> &str {
        arg.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(arg)
    }

    let arg = unquote(arg);
    let prefix = arg.get(..5)?;
    (prefix.eq_ignore_ascii_case("/def:") || prefix.eq_ignore_ascii_case("-def:"))
        .then(|| unquote(&arg[5..]))
}

fn id_file(artifact: &Path) -> PathBuf {
    let name = artifact.file_name().unwrap_or_default();
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

fn manifest_reader_file(artifact: &Path) -> PathBuf {
    let mut name = artifact.file_name().unwrap_or_default().to_os_string();
    name.push(".manifest-reader");
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

/// Checks whether a proc-macro dylib mentions `CARGO_MANIFEST_`, caching the
/// boolean result alongside `.forge-ids` keyed on the dylib's Unix identity stamp
/// so workspace crate edits do not re-read tens of megabytes of proc-macro dylibs.
fn dylib_reads_manifest(path: &Path) -> bool {
    let started = SystemTime::now();
    let cache = manifest_reader_file(path);
    if let Ok(md) = fs::metadata(path)
        && store::settled(&md, started)
        && let Some(cur_stamp) = extern_stamp(&md)
        && let Ok(text) = fs::read_to_string(&cache)
        && let Some(rest) = text.trim_end().strip_prefix("1\t")
        && let Some((flag, recorded_stamp)) = rest.split_once('\t')
        && recorded_stamp == cur_stamp
    {
        match flag {
            "0" => return false,
            "1" => return true,
            _ => {}
        }
    }
    let Ok((data, stamp)) = read_with_stamp(path) else {
        return true;
    };
    let reads = contains(&data, b"CARGO_MANIFEST_");
    if let Some(st) = stamp {
        let _ = write_artifact_record(&cache, &format!("1\t{}\t{st}\n", reads as u8));
    }
    reads
}

fn stamp(md: &fs::Metadata) -> String {
    let mtime = md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{}\t{mtime}", md.len())
}

/// Publish a small per-artifact record. Its final name can occupy the
/// entire filesystem component, so stage it under an independent name.
pub(crate) fn write_artifact_record(path: &Path, text: &str) -> io::Result<()> {
    let (tmp, mut file) = loop {
        let tmp = store::temp_sibling(path);
        if tmp == path { continue; }
        match store::with_parent(&tmp, || fs::File::create_new(&tmp)) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = file.write_all(text.as_bytes());
    drop(file);
    let result = result.and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

/// Stable per-file identity stamp on Unix (including ctime, which user-space
/// cannot reset when preserving mtime). Used only when [`store::settled`] holds.
pub(crate) fn extern_stamp(md: &fs::Metadata) -> Option<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(format!(
            "{}:{}:{}:{}:{}:{}:{}",
            md.dev(),
            md.ino(),
            md.len(),
            md.mtime(),
            md.mtime_nsec(),
            md.ctime(),
            md.ctime_nsec(),
        ))
    }
    #[cfg(not(unix))]
    {
        let _ = md;
        None
    }
}

/// Reads `path` and returns its bytes together with a verified stamp taken
/// from the same open file descriptor when the path still points to it.
pub(crate) fn read_with_stamp(path: &Path) -> io::Result<(Vec<u8>, Option<String>)> {
    let mut file = fs::File::open(path)?;
    let md = file.metadata()?;
    let mut data = Vec::with_capacity(md.len() as usize);
    file.read_to_end(&mut data)?;
    let stamp = extern_stamp(&md).filter(|st| {
        data.len() as u64 == md.len()
            && fs::metadata(path).ok().and_then(|now| extern_stamp(&now)).as_deref() == Some(st.as_str())
    });
    Ok((data, stamp))
}

/// Records the identity of a test output file next to it.
#[cfg(test)]
fn write_id(artifact: &Path, k1: &str, sha: &str, complete: bool) {
    let stamp = fs::metadata(artifact).ok().and_then(|md| extern_stamp(&md));
    write_id_with_stamp(artifact, k1, sha, complete, stamp.as_deref());
}

fn write_id_with_stamp(artifact: &Path, k1: &str, sha: &str, complete: bool, stamp: Option<&str>) {
    // The plugin reads the Forge IR directly. Cargo never passes it as
    // --extern, so no downstream wrapper will consult an id for it.
    if artifact.extension().is_some_and(|ext| ext == "forge-lto") {
        return;
    }
    let record = match stamp {
        Some(st) => format!("3\t{sha}\t{k1}\t{}\t{st}\n", complete as u8),
        None => format!("2\t{sha}\t{k1}\t{}\n", complete as u8),
    };
    let _ = write_artifact_record(&id_file(artifact), &record);
}

/// The identity of a file passed as `--extern`, and whether it covers the
/// object code of everything below it.
fn extern_id(artifact: &Path) -> (String, bool) {
    let started = SystemTime::now();
    let Ok(md) = fs::metadata(artifact) else { return ("missing".into(), false) };
    let id_text = fs::read_to_string(id_file(artifact)).ok();
    if let Some(text) = id_text.as_deref()
        && let Some(rest) = text.trim_end().strip_prefix("3\t")
    {
        let mut parts = rest.split('\t');
        if let (Some(recorded), Some(k1), Some(complete), Some(recorded_stamp), None) =
            (parts.next(), parts.next(), parts.next(), parts.next(), parts.next())
            && store::settled(&md, started)
            && extern_stamp(&md).as_deref() == Some(recorded_stamp)
        {
            return (unit_id(k1, recorded), complete == "1");
        }
    }
    let Some(sha) = file_sha(artifact) else { return ("missing".into(), false) };
    if let Some(text) = id_text.as_deref()
        && let Some(rest) = text.trim_end().strip_prefix("3\t").or_else(|| text.trim_end().strip_prefix("2\t"))
    {
        let mut parts = rest.split('\t');
        if let (Some(recorded), Some(k1), Some(complete)) = (parts.next(), parts.next(), parts.next())
            && recorded == sha
        {
            return (unit_id(k1, &sha), complete == "1");
        }
    }
    (format!("raw:{sha}"), false)
}

fn unit_id(k1: &str, content_sha: &str) -> String {
    let mut h = Sha256::new();
    h.field("forge-id");
    h.field(k1);
    h.field(content_sha);
    h.hex()
}

/// The first-level key, and whether every dependency has a complete id.
pub fn level1_key(
    ctx: &Ctx,
    inv: &Invocation,
    cwd: &str,
    paths: &Paths,
    env: &BTreeMap<String, String>,
    extra: &[String],
    uses_forge: bool,
) -> (String, bool, Option<&'static str>) {
    let mut h = Sha256::new();
    let mut complete = true;
    let mut uncacheable = None;
    let mut hash_inputs = |h: &mut Sha256, digest: Option<String>| {
        match digest {
            Some(digest) => h.field(digest),
            None => uncacheable = Some("untracked build input"),
        }
    };
    // FORGE_KEY_TRACE=<dir> writes what went into each key, to find out why
    // two builds did not share a unit.
    let trace_dir = std::env::var_os("FORGE_KEY_TRACE");
    h.trace = trace_dir.as_ref().map(|_| String::new());
    h.field("forge-unit-v1");
    h.field(&ctx.rustc_id);
    // The plugin only matters to the units it compiles; the others (host
    // code, checks, tests) are shared with LLVM-only builds.
    h.field(if uses_forge { ctx.backend_id.as_str() } else { "llvm" });
    if inv.is_link() && inv.has_explicit_linker() {
        // Older wrappers could inject a linker over an explicit choice.
        h.field("explicit-linker");
    }
    h.field(paths.norm_workspace(cwd).as_bytes());
    h.field("args");
    for (flag, value) in &inv.hashed {
        h.field(flag);
        // Only the source: a path in any other flag may reach the output.
        h.field(if *flag == "input" { paths.norm_workspace(value) } else { paths.norm(value) }.as_bytes());
        // A linker script, an object file or a PGO profile named by a flag
        // is an input that no dep-info lists.
        if matches!(*flag, "-C" | "--codegen" | "-Z") {
            let mut hash_argument = |arg, linker| {
                if linker && let Some(def) = msvc_definition_file(arg) {
                    hash_inputs(&mut h, file_sha(&Path::new(cwd).join(def)));
                } else {
                    for file in mentioned_files(arg, Path::new(cwd)) {
                        hash_inputs(&mut h, file_sha(&file));
                    }
                }
            };
            let (option, arg) = value.split_once('=').unwrap_or((value, ""));
            match (*flag, option) {
                ("-C" | "--codegen", "link-arg" | "link_arg") | ("-Z", "pre-link-arg" | "pre_link_arg") => hash_argument(arg, true),
                ("-C" | "--codegen", "link-args" | "link_args") | ("-Z", "pre-link-args" | "pre_link_args") => {
                    for arg in arg.split_whitespace() {
                        hash_argument(arg, true);
                    }
                }
                _ => hash_argument(value, false),
            }
        }
    }
    h.field("extra");
    for e in extra {
        h.field(paths.norm(e).as_bytes());
    }
    h.field("externs");
    for e in &inv.externs {
        h.field(e.spec);
        match &e.path {
            Some(p) => {
                let p = Path::new(p);
                let (id, ok) = extern_id(p);
                complete &= ok;
                h.field(p.file_name().unwrap_or_default().as_encoded_bytes());
                h.field(id);
            }
            None => h.field("-"),
        }
    }
    let memo = ctx.session.as_deref().map(memo_dir);
    h.field("search");
    for (kind, path) in &inv.search_dirs {
        h.field(kind);
        h.field(paths.norm(path).as_bytes());
        let dir = Path::new(cwd).join(path);
        if dir.starts_with(&paths.target_dir) {
            match memoized_tree_state(&dir, memo.as_deref()) {
                Some((digest, ok)) => {
                    hash_inputs(&mut h, Some(digest));
                    if !ok {
                        hash_inputs(&mut h, None);
                    }
                }
                None => hash_inputs(&mut h, None),
            }
        } else {
            hash_inputs(&mut h, external_archive_dir(&dir));
        }
    }
    h.field("env");
    for (k, v) in env {
        h.field(k);
        if k == "OUT_DIR" {
            // What the build script generated, and what it told cargo
            // (`cargo:rustc-env=...` reaches rustc as an environment
            // variable that only this output identifies). If rustc consumes
            // a transcript as a source file, dep-info tracks its raw bytes.
            match memoized_tree_state(Path::new(v), memo.as_deref()) {
                Some((digest, ok)) => {
                    hash_inputs(&mut h, Some(digest));
                    if !ok {
                        hash_inputs(&mut h, None);
                    }
                }
                None => hash_inputs(&mut h, None),
            }
            let unit_dir = Path::new(v).parent().unwrap_or(Path::new(v));
            for output in ["run/stdout", "output"] {
                let text = fs::read_to_string(unit_dir.join(output)).unwrap_or_default();
                h.field(paths.norm(&build_script_directives(&text)).as_bytes());
            }
        } else if matches!(k.as_str(), "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH") {
            h.field(paths.norm_workspace(v).as_bytes());
        } else {
            h.field(paths.norm(v).as_bytes());
        }
    }
    let trace = h.trace.take();
    let key = h.hex();
    if let (Some(dir), Some(trace)) = (trace_dir, trace) {
        let _ = fs::write(Path::new(&dir).join(format!("{}{}-{}", inv.crate_name, inv.extra_filename, &key[..12])), trace);
    }
    (key, complete && uncacheable.is_none(), uncacheable)
}

/// `f` applied to each of `items` on up to `workers` threads (none of its
/// own for one), the results in the order of the items. Once `stop` holds
/// for a result, the items not started yet are left out (None).
fn parallel_map<T: Send, R: Send>(
    items: Vec<T>,
    workers: usize,
    f: impl Fn(T) -> R + Sync,
    stop: impl Fn(&R) -> bool + Sync,
) -> Vec<Option<R>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    if workers <= 1 || items.len() <= 1 {
        let mut out = Vec::with_capacity(items.len());
        let mut stopped = false;
        for item in items {
            out.push((!stopped).then(|| f(item)));
            stopped = stopped || out.last().and_then(Option::as_ref).is_some_and(&stop);
        }
        return out;
    }
    let n = items.len();
    let items: Vec<Mutex<Option<T>>> = items.into_iter().map(|x| Mutex::new(Some(x))).collect();
    let (next, stopped) = (AtomicUsize::new(0), AtomicBool::new(false));
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..workers.min(n))
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    while !stopped.load(Ordering::Relaxed) {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(k).and_then(|m| m.lock().unwrap().take()) else { break };
                        let r = f(item);
                        if stop(&r) {
                            stopped.store(true, Ordering::Relaxed);
                        }
                        done.push((k, r));
                    }
                    done
                })
            })
            .collect();
        for t in threads {
            for (k, r) in t.join().unwrap() {
                out[k] = Some(r);
            }
        }
    });
    out
}

/// A tracked environment variable and its value (None: unset).
type EnvDep = (String, Option<String>);

/// Source files and tracked environment variables from a rustc dep-info
/// file.
fn parse_depinfo(text: &str) -> (Vec<Cow<'_, str>>, Vec<EnvDep>) {
    let (mut files, mut env) = (Vec::new(), Vec::new());
    for line in text.lines() {
        if let Some(dep) = line.strip_prefix("# env-dep:") {
            match dep.split_once('=') {
                Some((k, v)) => env.push((k.to_string(), Some(store::unesc(v)))),
                None => env.push((dep.to_string(), None)),
            }
        } else if let Some(file) = line.strip_suffix(':') {
            // rustc adds an empty rule for every source file.
            if !line.starts_with('#') && !file.is_empty() {
                files.push(replace_if_present(file, "\\ ", " "));
            }
        }
    }
    (files, env)
}

fn level2_key(k1: &str, inputs: &[(String, String)], env: &[(String, Option<String>)]) -> String {
    let mut h = Sha256::new();
    h.field(k1);
    for (path, sha) in inputs {
        h.field(path);
        h.field(sha);
    }
    h.field("env");
    for (k, v) in env {
        h.field(k);
        h.field(v.as_deref().unwrap_or("\0unset"));
    }
    h.hex()
}

struct HashedInput {
    sha: String,
    stamp: Option<String>,
    read_started: SystemTime,
    cargo_lint: Option<bool>,
}

/// Did rustc, for the unit recorded in `m`, read exactly what is on disk
/// and in the environment now? `hashes` remembers the files already hashed:
/// a crate edited many times has many manifests under one `K1`, and a miss
/// reuses those digests when storing the new build.
fn inputs_match(
    m: &Manifest,
    paths: &Paths,
    clippy: bool,
    var: impl Fn(&str) -> Option<String>,
    hashes: &mut HashMap<String, Option<HashedInput>>,
) -> bool {
    if !m.env.iter().all(|(k, v)| {
        let now = var(k);
        now.as_deref().map(|x| paths.norm(x)).as_deref() == v.as_deref()
    }) {
        return false;
    }
    // Check already-hashed files first so a mismatch bails without extra I/O.
    let mut missing: Vec<usize> = Vec::new();
    for (idx, (stored, sha)) in m.inputs.iter().enumerate() {
        if let Some(now) = hashes.get(stored) {
            if now.as_ref().map(|h| h.sha.as_str()) != Some(sha.as_str()) {
                return false;
            }
        } else {
            missing.push(idx);
        }
    }
    // Hashing pays for its threads from 16 files on; the first mismatch
    // stops the rest. Every file hashed is remembered for the next manifest.
    let workers = if missing.len() >= 16 { missing.len().div_ceil(8).min(4) } else { 1 };
    let hash = |idx: usize| {
        let (stored, expected) = &m.inputs[idx];
        let now = paths.resolve_input(stored).and_then(|p| {
            let read_started = SystemTime::now();
            let (data, stamp) = read_with_stamp(&p).ok()?;
            let sha = sha256::hex_of(&data);
            let cargo_lint = clippy.then(|| names_cargo_lint(&data));
            Some(HashedInput { sha, stamp, read_started, cargo_lint })
        });
        let ok = now.as_ref().map(|h| h.sha.as_str()) == Some(expected.as_str());
        (stored, now, ok)
    };
    let mut all_ok = true;
    for (stored, now, ok) in parallel_map(missing, workers, hash, |&(_, _, ok)| !ok).into_iter().flatten() {
        all_ok &= ok;
        hashes.insert(stored.clone(), now);
    }
    all_ok
}

/// Where a unit whose stderr holds diagnostics is stored: `K1` and the
/// flags they were rendered with.
fn rendered_key(k1: &str, inv: &Invocation) -> String {
    let mut h = Sha256::new();
    h.field("forge-rendered-v1");
    h.field(k1);
    for (flag, value) in &inv.rendering {
        h.field(flag);
        h.field(value);
    }
    h.hex()
}

/// Does stderr hold nothing but artifact notifications?
fn is_quiet(stderr: &str) -> bool {
    stderr.lines().all(|line| line.starts_with("{\"$message_type\":\"artifact\""))
}

/// The path in one of rustc's JSON artifact notifications.
fn reported_artifact(line: &str) -> Option<PathBuf> {
    if !line.contains("\"$message_type\":\"artifact\"") {
        return None;
    }
    json_string_field(line, "artifact").map(PathBuf::from)
}

/// The files, relative to `--out-dir`, rustc says it wrote (except the
/// dep-info). `None` if one is somewhere else. Without JSON messages there
/// are no notifications: the metadata is known by its name.
fn reported_outputs(inv: &Invocation, stderr: &str) -> Option<HashSet<String>> {
    let depinfo = format!("{}.d", inv.output_stem());
    let mut reported = HashSet::new();
    for path in stderr.lines().filter_map(reported_artifact) {
        let rel = path.strip_prefix(inv.out_dir).ok()?.to_str()?.replace(std::path::MAIN_SEPARATOR, "/");
        if rel != depinfo {
            reported.insert(rel);
        }
    }
    if inv.is_check() {
        reported.insert(format!("lib{}.rmeta", inv.output_stem()));
    }
    Some(reported)
}

fn json_string_field(line: &str, key: &str) -> Option<String> {
    let prefix = format!("\"{key}\":");
    let (_, value) = line.split_once(&prefix)?;
    let (crate::install::Json::Str(text), _) = crate::install::Json::parse_prefix(value)? else { return None };
    Some(text)
}

pub(crate) fn contains(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && memchr::memmem::find(hay, needle).is_some()
}

struct OutputFile {
    rel: String,
    path: PathBuf,
    exec: bool,
    #[cfg(any(windows, target_os = "linux"))]
    modified: SystemTime,
}

/// The files rustc wrote for this unit. Other units may share the directory,
/// so files are matched by name and timestamp. A file rustc reported is an
/// output whatever its timestamp: one that incremental compilation reuses
/// is a hard link to the file an earlier session wrote.
fn collect_outputs(inv: &Invocation<'_>, since: SystemTime, reported: &HashSet<String>, before: Option<&HashMap<PathBuf, SystemTime>>) -> io::Result<Vec<OutputFile>> {
    fn add(path: PathBuf, rel: String, since: SystemTime, reported: &HashSet<String>, before: Option<&HashMap<PathBuf, SystemTime>>, out: &mut Vec<OutputFile>) -> io::Result<()> {
        let md = fs::symlink_metadata(&path)?;
        if md.is_dir() {
            for e in fs::read_dir(&path)? {
                let e = e?;
                add(e.path(), format!("{rel}/{}", e.file_name().to_string_lossy()), since, reported, before, out)?;
            }
        } else if md.is_file() {
            let modified = md.modified()?;
            if modified >= since || reported.contains(&rel) || before.is_some_and(|files| files.get(&path) != Some(&modified)) {
                #[cfg(unix)]
                let exec = std::os::unix::fs::PermissionsExt::mode(&md.permissions()) & 0o111 != 0;
                #[cfg(windows)]
                let exec = false;
                out.push(OutputFile { rel, path, exec, #[cfg(any(windows, target_os = "linux"))] modified });
            }
        } else {
            return Err(io::Error::other("unsupported file type in rustc output"));
        }
        Ok(())
    }
    let stem = inv.output_stem();
    let depinfo = format!("{stem}.d");
    let mut out = Vec::new();
    for e in fs::read_dir(inv.out_dir)? {
        let e = e?;
        let name = e.file_name();
        let name = name.to_string_lossy();
        let rest = name.strip_prefix("lib").and_then(|n| n.strip_prefix(&stem)).or_else(|| name.strip_prefix(&stem));
        let ours = rest.is_some_and(|r| r.is_empty() || r.starts_with('.')) && !name.contains(".forge-tmp-");
        if ours && name != depinfo {
            add(e.path(), name.into_owned(), since, reported, before, &mut out)?;
        }
    }
    out.sort_unstable_by(|a, b| (&a.rel, &a.path).cmp(&(&b.rel, &b.path)));
    Ok(out)
}

fn session_log(ctx: &Ctx, kind: &str, inv: &Invocation, bytes: u64, ms: u64, detail: &str) {
    session_line(ctx, kind, inv.crate_name, bytes, ms, detail);
}

fn session_line(ctx: &Ctx, kind: &str, crate_name: &str, bytes: u64, ms: u64, detail: &str) {
    crate::timings::note(kind, detail);
    let Some(path) = &ctx.session else { return };
    if let Ok(mut f) = fs::File::options().create(!cfg!(windows)).append(true).open(path) {
        let _ = f.write_all(format!("{kind}\t{crate_name}\t{bytes}\t{ms}\t{detail}\n").as_bytes());
    }
}

/// Splits the wrapper's arguments into the compiler and the compiler's
/// arguments. The compiler is `rustc`, or the two programs of cargo's
/// `RUSTC_WORKSPACE_WRAPPER=clippy-driver`: `clippy-driver path/to/rustc`.
fn split_compiler(args: &[String]) -> Option<(&[String], &[String])> {
    // The test clippy-driver itself makes to skip its first argument.
    let wrapped = args.len() > 1 && is_clippy_driver(&args[0]) && Path::new(&args[1]).file_stem().is_some_and(|n| n == "rustc");
    (!args.is_empty()).then(|| args.split_at(1 + wrapped as usize))
}

fn is_clippy_driver(program: &str) -> bool {
    let name = Path::new(program).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if cfg!(windows) { name.eq_ignore_ascii_case("clippy-driver.exe") } else { name == "clippy-driver" }
}

/// Whether a lint flag or a source file can enable one of the lints that
/// read what no key covers: the `clippy::cargo` group runs `cargo metadata`
/// and looks at every manifest of the workspace and at the lockfile.
fn names_cargo_lint(text: &[u8]) -> bool {
    const LINTS: &[&str] = &["cargo", "multiple_crate_versions", "wildcard_dependencies", "negative_feature_names", "redundant_feature_names"];
    // Not a lexer: looking for a path at every `clippy` finds the ones in
    // strings and comments too, but a string that holds `/*` hides nothing.
    let text = String::from_utf8_lossy(text);
    text.match_indices("clippy").any(|(at, tool)| {
        let path = skip_trivia(&text[at + tool.len()..]).strip_prefix("::");
        path.map(skip_trivia).is_some_and(|name| {
            let name = name.strip_prefix("r#").unwrap_or(name);
            // `clippy::$lint` in a macro can be any lint. Lints have dashes
            // for underscores on a command line.
            name.starts_with('$') || LINTS.iter().any(|lint| {
                name.get(..lint.len()).is_some_and(|n| n.replace('-', "_") == *lint)
            })
        })
    })
}

/// `text` without the whitespace and Rust comments at its start.
fn skip_trivia(mut text: &str) -> &str {
    loop {
        text = text.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '\u{200e}' | '\u{200f}'));
        if text.starts_with("//") {
            text = text.find('\n').map_or("", |end| &text[end..]);
        } else if text.starts_with("/*") {
            text = skip_block_comment(text);
        } else {
            return text;
        }
    }
}

/// What follows the (nested) block comment at the start of `text`.
fn skip_block_comment(text: &str) -> &str {
    let bytes = text.as_bytes();
    let (mut at, mut depth) = (0, 0);
    while at < bytes.len() {
        at += match &bytes[at..] {
            [b'/', b'*', ..] => { depth += 1; 2 }
            [b'*', b'/', ..] => { depth -= 1; 2 }
            _ => 1,
        };
        if depth == 0 {
            return &text[at..];
        }
    }
    ""
}

/// The file that runs as `program`: its name in the first directory of
/// `PATH` that has it, unless it is a path already. (How Windows looks for
/// a bare name also depends on the parent process: `None`.)
fn resolve_program(program: &str, cwd: &Path, path: Option<OsString>) -> Option<PathBuf> {
    if Path::new(program).components().count() > 1 || program.contains(std::path::MAIN_SEPARATOR) {
        return Some(cwd.join(program));
    }
    #[cfg(unix)]
    return std::env::split_paths(&path?).map(|dir| cwd.join(dir).join(program)).find(|file| {
        fs::metadata(file).is_ok_and(|md| md.is_file() && std::os::unix::fs::PermissionsExt::mode(&md.permissions()) & 0o111 != 0)
    });
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// The canonical path and the hash of the driver at `path`. `None` for
/// rustup's proxy, which runs the driver of a toolchain it chooses.
fn driver_id(path: &Path) -> Option<(PathBuf, String)> {
    let real = path.canonicalize().ok()?;
    let data = fs::read(&real).ok()?;
    let sha = sha256::hex_of(&data);
    // The proxy is a symbolic link, a hard link or a copy.
    let rustup = real.with_file_name(format!("rustup{}", std::env::consts::EXE_SUFFIX));
    let copy = || fs::metadata(&rustup).is_ok_and(|md| md.len() == data.len() as u64) && file_sha(&rustup).as_ref() == Some(&sha);
    (real != rustup && !copy()).then_some((real, sha))
}

/// What determines the output of a clippy-driver unit besides what the key
/// of a rustc unit holds: the driver, what it reads from the environment,
/// its configuration file and the package's manifest. An error names what
/// cannot be keyed.
fn clippy_key(driver: Option<&Path>, inv: &Invocation, cwd: &Path, env: impl Fn(&str) -> Option<OsString>) -> Result<String, &'static str> {
    const UNTRACKED: &str = "untracked clippy input";
    let mut h = Sha256::new();
    h.field("forge-clippy-v2");
    // `rustc -vV` says nothing of a driver that was rebuilt or replaced.
    let (driver, sha) = driver.and_then(driver_id).ok_or("unknown clippy-driver")?;
    h.field(driver.as_os_str().as_encoded_bytes());
    h.field(sha);
    for name in ["CLIPPY_ARGS", "CLIPPY_CONF_DIR", "CLIPPY_DISABLE_DOCS_LINKS", "SYSROOT"] {
        h.field(name);
        match env(name) {
            Some(value) => {
                h.field("set");
                h.field(value.as_encoded_bytes());
            }
            None => h.field("unset"),
        }
    }
    let args = env("CLIPPY_ARGS").unwrap_or_default();
    // rustc reads more arguments from the file.
    if args.to_string_lossy().split("__CLIPPY_HACKERY__").any(|arg| arg.starts_with('@')) {
        return Err("response file in CLIPPY_ARGS");
    }
    if names_cargo_lint(args.as_encoded_bytes()) || inv.hashed.iter().any(|(_, value)| names_cargo_lint(value.as_bytes())) {
        return Err(CARGO_LINTS);
    }
    // Clippy names the file by its canonical path in what it prints.
    // Returns whether the file was read.
    let mut file = |path: PathBuf| {
        let Ok(path) = path.canonicalize() else { return Ok(false) };
        h.field(path.as_os_str().as_encoded_bytes());
        match fs::read(&path) {
            Ok(data) => {
                h.field(sha256::hex_of(&data));
                Ok(true)
            }
            Err(e)
                if matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::IsADirectory | io::ErrorKind::NotADirectory)
                    // Windows reports access denied when reading a directory.
                    || (e.kind() == io::ErrorKind::PermissionDenied && path.is_dir()) =>
            {
                h.field("not a file");
                Ok(false)
            }
            Err(_) => Err(UNTRACKED),
        }
    };
    // Clippy (`conf.rs`) takes the file of the nearest directory that has
    // one, from CLIPPY_CONF_DIR, or else the manifest's directory, up to
    // the root. It warns about a directory that has both.
    let manifest_dir = env("CARGO_MANIFEST_DIR").map(|dir| cwd.join(dir));
    let start = env("CLIPPY_CONF_DIR").map(|dir| cwd.join(dir)).or_else(|| manifest_dir.clone()).unwrap_or_else(|| cwd.to_owned());
    for dir in start.canonicalize().map_err(|_| UNTRACKED)?.ancestors() {
        let (dotted, plain) = (file(dir.join(".clippy.toml"))?, file(dir.join("clippy.toml"))?);
        if dotted || plain {
            break;
        }
    }
    // `lint_groups_priority` reads it. Cargo may keep the unit's flags.
    if let Some(dir) = manifest_dir {
        file(dir.join("Cargo.toml"))?;
    }
    Ok(h.hex())
}

/// Why a unit that can run the `clippy::cargo` lints is not stored.
const CARGO_LINTS: &str = "clippy::cargo lints read the whole workspace";

fn command(compiler: &[String], args: &[String], extra: &[String], sdkroot: Option<&str>, bootstrap: bool) -> Command {
    let mut cmd = Command::new(&compiler[0]);
    cmd.args(&compiler[1..]).args(args).args(extra);
    if bootstrap {
        debug_assert!(extra.iter().any(|a| a.starts_with("-Zcodegen-backend=")));
        cmd.env("RUSTC_BOOTSTRAP", "1");
    }
    if let Some(sdk) = sdkroot {
        cmd.env("SDKROOT", sdk);
    }
    // `forge timings`: the plugin tags its lines with this wrapper's id.
    if crate::timings::enabled() {
        cmd.env(crate::timings::ID_ENV, crate::timings::invocation_id());
    }
    if std::env::var_os("__FORGE_CLAMP").is_some() { crate::power::clamped(&cmd) } else { cmd }
}

/// `--remap-path-prefix=<output directory>=/forge-objects` for a unit that
/// targets MSVC and whose paths are remapped at all (`remap`).
fn msvc_object_dir_remap(inv: &Invocation, remap: bool) -> Option<String> {
    let out_dir = inv.out_dir.to_str()?;
    (remap && inv.effective_target().ends_with("-windows-msvc") && template_safe_path(out_dir) && !out_dir.contains(' '))
        .then(|| format!("--remap-path-prefix={out_dir}=/forge-objects"))
}

/// Codegen options accept both hyphens and underscores in their names.
fn codegen_options<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> impl Iterator<Item = (Cow<'a, str>, Option<&'a str>)> {
    args.filter(|(flag, _)| matches!(*flag, "-C" | "--codegen")).map(|(_, option)| {
        let (key, value) = option.split_once('=').map_or((option, None), |(key, value)| (key, Some(value)));
        let key = if key.contains('_') { Cow::Owned(key.replace('_', "-")) } else { Cow::Borrowed(key) };
        (key, value)
    })
}

fn has_linker_or_flavor<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    codegen_options(args).any(|(key, _)| matches!(key.as_ref(), "linker" | "linker-flavor"))
}

/// Is the linker `link.exe` or `lld-link` (the default, or named so), which
/// take `/DEBUG:NONE` and `/Brepro`?
fn msvc_linker<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    codegen_options(args).all(|(key, value)| match key.as_ref() {
        "linker-flavor" => matches!(value, Some("msvc" | "msvc-lld" | "lld-link")),
        "linker" => value.is_some_and(|v| {
            let name = Path::new(v).file_stem().and_then(OsStr::to_str).unwrap_or_default().to_ascii_lowercase();
            matches!(name.as_str(), "link" | "lld-link" | "rust-lld")
        }),
        _ => true,
    })
}

/// Cargo forwards a configured target linker as a codegen option.
fn has_explicit_linker<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    codegen_options(args).any(|(key, value)| match key.as_ref() {
        "linker" | "linker-flavor" => true,
        "linker-features" => value.is_some_and(|v| v.split(',').any(|feature| feature == "-lld")),
        _ => false,
    })
}

fn disables_self_contained_musl<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    let mut enable_static = false;
    let mut disable_static = false;
    let mut bulk_off = false;
    let mut crto_off = false;
    let mut linker_off = false;
    let mut libc_off = false;
    let mut unwind_off = false;
    for (key, value) in codegen_options(args) {
        match key.as_ref() {
            "target-feature" => {
                for feature in value.unwrap_or_default().split(',') {
                    enable_static |= feature == "+crt-static";
                    disable_static |= feature == "-crt-static";
                }
            }
            "link-self-contained" => {
                for part in value.unwrap_or("yes").split(',') {
                    match part {
                        "no" | "n" | "off" => {
                            bulk_off = true;
                            crto_off = false;
                            linker_off = false;
                            libc_off = false;
                            unwind_off = false;
                        }
                        "yes" | "y" | "on" => {
                            bulk_off = false;
                            crto_off = false;
                            linker_off = false;
                            libc_off = false;
                            unwind_off = false;
                        }
                        "-crto" | "-crt-objects" => crto_off = true,
                        "+crto" | "+crt-objects" => crto_off = false,
                        "-linker" => linker_off = true,
                        "+linker" => linker_off = false,
                        "-libc" => libc_off = true,
                        "+libc" => libc_off = false,
                        "-unwind" => unwind_off = true,
                        "+unwind" => unwind_off = false,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    (disable_static && !enable_static) || bulk_off || crto_off || linker_off || libc_off || unwind_off
}

const MUSL_LINKER_FLAGS: [&str; 2] = ["-Clinker=rust-lld", "-Clinker-flavor=ld.lld"];

fn cross_musl_linker(host: &str, target: &str, args: &[(&str, &str)]) -> bool {
    target.ends_with("-linux-musl")
        && target != host
        && !has_explicit_linker(args.iter().copied())
        && !disables_self_contained_musl(args.iter().copied())
}

/// Use the bundled rust-lld with the target's self-contained CRT and libraries.
fn default_cross_linker(ctx: &Ctx, inv: &Invocation, extra: &mut Vec<String>) -> bool {
    if !inv.is_link()
        || !inv.target.is_some_and(|target| LINUX_MUSL_TARGETS.contains(&target) && cross_musl_linker(&ctx.host, target, &inv.hashed))
    {
        return false;
    }
    extra.extend(MUSL_LINKER_FLAGS.map(str::to_owned));
    true
}

/// Rustdoc compiles doctests itself and Cargo forwards its resolved linker and
/// rustdocflags on this command line.
fn rustdoc_linker_flags<'a>(host: &str, args: impl Iterator<Item = &'a str>) -> &'static [&'static str] {
    let mut args = args;
    let mut target = None;
    let mut test = false;
    let mut codegen = Vec::new();
    while let Some(arg) = args.next() {
        match arg {
            "--" => break,
            "--test" => test = true,
            "--target" => target = args.next(),
            "--test-args" => {
                args.next();
            }
            "-C" | "--codegen" => codegen.extend(args.next().map(|value| (arg, value))),
            _ => {
                if let Some(value) = arg.strip_prefix("--target=") {
                    target = Some(value);
                } else if let Some(value) = arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")) {
                    codegen.push(("-C", value));
                }
            }
        }
    }
    match target.filter(|_| test) {
        Some(WINDOWS_MSVC) if !host.split('-').any(|part| part == "windows")
            && !has_linker_or_flavor(codegen.iter().copied()) => &["-Clinker=rust-lld"],
        Some(target) if cross_musl_linker(host, target, &codegen) => &MUSL_LINKER_FLAGS,
        _ => &[],
    }
}

pub fn run_rustdoc(rustdoc: &OsStr, mut args: Vec<OsString>) -> i32 {
    let host = std::env::var("__FORGE_HOST").unwrap_or_else(|_| HOST_TARGET.to_owned());
    let bootstrap_disabled = rustc_bootstrap_disabled();
    if let Some(flag) = std::env::var_os("__FORGE_RUSTDOC_BACKEND_FLAG") {
        if bootstrap_disabled {
            args.retain(|arg| arg != &flag);
        } else {
            crate::front::gate_doctest_backend(&mut args, &flag, &host);
        }
    }
    let extra = rustdoc_linker_flags(&host, args.iter().map(|arg| arg.to_str().unwrap_or_default()));
    let needs_bootstrap = !bootstrap_disabled
        && std::env::var_os("__FORGE_RUSTC_BOOTSTRAP").is_some()
        && args.iter().any(|a| a.to_str().is_some_and(|s| s.starts_with("-Zcodegen-backend=")));
    let mut cmd = Command::new(rustdoc);
    cmd.args(extra)
        .args(args)
        .env_remove("__FORGE_RUSTDOC")
        .env_remove("__FORGE_RUSTDOC_BACKEND_FLAG")
        .env_remove("__FORGE_RUSTC_BOOTSTRAP");
    if needs_bootstrap {
        cmd.env("RUSTC_BOOTSTRAP", "1");
    }
    match cmd.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(e) => {
            eprintln!("forge: cannot run {}: {e}", Path::new(rustdoc).display());
            1
        }
    }
}

/// A link step on macOS starts three more processes than the linker:
/// rustc asks `xcrun` where the SDK is, `/usr/bin/cc` is a shim that asks
/// the same machinery where the compiler driver is, and a release build
/// (`-C strip=debuginfo`) runs `rust-objcopy` on the result: 5 to 20 ms each,
/// one after the other, in every build script, proc-macro and executable
/// (three of them on the critical path of a cold build). The front-end
/// asks `xcrun` both questions once, for the whole build, while cargo
/// starts ([`link_tools_file`]); here the answers go to rustc:
/// `-C linker`, the driver itself, and `SDKROOT`, which rustc takes as
/// the answer to its own question. Same linker, same arguments: the same
/// output. Returns the value for `SDKROOT`.
///
/// The executable's `strip` stays: it also drops from the string table
/// the names the linker removed from the symbol table. A build script or
/// a proc-macro is not shipped: its linker is told not to write the debug
/// notes (`-S`), which is the part of stripping that matters there (they
/// name object files by their path, and would keep the output out of the
/// store).
///
/// On MSVC the linker always writes a PDB, which names every object and
/// archive it read by its path in the target directory, and the PDB's
/// signature and the link's timestamp go into the DLL or executable: a
/// build script or a proc-macro was never stored, and every link of one
/// gave a new file, so each crate built against a proc-macro got a new key.
/// When cargo asked for no debug info there (`-C strip=debuginfo`, as for
/// build scripts and proc-macros by default), the linker writes no PDB
/// (`/DEBUG:NONE`) and derives the timestamp from the content (`/Brepro`):
/// the same unit links to the same bytes in any target directory.
///
/// None of this is in the key: it is how the same link is run.
fn link_step(ctx: &Ctx, inv: &Invocation, args: &[String], extra: &mut Vec<String>) -> Option<String> {
    if !inv.is_link() {
        return None;
    }
    // Cross-linking x86_64-pc-windows-msvc from a non-Windows host uses rustc's
    // bundled `rust-lld` (`lld-link` flavor) when no linker was specified.
    if !cfg!(windows) && inv.target == Some(WINDOWS_MSVC) {
        if !inv.has_explicit_linker() {
            extra.push("-Clinker=rust-lld".to_string());
        }
        return None;
    }
    let host_only = inv.crate_name.starts_with("build_script_") || inv.crate_types.contains(&"proc-macro");
    let strips = args.windows(2).any(|w| w[0] == "-C" && w[1] == "strip=debuginfo") || args.iter().any(|a| a == "-Cstrip=debuginfo");
    if host_only && strips && inv.effective_target().ends_with("-windows-msvc") && msvc_linker(inv.hashed.iter().copied()) {
        extra.push("-Clink-arg=/DEBUG:NONE".to_string());
        extra.push("-Clink-arg=/Brepro".to_string());
        return None;
    }
    let mac = cfg!(target_os = "macos") && inv.target.is_none_or(|t| t.ends_with("-apple-darwin"));
    if !mac {
        return None;
    }
    if host_only && strips {
        extra.push("-Cstrip=none".to_string());
        extra.push("-Clink-arg=-Wl,-S".to_string());
    }
    let answers = fs::read_to_string(link_tools_file(ctx.session.as_deref()?)).ok()?;
    let mut answers = answers.lines().map(|l| Some(l.to_string()).filter(|l| l.starts_with('/')));
    let (cc, sdk) = (answers.next().flatten(), answers.next().flatten());
    if let (Some(cc), false) = (cc, has_explicit_linker(inv.hashed.iter().copied())) {
        extra.push(format!("-Clinker={cc}"));
    }
    sdk.filter(|_| std::env::var_os("SDKROOT").is_none())
}

/// Where the front-end leaves what `xcrun` answered: the path of the
/// compiler driver, then the path of the macOS SDK, one per line (empty:
/// leave the question to rustc).
pub fn link_tools_file(session: &Path) -> PathBuf {
    session.with_extension("link")
}

fn exec_plain(compiler: &[String], args: &[String], extra: &[String], sdkroot: Option<&str>, bootstrap: bool) -> i32 {
    let mut lease = crate::scheduler::Lease::acquire();
    match lease.spawn(&mut command(compiler, args, extra, sdkroot, bootstrap)).and_then(|mut child| child.wait()) {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => {
            eprintln!("forge: cannot run {}: {e}", compiler[0]);
            1
        }
    }
}

/// How rustc ended: its exit code, or the signal that killed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Exit {
    code: Option<i32>,
    signal: Option<i32>,
}

/// Runs rustc, passing its output through as it comes; `on_line` sees each
/// Runs `compiler`, forwarding its stdout and stderr and calling `before_line`
/// before forwarding a stderr line to cargo and `after_line` after forwarding
/// it (so non-blocking post-processing like leak scanning does not stall
/// cargo's pipelined compilation of dependent crates). The directories of
/// `paths` that are remapped in the outputs are real in the messages.
#[allow(clippy::too_many_arguments)]
fn run_rustc<T>(
    compiler: &[String],
    args: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    bootstrap: bool,
    paths: Option<&Paths>,
    mut before_line: impl FnMut(&[u8]) -> T,
    mut after_line: impl FnMut(T),
) -> io::Result<(Exit, Vec<u8>, Vec<u8>)> {
    let mut lease = crate::scheduler::Lease::acquire();
    let mut child = lease.spawn(command(compiler, args, extra, sdkroot, bootstrap).stdout(Stdio::piped()).stderr(Stdio::piped()))?;
    let mut child_out = child.stdout.take().unwrap();
    let out_thread = std::thread::spawn(move || {
        let mut all = Vec::new();
        let mut buf = [0u8; 8192];
        while let Ok(n) = child_out.read(&mut buf) {
            if n == 0 {
                break;
            }
            let _ = io::stdout().write_all(&buf[..n]);
            all.extend_from_slice(&buf[..n]);
        }
        all
    });
    let mut stderr_all = Vec::new();
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let mut line = Vec::new();
    loop {
        line.clear();
        match reader.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if let Some(paths) = paths
            && paths.remapped().any(|(dir, _)| contains(&line, dir.as_bytes()))
            && let Ok(text) = std::str::from_utf8(&line)
            && let Cow::Owned(text) = paths.unmap(text)
        {
            line = text.into_bytes();
        }
        let deferred = before_line(&line);
        let mut err = io::stderr();
        let _ = err.write_all(&line);
        let _ = err.flush();
        after_line(deferred);
        stderr_all.extend_from_slice(&line);
    }
    let status = child.wait()?;
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&status);
    #[cfg(windows)]
    let signal = None;
    let exit = Exit { code: status.code(), signal };
    Ok((exit, stderr_all, out_thread.join().unwrap_or_default()))
}

/// Where it is recorded that the Forge backend cannot compile this unit.
/// The key holds the plugin's hash: a newer plugin gets another try.
fn llvm_only_marker(ctx: &Ctx, inv: &Invocation) -> PathBuf {
    let mut h = Sha256::new();
    h.field("forge-llvm-only");
    h.field(&ctx.rustc_id);
    h.field(&ctx.backend_id);
    for (flag, value) in &inv.hashed {
        h.field(flag);
        h.field(value);
    }
    ctx.store_root.join("v1/llvm-only").join(h.hex())
}

/// How the recorded reason of a fallback starts when the plugin panicked.
pub const PANIC_REASON: &str = "the backend panicked at ";

/// The first panic in rustc's stderr, on one line: `<file>:<line>:<col>:
/// <first line of the message>` (later panics are the threads that waited
/// for the first one).
fn panic_message(stderr: &str) -> Option<String> {
    let mut lines = stderr.lines();
    let at = lines.by_ref().find_map(|l| l.strip_prefix("thread '")?.split_once(" panicked at ").map(|(_, at)| at))?;
    let msg = lines.next().unwrap_or("").trim();
    let msg: String = if msg.chars().count() > 300 { msg.chars().take(300).chain("...".chars()).collect() } else { msg.into() };
    Some(format!("{} {msg}", at.trim()).trim_end().to_string())
}

/// The reason recorded in an LLVM-only marker (`<crate>: <reason>`).
fn marker_reason(marker: &Path) -> String {
    let text = fs::read_to_string(marker).unwrap_or_default();
    let line = text.lines().next().unwrap_or("");
    line.split_once(": ").map_or(line, |(_, r)| r).to_string()
}

/// A unit compiled with Forge failed. If the backend is to blame (an
/// unsupported construct, a crash), remember to use LLVM for this unit and
/// tell the front-end, which runs cargo again. The metadata rustc already
/// handed to dependent crates depends on the backend, so the retry cannot
/// happen here, behind cargo's back.
fn note_backend_failure(ctx: &Ctx, inv: &Invocation, marker: &Path, code: Option<i32>, stderr: &[u8]) {
    let text = String::from_utf8_lossy(stderr);
    // The plugin names itself in what it does not support; a failure of
    // Forge's own code generation (register allocation, encoding...) says
    // `forge failed to compile <module>`.
    let blamed = text.lines().find(|l| l.contains("rustc_codegen_forge") || l.contains("forge failed to compile "));
    let crashed = code.is_none() || text.contains("internal compiler error") || text.contains("the compiler unexpectedly panicked");
    if blamed.is_none() && !crashed {
        return;
    }
    // A panic of the plugin is a bug of the backend, not a construct it
    // does not know yet: say what it said.
    let reason = match panic_message(&text) {
        Some(p) => format!("{PANIC_REASON}{p}"),
        None => blamed.and_then(|l| json_string_field(l, "message")).unwrap_or_else(|| "the backend crashed".into()),
    };
    let reason = reason.replace(['\t', '\n', '\\'], " ");
    let _ = fs::create_dir_all(marker.parent().unwrap());
    if fs::write(marker, format!("{}: {reason}\n", inv.crate_name)).is_ok() {
        session_log(ctx, "fallback", inv, 0, 0, &reason);
        // LLVM will link this unit: the build the front-end runs next
        // compiles the libraries whole (see `run_invocation`).
        if inv.llvm_link_needs_whole_libraries(true) {
            session_log(ctx, "eager", inv, 0, 0, "");
        }
    }
}

/// How the recorded reason of a fallback starts when a proc-macro compiled
/// by Forge is to blame (`FORGE_HOST_MACROS`) ...
pub const HOST_REASON: &str = "as a proc-macro compiled by Forge, it ";

/// ... and for a host library that goes back to LLVM with it.
pub const HOST_LIB_REASON: &str = "a host library of the proc-macro ";

/// What the wrapper notes next to the artifacts of a unit of host code
/// that Forge compiled (`<out-dir>/.forge-host/lib<name><extra-filename>`):
/// enough to give the unit, and the host libraries below it, back to LLVM
/// from the rustc invocation of another crate. Only written and read with
/// the option on; a record whose artifact was written again since (by a
/// build without the option) is no record.
#[derive(Debug, Clone, PartialEq, Eq)]
struct HostRecord {
    dir: PathBuf,
    /// The artifact's file name without its extension.
    lib: String,
    proc_macro: bool,
    crate_name: String,
    /// The name of the unit's LLVM-only marker (see [`llvm_only_marker`]).
    marker: String,
    externs: Vec<PathBuf>,
}

impl HostRecord {
    fn of(inv: &Invocation, marker: &Path) -> HostRecord {
        HostRecord {
            dir: inv.out_dir.to_owned(),
            lib: format!("lib{}", inv.output_stem()),
            proc_macro: inv.crate_types.contains(&"proc-macro"),
            crate_name: inv.crate_name.to_owned(),
            marker: marker.file_name().unwrap_or_default().to_string_lossy().into_owned(),
            externs: inv.externs.iter().filter_map(|e| e.path.map(PathBuf::from)).collect(),
        }
    }

    fn file(dir: &Path, lib: &str) -> PathBuf {
        dir.join(".forge-host").join(lib)
    }

    /// What Forge wrote: the dylib rustc loads, or the library the
    /// proc-macro links. Host code is compiled for this machine, and the
    /// option is only for macOS hosts.
    fn artifact(&self) -> PathBuf {
        self.dir.join(format!("{}.{}", self.lib, if self.proc_macro { "dylib" } else { "rlib" }))
    }

    fn read(dir: &Path, lib: &str) -> Option<HostRecord> {
        let text = fs::read_to_string(Self::file(dir, lib)).ok()?;
        let mut lines = text.lines();
        let head: Vec<&str> = lines.next()?.split('\t').collect();
        let [version, kind, crate_name, marker, len, mtime] = head[..] else { return None };
        // The marker is a file of this store, whatever the record says.
        if version != "1" || marker.len() != 64 || !marker.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let record = HostRecord {
            dir: dir.to_path_buf(),
            lib: lib.to_string(),
            proc_macro: kind == "proc-macro",
            crate_name: crate_name.to_string(),
            marker: marker.to_string(),
            externs: lines.map(PathBuf::from).collect(),
        };
        let md = fs::metadata(record.artifact()).ok()?;
        (stamp(&md) == format!("{len}\t{mtime}")).then_some(record)
    }

    /// The record of the unit that made `artifact` (an `.rlib`, an
    /// `.rmeta`, a proc-macro's `.dylib`), if Forge compiled it as host
    /// code.
    fn of_artifact(artifact: &Path) -> Option<HostRecord> {
        Self::read(artifact.parent()?, artifact.file_stem()?.to_str()?)
    }

    fn write(&self) {
        let Ok(md) = fs::metadata(self.artifact()) else { return };
        let path = Self::file(&self.dir, &self.lib);
        let mut text = format!("1\t{}\t{}\t{}\t{}\n", if self.proc_macro { "proc-macro" } else { "lib" }, self.crate_name, self.marker, stamp(&md));
        for e in &self.externs {
            text += &format!("{}\n", e.display());
        }
        let _ = write_artifact_record(&path, &text);
    }
}

/// With the option on, after a unit was compiled or restored. Host code:
/// the record says Forge made the artifacts that are there now, or there
/// is none. Any unit: it compiled, so what its last failure left to
/// decide is decided (see [`note_host_failure`]).
fn host_unit_done(ctx: &Ctx, inv: &Invocation, forge_marker: Option<&Path>) {
    if !ctx.host_macros {
        return;
    }
    if inv.host_code(ctx) {
        match forge_marker {
            Some(marker) => HostRecord::of(inv, marker).write(),
            None => drop(fs::remove_file(HostRecord::file(inv.out_dir, &format!("lib{}", inv.output_stem())))),
        }
    }
    let _ = fs::remove_file(host_state(ctx, inv, "pending"));
    let _ = fs::remove_file(host_state(ctx, inv, "cleared"));
}

/// The proc-macros compiled by Forge that the rustc of `inv` can load: the
/// ones `--extern` names, and the ones in the `-L dependency=` directories
/// (a crate can use a proc-macro that one of its dependencies re-exports:
/// `serde`'s derives are `serde_derive`'s).
fn host_macros_in_reach(inv: &Invocation) -> Vec<HostRecord> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let externs = inv.externs.iter().filter_map(|e| Path::new(e.path?).parent());
    for dir in inv.dep_dirs.iter().map(Path::new).chain(externs) {
        if !dirs.iter().any(|d| d == dir) {
            dirs.push(dir.to_path_buf());
        }
    }
    let mut found = Vec::new();
    for dir in dirs {
        let Ok(rd) = fs::read_dir(dir.join(".forge-host")) else { continue };
        let mut names: Vec<String> = rd.flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
        names.sort();
        found.extend(names.iter().filter_map(|lib| HostRecord::read(&dir, lib)).filter(|r| r.proc_macro));
    }
    found
}

/// The file whose content tells the front-end that host code went back to
/// LLVM, or came back from it: one line per unit, for this compiler and
/// this plugin.
fn host_log(store_root: &Path, rustc_id: &str, backend_id: &str) -> PathBuf {
    let mut h = Sha256::new();
    h.field("forge-host-log");
    h.field(rustc_id);
    h.field(backend_id);
    store_root.join("v1/llvm-only").join(format!("host-log-{}", &h.hex()[..32]))
}

fn host_log_append(ctx: &Ctx, lines: &str) {
    if let Ok(mut f) = fs::File::options().create(true).append(true).open(host_log(&ctx.store_root, &ctx.rustc_id, &ctx.backend_id)) {
        let _ = f.write_all(lines.as_bytes());
    }
}

/// The value of `__FORGE_HOST_MACROS` for a build: it changes when host
/// code goes back to LLVM, and the front-end's configuration id with it
/// (see `front::compilation_config`), so that cargo compiles again the
/// units it holds for up to date.
pub fn host_generation(store_root: &Path, rustc_id: &str, backend_id: &str) -> String {
    match fs::read(host_log(store_root, rustc_id, backend_id)) {
        Ok(log) if !log.is_empty() => format!("1-{}", &sha256::hex_of(&log)[..16]),
        _ => "1".to_string(),
    }
}

/// What the wrapper keeps about the unit `inv` between two attempts, next
/// to the markers: `pending`, the markers written because rustc failed on
/// it, until it says whether LLVM's proc-macros do better; `cleared`, that
/// they did not.
fn host_state(ctx: &Ctx, inv: &Invocation, what: &str) -> PathBuf {
    let marker = llvm_only_marker(ctx, inv);
    marker.with_file_name(format!("host-{what}-{}", marker.file_name().unwrap_or_default().to_string_lossy()))
}

/// What giving proc-macros back to LLVM did.
#[derive(Default)]
struct Demotion {
    /// The crate names of the proc-macros that went back now.
    macros: Vec<String>,
    /// The names of the markers written now: theirs and their libraries'.
    markers: Vec<String>,
    /// One of them had gone back already, and is not compiled again yet:
    /// another failure of this build said so first.
    already: bool,
}

/// Gives the proc-macros `macros`, and every host library Forge compiled
/// for them, back to LLVM.
fn demote_host_macros(ctx: &Ctx, macros: &[HostRecord], reason: &str) -> Demotion {
    let dir = ctx.store_root.join("v1/llvm-only");
    let _ = fs::create_dir_all(&dir);
    let mut done = Demotion::default();
    let mut mark = |r: &HostRecord, reason: &str| {
        let marker = dir.join(&r.marker);
        let new = !marker.exists() && fs::write(&marker, format!("{}: {reason}\n", r.crate_name)).is_ok();
        if new {
            done.markers.push(r.marker.clone());
        }
        new
    };
    let mut log = String::new();
    let mut names = Vec::new();
    let mut already = false;
    let mut seen = std::collections::HashSet::new();
    for m in macros {
        if !mark(m, reason) {
            already |= dir.join(&m.marker).exists();
            continue;
        }
        log += &format!("{}\t{reason}\n", m.crate_name);
        names.push(m.crate_name.clone());
        // The libraries it links, and theirs: a record names the direct
        // ones.
        let mut queue = m.externs.clone();
        while let Some(artifact) = queue.pop() {
            if !seen.insert(artifact.clone()) {
                continue;
            }
            let Some(lib) = HostRecord::of_artifact(&artifact) else { continue };
            let why = format!("{HOST_LIB_REASON}`{}`", m.crate_name);
            if mark(&lib, &why) {
                log += &format!("{}\t{why}\n", lib.crate_name);
            }
            queue.extend(lib.externs);
        }
    }
    if !log.is_empty() {
        host_log_append(ctx, &log);
    }
    done.macros = names;
    done.already = already;
    done
}

/// The crates rustc says it cannot load, each with what it says.
fn unloadable_crates(stderr: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for what in ["can't find crate for `", "found invalid metadata files for crate `"] {
        for (at, _) in stderr.match_indices(what) {
            let name = &stderr[at + what.len()..];
            if let Some(end) = name.find('`')
                && !found.iter().any(|(n, _)| n == &name[..end])
            {
                found.push((name[..end].to_string(), format!("{what}{}`", &name[..end])));
            }
        }
    }
    found
}

/// The signals of a process that crashed (macOS numbers: the option is for
/// macOS hosts): SIGILL, SIGTRAP, SIGABRT, SIGFPE, SIGKILL (what the kernel
/// does to a process that runs code its signature does not cover), SIGBUS,
/// SIGSEGV, SIGSYS. Not the signals somebody sends to stop a build.
const CRASH_SIGNALS: [i32; 8] = [4, 5, 6, 8, 9, 10, 11, 12];

/// Did rustc die, or lose its mind, while it could still be running a
/// proc-macro? Macro expansion is over before the dep-info is written.
fn crashed_expanding(inv: &Invocation, exit: Exit, stderr: &str, started: SystemTime) -> bool {
    let crashed = exit.signal.is_some_and(|s| CRASH_SIGNALS.contains(&s))
        || stderr.contains("internal compiler error")
        || stderr.contains("the compiler unexpectedly panicked");
    let dep_info = inv.out_dir.join(format!("{}.d", inv.output_stem()));
    let expanded = stderr.contains("\"emit\":\"dep-info\"") || fs::metadata(dep_info).and_then(|md| md.modified()).is_ok_and(|t| t >= started);
    crashed && !expanded
}

/// rustc crashed on this unit while expanding macros, with proc-macros of
/// Forge's to load: is it worth running it again before anything is
/// blamed? Once is not evidence: something else can kill a process (the
/// system short of memory, somebody's `kill`), and such a death leaves
/// nothing that says which proc-macro was running, if any.
fn crash_to_confirm(ctx: &Ctx, inv: &Invocation, exit: Exit, stderr: &[u8], started: SystemTime) -> bool {
    ctx.host_macros
        && ctx.backend.is_some()
        && crashed_expanding(inv, exit, &String::from_utf8_lossy(stderr), started)
        && !host_state(ctx, inv, "pending").exists()
        && !host_state(ctx, inv, "cleared").exists()
        && !host_macros_in_reach(inv).is_empty()
}

fn how_it_died(exit: Exit) -> String {
    match exit.signal {
        Some(n) => format!("was killed by signal {n}"),
        None => "crashed".to_string(),
    }
}

/// rustc failed on a unit, in a build whose proc-macros Forge compiles
/// (`FORGE_HOST_MACROS`). If one of them may be to blame (see the module
/// doc), it goes back to LLVM with its host libraries, and the front-end,
/// told by the session log, runs cargo again. `own_marker` is this unit's
/// marker when Forge compiled it. Returns whether a proc-macro was blamed.
///
/// That much is a suspicion: the failure is one a broken proc-macro
/// causes, and rustc does not say more. What decides is the next attempt
/// on the same unit, with LLVM's proc-macros. It gets further (the unit
/// compiles, or fails on something else): the fallback is remembered, as
/// for a crate the backend cannot compile. It fails the same way: Forge
/// was not to blame, the markers are removed, and the unit is known to
/// fail by itself, until it compiles.
///
/// A proc-macro that panics, or whose output does not compile, is not
/// blamed at all: an LLVM-compiled one does the same for the same input,
/// and what rustc said is for the user. Only a note names the option then.
fn note_host_failure(ctx: &Ctx, inv: &Invocation, own_marker: Option<&Path>, exit: Exit, stderr: &[u8], started: SystemTime) -> bool {
    if !ctx.host_macros || ctx.backend.is_none() {
        return false;
    }
    let text = String::from_utf8_lossy(stderr);
    let one_line = |s: String| -> String {
        let s = s.replace(['\t', '\n', '\\'], " ");
        if s.chars().count() > 300 { s.chars().take(300).chain("...".chars()).collect() } else { s }
    };
    let reach = host_macros_in_reach(inv);
    // The failures a broken proc-macro causes, with the proc-macros that
    // may be the one. First: this unit is a proc-macro of Forge's, and the
    // linker refuses its objects, or the ones of its libraries.
    let proc_macro = inv.crate_types.contains(&"proc-macro");
    let link_error = text.lines().find(|l| l.contains("linking with `") && l.contains("` failed"));
    let unloadable = unloadable_crates(&text);
    // `kind`: what a second failure must be to be the same one (for a
    // crate rustc cannot load, of one of the same crates).
    let (kind, suspects, why): (String, Vec<HostRecord>, String) = if let Some(line) = link_error.filter(|_| proc_macro && inv.host_code(ctx)) {
        let said = json_string_field(line, "message").unwrap_or_else(|| line.trim().to_string());
        ("link".into(), own_marker.map(|m| HostRecord::of(inv, m)).into_iter().collect(), format!("did not link ({said})"))
    } else if !unloadable.is_empty() {
        // rustc names the crate it cannot load: by the name this crate
        // gives it (`--extern`), or by its own (a re-exported proc-macro).
        // (The text also holds the example of the error's explanation.)
        let names = |r: &HostRecord, name: &str| {
            let direct = |e: &Extern<'_>| e.spec.rsplit(':').next() == Some(name) && e.path.map(Path::new) == Some(r.artifact().as_path());
            r.crate_name == name || inv.externs.iter().any(direct)
        };
        let named: Vec<HostRecord> = reach.iter().filter(|r| unloadable.iter().any(|(name, _)| names(r, name))).cloned().collect();
        let said: Vec<&str> = unloadable.iter().filter(|(name, _)| reach.iter().any(|r| names(r, name))).map(|(_, said)| said.as_str()).collect();
        let crates: Vec<&str> = unloadable.iter().map(|(name, _)| name.as_str()).collect();
        (format!("load {}", crates.join(" ")), named, format!("could not be loaded by rustc ({}, compiling `{}`)", said.join(", "), inv.crate_name))
    } else if crashed_expanding(inv, exit, &text, started) {
        // rustc's own crash handler prints the stack, with the name of
        // each image cut at 35 characters: the proc-macros on it, or, when
        // nothing says which was running, all it could load.
        let image = |r: &HostRecord| format!("{}.{}", r.lib, std::env::consts::DLL_EXTENSION).chars().take(35).collect::<String>();
        let on_stack: Vec<HostRecord> = reach.iter().filter(|r| text.contains(&image(r))).cloned().collect();
        let why = format!("was loaded by a rustc that {}, twice, before macro expansion was over (compiling `{}`)", how_it_died(exit), inv.crate_name);
        ("crash".into(), if on_stack.is_empty() { reach.clone() } else { on_stack }, why)
    } else {
        // Not such a failure: with LLVM's proc-macros, if the last one
        // was, the unit got further.
        let _ = fs::remove_file(host_state(ctx, inv, "pending"));
        if ["proc macro panicked", "proc-macro derive panicked", "custom attribute panicked"].iter().any(|p| text.contains(p)) && !reach.is_empty() {
            let mut names: Vec<&str> = reach.iter().map(|r| r.crate_name.as_str()).collect();
            names.dedup();
            let more = names.len().saturating_sub(5);
            let list = names.iter().take(5).map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
            session_log(ctx, "hostnote", inv, 0, 0, &if more > 0 { format!("{list} and {more} more") } else { list });
        }
        return false;
    };
    let pending = host_state(ctx, inv, "pending");
    let cleared = host_state(ctx, inv, "cleared");
    if suspects.is_empty() {
        // Nothing of Forge's left to load. If this is the attempt with
        // LLVM's proc-macros, and the same failure, Forge's were not to
        // blame.
        if let Ok(text) = fs::read_to_string(&pending)
            && let Some((before, markers)) = text.split_once('\n')
            && same_failure(before, &kind)
        {
            let mut log = String::new();
            for marker in markers.lines().filter(|m| m.len() == 64 && m.bytes().all(|b| b.is_ascii_hexdigit())) {
                let _ = fs::remove_file(pending.with_file_name(marker));
                log += &format!("{marker}\tnot to blame for `{}`\n", inv.crate_name);
            }
            host_log_append(ctx, &log);
            let _ = fs::remove_file(&pending);
            let _ = fs::write(&cleared, "");
            session_log(ctx, "hostclear", inv, 0, 0, "");
        }
        return false;
    }
    if cleared.exists() {
        return false;
    }
    let reason = one_line(format!("{HOST_REASON}{why}"));
    let done = demote_host_macros(ctx, &suspects, &reason);
    if !done.markers.is_empty() {
        // The failure, then the markers it wrote; a later one adds its own.
        let mut text = fs::read_to_string(&pending).ok().filter(|t| t.contains('\n')).unwrap_or_else(|| format!("{kind}\n"));
        text += &(done.markers.join("\n") + "\n");
        let _ = fs::write(&pending, text);
    }
    for name in &done.macros {
        session_line(ctx, "fallback", name, 0, 0, &reason);
    }
    !done.macros.is_empty() || done.already
}

/// Is a failure of kind `now` the one that was `before` (see
/// [`note_host_failure`])? The same kind, and, for crates rustc cannot
/// load, one of the same crates.
fn same_failure(before: &str, now: &str) -> bool {
    match (before.strip_prefix("load "), now.strip_prefix("load ")) {
        (Some(before), Some(now)) => before.split(' ').any(|b| now.split(' ').any(|n| n == b)),
        _ => before == now,
    }
}

/// rustc failed on a unit: is code that Forge compiled to blame? First the
/// proc-macros the unit loads, then the unit itself.
fn note_failure(ctx: &Ctx, inv: &Invocation, marker: Option<&Path>, exit: Exit, stderr: &[u8], started: SystemTime) {
    if note_host_failure(ctx, inv, marker, exit, stderr, started) {
        return;
    }
    if let Some(marker) = marker {
        note_backend_failure(ctx, inv, marker, exit.code, stderr);
    }
}

struct Unit<'a> {
    /// Set when this unit is being compiled by Forge.
    llvm_only_marker: Option<&'a Path>,
    uses_forge: bool,
    ctx: &'a Ctx,
    inv: &'a Invocation<'a>,
    paths: &'a Paths,
    store: &'a Store,
    k1: String,
    complete: bool,
    /// `SDKROOT` for rustc (see [`link_step`]).
    sdkroot: Option<&'a str>,
    /// clippy-driver compiles this unit.
    clippy: bool,
}

impl Unit<'_> {
    /// Where a unit that printed `stderr` is stored.
    fn stored_under(&self, stderr: &str) -> Cow<'_, str> {
        if is_quiet(stderr) { Cow::Borrowed(&self.k1) } else { Cow::Owned(rendered_key(&self.k1, self.inv)) }
    }

    /// Restores the unit from `m`, found under `key`. On error nothing has
    /// been printed, and the caller compiles instead.
    fn restore(&self, key: &str, manifest: &Path, m: &Manifest) -> io::Result<()> {
        let stderr = String::from_utf8(self.store.read_replay(&m.stderr)?).map_err(io::Error::other)?;
        let stdout = if m.stdout.is_empty() { Vec::new() } else { self.store.read_replay(&m.stdout)? };
        let stderr = self.paths.expand_template(&stderr).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "unresolved path in diagnostics"))?;
        let template = m.depinfo.as_ref().map(|(_, sha)| {
            String::from_utf8(self.store.read_replay(sha)?).map_err(io::Error::other)
        }).transpose()?;
        let dep = template.as_deref().map(|text| {
            self.paths.depinfo_paths(text, true).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "ambiguous or unresolved dep-info path"))
        }).transpose()?;
        let bad = |rel: &str| rel.is_empty() || Path::new(rel).components().any(|c| !matches!(c, std::path::Component::Normal(_)));
        if m.outputs.iter().any(|o| bad(&o.rel)) || m.depinfo.as_ref().is_some_and(|(name, _)| bad(name)) {
            return Err(io::Error::other("bad path in manifest"));
        }
        if self.stored_under(&stderr) != key {
            return Err(io::Error::other("diagnostics rendered with unknown flags"));
        }
        let reported = reported_outputs(self.inv, &stderr).ok_or_else(|| io::Error::other("bad artifact path in manifest"))?;
        if reported.iter().any(|rel| m.outputs.iter().all(|o| o.rel != *rel)) {
            return Err(io::Error::other("a reported artifact is missing from the manifest"));
        }
        // Verify the exact clones or copies before publishing any output.
        let total_size = m.outputs.iter().fold(0u64, |total, o| total.saturating_add(o.size));
        let staged = if m.outputs.len() >= 2 && total_size >= 256 * 1024 {
            let n = m.outputs.len();
            let slots: Vec<std::sync::Mutex<Option<io::Result<store::StagedOutput>>>> =
                (0..n).map(|_| std::sync::Mutex::new(None)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let workers = n.min(4);
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        let mut scratch = Vec::new();
                        loop {
                            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if k >= n {
                                break;
                            }
                            let o = &m.outputs[k];
                            let res = self.store.stage_output(o, self.inv.out_dir.join(&o.rel), &mut scratch);
                            *slots[k].lock().unwrap() = Some(res);
                        }
                    });
                }
            });
            slots.into_iter().map(|slot| slot.into_inner().unwrap().unwrap()).collect::<io::Result<Vec<_>>>()?
        } else {
            let mut scratch = Vec::new();
            let mut staged = Vec::with_capacity(m.outputs.len());
            for o in &m.outputs {
                staged.push(self.store.stage_output(o, self.inv.out_dir.join(&o.rel), &mut scratch)?);
            }
            staged
        };
        let mut method = Method::Clone;
        for (o, staged) in m.outputs.iter().zip(staged) {
            let (dest, restored, md) = staged.publish_with_metadata()?;
            if restored == Method::Copy {
                method = Method::Copy;
            }
            // The stamp describes the verified staging file before rename.
            // If publication changes its ctime, extern_id will hash the file.
            let stamp = md.as_ref().and_then(extern_stamp);
            write_id_with_stamp(&dest, &self.k1, &o.sha, self.complete, stamp.as_deref());
        }
        if let (Some((name, _)), Some(text)) = (&m.depinfo, dep) {
            fs::write(self.inv.out_dir.join(name), text.as_bytes())?;
        }
        self.store.touch(manifest);
        self.store.log_stat("hit", total_size, m.compile_ms, method);
        session_log(self.ctx, "hit", self.inv, total_size, m.compile_ms, method.name());
        let _ = io::stdout().write_all(&stdout);
        let _ = io::stderr().write_all(stderr.as_bytes());
        Ok(())
    }

    /// Runs rustc, then records ids for the outputs and, unless `why_not`,
    /// stores them.
    fn compile(
        &self,
        compiler: &[String],
        args: &[String],
        extra: &[String],
        mut why_not: Option<&'static str>,
        prev_hashes: &HashMap<String, Option<HashedInput>>,
    ) -> i32 {
        let skip_outputs = why_not.is_some() && !self.inv.can_be_extern();
        let started = SystemTime::now();
        // NTFS and Linux coarse-clock filesystems (CLOCK_REALTIME_COARSE) can
        // timestamp a new output just before SystemTime::now(). Snapshot this
        // unit's names so such outputs still reach the manifest.
        #[cfg(any(windows, target_os = "linux"))]
        let before = (!skip_outputs).then(|| {
            collect_outputs(self.inv, UNIX_EPOCH, &HashSet::new(), None).ok().map(|files| {
                files.into_iter().map(|file| (file.path, file.modified)).collect::<HashMap<_, _>>()
            })
        }).flatten();
        #[cfg(not(any(windows, target_os = "linux")))]
        let before = None;
        let clock = Instant::now();
        let needle = memchr::memmem::Finder::new(self.paths.target_dir.as_bytes());
        #[cfg(windows)]
        let other_spellings = {
            let slash = self.paths.target_dir.replace('\\', "/");
            let wide = |s: &str| s.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
            [wide(&self.paths.target_dir), wide(&slash), slash.into_bytes()]
        };
        let check_leaks = |data: &[u8]| -> Option<&'static str> {
            let embeds_target = !self.paths.target_dir.is_empty() && needle.find(data).is_some();
            #[cfg(windows)]
            let embeds_target = embeds_target || other_spellings.iter().any(|n| contains(data, n));
            if embeds_target {
                Some("output embeds the target directory")
            } else if self.paths.workspace.as_ref().is_some_and(|ws| ws.leaks_into(data)) {
                Some("output embeds the workspace path")
            } else {
                None
            }
        };
        struct PipelinedMeta {
            sha: String,
            size: u64,
            stamp: String,
            read_started: SystemTime,
            leak: Option<&'static str>,
        }
        let pipelined: std::cell::RefCell<HashMap<PathBuf, PipelinedMeta>> = Default::default();
        // With pipelining, cargo starts the dependents as soon as it sees
        // the metadata: write its id BEFORE forwarding the line, then run
        // leak scanning AFTER forwarding so dependents start immediately.
        let before_line = |line: &[u8]| -> Option<(PathBuf, Vec<u8>, String, String, SystemTime)> {
            if skip_outputs {
                return None;
            }
            if contains(line, b"\"emit\":\"metadata\"")
                && let Some(path) = std::str::from_utf8(line).ok().and_then(reported_artifact)
            {
                let read_started = SystemTime::now();
                let Ok((data, stamp)) = read_with_stamp(&path) else { return None };
                let sha = sha256::hex_of(&data);
                write_id_with_stamp(&path, &self.k1, &sha, self.complete, stamp.as_deref());
                return stamp.map(|stamp| (path, data, sha, stamp, read_started));
            }
            None
        };
        let after_line = |pending: Option<(PathBuf, Vec<u8>, String, String, SystemTime)>| {
            if let Some((path, data, sha, stamp, read_started)) = pending {
                let leak = if why_not.is_none() { check_leaks(&data) } else { None };
                pipelined.borrow_mut().insert(path, PipelinedMeta { sha, size: data.len() as u64, stamp, read_started, leak });
            }
        };
        let bootstrap = self.uses_forge && self.ctx.rustc_bootstrap;
        let mut run = run_rustc(compiler, args, extra, self.sdkroot, bootstrap, Some(self.paths), &before_line, &after_line);
        if let Ok((exit, stderr, _)) = &run
            && crash_to_confirm(self.ctx, self.inv, *exit, stderr, started)
        {
            let first = *exit;
            pipelined.borrow_mut().clear();
            run = run_rustc(compiler, args, extra, self.sdkroot, bootstrap, Some(self.paths), &before_line, &after_line);
            if run.as_ref().is_ok_and(|r| r.0.code == Some(0)) {
                session_log(self.ctx, "hostretry", self.inv, 0, 0, &how_it_died(first));
            }
        }
        let (exit, stderr_all, stdout_all) = match run {
            Ok(r) => r,
            Err(e) => {
                eprintln!("forge: cannot run {}: {e}", compiler[0]);
                return 1;
            }
        };
        if exit.code != Some(0) {
            note_failure(self.ctx, self.inv, self.llvm_only_marker, exit, &stderr_all, started);
            return exit.code.unwrap_or(1);
        }
        let ms = clock.elapsed().as_millis() as u64;
        if self.paths.remapped().next().is_some() {
            let path = self.inv.out_dir.join(format!("{}.d", self.inv.output_stem()));
            if let Ok(text) = fs::read_to_string(&path)
                && self.paths.remapped().any(|(dir, _)| text.contains(dir))
                && let Err(e) = fs::write(&path, self.paths.unmap_depinfo(&text))
            {
                eprintln!("forge: cannot write {}: {e}", path.display());
                return 1;
            }
        }
        if let Some(reason) = why_not && skip_outputs {
            session_log(self.ctx, "miss", self.inv, 0, ms, reason);
            return 0;
        }
        let reported = reported_outputs(self.inv, &String::from_utf8_lossy(&stderr_all));
        if reported.is_none() {
            why_not = why_not.or(Some("output outside the output directory"));
        }
        let reported = reported.unwrap_or_default();
        let outputs = match collect_outputs(self.inv, started, &reported, before.as_ref()) {
            Ok(o) => o,
            Err(_) => {
                session_log(self.ctx, "miss", self.inv, 0, ms, "unreadable outputs");
                return 0;
            }
        };
        // Hash the outputs: for their ids, and for the store.
        let output_count = outputs.len();
        if reported.iter().any(|rel| outputs.iter().all(|o| o.rel != *rel)) {
            why_not = why_not.or(Some("a reported artifact is missing"));
        }
        let mut recorded = Vec::with_capacity(output_count);
        let mut bytes = 0;
        let mut pipelined = pipelined.into_inner();
        let need_leak_check = why_not.is_none();
        let mut pending_outputs = Vec::new();
        for OutputFile { rel, path, exec, .. } in outputs {
            if let Some(meta) = pipelined.remove(&path)
                && let Ok(md) = fs::metadata(&path)
                && store::settled(&md, meta.read_started)
                && extern_stamp(&md).as_deref() == Some(meta.stamp.as_str())
            {
                if why_not.is_none() {
                    why_not = meta.leak;
                }
                bytes += meta.size;
                recorded.push((path, Output { rel, sha: meta.sha, size: meta.size, exec }));
                continue;
            }
            pending_outputs.push((rel, path, exec));
        }
        let process_output = |(rel, path, exec): (String, PathBuf, bool)| -> Option<(PathBuf, Output, Option<&'static str>)> {
            let (data, stamp) = read_with_stamp(&path).ok()?;
            let sha = sha256::hex_of(&data);
            write_id_with_stamp(&path, &self.k1, &sha, self.complete, stamp.as_deref());
            let size = data.len() as u64;
            let leak = if need_leak_check {
                // A compressed IR body can still name the old target directory.
                // Its content address covers the exact on-disk bytes.
                let data = if path.extension().is_some_and(|ext| ext == "forge-lto") {
                    forge::ir::sidecar::decode(data).ok()?
                } else {
                    data
                };
                check_leaks(&data)
            } else {
                None
            };
            Some((path, Output { rel, sha, size, exec }, leak))
        };
        let workers = pending_outputs.len().min(4);
        for (path, out, leak) in parallel_map(pending_outputs, workers, process_output, |_| false).into_iter().flatten().flatten() {
            if why_not.is_none() {
                why_not = leak;
            }
            bytes += out.size;
            recorded.push((path, out));
        }
        if recorded.len() != output_count {
            why_not = why_not.or(Some("unreadable outputs"));
        }
        let stored = match why_not {
            Some(reason) => Err(reason),
            None => self.put(started, ms, recorded, &stderr_all, &stdout_all, prev_hashes),
        };
        match stored {
            Ok((method, shared)) => {
                self.store.log_stat("put", bytes, ms, method);
                session_log(self.ctx, "miss", self.inv, bytes, ms, if shared { "stored" } else { "stored for this checkout only" });
            }
            Err(why) => session_log(self.ctx, "miss", self.inv, bytes, ms, why),
        }
        0
    }

    /// How the unit was stored, and whether other checkouts of the workspace
    /// can use it.
    fn put(
        &self,
        started: SystemTime,
        ms: u64,
        outputs: Vec<(PathBuf, Output)>,
        stderr: &[u8],
        stdout: &[u8],
        prev_hashes: &HashMap<String, Option<HashedInput>>,
    ) -> Result<(Method, bool), &'static str> {
        let dep_name = format!("{}.d", self.inv.output_stem());
        let dep_text = fs::read_to_string(self.inv.out_dir.join(&dep_name)).map_err(|_| "no dep-info")?;
        let (files, env_deps) = parse_depinfo(&dep_text);
        let hash_one_source = |file: &Cow<'_, str>| -> Result<(String, String), &'static str> {
            let stored = self.paths.norm_input(file);
            let real = self.paths.resolve_input(&stored).ok_or("unresolvable source path")?;
            let md = fs::metadata(&real).map_err(|_| "missing source file")?;
            // A file written while rustc ran may not be what rustc read.
            if md.modified().map_or(true, |t| t >= started) {
                return Err("source changed during the build");
            }
            if let Some(Some(cached)) = prev_hashes.get(stored.as_ref())
                && let Some(cached_stamp) = cached.stamp.as_deref()
                && store::settled(&md, cached.read_started)
                && extern_stamp(&md).as_deref() == Some(cached_stamp)
                && (!self.clippy || cached.cargo_lint.is_some())
            {
                if self.clippy && cached.cargo_lint == Some(true) {
                    return Err(CARGO_LINTS);
                }
                let stored = match stored {
                    Cow::Borrowed(_) => file.as_ref().to_owned(),
                    Cow::Owned(s) => s,
                };
                return Ok((stored, cached.sha.clone()));
            }
            let data = fs::read(&real).map_err(|_| "unreadable source file")?;
            if self.clippy && names_cargo_lint(&data) {
                return Err(CARGO_LINTS);
            }
            let sha = sha256::hex_of(&data);
            let stored = match stored {
                Cow::Borrowed(_) => file.as_ref().to_owned(),
                Cow::Owned(s) => s,
            };
            Ok((stored, sha))
        };
        // Hashing pays for its threads from 16 files on; the first failure
        // stops the rest.
        let workers = if files.len() >= 16 { files.len().div_ceil(8).min(4) } else { 1 };
        let inputs = parallel_map(files.iter().collect(), workers, hash_one_source, Result::is_err)
            .into_iter()
            .flatten()
            .collect::<Result<Vec<_>, _>>()?;
        // OUT_DIR is in the key by content, not by path.
        let mut env: Vec<_> = env_deps.into_iter().filter(|(k, _)| k != "OUT_DIR").map(|(k, v)| {
            (k, v.map(|v| match self.paths.norm(&v) { Cow::Borrowed(_) => v, Cow::Owned(s) => s }))
        }).collect();
        let mut shared = true;
        if let Some(ws) = &self.paths.workspace {
            // A variable's value is never normalized here: a unit that read
            // one of these only matches where the value is the same.
            const CHECKOUT: [&str; 2] = ["CARGO_MANIFEST_DIR", "CARGO_MANIFEST_PATH"];
            let read = env.iter().any(|(k, v)| CHECKOUT.contains(&k.as_str()) && v.is_some());
            shared = !read && !self.inv.loads_manifest_reader();
            if !shared && !env.iter().any(|(k, _)| k == CHECKOUT[0]) {
                env.push((CHECKOUT[0].to_owned(), Some(ws.manifest_dir.clone())));
            }
        }
        let k2 = level2_key(&self.k1, &inputs, &env);
        let key = self.stored_under(std::str::from_utf8(stderr).map_err(|_| "non-UTF-8 diagnostics")?);
        let io = |_| "store write failed";
        let stderr = self.paths.to_template(std::str::from_utf8(stderr).map_err(|_| "non-UTF-8 diagnostics")?).ok_or("unrelocatable diagnostics")?;
        let dep = self.paths.depinfo_paths(&dep_text, false).ok_or("unrelocatable dep-info")?;
        if let Some(ws) = &self.paths.workspace
            && [stderr.as_bytes(), dep.as_bytes(), stdout].iter().any(|text| ws.leaks_into(text))
        {
            return Err("messages or dep-info embed the workspace path");
        }
        let mut method = Method::Clone;
        for (path, o) in &outputs {
            if self.store.ingest_file(path, &o.sha).map_err(io)? == Method::Copy {
                method = Method::Copy;
            }
        }
        let m = Manifest {
            crate_name: self.inv.crate_name.to_owned(),
            created: store::now_secs(),
            compile_ms: ms,
            inputs,
            env,
            outputs: outputs.into_iter().map(|(_, o)| o).collect(),
            depinfo: Some((dep_name, self.store.ingest_replay(dep.as_bytes()).map_err(io)?)),
            stderr: self.store.ingest_replay(stderr.as_bytes()).map_err(io)?,
            stdout: if stdout.is_empty() { String::new() } else { self.store.ingest_replay(stdout).map_err(io)? },
        };
        self.store.write_manifest(&key, &k2, &m).map_err(io)?;
        Ok((method, shared))
    }
}

/// A crate of the standard library's build (`cargo -Zbuild-std` passes
/// `-Z force-unstable-if-unmarked` to those, and to nothing else).
fn is_sysroot_crate(args: &[String]) -> bool {
    args.windows(2).any(|w| w[0] == "-Z" && same_flag_name(&w[1], "force-unstable-if-unmarked"))
        || args.iter().any(|a| a.strip_prefix("-Z").is_some_and(|v| same_flag_name(v, "force-unstable-if-unmarked")))
}

/// `<sysroot>/lib/rustlib/src/rust` when the crate's root source is in it
/// (the `rust-src` component, which `-Zbuild-std` builds from).
fn rust_src_root(args: &[String]) -> Option<&str> {
    args.iter().filter(|a| a.ends_with(".rs")).find_map(|a| {
        ["/lib/rustlib/src/rust/library/", "\\lib\\rustlib\\src\\rust\\library\\"]
            .iter()
            .find_map(|marker| a.find(marker).map(|at| &a[..at + "/lib/rustlib/src/rust".len()]))
    })
}

/// Is standard input the null device (nothing to read)?
#[cfg(windows)]
fn stdin_is_null() -> bool {
    use std::os::windows::io::AsRawHandle;
    windows_null_handle(io::stdin().as_raw_handle())
}

#[cfg(windows)]
fn windows_null_handle(handle: std::os::windows::io::RawHandle) -> bool {
    use std::ffi::c_void;
    // GetFileType also identifies consoles and serial ports as character
    // devices. Query the existing handle's object name without reading it.
    #[link(name = "kernel32")]
    unsafe extern "system" { fn GetFileType(handle: *mut c_void) -> u32; }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQueryObject(handle: *mut c_void, class: i32, info: *mut c_void, len: u32, returned: *mut u32) -> i32;
    }
    const FILE_TYPE_CHAR: u32 = 2;
    const OBJECT_NAME_INFORMATION: i32 = 1;
    // OBJECT_NAME_INFORMATION starts with a UNICODE_STRING, followed by
    // the UTF-16 name. A longer name cannot match and the query may fail.
    #[repr(C)]
    struct Name {
        len: u16,
        capacity: u16,
        buffer: *const u16,
        text: [u16; 13],
    }
    let mut name = Name { len: 0, capacity: 0, buffer: std::ptr::null(), text: [0; 13] };
    // The synchronous call writes into this aligned buffer. Compare only
    // when the returned string designates the inline storage we provided.
    unsafe {
        GetFileType(handle) == FILE_TYPE_CHAR
            && NtQueryObject(handle, OBJECT_NAME_INFORMATION, (&raw mut name).cast(), size_of::<Name>() as u32, std::ptr::null_mut()) == 0
            && name.buffer == name.text.as_ptr()
            && name.len == 24
            && name.text[..12].iter().copied().eq(r"\Device\Null".encode_utf16())
    }
}

#[cfg(unix)]
fn stdin_is_null() -> bool {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    match (fs::metadata("/dev/fd/0"), fs::metadata("/dev/null")) {
        (Ok(a), Ok(b)) => a.file_type().is_char_device() && a.rdev() == b.rdev(),
        _ => false,
    }
}

/// The key of a question to rustc ([`probe`]), or `None` if `args` is not
/// one whose answer only depends on what the key holds.
fn probe_key(ctx: &Ctx, rustc: &str, args: &[String], env: impl Iterator<Item = (String, String)>) -> Option<String> {
    let version = matches!(args, [a] if a == "-vV");
    // `rustc - --crate-name ___ --print=file-names --print=cfg ...
    // [--target T] [RUSTFLAGS]`: the crate is the (empty) standard input.
    let mut target_info = args.first().is_some_and(|a| a == "-");
    let mut prints = false;
    let mut i = 1;
    while target_info && i < args.len() {
        let a = args[i].as_str();
        i += 1;
        // A print request may write to a named output file. Cargo only asks
        // for these stdout answers on an empty input.
        if a == "--print" || a.starts_with("--print=") {
            let value = a.strip_prefix("--print=").or_else(|| {
                let value = args.get(i)?;
                i += 1;
                Some(value.as_str())
            });
            target_info = matches!(value, Some("file-names" | "sysroot" | "split-debuginfo" | "crate-name" | "cfg"));
            prints = true;
            continue;
        }
        // Profiling and other unstable options can produce files or
        // per-invocation diagnostics even for a --print-only command.
        if let Some(option) = a.strip_prefix("-Z") {
            let option = if option.is_empty() {
                let value = args.get(i)?;
                i += 1;
                value.as_str()
            } else {
                option
            };
            target_info = matches!(option.split('=').next(), Some("threads" | "unstable-options"));
            continue;
        }
        let two = matches!(a, "--crate-name" | "--crate-type" | "--target" | "--cfg" | "--check-cfg" | "-C");
        let one = ["--crate-type=", "--target=", "--cfg=", "--check-cfg=", "-C", "-W", "-A"].iter().any(|p| a.starts_with(p));
        if two && i < args.len() {
            i += 1;
        } else if !one {
            target_info = false;
        }
    }
    // `-C target-cpu=native` asks about this machine, and the answers may
    // be on a disk that several machines share.
    if !(version || (target_info && prints)) || args.iter().any(|a| a.contains("native")) {
        return None;
    }
    let mut h = Sha256::new();
    h.field("forge-probe-v1");
    h.field(&ctx.rustc_id);
    h.field(rustc);
    h.field(fs::metadata(rustc).ok().map(|md| stamp(&md)).unwrap_or_default());
    for a in args {
        h.field(a);
        // A target specification, a codegen backend: files named by an
        // argument are part of the question.
        for file in mentioned_files(a, Path::new(".")) {
            h.field(file_sha(&file)?);
        }
    }
    // What rustc itself reads from the environment (`RUSTC_BOOTSTRAP`,
    // ...). Target specifications found through `RUST_TARGET_PATH` are
    // files no argument names.
    #[cfg(windows)]
    let env = env.map(|(mut name, value)| {
        name.make_ascii_uppercase();
        (name, value)
    });
    let env: BTreeMap<String, String> = env.filter(|(k, _)| k.starts_with("RUST") || k.ends_with("_DEPLOYMENT_TARGET")).collect();
    if env.contains_key("RUST_TARGET_PATH") {
        return None;
    }
    for (k, v) in &env {
        h.field(k);
        h.field(v);
    }
    Some(h.hex())
}

/// The cache record is a decimal stdout length, newline, stdout, stderr.
fn probe_streams(record: &[u8]) -> Option<(&[u8], &[u8])> {
    let newline = record.iter().position(|&b| b == b'\n')?;
    let length = std::str::from_utf8(&record[..newline]).ok()?.parse().ok()?;
    record[newline + 1..].split_at_checked(length)
}

/// In a new target directory, before it compiles anything, cargo asks
/// rustc four questions, one after the other: its version (`-vV`, twice)
/// and what the host and the target are like (`--print=cfg` and others):
/// 80 ms of rustc start-ups at the head of every cold build. The answers
/// only depend on the compiler, the arguments and a few environment
/// variables: they are kept next to the front-end's own copy of
/// `rustc -vV` (`$FORGE_HOME/cache`, not the store: they are facts about
/// the toolchain, not build products), and given from there.
/// `FORGE_NO_PROBE_CACHE=1` asks rustc every time.
/// Returns the exit code if this was such a question.
fn probe(ctx: &Ctx, rustc: &str, args: &[String]) -> Option<i32> {
    if !matches!(args.first().map(String::as_str), Some("-vV" | "-")) {
        return None;
    }
    if std::env::var_os("FORGE_NO_PROBE_CACHE").is_some_and(|v| !v.is_empty() && v != "0") {
        return None;
    }
    let key = probe_key(ctx, rustc, args, std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?))))?;
    // The crate of a `--print` question is standard input: only the empty
    // one is known.
    if args[0] == "-" && !stdin_is_null() {
        return None;
    }
    let dir = store::forge_home().join("cache");
    let file = dir.join(format!("probe-{}", &key[..32]));
    if let Ok(data) = fs::read(&file)
        && let Some((stdout, stderr)) = probe_streams(&data)
    {
        let _ = io::stdout().write_all(stdout);
        let _ = io::stderr().write_all(stderr);
        return Some(0);
    }
    let out = Command::new(rustc).args(args).stdin(Stdio::null()).output().ok()?;
    if out.status.success() {
        let mut data = format!("{}\n", out.stdout.len()).into_bytes();
        data.extend_from_slice(&out.stdout);
        data.extend_from_slice(&out.stderr);
        let tmp = dir.join(format!("probe-{}.tmp{}", &key[..32], std::process::id()));
        if fs::create_dir_all(&dir).is_ok() && fs::write(&tmp, data).is_ok() {
            let _ = fs::rename(&tmp, &file);
        }
    }
    let _ = io::stdout().write_all(&out.stdout);
    let _ = io::stderr().write_all(&out.stderr);
    Some(out.status.code().unwrap_or(1))
}

/// Entry point: `args` is `<rustc> <rustc args...>` or
/// `<clippy-driver> <rustc> <rustc args...>`, as cargo runs a
/// `RUSTC_WRAPPER`. Returns the exit code.
pub fn run(args: &[String]) -> i32 {
    let Some((compiler, rargs)) = split_compiler(args) else { return 2 };
    let Some(ctx) = Ctx::from_env() else { return exec_plain(compiler, rargs, &[], None, false) };
    // What clippy-driver answers also depends on the driver.
    if !is_clippy_driver(&compiler[0])
        && let Some(code) = probe(&ctx, &compiler[0], rargs)
    {
        return code;
    }
    // Cargo retries long rustc commands as a single @file (one UTF-8
    // argument per line). Inspect the same arguments for routing and
    // store keys, but keep the short command line when launching rustc.
    // In particular, bypassing the wrapper here leaves LLVM linking stubs.
    let file_args;
    let expanded = if let [arg] = rargs && let Some(path) = arg.strip_prefix('@') {
        let Ok(text) = fs::read_to_string(path) else { return exec_plain(compiler, rargs, &[], None, false) };
        file_args = text.lines().map(str::to_owned).collect::<Vec<_>>();
        &file_args
    } else {
        rargs
    };
    let Some(mut inv) = Invocation::parse(expanded.iter().map(String::as_str)) else { return exec_plain(compiler, rargs, &[], None, false) };
    // The flag goes, not cargo's setting (`CARGO_INCREMENTAL=0`): that one is
    // in cargo's fingerprints, and the next build would compile every
    // workspace crate again. (Arguments in a file stay as they are.)
    // Keep `-C incremental` only when the unit is already blocked from store
    // caching so storable crates (including binaries) populate and hit the
    // store across checkouts.
    let whole_args;
    let rargs = if ctx.cold && !ctx.no_store && inv.uncacheable == Some("incremental") && std::ptr::eq(expanded, rargs)
        && inv.strip_cold_incremental(std::env::var_os("LIB").as_deref())
        && !std::env::vars_os().any(|(k, v)| asks_for_incremental(&k.to_string_lossy(), &v.to_string_lossy()))
        && let Some(args) = without_cargo_incremental(rargs, inv.out_dir)
    {
        inv.uncacheable = None;
        whole_args = args;
        &whole_args[..]
    } else {
        rargs
    };

    let depinfo = inv.emit.contains(&"dep-info").then(|| inv.out_dir.join(format!("{}.d", inv.output_stem())));
    let apple = inv.target.map_or(cfg!(target_vendor = "apple"), |t| t.contains("-apple-"));
    // `forge timings`: one line per unit, written when it is done.
    let timed = crate::timings::enabled().then(|| {
        let target = inv.target.map_or_else(|| ctx.host.clone(), str::to_string);
        (crate::timings::now_us(), inv.crate_name.to_string(), target, inv.crate_types.join(","))
    });
    let code = run_invocation(ctx, inv, compiler, rargs, expanded);
    if let Some((start, name, target, types)) = timed {
        crate::timings::record_unit(&name, &target, &types, start);
    }
    if code == 0 && let Some(path) = depinfo {
        let mut deps = vec![("__FORGE_CONFIG_ID", std::env::var("__FORGE_CONFIG_ID").ok())];
        if apple {
            deps.extend(APPLE_TOOL_ENV.iter().map(|&k| (k, std::env::var(k).ok())));
        }
        // Clippy reads it, and does not say so as it does for its other
        // variables.
        if is_clippy_driver(&compiler[0]) {
            const NAME: &str = "CLIPPY_DISABLE_DOCS_LINKS";
            deps.push((NAME, std::env::var(NAME).ok()));
        }
        if let Err(e) = record_config_dependencies(&path, &deps) {
            eprintln!("forge: cannot record compiler configuration in {}: {e}", path.display());
            return 1;
        }
    }
    code
}

/// Does this environment variable hold flags of the user's with an
/// incremental directory?
fn asks_for_incremental(name: &str, value: &str) -> bool {
    name.ends_with("RUSTFLAGS") && value.contains("incremental=")
}

/// The arguments without cargo's `-C incremental=<dir>`, which names
/// `incremental` in the profile's directory. `None` if that is not the one
/// directory they name: the user chose another.
fn without_cargo_incremental(args: &[String], out_dir: &Path) -> Option<Vec<String>> {
    let mut out = Vec::with_capacity(args.len());
    let mut found = 0;
    let mut args = args.iter().peekable();
    while let Some(arg) = args.next() {
        let inline = arg.strip_prefix("-Cincremental=").or_else(|| arg.strip_prefix("--codegen=incremental="));
        let separate = (arg == "-C" || arg == "--codegen").then(|| args.peek()?.strip_prefix("incremental=")).flatten();
        let Some(dir) = inline.or(separate).map(Path::new) else {
            out.push(arg.clone());
            continue;
        };
        if inline.is_some() || dir.file_name()? != "incremental" || !out_dir.starts_with(dir.parent()?) {
            return None;
        }
        args.next();
        found += 1;
    }
    (found == 1).then_some(out)
}

/// Cargo reads these comments after the wrapper returns. Add them after
/// either compilation or restore, and also when the store is disabled.
/// The store's key already contains these settings; its cached dep-info
/// need not retain the digest of the invocation that populated it.
fn record_config_dependencies(path: &Path, deps: &[(&str, Option<String>)]) -> io::Result<()> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let mut out = String::with_capacity(text.len() + 256);
    for line in text.lines() {
        if let Some(dep) = line.strip_prefix("# env-dep:") {
            let name = dep.split('=').next().unwrap_or(dep);
            if deps.iter().any(|(k, _)| *k == name) {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    for (name, value) in deps {
        out.push_str("# env-dep:");
        out.push_str(name);
        if let Some(value) = value {
            out.push('=');
            out.push_str(&value.replace('\\', "\\\\").replace('\n', "\\n").replace('\r', "\\r"));
        }
        out.push('\n');
    }
    fs::write(path, out)
}

fn run_invocation(ctx: Ctx, inv: Invocation, compiler: &[String], rargs: &[String], expanded: &[String]) -> i32 {
    let explicit_backend = inv.has_explicit_codegen_backend();
    let marker = inv.uses_forge(&ctx).then(|| llvm_only_marker(&ctx, &inv));
    let uses_forge = marker.as_ref().is_some_and(|m| !m.exists());
    crate::timings::note_backend(uses_forge);
    if let Some(m) = marker.as_ref().filter(|_| !uses_forge) {
        // An earlier build gave up on this unit: the front-end says so in
        // every build that has it, a program is not all Forge's code.
        session_log(&ctx, "llvm", &inv, 0, 0, &marker_reason(m));
    }
    // Another backend links this unit, and cannot make the native code its
    // dependencies left to the link (see `Invocation::deferred_side`):
    // the front-end runs cargo again, the libraries compiled whole.
    if !uses_forge && ctx.backend.is_some() && inv.llvm_link_needs_whole_libraries(marker.is_some() || explicit_backend) {
        session_log(&ctx, "eager", &inv, 0, 0, "");
        let backend = if explicit_backend { "the selected backend" } else { "LLVM" };
        eprintln!("forge: `{}` is linked by {backend}: compiling its dependencies' native code first", inv.crate_name);
        return 101;
    }
    let marker = marker.filter(|_| uses_forge);
    // Rustc does not manage Forge sidecars. In particular an LLVM compile
    // or a store hit with no sidecar must retire the previous producer's IR.
    if inv.crate_types.iter().any(|t| matches!(*t, "lib" | "rlib")) && inv.emit.contains(&"link") {
        let path = inv.out_dir.join(format!("lib{}.forge-lto", inv.output_stem()));
        if let Err(e) = fs::remove_file(&path) && e.kind() != io::ErrorKind::NotFound {
            eprintln!("forge: cannot remove {}: {e}", path.display());
            return 1;
        }
    }
    let code = run_unit(&ctx, &inv, compiler, rargs, expanded, marker.as_deref());
    if code == 0 {
        host_unit_done(&ctx, &inv, marker.as_deref());
    }
    code
}

/// The `-Zthreads` to add for the front-end's `threads`, given the unit's own
/// arguments. rustc refuses `-Zthreads` next to `--jobs-frontend` (the user's
/// choice then stands) and above `--jobs` / `-j` (it is lowered to that).
fn frontend_threads_arg(threads: &str, args: &[String]) -> Option<String> {
    let mut limit = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let jobs = match arg.as_str() {
            "--jobs-frontend" => return None,
            a if a.starts_with("--jobs-frontend=") => return None,
            "--jobs" | "-j" => iter.next().map(String::as_str),
            a => a.strip_prefix("--jobs=").or_else(|| a.strip_prefix("-j")),
        };
        if let Some(jobs) = jobs {
            // A value rustc reads otherwise (not a number of threads) is left to it.
            limit = Some(jobs.parse::<usize>().ok()?);
        }
    }
    let threads = match (threads.parse::<usize>(), limit) {
        (Ok(n), Some(limit)) => n.min(limit),
        _ if limit.is_some() => return None,
        _ => return Some(format!("-Zthreads={threads}")),
    };
    (threads > 1).then(|| format!("-Zthreads={threads}"))
}

/// Compiles the unit, or takes it from the store. `marker`: Forge compiles
/// it, and this is where to note that it cannot.
fn run_unit(ctx: &Ctx, inv: &Invocation, compiler: &[String], rargs: &[String], expanded: &[String], marker: Option<&Path>) -> i32 {
    let uses_forge = marker.is_some();
    let env: BTreeMap<_, _> = if ctx.no_store {
        BTreeMap::new()
    } else {
        std::env::vars_os().filter_map(|(k, v)| {
            let k = k.into_string().ok().filter(|k| tracks_env(k))?;
            Some((k, v.into_string().ok()?))
        }).collect()
    };
    let mut extra = Vec::new();
    // This stays in K1. rustc calls the option UNTRACKED (its own
    // incremental state survives a change), but the outputs are equivalent,
    // not identical: of the 83 artifacts of a release build of forge-tool,
    // 64 differ between one thread and four, with Forge and with LLVM (two
    // builds with the same number are identical). An id of the store stands
    // for bytes, so a stored unit is only given to builds that asked for
    // the same front-end. Cargo's fingerprint does not have the option
    // (`front::compilation_config`): what a target directory holds stays
    // valid when the mode changes.
    let codegen = inv.emit.iter().any(|e| !matches!(*e, "dep-info" | "metadata"));
    let threads = if uses_forge || !codegen { &ctx.threads } else { &ctx.llvm_threads };
    let clippy = is_clippy_driver(&compiler[0]);
    // Clippy is not tested with the parallel frontend.
    if let Some(n) = threads.as_deref().filter(|_| !clippy).and_then(|n| frontend_threads_arg(n, expanded)) {
        extra.push(n);
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    let target_dir = find_target_dir(inv.out_dir).map(|p| p.to_string_lossy().into_owned());
    // Clippy's keys name the checkout, and its lints look at the real paths.
    let workspace = if ctx.no_store || clippy { None } else { Workspace::of(ctx, inv, &cwd, env.get("CARGO_MANIFEST_DIR").map(String::as_str)) };
    // Inside the target directory, the paths are the target's.
    let workspace = workspace.filter(|ws| target_dir.as_ref().is_some_and(|t| !ws.spellings().any(|(root, _)| Path::new(root).starts_with(t))));
    let cwd = cwd.to_string_lossy().into_owned();
    let workspace_remap: Vec<String> = workspace.iter().flat_map(Workspace::remap_args).collect();
    // Generated sources are included by absolute path. Remapping the build
    // script's OUT_DIR keeps that path out of the outputs of dependencies,
    // so they can be shared. The same for a member of a workspace that is
    // shared between checkouts, wherever its target directory is (the key
    // does not say); any other member keeps real paths, and is simply not
    // shared if the path leaks.
    let build_out = env.get("OUT_DIR").map(|real| (real.clone(), format!("/forge-out-dir/{}", inv.crate_name)));
    let remap = !ctx.no_store && (workspace.is_some() || !env.contains_key("CARGO_PRIMARY_PACKAGE"));
    // CodeView names each object file by its full path (`S_OBJNAME`), and
    // rustc writes it to the unit's output directory, in the target
    // directory: on MSVC that alone kept the units of a build with debug
    // info out of the store. Name the objects as if from a fixed directory.
    // (rustc applies the last mapping that matches: an `OUT_DIR` below
    // the output directory keeps its own, given after this one.)
    if let Some(remapped) = msvc_object_dir_remap(inv, remap) {
        extra.push(remapped);
    }
    // Preserve rustc's existing path mapping for builds under a spaced path.
    if let (Some((real, remapped)), true) = (&build_out, remap)
        && template_safe_path(real) && (workspace.is_some() || !real.contains(' '))
    {
        extra.push(format!("--remap-path-prefix={real}={remapped}"));
    }
    // The standard library of `-Zbuild-std` names its sources where the
    // toolchain is installed (in panic locations, `file!()`): the prebuilt
    // one says `/rustc/<commit>/library`. Say the same, so that no home
    // directory is written into the program and the store shares the
    // crates between users.
    if is_sysroot_crate(expanded)
        && let Some(src) = rust_src_root(expanded)
        && let Some(commit) = std::env::var("__FORGE_RUSTC_COMMIT").ok().filter(|c| !c.is_empty())
    {
        extra.push(format!("--remap-path-prefix={src}=/rustc/{commit}"));
    }
    // A dylib records its own path as its install name. rustc loads a
    // proc-macro by path and nothing links against it, so give it a fixed
    // name: the same proc-macro is then byte-identical in every project.
    if inv.crate_types.contains(&"proc-macro") && cfg!(target_os = "macos") && !ctx.no_store {
        extra.push(format!("-Clink-arg=-Wl,-install_name,@rpath/lib{}.dylib", inv.output_stem()));
    }
    // The standard library (`-Zbuild-std`; cargo marks its crates) at -O2
    // when Forge compiles it: what stays in its objects is mostly cold
    // (the backtrace symbolizer), and Forge's -O3 inlining makes that 7%
    // more text for the whole binary and 1.5% more cycles than its -O2
    // (synbench and realworld). Generic code is compiled by its users.
    let sysroot = uses_forge && is_sysroot_crate(expanded);
    if sysroot
        && inv.hashed.iter().any(|(flag, val)| {
            matches!(*flag, "-C" | "--codegen")
                && val.split_once('=').is_some_and(|(k, v)| same_flag_name(k, "opt-level") && v == "3")
        })
    {
        extra.push("-Copt-level=2".to_string());
    }
    default_cross_linker(ctx, inv, &mut extra);
    let mut hashed_extra = extra.clone();
    // Apple's linker embeds the absolute path of every input object in the
    // final binary as an N_OSO stab (the debug map Mach-O uses to point at
    // the `.o` files rustc produced). Those paths are rooted at the target
    // directory, so a debug binary is otherwise not portable. Tell the
    // linker to strip the target directory prefix from every OSO entry;
    // the option is ignored by rustc when no linker is invoked (rlib and
    // rmeta), and the prefix itself is not part of the key: a stored unit
    // stays reusable from another checkout's target directory.
    if cfg!(target_os = "macos")
        && !ctx.no_store
        && !inv.crate_types.contains(&"proc-macro")
        && inv.target.is_none_or(|t| t.contains("-apple-"))
        && let Some(t) = target_dir.as_deref()
    {
        extra.push(format!("-Clink-arg=-Wl,-oso_prefix,{t}/"));
    }
    if workspace.is_some() {
        // How the root is spelled is not part of the key. Before the other
        // mapping: rustc uses the last one that fits, and OUT_DIR's is
        // narrower.
        hashed_extra.push("forge:relocated-workspace".to_string());
        extra.splice(0..0, workspace_remap);
    }
    if uses_forge {
        extra.push(format!("-Zcodegen-backend={}", ctx.backend.as_deref().unwrap()));
    }
    // What the plugin is told is part of the unit's key.
    // SAFETY: the wrapper has one thread.
    // (Not the standard library of `-Zbuild-std`: not tested.)
    if inv.deferred_library(uses_forge) && !sysroot {
        hashed_extra.push("forge:deferred-native-code".to_string());
        unsafe { std::env::set_var("__FORGE_LAZY_LIB", "1") };
    } else {
        unsafe { std::env::remove_var("__FORGE_LAZY_LIB") };
    }
    let sdkroot = link_step(ctx, inv, expanded, &mut extra);
    let sdkroot = sdkroot.as_deref();
    let bootstrap = uses_forge && ctx.rustc_bootstrap;
    if ctx.no_store {
        // Nothing of Forge's is in this rustc: its failures are its own.
        if marker.is_none() && !ctx.host_macros {
            return exec_plain(compiler, rargs, &extra, sdkroot, bootstrap);
        }
        let started = SystemTime::now();
        let mut run = run_rustc(compiler, rargs, &extra, sdkroot, bootstrap, None, |_| {}, |_| {});
        if let Ok((exit, stderr, _)) = &run
            && crash_to_confirm(ctx, inv, *exit, stderr, started)
        {
            let first = *exit;
            run = run_rustc(compiler, rargs, &extra, sdkroot, bootstrap, None, |_| {}, |_| {});
            if run.as_ref().is_ok_and(|r| r.0.code == Some(0)) {
                session_log(ctx, "hostretry", inv, 0, 0, &how_it_died(first));
            }
        }
        return match run {
            Ok((Exit { code: Some(0), .. }, ..)) => 0,
            Ok((exit, stderr, _)) => {
                note_failure(ctx, inv, marker, exit, &stderr, started);
                exit.code.unwrap_or(1)
            }
            Err(_) => exec_plain(compiler, rargs, &extra, sdkroot, bootstrap),
        };
    }

    let out_dir = inv.out_dir.to_string_lossy().into_owned();
    let mut why_not = inv.uncacheable.or_else(|| inv.link_cache_blocker(std::env::var_os("LIB").as_deref()));
    if target_dir.is_none() {
        why_not = why_not.or(Some("no target directory"));
    }
    let paths = Paths { target_dir: target_dir.unwrap_or_else(|| out_dir.clone()), out_dir, build_out, workspace };
    if !template_safe_path(&paths.target_dir) || !template_safe_path(&paths.out_dir) || paths.build_out.as_ref().is_some_and(|b| !template_safe_path(&b.0)) {
        why_not = why_not.or(Some("special characters in the target path"));
    }
    let skip_store_work = why_not.is_some() && !inv.can_be_extern();
    let mut resolved = None;
    let (k1, complete) = if skip_store_work {
        (String::new(), false)
    } else {
        if clippy {
            // Run the file the key describes.
            let driver = resolve_program(&compiler[0], Path::new(&cwd), std::env::var_os("PATH"));
            if let Some(path) = driver.as_ref().and_then(|path| path.to_str()) {
                resolved = Some([&[path.to_owned()], &compiler[1..]].concat());
            }
            match clippy_key(driver.as_deref().filter(|_| resolved.is_some()), inv, Path::new(&cwd), |name| std::env::var_os(name)) {
                Ok(digest) => hashed_extra.push(format!("clippy:{digest}")),
                Err(reason) => why_not = why_not.or(Some(reason)),
            }
        }
        let (k1, complete, missing_inputs) = level1_key(ctx, inv, &cwd, &paths, &env, &hashed_extra, uses_forge);
        why_not = why_not.or(missing_inputs);
        if inv.is_link() && !complete {
            why_not = why_not.or(Some("a dependency was not built by forge"));
        }
        (k1, complete)
    };
    let store = Store::new(&ctx.store_root);
    // The backend keys whole-program objects and local library outputs on
    // their IR. Rustc still generates metadata specific to each checkout.
    let local_library = inv.crate_types.iter().any(|ty| matches!(*ty, "lib" | "rlib"))
        && inv.hashed.iter().any(|&(flag, value)| flag == "input" && Path::new(value).is_relative());
    if uses_forge && (inv.is_link() || local_library) {
        let mut h = Sha256::new();
        h.field("forge-lto-cache-v3");
        h.field(&ctx.rustc_id);
        h.field(&ctx.backend_id);
        // SAFETY: the wrapper has one thread.
        unsafe {
            std::env::set_var("__FORGE_LTO_CACHE", store.lto_dir());
            std::env::set_var("__FORGE_LTO_CACHE_ID", h.hex());
            // The plugin turns its cache off when it sees a `FORGE_*`
            // variable it does not know. The front-end's own settings are
            // not in the key (`tracks_env`), so rustc need not see them.
            for name in FRONT_END_ONLY_ENV {
                std::env::remove_var(name);
            }
        }
    }
    let unit = Unit { llvm_only_marker: marker, uses_forge, ctx, inv, paths: &paths, store: &store, k1, complete, sdkroot, clippy };
    let mut hashes = HashMap::new();
    if why_not.is_none() {
        let mut try_key = |key: &str| -> bool {
            for (path, m) in store.manifests(key) {
                if inputs_match(&m, &paths, clippy, |k| std::env::var(k).ok(), &mut hashes) {
                    match unit.restore(key, &path, &m) {
                        Ok(()) => return true,
                        // An unsupported destination path or a file locked by
                        // another process does not invalidate a shared entry.
                        Err(e) if e.kind() == io::ErrorKind::NotFound => drop(fs::remove_file(&path)),
                        Err(_) => {}
                    }
                }
            }
            false
        };
        if try_key(&unit.k1) {
            return 0;
        }
        let rkey = rendered_key(&unit.k1, inv);
        if try_key(&rkey) {
            return 0;
        }
    }
    unit.compile(resolved.as_deref().unwrap_or(compiler), rargs, &extra, why_not, &hashes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontend_threads_respect_the_units_jobs_flags() {
        let threads = |args: &str| frontend_threads_arg("4", &args.split_whitespace().map(String::from).collect::<Vec<_>>());
        assert_eq!(threads("--crate-name a src/lib.rs"), Some("-Zthreads=4".into()));
        // rustc: "cannot use both `--jobs-frontend` and `-Zthreads`".
        assert_eq!(threads("-Zunstable-options --jobs-frontend=6 src/lib.rs"), None);
        assert_eq!(threads("-Zunstable-options --jobs-frontend 2 src/lib.rs"), None);
        // rustc: "`-Zthreads` cannot be larger than `--jobs`".
        assert_eq!(threads("-Zunstable-options --jobs=2 src/lib.rs"), Some("-Zthreads=2".into()));
        assert_eq!(threads("-Zunstable-options --jobs 8 src/lib.rs"), Some("-Zthreads=4".into()));
        assert_eq!(threads("-Zunstable-options -j 3"), Some("-Zthreads=3".into()));
        assert_eq!(threads("-Zunstable-options -j3"), Some("-Zthreads=3".into()));
        assert_eq!(threads("-Zunstable-options -j1"), None);
        assert_eq!(threads("-Zunstable-options --jobs=auto"), None);
        // Other options that only start alike.
        assert_eq!(threads("-C link-arg=-j2 --jobs-backend=1"), Some("-Zthreads=4".into()));
    }

    #[test]
    fn precreated_target_requires_a_cargo_profile_outside_source_dirs() {
        let dir = store::test_dir("untagged-target");
        let root = dir.join("target");
        let out = root.join("release/build/dep/hash/out");
        fs::create_dir_all(&out).unwrap();
        let source = root.join("workspace");
        fs::create_dir(&source).unwrap();
        assert!(untagged_target(&out, &dir, &dir).is_none());
        fs::write(root.join("release/.cargo-lock"), []).unwrap();
        assert!(untagged_target(&out, &dir, &dir).is_none());
        fs::write(root.join("release/.cargo-build-lock"), []).unwrap();
        assert_eq!(untagged_target(&out, &dir, &dir), Some(root.clone()));
        assert!(untagged_target(&out, &dir, &source).is_none());
        assert!(untagged_target(&out, &source, &dir).is_none());
        assert!(untagged_target(&root.join("release/src"), &dir, &dir).is_none());
        fs::remove_file(root.join("release/.cargo-build-lock")).unwrap();
        fs::create_dir(root.join("release/.fingerprint")).unwrap();
        assert_eq!(untagged_target(&root.join("release/deps"), &dir, &dir), Some(root));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn config_dependency_preserves_sources_and_replaces_an_old_digest() {
        let dir = store::test_dir("config-dependency");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("unit.d");
        let original = "unit.o: src/main.rs\nsrc/main.rs:\n# env-dep:USER_SETTING=value\n";
        fs::write(&path, original).unwrap();
        for id in [Some("first"), Some("second"), None, Some("third")] {
            record_config_dependencies(&path, &[("__FORGE_CONFIG_ID", id.map(str::to_owned))]).unwrap();
            let text = fs::read_to_string(&path).unwrap();
            assert!(text.starts_with(original));
            assert_eq!(text.matches("# env-dep:__FORGE_CONFIG_ID").count(), 1);
            let (files, env) = parse_depinfo(&text);
            assert_eq!(files, ["src/main.rs"]);
            assert_eq!(env, [("USER_SETTING".into(), Some("value".into())), ("__FORGE_CONFIG_ID".into(), id.map(str::to_owned))]);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    fn parse_invocation(cmdline: &str) -> Option<Invocation<'_>> {
        Invocation::parse(cmdline.split_whitespace())
    }

    struct Fixture {
        dir: PathBuf,
        ctx: Ctx,
        paths: Paths,
        env: BTreeMap<String, String>,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            // Preserve the original assertion when unwinding a failing test.
            let result = fs::remove_dir_all(&self.dir);
            if !std::thread::panicking() {
                result.unwrap();
            }
        }
    }

    #[test]
    fn fixture_removes_its_outputs_on_drop() {
        let dir = Fixture::new("cleanup").dir.clone();
        assert!(!dir.exists());
    }

    impl Fixture {
        fn new(name: &str) -> Fixture {
            let dir = store::test_dir(name);
            let target = dir.join("proj/target");
            fs::create_dir_all(target.join("release/deps")).unwrap();
            fs::write(target.join("CACHEDIR.TAG"), "").unwrap();
            fs::write(target.join("release/deps/libdep-1.rmeta"), b"dep metadata").unwrap();
            let t = target.to_string_lossy().into_owned();
            Fixture {
                ctx: Ctx {
                    store_root: dir.join("store"),
                    no_store: false,
                    rustc_id: "rustc 1.0".into(),
                    backend: Some("/plugin.dylib".into()),
                    backend_id: "plugin-hash-1".into(),
                    threads: None,
                    llvm_threads: None,
                    session: None,
                    unwind: false,
                    force_unwind: false,
                    cross: false,
                    host: HOST_TARGET.into(),
                    host_macros: false,
                    workspace_root: None,
                    cold: false,
                    rustc_bootstrap: false,
                },
                paths: Paths { out_dir: format!("{t}/release/deps"), target_dir: t, build_out: None, workspace: None },
                env: BTreeMap::from([("CARGO_PKG_VERSION".to_string(), "1.2.3".to_string())]),
                dir,
            }
        }

        fn cmdline(&self) -> String {
            let t = &self.paths.target_dir;
            format!(
                "--crate-name foo --edition=2021 /reg/foo-1.2.3/src/lib.rs --crate-type lib --emit=dep-info,metadata,link \
                 -C opt-level=3 -C panic=abort --cfg feature=\"std\" -C metadata=abc -C extra-filename=-abc \
                 --out-dir {t}/release/deps -L dependency={t}/release/deps --extern dep={t}/release/deps/libdep-1.rmeta"
            )
        }

        fn key_of(&self, cmdline: &str) -> String {
            let inv = parse_invocation(cmdline).expect("a compilation");
            let forge = inv.uses_forge(&self.ctx);
            level1_key(&self.ctx, &inv, "/reg/foo-1.2.3", &self.paths, &self.env, &[], forge).0
        }
    }

    #[test]
    fn build_script_key_tracks_compiler_inputs_across_different_cargo_watches() {
        let mut f = Fixture::new("build-script-directives");
        let unit = f.dir.join("proj/target/release/build/foo");
        let output = unit.join("out");
        let run = unit.join("run");
        fs::create_dir_all(&output).unwrap();
        fs::create_dir_all(&run).unwrap();
        f.env.insert("OUT_DIR".into(), output.to_str().unwrap().into());
        let stdout = run.join("stdout");
        let script = "first diagnostic\ncargo:rerun-if-env-changed=CC\ncargo::rustc-link-lib=alpha\ncargo:rerun-if-changed=src/a.c\ncargo:rustc-link-lib=beta\n";
        fs::write(&stdout, script).unwrap();
        let key = f.key_of(&f.cmdline());
        let reordered = "cargo:rerun-if-changed=src/a.c\nsecond diagnostic\ncargo::rustc-link-lib=alpha\ncargo:rerun-if-env-changed=CC\ncargo:rerun-if-env-changed=CC\ncargo:rustc-link-lib=beta\n";
        fs::write(&stdout, reordered).unwrap();
        assert_eq!(key, f.key_of(&f.cmdline()));
        let different_watches = script.replace("=CC", "=CC_KNOWN_WRAPPER_CUSTOM")
            .replace("cargo:rerun-if-changed=src/a.c", "cargo::rerun-if-changed=src/b.c");
        fs::write(&stdout, different_watches).unwrap();
        assert_eq!(key, f.key_of(&f.cmdline()));
        fs::write(&stdout, script.replace("=alpha", "=beta").replace("cargo:rustc-link-lib=beta", "cargo:rustc-link-lib=alpha")).unwrap();
        assert_ne!(key, f.key_of(&f.cmdline()));
        fs::write(&stdout, script).unwrap();
        fs::write(output.join("generated.rs"), "const ANSWER: u32 = 42;").unwrap();
        assert_ne!(key, f.key_of(&f.cmdline()));
    }

    #[cfg(windows)]
    #[test]
    fn late_wrapper_does_not_recreate_finished_session() {
        let mut f = Fixture::new("finished-session");
        let session = f.dir.join("session");
        f.ctx.session = Some(session.clone());
        session_line(&f.ctx, "hit", "foo", 1, 0, "");
        assert!(!session.exists());
    }

    #[test]
    fn a_failure_of_forge_code_generation_falls_back_to_llvm() {
        let stderr = "{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile foo.abc-cgu.0: register allocation failed: f: vreg %55 is live into the entry block\"}\n\
            error: could not compile `foo` (lib) due to 1 previous error\n";
        let f = Fixture::new("codegen-failure");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr.as_bytes());
        assert_eq!(marker_reason(&marker), "forge failed to compile foo.abc-cgu.0: register allocation failed: f: vreg %55 is live into the entry block");
        // An error of the crate itself is not the backend's.
        let other = Fixture::new("crate-error");
        let marker = llvm_only_marker(&other.ctx, &inv);
        note_backend_failure(&other.ctx, &inv, &marker, Some(1), b"{\"message\":\"mismatched types\"}\n");
        assert!(!marker.exists());
    }

    #[test]
    fn assembly_the_system_assembler_rejects_falls_back_to_llvm() {
        let stderr = "{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile foo.abc-cgu.0: the system assembler failed on its assembly (foo.abc-cgu.0.rcgu.asm.s):\\nfoo.s:3:5: error: unknown token in expression\\n\"}\n\
            error: could not compile `foo` (lib) due to 1 previous error\n";
        let f = Fixture::new("assembler-failure");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr.as_bytes());
        assert!(marker_reason(&marker).starts_with("forge failed to compile foo.abc-cgu.0: the system assembler failed"));
    }

    #[test]
    fn an_assembler_that_cannot_start_falls_back_to_llvm() {
        let stderr = "{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile foo.abc-cgu.0: cannot run the system assembler: No such file or directory (os error 2)\"}\n\
            error: could not compile `foo` (lib) due to 1 previous error\n";
        let f = Fixture::new("assembler-launch-failure");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr.as_bytes());
        assert_eq!(marker_reason(&marker), "forge failed to compile foo.abc-cgu.0: cannot run the system assembler: No such file or directory (os error 2)");
    }

    #[test]
    fn the_first_panic_of_the_plugin_is_the_reason_of_a_fallback() {
        let stderr = "{\"$message_type\":\"diagnostic\",\"message\":\"unused\"}\n\
            \nthread '<unnamed>' (139184714) panicked at crates/forge-opt/src/lib.rs:390:13:\n\
            forge-opt: pass `jump_thread` produced invalid IR: verifier error in f: i1 in block2 uses v8\n\
            func @f(i64) local {\nstack backtrace:\n\
            thread 'lto cgu.00' (139184709) panicked at crates/forge-opt/src/inline.rs:748:9:\n\
            a scoped thread panicked\n\
            error: the compiler unexpectedly panicked. This is a bug\n";
        assert_eq!(
            panic_message(stderr).as_deref(),
            Some("crates/forge-opt/src/lib.rs:390:13: forge-opt: pass `jump_thread` produced invalid IR: verifier error in f: i1 in block2 uses v8")
        );
        assert_eq!(panic_message("error: linking with `cc` failed\n"), None);
        // A long message is cut, and the reason stays on one line.
        let long = format!("thread 'rustc' panicked at a.rs:1:2:\n{}\nmore\n", "x".repeat(1000));
        let p = panic_message(&long).unwrap();
        assert!(p.starts_with("a.rs:1:2: xxx") && p.ends_with("...") && p.len() < 330 && !p.contains('\n'), "{p}");

        // The marker keeps it, and the session log of a later build has it.
        let mut f = Fixture::new("panic-reason");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr.as_bytes());
        let reason = marker_reason(&marker);
        assert!(reason.starts_with("the backend panicked at crates/forge-opt/src/lib.rs:390:13: forge-opt: pass `jump_thread`"), "{reason}");
        let log = fs::read_to_string(&session).unwrap();
        assert_eq!(log, format!("fallback\tfoo\t0\t0\t{reason}\n"));
    }

    #[test]
    fn only_libraries_no_host_code_links_go_without_native_code() {
        let out = if cfg!(windows) { "C:/t/deps" } else { "/t/deps" };
        let base = format!("--crate-name foo --edition=2021 src/lib.rs --emit=dep-info,metadata,link -C opt-level=3 -C metadata=abc -C extra-filename=-abc --out-dir {out}");
        let lib = format!("{base} --crate-type lib --target aarch64-apple-darwin");
        let lib = parse_invocation(&lib).unwrap();
        // Under the automatic whole-program mode only, and not when turned off.
        assert!(lib.deferred_side_with(Some("auto"), None) && lib.plain_library(true));
        assert!(!lib.deferred_side_with(Some("1"), None));
        assert!(!lib.deferred_side_with(None, None));
        assert!(!lib.deferred_side_with(Some("auto"), Some("0")));
        assert!(!lib.plain_library(false), "a unit LLVM compiles");
        // Without `--target` the library may be shared with proc-macros
        // and build scripts, unless it aborts on panics (they never do).
        let shared = format!("{base} --crate-type lib");
        let shared = parse_invocation(&shared).unwrap();
        assert!(!shared.deferred_side_with(Some("auto"), None));
        let aborts = format!("{base} --crate-type lib -C panic=abort");
        let aborts = parse_invocation(&aborts).unwrap();
        assert!(aborts.deferred_side_with(Some("auto"), None) && aborts.plain_library(true));
        // Every other form of a library keeps its code, and so do tests.
        for types in ["cdylib", "staticlib", "dylib", "proc-macro", "bin", "cdylib --crate-type rlib", "lib,staticlib"] {
            let cmd = format!("{base} --crate-type {types} --target aarch64-apple-darwin");
            assert!(!parse_invocation(&cmd).unwrap().plain_library(true), "{types}");
        }
        assert!(!parse_invocation(&format!("{base} --crate-type lib --test --target aarch64-apple-darwin")).unwrap().plain_library(true));
        assert!(!parse_invocation(&format!("{base} --target aarch64-apple-darwin")).unwrap().plain_library(true), "an executable");

        // With one output directory per unit, the shared libraries too:
        // what a unit LLVM links can reach is read from its command line.
        let dir = std::env::temp_dir().join(format!("forge-wrapper-deferred-test-{}", std::process::id()));
        let unit = |name: &str| dir.join(format!("release/build/{name}/0123/out"));
        for name in ["a", "b", "c", "mac"] {
            fs::create_dir_all(unit(name)).unwrap();
        }
        let per_unit = |name: &str, rest: &str| {
            format!("--crate-name {name} --edition=2021 src/lib.rs --emit=dep-info,metadata,link -C opt-level=3 -C metadata=abc -C extra-filename=-abc --out-dir {} {rest}", unit(name).display())
        };
        let lib = per_unit("a", "--crate-type lib");
        let lib = parse_invocation(&lib).unwrap();
        assert!(lib.per_unit_dirs() && !shared.per_unit_dirs());
        assert!(lib.deferred_side_with(Some("auto"), None) && !lib.deferred_side_with(Some("auto"), Some("0")));
        // An actual stub with a missing sidecar must still cause a retry.
        // One symbol in an ar (GNU) symbol index.
        let mut table = vec![0, 0, 0, 1, 0, 0, 0, 0];
        table.extend_from_slice(b"___forge_deferred_native_code_b_1f\0");
        let mut archive = format!("!<arch>\n{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", "/", 0, 0, 0, 644, table.len()).into_bytes();
        archive.extend_from_slice(&table);
        archive.push(b'\n');
        fs::write(unit("b").join("libb-abc.rlib"), archive).unwrap();
        fs::write(unit("c").join("libc-abc.rlib"), "!<arch>\n").unwrap();
        let ext = |name: &str| format!("--extern {name}={}/lib{name}-abc.rlib", unit(name).display());
        let dep = |name: &str| format!("-L dependency={}", unit(name).display());
        let mac_links_deferred = |rest: &str| {
            let cmd = per_unit("mac", &format!("--crate-type proc-macro {rest}"));
            parse_invocation(&cmd).unwrap().links_deferred()
        };
        assert!(!mac_links_deferred(&format!("{} {}", ext("a"), dep("c"))));
        assert!(mac_links_deferred(&ext("b")), "a direct dependency");
        assert!(mac_links_deferred(&format!("{} {}", ext("a"), dep("b"))), "a dependency of a dependency");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_a_cargo_invocation() {
        let f = Fixture::new("parse");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        assert_eq!(inv.crate_name, "foo");
        assert_eq!(inv.crate_types, ["lib"]);
        assert_eq!(inv.emit, ["dep-info", "metadata", "link"]);
        assert_eq!(inv.extra_filename, "-abc");
        assert_eq!(inv.externs.len(), 1);
        assert!(inv.panic_abort && !inv.is_link() && inv.uncacheable.is_none());
        assert!(inv.uses_forge(&f.ctx));
        // Probes and version queries are not compilations.
        assert!(parse_invocation("-vV").is_none());
        assert!(parse_invocation("- --crate-name ___ --print=file-names --crate-type bin").is_none());
        // Incremental units are compiled but never stored.
        let inc = format!("{} -C incremental=/x/incremental", f.cmdline());
        let inc = parse_invocation(&inc).unwrap();
        assert_eq!(inc.uncacheable, Some("incremental"));
        // Metadata alone has nothing that depends on the previous builds.
        let check = inc_check(&f);
        let inv = parse_invocation(&check).unwrap();
        assert!(inv.is_check() && inv.uncacheable.is_none());
        assert_eq!(f.key_of(&check), f.key_of(&check.replace("/x/incremental", "/y/incremental")));
    }

    fn inc_check(f: &Fixture) -> String {
        format!("-C incremental=/x/incremental {}", f.cmdline().replace("dep-info,metadata,link", "dep-info,metadata"))
    }

    #[test]
    fn splits_clippy_driver_from_rustc() {
        let exe = std::env::consts::EXE_SUFFIX;
        let (driver, rustc) = (format!("/tc/bin/clippy-driver{exe}"), format!("/tc/bin/rustc{exe}"));
        let f = Fixture::new("clippy-split");
        let line = args(&f.cmdline());
        let with = |programs: &[&String]| programs.iter().copied().chain(&line).cloned().collect::<Vec<_>>();

        let argv = with(&[&driver, &rustc]);
        let (compiler, rest) = split_compiler(&argv).unwrap();
        assert_eq!(compiler, [driver.clone(), rustc.clone()]);
        assert_eq!(rest, line);
        let inv = Invocation::parse(rest.iter().map(String::as_str)).unwrap();
        assert_eq!(inv.crate_name, "foo");
        // Both programs run on a miss, in cargo's order.
        let cmd = command(compiler, rest, &["--extra".into()], None, false);
        assert_eq!(cmd.get_program(), driver.as_str());
        let ran: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(ran[0], rustc);
        assert_eq!(ran[1], "--crate-name");
        assert_eq!(*ran.last().unwrap(), "--extra");

        // A plain rustc, a driver without rustc, and cargo's argument file.
        let argv = with(&[&rustc]);
        assert_eq!(split_compiler(&argv).unwrap(), (&argv[..1], &argv[1..]));
        let argv = with(&[&driver]);
        assert_eq!(split_compiler(&argv).unwrap(), (&argv[..1], &argv[1..]));
        let argv = [driver.clone(), rustc.clone(), "@args".to_string()];
        assert_eq!(split_compiler(&argv).unwrap(), (&argv[..2], &argv[2..]));
        assert!(split_compiler(&[]).is_none());
        // Only clippy-driver takes a compiler as its first argument.
        let argv = with(&[&rustc, &rustc]);
        assert_eq!(split_compiler(&argv).unwrap().0.len(), 1);
        assert!(is_clippy_driver(&driver) && !is_clippy_driver(&rustc));
        assert!(!is_clippy_driver("/tc/bin/clippy-driver-old"));
        assert_eq!(is_clippy_driver("Clippy-Driver.EXE"), cfg!(windows));
    }

    #[test]
    fn clippy_key_changes_with_everything_clippy_reads() {
        let f = Fixture::new("clippy-key");
        let proj = f.dir.join("proj");
        let member = proj.join("member");
        let conf = f.dir.join("conf");
        fs::create_dir_all(&member).unwrap();
        fs::create_dir_all(&conf).unwrap();
        fs::write(member.join("Cargo.toml"), "[package]").unwrap();
        let driver = f.dir.join("clippy-driver");
        fs::write(&driver, "driver").unwrap();
        let line = inc_check(&f);
        let key = |line: &str, vars: &[(&str, &str)]| {
            let inv = parse_invocation(line).unwrap();
            clippy_key(Some(&driver), &inv, &proj, |name| match name {
                "CARGO_MANIFEST_DIR" => Some(member.clone().into_os_string()),
                _ => vars.iter().find(|(k, _)| *k == name).map(|(_, v)| OsString::from(v)),
            })
        };
        let base = key(&line, &[]).unwrap();
        assert_eq!(key(&line, &[]).unwrap(), base);
        let mut seen = HashSet::from([base.clone()]);
        let mut new = |k: Result<String, &'static str>| assert!(seen.insert(k.unwrap()));

        // The environment.
        new(key(&line, &[("CLIPPY_ARGS", "")]));
        new(key(&line, &[("CLIPPY_ARGS", "-Dwarnings__CLIPPY_HACKERY__")]));
        new(key(&line, &[("CLIPPY_ARGS", "-Wwarnings__CLIPPY_HACKERY__")]));
        let conf_dir = [("CLIPPY_CONF_DIR", conf.to_str().unwrap())];
        new(key(&line, &conf_dir));
        new(key(&line, &[("CLIPPY_DISABLE_DOCS_LINKS", "1")]));
        new(key(&line, &[("SYSROOT", "/other")]));

        // The configuration file: the nearest one, under either name.
        let root_file = proj.join("clippy.toml");
        fs::write(&root_file, "msrv = \"1.80\"").unwrap();
        new(key(&line, &[]));
        fs::write(&root_file, "msrv = \"1.81\"").unwrap();
        new(key(&line, &[]));
        let near = member.join(".clippy.toml");
        fs::write(&near, "msrv = \"1.80\"").unwrap();
        let shadowing = key(&line, &[]);
        new(shadowing.clone());
        fs::write(&root_file, "msrv = \"1.82\"").unwrap();
        assert_eq!(key(&line, &[]), shadowing);
        fs::write(member.join("clippy.toml"), "").unwrap();
        new(key(&line, &[]));
        for file in [&root_file, &near, &member.join("clippy.toml")] {
            fs::remove_file(file).unwrap();
        }
        assert_eq!(key(&line, &[]).unwrap(), base);
        fs::write(conf.join("clippy.toml"), "").unwrap();
        assert_eq!(key(&line, &[]).unwrap(), base);
        let from_conf = key(&line, &conf_dir);
        new(from_conf.clone());
        // CLIPPY_CONF_DIR replaces the package's directory.
        fs::write(&near, "msrv = \"1.80\"").unwrap();
        assert_eq!(key(&line, &conf_dir), from_conf);
        fs::remove_file(&near).unwrap();
        // Clippy prints where a link leads, and warns of a directory next
        // to the file it reads.
        #[cfg(unix)]
        for target in ["one.toml", "two.toml"] {
            fs::write(conf.join(target), "").unwrap();
            std::os::unix::fs::symlink(conf.join(target), &near).unwrap();
            new(key(&line, &[]));
            fs::remove_file(&near).unwrap();
        }
        fs::create_dir(conf.join(".clippy.toml")).unwrap();
        new(key(&line, &conf_dir));
        fs::remove_dir(conf.join(".clippy.toml")).unwrap();
        assert!(key(&line, &[("CLIPPY_CONF_DIR", "missing")]).is_err());

        // The manifest and the driver.
        fs::write(member.join("Cargo.toml"), "[package]\n[lints]").unwrap();
        new(key(&line, &[]));
        fs::write(&driver, "another driver").unwrap();
        new(key(&line, &[]));
        // Same size, same modification time, other contents.
        let modified = fs::metadata(&driver).unwrap().modified().unwrap();
        fs::write(&driver, "another drivel").unwrap();
        fs::File::options().write(true).open(&driver).unwrap().set_modified(modified).unwrap();
        new(key(&line, &[]));
        // rustup's proxy is not the driver.
        fs::write(f.dir.join(format!("rustup{}", std::env::consts::EXE_SUFFIX)), "another drivel").unwrap();
        assert!(key(&line, &[]).is_err());
        fs::remove_file(&driver).unwrap();
        assert!(key(&line, &[]).is_err());
    }

    #[test]
    fn lint_flags_are_in_the_key() {
        let f = Fixture::new("lint-flags");
        let line = inc_check(&f);
        let flags = [
            "", "-Wunused", "-W unused_variables", "-D unused", "-A unused", "-F unused", "--warn=unused_mut", "--deny=unused",
            "--allow=unused", "--forbid=unused", "--force-warn=unused", "--cap-lints=allow", "--cap-lints warn", "-Dwarnings",
        ];
        let keys: HashSet<_> = flags.iter().map(|flag| f.key_of(&format!("{line} {flag}"))).collect();
        assert_eq!(keys.len(), flags.len());
        assert_eq!(f.key_of(&format!("{line} -D unused")), f.key_of(&format!("{line} -Dunused")));
    }

    #[test]
    fn units_that_run_cargo_lints_are_not_stored() {
        for text in [
            "-Wclippy::cargo", "#![warn(clippy :: cargo)]", "clippy::wildcard-dependencies", "clippy::cargo_common_metadata",
            "#![warn(clippy /* comment */ :: cargo)]", "#![warn(clippy::/* a /* nested */ b */cargo)]",
            "#![warn(clippy // line\n :: // another */\n cargo)]", "#![warn(clippy::r#cargo)]", "#![warn(clippy::$lint)]",
            "const A: &str = \"/*\";\n#[warn(clippy/**/::cargo)]", "const A: &str = \"//\"; #[warn(clippy::cargo)]",
        ] {
            assert!(names_cargo_lint(text.as_bytes()), "{text}");
        }
        for text in ["", "-Wclippy::pedantic", "use cargo::core;", "clippy::all // cargo", "clippy /* ::cargo", "clippy::/* cargo */all", "clippy"] {
            assert!(!names_cargo_lint(text.as_bytes()), "{text}");
        }
        let f = Fixture::new("cargo-lints");
        let driver = f.dir.join("clippy-driver");
        fs::write(&driver, "").unwrap();
        let key = |line: &str, clippy_args: &str| {
            let inv = parse_invocation(line).unwrap();
            clippy_key(Some(&driver), &inv, &f.dir, |name| (name == "CLIPPY_ARGS").then(|| clippy_args.into()))
        };
        let line = inc_check(&f);
        assert!(key(&line, "-Wclippy::nursery").is_ok());
        assert_eq!(key(&line, "-Wclippy::cargo__CLIPPY_HACKERY__"), Err(CARGO_LINTS));
        assert_eq!(key(&format!("{line} --warn=clippy::multiple_crate_versions"), ""), Err(CARGO_LINTS));
    }

    #[test]
    fn a_response_file_in_clippy_args_is_not_cached() {
        let f = Fixture::new("clippy-response-file");
        let driver = f.dir.join("clippy-driver");
        fs::write(&driver, "").unwrap();
        let line = inc_check(&f);
        let key = |clippy_args: &str| {
            clippy_key(Some(&driver), &parse_invocation(&line).unwrap(), &f.dir, |name| (name == "CLIPPY_ARGS").then(|| clippy_args.into()))
        };
        for args in ["@flags", "@flags__CLIPPY_HACKERY__", "-Wunused__CLIPPY_HACKERY__@shell:flags__CLIPPY_HACKERY__"] {
            assert!(key(args).is_err(), "{args}");
        }
        assert!(key("--cfg=a@b__CLIPPY_HACKERY__").is_ok());
        assert!(clippy_key(None, &parse_invocation(&line).unwrap(), &f.dir, |_| None).is_err());
    }

    #[test]
    #[cfg(unix)]
    fn programs_are_found_as_the_system_finds_them() {
        use std::os::unix::fs::PermissionsExt;
        let f = Fixture::new("resolve-program");
        let write = |dir: &str, mode: u32| {
            let file = f.dir.join(dir).join("clippy-driver");
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, "#!/bin/sh\n").unwrap();
            fs::set_permissions(&file, fs::Permissions::from_mode(mode)).unwrap();
            file
        };
        write("data", 0o644);
        let (one, two) = (write("one", 0o755), write("two", 0o755));
        let find = |dirs: &[&str]| resolve_program("clippy-driver", &f.dir, Some(std::env::join_paths(dirs).unwrap()));
        assert_eq!(find(&["missing", "data", "one", "two"]), Some(one.clone()));
        assert_eq!(find(&["two", "one"]), Some(two.clone()));
        assert_eq!(find(&["missing", "data"]), None);
        assert_eq!(resolve_program("clippy-driver", &f.dir, None), None);
        assert_eq!(resolve_program(two.to_str().unwrap(), &f.dir, None), Some(two));
        assert_eq!(resolve_program("./one/clippy-driver", &f.dir, None).unwrap().canonicalize().unwrap(), one.canonicalize().unwrap());
    }

    /// A rustc that reuses metadata of an earlier session, and reports it.
    #[test]
    #[cfg(unix)]
    fn reported_artifacts_are_stored_whatever_their_time() {
        use std::os::unix::fs::PermissionsExt;
        let f = Fixture::new("reported-artifacts");
        let source = f.dir.join("lib.rs");
        fs::write(&source, "").unwrap();
        let old = UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
        fs::File::options().write(true).open(&source).unwrap().set_modified(old).unwrap();
        let rustc = f.dir.join("rustc");
        let out = &f.paths.out_dir;
        let script = |reported: &str| {
            let text = format!(
                "#!/bin/sh\n[ \"$1\" = --ready ] && exit 0\necho 'foo: {source}\n\n{source}:' > '{out}/foo-abc.d'\n\
                 echo metadata > '{out}/libfoo-abc.rmeta'\ntouch -t 200109090146 '{out}/libfoo-abc.rmeta'\n\
                 echo '{{\"$message_type\":\"artifact\",\"artifact\":\"{out}/{reported}\",\"emit\":\"metadata\"}}' >&2\n",
                source = source.display(),
            );
            fs::write(&rustc, text).unwrap();
            fs::set_permissions(&rustc, fs::Permissions::from_mode(0o755)).unwrap();
            // A test thread that forks while the script is open for writing
            // keeps it busy (ETXTBSY) until that child execs.
            while let Err(e) = std::process::Command::new(&rustc).arg("--ready").status() {
                assert_eq!(e.raw_os_error(), Some(libc::ETXTBSY), "{e}");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        let line = inc_check(&f);
        let inv = parse_invocation(&line).unwrap();
        let store = Store::new(&f.ctx.store_root);
        let k1 = "a".repeat(64);
        let unit = Unit { llvm_only_marker: None, uses_forge: false, ctx: &f.ctx, inv: &inv, paths: &f.paths, store: &store, k1: k1.clone(), complete: true, sdkroot: None, clippy: false };
        let compiler = [rustc.to_str().unwrap().to_string()];

        // One that is not there makes the unit incomplete.
        script("libfoo-abc.other");
        assert_eq!(unit.compile(&compiler, &[], &[], None, &HashMap::new()), 0);
        assert_eq!(store.manifests(&k1).count(), 0);

        script("libfoo-abc.rmeta");
        assert_eq!(unit.compile(&compiler, &[], &[], None, &HashMap::new()), 0);
        let (path, mut m) = store.manifests(&k1).next().unwrap();
        assert_eq!(m.outputs.iter().map(|o| o.rel.as_str()).collect::<Vec<_>>(), ["libfoo-abc.rmeta"]);
        let rmeta = inv.out_dir.join("libfoo-abc.rmeta");
        assert!(fs::metadata(&rmeta).unwrap().modified().unwrap() < old + std::time::Duration::from_secs(2 * 86_400));
        fs::remove_file(&rmeta).unwrap();
        unit.restore(&k1, &path, &m).unwrap();
        assert_eq!(fs::read(&rmeta).unwrap(), b"metadata\n");

        // Nor is a manifest without it restored, with or without messages.
        m.outputs.clear();
        assert!(unit.restore(&k1, &path, &m).is_err());
        m.stderr = store.ingest_replay(b"").unwrap();
        assert!(unit.restore(&k1, &path, &m).is_err());
    }

    #[test]
    fn only_diagnostics_are_stored_with_their_rendering() {
        let f = Fixture::new("rendering");
        let line = f.cmdline();
        let key = |flags: &str| {
            let line = format!("{line} {flags}");
            rendered_key("k1", &parse_invocation(&line).unwrap())
        };
        let keys = ["", "--color=always", "--color=never", "--diagnostic-width=80", "--diagnostic-width 40"].map(key);
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
        assert_eq!(key("--color=always"), key("--color always"));
        assert!(is_quiet("") && is_quiet("{\"$message_type\":\"artifact\",\"artifact\":\"/a\"}\n"));
        assert!(!is_quiet("warning: unused\n") && !is_quiet("{\"$message_type\":\"diagnostic\"}\n"));
    }

    #[test]
    fn borrowed_arguments_keep_the_key_format_and_order() {
        let f = Fixture::new("borrowed-arguments");
        let dep = format!("priv:dep={}/libdep-1.rmeta", f.paths.out_dir);
        let mut argv = [
            "--crate-name", "widget", "--crate-type=lib,rlib", "src/a b.rs",
            "--emit=dep-info,metadata,link", "-C", "panic=abort", "-Cextra-filename=-abc",
            "--cfg=feature=\"δ\"", "--target", "aarch64-apple-darwin", "--out-dir", &f.paths.out_dir,
            "--extern", &dep, "--extern=nop", "-L", "dependency=/deps", "--color=always",
        ];
        let key = |inv: &Invocation<'_>| {
            level1_key(&f.ctx, inv, "/forge-fixture", &f.paths, &f.env, &["-Zthreads=4".into()], true)
        };
        let inv = Invocation::parse(argv).unwrap();
        assert_eq!(inv.crate_types, ["lib", "rlib"]);
        assert_eq!(inv.externs[0].spec, "priv:dep");
        assert_eq!(inv.dep_dirs, ["/deps"]);
        let (digest, complete, uncacheable) = key(&inv);
        assert_eq!(digest, "8bd9797188c979d2e8d98237ea75e13f2c77b9fe37926a4e053efae6588b109c");
        assert!(!complete && uncacheable.is_none());
        argv[2] = "--crate-type=rlib,lib";
        assert_ne!(key(&Invocation::parse(argv).unwrap()).0, digest);
        assert!(Invocation::parse(["-δ"]).is_none());
        assert!(Invocation::parse(["@args"]).is_none());
        assert!(Invocation::parse(["--crate-name"]).is_none());
    }

    #[test]
    fn explicit_codegen_backend_is_not_replaced() {
        let f = Fixture::new("explicit-codegen-backend");
        let base = f.cmdline();
        for flag in [
            "-Zcodegen-backend=cranelift",
            "-Z codegen-backend=cranelift",
            "-Zcodegen_backend=cranelift",
            "-Z codegen_backend=cranelift",
        ] {
            let cmd = format!("{base} {flag}");
            let inv = parse_invocation(&cmd).unwrap();
            assert!(!inv.uses_forge(&f.ctx), "{flag}");
        }
        let cranelift = format!("{base} -Zcodegen-backend=cranelift");
        let llvm = format!("{base} -Zcodegen-backend=llvm");
        assert_ne!(f.key_of(&cranelift), f.key_of(&llvm));
    }

    #[test]
    fn backend_choice_keeps_host_code_on_llvm() {
        let f = Fixture::new("backend");
        let base = f.cmdline();
        let forge = |cmd: &str| parse_invocation(cmd).unwrap().uses_forge(&f.ctx);
        assert!(forge(&base));
        assert!(!forge(&base.replace("-C panic=abort", "")), "host code of a panic=abort build stays on LLVM");
        let unwinding = Ctx { unwind: true, ..f.ctx.clone() };
        let uw = |cmd: &str| parse_invocation(cmd).unwrap().uses_forge(&unwinding);
        assert_eq!(uw(&base.replace("-C panic=abort", "")), HOST_TARGET != WINDOWS_MSVC);
        assert!(!uw(&base.replace("--crate-type lib", "--crate-type proc-macro")));
        assert!(!forge(&base.replace("--crate-type lib", "--crate-type proc-macro")));
        assert!(forge(&format!("{base} --target x86_64-unknown-linux-gnu")));
        assert!(forge(&format!("{base} --target aarch64-unknown-linux-gnu")));
        let cross = Ctx { cross: true, ..unwinding };
        let android = format!("{base} --target aarch64-linux-android");
        assert!(parse_invocation(&android).unwrap().uses_forge(&cross));
        assert!(!parse_invocation(&base).unwrap().uses_forge(&cross));
        assert!(forge(&format!("{base} --target wasm32-wasip1")));
        assert!(forge(&format!("{base} --target wasm32-unknown-unknown")));
        assert!(!forge(&format!("{base} --target riscv64gc-unknown-linux-gnu")));
        assert!(forge(&format!("{base} --target aarch64-apple-darwin")));
        let cb = base.replace("--crate-name foo", "--crate-name compiler_builtins");
        assert!(forge(&format!("{cb} --target aarch64-apple-darwin")));
        assert!(forge(&format!("{cb} --target x86_64-unknown-linux-gnu")));
        assert!(!forge(&format!("{cb} --target wasm32-unknown-unknown")));
        assert!(is_experimental_windows("x86_64-pc-windows-gnu"));
        assert!(is_experimental_windows("x86_64-pc-windows-msvc"));
        assert!(!is_experimental_windows("aarch64-apple-darwin"));
        assert!(!forge(&base.replace("dep-info,metadata,link", "dep-info,metadata")), "check builds generate no code");
    }

    #[test]
    fn wasm_unwind_gate_requires_explicit_panic_abort() {
        let f = Fixture::new("wasm-unwind");
        let ctx = Ctx { cross: true, unwind: true, force_unwind: true, ..f.ctx.clone() };
        for target in ["wasm32-wasip1", "wasm32-unknown-unknown"] {
            let abort = format!("{} --target {target}", f.cmdline());
            let default = abort.replace("-C panic=abort", "");
            assert!(parse_invocation(&abort).unwrap().uses_forge(&ctx));
            assert!(!parse_invocation(&default).unwrap().uses_forge(&ctx));
            assert!(!parse_invocation(&format!("{abort} -Cpanic=unwind")).unwrap().uses_forge(&ctx));
        }
    }

    #[test]
    fn msvc_unwind_gate_only_applies_to_the_current_target() {
        let f = Fixture::new("msvc-unwind");
        let ctx = Ctx { cross: true, unwind: true, ..f.ctx.clone() };
        let forced = Ctx { force_unwind: true, ..ctx.clone() };
        let abort = f.cmdline();
        let unwind = abort.replace("-C panic=abort", "");
        let allowed = |ctx: &Ctx, cmd: &str, target: &str| {
            parse_invocation(&format!("{cmd} --target={target}")).unwrap().panic_allows_forge(ctx)
        };
        assert!(allowed(&ctx, &unwind, WINDOWS_GNU));
        assert!(!allowed(&ctx, &unwind, WINDOWS_MSVC));
        assert!(allowed(&ctx, &abort, WINDOWS_MSVC));
        assert!(allowed(&forced, &unwind, WINDOWS_MSVC));
        assert_eq!(parse_invocation(&unwind).unwrap().panic_allows_forge(&ctx), HOST_TARGET != WINDOWS_MSVC);
    }

    #[test]
    fn msvc_link_cache_bypasses_untracked_lib_search_paths() {
        let f = Fixture::new("msvc-lib");
        let base = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        let msvc = format!("{base} --target={WINDOWS_MSVC}");
        let gnu = format!("{base} --target={WINDOWS_GNU}");
        let rlib = msvc.replace("--crate-type bin", "--crate-type rlib");
        let blocked = |cmd: &str, lib| parse_invocation(cmd).unwrap().link_cache_blocker(lib).is_some();
        assert!(blocked(&msvc, Some(OsStr::new("sdk;vendor"))));
        assert!(!blocked(&msvc, None));
        assert!(!blocked(&gnu, Some(OsStr::new("sdk;vendor"))));
        assert!(!blocked(&rlib, Some(OsStr::new("sdk;vendor"))));
        assert_eq!(blocked(&base, Some(OsStr::new("sdk"))), HOST_TARGET == WINDOWS_MSVC);
    }

    #[test]
    fn msvc_definition_file_contents_key_the_whole_path() {
        let f = Fixture::new("msvc-def");
        let base = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        for (arg, filename) in [
            ("/DEF:exports,release.def", "exports,release.def"),
            (r#"/DEF:"foo.def""#, "foo.def"),
            (r#"-dEf:"exports = release,64.def""#, "exports = release,64.def"),
        ] {
            let option = format!("link-arg={arg}");
            let inv = Invocation::parse(base.split_whitespace().chain(["-C", &option])).unwrap();
            let key = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false);
            assert_eq!(key().2, Some("untracked build input"));
            let file = f.dir.join(filename);
            fs::write(&file, "EXPORTS\n  foo\n").unwrap();
            let (before, _, blocker) = key();
            assert_eq!(blocker, None);
            fs::write(&file, "EXPORTS\n  bar\n").unwrap();
            assert_ne!(before, key().0, "{arg}");
        }
        assert_eq!(msvc_definition_file(r#"/DEF:"a"b.def""#), Some(r#"a"b.def"#));
    }

    /// A unit of host code as cargo asks for it, in a directory of its own.
    fn host_cmdline(f: &Fixture, name: &str, kind: &str, externs: &[&str]) -> String {
        let t = &f.paths.target_dir;
        let emit = if kind == "proc-macro" { "dep-info,link -C prefer-dynamic" } else { "dep-info,metadata,link" };
        let externs: String = externs.iter().map(|e| format!(" --extern {e}={t}/release/build/{e}/out/lib{e}-1.rlib")).collect();
        format!(
            "--crate-name {name} --edition=2021 /src/{name}/lib.rs --crate-type {kind} --emit={emit} -C metadata={name} \
             -C extra-filename=-1 --out-dir {t}/release/build/{name}/out{externs}"
        )
    }

    /// Compiles such a unit, as far as the wrapper can tell: its artifact
    /// is there, and the unit is done.
    fn host_unit(f: &Fixture, inv: &Invocation<'_>) {
        fs::create_dir_all(inv.out_dir).unwrap();
        let ext = if inv.crate_types.contains(&"proc-macro") { "dylib" } else { "rlib" };
        fs::write(inv.out_dir.join(format!("lib{}.{ext}", inv.output_stem())), inv.crate_name).unwrap();
        let marker = inv.uses_forge(&f.ctx).then(|| llvm_only_marker(&f.ctx, inv)).filter(|m| !m.exists());
        host_unit_done(&f.ctx, inv, marker.as_deref());
    }

    const KILLED: Exit = Exit { code: None, signal: Some(9) };
    const FAILED: Exit = Exit { code: Some(1), signal: None };

    #[test]
    fn host_code_is_forge_s_only_with_the_option() {
        let f = Fixture::new("host-routing");
        let lib = f.cmdline().replace("-C panic=abort ", "");
        let mac = lib.replace("--crate-type lib", "--crate-type proc-macro");
        let script = lib.replace("--crate-type lib", "--crate-type bin").replace("--crate-name foo", "--crate-name build_script_build");
        let on = |ctx: &Ctx| Ctx { host_macros: true, force_unwind: true, ..ctx.clone() };
        let forge = |ctx: &Ctx, cmd: &str| parse_invocation(cmd).unwrap().uses_forge(ctx);
        let host = |ctx: &Ctx, cmd: &str| parse_invocation(cmd).unwrap().host_code(ctx);
        // A `panic = "abort"` build for this machine: the units without
        // `-C panic=abort` are the host's.
        let abort = f.ctx.clone();
        assert!(!forge(&abort, &mac) && !forge(&abort, &lib) && !forge(&abort, &script));
        assert!(forge(&on(&abort), &mac) && forge(&on(&abort), &lib));
        assert!(!forge(&on(&abort), &script), "build scripts stay on LLVM");
        assert!(host(&abort, &mac) && host(&abort, &lib) && !host(&abort, &script) && !host(&abort, &f.cmdline()));
        // An unwinding build: the libraries are both sides', and Forge's
        // already; the option adds the proc-macros.
        let unwind = Ctx { unwind: true, force_unwind: true, ..f.ctx.clone() };
        assert!(!forge(&unwind, &mac) && forge(&unwind, &lib) && forge(&unwind, &script));
        assert!(forge(&on(&unwind), &mac) && host(&unwind, &mac) && !host(&unwind, &lib));
        // Another target: what has no `--target` is code for this machine.
        let cross = Ctx { cross: true, ..unwind.clone() };
        let target = format!("{} --target x86_64-unknown-linux-gnu", f.cmdline());
        assert!(!forge(&cross, &mac) && !forge(&cross, &lib) && forge(&cross, &target));
        assert!(forge(&on(&cross), &mac) && forge(&on(&cross), &lib) && forge(&on(&cross), &target));
        assert!(!forge(&on(&cross), &script) && !host(&cross, &target));
        // Never: a proc-macro's test harness, a host `dylib`, a check
        // build, a build without the plugin.
        assert!(!forge(&on(&abort), &format!("{mac} --test")));
        assert!(!forge(&on(&abort), &lib.replace("--crate-type lib", "--crate-type dylib")));
        assert!(!forge(&on(&abort), &mac.replace("dep-info,metadata,link", "dep-info,metadata")));
        assert!(!forge(&Ctx { backend: None, ..on(&abort) }, &mac));
        // The key of a unit says who compiles it, and nothing else of the
        // option: target code and LLVM's host code are the units of a
        // build without it.
        let key = |ctx: &Ctx, cmd: &str| {
            let inv = parse_invocation(cmd).unwrap();
            level1_key(ctx, &inv, "/reg/foo-1.2.3", &f.paths, &f.env, &[], inv.uses_forge(ctx)).0
        };
        assert_ne!(key(&abort, &mac), key(&on(&abort), &mac));
        assert_ne!(key(&abort, &lib), key(&on(&abort), &lib));
        assert_eq!(key(&abort, &script), key(&on(&abort), &script));
        assert_eq!(key(&abort, &f.cmdline()), key(&on(&abort), &f.cmdline()));
        assert_eq!(key(&on(&abort), &mac), key(&on(&cross), &mac), "a proc-macro is the same unit whatever the target");
    }

    #[test]
    #[cfg_attr(target_env = "msvc", ignore = "unwinding host code stays on LLVM on an MSVC host (`allows_forge_unwind`), and the option is for macOS hosts")]
    fn a_suspect_proc_macro_goes_back_to_llvm_with_its_libraries() {
        let mut f = Fixture::new("host-fallback");
        f.ctx.host_macros = true;
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let t = f.paths.target_dir.clone();
        let generation = |f: &Fixture| host_generation(&f.ctx.store_root, &f.ctx.rustc_id, &f.ctx.backend_id);
        let first = generation(&f);
        // Two proc-macros that share a library, and a library below it.
        let commands = [
            host_cmdline(&f, "base", "lib", &[]),
            host_cmdline(&f, "shared", "lib", &["base"]),
            host_cmdline(&f, "one", "proc-macro", &["shared"]),
            host_cmdline(&f, "two", "proc-macro", &["shared"]),
        ];
        let [base, shared, one, two] = commands.each_ref().map(|cmd| parse_invocation(cmd).unwrap());
        for inv in [&base, &shared, &one, &two] {
            host_unit(&f, inv);
        }
        let marked = |f: &Fixture, inv: &Invocation| llvm_only_marker(&f.ctx, inv).exists();
        // A crate that names one, and can find the other through a
        // dependency (`-L dependency=`).
        let user = format!(
            "{} --extern uno={t}/release/build/one/out/libone-1.dylib -L dependency={t}/release/build/two/out",
            f.cmdline().replace("--crate-name foo", "--crate-name user")
        );
        let user = parse_invocation(&user).unwrap();
        fs::create_dir_all(user.out_dir).unwrap();
        let reach = |inv: &Invocation| host_macros_in_reach(inv).iter().map(|r| r.crate_name.clone()).collect::<Vec<_>>();
        assert_eq!(reach(&user), ["two", "one"]);
        assert!(reach(&one).is_empty(), "a library is not a proc-macro");
        let before = SystemTime::now();
        let note = |f: &Fixture, exit: Exit, stderr: &str| note_host_failure(&f.ctx, &user, None, exit, stderr.as_bytes(), before);
        let none = |f: &Fixture| ![&base, &shared, &one, &two].iter().any(|u| marked(f, u));

        // Not reasons to go back: an error, a panic of the macro, a signal
        // that stops a build, a crash after macro expansion.
        assert!(!note(&f, FAILED, "{\"$message_type\":\"diagnostic\",\"message\":\"mismatched types\"}\n"));
        assert!(!note(&f, FAILED, "{\"$message_type\":\"diagnostic\",\"message\":\"proc macro panicked\"}\n"));
        assert!(!note(&f, Exit { code: None, signal: Some(2) }, ""));
        assert!(!note(&f, KILLED, "{\"$message_type\":\"artifact\",\"artifact\":\"user.d\",\"emit\":\"dep-info\"}\n"));
        assert!(!note(&f, FAILED, "error[E0463]: can't find crate for `elsewhere`\n"));
        assert!(none(&f) && generation(&f) == first);
        assert_eq!(fs::read_to_string(&session).unwrap(), "hostnote\tuser\t0\t0\t`two`, `one`\n");
        // A crash while macros expand is worth a second run, with such
        // proc-macros to load; not for a crate that loads none.
        assert!(crash_to_confirm(&f.ctx, &user, KILLED, b"", before));
        assert!(!crash_to_confirm(&f.ctx, &user, FAILED, b"", before));
        assert!(!crash_to_confirm(&f.ctx, &shared, KILLED, b"", before));
        assert!(!crash_to_confirm(&Ctx { host_macros: false, ..f.ctx.clone() }, &user, KILLED, b"", before));

        // rustc names the proc-macro it cannot load, by the name the crate
        // gives it: that one goes back, with the libraries it links.
        assert!(note(&f, FAILED, "{\"$message_type\":\"diagnostic\",\"message\":\"can't find crate for `uno`\",\"code\":{\"code\":\"E0463\"}}\n"));
        assert!(marked(&f, &one) && marked(&f, &shared) && marked(&f, &base) && !marked(&f, &two));
        let reason = marker_reason(&llvm_only_marker(&f.ctx, &one));
        assert_eq!(reason, format!("{HOST_REASON}could not be loaded by rustc (can't find crate for `uno`, compiling `user`)"));
        assert_eq!(marker_reason(&llvm_only_marker(&f.ctx, &shared)), format!("{HOST_LIB_REASON}`one`"));
        assert!(fs::read_to_string(&session).unwrap().ends_with(&format!("fallback\tone\t0\t0\t{reason}\n")));
        let second = generation(&f);
        assert_ne!(second, first, "cargo must compile them again");
        // Until the proc-macro is compiled again, another crate that fails
        // on it is explained, and nothing more is written.
        assert!(note(&f, FAILED, "error[E0463]: can't find crate for `one`\n"));
        assert_eq!(generation(&f), second);
        // Cargo compiles them again, with LLVM (the markers are there):
        // the records go.
        for inv in [&base, &shared, &one] {
            host_unit(&f, inv);
        }
        assert_eq!(reach(&user), ["two"]);
        // Another failure is not the attempt's verdict; the crate
        // compiles: the fallback is remembered.
        assert!(!note(&f, FAILED, "error[E0463]: can't find crate for `elsewhere`\n"));
        assert!(marked(&f, &one) && host_state(&f.ctx, &user, "pending").exists());
        host_unit_done(&f.ctx, &user, None);
        assert!(marked(&f, &one) && !host_state(&f.ctx, &user, "pending").exists());
        assert!(same_failure("crash", "crash") && same_failure("load a uno", "load uno b") && !same_failure("load uno", "load b") && !same_failure("crash", "link"));

        // A crash while macros expand, and nothing says which was running:
        // every proc-macro the crate can still load. `shared` went back
        // already.
        assert!(note(&f, KILLED, ""));
        assert!(marked(&f, &two));
        assert!(marker_reason(&llvm_only_marker(&f.ctx, &two)).contains("was killed by signal 9, twice, before macro expansion was over (compiling `user`)"));
        let third = generation(&f);
        assert_ne!(third, second);
        host_unit(&f, &two);
        assert!(reach(&user).is_empty());
        // The same crash with LLVM's: no second run, Forge's proc-macro was
        // not to blame, and it is Forge's again; the other fallback stays.
        assert!(!crash_to_confirm(&f.ctx, &user, KILLED, b"", before));
        assert!(!note(&f, KILLED, ""));
        assert!(!marked(&f, &two) && marked(&f, &one) && marked(&f, &shared));
        assert_ne!(generation(&f), third);
        assert!(fs::read_to_string(&session).unwrap().ends_with("hostclear\tuser\t0\t0\t\n"));
        host_unit(&f, &two);
        assert_eq!(reach(&user), ["two"]);
        // The crate is known to crash by itself: nothing is blamed, until
        // it compiles.
        assert!(!crash_to_confirm(&f.ctx, &user, KILLED, b"", before));
        assert!(!note(&f, KILLED, "") && !marked(&f, &two));
        host_unit_done(&f.ctx, &user, None);
        assert!(crash_to_confirm(&f.ctx, &user, KILLED, b"", before));

        // rustc's crash handler names the images on the stack: only those.
        let three = host_cmdline(&f, "three", "proc-macro", &[]);
        let three = parse_invocation(&three).unwrap();
        host_unit(&f, &three);
        let both = format!(
            "{} -L dependency={t}/release/build/two/out -L dependency={t}/release/build/three/out",
            f.cmdline().replace("--crate-name foo", "--crate-name both")
        );
        let both = parse_invocation(&both).unwrap();
        let trace = format!(
            "error: rustc interrupted by SIGSEGV, printing backtrace\n2   libthree-1.{}   0x00000001111f283c _RNvCs_5three4segv + 76\n",
            std::env::consts::DLL_EXTENSION
        );
        assert!(note_host_failure(&f.ctx, &both, None, Exit { code: None, signal: Some(11) }, trace.as_bytes(), before));
        assert!(marked(&f, &three) && !marked(&f, &two));

        // A proc-macro of Forge's that does not link goes back itself.
        let own = llvm_only_marker(&f.ctx, &two);
        let link = "{\"$message_type\":\"diagnostic\",\"message\":\"linking with `cc` failed: exit status: 1\"}\n";
        assert!(note_host_failure(&f.ctx, &two, Some(&own), FAILED, link.as_bytes(), before));
        assert_eq!(marker_reason(&own), format!("{HOST_REASON}did not link (linking with `cc` failed: exit status: 1)"));

        // An artifact written again since its record (a build without the
        // option) has no record; nor has anything with the option off.
        let four = host_cmdline(&f, "four", "proc-macro", &[]);
        let four = parse_invocation(&four).unwrap();
        host_unit(&f, &four);
        let dylib = four.out_dir.join("libfour-1.dylib");
        assert!(HostRecord::of_artifact(&dylib).is_some());
        fs::write(&dylib, "compiled by LLVM since").unwrap();
        assert!(HostRecord::of_artifact(&dylib).is_none());
        let off = Ctx { host_macros: false, ..f.ctx.clone() };
        assert!(!note_host_failure(&off, &both, None, KILLED, b"", before));
    }

    #[test]
    fn full_length_library_names_keep_their_transitive_identity() {
        let f = Fixture::new("long-extern");
        let dep = Path::new(&f.paths.out_dir).join(format!("{}.rlib", "x".repeat(250)));
        fs::write(&dep, b"metadata").unwrap();
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "producer", &sha, true);
        assert_eq!(extern_id(&dep), (unit_id("producer", &sha), true));
    }

    #[test]
    fn rewritten_externs_cannot_reuse_a_transitive_id_by_preserving_mtime() {
        let f = Fixture::new("extern-bytes");
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        fs::write(&dep, b"old").unwrap();
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "producer", &sha, true);
        assert_eq!(extern_id(&dep), (unit_id("producer", &sha), true));
        let metadata = dep.metadata().unwrap();
        fs::write(&dep, b"new").unwrap();
        fs::OpenOptions::new().write(true).open(&dep).unwrap().set_modified(metadata.modified().unwrap()).unwrap();
        let raw = (format!("raw:{}", file_sha(&dep).unwrap()), false);
        assert_eq!(extern_id(&dep), raw);
        fs::write(id_file(&dep), format!("1\t{}\tlegacy\t1\n", stamp(&metadata))).unwrap();
        assert_eq!(extern_id(&dep), raw);
    }

    #[test]
    fn large_explicit_link_inputs_are_keyed_by_bytes() {
        let f = Fixture::new("link-input");
        let cmd = format!("{} -C link-arg=objects/large.o", f.cmdline());
        let inv = parse_invocation(&cmd).unwrap();
        let key = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).0;
        let dir = f.dir.join("objects");
        fs::create_dir(&dir).unwrap();
        let mut file = fs::File::create(dir.join("large.o")).unwrap();
        file.set_len((16 << 20) + 1).unwrap();
        let mtime = file.metadata().unwrap().modified().unwrap();
        let original = key();
        file.write_all(b"x").unwrap();
        file.set_modified(mtime).unwrap();
        assert_ne!(key(), original);
        drop(file);
    }

    #[test]
    fn key_changes_with_everything_that_changes_the_output() {
        let mut f = Fixture::new("key");
        let base = f.cmdline();
        let k = f.key_of(&base);
        assert_eq!(k, f.key_of(&base), "the key is deterministic");
        let mut seen = std::collections::HashSet::from([k.clone()]);
        let mut differs = |what: &str, key: String| assert!(seen.insert(key), "{what} must change the key");

        differs("an opt flag", f.key_of(&base.replace("opt-level=3", "opt-level=2")));
        differs("a feature", f.key_of(&format!("{base} --cfg feature=\"alloc\"")));
        differs("a removed feature", f.key_of(&base.replace("--cfg feature=\"std\"", "")));
        differs("a cfg", f.key_of(&format!("{base} --cfg tokio_unstable")));
        differs("a RUSTFLAGS flag", f.key_of(&format!("{base} -C target-cpu=native")));
        differs("the crate version (source path)", f.key_of(&base.replace("foo-1.2.3", "foo-1.2.4")));
        differs("cargo's metadata hash", f.key_of(&base.replace("metadata=abc", "metadata=abd")));
        differs("the target triple", f.key_of(&format!("{base} --target aarch64-apple-darwin")));
        differs("the crate type", f.key_of(&base.replace("--crate-type lib", "--crate-type dylib")));
        differs("the panic strategy (and so the backend)", f.key_of(&base.replace("-C panic=abort", "")));
        differs("debug info", f.key_of(&format!("{base} -C debuginfo=2")));

        f.ctx.rustc_id = "rustc 1.1".into();
        differs("the rustc version", f.key_of(&base));
        f.ctx.backend_id = "plugin-hash-2".into();
        differs("the plugin", f.key_of(&base));
        f.ctx.backend = None;
        f.ctx.backend_id = "llvm".into();
        differs("the backend", f.key_of(&base));

        f.env.insert("CARGO_PKG_VERSION".into(), "1.2.4".into());
        differs("a cargo env var", f.key_of(&base));
        f.env.insert("FORGE_OPT".into(), "0".into());
        differs("a plugin knob", f.key_of(&base));

        // A dependency whose bytes change changes the key ...
        fs::write(Path::new(&f.paths.out_dir).join("libdep-1.rmeta"), b"other metadata").unwrap();
        differs("a dependency's content", f.key_of(&base));
        // ... and so does one whose recorded identity changes.
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "id-a", &sha, true);
        differs("a dependency's id", f.key_of(&base));
        write_id(&dep, "id-b", &sha, true);
        differs("a dependency's id (2)", f.key_of(&base));
        // An id that no longer describes the file on disk is ignored.
        let with_id = f.key_of(&base);
        fs::write(&dep, b"rebuilt behind forge's back!").unwrap();
        assert_ne!(with_id, f.key_of(&base));
        assert!(!extern_id(&dep).1);

        // A file named by a codegen flag is keyed by content.
        let script = f.dir.join("link.ld");
        fs::write(&script, "SECTIONS {}").unwrap();
        let linked = format!("{base} -C link-arg=-Wl,-T,{}", script.display());
        differs("a linker script", f.key_of(&linked));
        fs::write(&script, "SECTIONS { . = 0x1000; }").unwrap();
        differs("the linker script's content", f.key_of(&linked));
        let def = f.dir.join("exports.def");
        fs::write(&def, "EXPORTS\n  foo\n").unwrap();
        let msvc_def = format!("{base} -C link-arg=/DEF:{}", def.display());
        differs("an MSVC module-definition file", f.key_of(&msvc_def));
        fs::write(&def, "EXPORTS\n  foo\n  bar\n").unwrap();
        differs("the module-definition file's content", f.key_of(&msvc_def));

        // Build-script output is keyed by content.
        let out = f.dir.join("proj/target/release/build/foo-1/out");
        fs::create_dir_all(&out).unwrap();
        fs::write(out.join("gen.rs"), "pub fn a() {}").unwrap();
        f.env.insert("OUT_DIR".into(), out.to_string_lossy().into_owned());
        differs("OUT_DIR", f.key_of(&base));
        fs::write(out.join("gen.rs"), "pub fn b() {}").unwrap();
        differs("generated code", f.key_of(&base));
        fs::create_dir_all(out.parent().unwrap().join("run")).unwrap();
        fs::write(out.parent().unwrap().join("run/stdout"), "cargo:rustc-env=SECRET=1\n").unwrap();
        differs("what the build script told cargo", f.key_of(&base));
    }

    #[test]
    fn external_native_archives_invalidate_replays() {
        let f = Fixture::new("external-native");
        let dir = f.dir.join("native");
        fs::create_dir(&dir).unwrap();
        let archive = dir.join("libchoice.a");
        let cmd = format!("{} -L native={}", f.cmdline(), dir.display());
        let inv = parse_invocation(&cmd).unwrap();
        let key = || level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
        fs::write(&archive, b"!<arch>\nfirst").unwrap();
        let (first, _, reason) = key();
        assert!(reason.is_none());
        fs::write(&archive, b"!<arch>\nother").unwrap();
        assert_ne!(key().0, first);
        fs::write(&archive, b"!<thin>\n").unwrap();
        assert!(key().2.is_some());
    }

    #[test]
    #[cfg(unix)]
    fn build_output_links_track_native_contents() {
        use std::os::unix::fs::symlink;

        let mut f = Fixture::new("native-link");
        let out = f.dir.join("out");
        let native = f.dir.join("native");
        fs::create_dir(&out).unwrap();
        fs::create_dir(&native).unwrap();
        f.env.insert("OUT_DIR".into(), out.to_str().unwrap().into());
        let archive = native.join("libx.a");
        fs::write(&archive, "first").unwrap();
        symlink(&archive, out.join("libx.a")).unwrap();
        let cmd = f.cmdline();
        let first = f.key_of(&cmd);
        fs::write(&archive, "other").unwrap();
        assert_ne!(first, f.key_of(&cmd));
        fs::remove_file(out.join("libx.a")).unwrap();
        symlink(&native, out.join("libs")).unwrap();
        let second = f.key_of(&cmd);
        fs::write(&archive, "third").unwrap();
        assert_ne!(second, f.key_of(&cmd));
        symlink(&out, native.join("parent")).unwrap();
        assert_eq!(tree_hash(&out), None);
    }

    #[cfg(unix)]
    #[test]
    fn tree_hash_is_remembered_until_a_file_changes() {
        let dir = store::test_dir("tree-memo");
        let (native, memo) = (dir.join("native"), dir.join("memo"));
        fs::create_dir_all(native.join("sub")).unwrap();
        fs::write(native.join("liba.a"), "first").unwrap();
        fs::write(native.join("sub/libb.a"), "b").unwrap();
        let answers = || fs::read_dir(&memo).map_or(0, |rd| rd.count());
        // Files this young are hashed without being remembered on
        // filesystems with coarse times.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let first = memoized_tree_hash(&native, Some(&memo)).unwrap();
        assert_eq!(first, tree_hash(&native).unwrap());
        assert_eq!(answers(), 1);
        // The second lookup takes the answer and reads no file.
        let answer = fs::read_dir(&memo).unwrap().next().unwrap().unwrap().path();
        let planted = "0".repeat(64);
        fs::write(&answer, &planted).unwrap();
        assert_eq!(memoized_tree_hash(&native, Some(&memo)).unwrap(), planted);
        // Neither the same size nor the same modification time hides a change.
        let file = native.join("sub/libb.a");
        let modified = fs::metadata(&file).unwrap().modified().unwrap();
        fs::write(&file, "c").unwrap();
        fs::File::options().write(true).open(&file).unwrap().set_modified(modified).unwrap();
        let second = memoized_tree_hash(&native, Some(&memo)).unwrap();
        assert_ne!(second, planted);
        assert_ne!(second, first);
        assert_eq!(second, tree_hash(&native).unwrap());
        fs::write(native.join("libc.a"), "").unwrap();
        assert_eq!(memoized_tree_hash(&native, Some(&memo)), tree_hash(&native));
        // A torn answer is not one.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let third = memoized_tree_hash(&native, Some(&memo)).unwrap();
        for e in fs::read_dir(&memo).unwrap() {
            fs::write(e.unwrap().path(), "").unwrap();
        }
        assert_eq!(memoized_tree_hash(&native, Some(&memo)).unwrap(), third);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn thin_archives_in_tree_hashed_dirs_mark_unit_uncacheable() {
        let mut f = Fixture::new("thin-archive-tree");
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "id", &sha, true);
        f.ctx.session = Some(f.dir.join("forge-session"));
        let memo = memo_dir(f.ctx.session.as_ref().unwrap());
        let native = Path::new(&f.paths.target_dir).join("native");
        fs::create_dir_all(&native).unwrap();
        let archive = native.join("libfoo.a");
        let cmd = format!("{} -L native={}", f.cmdline(), native.display());
        let inv = parse_invocation(&cmd).unwrap();
        let key = |f: &Fixture, inv: &Invocation<'_>| level1_key(&f.ctx, inv, "/project", &f.paths, &f.env, &[], true);

        fs::write(&archive, b"!<arch>\nfirst").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let (_, complete, reason) = key(&f, &inv);
        assert!(complete && reason.is_none());

        let _ = fs::remove_dir_all(&memo);
        fs::write(&archive, b"!<thin>\n/ext/a.o/\n").unwrap();
        let native_so = native.join("libnative.so");
        fs::write(&native_so, b"\x7fELF-v1").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let (k1_v1, complete, reason) = key(&f, &inv);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        assert_eq!(fs::read_dir(&memo).map_or(0, |rd| rd.count()), 0);
        fs::write(&native_so, b"\x7fELF-v2").unwrap();
        let (k1_v2, complete, reason) = key(&f, &inv);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        assert_ne!(k1_v1, k1_v2, "sibling .so change must change k1 even with thin archive present");

        fs::write(&archive, b"!<arch>\nfirst").unwrap();
        let out = Path::new(&f.paths.target_dir).join("release/build/foo-1/out");
        fs::create_dir_all(&out).unwrap();
        f.env.insert("OUT_DIR".into(), out.to_string_lossy().into_owned());
        let _ = fs::remove_dir_all(&memo);
        fs::write(out.join("libout.a"), b"!<thin>\n/ext/b.o/\n").unwrap();
        let out_so = out.join("libnative.so");
        fs::write(&out_so, b"\x7fELF-v1").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let base_cmd = f.cmdline();
        let base_inv = parse_invocation(&base_cmd).unwrap();
        let (out_k1_v1, complete, reason) = key(&f, &base_inv);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        assert_eq!(fs::read_dir(&memo).map_or(0, |rd| rd.count()), 0);
        fs::write(&out_so, b"\x7fELF-v2").unwrap();
        let (out_k1_v2, complete, reason) = key(&f, &base_inv);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        assert_ne!(out_k1_v1, out_k1_v2, "sibling .so change in OUT_DIR must change k1 even with thin archive present");
    }

    #[test]
    fn linker_scripts_with_external_refs_in_tree_hashed_dirs_mark_unit_uncacheable() {
        let mut f = Fixture::new("linker-script-tree");
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "id", &sha, true);
        let native = Path::new(&f.paths.target_dir).join("native");
        fs::create_dir_all(&native).unwrap();
        let out = Path::new(&f.paths.target_dir).join("release/build/foo-1/out");
        fs::create_dir_all(&out).unwrap();
        f.env.insert("OUT_DIR".into(), out.to_string_lossy().into_owned());
        let cmd = format!("{} -L native={}", f.cmdline(), native.display());
        let inv = parse_invocation(&cmd).unwrap();
        let key = |f: &Fixture| level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);

        // Benign files remain cacheable.
        fs::write(native.join("libdummy.a"), "first").unwrap();
        fs::write(native.join("libreal.a"), b"!<arch>\nINPUT(/ext/a.o)").unwrap();
        fs::write(native.join("libreal.so"), b"\x7fELF\0GROUP ( /ext/libfoo.so.1 )").unwrap();
        fs::write(native.join("link.ld"), "SECTIONS { . = 0x1000; .text : { *(.text) } }\n").unwrap();
        fs::write(native.join("id.lds"), "MY_GROUP (x)\nGROUPS (x)\nINPUT").unwrap();
        fs::write(out.join("gen.rs"), "const S: &str = \"GROUP ( /ext/libfoo.so.1 ) INPUT(/ext/a.o)\";\n").unwrap();
        let (_, complete, reason) = key(&f);
        assert!(complete && reason.is_none());

        for (in_out_dir, name, content) in [
            (false, "libfoo.so", "/* GNU ld script */\nGROUP ( /ext/libfoo.so.1 )\n"),
            (false, "libbar.a", "INPUT(/ext/a.o)\n"),
            (false, "link.x", "INCLUDE memory.x\n"),
            (false, "libbaz.so.1", ";INPUT (/ext/b.o)\n"),
            (false, "script.lds", "/* GNU ld script\n"),
            (true, "libout.so", "GROUP ( /ext/libout.so.1 )\n"),
        ] {
            let dir = if in_out_dir { &out } else { &native };
            let path = dir.join(name);
            let sibling = dir.join("libnative.so");
            fs::write(&sibling, b"\x7fELF-v1").unwrap();
            fs::write(&path, content).unwrap();
            let (k1_v1, complete, reason) = key(&f);
            assert!(!complete, "{name} should make key incomplete");
            assert_eq!(reason, Some("untracked build input"), "{name}");
            fs::write(&sibling, b"\x7fELF-v2").unwrap();
            let (k1_v2, complete, reason) = key(&f);
            assert!(!complete, "{name} should keep key incomplete");
            assert_eq!(reason, Some("untracked build input"), "{name}");
            assert_ne!(k1_v1, k1_v2, "sibling .so change must change k1 alongside {name}");
            fs::remove_file(&sibling).unwrap();
            fs::remove_file(&path).unwrap();
        }
        let (_, complete, reason) = key(&f);
        assert!(complete && reason.is_none());
    }

    #[cfg(unix)]
    #[test]
    fn unit_keys_share_one_hash_of_a_native_directory() {
        let mut f = Fixture::new("tree-memo-key");
        f.ctx.session = Some(f.dir.join("forge-session"));
        let native = Path::new(&f.paths.target_dir).join("native");
        fs::create_dir_all(&native).unwrap();
        fs::write(native.join("libx.a"), "first").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let cmd = format!("{} -L native={}", f.cmdline(), native.display());
        let first = f.key_of(&cmd);
        let memo = memo_dir(f.ctx.session.as_ref().unwrap());
        let answer = fs::read_dir(&memo).unwrap().next().unwrap().unwrap().path();
        fs::write(&answer, "0".repeat(64)).unwrap();
        assert_ne!(f.key_of(&cmd), first, "the second unit takes the remembered hash");
        fs::write(native.join("libx.a"), "other").unwrap();
        let changed = f.key_of(&cmd);
        f.ctx.session = None;
        assert_eq!(f.key_of(&cmd), changed);
    }

    #[cfg(windows)]
    #[test]
    fn only_the_null_device_can_replay_a_stdin_probe() {
        use std::os::windows::io::AsRawHandle;
        let null = fs::File::open("NUL").unwrap();
        assert!(windows_null_handle(null.as_raw_handle()));
        let file = fs::File::open(std::env::current_exe().unwrap()).unwrap();
        assert!(!windows_null_handle(file.as_raw_handle()));
        let (pipe, _writer) = io::pipe().unwrap();
        assert!(!windows_null_handle(pipe.as_raw_handle()));
    }

    #[test]
    fn probe_record_length_must_fit_the_payload() {
        assert_eq!(probe_streams(b"2\nokwarning"), Some((&b"ok"[..], &b"warning"[..])));
        assert_eq!(probe_streams(b"0\n"), Some((&b""[..], &b""[..])));
        assert!(probe_streams(b"4\nabc").is_none());
        assert!(probe_streams(format!("{}\n", usize::MAX).as_bytes()).is_none());
    }

    #[test]
    fn probes_are_cargos_questions_and_nothing_else() {
        let f = Fixture::new("probe");
        let key = |cmdline: &str, env: &[(&str, &str)]| {
            probe_key(&f.ctx, "/toolchain/bin/rustc", &args(cmdline), env.iter().map(|(k, v)| (k.to_string(), v.to_string())))
        };
        let info = "- --crate-name ___ --print=file-names --target aarch64-apple-darwin --crate-type bin --crate-type rlib \
                    --print=sysroot --print=split-debuginfo --print=crate-name --print=cfg -Wwarnings";
        let version = key("-vV", &[]).expect("the version is a probe");
        let host = key(&info.replace(" --target aarch64-apple-darwin", ""), &[]).expect("the host's cfg is a probe");
        let target = key(info, &[]).expect("the target's cfg is a probe");
        assert!(version != host && host != target);
        // Flags from RUSTFLAGS are part of the question; so is what rustc
        // reads from the environment, and nothing else of it.
        assert_ne!(key(&format!("{info} -C target-feature=+neon"), &[]).unwrap(), target);
        assert_ne!(key(info, &[("RUSTC_BOOTSTRAP", "1")]).unwrap(), target);
        assert_eq!(key(info, &[("HOME", "/somewhere"), ("CARGO_PKG_NAME", "x")]).unwrap(), target);
        // Another compiler has other answers.
        let mut other = f.ctx.clone();
        other.rustc_id = "rustc 2.0".into();
        assert_ne!(probe_key(&other, "/toolchain/bin/rustc", &args(info), std::iter::empty()).unwrap(), target);
        assert_ne!(probe_key(&f.ctx, "/other/bin/rustc", &args(info), std::iter::empty()).unwrap(), target);
        // Not probes: a compilation, a question about a source file, an
        // option this does not know, this machine's CPU.
        assert!(key(&f.cmdline(), &[]).is_none());
        assert!(key("src/lib.rs --crate-name foo --print=file-names", &[]).is_none());
        assert!(key("- --print cfg", &[]).is_some());
        assert!(key("- --print cfg -Zthreads=4 -Z unstable-options", &[]).is_some());
        assert!(key("- --print cfg -Z self-profile", &[]).is_none());
        assert!(key("- --print cfg -Zself-profile=profiles", &[]).is_none());
        assert!(key("- --print=cfg=result.txt", &[]).is_none());
        assert!(key("- --print cfg=result.txt", &[]).is_none());
        assert!(key("- --crate-type=bin", &[]).is_none());
        assert!(key("--version", &[]).is_none());
        assert!(key("-vV --sysroot /x", &[]).is_none());
        assert!(key(&format!("{info} --sysroot /x"), &[]).is_none());
        assert!(key(&format!("{info} -C target-cpu=native"), &[]).is_none());
        assert!(key(info, &[("RUST_TARGET_PATH", "/specs")]).is_none());
        #[cfg(windows)]
        assert!(key(info, &[("Rust_Target_Path", "/specs")]).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn manifest_reader_cache_hits_and_invalidates_on_change() {
        let dir = store::test_dir("manifest-reader-cache");
        let deps = dir.join("deps");
        fs::create_dir_all(&deps).unwrap();
        let dylib = deps.join("libpm-0123456789abcdef.dylib");
        fs::write(&dylib, b"plain proc-macro binary").unwrap();
        // Ensure settled timestamp on coarse filesystems.
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(!dylib_reads_manifest(&dylib));
        let cache = manifest_reader_file(&dylib);
        let recorded = fs::read_to_string(&cache).unwrap();
        assert!(recorded.starts_with("1\t0\t"), "{recorded}");

        // Tamper the cached bool while preserving the stamp to prove the cache is consulted.
        let tampered = recorded.replacen("1\t0\t", "1\t1\t", 1);
        fs::write(&cache, tampered).unwrap();
        assert!(dylib_reads_manifest(&dylib));

        // Overwrite the dylib while preserving mtime: ctime/size change must invalidate cache.
        let orig_mtime = fs::metadata(&dylib).unwrap().modified().unwrap();
        fs::write(&dylib, b"plain proc-macro binary without manifest ref!").unwrap();
        fs::File::options().write(true).open(&dylib).unwrap().set_modified(orig_mtime).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(!dylib_reads_manifest(&dylib));

        // Now include CARGO_MANIFEST_DIR and verify cache updates to true.
        fs::write(&dylib, b"reads CARGO_MANIFEST_DIR at runtime").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(dylib_reads_manifest(&dylib));
        assert!(fs::read_to_string(&cache).unwrap().starts_with("1\t1\t"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn uncacheable_non_extern_unit_skips_forge_ids() {
        let mut f = Fixture::new("skip-non-extern");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let t = &f.paths.target_dir;
        let cmd = format!(
            "--crate-name app --edition=2021 src/main.rs --crate-type bin --emit=dep-info,link \
             -C incremental={t}/debug/incremental -C metadata=abc -C extra-filename=-abc \
             --out-dir {t}/release/deps"
        );
        let inv = parse_invocation(&cmd).unwrap();
        assert!(!inv.can_be_extern());
        assert_eq!(inv.uncacheable, Some("incremental"));
        let lib_test = format!("{} --test", f.cmdline());
        assert!(!parse_invocation(&lib_test).unwrap().can_be_extern());
        assert!(parse_invocation(&f.cmdline()).unwrap().can_be_extern());

        let out = &f.paths.out_dir;
        let script = format!("printf 'elf-binary' > {out}/app-abc; printf '{out}/app-abc: src/main.rs\\n' > {out}/app-abc.d");
        let store = Store::new(&f.ctx.store_root);
        let unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            ctx: &f.ctx,
            inv: &inv,
            paths: &f.paths,
            store: &store,
            k1: String::new(),
            complete: false,
            sdkroot: None,
            clippy: false,
        };
        assert_eq!(unit.compile(&["/bin/sh".into()], &["-c".into(), script], &[], inv.uncacheable, &HashMap::new()), 0);
        assert!(!id_file(Path::new(&format!("{out}/app-abc"))).exists());
        let log = fs::read_to_string(&session).unwrap();
        assert!(log.contains("miss\tapp\t0\t") && log.trim_end().ends_with("\tincremental"), "{log}");
    }

    #[cfg(unix)]
    #[test]
    fn put_reuses_inputs_match_hashes() {
        let c = Checkout::new("reuse-hashes");
        let inv = parse_invocation(&c.cmd).unwrap();
        let src = c.root.join("crates/foo/src/lib.rs");
        std::thread::sleep(std::time::Duration::from_millis(30));
        let read_started = SystemTime::now();
        let (data, stamp) = read_with_stamp(&src).unwrap();
        assert!(stamp.is_some());
        let real_sha = sha256::hex_of(&data);
        let stored_key = c.f.paths.norm_input(src.to_str().unwrap()).into_owned();
        // Put a sentinel digest with the matching settled stamp into prev_hashes
        // to prove Unit::put reuses it without re-reading the file.
        let sentinel = "f".repeat(64);
        assert_ne!(sentinel, real_sha);
        let mut prev_hashes = HashMap::new();
        prev_hashes.insert(stored_key.clone(), Some(HashedInput { sha: sentinel.clone(), stamp: stamp.clone(), read_started, cargo_lint: Some(false) }));

        let out = &c.f.paths.out_dir;
        let script = format!(
            "printf 'rlib' > {out}/libfoo-abc.rlib; printf '%s\\n' '{out}/libfoo-abc.rlib: {src}' '' '{src}:' '' > {out}/foo-abc.d",
            src = src.display()
        );
        let store = Store::new(&c.f.ctx.store_root);
        let k1 = c.key_in(&c.cmd, &c.root);
        let unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            ctx: &c.f.ctx,
            inv: &inv,
            paths: &c.f.paths,
            store: &store,
            k1: k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
        };
        assert_eq!(unit.compile(&["/bin/sh".into()], &["-c".into(), script.clone()], &[], None, &prev_hashes), 0);
        let (_, m) = store.manifests(&k1).next().unwrap();
        assert_eq!(m.inputs, vec![(stored_key.clone(), sentinel)]);

        // If `read_started` predates the file's ctime (not settled when read),
        // Unit::put must re-hash from disk instead of reusing the sentinel.
        let unsettled = Checkout::new("reuse-hashes-unsettled");
        let unsettled_src = unsettled.root.join("crates/foo/src/lib.rs");
        std::thread::sleep(std::time::Duration::from_millis(30));
        let (u_data, u_stamp) = read_with_stamp(&unsettled_src).unwrap();
        let u_real_sha = sha256::hex_of(&u_data);
        let u_stored_key = unsettled.f.paths.norm_input(unsettled_src.to_str().unwrap()).into_owned();
        let mut unsettled_hashes = HashMap::new();
        unsettled_hashes.insert(
            u_stored_key.clone(),
            Some(HashedInput {
                sha: "e".repeat(64),
                stamp: u_stamp,
                read_started: UNIX_EPOCH,
                cargo_lint: Some(false),
            }),
        );
        let u_out = &unsettled.f.paths.out_dir;
        let u_script = format!(
            "printf 'rlib' > {u_out}/libfoo-abc.rlib; printf '%s\\n' '{u_out}/libfoo-abc.rlib: {src}' '' '{src}:' '' > {u_out}/foo-abc.d",
            src = unsettled_src.display()
        );
        let u_store = Store::new(&unsettled.f.ctx.store_root);
        let u_k1 = unsettled.key_in(&unsettled.cmd, &unsettled.root);
        let u_inv = parse_invocation(&unsettled.cmd).unwrap();
        let u_unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            ctx: &unsettled.f.ctx,
            inv: &u_inv,
            paths: &unsettled.f.paths,
            store: &u_store,
            k1: u_k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
        };
        assert_eq!(u_unit.compile(&["/bin/sh".into()], &["-c".into(), u_script], &[], None, &unsettled_hashes), 0);
        let (_, um) = u_store.manifests(&u_k1).next().unwrap();
        assert_eq!(um.inputs, vec![(u_stored_key, u_real_sha)]);
    }

    #[test]
    fn key_ignores_where_the_project_lives() {
        let a = Fixture::new("reloc-a");
        let b = Fixture::new("reloc-b");
        assert_ne!(a.paths.target_dir, b.paths.target_dir);
        assert_eq!(a.key_of(&a.cmdline()), b.key_of(&b.cmdline()));
        // Rendering-only flags do not matter either.
        assert_eq!(a.key_of(&a.cmdline()), a.key_of(&format!("{} --diagnostic-width=80", a.cmdline())));
        // But a path crate is tied to its directory: never shared by name.
        let cmd = a.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let k = |cwd: &str| level1_key(&a.ctx, &inv, cwd, &a.paths, &a.env, &[], true).0;
        assert_ne!(k("/home/me/project-one"), k("/home/me/project-two"));
    }

    /// A checkout of a workspace with one crate, and the unit of that crate.
    #[cfg(unix)]
    struct Checkout {
        f: Fixture,
        root: PathBuf,
        cmd: String,
    }

    #[cfg(unix)]
    impl Checkout {
        fn new(name: &str) -> Checkout {
            let mut f = Fixture::new(name);
            let root = f.dir.canonicalize().unwrap().join("proj");
            let member = root.join("crates/foo");
            fs::create_dir_all(member.join("src")).unwrap();
            fs::write(member.join("src/lib.rs"), "pub fn foo() {}\n").unwrap();
            let target = root.join("target").to_str().unwrap().to_owned();
            f.paths = Paths { out_dir: format!("{target}/release/deps"), target_dir: target, build_out: None, workspace: None };
            fs::remove_file(Path::new(&f.paths.out_dir).join("libdep-1.rmeta")).unwrap();
            f.ctx.workspace_root = Some(root.clone());
            f.env.insert("CARGO_MANIFEST_DIR".into(), member.to_str().unwrap().into());
            f.env.insert("CARGO_MANIFEST_PATH".into(), member.join("Cargo.toml").to_str().unwrap().into());
            let cmd = format!("--crate-name foo crates/foo/src/lib.rs --crate-type lib --emit=dep-info,metadata,link -C metadata=abc -C extra-filename=-abc --out-dir {}", f.paths.out_dir);
            let mut c = Checkout { f, root, cmd };
            c.f.paths.workspace = c.workspace(&c.cmd);
            c
        }

        fn workspace(&self, cmd: &str) -> Option<Workspace> {
            Workspace::of(&self.f.ctx, &parse_invocation(cmd).unwrap(), &self.root, self.f.env.get("CARGO_MANIFEST_DIR").map(String::as_str))
        }

        fn key_in(&self, cmd: &str, cwd: &Path) -> String {
            level1_key(&self.f.ctx, &parse_invocation(cmd).unwrap(), cwd.to_str().unwrap(), &self.f.paths, &self.f.env, &[], false).0
        }

        /// "Compiles" the unit: the fake rustc writes `rlib` and the dep-info
        /// `rule` and `env`. Returns what became of it.
        fn compile(&self, rlib: &str, env: &str) -> String {
            let inv = parse_invocation(&self.cmd).unwrap();
            let out = &self.f.paths.out_dir;
            let source = self.root.join("crates/foo/src/lib.rs");
            let script = format!(
                "printf '%s' '{rlib}' > {out}/libfoo-abc.rlib; printf '%s\\n' '{out}/libfoo-abc.rlib: {src}' '' '{src}:' '' {env} > {out}/foo-abc.d",
                src = source.display()
            );
            let session = self.f.dir.join("session");
            let _ = fs::remove_file(&session);
            fs::File::create_new(&session).unwrap();
            let ctx = Ctx { session: Some(session.clone()), ..self.f.ctx.clone() };
            let store = Store::new(&ctx.store_root);
            let unit = Unit { llvm_only_marker: None, uses_forge: false, ctx: &ctx, inv: &inv, paths: &self.f.paths, store: &store, k1: self.key_in(&self.cmd, &self.root), complete: true, sdkroot: None, clippy: false };
            assert_eq!(unit.compile(&["/bin/sh".into()], &["-c".into(), script], &[], None, &HashMap::new()), 0);
            fs::read_to_string(session).unwrap().trim().rsplit('\t').next().unwrap().to_owned()
        }
    }

    #[test]
    #[cfg(unix)]
    fn a_workspace_crate_has_one_key_in_every_checkout() {
        let (a, b) = (Checkout::new("checkout-a"), Checkout::new("checkout-b-longer"));
        assert!(a.f.paths.workspace.is_some());
        let key = a.key_in(&a.cmd, &a.root);
        assert_eq!(key, b.key_in(&b.cmd, &b.root));
        // A source named by its whole path is the same source; the place in
        // the workspace matters.
        let whole = |c: &Checkout| c.cmd.replace("crates/foo", c.root.join("crates/foo").to_str().unwrap());
        assert_eq!(a.key_in(&whole(&a), &a.root), b.key_in(&whole(&b), &b.root));
        assert_ne!(key, a.key_in(&a.cmd, &a.root.join("crates")));
        // Any other flag may put the path in the output.
        let flag = |c: &Checkout| c.key_in(&format!("{} --cfg here=\"{}\"", c.cmd, c.root.display()), &c.root);
        assert_ne!(flag(&a), flag(&b));
        // Without the workspace (FORGE_RELOCATE_WORKSPACE=0) the checkout is
        // in the key.
        let (mut a, mut b) = (a, b);
        a.f.paths.workspace = None;
        b.f.paths.workspace = None;
        assert_ne!(a.key_in(&a.cmd, &a.root), b.key_in(&b.cmd, &b.root));
        assert!(!tracks_env("FORGE_RELOCATE_WORKSPACE") && !tracks_env("__FORGE_WORKSPACE_ROOT"));
        assert!(!tracks_env("FORGE_OFFLINE"));
        assert!(!tracks_env(crate::timings::ENV));
        // What rustc no longer sees cannot have been in the key.
        assert!(FRONT_END_ONLY_ENV.iter().all(|name| !tracks_env(name)));
    }

    #[test]
    fn parallel_map_keeps_the_order_and_stops_after_a_failure() {
        for workers in [1, 4] {
            let all = parallel_map((0..40).collect(), workers, |x: u32| x * 2, |_| false);
            assert_eq!(all, (0..40).map(|x| Some(x * 2)).collect::<Vec<_>>());
            // Results before the failure are all there; the one after it,
            // with one thread, is never computed.
            let stopped = parallel_map((0..40).collect(), workers, |x: u32| x, |&x| x == 10);
            assert!(stopped[..=10].iter().all(Option::is_some));
            if workers == 1 {
                assert!(stopped[11..].iter().all(Option::is_none));
            }
        }
        assert!(parallel_map(Vec::<u8>::new(), 4, |x| x, |_| false).is_empty());
    }

    #[test]
    #[cfg(unix)]
    fn a_workspace_is_found_by_any_spelling_and_not_where_paths_are_decided() {
        let mut c = Checkout::new("spelling");
        let key = c.key_in(&c.cmd, &c.root);
        let root = c.root.to_str().unwrap().to_owned();
        let same = Workspace { real: root.clone(), spelled: root.clone(), manifest_dir: format!("{root}/crates/foo") };
        assert_eq!(c.workspace(&c.cmd), Some(same.clone()));
        assert_eq!(same.remap_args().collect::<Vec<_>>(), [format!("--remap-path-prefix={root}=/forge-workspace")]);
        for flag in ["--remap-path-prefix=/x=/y", "-C instrument-coverage", "-C incremental=/x", "-Zremap-cwd-prefix=."] {
            assert_eq!(c.workspace(&format!("{} {flag}", c.cmd)), None, "{flag}");
        }
        let link = c.f.dir.canonicalize().unwrap().join("link");
        std::os::unix::fs::symlink(&c.root, &link).unwrap();
        c.f.env.insert("CARGO_MANIFEST_DIR".into(), link.join("crates/foo").to_str().unwrap().into());
        let linked = c.workspace(&c.cmd).unwrap();
        assert_eq!(linked, Workspace { real: root, spelled: link.to_str().unwrap().into(), manifest_dir: link.join("crates/foo").to_str().unwrap().into() });
        assert_eq!(linked.remap_args().count(), 2);
        c.f.paths.workspace = Some(linked);
        c.f.env.insert("CARGO_MANIFEST_PATH".into(), link.join("crates/foo/Cargo.toml").to_str().unwrap().into());
        assert_eq!(key, c.key_in(&c.cmd, &c.root), "the spelling is not in the key");
        // A package elsewhere.
        c.f.env.insert("CARGO_MANIFEST_DIR".into(), c.f.dir.to_str().unwrap().into());
        assert_eq!(c.workspace(&c.cmd), None);
        c.f.ctx.workspace_root = None;
        assert_eq!(c.workspace(&c.cmd), None);
    }

    #[test]
    fn workspace_paths_in_dep_info_are_the_current_checkout_s() {
        let paths = |root: &str, spelled: &str| Paths {
            target_dir: format!("{spelled}/target"),
            out_dir: format!("{spelled}/target/release/deps"),
            build_out: None,
            workspace: Some(Workspace { real: root.into(), spelled: spelled.into(), manifest_dir: spelled.into() }),
        };
        let rule = |root: &str, spelled: &str| {
            let esc = |s: &str| s.replace(' ', "\\ ");
            let (real, src) = (esc(root), esc(spelled));
            format!("{spelled}/target/release/deps/x.rmeta: src/lib.rs {src}/a.rs {real}/b.rs {src}/target/g.rs\n\n{src}/a.rs:\n{real}/b.rs:\n{src}/target/g.rs:\n# env-dep:HERE={spelled}/x\n")
        };
        let checkouts = [("/w/one", "/w/one"), ("/private/var/two", "/var/two"), ("/x/a b/c", "/x/a b/c"), ("/real", "/a/longer/link to it")];
        for from in checkouts {
            let text = rule(from.0, from.1);
            let saved = paths(from.0, from.1).depinfo_paths(&text, false).unwrap().into_owned();
            assert!(!saved.contains(from.0) && !saved.contains(from.1), "{saved}");
            assert_eq!(paths(from.0, from.1).depinfo_paths(&saved, true).unwrap(), text);
        }
        // With one spelling each, also from one checkout to another.
        let saved = paths("/w/one", "/w/one").depinfo_paths(&rule("/w/one", "/w/one"), false).unwrap().into_owned();
        assert_eq!(paths("/x/a b/c", "/x/a b/c").depinfo_paths(&saved, true).unwrap(), rule("/x/a b/c", "/x/a b/c"));

        let p = paths("/w/one", "/w/one");
        assert_eq!(p.norm_input("/w/one/src/lib.rs"), "$WORKSPACE/src/lib.rs");
        assert_eq!(p.norm_input("/w/one/target/g.rs"), "$TARGET/g.rs");
        assert_eq!(p.norm_input("/w/one-more/src/lib.rs"), "/w/one-more/src/lib.rs");
        assert_eq!(p.resolve_input("$WORKSPACE/src/lib.rs").unwrap().as_ref(), Path::new("/w/one/src/lib.rs"));
        // What rustc remapped is real again for cargo and the reader.
        let p = Paths { build_out: Some(("/t d/build/x/out".into(), "/forge-out-dir/x".into())), ..p };
        assert_eq!(p.unmap("--> /forge-workspace/target/g.rs:1:2"), "--> /w/one/target/g.rs:1:2");
        assert_eq!(p.unmap("--> /forge-out-dir/x/g.rs:1:2 /forge-out-dir/xy/g.rs"), "--> /t d/build/x/out/g.rs:1:2 /forge-out-dir/xy/g.rs");
        assert_eq!(
            p.unmap_depinfo("x: /forge-workspace/a.rs /forge-out-dir/x/g.rs\n\n/forge-out-dir/x/g.rs:\n# env-dep:A=/forge-workspace\n"),
            "x: /w/one/a.rs /t\\ d/build/x/out/g.rs\n\n/t\\ d/build/x/out/g.rs:\n# env-dep:A=/forge-workspace\n"
        );
        // A checkout whose own name is the placeholder's.
        let p = paths("/w/forge-workspace", "/w/forge-workspace");
        assert_eq!(p.unmap_depinfo("/w/forge-workspace/t/x: /forge-workspace/a.rs\n"), "/w/forge-workspace/t/x: /w/forge-workspace/a.rs\n");
    }

    #[test]
    fn build_out_is_unmapped_without_workspace() {
        let p = Paths {
            target_dir: "/t".into(),
            out_dir: "/t/release/deps".into(),
            build_out: Some(("/t d/build/x/out".into(), "/forge-out-dir/x".into())),
            workspace: None,
        };
        assert_eq!(p.unmap("--> /forge-out-dir/x/g.rs:1:2 /forge-out-dir/xy/g.rs"), "--> /t d/build/x/out/g.rs:1:2 /forge-out-dir/xy/g.rs");
        assert_eq!(
            p.unmap_depinfo("x: /forge-out-dir/x/g.rs\n\n/forge-out-dir/x/g.rs:\n"),
            "x: /t\\ d/build/x/out/g.rs\n\n/t\\ d/build/x/out/g.rs:\n"
        );
    }

    #[test]
    #[cfg(windows)]
    fn windows_backslash_paths_are_unmapped_and_escaped() {
        let p = Paths {
            target_dir: r"C:\work\repo\target".into(),
            out_dir: r"C:\work\repo\target\release\deps".into(),
            build_out: Some((r"C:\t d\build\x\out".into(), "/forge-out-dir/x".into())),
            workspace: Some(Workspace {
                real: r"C:\work\repo".into(),
                spelled: r"C:\work\repo".into(),
                manifest_dir: r"C:\work\repo".into(),
            }),
        };
        assert_eq!(p.unmap(r"--> /forge-workspace\sub\mod.rs:1:2"), r"--> C:\work\repo\sub\mod.rs:1:2");
        assert_eq!(p.unmap(r"--> /forge-out-dir/x\gen.rs:1:2"), r"--> C:\t d\build\x\out\gen.rs:1:2");
        assert_eq!(
            p.unmap(r#"{"file_name":"/forge-workspace\\sub\\mod.rs","rendered":" --> /forge-workspace\\sub\\mod.rs:1:1"}"#),
            r#"{"file_name":"C:\\work\\repo\\sub\\mod.rs","rendered":" --> C:\\work\\repo\\sub\\mod.rs:1:1"}"#
        );
        assert_eq!(
            p.unmap(r#"{"file_name":"/forge-out-dir/x\\gen.rs"}"#),
            r#"{"file_name":"C:\\t d\\build\\x\\out\\gen.rs"}"#
        );
        assert_eq!(
            p.unmap_depinfo("x: /forge-workspace\\a.rs /forge-out-dir/x\\gen.rs\n\n/forge-workspace\\a.rs:\n/forge-out-dir/x\\gen.rs:\n"),
            "x: C:\\work\\repo\\a.rs C:\\t\\ d\\build\\x\\out\\gen.rs\n\nC:\\work\\repo\\a.rs:\nC:\\t\\ d\\build\\x\\out\\gen.rs:\n"
        );
        assert_eq!(replace_path(r"C:\proj\ 2\a.rs", r"C:\proj", "X", Text::Inputs), r"C:\proj\ 2\a.rs");
    }

    #[test]
    fn unit_compile_unmaps_build_out_depinfo_without_workspace() {
        let mut f = Fixture::new("compile-build-out-unmap");
        let build_out = f.dir.join("build-out");
        fs::create_dir_all(&build_out).unwrap();
        let generated = build_out.join("gen.rs");
        fs::write(&generated, "pub fn gen() {}\n").unwrap();
        f.paths.workspace = None;
        f.paths.build_out = Some((build_out.to_str().unwrap().into(), "/forge-out-dir/foo".into()));
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let store = Store::new(&f.ctx.store_root);
        let k1 = "a".repeat(64);
        let unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            ctx: &f.ctx,
            inv: &inv,
            paths: &f.paths,
            store: &store,
            k1: k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
        };
        #[cfg(unix)]
        let (compiler, args) = {
            let out = inv.out_dir.display();
            (
                vec!["/bin/sh".into()],
                vec![
                    "-c".into(),
                    format!("printf 'ok' > \"{out}/libfoo-abc.rlib\"; printf 'libfoo-abc.rlib: /forge-out-dir/foo/gen.rs\\n\\n/forge-out-dir/foo/gen.rs:\\n' > \"{out}/foo-abc.d\""),
                ],
            )
        };
        #[cfg(windows)]
        let (compiler, args) = {
            let out = inv.out_dir.to_string_lossy().replace('/', "\\");
            let rustc = f.dir.join("rustc.cmd");
            let script = format!(
                "@echo off\r\necho ok>\"{out}\\libfoo-abc.rlib\"\r\n(\r\necho libfoo-abc.rlib: /forge-out-dir/foo/gen.rs\r\necho.\r\necho /forge-out-dir/foo/gen.rs:\r\n)>\"{out}\\foo-abc.d\"\r\n"
            );
            fs::write(&rustc, script).unwrap();
            (vec![rustc.to_str().unwrap().into()], Vec::<String>::new())
        };
        assert_eq!(unit.compile(&compiler, &args, &[], None, &HashMap::new()), 0);
        let dep = fs::read_to_string(inv.out_dir.join("foo-abc.d")).unwrap();
        assert!(!dep.contains("/forge-out-dir/foo"), "{dep}");
        assert!(dep.contains(&format!("{}/gen.rs", build_out.display())), "{dep}");
        let (_, m) = store.manifests(&k1).next().unwrap();
        let cached = String::from_utf8(store.read_replay(&m.depinfo.unwrap().1).unwrap()).unwrap();
        assert!(!cached.contains("/forge-out-dir/foo"), "{cached}");
        assert!(cached.contains("$FORGE{BUILD_OUT}/gen.rs"), "{cached}");
    }

    #[test]
    #[cfg(windows)]
    fn windows_json_diagnostics_relocate_across_checkouts() {
        let ws = Workspace {
            real: r"C:\work\real_a".into(),
            spelled: r"C:\work\link_a".into(),
            manifest_dir: r"C:\work\link_a".into(),
        };
        assert!(ws.leaks_into(br#"{"file_name":"C:\\work\\link_a\\sub\\mod.rs"}"#));
        assert!(ws.leaks_into(br#"{"file_name":"C:\\work\\real_a\\sub\\mod.rs"}"#));
        assert!(!ws.leaks_into(br#"{"file_name":"C:\\work\\other\\sub\\mod.rs"}"#));

        let paths_a = Paths {
            target_dir: r"C:\work\link_a\target".into(),
            out_dir: r"C:\work\link_a\target\release\deps".into(),
            build_out: None,
            workspace: Some(ws),
        };
        let paths_b = Paths {
            target_dir: r"C:\work\repo_b\target".into(),
            out_dir: r"C:\work\repo_b\target\release\deps".into(),
            build_out: None,
            workspace: Some(Workspace {
                real: r"C:\work\repo_b".into(),
                spelled: r"C:\work\repo_b".into(),
                manifest_dir: r"C:\work\repo_b".into(),
            }),
        };
        let msg_a = r#"{"file_name":"C:\\work\\link_a\\sub\\mod.rs","other":"C:\\work\\real_a\\sub\\other.rs"}"#;
        let templated = paths_a.to_template(msg_a).unwrap();
        assert!(!templated.contains("link_a") && !templated.contains("real_a"), "{templated}");
        assert_eq!(
            paths_b.expand_template(&templated).unwrap(),
            r#"{"file_name":"C:\\work\\repo_b\\sub\\mod.rs","other":"C:\\work\\repo_b\\sub\\other.rs"}"#
        );

        let mut a = Fixture::new("win-json-a");
        let mut b = Fixture::new("win-json-b");
        b.ctx.store_root = a.ctx.store_root.clone();
        let root_a = a.dir.join("repo_a");
        let root_b = b.dir.join("repo_b");
        for root in [&root_a, &root_b] {
            fs::create_dir_all(root.join("sub")).unwrap();
            fs::write(root.join("sub/mod.rs"), "pub fn m() {}\n").unwrap();
            fs::create_dir_all(root.join("target/release/deps")).unwrap();
        }
        let make_paths = |root: &Path| {
            let s = root.to_str().unwrap().to_owned();
            Paths {
                target_dir: format!(r"{s}\target"),
                out_dir: format!(r"{s}\target\release\deps"),
                build_out: None,
                workspace: Some(Workspace { real: s.clone(), spelled: s.clone(), manifest_dir: s }),
            }
        };
        a.paths = make_paths(&root_a);
        b.paths = make_paths(&root_b);
        let cmd_for = |p: &Paths| {
            format!(
                "--crate-name foo src/lib.rs --crate-type lib --emit=dep-info,metadata,link -C metadata=abc -C extra-filename=-abc --error-format=json --out-dir {}",
                p.out_dir
            )
        };
        let (cmd_a, cmd_b) = (cmd_for(&a.paths), cmd_for(&b.paths));
        let (inv_a, inv_b) = (parse_invocation(&cmd_a).unwrap(), parse_invocation(&cmd_b).unwrap());
        let k1 = "b".repeat(64);
        let rkey = rendered_key(&k1, &inv_a);
        assert_eq!(rkey, rendered_key(&k1, &inv_b));

        let rustc = a.dir.join("rustc.cmd");
        let out_a = &a.paths.out_dir;
        let script = format!(
            "@echo off\r\necho ok>\"{out_a}\\libfoo-abc.rlib\"\r\n(\r\necho libfoo-abc.rlib: /forge-workspace\\sub\\mod.rs\r\necho.\r\necho /forge-workspace\\sub\\mod.rs:\r\n)>\"{out_a}\\foo-abc.d\"\r\necho {{\"$message_type\":\"diagnostic\",\"message\":\"unused\",\"spans\":[{{\"file_name\":\"/forge-workspace\\\\sub\\\\mod.rs\"}}],\"rendered\":\" --> /forge-workspace\\\\sub\\\\mod.rs:1:1\\n\"}} 1>&2\r\n"
        );
        fs::write(&rustc, script).unwrap();
        let store = Store::new(&a.ctx.store_root);
        let unit_a = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            ctx: &a.ctx,
            inv: &inv_a,
            paths: &a.paths,
            store: &store,
            k1: k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
        };
        assert_eq!(unit_a.compile(&[rustc.to_str().unwrap().into()], &[], &[], None, &HashMap::new()), 0);

        let (manifest_path, manifest) = store.manifests(&rkey).next().expect("stored manifest");
        let stored_stderr = String::from_utf8(store.read_replay(&manifest.stderr).unwrap()).unwrap();
        assert!(!stored_stderr.contains("repo_a"), "{stored_stderr}");
        assert!(stored_stderr.contains("$FORGE{WORKSPACE_JSON}"), "{stored_stderr}");

        let unit_b = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            ctx: &b.ctx,
            inv: &inv_b,
            paths: &b.paths,
            store: &store,
            k1,
            complete: true,
            sdkroot: None,
            clippy: false,
        };
        unit_b.restore(&rkey, &manifest_path, &manifest).unwrap();
        let restored = b.paths.expand_template(&stored_stderr).unwrap();
        let esc_b = root_b.to_str().unwrap().replace('\\', r"\\");
        assert!(!restored.contains("repo_a"), "{restored}");
        assert!(restored.contains(&format!(r#""file_name":"{esc_b}\\sub\\mod.rs""#)), "{restored}");
        assert!(restored.contains(&format!(r" --> {esc_b}\\sub\\mod.rs:1:1")), "{restored}");
    }

    #[test]
    fn only_whole_paths_are_replaced() {
        let inputs = |text: &str| replace_path(text, "/tmp/proj", "X", Text::Inputs).into_owned();
        assert_eq!(inputs("/tmp/proj/a.rs /tmp/proj\n/tmp/proj/b.rs:\n/tmp/proj:\n"), "X/a.rs X\nX/b.rs:\nX:\n");
        for other in ["/tmp/proj~shared/a.rs", "/tmp/proj-2/a.rs", "/tmp/proj\\ 2/a.rs", "/tmp/proj,v/a.rs", "/tmp/proj'/a.rs", "/tmp/proj:x/a.rs", "/tmp/proj=/a.rs", "/tmp/projé/a.rs", "/b/tmp/proj/a.rs", "b\\ /tmp/proj/a.rs"] {
            for text in [other.to_owned(), format!("src/lib.rs {other} src/b.rs"), format!("{other}:\n")] {
                assert_eq!(inputs(&text), text);
            }
        }
        let message = |text: &str| replace_path(text, "/tmp/proj", "X", Text::Message).into_owned();
        assert_eq!(message(r#"{"file":"/tmp/proj/a.rs","rendered":"\u001b[1;94m--> \u001b[0m/tmp/proj/a.rs:1\n/tmp/proj\n\"/tmp/proj\" `/tmp/proj`"}"#),
            r#"{"file":"X/a.rs","rendered":"\u001b[1;94m--> \u001b[0mX/a.rs:1\nX\n\"X\" `X`"}"#);
        for other in ["/tmp/proj~shared/a.rs", "/tmp/proj shared/a.rs", "/tmp/proj-2", "/b/tmp/proj/a.rs", "b/m/tmp/proj", r"b\\n/tmp/proj/"] {
            assert_eq!(message(&format!("--> {other}")), format!("--> {other}"));
        }
        // The same through dep-info as a whole: nothing is lost or moved.
        let ws = Workspace { real: "/tmp/proj".into(), spelled: "/tmp/proj".into(), manifest_dir: "/tmp/proj".into() };
        let paths = Paths { target_dir: "/out".into(), out_dir: "/out/deps".into(), build_out: None, workspace: Some(ws) };
        let text = "/out/deps/x.d: /tmp/proj/a.rs /tmp/proj~shared/input.rs\n\n/tmp/proj/a.rs:\n/tmp/proj~shared/input.rs:\n";
        let saved = paths.depinfo_paths(text, false).unwrap();
        assert_eq!(saved, "$FORGE{OUT}/x.d: $FORGE{WORKSPACE}/a.rs /tmp/proj~shared/input.rs\n\n$FORGE{WORKSPACE}/a.rs:\n/tmp/proj~shared/input.rs:\n");
        assert_eq!(paths.depinfo_paths(&saved, true).unwrap(), text);
    }

    #[test]
    fn both_spellings_of_the_root_are_restored_where_there_is_one() {
        let paths = |real: &str, spelled: &str| Paths {
            target_dir: format!("{spelled}/target"),
            out_dir: format!("{spelled}/target/release/deps"),
            build_out: None,
            workspace: Some(Workspace { real: real.into(), spelled: spelled.into(), manifest_dir: spelled.into() }),
        };
        let rule = |real: &str, spelled: &str| format!("{spelled}/target/release/deps/x.d: {spelled}/a.rs {real}/b.rs\n\n{spelled}/a.rs:\n{real}/b.rs:\n");
        let message = |real: &str, spelled: &str| format!("{{\"file\":\"{spelled}/a.rs\",\"other\":\"{real}/b.rs\"}}\n");
        let checkouts = [("/private/var/link", "/var/link"), ("/w/one", "/w/one"), ("/r", "/a/longer/link"), ("/x/a b", "/x/a b")];
        for from in checkouts {
            let (linked, saved_message) = (paths(from.0, from.1), message(from.0, from.1));
            let rule_text = rule(&from.0.replace(' ', "\\ "), from.1).replace(" /x/a b", " /x/a\\ b").replace("\n/x/a b", "\n/x/a\\ b");
            let saved = linked.depinfo_paths(&rule_text, false).unwrap();
            assert_eq!(saved.contains("$FORGE{WORKSPACE_REAL}"), from.0 != from.1);
            let saved_message = linked.to_template(&saved_message).unwrap();
            let to = paths("/w/two", "/w/two");
            assert_eq!(to.depinfo_paths(&saved, true).unwrap(), rule("/w/two", "/w/two"));
            assert_eq!(to.expand_template(&saved_message).unwrap(), message("/w/two", "/w/two"));
        }
        // What has no value here is not restored.
        let to = paths("/w/two", "/w/two");
        for marker in ["$FORGE{BUILD_OUT}", "$FORGE{NEW}"] {
            assert!(to.depinfo_paths(&format!("x: {marker}/a.rs\n"), true).is_none());
            assert!(to.depinfo_paths(&format!("{marker}\n"), true).is_none());
            assert!(to.expand_template(marker).is_none());
        }
        let alone = Paths { workspace: None, ..to };
        assert!(alone.depinfo_paths("x: $FORGE{WORKSPACE_REAL}/a.rs\n", true).is_none());
    }

    #[test]
    #[cfg(unix)]
    fn only_a_unit_that_does_not_know_its_checkout_is_shared() {
        let (mut a, mut b) = (Checkout::new("share-a"), Checkout::new("share-b"));
        b.f.ctx.store_root = a.f.ctx.store_root.clone();
        let store = Store::new(&a.f.ctx.store_root);
        let k1 = a.key_in(&a.cmd, &a.root);
        let found = |c: &Checkout| store.manifests(&k1).find(|(_, m)| inputs_match(m, &c.f.paths, false, |k| c.f.env.get(k).cloned(), &mut HashMap::new()));

        // The path in an output, by either name: not stored at all.
        assert_eq!(a.compile(&format!("<{}>", a.root.display()), ""), "output embeds the workspace path");
        assert_eq!(store.manifests(&k1).count(), 0);
        let mut named = Checkout::new("share-link");
        let link = named.f.dir.join("link");
        std::os::unix::fs::symlink(&named.root, &link).unwrap();
        named.f.paths.workspace.as_mut().unwrap().spelled = link.to_str().unwrap().into();
        assert_eq!(named.compile(&format!("<{}/src>", link.display()), ""), "output embeds the workspace path");

        // The variable read, though the output does not show it.
        let read = format!("'# env-dep:CARGO_MANIFEST_DIR={}'", a.root.join("crates/foo").display());
        assert_eq!(a.compile("code", &read), "stored for this checkout only");
        assert!(found(&a).is_some() && found(&b).is_none());
        for (path, _) in store.manifests(&k1).collect::<Vec<_>>() {
            fs::remove_file(path).unwrap();
        }

        // A proc-macro in reach that looks for the package: rustc says
        // nothing of what it read.
        let mac = Path::new(&a.f.paths.out_dir).join("libmac-1.dylib");
        fs::write(&mac, "reads CARGO_MANIFEST_DIR").unwrap();
        let with_macro = format!("{} -L dependency={}", a.cmd, a.f.paths.out_dir);
        let alone = std::mem::replace(&mut a.cmd, with_macro);
        assert_eq!(a.compile("code", ""), "stored for this checkout only");
        assert!(found(&a).is_some() && found(&b).is_none());
        for (path, _) in store.manifests(&k1).collect::<Vec<_>>() {
            fs::remove_file(path).unwrap();
        }
        fs::write(&mac, "reads nothing of the package").unwrap();
        assert!(!parse_invocation(&a.cmd).unwrap().loads_manifest_reader());
        a.cmd = alone;

        // Nothing of the kind: shared, and dep-info is the other checkout's.
        assert_eq!(a.compile("code", "'# env-dep:CARGO_PKG_FORGE_UNSET'"), "stored");
        let (path, m) = found(&b).expect("a hit in the other checkout");
        let inv = parse_invocation(&b.cmd).unwrap();
        let unit = Unit { llvm_only_marker: None, uses_forge: false, ctx: &b.f.ctx, inv: &inv, paths: &b.f.paths, store: &store, k1: k1.clone(), complete: true, sdkroot: None, clippy: false };
        unit.restore(&unit.k1, &path, &m).unwrap();
        let dep = fs::read_to_string(Path::new(&b.f.paths.out_dir).join("foo-abc.d")).unwrap();
        assert!(dep.contains(&format!("\n{}:\n", b.root.join("crates/foo/src/lib.rs").display())), "{dep}");
        assert!(!dep.contains(a.root.to_str().unwrap()), "{dep}");
        // Another source is another unit.
        fs::write(b.root.join("crates/foo/src/lib.rs"), "pub fn bar() {}\n").unwrap();
        assert!(found(&b).is_none() && found(&a).is_some());
    }

    #[test]
    fn a_cold_build_drops_only_cargo_s_incremental_flag() {
        let cargo_s = "--crate-name a -C opt-level=0 -C incremental=/t/debug/incremental -C debuginfo=2 src/lib.rs";
        let without = Some(args("--crate-name a -C opt-level=0 -C debuginfo=2 src/lib.rs"));
        for out in ["/t/debug/deps", "/t/debug/build/a/0123/out", "/t/debug/examples"] {
            assert_eq!(without_cargo_incremental(&args(cargo_s), Path::new(out)), without);
        }
        for user_s in ["-Cincremental=/x", "--codegen=incremental=/x", "-C incremental=/x", "--codegen incremental=/x", "-Cincremental=/t/debug/incremental", "-C incremental=/t/debug/incremental", "-C incremental=/x/incremental"] {
            // With cargo's own flag, and (a release profile) without.
            for given in [format!("{cargo_s} {user_s}"), format!("--crate-name a -C opt-level=3 {user_s} src/lib.rs")] {
                let kept = without_cargo_incremental(&args(&given), Path::new("/t/debug/deps"));
                // One flag that is cargo's to the letter: see asks_for_incremental.
                let same = user_s == "-C incremental=/t/debug/incremental" && !given.starts_with(cargo_s);
                assert_eq!(kept.is_some(), same, "{given}");
            }
        }
        for name in ["RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS", "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS"] {
            assert!(asks_for_incremental(name, "-C\x1fincremental=/x") && !asks_for_incremental(name, "-Copt-level=1"));
        }
        assert!(!asks_for_incremental("RUSTDOC", "incremental=/x"));
    }

    #[test]
    fn cold_builds_strip_incremental_unless_link_blocked() {
        // `parse` takes only an absolute output directory.
        let t = if cfg!(windows) { "C:/t" } else { "/t" };
        let base = format!("--emit=dep-info,link --out-dir {t}/debug/deps -C incremental={t}/debug/incremental");
        let strips = |extra: &str, lib: Option<&str>| {
            let cmd = format!("{extra} {base} src/lib.rs");
            parse_invocation(&cmd).unwrap().strip_cold_incremental(lib.map(OsStr::new))
        };
        // Storable libraries, proc-macros, test harnesses, build scripts, and binaries populate the store.
        assert!(strips("--crate-name mylib --crate-type lib", None));
        assert!(strips("--crate-name mylib --crate-type rlib", None));
        assert!(strips("--crate-name mymacro --crate-type proc-macro", None));
        assert!(strips("--crate-name mylib --test", None));
        assert!(strips("--crate-name mybin --crate-type bin --test", None));
        assert!(strips("--crate-name build_script_build --crate-type bin", None));
        assert!(strips("--crate-name myapp --crate-type bin", None));
        assert!(strips("--crate-name myapp", None));
        // Targets already blocked from caching (MSVC link with LIB) keep incremental.
        assert!(!strips("--crate-name mylib --test --target x86_64-pc-windows-msvc", Some("C:\\sdk")));
        assert!(!strips("--crate-name myapp --crate-type bin --target x86_64-pc-windows-msvc", Some("C:\\sdk")));
        // Non-link MSVC libs are not blocked by LIB and still strip cold incremental.
        assert!(strips("--crate-name mylib --crate-type rlib --target x86_64-pc-windows-msvc", Some("C:\\sdk")));
    }

    #[test]
    fn link_steps_need_complete_dependency_ids() {
        let f = Fixture::new("link");
        let bin = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        let inv = parse_invocation(&bin).unwrap();
        assert!(inv.is_link());
        let complete = |f: &Fixture| level1_key(&f.ctx, &inv, "/p", &f.paths, &f.env, &[], true).1;
        assert!(!complete(&f), "a dependency built outside forge has no id");
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "id", &sha, false);
        assert!(!complete(&f), "incompleteness propagates");
        write_id(&dep, "id", &sha, true);
        assert!(complete(&f));
    }

    #[test]
    fn depinfo_lists_sources_and_env() {
        let text = "/t/out/libfoo.rmeta: src/lib.rs src/a\\ b.rs /t/build/out/gen.rs\n\n/t/out/foo.d: src/lib.rs src/a\\ b.rs\n\n\
                    src/lib.rs:\nsrc/a\\ b.rs:\n/t/build/out/gen.rs:\n\n# env-dep:CARGO_PKG_NAME=foo\n# env-dep:OUT_DIR=/t/build/out\n# env-dep:MISSING\n";
        let (files, env) = parse_depinfo(text);
        let (_, escaped) = parse_depinfo(r"# env-dep:LITERAL=C:\\new\\repo
# env-dep:BREAKS=one\ntwo\rend
");
        assert_eq!(escaped, [
            ("LITERAL".into(), Some(r"C:\new\repo".into())),
            ("BREAKS".into(), Some("one\ntwo\rend".into())),
        ]);
        assert_eq!(files, ["src/lib.rs", "src/a b.rs", "/t/build/out/gen.rs"]);
        assert!(matches!(files[0], Cow::Borrowed(_)));
        assert!(matches!(files[1], Cow::Owned(_)));
        assert_eq!(
            env,
            [("CARGO_PKG_NAME".to_string(), Some("foo".to_string())), ("OUT_DIR".to_string(), Some("/t/build/out".to_string())), ("MISSING".to_string(), None)]
        );
    }

    #[test]
    fn templates_relocate_paths() {
        let p = Paths {
            target_dir: "/a/target".into(),
            out_dir: "/a/target/release/deps".into(),
            build_out: Some(("/a/target/release/build/x/out".into(), "/forge-out-dir/x".into())),
            workspace: None,
        };
        let q = Paths {
            target_dir: "/b/t".into(),
            out_dir: "/b/t/release/deps".into(),
            build_out: Some(("/b/t/release/build/x/out".into(), "/forge-out-dir/x".into())),
            workspace: None,
        };
        let text = "/a/target/release/deps/libx.rmeta: /reg/x/lib.rs /a/target/release/build/x/out/gen.rs\n";
        let t = p.to_template(text).unwrap();
        assert!(!t.contains("/a/"));
        assert_eq!(p.expand_template(&t).unwrap(), text);
        assert_eq!(q.expand_template(&t).unwrap(), "/b/t/release/deps/libx.rmeta: /reg/x/lib.rs /b/t/release/build/x/out/gen.rs\n");
        assert_eq!(p.norm_input("/a/target/release/build/x/out/gen.rs"), "$OUT_DIR/gen.rs");
        assert_eq!(p.norm_input("/forge-out-dir/x/gen.rs"), "$OUT_DIR/gen.rs");
        assert_eq!(q.resolve_input("$OUT_DIR/gen.rs").unwrap().as_ref(), Path::new("/b/t/release/build/x/out/gen.rs"));
        assert!(p.to_template("already has $FORGE{OUT} in it").is_none());
        assert!(matches!(p.to_template("announcement").unwrap(), Cow::Borrowed(_)));
        assert!(matches!(p.resolve_input("src/lib.rs").unwrap(), Cow::Borrowed(_)));
    }

    #[test]
    fn depinfo_relocates_between_plain_and_space_containing_targets() {
        let paths = |root: &str| Paths { target_dir: root.into(), out_dir: format!("{root}/deps"), build_out: None, workspace: None };
        let rule = |root: &str| {
            let src = format!("{}/gen.rs", root.replace(' ', r"\ "));
            format!("{root}/deps/lib.rmeta: {src} src/a\\ b.rs\n\n{src}:\n# env-dep:OUT_DIR={root}\n")
        };
        for from in ["/target", "/first worktree/target"] {
            let rule_text = rule(from);
            let saved = paths(from).depinfo_paths(&rule_text, false).unwrap();
            for to in ["/other", "/another target"] {
                assert_eq!(paths(to).depinfo_paths(&saved, true).unwrap(), rule(to));
            }
        }
    }

    #[test]
    #[cfg(not(windows))]
    fn cross_msvc_linker_default_respects_explicit_codegen_options() {
        let f = Fixture::new("msvc-linker");
        let lib = f.cmdline() + " --target=x86_64-pc-windows-msvc";
        let bin = lib.replace("--crate-type lib", "--crate-type bin");
        let step = |cmdline: &str| {
            let args = args(cmdline);
            let inv = Invocation::parse(args.iter().map(String::as_str)).unwrap();
            let mut extra = Vec::new();
            assert_eq!(link_step(&f.ctx, &inv, &args, &mut extra), None);
            extra
        };
        assert!(step(&lib).is_empty());
        assert_eq!(step(&bin), ["-Clinker=rust-lld"]);
        for option in [
            "-Clinker=lld-link", "-C linker=lld-link", "--codegen=linker=lld-link", "--codegen linker=lld-link",
            "-Clinker-flavor=msvc", "-C linker-flavor=msvc", "--codegen=linker-flavor=msvc", "--codegen linker-flavor=msvc",
        ] {
            assert!(step(&format!("{bin} {option}")).is_empty(), "{option}");
        }
    }

    #[test]
    #[cfg(windows)]
    fn msvc_host_links_write_no_pdb_and_reproducible_stamps() {
        let f = Fixture::new("msvc-host-link");
        let step = |cmdline: &str| {
            let args = args(cmdline);
            let inv = Invocation::parse(args.iter().map(String::as_str)).unwrap();
            let mut extra = Vec::new();
            assert_eq!(link_step(&f.ctx, &inv, &args, &mut extra), None);
            extra.join(" ")
        };
        let lib = f.cmdline();
        let proc_macro = lib.replace("--crate-type lib", "--crate-type proc-macro") + " -C strip=debuginfo";
        let script = lib.replace("--crate-type lib", "--crate-type bin").replace("--crate-name foo", "--crate-name build_script_build")
            + " -C strip=debuginfo";
        let flags = "-Clink-arg=/DEBUG:NONE -Clink-arg=/Brepro";
        if !HOST_TARGET.ends_with("-windows-msvc") {
            assert_eq!(step(&proc_macro), "");
            return;
        }
        assert_eq!(step(&proc_macro), flags);
        assert_eq!(step(&script), flags);
        for linker in ["-C linker=rust-lld.exe", "-Clinker=C:/VS/bin/link.exe", "-C linker=lld-link", "-C linker-flavor=msvc"] {
            assert_eq!(step(&format!("{script} {linker}")), flags, "{linker}");
        }
        // Debug info asked for, a library, an executable that ships, another linker.
        assert_eq!(step(&script.replace(" -C strip=debuginfo", " -C debuginfo=2")), "");
        assert_eq!(step(&lib), "");
        assert_eq!(step(&script.replace("build_script_build", "app")), "");
        for linker in ["-C linker=x86_64-w64-mingw32-gcc", "-C linker-flavor=gnu-lld", "-Clinker=C:/tools/my-linker.exe"] {
            assert_eq!(step(&format!("{script} {linker}")), "", "{linker}");
        }
        assert_eq!(step(&format!("{script} --target x86_64-pc-windows-gnu")), "");
    }

    #[test]
    fn msvc_objects_are_named_from_a_fixed_directory() {
        let f = Fixture::new("msvc-objname");
        let remap = |cmdline: &str, remap: bool| msvc_object_dir_remap(&parse_invocation(cmdline).unwrap(), remap);
        let msvc = f.cmdline() + " --target x86_64-pc-windows-msvc";
        let out_dir = format!("{}/release/deps", f.paths.target_dir);
        assert_eq!(remap(&msvc, true), Some(format!("--remap-path-prefix={out_dir}=/forge-objects")));
        // Real paths asked for, or another target.
        assert_eq!(remap(&msvc, false), None);
        assert_eq!(remap(&(f.cmdline() + " --target x86_64-unknown-linux-gnu"), true), None);
        assert_eq!(remap(&(f.cmdline() + " --target x86_64-pc-windows-gnu"), true), None);
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn link_steps_use_what_the_front_end_found() {
        let mut f = Fixture::new("linkstep");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let step = |f: &Fixture, cmdline: &str| {
            let a = args(cmdline);
            let mut extra = Vec::new();
            let sdk = link_step(&f.ctx, &Invocation::parse(a.iter().map(String::as_str)).unwrap(), &a, &mut extra);
            (extra.join(" "), sdk)
        };
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin") + " -C strip=debuginfo";
        let script = bin.replace("--crate-name foo", "--crate-name build_script_build");
        let mac = lib.replace("--crate-type lib", "--crate-type proc-macro") + " -C strip=debuginfo";
        // Before the front-end has its answers, only what needs none.
        assert_eq!(step(&f, &bin), (String::new(), None));
        assert_eq!(step(&f, &script), ("-Cstrip=none -Clink-arg=-Wl,-S".to_string(), None));
        fs::write(link_tools_file(&session), "/tools/cc\n/sdks/MacOSX.sdk\n").unwrap();
        let sdk = std::env::var_os("SDKROOT").is_none().then(|| "/sdks/MacOSX.sdk".to_string());
        // A library does not link; an executable keeps its `strip`.
        assert_eq!(step(&f, &lib), (String::new(), None));
        assert_eq!(step(&f, &bin), ("-Clinker=/tools/cc".to_string(), sdk.clone()));
        assert_eq!(step(&f, &script), ("-Cstrip=none -Clink-arg=-Wl,-S -Clinker=/tools/cc".to_string(), sdk.clone()));
        assert_eq!(step(&f, &mac), ("-Cstrip=none -Clink-arg=-Wl,-S -Clinker=/tools/cc".to_string(), sdk.clone()));
        // The user's linker stays, and so does another target's.
        assert_eq!(step(&f, &(bin.clone() + " -C linker=/my/ld")), (String::new(), sdk.clone()));
        assert_eq!(step(&f, &(bin.clone() + " --target aarch64-unknown-linux-gnu")), (String::new(), None));
        // An answer that is not a path is no answer.
        fs::write(link_tools_file(&session), "\n/sdks/MacOSX.sdk\n").unwrap();
        assert_eq!(step(&f, &bin), (String::new(), sdk));
    }

    #[test]
    fn cross_musl_doctests_default_to_rust_lld() {
        let host = "aarch64-apple-darwin";
        let target = "x86_64-unknown-linux-musl";
        let flags = |command: &str| rustdoc_linker_flags(host, command.split_whitespace());
        assert_eq!(flags("--test --target=x86_64-unknown-linux-musl src/lib.rs"), MUSL_LINKER_FLAGS);
        assert_eq!(flags("--test --target i686-unknown-linux-musl src/lib.rs --test-args -Clinker=ignored"), MUSL_LINKER_FLAGS);
        assert!(flags("--target=x86_64-unknown-linux-musl src/lib.rs").is_empty());
        assert!(flags("--test src/lib.rs").is_empty());
        assert!(flags("--test --target aarch64-apple-darwin src/lib.rs").is_empty());
        assert!(rustdoc_linker_flags(target, ["--test", "--target", target].into_iter()).is_empty());

        for opt_out in [
            "-C linker=musl-gcc",
            "--codegen=linker_flavor=gnu-cc",
            "-Ctarget_feature=-crt-static",
            "-Clink_self_contained=-linker",
            "-Clinker_features=-lld",
        ] {
            assert!(flags(&format!("--test --target {target} src/lib.rs {opt_out}")).is_empty(), "{opt_out}");
        }
    }

    #[test]
    fn rustdoc_defaults_cross_msvc_doctests_to_rust_lld() {
        let flags = |host, command: &str| rustdoc_linker_flags(host, command.split_whitespace());
        let host = "aarch64-apple-darwin";
        let target = "--target=x86_64-pc-windows-msvc";
        let doctest = format!("--test {target}");
        assert_eq!(flags(host, &doctest), ["-Clinker=rust-lld"]);
        assert!(flags(host, target).is_empty());
        assert!(flags("x86_64-pc-windows-gnu", &doctest).is_empty());
        for option in [
            "-Clinker=lld-link",
            "-C linker=lld-link",
            "--codegen=linker-flavor=msvc",
            "--codegen linker_flavor=msvc",
        ] {
            assert!(flags(host, &format!("{doctest} {option}")).is_empty(), "{option}");
        }
    }

    #[test]
    fn linux_musl_targets_use_forge_and_default_to_rust_lld() {
        let f = Fixture::new("musl-cross");
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin");
        let test_bin = format!("{lib} --test");
        let cross_unwind = Ctx { cross: true, unwind: true, ..f.ctx.clone() };
        let cross_abort = Ctx { cross: true, unwind: false, ..f.ctx.clone() };

        for target in ["x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"] {
            assert!(supported_target(target), "{target} must be accepted");
            let t_lib = format!("{lib} --target {target}");
            let t_bin = format!("{bin} --target {target}");
            let t_bin_unwind = t_bin.replace("-C panic=abort ", "");
            let t_test = format!("{test_bin} --target {target}");

            // Both panic=abort and panic=unwind units use Forge when cross-compiling.
            assert!(parse_invocation(&t_lib).unwrap().uses_forge(&cross_abort), "{target} abort lib");
            assert!(parse_invocation(&t_bin).unwrap().uses_forge(&cross_abort), "{target} abort bin");
            assert!(parse_invocation(&t_bin_unwind).unwrap().uses_forge(&cross_unwind), "{target} unwind bin");
            assert!(parse_invocation(&t_test).unwrap().uses_forge(&cross_unwind), "{target} test bin");

            let pick = |ctx: &Ctx, cmdline: &str| {
                let a = args(cmdline);
                let inv = Invocation::parse(a.iter().map(String::as_str)).unwrap();
                let mut extra = Vec::new();
                let used = default_cross_linker(ctx, &inv, &mut extra);
                (used, extra)
            };

            // Link steps (bin, --test) get rust-lld by default; rlib does not.
            assert_eq!(pick(&cross_abort, &t_lib), (false, Vec::new()));
            let want = vec!["-Clinker=rust-lld".to_string(), "-Clinker-flavor=ld.lld".to_string()];
            assert_eq!(pick(&cross_abort, &t_bin), (true, want.clone()));
            assert_eq!(pick(&cross_unwind, &t_bin_unwind), (true, want.clone()));
            assert_eq!(pick(&cross_unwind, &t_test), (true, want.clone()));

            // Native musl host targeting itself keeps the native linker.
            let native = Ctx { host: target.into(), ..cross_abort.clone() };
            assert_eq!(pick(&native, &t_bin), (false, Vec::new()));

            // Any user-configured linker or linker-flavor is respected (Cargo passes
            // CARGO_TARGET_<TRIPLE>_LINKER, .cargo/config.toml, --config, and RUSTFLAGS
            // through these flags).
            for override_flag in [
                "-C linker=x86_64-linux-musl-gcc",
                "-Clinker=/opt/musl/bin/musl-gcc",
                "--codegen linker=zig",
                "--codegen=linker=clang",
                "-C linker-flavor=gnu-cc",
                "-Clinker-flavor=gcc",
                "--codegen=linker-flavor=ld",
                "-C target-feature=-crt-static",
                "-C link-self-contained=no",
                "-C link-self-contained=-libc",
                "-Clinker_flavor=gnu-cc",
                "--codegen=target_feature=-crt-static",
                "-Clinker-features=-lld",
                "-C linker_features=-lld",
                "-C link_self_contained=no",
                "-C link-self-contained=n",
                "-C link-self-contained=-crto",
                "-C link-self-contained=-crt-objects",
                "-C link-self-contained=-linker",
            ] {
                let cmd = format!("{t_bin} {override_flag}");
                assert_eq!(pick(&cross_abort, &cmd), (false, Vec::new()), "{target} with {override_flag}");
            }

            for flags in [
                "-C target-feature=-crt-static,+crt-static",
                "-C target_feature=+crt-static,-crt-static",
                "-C target_feature=+crt-static -C target-feature=-crt-static",
                "-C link-self-contained=no -C link-self-contained",
                "-C link-self-contained=n -C link_self_contained=yes",
                "-C link-self-contained=no -C link-self-contained=y",
                "-C link-self-contained=no -C link-self-contained=on",
                "-C link-self-contained=-crto -C link-self-contained=+crto",
                "-C link-self-contained=-linker -C link-self-contained=+linker",
                "-Clinker-features=+lld",
            ] {
                assert_eq!(pick(&cross_abort, &format!("{t_bin} {flags}")), (true, want.clone()), "{flags}");
            }

            // A source file named `linker.rs` does not suppress default linker selection.
            let linker_src = t_bin.replace("/reg/foo-1.2.3/src/lib.rs", "/reg/foo-1.2.3/src/linker.rs");
            assert_eq!(pick(&cross_abort, &linker_src), (true, want));
        }

        // Non-musl Linux targets and host binaries are untouched.
        let pick_default = |cmdline: &str| {
            let a = args(cmdline);
            let inv = Invocation::parse(a.iter().map(String::as_str)).unwrap();
            let mut extra = Vec::new();
            default_cross_linker(&cross_abort, &inv, &mut extra);
            extra
        };
        assert!(pick_default(&bin).is_empty());
        assert!(pick_default(&format!("{bin} --target x86_64-unknown-linux-gnu")).is_empty());
        assert!(pick_default(&format!("{bin} --target aarch64-unknown-linux-gnu")).is_empty());
        assert!(pick_default(&format!("{bin} --target aarch64-linux-android")).is_empty());
    }

    #[test]
    fn finds_outputs_by_name() {
        let f = Fixture::new("outputs");
        let out = Path::new(&f.paths.out_dir);
        let before = SystemTime::now();
        for name in ["libfoo-abc.rlib", "libfoo-abc.rmeta", "foo-abc.d", "foo-abc.1.rcgu.o", "libfoo-abcd.rlib", "libfoobar-abc.rlib"] {
            fs::write(out.join(name), name).unwrap();
        }
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let names: Vec<String> = collect_outputs(&inv, before, &HashSet::new(), Some(&HashMap::new())).unwrap().into_iter().map(|o| o.rel).collect();
        assert_eq!(names, ["foo-abc.1.rcgu.o", "libfoo-abc.rlib", "libfoo-abc.rmeta"]);
        // Files older than the compilation are leftovers, not outputs.
        let later = SystemTime::now() + std::time::Duration::from_secs(5);
        assert!(collect_outputs(&inv, later, &HashSet::new(), None).unwrap().is_empty());
        // Unless rustc reported them.
        let reported = HashSet::from(["libfoo-abc.rmeta".to_string()]);
        let names: Vec<String> = collect_outputs(&inv, later, &reported, None).unwrap().into_iter().map(|o| o.rel).collect();
        assert_eq!(names, ["libfoo-abc.rmeta"]);
    }

    #[test]
    fn failed_restore_keeps_the_previous_outputs_and_cleans_staging_files() {
        let f = Fixture::new("failed-unit-restore");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let store = Store::new(&f.ctx.store_root);
        let unit = Unit { llvm_only_marker: None, uses_forge: false, ctx: &f.ctx, inv: &inv, paths: &f.paths, store: &store, k1: "k1".into(), complete: true, sdkroot: None, clippy: false };
        let mut m = Manifest { stderr: store.ingest_replay(b"").unwrap(), ..Manifest::default() };
        let name = "libfoo-abc.rlib";
        let old = inv.out_dir.join(name);
        fs::write(&old, b"previous output").unwrap();
        m.outputs.push(Output { rel: name.into(), sha: store.ingest_bytes(b"new output").unwrap(), size: 10, exec: false });
        let sha = store.ingest_bytes(b"metadata").unwrap();
        let blob = store.blob_path(&sha);
        let other = inv.out_dir.join("libfoo-abc.rmeta");
        m.outputs.push(Output { rel: "libfoo-abc.rmeta".into(), sha, size: 8, exec: false });
        let manifest = f.dir.join("manifest");
        for bad in [Some(&b"bad data"[..]), Some(&b"short"[..]), None] {
            if let Some(bytes) = bad { fs::write(&blob, bytes).unwrap(); } else { fs::remove_file(&blob).unwrap(); }
            assert!(unit.restore("k1", &manifest, &m).is_err());
            assert_eq!(fs::read(&old).unwrap(), b"previous output");
            assert!(!other.exists());
            assert!(!id_file(&old).exists());
            assert!(fs::read_dir(inv.out_dir).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".forge-tmp-")));
        }
        store.ingest_bytes(b"metadata").unwrap();
        m.outputs[1].size = u64::MAX;
        let error = unit.restore("k1", &manifest, &m).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&old).unwrap(), b"previous output");
        assert!(!other.exists());
        assert!(!id_file(&old).exists());
        m.outputs[1].size = 8;
        unit.restore("k1", &manifest, &m).unwrap();
        assert_eq!(fs::read(&old).unwrap(), b"new output");
        assert_eq!(fs::read(&other).unwrap(), b"metadata");
        assert_eq!(extern_id(&old), (unit_id("k1", &m.outputs[0].sha), true));
    }

    #[test]
    fn the_rust_src_root_of_a_build_std_crate() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let std = args(&["--crate-name", "std", "/h/.rustup/tc/lib/rustlib/src/rust/library/std/src/lib.rs", "-Zforce-unstable-if-unmarked"]);
        assert_eq!(rust_src_root(&std), Some("/h/.rustup/tc/lib/rustlib/src/rust"));
        let win = args(&["C:\\tc\\lib\\rustlib\\src\\rust\\library\\core\\src\\lib.rs"]);
        assert_eq!(rust_src_root(&win), Some("C:\\tc\\lib\\rustlib\\src\\rust"));
        assert_eq!(rust_src_root(&args(&["src/main.rs"])), None);
    }

    #[test]
    fn codegen_extra_filename_accepts_underscores_and_codegen_forms() {
        let f = Fixture::new("extra-filename-underscores");
        let base = f.cmdline();
        for variant in [
            "-C extra-filename=-abc",
            "-Cextra-filename=-abc",
            "-C extra_filename=-abc",
            "-Cextra_filename=-abc",
            "--codegen extra_filename=-abc",
            "--codegen=extra_filename=-abc",
            "--codegen=extra-filename=-abc",
        ] {
            let cmd = base.replace("-C extra-filename=-abc", variant);
            let inv = parse_invocation(&cmd).expect(variant);
            assert_eq!(inv.extra_filename, "-abc", "{variant}");
            assert_eq!(inv.output_stem(), "foo-abc", "{variant}");
        }
    }

    #[test]
    fn workspace_of_respects_underscore_coverage_and_remap_options() {
        let mut f = Fixture::new("workspace-underscore-opts");
        let root = f.dir.join("proj");
        let member = root.join("crates/foo");
        fs::create_dir_all(member.join("src")).unwrap();
        let root = root.canonicalize().unwrap();
        let member = member.canonicalize().unwrap();
        f.ctx.workspace_root = Some(root.clone());
        let manifest = member.to_str().unwrap();
        let base = format!(
            "--crate-name foo crates/foo/src/lib.rs --crate-type lib --emit=dep-info,metadata,link \
             -C metadata=abc -C extra-filename=-abc --out-dir {}",
            f.paths.out_dir
        );
        assert!(
            Workspace::of(&f.ctx, &parse_invocation(&base).unwrap(), &root, Some(manifest)).is_some(),
            "baseline workspace should be shareable"
        );
        for flag in [
            "-C instrument-coverage",
            "-C instrument_coverage",
            "-Cinstrument_coverage",
            "-C instrument_coverage=all",
            "--codegen instrument_coverage",
            "--codegen=instrument_coverage",
            "-Zremap-cwd-prefix=.",
            "-Z remap_cwd_prefix=.",
            "-Zremap_cwd_prefix=.",
            "-Z remap_cwd_prefix",
        ] {
            let cmd = format!("{base} {flag}");
            let inv = parse_invocation(&cmd).unwrap();
            assert_eq!(Workspace::of(&f.ctx, &inv, &root, Some(manifest)), None, "{flag}");
        }
    }

    #[test]
    fn sysroot_crate_detection_accepts_underscores() {
        let to_strings = |slice: &[&str]| slice.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        for positive in [
            &["-Z", "force-unstable-if-unmarked"][..],
            &["-Zforce-unstable-if-unmarked"][..],
            &["-Z", "force_unstable_if_unmarked"][..],
            &["-Zforce_unstable_if_unmarked"][..],
            &["-Z", "force_unstable-if-unmarked"][..],
        ] {
            assert!(is_sysroot_crate(&to_strings(positive)), "{positive:?}");
        }
        for negative in [
            &["-Z", "threads=4"][..],
            &["-Zforce_unstable_if_unmarked=yes"][..],
            &["-Z"][..],
        ] {
            assert!(!is_sysroot_crate(&to_strings(negative)), "{negative:?}");
        }
    }

    #[test]
    fn sysroot_opt_level_3_downgrades_to_opt_level_2_for_all_spellings() {
        let mut f = Fixture::new("sysroot-o3-spellings");
        f.ctx.no_store = true;
        let seen = f.dir.join("seen.txt");
        let (compiler, prefix): (Vec<String>, Vec<String>) = if cfg!(windows) {
            let script = f.dir.join("fake-rustc.cmd");
            fs::write(&script, "@echo off\r\n> \"%~dp0seen.txt\" echo %*\r\n").unwrap();
            (vec![script.to_string_lossy().into_owned()], Vec::new())
        } else {
            (
                vec!["/bin/sh".into()],
                vec![
                    "-c".into(),
                    format!("printf '%s\\n' \"$@\" > '{}'", seen.display()),
                    "sh".into(),
                ],
            )
        };
        let marker = f.dir.join("llvm.marker");
        let base = f.cmdline();
        let run_with = |cmd: &str| {
            let _ = fs::remove_file(&seen);
            let mut rargs = prefix.clone();
            let expanded = args(cmd);
            rargs.extend(expanded.iter().cloned());
            let inv = Invocation::parse(expanded.iter().map(String::as_str)).unwrap();
            let code = run_unit(&f.ctx, &inv, &compiler, &rargs, &expanded, Some(&marker));
            assert_eq!(code, 0, "cmd={cmd}");
            fs::read_to_string(&seen).unwrap()
        };

        for sysroot_flag in ["-Z force-unstable-if-unmarked", "-Z force_unstable_if_unmarked", "-Zforce_unstable_if_unmarked"] {
            for opt_flag in [
                "-C opt-level=3",
                "-Copt-level=3",
                "-C opt_level=3",
                "-Copt_level=3",
                "--codegen opt-level=3",
                "--codegen=opt-level=3",
                "--codegen opt_level=3",
                "--codegen=opt_level=3",
            ] {
                let cmd = format!("{} {sysroot_flag}", base.replace("-C opt-level=3", opt_flag));
                let out = run_with(&cmd);
                assert!(
                    out.split_whitespace().any(|a| a.trim_matches('"') == "-Copt-level=2"),
                    "expected -Copt-level=2 for `{sysroot_flag}` + `{opt_flag}`, got: {out}"
                );
            }
        }

        // -O2 on sysroot and -O3 on non-sysroot must not inject -Copt-level=2.
        let sysroot_o2 = format!("{} -Z force_unstable_if_unmarked", base.replace("-C opt-level=3", "-C opt_level=2"));
        assert!(!run_with(&sysroot_o2).split_whitespace().any(|a| a.trim_matches('"') == "-Copt-level=2"));
        let non_sysroot_o3 = base.replace("-C opt-level=3", "-Copt_level=3");
        assert!(!run_with(&non_sysroot_o3).split_whitespace().any(|a| a.trim_matches('"') == "-Copt-level=2"));
    }
}

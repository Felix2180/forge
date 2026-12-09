//! `forge <cargo command>`: cargo, with the Forge backend and the shared
//! build store.
//!
//! Every command line cargo accepts is accepted: `forge` runs the real
//! cargo with the same arguments. For the commands that compile it also
//! installs itself as `RUSTC_WRAPPER` (see `wrapper.rs`), which is where the
//! backend is chosen and the store is consulted. Everything else (`fmt`,
//! `metadata`, `add`, third-party subcommands, ...) is handed to cargo
//! untouched.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
#[cfg(unix)]
use std::io::Write;
#[cfg(unix)]
use std::os::unix::ffi::{OsStrExt, OsStringExt};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::io::{self, Read};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use crate::install::Json;
use crate::power::{self, Budget, Host, JobSettings, Jobs, Machine, Mode};
use crate::scheduler;
use crate::hash::{self, Hasher};
use crate::store::{self, GcOpts, Store, human, parse_size};
use crate::wrapper::{FORGE_TARGETS, HOST_TARGET};

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) const PLUGIN: &str = "librustc_codegen_forge.dylib";
#[cfg(target_os = "linux")]
pub(crate) const PLUGIN: &str = "librustc_codegen_forge.so";
#[cfg(windows)]
pub(crate) const PLUGIN: &str = "rustc_codegen_forge.dll";

/// Can Forge compile the host's proc-macros (`--host-macros`) here: the
/// shared libraries rustc loads into itself.
const HOST_MACRO_HOST: bool = cfg!(any(
    all(target_os = "macos", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
));

/// The file cargo builds the plugin as, and `forge setup` installs, on a
/// host running `os` ([`std::env::consts::OS`]).
pub(crate) fn plugin_file_name(os: &str) -> &'static str {
    match os {
        "windows" => "rustc_codegen_forge.dll",
        "macos" | "ios" => "librustc_codegen_forge.dylib",
        _ => "librustc_codegen_forge.so",
    }
}

/// How `forge` treats a cargo subcommand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Produces code that ships: Forge backend + store.
    Codegen,
    /// Test and bench harnesses (they catch panics): Forge backend +
    /// store, always unwinding.
    Tests,
    /// Uses the store without selecting the Forge backend. `package` and
    /// `publish` still generate target code in their verification builds.
    Check,
    /// Does not compile, or is not cargo's own: passed through.
    Plain,
}

pub fn kind_of(subcommand: &str) -> Kind {
    match subcommand {
        "build" | "b" | "run" | "r" | "rustc" | "install" => Kind::Codegen,
        "test" | "t" | "bench" => Kind::Tests,
        "check" | "c" | "clippy" | "doc" | "d" | "rustdoc" | "fix" | "package" | "publish" => Kind::Check,
        _ => Kind::Plain,
    }
}

/// Frontend-only subcommands (`check`, `clippy`, `doc`, `fix`) that do not
/// perform full target codegen verification builds (unlike `package`/`publish`).
pub(crate) fn is_frontend_check(subcommand: Option<&str>) -> bool {
    matches!(subcommand, Some("check" | "c" | "clippy" | "doc" | "d" | "rustdoc" | "fix"))
}

/// Global options affecting Cargo configuration discovery.
#[derive(Debug, Default, PartialEq, Eq, Clone)]
pub struct ConfigArgs {
    pub(crate) overrides: Vec<String>,
    directory: Option<PathBuf>,
    unstable: Vec<String>,
}

/// A cargo command line, split into what `forge` consumes and what cargo
/// gets.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CargoArgs {
    pub toolchain: Option<String>,
    pub subcommand: Option<String>,
    /// Everything for cargo, in order, without forge's own flags.
    pub cargo: Vec<String>,
    pub llvm: bool,
    pub unwind: bool,
    pub no_store: bool,
    /// `--host-macros`: compile proc-macros and host libraries with Forge
    /// too (also `FORGE_HOST_MACROS=1`).
    pub host_macros: bool,
    /// `--no-llvm-fallback`: fail instead of compiling target code with
    /// LLVM (also `FORGE_NO_LLVM_FALLBACK=1`).
    pub no_llvm_fallback: bool,
    /// `--explain-misses` (also `FORGE_EXPLAIN_MISSES=1`): record what went
    /// into the key of every unit stored or reused, and say why units were
    /// compiled instead of taken from the store. Off, no unit pays for it.
    pub explain_misses: bool,
    pub quiet: bool,
    /// `--offline` or `--frozen` passed to Cargo (also disables remote S3 cache).
    pub offline: bool,
    pub profile: String,
    pub targets: Vec<String>,
    /// `--power`.
    pub power: Option<String>,
    /// `-j` / `--jobs`, which cargo gets too.
    pub jobs: Option<String>,
    /// Where the subcommand is in `cargo`.
    pub subcommand_at: usize,
    /// Global options needed to query the same configuration as the build.
    pub config_args: ConfigArgs,
    /// The directory of the package the command is about, when it is not
    /// the current one: `--manifest-path`, or `install --path`.
    pub project: Option<PathBuf>,
    /// `forge timings`: the event log cargo and every process it starts
    /// get as `FORGE_TIMINGS_LOG` (set on the child, not on this process).
    pub timings_log: Option<PathBuf>,
}

pub fn parse_cargo_args(args: &[String]) -> CargoArgs {
    let mut out = CargoArgs { profile: "dev".into(), ..CargoArgs::default() };
    let mut args = args;
    let mut install_path = None;
    if let Some(t) = args.first().and_then(|a| a.strip_prefix('+')) {
        out.toolchain = Some(t.to_string());
        args = &args[1..];
    }
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        i += 1;
        if a == "--" {
            // The rest belongs to the program / test harness.
            out.cargo.push(a.to_string());
            out.cargo.extend(args[i..].iter().cloned());
            break;
        }
        let value_of = |flag: &str, i: &mut usize| -> Option<String> {
            if let Some(v) = a.strip_prefix(flag).and_then(|r| r.strip_prefix('=')) {
                return Some(v.to_string());
            }
            if flag.len() == 2 && let Some(v) = a.strip_prefix(flag).filter(|v| !v.is_empty()) {
                return Some(v.to_string());
            }
            if a == flag {
                let v = args.get(*i).cloned();
                // The value stays in place for cargo; the loop must skip it.
                *i += v.is_some() as usize;
                return v;
            }
            None
        };
        match a {
            "--llvm" => out.llvm = true,
            "--unwind" => out.unwind = true,
            "--no-store" => out.no_store = true,
            "--host-macros" => out.host_macros = true,
            "--no-llvm-fallback" => out.no_llvm_fallback = true,
            "--explain-misses" => out.explain_misses = true,
            "--power" => {
                // (A missing value is refused like a wrong one.)
                out.power = Some(args.get(i).cloned().unwrap_or_default());
                i += 1;
            }
            _ if a.starts_with("--power=") => out.power = a.strip_prefix("--power=").map(str::to_string),
            _ => {
                let before = i;
                if let Some(v) = value_of("--config", &mut i) {
                    out.config_args.overrides.push(v);
                } else if let Some(v) = value_of("-C", &mut i) {
                    out.config_args.directory = Some(v.into());
                } else if let Some(v) = value_of("-Z", &mut i) {
                    out.config_args.unstable.push(v);
                } else if out.subcommand.is_none() {
                    // Other global options that take a value.
                    if matches!(a, "--color" | "--explain") {
                        i += 1;
                    } else if !a.starts_with('-') {
                        out.subcommand = Some(a.to_string());
                        out.subcommand_at = out.cargo.len();
                    }
                } else if a == "--release" || a == "-r" {
                    out.profile = "release".into();
                } else if let Some(p) = value_of("--profile", &mut i) {
                    out.profile = p;
                } else if let Some(t) = value_of("--target", &mut i) {
                    out.targets.push(t);
                } else if let Some(j) = value_of("--jobs", &mut i).or_else(|| value_of("-j", &mut i)) {
                    out.jobs = Some(j);
                } else if let Some(m) = value_of("--manifest-path", &mut i).or_else(|| value_of("-m", &mut i)) {
                    out.project = Path::new(&m).parent().map(Path::to_path_buf);
                } else if let Some(p) = value_of("--path", &mut i) {
                    install_path = Some(PathBuf::from(p));
                }
                if a == "-q" || a == "--quiet" {
                    out.quiet = true;
                }
                if a == "--offline" || a == "--frozen" {
                    out.offline = true;
                }
                out.cargo.push(a.to_string());
                out.cargo.extend(args[before..i.min(args.len())].iter().cloned());
            }
        }
    }
    if matches!(out.subcommand.as_deref(), Some("install")) {
        if out.profile == "dev" {
            out.profile = "release".into();
        }
        if out.cargo.iter().any(|a| a == "--debug") {
            out.profile = "dev".into();
        }
        out.project = install_path;
    }
    if matches!(out.subcommand.as_deref(), Some("bench")) && out.profile == "dev" {
        out.profile = "bench".into();
    }
    out
}

#[derive(Default)]
struct Profile<'a> {
    panic: Option<&'a str>,
    lto: Option<&'a str>,
    release: bool,
    /// Packages given an explicit non-zero `opt-level` in `[profile.<name>.package.<pkg>]`
    /// (typically host proc-macro/build-script dependencies like `syn` or `proc-macro2`
    /// that LLVM links and therefore must keep their native code).
    eager_crates: Vec<String>,
    /// True if `[profile.<name>.package."*"]` sets a non-zero `opt-level`.
    eager_all: bool,
}

fn profile_opt_level_nonzero(table: &toml_edit::Item) -> bool {
    let Some(opt) = table.get("opt-level") else { return false };
    if let Some(n) = opt.as_integer() {
        return n != 0;
    }
    opt.as_str().is_some_and(|s| s != "0")
}

/// Extracts the package name from a Cargo `[profile.<name>.package.<spec>]` key
/// (e.g. `serde`, `serde@1.0`, `registry+https://...#serde@1.0`, or
/// `path+file:///.../my-pkg#0.1.0`).
fn profile_package_name(spec: &str) -> &str {
    if let Some((before_hash, fragment)) = spec.split_once('#') {
        let frag_name = fragment.split(['@', ':']).next().unwrap_or("");
        if !frag_name.is_empty() && !frag_name.as_bytes()[0].is_ascii_digit() {
            return frag_name;
        }
        let stem = before_hash.rsplit('/').next().unwrap_or(before_hash);
        return stem.split(['@', ':', '?']).next().unwrap_or(stem);
    }
    let pkg = spec.rsplit('/').next().unwrap_or(spec);
    pkg.split(['@', ':']).next().unwrap_or(pkg)
}

fn is_deferred_target(t: &str) -> bool {
    t.contains("-apple-")
        || (t.starts_with("x86_64-") && t.contains("-windows-"))
        || ((t.starts_with("x86_64-") || t.starts_with("aarch64-"))
            && (t.ends_with("-linux-gnu") || t.ends_with("-linux-musl")))
}

fn profile_settings<'a>(manifest: Option<&'a toml_edit::Document<impl AsRef<str>>>, mut name: &'a str) -> Profile<'a> {
    let profiles = manifest.and_then(|doc| doc.get("profile"));
    let mut settings = Profile::default();
    let mut release = None;
    let mut seen_star = false;
    let mut seen_pkgs: HashSet<&str> = HashSet::new();
    for _ in 0..8 {
        release = release.or(match name {
            "release" | "bench" => Some(true),
            "dev" | "test" => Some(false),
            _ => None,
        });
        let Some(profile) = profiles.and_then(|p| p.get(name)) else { break };
        settings.panic = settings.panic.or_else(|| profile.get("panic").and_then(|v| v.as_str()));
        settings.lto = settings.lto.or_else(|| {
            let lto = profile.get("lto")?;
            lto.as_str().or_else(|| lto.as_bool().map(|b| if b { "true" } else { "false" }))
        });
        if let Some(pkgs) = profile.get("package").and_then(|p| p.as_table()) {
            for (spec, item) in pkgs.iter() {
                if item.get("opt-level").is_none() {
                    continue;
                }
                let nonzero = profile_opt_level_nonzero(item);
                if spec == "*" {
                    if !seen_star {
                        seen_star = true;
                        settings.eager_all = nonzero;
                    }
                } else {
                    let pkg = profile_package_name(spec);
                    if !pkg.is_empty() && seen_pkgs.insert(pkg) && nonzero {
                        settings.eager_crates.push(pkg.to_owned());
                    }
                }
            }
        }
        let Some(parent) = profile.get("inherits").and_then(|v| v.as_str()) else { break };
        name = parent;
    }
    settings.eager_crates.sort();
    settings.eager_crates.dedup();
    settings.release = release.unwrap_or(false);
    settings
}

fn invocation_dir(parsed: &CargoArgs) -> PathBuf {
    let mut dir = std::env::current_dir().unwrap_or_default();
    dir.extend(&parsed.config_args.directory);
    fs::canonicalize(&dir).unwrap_or(dir)
}

/// Does a cargo configuration file that applies from `cwd` (its `.cargo`
/// directories and `CARGO_HOME`) contain one of `needles`?
fn cargo_config_mentions_from(cwd: &Path, needles: &[&str]) -> bool {
    let cargo_home = std::env::var_os("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
    let dirs = cwd.ancestors().map(|d| d.join(".cargo")).chain(std::iter::once(cargo_home));
    for dir in dirs {
        for name in ["config.toml", "config"] {
            if fs::read_to_string(dir.join(name)).is_ok_and(|t| needles.iter().any(|n| t.contains(n))) {
                return true;
            }
        }
    }
    false
}

/// Does a cargo configuration file that applies here (`.cargo/config.toml`
/// of this directory and its parents, and of `CARGO_HOME`) contain one of
/// `needles`?
pub fn cargo_config_mentions(needles: &[&str]) -> bool {
    cargo_config_mentions_from(&std::env::current_dir().unwrap_or_default(), needles)
}

/// An existing `rustc-wrapper` configuration Forge overrides for this build.
#[derive(Debug, PartialEq, Eq)]
struct ReplacedWrapper {
    source: &'static str,
    value: String,
}

/// Reads an active `rustc-wrapper` from environment variables or plain Cargo
/// config files. Returns `Err(())` when Cargo itself should resolve it
/// (`include` directives, unreadable files, or non-string values).
fn read_rustc_wrapper(
    dirs: impl IntoIterator<Item = PathBuf>,
    env_wrapper: Option<&OsStr>,
    env_build_wrapper: Option<&OsStr>,
) -> Result<Option<ReplacedWrapper>, ()> {
    if let Some(val) = env_wrapper {
        let s = val.to_string_lossy();
        return Ok((!s.is_empty()).then(|| ReplacedWrapper { source: "RUSTC_WRAPPER", value: s.into_owned() }));
    }
    if let Some(val) = env_build_wrapper {
        let s = val.to_string_lossy();
        return Ok((!s.is_empty()).then(|| ReplacedWrapper { source: "CARGO_BUILD_RUSTC_WRAPPER", value: s.into_owned() }));
    }
    for dir in dirs {
        let path = config_file(&dir);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return Err(()),
        };
        let Ok(doc) = toml_edit::Document::parse(text) else { return Err(()) };
        if let Some(wrapper) = doc.get("build").and_then(|b| b.get("rustc-wrapper")) {
            let Some(s) = wrapper.as_str() else { return Err(()) };
            return Ok((!s.is_empty()).then(|| ReplacedWrapper { source: "build.rustc-wrapper", value: s.to_owned() }));
        }
        if doc.contains_key("include") {
            return Err(());
        }
    }
    Ok(None)
}

/// Any `rustc-wrapper` Cargo would use (`RUSTC_WRAPPER`, `--config`,
/// `CARGO_BUILD_RUSTC_WRAPPER`, or `.cargo/config.toml`).
fn configured_rustc_wrapper(args: &CargoArgs, tc: &Toolchain) -> Option<ReplacedWrapper> {
    if let Some(val) = std::env::var_os("RUSTC_WRAPPER") {
        let s = val.to_string_lossy();
        return (!s.is_empty()).then(|| ReplacedWrapper { source: "RUSTC_WRAPPER", value: s.into_owned() });
    }
    let Ok(place) = ConfigPlace::of(args) else { return None };
    let query = || match query_config(tc, &args.config_args, &place, "build.rustc-wrapper") {
        Ok(Some(Json::Str(s))) if !s.is_empty() => Some(ReplacedWrapper { source: "build.rustc-wrapper", value: s }),
        _ => None,
    };
    if !args.config_args.overrides.is_empty() {
        return query();
    }
    match read_rustc_wrapper(place.dirs(), None, std::env::var_os("CARGO_BUILD_RUSTC_WRAPPER").as_deref()) {
        Ok(found) => found,
        Err(()) => query(),
    }
}

fn wrapper_override_note(
    replaced: &ReplacedWrapper,
    no_store: bool,
    store_root: &Path,
    native_cache_root: Option<&Path>,
) -> String {
    if no_store {
        format!("replacing {}={} for this build", replaced.source, replaced.value)
    } else if let Some(native) = native_cache_root {
        format!(
            "replacing {}={} for this build (first build populates {} and {})",
            replaced.source,
            replaced.value,
            store_root.display(),
            native.display(),
        )
    } else {
        format!(
            "replacing {}={} for this build (first build populates {})",
            replaced.source,
            replaced.value,
            store_root.display(),
        )
    }
}

/// Cargo's `build.jobs`, `CARGO_BUILD_JOBS` included. As for the targets
/// ([`effective_targets`]), plain files are read here; `--config` and included
/// files are cargo's to resolve. `?`: cargo could not.
fn config_jobs(args: &CargoArgs, tc: &Toolchain) -> Option<String> {
    let unknown = || Some("?".to_string());
    let Ok(place) = ConfigPlace::of(args) else { return unknown() };
    let query = || match query_config(tc, &args.config_args, &place, "build.jobs") {
        Ok(Some(Json::Num(jobs) | Json::Str(jobs))) => Some(jobs),
        Ok(None) => None,
        _ => unknown(),
    };
    if !args.config_args.overrides.is_empty() {
        // (They win over the variable.)
        return query();
    }
    if let Some(jobs) = std::env::var("CARGO_BUILD_JOBS").ok().filter(|v| !v.trim().is_empty()) {
        return Some(jobs);
    }
    for dir in place.dirs() {
        let path = config_file(&dir);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return query(),
        };
        let Ok(doc) = toml_edit::Document::parse(text) else { return query() };
        // A file's own value wins over the ones it includes.
        if let Some(jobs) = doc.get("build").and_then(|b| b.get("jobs")) {
            return jobs.as_integer().map(|n| n.to_string()).or_else(|| jobs.as_str().map(str::to_string)).or_else(query);
        }
        if doc.contains_key("include") {
            return query();
        }
    }
    None
}

/// What `--power`, `-j` and their variables come to.
fn power_plan(parsed: &CargoArgs, tc: &Toolchain) -> Result<(Budget, Jobs), String> {
    let var = |name: &str| std::env::var(name).ok();
    let mode = Mode::choose(parsed.power.as_deref(), var("FORGE_POWER").as_deref())?;
    let budget = Budget::of_for(mode, is_frontend_check(parsed.subcommand.as_deref()), &Host).with_threads(var("FORGE_THREADS").as_deref())?;
    let forge = var("FORGE_JOBS").filter(|v| !v.trim().is_empty());
    let cargo = if parsed.jobs.is_some() || forge.is_some() { None } else { config_jobs(parsed, tc) };
    let settings = JobSettings {
        flag: parsed.jobs.as_deref(),
        forge: forge.as_deref(),
        cargo: cargo.as_deref(),
        jobserver: power::inherited_jobserver(|name| var(name).filter(|v| !v.is_empty())),
    };
    let jobs = Jobs::choose(&settings, &budget, Host.cores())?;
    Ok((budget, jobs))
}

/// `CARGO_ENCODED_RUSTDOCFLAGS` that makes rustdoc compile the doc tests
/// with the backend `plugin`, keeping the flags the user gave (`encoded`:
/// that variable, `plain`: `RUSTDOCFLAGS`, which it replaces). None when
/// the flags come from a cargo config, which a variable would override.
/// The boolean indicates whether Forge added a backend of its own.
fn doctest_flags(encoded: Option<&str>, plain: Option<&str>, in_config: bool, plugin: &str) -> Option<(String, bool)> {
    let mut flags: Vec<&str> = match (encoded, plain) {
        (Some(e), _) => e.split('\x1f').collect(),
        (None, Some(p)) => p.split_whitespace().collect(),
        (None, None) if in_config => return None,
        (None, None) => Vec::new(),
    };
    if flags.iter().any(|f| doctest_backend_flag(f).is_some()) {
        // The user chose a backend for the doc tests.
        return Some((flags.join("\x1f"), false));
    }
    let backend = format!("-Zcodegen-backend={plugin}");
    flags.push(&backend);
    Some((flags.join("\x1f"), true))
}

/// The backend `-Zcodegen-backend` selects in rustdoc's flags (separated
/// by `\x1f`, as [`doctest_flags`] makes them): rustdoc takes the last one.
fn doctest_backend(flags: &str) -> Option<&str> {
    flags.split('\x1f').rev().find_map(doctest_backend_flag)
}

/// The backend one rustdoc flag selects: `-Zcodegen-backend=<backend>`,
/// or `codegen-backend=<backend>` after a separate `-Z`, with `_` for `-`
/// as rustc accepts (`""` without a value).
fn doctest_backend_flag(flag: &str) -> Option<&str> {
    let option = flag.strip_prefix("-Z").unwrap_or(flag);
    let (name, backend) = option.split_once('=').unwrap_or((option, ""));
    crate::wrapper::same_flag_name(name, "codegen-backend").then_some(backend)
}

/// Drop the backend flag Forge added if this rustdoc invocation unwinds for
/// wasm32. Cargo's rustdoc flags apply to every selected target.
pub(super) fn gate_doctest_backend(args: &mut Vec<OsString>, backend_flag: &OsStr, host: &str) {
    let mut target = host;
    let mut panic_abort = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let Some(arg) = arg.to_str() else { continue };
        let explicit_target = match arg {
            "--target" => iter.next().and_then(|value| value.to_str()),
            _ => arg.strip_prefix("--target="),
        };
        if let Some(value) = explicit_target {
            target = value;
            continue;
        }
        let codegen = match arg {
            "-C" | "--codegen" => iter.next().and_then(|value| value.to_str()),
            _ => arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")),
        };
        if let Some(value) = codegen.and_then(|option| option.strip_prefix("panic=")) {
            panic_abort = value == "abort";
        }
    }
    if !crate::wrapper::allows_forge_unwind(target, panic_abort)
        && let Some(index) = args.iter().rposition(|arg| arg == backend_flag)
    {
        args.remove(index);
    }
}

pub(crate) fn read_manifest(dir: &Path) -> Option<toml_edit::Document<String>> {
    toml_edit::Document::parse(fs::read_to_string(dir.join("Cargo.toml")).ok()?).ok()
}

/// The workspace manifest above the package, or the nearest manifest when
/// the package is standalone. Reuse the package manifest for root selection.
fn workspace_manifest<'a>(start: &Path, project: Option<&'a toml_edit::Document<String>>) -> Option<Cow<'a, toml_edit::Document<String>>> {
    let mut nearest = project.map(Cow::Borrowed);
    if project.is_some_and(|doc| doc.contains_key("workspace")) {
        return nearest;
    }
    for dir in start.ancestors().skip(1) {
        if let Some(doc) = read_manifest(dir) {
            if doc.contains_key("workspace") {
                return Some(Cow::Owned(doc));
            }
            nearest.get_or_insert(Cow::Owned(doc));
        }
    }
    nearest
}

/// The root of the workspace of the package in `start`, the way
/// [`workspace_manifest`] finds its manifest. Canonical. What counts is
/// that the workspace's crates are below it: a root that is too high up
/// only means that fewer checkouts share units.
pub(crate) fn workspace_root(start: &Path) -> Option<PathBuf> {
    let mut nearest = None;
    for dir in start.ancestors() {
        if let Some(doc) = read_manifest(dir) {
            if doc.contains_key("workspace") {
                nearest = Some(dir);
                break;
            }
            nearest.get_or_insert(dir);
        }
    }
    nearest?.canonicalize().ok()
}

/// Where `cwd`'s Cargo target directory is expected to live, for diagnostic
/// checks (`forge doctor`, `forge store status`). Not called on the build
/// hot path.
pub(crate) fn project_target_dir(cwd: &Path) -> PathBuf {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(dir) = var("CARGO_TARGET_DIR").or_else(|| var("CARGO_BUILD_TARGET_DIR")) {
        return cwd.join(dir);
    }
    workspace_root(cwd).map(|root| root.join("target")).unwrap_or_else(|| cwd.to_path_buf())
}

/// Marker left by `forge worktree seed` inside each seeded profile directory
/// (containing only third-party dependencies, no workspace crates or
/// incremental sessions yet) so the first `forge build` treats workspace
/// crates as cold and restores them from the shared store.
pub(crate) const SEEDED_MARKER: &str = ".forge-seeded";

/// Profile directories under `target` for `profile` and target `triples`.
fn profile_dirs(target: &Path, profile: &str, triples: &[String]) -> Option<Vec<PathBuf>> {
    let name = match profile {
        "dev" | "test" => "debug",
        "bench" => "release",
        name => name,
    };
    // Cargo prepares the host's directory too when it builds for a target.
    if triples.is_empty() {
        return Some(vec![target.join(name)]);
    }
    let mut dirs = Vec::with_capacity(triples.len());
    // A target specification's directory is named after the file.
    for t in triples {
        let stem = Path::new(t).file_stem()?;
        dirs.push(target.join(if t.ends_with(".json") { stem } else { OsStr::new(t) }).join(name));
    }
    Some(dirs)
}

fn dirs_are_cold(dirs: &[PathBuf]) -> bool {
    dirs.iter().all(|dir| !dir.exists() || dir.join(SEEDED_MARKER).is_file())
}

/// Profile directories that `parsed` builds into, or `None` when a Cargo
/// config file selects the target/build directory.
fn target_profile_dirs(parsed: &CargoArgs, cwd: &Path, root: &Path) -> Option<Vec<PathBuf>> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if var("CARGO_BUILD_BUILD_DIR").is_some()
        || parsed.config_args.overrides.iter().any(|o| o.contains("-dir") || Path::new(o).is_file())
        || cargo_config_mentions_from(cwd, &["target-dir", "build-dir"])
    {
        return None;
    }
    let env = var("CARGO_TARGET_DIR").or_else(|| var("CARGO_BUILD_TARGET_DIR")).map(PathBuf::from);
    let target = target_dir_arg(&parsed.cargo).or(env).map_or_else(|| root.join("target"), |dir| cwd.join(dir));
    profile_dirs(&target, &parsed.profile, &parsed.targets)
}

/// Is this the first build of its profile in a target directory cargo has
/// not used yet (or freshly seeded by `forge worktree seed`)? Not when a
/// config file names that directory: only cargo knows where it is.
fn cold_target(parsed: &CargoArgs, cwd: &Path, root: &Path) -> bool {
    target_profile_dirs(parsed, cwd, root).is_some_and(|dirs| dirs_are_cold(&dirs))
}

/// Seeded-profile markers to clear once the first build in a seeded target succeeds.
fn seeded_markers_to_clear(parsed: &CargoArgs, cwd: &Path, root: &Path) -> Vec<PathBuf> {
    target_profile_dirs(parsed, cwd, root)
        .unwrap_or_default()
        .into_iter()
        .map(|dir| dir.join(SEEDED_MARKER))
        .filter(|marker| marker.is_file())
        .collect()
}

/// The value of cargo's `--target-dir`.
fn target_dir_arg(args: &[String]) -> Option<PathBuf> {
    let mut args = args.iter().take_while(|a| *a != "--");
    let mut found = None;
    while let Some(arg) = args.next() {
        if arg == "--target-dir" {
            found = args.next().map(PathBuf::from);
        } else if let Some(dir) = arg.strip_prefix("--target-dir=") {
            found = Some(PathBuf::from(dir));
        }
    }
    found
}

/// Why a toolchain was taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Source {
    /// `FORGE_CARGO`.
    ForgeCargo,
    /// `+toolchain`.
    Argument,
    /// `RUSTUP_TOOLCHAIN`.
    Env,
    /// The project's `rust-toolchain.toml` / `rust-toolchain`.
    Project,
    /// rustup's default toolchain (`settings.toml`).
    Default,
    /// The one `forge setup` recorded in the plugin's marker.
    Marker,
    /// The installed one the plugin links against.
    Plugin,
    /// rustup's floating `nightly`.
    Nightly,
    /// Whatever rustup picks here.
    Rustup,
    /// Pre-installed `rustc` / `cargo` resolved from `RUSTC` / `CARGO` / `PATH` without rustup.
    Path,
}

impl Source {
    /// The user named this toolchain.
    pub(crate) fn chosen(self) -> bool {
        matches!(self, Source::ForgeCargo | Source::Argument | Source::Env)
    }
}

pub(crate) struct Toolchain {
    cargo: PathBuf,
    pub(crate) rustc: PathBuf,
    /// `rustc -vV`.
    pub(crate) version: String,
    pub(crate) source: Source,
}

impl Toolchain {
    /// The `cargo` of this toolchain (what cargo puts in `CARGO`).
    pub(crate) fn cargo_path(&self) -> &Path {
        &self.cargo
    }

    fn new(cargo: PathBuf, rustc: PathBuf, source: Source) -> Option<Toolchain> {
        let version = rustc_version(&rustc)?;
        cargo_works(&cargo).then_some(Toolchain { cargo, rustc, version, source })
    }

    fn in_dir(dir: &Path, source: Source) -> Option<Toolchain> {
        Toolchain::new(tool_in(dir, "cargo"), tool_in(dir, "rustc"), source)
    }

    pub(crate) fn cargo(&self) -> &Path {
        &self.cargo
    }

    pub(crate) fn sysroot(&self) -> &Path {
        self.rustc.parent().and_then(Path::parent).unwrap_or(Path::new(""))
    }

    /// rustup's name for it, without the host.
    pub(crate) fn name(&self) -> Option<String> {
        let dir = self.sysroot();
        if dir.parent()?.file_name()? != "toolchains" {
            return None;
        }
        let name = dir.file_name()?.to_str()?;
        Some(name.strip_suffix(HOST_TARGET).and_then(|n| n.strip_suffix('-')).unwrap_or(name).to_owned())
    }

    /// The name that will still mean this rustc after a `rustup update`:
    /// `nightly` is named by the date of its channel manifest, `stable` by
    /// its release version.
    fn pinned_name(&self) -> Option<String> {
        let name = self.name()?;
        if name == "nightly" {
            let manifest = fs::read_to_string(self.sysroot().join("lib/rustlib/multirust-channel-manifest.toml")).unwrap_or_default();
            let date = manifest.lines().take(10).find_map(|l| l.strip_prefix("date = \"")?.strip_suffix('"'));
            return Some(date.map_or(name, |date| format!("nightly-{date}")));
        }
        if name == "stable" {
            return Some(self.release().map_or(name, str::to_owned));
        }
        Some(name)
    }

    pub(crate) fn release(&self) -> Option<&str> {
        self.version.lines().find_map(|l| l.strip_prefix("release: ")).map(str::trim).filter(|r| !r.is_empty())
    }

    /// Whether this toolchain matches a requested channel/version name such as
    /// `1.100.1`, `1.100.1-<host>`, `stable`, or `nightly`.
    pub(crate) fn matches_channel(&self, channel: &str) -> bool {
        if let Some(name) = self.name()
            && (channel == name || channel == format!("{name}-{HOST_TARGET}"))
        {
            return true;
        }
        if let Some(release) = self.release() {
            if channel == release || channel == format!("{release}-{HOST_TARGET}") {
                return true;
            }
            if channel == "stable" && !self.nightly() && !release.contains("beta") {
                return true;
            }
            if channel == "nightly" && self.nightly() {
                return true;
            }
        }
        false
    }

    /// Whether this is the rustc whose internals (`rustc_driver-<hash>`) a
    /// plugin links against.
    fn has_driver(&self, driver: &str) -> bool {
        if has_driver(self.sysroot(), driver) {
            return true;
        }
        // Another rustc's library is there: no need to ask.
        if has_driver(self.sysroot(), "rustc_driver-") {
            return false;
        }
        // `FORGE_RUSTC` can be a launcher, outside of its toolchain.
        let out = Command::new(&self.rustc).args(["--print", "sysroot"]).output().ok().filter(|o| o.status.success());
        out.and_then(|o| String::from_utf8(o.stdout).ok()).is_some_and(|s| has_driver(Path::new(s.trim_end()), driver))
    }

    pub(crate) fn nightly(&self) -> bool {
        self.version.lines().any(|l| l.starts_with("release:") && (l.contains("nightly") || l.contains("dev")))
    }

    pub(crate) fn host(&self) -> &str {
        self.version.lines().find_map(|l| l.strip_prefix("host: ")).unwrap_or("")
    }
}

fn home() -> PathBuf {
    std::env::home_dir().unwrap_or_default()
}

/// The rustup proxy, which resolves the toolchain the way `cargo` does for
/// the user. Not the first `cargo` on PATH: that may be another shim.
pub(super) fn proxy(tool: &str) -> PathBuf {
    let cargo_home = std::env::var_os("CARGO_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".cargo"));
    let p = cargo_home.join("bin").join(format!("{tool}{}", std::env::consts::EXE_SUFFIX));
    if p.exists() { p } else { PathBuf::from(tool) }
}

/// The cargo that commands without compilation receive.
fn pass_through_cargo() -> PathBuf {
    std::env::var_os("FORGE_CARGO")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| proxy("cargo"))
}

/// Whether `a` and `b` are the same program: one file, or copies of it
/// (rustup's proxies are hard links or copies of `rustup`).
pub(crate) fn same_program(a: &Path, b: &Path) -> bool {
    if let (Ok(ca), Ok(cb)) = (a.canonicalize(), b.canonicalize())
        && ca == cb
    {
        return true;
    }
    let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) else { return false };
    ma.len() == mb.len() && std::fs::read(a).ok().is_some_and(|da| std::fs::read(b).ok().is_some_and(|db| da == db))
}

/// Whether pass-through selected a real file other than rustup's proxy.
fn non_proxy_cargo(pass_through: &Path) -> bool {
    pass_through.is_file() && !same_program(pass_through, &proxy("rustup"))
}

/// Explain the split without changing which cargo either kind of command runs.
fn cargo_notice(compiling: &Path, pass_through: &Path) -> Option<String> {
    if !non_proxy_cargo(pass_through) || same_program(pass_through, compiling) {
        return None;
    }
    Some(format!(
        "compiling commands use {}; pass-through commands use {}",
        compiling.display(),
        pass_through.display()
    ))
}

/// One line printed by `xcrun <args>`, an existing absolute path.
pub(super) fn xcrun(args: &[&str]) -> Option<String> {
    let out = Command::new("/usr/bin/xcrun").args(args).stderr(Stdio::null()).output().ok()?;
    let line = String::from_utf8(out.stdout).ok()?.trim_end().to_string();
    (out.status.success() && line.starts_with('/') && !line.contains('\n') && Path::new(&line).exists()).then_some(line)
}

/// What every link step of the build would ask `xcrun` (see
/// `wrapper::link_step`): the compiler driver behind `/usr/bin/cc`, when
/// that is the `cc` rustc would run, and the macOS SDK, when `SDKROOT`
/// does not name one already. Asked on two threads while cargo starts,
/// and left in a file next to the session log: cargo is not kept waiting,
/// and a link step that comes before the answers runs as it always did.
struct LinkTools(Option<(PathBuf, std::sync::Arc<std::sync::Mutex<bool>>)>);

impl LinkTools {
    fn find(session: &Path) -> LinkTools {
        if !cfg!(target_os = "macos") || !Path::new("/usr/bin/xcrun").exists() {
            return LinkTools(None);
        }
        let file = crate::wrapper::link_tools_file(session);
        let out = file.clone();
        // Set once the build is over: the answers are not wanted any more.
        let over = std::sync::Arc::new(std::sync::Mutex::new(false));
        let build_over = over.clone();
        std::thread::spawn(move || {
            let path = std::env::var_os("PATH").unwrap_or_default();
            let first_cc = std::env::split_paths(&path).map(|d| d.join("cc")).find(|p| p.is_file());
            let shim = first_cc.as_deref() == Some(Path::new("/usr/bin/cc"));
            let cc = std::thread::spawn(move || if shim { xcrun(&["-f", "cc"]) } else { None });
            let sdk = if std::env::var_os("SDKROOT").is_some() { None } else { xcrun(&["--sdk", "macosx", "--show-sdk-path"]) };
            let cc = cc.join().ok().flatten();
            let Ok(over) = build_over.lock() else { return };
            if *over {
                return;
            }
            // Written whole, then renamed: a wrapper reads both answers or none.
            let tmp = out.with_extension("link-tmp");
            if fs::write(&tmp, format!("{}\n{}\n", cc.unwrap_or_default(), sdk.unwrap_or_default())).is_ok() {
                let _ = fs::rename(&tmp, &out);
            }
        });
        LinkTools(Some((file, over)))
    }

    /// The build is over. Does not wait for `xcrun` (a build with nothing
    /// to do is over before it answers).
    fn remove(self) {
        if let Some((file, over)) = self.0
            && let Ok(mut over) = over.lock()
        {
            *over = true;
            let _ = fs::remove_file(file);
        }
    }
}

fn tool_in(dir: &Path, name: &str) -> PathBuf {
    dir.join("bin").join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

fn rustc_version(rustc: &Path) -> Option<String> {
    tool_version(rustc, "rustc", |v| v.contains("host: "))
}

fn cargo_works(cargo: &Path) -> bool {
    tool_version(cargo, "cargo", |v| v.starts_with("cargo ")).is_some()
}

/// What `<tool> -vV` prints, if it is `valid`.
fn tool_version(tool: &Path, name: &str, valid: fn(&str) -> bool) -> Option<String> {
    // `rustc -vV` costs ~20 ms: remember it per binary. (Not executable any
    // more: the same length and time, other permissions.) Another binary
    // renamed over this one can have the same length and time (written in
    // the same clock tick): its inode and change time tell them apart.
    let md = fs::metadata(tool).ok()?;
    let mut h = Hasher::derive_key("forge store v2 tool version");
    h.field(tool.as_os_str().as_encoded_bytes());
    h.field(format!("{} {:?} {:?}", md.len(), md.modified().ok(), md.permissions()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        h.field(format!("{} {} {}.{}", md.dev(), md.ino(), md.ctime(), md.ctime_nsec()));
    }
    let cache = store::forge_home().join("cache").join(format!("{name}-{}", &h.hex()[..24]));
    if let Ok(v) = fs::read_to_string(&cache) {
        return Some(v);
    }
    let out = Command::new(tool).arg("-vV").output().ok()?;
    let v = String::from_utf8(out.stdout).ok().filter(|v| out.status.success() && valid(v))?;
    let _ = fs::create_dir_all(cache.parent().unwrap());
    let _ = fs::write(&cache, &v);
    Some(v)
}

/// The toolchain file rustup would obey in `dir`, and what it asks for.
pub(crate) fn project_toolchain(dir: &Path) -> Option<(PathBuf, String)> {
    dir.ancestors().flat_map(|d| [d.join("rust-toolchain"), d.join("rust-toolchain.toml")]).find_map(|file| {
        let text = fs::read_to_string(&file).ok()?;
        let channel = match toml_edit::Document::parse(text.as_str()) {
            Ok(doc) => {
                let get = |key| doc.get("toolchain").and_then(|t| t.get(key)).and_then(|v| v.as_str()).map(str::to_owned);
                get("channel").or_else(|| get("path"))?
            }
            // The old format: just the name.
            Err(_) => text.lines().next()?.trim().to_owned(),
        };
        Some((file, channel))
    })
}

fn rustup_default_toolchain(rustup_home: &Path) -> Option<String> {
    let text = fs::read_to_string(rustup_home.join("settings.toml")).ok()?;
    let doc = toml_edit::Document::parse(text.as_str()).ok()?;
    doc.get("default_toolchain")?.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned)
}

/// The toolchain to build with: `+name` if given, else the active project's
/// or rustup default's when a plugin matches it, else the one a plugin was
/// installed for, else nightly, else whatever rustup picks here.
pub(crate) fn find_toolchain(explicit: Option<&str>) -> Result<Toolchain, String> {
    find_toolchain_in(explicit, &std::env::current_dir().unwrap_or_default())
}

fn find_toolchain_in(explicit: Option<&str>, dir: &Path) -> Result<Toolchain, String> {
    let plugins = find_plugins();
    let project = project_toolchain(dir).map(|(_, ch)| ch);
    find_toolchain_for(explicit, &plugins, project.as_deref())
}

pub(crate) fn rustup_home() -> PathBuf {
    std::env::var_os("RUSTUP_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".rustup"))
}

fn toolchain_from_env(rustup_home: &Path, plugins: &[PathBuf]) -> Option<String> {
    let name = std::env::var("RUSTUP_TOOLCHAIN").ok().filter(|name| !name.is_empty())?;
    if name.contains("nightly") {
        return Some(name);
    }
    let tc = toolchain_dirs(rustup_home, &name).iter().find_map(|dir| Toolchain::in_dir(dir, Source::Env))?;
    plugins.iter().any(|p| plugin_mismatch(p, &tc).is_none()).then_some(name)
}

/// Whether `FORGE_OFFLINE` disables network access (`1`, `true`, `yes`, or any
/// non-empty value other than `0` / `false` / `no` / `off`).
pub(crate) fn offline_mode() -> bool {
    std::env::var("FORGE_OFFLINE").ok().is_some_and(|v| {
        let v = v.trim();
        !v.is_empty() && !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
    })
}

/// Locate an executable named `spec` on `PATH`, or directly if `spec` contains
/// a path separator.
fn resolve_tool(spec: &OsStr) -> Option<PathBuf> {
    let p = Path::new(spec);
    if p.components().count() > 1 || p.is_absolute() {
        return p.is_file().then(|| p.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    let dirs: Vec<PathBuf> = std::env::split_paths(&path_var).collect();
    #[cfg(unix)]
    {
        crate::native_cache::find(&dirs, spec)
    }
    #[cfg(not(unix))]
    {
        let exe = if p.extension().is_none() && !std::env::consts::EXE_SUFFIX.is_empty() {
            let mut s = spec.to_os_string();
            s.push(std::env::consts::EXE_SUFFIX);
            PathBuf::from(s)
        } else {
            p.to_path_buf()
        };
        dirs.iter().map(|d| d.join(&exe)).find(|c| c.is_file())
    }
}

/// Locate `rustup` only when it is on `PATH` or when `rustup_home/toolchains`
/// exists alongside `$CARGO_HOME/bin/rustup`. Avoids spawning `rustup` in
/// rustup-free environments.
fn resolve_rustup(rustup_home: &Path) -> Option<PathBuf> {
    if let Some(p) = resolve_tool(OsStr::new("rustup")) {
        return Some(p);
    }
    if rustup_home.join("toolchains").is_dir() {
        let p = proxy("rustup");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Resolve a pre-installed `rustc` + `cargo` from `RUSTC` / `CARGO` / `PATH`
/// without invoking `rustup`.
fn find_path_toolchain(source: Source) -> Option<Toolchain> {
    let rustc = std::env::var_os("RUSTC")
        .filter(|v| !v.is_empty())
        .and_then(|v| resolve_tool(&v))
        .or_else(|| resolve_tool(OsStr::new("rustc")))?;
    let cargo = std::env::var_os("CARGO")
        .filter(|v| !v.is_empty())
        .and_then(|v| resolve_tool(&v))
        .or_else(|| {
            let sibling = rustc.with_file_name(format!("cargo{}", std::env::consts::EXE_SUFFIX));
            sibling.is_file().then_some(sibling)
        })
        .or_else(|| resolve_tool(OsStr::new("cargo")))?;
    Toolchain::new(cargo, rustc, source)
}

/// Whether the environment names the toolchain, which may not work.
pub(crate) fn toolchain_chosen() -> bool {
    std::env::var_os("FORGE_CARGO").is_some()
        || std::env::var_os("FORGE_RUSTC").is_some()
        || toolchain_from_env(&rustup_home(), &find_plugins()).is_some()
}

pub(crate) fn toolchain_installed(rustup_home: &Path, name: &str) -> bool {
    toolchain_dirs(rustup_home, name).iter().any(|dir| Toolchain::in_dir(dir, Source::Marker).is_some())
}

fn find_toolchain_for(explicit: Option<&str>, plugins: &[PathBuf], project_channel: Option<&str>) -> Result<Toolchain, String> {
    if let Some(cargo) = std::env::var_os("FORGE_CARGO").map(PathBuf::from) {
        let rustc = std::env::var_os("FORGE_RUSTC").map(PathBuf::from).unwrap_or_else(|| cargo.with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX)));
        return Toolchain::new(cargo, rustc, Source::ForgeCargo).ok_or_else(|| "FORGE_CARGO / FORGE_RUSTC do not point to a working toolchain".to_string());
    }
    if let Some(rustc) = std::env::var_os("FORGE_RUSTC").map(PathBuf::from) {
        let cargo = {
            let sibling = rustc.with_file_name(format!("cargo{}", std::env::consts::EXE_SUFFIX));
            sibling
                .is_file()
                .then_some(sibling)
                .or_else(|| std::env::var_os("CARGO").filter(|v| !v.is_empty()).and_then(|v| resolve_tool(&v)))
                .or_else(|| resolve_tool(OsStr::new("cargo")))
        };
        return cargo
            .and_then(|cargo| Toolchain::new(cargo, rustc, Source::ForgeCargo))
            .ok_or_else(|| "FORGE_CARGO / FORGE_RUSTC do not point to a working toolchain".to_string());
    }
    let home = rustup_home();
    // Like rustup itself, an explicit `+toolchain` wins, then RUSTUP_TOOLCHAIN.
    // Without this, a newer `nightly-<host>` directory installed next to a
    // pinned nightly would silently replace the rustc the plugin was built for.
    let from_env = toolchain_from_env(&home, plugins);
    let selected = explicit.map(|n| (n, Source::Argument)).or(from_env.as_deref().map(|n| (n, Source::Env)));
    find_rustup_toolchain(&home, selected, plugins, project_channel)
}

/// The directories rustup's toolchain `name` can have.
fn toolchain_dirs(rustup_home: &Path, name: &str) -> [PathBuf; 2] {
    [format!("{name}-{HOST_TARGET}"), name.to_string()].map(|dir| rustup_home.join("toolchains").join(dir))
}

/// What keeps the installed toolchain `name` from being used: the tool it
/// lacks. None if it works, or is not installed at all.
pub(crate) fn missing_tool(rustup_home: &Path, name: &str) -> Option<&'static str> {
    let dir = toolchain_dirs(rustup_home, name).into_iter().find(|dir| dir.is_dir())?;
    if rustc_version(&tool_in(&dir, "rustc")).is_none() {
        return Some("rustc");
    }
    (!cargo_works(&tool_in(&dir, "cargo"))).then_some("cargo")
}

fn find_rustup_toolchain(rustup_home: &Path, selected: Option<(&str, Source)>, plugins: &[PathBuf], project_channel: Option<&str>) -> Result<Toolchain, String> {
    let direct = |name: &str, source: Source| toolchain_dirs(rustup_home, name).iter().find_map(|dir| Toolchain::in_dir(dir, source));
    let via_rustup = |name: Option<&str>, source: Source| {
        let rustup = resolve_rustup(rustup_home)?;
        let which = |tool: &str| {
            let mut c = Command::new(&rustup);
            c.args(["which", tool]);
            if let Some(n) = name {
                c.args(["--toolchain", n]);
            }
            let out = c.output().ok().filter(|o| o.status.success())?;
            Some(PathBuf::from(String::from_utf8(out.stdout).ok()?.trim()))
        };
        Toolchain::new(which("cargo")?, which("rustc")?, source)
    };
    if let Some((name, source)) = selected {
        return direct(name, source)
            .or_else(|| via_rustup(Some(name), source))
            .or_else(|| {
                if missing_tool(rustup_home, name).is_some() {
                    return None;
                }
                find_path_toolchain(source).filter(|tc| tc.matches_channel(name))
            })
            .ok_or_else(|| match missing_tool(rustup_home, name) {
                Some(tool) => format!("toolchain `{name}` has no working {tool}"),
                None => format!("toolchain `{name}` not found"),
            });
    }
    let matching_plugin = |tc: &Toolchain| plugins.iter().find(|p| plugin_mismatch(p, tc).is_none());
    // Project `rust-toolchain.toml` / `rust-toolchain` when one of our plugins
    // matches it (e.g. a nightly-2026-11-13 project when both stable and
    // nightly plugins are installed).
    if let Some(channel) = project_channel
        && let Some(tc) = direct(channel, Source::Project)
        && matching_plugin(&tc).is_some()
    {
        return Ok(tc);
    }
    // Rustup's default toolchain when one of our plugins matches it. If the
    // default is floating (`stable`/`nightly`) and the matching plugin's
    // pinned toolchain is also installed, prefer the pinned one so a
    // concurrent `rustup update` cannot shift it.
    if let Some(default) = rustup_default_toolchain(rustup_home)
        && let Some(tc) = direct(&default, Source::Default)
        && let Some(plugin) = matching_plugin(&tc)
    {
        let floating = matches!(tc.name().as_deref(), Some("stable" | "nightly" | "beta"));
        if floating
            && let Some(marker) = Marker::read(plugin)
            && marker.built_for(&tc)
            && let Some(pinned) = marker.toolchain.as_deref()
            && !matches!(pinned, "stable" | "nightly" | "beta")
            && let Some(pinned_tc) = direct(pinned, Source::Marker)
        {
            return Ok(pinned_tc);
        }
        return Ok(tc);
    }
    // Only if it is installed (no rustup, which would install it): the
    // plugin's rustc stays there when `rustup update` replaces `nightly`/`stable`.
    // Not a plugin for another machine: its toolchain cannot load it either.
    for plugin in plugins {
        let pinned = Marker::read(plugin).filter(|m| !m.foreign()).and_then(|m| m.toolchain);
        if let Some(tc) = pinned.and_then(|name| direct(&name, Source::Marker)) {
            return Ok(tc);
        }
    }
    let tc = direct("nightly", Source::Nightly).or_else(|| via_rustup(None, Source::Rustup));
    // A plugin without such a marker, or whose toolchain has another name now.
    if !plugins.is_empty() && tc.as_ref().is_none_or(|tc| matching_plugin(tc).is_none()) {
        for plugin in plugins {
            if let Some(tc) = plugin_driver(plugin).and_then(|driver| toolchain_with_driver(rustup_home, &driver)) {
                return Ok(tc);
            }
        }
    }
    tc.or_else(|| direct("stable", Source::Default))
        .or_else(|| find_path_toolchain(Source::Path))
        .ok_or_else(|| "no Rust toolchain found (install rustup, or ensure rustc and cargo are on PATH)".to_string())
}

/// The installed toolchain that has `driver`, under the name that lasts.
fn toolchain_with_driver(rustup_home: &Path, driver: &str) -> Option<Toolchain> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(rustup_home.join("toolchains")).ok()?.flatten().map(|e| e.path()).collect();
    dirs.retain(|dir| has_driver(dir, driver));
    dirs.sort_by_key(|dir| {
        let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let short = name.strip_suffix(HOST_TARGET).and_then(|n| n.strip_suffix('-')).unwrap_or(&name);
        let pinned = short.starts_with("nightly-2")
            || (short.as_bytes().first().is_some_and(u8::is_ascii_digit)
                && short.bytes().filter(|&b| b == b'.').count() >= 2);
        let minor = short.as_bytes().first().is_some_and(u8::is_ascii_digit);
        (!pinned, !minor, name)
    });
    dirs.iter().find_map(|dir| Toolchain::in_dir(dir, Source::Plugin))
}

fn has_driver(sysroot: &Path, driver: &str) -> bool {
    // (The DLL is in `bin`.)
    ["lib", "bin"].iter().filter_map(|d| fs::read_dir(sysroot.join(d)).ok()).flat_map(|rd| rd.flatten())
        .any(|e| e.file_name().to_string_lossy().contains(driver))
}

/// The `DT_NEEDED` entries of a 64-bit little-endian ELF shared object
/// (Linux Arm64 and x64), the libraries the dynamic loader opens with it.
/// None: not such an ELF file, or a malformed one.
fn elf_needed(data: &[u8]) -> Option<Vec<&str>> {
    const PT_LOAD: u32 = 1;
    const PT_DYNAMIC: u32 = 2;
    const DT_NULL: u64 = 0;
    const DT_NEEDED: u64 = 1;
    const DT_STRTAB: u64 = 5;
    const DT_STRSZ: u64 = 10;
    // ELF magic, ELFCLASS64, ELFDATA2LSB.
    if data.get(..6)? != b"\x7fELF\x02\x01" {
        return None;
    }
    let u16_at = |at: usize| Some(u16::from_le_bytes(data.get(at..at.checked_add(2)?)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(data.get(at..at.checked_add(4)?)?.try_into().ok()?));
    let u64_at = |at: usize| Some(u64::from_le_bytes(data.get(at..at.checked_add(8)?)?.try_into().ok()?));
    let (phoff, phentsize, phnum) = (usize::try_from(u64_at(0x20)?).ok()?, usize::from(u16_at(0x36)?), usize::from(u16_at(0x38)?));
    if phentsize < 0x38 {
        return None;
    }
    let mut loads = Vec::new();
    let mut dynamic = None;
    for i in 0..phnum {
        let ph = phoff.checked_add(i.checked_mul(phentsize)?)?;
        let (offset, vaddr, filesz) = (
            u64_at(ph.checked_add(0x08)?)?,
            u64_at(ph.checked_add(0x10)?)?,
            u64_at(ph.checked_add(0x20)?)?,
        );
        match u32_at(ph)? {
            PT_LOAD => loads.push((vaddr, offset, filesz)),
            PT_DYNAMIC => dynamic = Some((offset, filesz)),
            _ => {}
        }
    }
    let (dyn_offset, dyn_size) = dynamic?;
    // `DT_STRTAB` is an address: where the segment that holds it is in the file.
    let file_offset = |addr: u64| {
        loads.iter().find(|&&(vaddr, _, size)| addr >= vaddr && addr - vaddr < size).and_then(|&(vaddr, offset, _)| {
            usize::try_from((addr - vaddr).checked_add(offset)?).ok()
        })
    };
    let (mut needed, mut strtab, mut strsz) = (Vec::new(), None, None);
    let start = usize::try_from(dyn_offset).ok()?;
    let dyn_end = start.checked_add(usize::try_from(dyn_size).ok()?)?;
    let mut entry = start;
    while entry.checked_add(16).is_some_and(|end| end <= dyn_end) {
        match (u64_at(entry)?, u64_at(entry + 8)?) {
            (DT_NULL, _) => break,
            (DT_NEEDED, name) => needed.push(name),
            (DT_STRTAB, addr) => strtab = Some(addr),
            (DT_STRSZ, sz) => strsz = Some(sz),
            _ => {}
        }
        entry += 16;
    }
    let strtab = file_offset(strtab?)?;
    let strtab_slice = match strsz {
        Some(sz) => data.get(strtab..strtab.checked_add(usize::try_from(sz).ok()?)?)?,
        None => data.get(strtab..)?,
    };
    needed.into_iter().map(|name| {
        let rest = strtab_slice.get(usize::try_from(name).ok()?..)?;
        std::str::from_utf8(&rest[..memchr::memchr(0, rest)?]).ok()
    }).collect()
}

/// `rustc_driver-<hash>` from the ELF plugin's `librustc_driver-<hash>.so`
/// dependency.
fn elf_plugin_driver(data: &[u8]) -> Option<String> {
    elf_needed(data)?.into_iter().find_map(|lib| {
        let driver = lib.strip_prefix("lib")?.strip_suffix(".so")?;
        let hash = driver.strip_prefix("rustc_driver-")?;
        (hash.len() >= 8 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| driver.to_owned())
    })
}

fn scan_plugin_driver(data: &[u8]) -> Option<String> {
    // An ELF plugin says exactly: its dynamic section (never fall back to a
    // raw byte scan on ELF files). Mach-O and PE: the name is near the start.
    if data.starts_with(b"\x7fELF") {
        return elf_plugin_driver(data);
    }
    const PREFIX: &[u8] = b"rustc_driver-";
    let find_in = |slice: &[u8]| {
        memchr::memmem::find_iter(slice, PREFIX).find_map(|at| {
            let hash = data[at + PREFIX.len()..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
            (hash >= 8).then(|| String::from_utf8_lossy(&data[at..at + PREFIX.len() + hash]).into_owned())
        })
    };
    // Mach-O LC_LOAD_DYLIB and ELF dynamic headers sit near the start of the
    // plugin; scan the first 64 KiB before scanning the entire ~10 MB image.
    let head = data.len().min(64 << 10);
    find_in(&data[..head]).or_else(|| if head < data.len() { find_in(data) } else { None })
}

fn plugin_meta_key(canon: &Path, md: &fs::Metadata) -> Option<String> {
    #[cfg(unix)]
    {
        let mut h = Hasher::derive_key("forge store v2 plugin meta");
        h.field(canon.as_os_str().as_encoded_bytes());
        h.field(md.dev().to_string());
        h.field(md.ino().to_string());
        h.field(md.len().to_string());
        h.field(format!("{}:{}", md.mtime(), md.mtime_nsec()));
        h.field(format!("{}:{}", md.ctime(), md.ctime_nsec()));
        Some(h.hex())
    }
    #[cfg(not(unix))]
    {
        let _ = (canon, md);
        None
    }
}

fn valid_plugin_digest(digest: &str) -> bool {
    digest.strip_prefix("blake3-").is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn compute_plugin_digest(data: &[u8]) -> String {
    format!("blake3-{}", hash::hex_of(data))
}

type PluginInfoMap = HashMap<String, (Option<String>, String)>;

/// Returns `(rustc_driver_name, backend_digest)` for `plugin`, reading the
/// ~10 MB shared library at most once on a miss and zero times when the
/// plugin is settled and matches `$FORGE_HOME/cache/plugin-meta-v1-*`.
fn plugin_info(plugin: &Path) -> std::io::Result<(Option<String>, String)> {
    static CACHE: Mutex<Option<PluginInfoMap>> = Mutex::new(None);
    let started = SystemTime::now();
    let canon = plugin.canonicalize().unwrap_or_else(|_| plugin.to_path_buf());
    let md = fs::metadata(&canon)?;
    let settled = store::settled(&md, started);
    let meta_key = if settled { plugin_meta_key(&canon, &md) } else { None };
    let cache_file = |key: &str| store::forge_home().join("cache").join(format!("plugin-meta-v1-{}", &key[..24.min(key.len())]));
    if let Some(ref key) = meta_key {
        if let Some(entry) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(key)).cloned() {
            return Ok(entry);
        }
        let cache_path = cache_file(key);
        if let Ok(text) = fs::read_to_string(&cache_path)
            && let Some(rest) = text.trim_end_matches('\n').strip_prefix("v1\t")
        {
            let mut parts = rest.split('\t');
            if let (Some(k), Some(digest), Some(driver), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
                && k == key
                && valid_plugin_digest(digest)
            {
                let driver = (!driver.is_empty()).then(|| driver.to_string());
                let digest = digest.to_string();
                CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key.clone(), (driver.clone(), digest.clone()));
                return Ok((driver, digest));
            }
        }
    }
    let data = fs::read(&canon)?;
    let driver = scan_plugin_driver(&data);
    let digest = compute_plugin_digest(&data);
    if let Some(key) = meta_key
        && fs::metadata(&canon).ok().and_then(|now| plugin_meta_key(&canon, &now)).as_deref() == Some(key.as_str())
    {
        CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key.clone(), (driver.clone(), digest.clone()));
        let cache_path = cache_file(&key);
        let driver_str = driver.as_deref().unwrap_or("");
        if !driver_str.contains(['\t', '\n', '\r']) {
            let _ = crate::wrapper::write_artifact_record(&cache_path, &format!("v1\t{key}\t{digest}\t{driver_str}\n"));
        }
    }
    Ok((driver, digest))
}

/// The compiler library the plugin links against, `rustc_driver-<hash>`: the
/// hash is another one in every build of rustc.
fn plugin_driver(plugin: &Path) -> Option<String> {
    plugin_info(plugin).ok().and_then(|(driver, _)| driver)
}

/// Why `plugin` does not load into the rustc of `tc`: for builds and for
/// `forge doctor`. A marker that names this rustc is not enough, the plugin
/// may have been replaced under it.
pub(crate) fn plugin_mismatch(plugin: &Path, tc: &Toolchain) -> Option<String> {
    let line = |v: &str| v.lines().next().unwrap_or("?").to_string();
    let marker = Marker::read(plugin);
    if let Some(m) = &marker && !m.built_for(tc) {
        let (built, this) = (line(&m.version), line(&tc.version));
        // Same release for another machine: an x64 and an Arm64 toolchain.
        let host = |v: &str| v.lines().find_map(|l| l.strip_prefix("host: ")).map(str::to_owned);
        if built == this && let (Some(a), Some(b)) = (host(&m.version), host(&tc.version)) && a != b {
            return Some(format!("the Forge plugin was built for `{built}` on {a}, not on {b}"));
        }
        return Some(format!("the Forge plugin was built for `{built}`, not `{this}`"));
    }
    let driver = plugin_driver(plugin).filter(|driver| !tc.has_driver(driver))?;
    Some(match marker {
        Some(_) => format!("the Forge plugin links against another rustc than its marker says ({driver})"),
        None => format!("the Forge plugin was built for another rustc ({driver}) than `{}`", line(&tc.version)),
    })
}

/// Whether `plugin` links against this rustc, whatever the marker says.
/// None: the plugin does not say what it links against.
pub(crate) fn plugin_links_to(plugin: &Path, tc: &Toolchain) -> Option<bool> {
    plugin_driver(plugin).map(|driver| tc.has_driver(&driver))
}

/// All Forge plugins in `$FORGE_HOME/backend`: the top-level plugin plus any
/// per-toolchain subdirectories (`backend/<toolchain>/<PLUGIN>`), in
/// deterministic order.
fn installed_plugins(backend_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let top = backend_dir.join(PLUGIN);
    if top.is_file() {
        out.push(top);
    }
    if let Ok(rd) = fs::read_dir(backend_dir) {
        let mut subdirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        subdirs.sort();
        for dir in subdirs {
            let candidate = dir.join(PLUGIN);
            if candidate.is_file() {
                out.push(candidate);
            }
        }
    }
    out
}

/// Every discovered Forge plugin, in priority order: `FORGE_BACKEND` alone if
/// set, otherwise installed plugins under `$FORGE_HOME/backend/` and any
/// plugin built next to the `forge` binary. An explicit `FORGE_HOME` prefers
/// its installed plugins over a sibling next to `forge`.
pub(crate) fn find_plugins() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("FORGE_BACKEND").map(PathBuf::from) {
        return p.is_file().then_some(p).into_iter().collect();
    }
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.canonicalize().ok()).and_then(|e| e.parent().map(Path::to_path_buf));
    let sibling = exe_dir.as_ref().map(|d| d.join(PLUGIN)).filter(|p| p.is_file());
    let installed = installed_plugins(&store::forge_home().join("backend"));
    let mut all = Vec::with_capacity(installed.len() + usize::from(sibling.is_some()));
    if std::env::var_os("FORGE_HOME").is_some() {
        all.extend(installed);
        all.extend(sibling);
    } else {
        all.extend(sibling);
        all.extend(installed);
        if let Some(bundled) = exe_dir.as_ref().and_then(|d| d.parent()).map(|p| installed_plugins(&p.join("backend"))) {
            all.extend(bundled);
        }
    }
    let mut seen = HashSet::new();
    all.retain(|p| seen.insert(p.canonicalize().unwrap_or_else(|_| p.clone())));
    all
}

/// The best Forge plugin for `tc`: one whose marker and `rustc_driver-<hash>`
/// match `tc`, falling back to the primary installed plugin so callers can
/// report a clear mismatch.
pub(crate) fn find_plugin_for(tc: &Toolchain) -> Option<PathBuf> {
    let plugins = find_plugins();
    let matching: Vec<&PathBuf> = plugins.iter().filter(|p| plugin_mismatch(p, tc).is_none()).collect();
    if let Some(&with_marker) = matching.iter().find(|p| Marker::read(p).is_some()) {
        return Some(with_marker.clone());
    }
    if let Some(release) = tc.release()
        && let Some(&by_dir) = matching.iter().find(|p| p.parent().and_then(Path::file_name).and_then(OsStr::to_str) == Some(release))
    {
        return Some(by_dir.clone());
    }
    if let Some(&matched) = matching.first() {
        return Some(matched.clone());
    }
    plugins.into_iter().next()
}

pub(crate) fn allow_untrusted_plugin() -> bool {
    std::env::var_os("FORGE_ALLOW_UNTRUSTED_BACKEND").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Where the plugin at `path` really is (every symbolic link resolved), if
/// no other local user could replace it there; otherwise why. Each
/// component of the path, and of every link target met on the way, is
/// inspected in turn: the file and every directory it is reached through
/// must belong to this user or to root, and must not be writable by others:
/// by every user (a sticky directory like `/tmp` excepted, where only an
/// entry's owner can rename it) or by a group other users can be in (only
/// root's group and this user's private group are trusted). Inside a user
/// namespace, the directories above the home directory may belong to the
/// owner unmapped files show as (see `trust.rs`). Anything that cannot be
/// inspected is untrusted. Load the returned path, not `path`: no one else
/// can change what it leads to.
#[cfg(unix)]
pub(crate) fn trusted_plugin(path: &Path) -> Result<PathBuf, String> {
    resolve_trusted(path, false, crate::trust::Writers::current())
        .map_err(|why| format!("the Forge plugin is untrusted: {why}"))
}

#[cfg(not(unix))]
pub(crate) fn trusted_plugin(path: &Path) -> Result<PathBuf, String> {
    Ok(path.to_path_buf())
}

/// Why another local user could replace the plugin at `path`, or `None`
/// (see [`trusted_plugin`]).
pub(crate) fn untrusted_plugin(path: &Path) -> Option<String> {
    trusted_plugin(path).err()
}

/// Why another local user could change what is in the directory `dir`, or
/// the resolved trusted path (the rules of [`trusted_plugin`]).
#[cfg(unix)]
pub(crate) fn trusted_dir(dir: &Path) -> Result<PathBuf, String> {
    resolve_trusted(dir, true, crate::trust::Writers::current())
}

#[cfg(not(unix))]
pub(crate) fn trusted_dir(dir: &Path) -> Result<PathBuf, String> {
    Ok(dir.to_path_buf())
}

/// Why another local user could change what is in the directory `dir`, or
/// `None` (the rules of [`trusted_plugin`]).
#[cfg(all(test, unix))]
pub(crate) fn untrusted_dir(dir: &Path) -> Option<String> {
    trusted_dir(dir).err()
}

/// [`trusted_plugin`] (`want_dir`: of a directory) by the rules of `writers`.
#[cfg(unix)]
fn resolve_trusted(path: &Path, want_dir: bool, writers: &crate::trust::Writers) -> Result<PathBuf, String> {
    use std::path::Component;
    let check = |p: &Path, md: &fs::Metadata| -> Result<(), String> {
        let mode = md.mode();
        let dir = md.is_dir();
        let sticky = dir && mode & 0o1000 != 0;
        let what = if dir { "the directory " } else { "" };
        if !writers.owner(p, md.uid()) {
            let outside = if writers.unmapped.as_ref().is_some_and(|u| u.uid == md.uid()) { " outside this user namespace" } else { "" };
            Err(format!("{what}{} belongs to another user{outside} (uid {})", p.display(), md.uid()))
        } else if mode & 0o002 != 0 && !sticky {
            Err(format!("{what}{} is writable by every user (mode {:o})", p.display(), mode & 0o7777))
        } else if mode & 0o020 != 0 && !sticky && !writers.group(md.gid()) {
            Err(format!("{what}{} is writable by group {}, which other users can be in (mode {:o})", p.display(), md.gid(), mode & 0o7777))
        } else {
            Ok(())
        }
    };
    let inspect = |p: &Path| fs::symlink_metadata(p).map_err(|e| format!("cannot inspect {}: {e}", p.display()));
    enum Part {
        Root,
        Up,
        Name(std::ffi::OsString),
    }
    // What is left to walk, next component last.
    let push = |todo: &mut Vec<Part>, p: &Path| {
        let parts: Vec<Part> = p.components().filter_map(|c| match c {
            Component::RootDir => Some(Part::Root),
            Component::ParentDir => Some(Part::Up),
            Component::Normal(name) => Some(Part::Name(name.to_os_string())),
            _ => None,
        }).collect();
        todo.extend(parts.into_iter().rev());
    };
    let abs = std::path::absolute(path).map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
    let mut todo = Vec::new();
    push(&mut todo, &abs);
    let mut resolved = PathBuf::from("/");
    let mut last = None;
    let mut links = 0;
    while let Some(part) = todo.pop() {
        match part {
            Part::Root => {
                resolved = PathBuf::from("/");
                let md = inspect(&resolved)?;
                check(&resolved, &md)?;
                last = Some(md);
            }
            // `resolved` has no links left: its parent was checked on the way.
            Part::Up => {
                resolved.pop();
                last = Some(inspect(&resolved)?);
            }
            Part::Name(name) => {
                let next = resolved.join(name);
                let md = inspect(&next)?;
                if md.file_type().is_symlink() {
                    // Even in a sticky directory, another user can create a
                    // symlink pointing anywhere; only trust links owned by
                    // this user or root.
                    if !writers.owner(&next, md.uid()) {
                        return Err(format!("symbolic link {} belongs to another user (uid {})", next.display(), md.uid()));
                    }
                    links += 1;
                    if links > 40 {
                        return Err(format!("too many symbolic links in {}", path.display()));
                    }
                    let target = fs::read_link(&next).map_err(|e| format!("cannot inspect {}: {e}", next.display()))?;
                    push(&mut todo, &target);
                    continue;
                }
                check(&next, &md)?;
                if !md.is_dir() && !todo.is_empty() {
                    return Err(format!("{} is not a directory", next.display()));
                }
                resolved = next;
                last = Some(md);
            }
        }
    }
    match last {
        Some(md) if md.is_dir() == want_dir && (want_dir || md.is_file()) => Ok(resolved),
        _ if want_dir => Err(format!("{} is not a directory", resolved.display())),
        _ => Err(format!("{} is not a regular file", resolved.display())),
    }
}

/// Digest of the backend plugin, cached by settled file metadata when possible.
fn backend_digest(plugin: &Path) -> std::io::Result<String> {
    plugin_info(plugin).map(|(_, digest)| digest)
}

pub(crate) fn version_marker(plugin: &Path) -> PathBuf {
    plugin.with_extension("rustc-version")
}

/// Where cargo looks for its configuration.
struct ConfigPlace {
    cwd: PathBuf,
    cargo_home: PathBuf,
    /// None: only `cargo_home`.
    start: Option<PathBuf>,
}

impl ConfigPlace {
    fn of(args: &CargoArgs) -> Result<ConfigPlace, String> {
        let mut cwd = std::env::current_dir().map_err(|e| e.to_string())?;
        if let Some(dir) = &args.config_args.directory {
            cwd = cwd.join(dir).canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let cargo_home = std::env::var_os("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
        let start = if args.subcommand.as_deref() == Some("install") {
            // Registry installs ignore local config. Path installs start at the package.
            args.project.as_ref().map(|p| cwd.join(p).canonicalize()).transpose().map_err(|e| e.to_string())?
        } else {
            Some(cwd.clone())
        };
        Ok(ConfigPlace { cwd, cargo_home, start })
    }

    /// The directories that can have a configuration file, nearest first.
    fn dirs(&self) -> impl Iterator<Item = PathBuf> {
        self.start.iter().flat_map(|p| p.ancestors().map(|d| d.join(".cargo"))).chain(std::iter::once(self.cargo_home.clone()))
    }
}

/// As in cargo, `config` hides `config.toml`.
pub(crate) fn config_file(dir: &Path) -> PathBuf {
    let legacy = dir.join("config");
    if legacy.exists() { legacy } else { dir.join("config.toml") }
}

/// What `forge setup` writes next to the plugin: `rustc -vV` of the rustc it
/// was built for (the commit is in there), and rustup's name for that
/// toolchain as a last line, `toolchain: nightly-2026-11-13`. Older markers,
/// and those of a toolchain that is not rustup's, have no such line.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Marker {
    pub(crate) version: String,
    pub(crate) toolchain: Option<String>,
}

impl Marker {
    pub(crate) fn read(plugin: &Path) -> Option<Marker> {
        fs::read_to_string(version_marker(plugin)).ok().map(|text| Marker::parse(&text))
    }

    fn parse(text: &str) -> Marker {
        let name = |l: &str| l.strip_prefix("toolchain:").map(|n| n.trim().to_owned());
        Marker {
            version: text.lines().filter(|l| name(l).is_none()).flat_map(|l| [l, "\n"]).collect(),
            toolchain: text.lines().find_map(name).filter(|n| !n.is_empty()),
        }
    }

    fn to_text(&self) -> String {
        let mut text = format!("{}\n", self.version.trim_end());
        if let Some(name) = &self.toolchain {
            text += &format!("toolchain: {name}\n");
        }
        text
    }

    pub(crate) fn built_for(&self, tc: &Toolchain) -> bool {
        self.version.trim_end().lines().eq(tc.version.trim_end().lines())
    }

    /// Built for a rustc of another machine, which no rustc here loads (an
    /// x64 plugin left behind after moving to an Arm64 toolchain). Markers
    /// without a host line say nothing.
    pub(crate) fn foreign(&self) -> bool {
        self.version.lines().find_map(|l| l.strip_prefix("host: ")).is_some_and(|h| h.trim() != HOST_TARGET)
    }
}

/// Cargo resolves config from its invocation directory, regardless of --manifest-path.
/// Read simple target settings in-process. Cargo handles merged arrays, includes
/// and --config overrides, which can themselves be paths or TOML expressions.
fn effective_targets(args: &CargoArgs, tc: &Toolchain) -> Result<Vec<String>, String> {
    if !args.targets.is_empty() {
        return Ok(args.targets.clone());
    }
    let place = ConfigPlace::of(args)?;
    let query = || query_targets(tc, &args.config_args, &place);
    if !args.config_args.overrides.is_empty() {
        return query();
    }

    let env_target = std::env::var_os("CARGO_BUILD_TARGET");
    match read_targets(place.dirs(), env_target.as_deref())? {
        Some(targets) => Ok(targets),
        None => query(),
    }
}

/// The targets of a build ([`effective_targets`]); none when cargo builds
/// for the host, or when they could not be told.
pub(crate) fn build_targets(args: &CargoArgs, tc: &Toolchain) -> Vec<String> {
    effective_targets(args, tc).unwrap_or_else(|_| args.targets.clone())
}

/// Resolve the program before switching to the test package's directory.
fn resolve_runner(mut words: Vec<String>, root: &Path) -> Vec<String> {
    if let Some(program) = words.first_mut() {
        let path = Path::new(program.as_str());
        if path.is_relative() && (program.contains('/') || program.contains('\\')) {
            *program = root.join(path).to_string_lossy().into_owned();
        }
    }
    words
}

/// Evaluates what is inside a `cfg(...)` (`unix`, `target_os = "linux"`,
/// `all(...)`, `any(...)`, `not(...)`) against `rustc --print cfg` lines.
/// None: not an expression.
pub(crate) fn cfg_matches(expression: &str, cfgs: &[String]) -> Option<bool> {
    fn eval(text: &mut &str, cfgs: &[String]) -> Option<bool> {
        *text = text.trim_start();
        let end = text.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(text.len());
        let (name, rest) = text.split_at(end);
        if name.is_empty() {
            return None;
        }
        *text = rest.trim_start();
        if let Some(rest) = text.strip_prefix('(') {
            *text = rest;
            let mut values = Vec::new();
            loop {
                *text = text.trim_start();
                if let Some(rest) = text.strip_prefix(')') {
                    *text = rest;
                    break;
                }
                values.push(eval(text, cfgs)?);
                *text = text.trim_start();
                match text.strip_prefix(',') {
                    Some(rest) => *text = rest,
                    None if text.starts_with(')') => {}
                    None => return None,
                }
            }
            return match name {
                "all" => Some(values.iter().all(|v| *v)),
                "any" => Some(values.iter().any(|v| *v)),
                "not" if values.len() == 1 => Some(!values[0]),
                _ => None,
            };
        }
        if let Some(rest) = text.strip_prefix('=') {
            let (value, rest) = rest.trim_start().strip_prefix('"')?.split_once('"')?;
            *text = rest;
            return Some(cfgs.iter().any(|cfg| cfg.strip_prefix(name).and_then(|c| c.strip_prefix("=\"")).and_then(|c| c.strip_suffix('"')) == Some(value)));
        }
        Some(cfgs.iter().any(|cfg| cfg == name))
    }
    let mut text = expression;
    let value = eval(&mut text, cfgs)?;
    text.trim().is_empty().then_some(value)
}

/// The runner among cargo's `target` tables for `triple`: the one of
/// `[target.<triple>]`, or of a `[target.'cfg(...)']` that `cfgs` (asked
/// for only when needed) matches.
fn runner_in(doc: &toml_edit::Document<impl AsRef<str>>, cwd: &Path, triple: &str, cfgs: impl FnOnce() -> Vec<String>) -> Option<Vec<String>> {
    let tables = doc.get("target")?.as_table()?;
    let runner = |table: &toml_edit::Item| {
        let value = table.get("runner")?.as_value()?;
        let (words, program) = if let Some(line) = value.as_str() {
            (line.split_whitespace().map(str::to_owned).collect::<Vec<_>>(), value)
        } else {
            let array = value.as_array()?;
            (array.iter().map(|w| w.as_str().map(str::to_owned)).collect::<Option<_>>()?, array.get(0)?)
        };
        if words.is_empty() {
            return None;
        }
        // Cargo prints the defining file after the value (after each word for an array).
        // Inline --config uses the invocation directory.
        let line = doc.raw().get(program.span()?.end..)?.lines().next().unwrap_or("");
        let file = line.split_once('#').map(|(_, origin)| Path::new(origin.trim_start()));
        let root = file.filter(|p| p.is_absolute()).and_then(Path::parent).and_then(Path::parent).unwrap_or(cwd);
        Some(resolve_runner(words, root))
    };
    if let Some(words) = tables.get(triple).and_then(runner) {
        return Some(words);
    }
    let mut conditional = tables.iter().filter_map(|(key, table)| Some((key.strip_prefix("cfg(")?.strip_suffix(')')?, runner(table)?))).peekable();
    conditional.peek()?;
    let cfgs = cfgs();
    conditional.find(|(expression, _)| cfg_matches(expression, &cfgs) == Some(true)).map(|(_, words)| words)
}

/// What cargo runs the binaries of `triple` with, if anything: the
/// program and first arguments of `CARGO_TARGET_<TRIPLE>_RUNNER`, or of
/// `target.<triple>.runner` / `target.'cfg(...)'.runner` in cargo's
/// configuration (`--config` included: cargo itself is asked).
pub(crate) fn target_runner(args: &CargoArgs, tc: Option<&Toolchain>, triple: &str) -> Result<Option<Vec<String>>, String> {
    if triple.is_empty() {
        return Ok(None);
    }
    let variable = format!("CARGO_TARGET_{}_RUNNER", triple.to_uppercase().replace(['-', '.'], "_"));
    if let Ok(line) = std::env::var(&variable) {
        let words: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        if !words.is_empty() {
            return Ok(Some(resolve_runner(words, &ConfigPlace::of(args)?.cwd)));
        }
    }
    // Most builds have no runner: cargo is only asked when a file may name one.
    let plain = args.config_args.overrides.is_empty() && args.config_args.directory.is_none();
    if plain && !cargo_config_mentions(&["runner", "include"]) {
        return Ok(None);
    }
    let Some(tc) = tc else { return Err("no toolchain to ask".into()) };
    let place = ConfigPlace::of(args)?;
    let Some(text) = config_output(tc, &args.config_args, &place, "target", "--show-origin")? else { return Ok(None) };
    let doc = toml_edit::Document::parse(text).map_err(|e| format!("reading Cargo target configuration: {e}"))?;
    Ok(runner_in(&doc, &place.cwd, triple, || {
        let out = Command::new(&tc.rustc).args(["--print", "cfg", "--target", triple]).output().ok().filter(|o| o.status.success());
        out.map(|o| String::from_utf8_lossy(&o.stdout).lines().map(str::to_owned).collect()).unwrap_or_default()
    }))
}

/// The `CARGO_PKG_*` variables cargo sets when it runs a package's tests
/// and binaries, by manifest path, for the workspace containing `manifest`.
/// Fields a manifest leaves out are empty, as with cargo.
pub(crate) fn package_env(args: &CargoArgs, tc: &Toolchain, manifest: &Path) -> HashMap<PathBuf, Vec<(String, String)>> {
    let mut query = Command::new(&tc.cargo);
    if let Some(dir) = &args.config_args.directory {
        query.current_dir(dir);
    }
    for flag in &args.config_args.unstable {
        query.arg("-Z").arg(flag);
    }
    query.env("RUSTC", &tc.rustc).args(["metadata", "--format-version=1", "--no-deps", "--offline", "--manifest-path"]).arg(manifest);
    for value in &args.config_args.overrides {
        query.arg("--config").arg(value);
    }
    let Some(metadata) = query.output().ok().filter(|o| o.status.success()).and_then(|o| serde_json::from_slice::<serde_json::Value>(&o.stdout).ok()) else {
        return HashMap::new();
    };
    package_env_of(&metadata)
}

fn package_env_of(metadata: &serde_json::Value) -> HashMap<PathBuf, Vec<(String, String)>> {
    let text = |v: &serde_json::Value| v.as_str().unwrap_or("").to_string();
    metadata["packages"].as_array().into_iter().flatten().filter_map(|p| {
        let authors = p["authors"].as_array().into_iter().flatten().filter_map(|a| a.as_str()).collect::<Vec<_>>().join(":");
        let vars = vec![
            ("CARGO_PKG_AUTHORS".to_string(), authors),
            ("CARGO_PKG_DESCRIPTION".to_string(), text(&p["description"])),
            ("CARGO_PKG_HOMEPAGE".to_string(), text(&p["homepage"])),
            ("CARGO_PKG_REPOSITORY".to_string(), text(&p["repository"])),
            ("CARGO_PKG_LICENSE".to_string(), text(&p["license"])),
            ("CARGO_PKG_LICENSE_FILE".to_string(), text(&p["license_file"])),
            ("CARGO_PKG_RUST_VERSION".to_string(), text(&p["rust_version"])),
            ("CARGO_PKG_README".to_string(), text(&p["readme"])),
        ];
        Some((PathBuf::from(p["manifest_path"].as_str()?), vars))
    }).collect()
}

/// Cargo's `[env]`, which it also sets for the programs it runs (tests
/// included): `(name, value, force)`. Without `force`, a variable that is
/// already set keeps its value. A `relative` value is a path read from the
/// directory that holds the nearest `.cargo/config.toml`.
pub(crate) fn config_env(args: &CargoArgs, tc: Option<&Toolchain>) -> Result<Vec<(String, String, bool)>, String> {
    // Most builds have none: cargo is only asked when a file may set one.
    let plain = args.config_args.overrides.is_empty() && args.config_args.directory.is_none();
    if plain && !cargo_config_mentions(&["env", "include"]) {
        return Ok(Vec::new());
    }
    let Some(tc) = tc else { return Err("no toolchain to ask".into()) };
    let place = ConfigPlace::of(args)?;
    let Some(Json::Obj(vars)) = query_config(tc, &args.config_args, &place, "env")? else { return Ok(Vec::new()) };
    let root = place.start.as_deref().and_then(|start| start.ancestors().find(|dir| config_file(&dir.join(".cargo")).is_file()));
    Ok(env_entries(&vars, root))
}

/// The entries of an `[env]` table: `NAME = "value"` or `NAME = { value,
/// force, relative }`.
fn env_entries(vars: &[(String, Json)], root: Option<&Path>) -> Vec<(String, String, bool)> {
    vars.iter()
        .filter_map(|(name, entry)| {
            let (value, force, relative) = match entry {
                Json::Str(value) => (value.clone(), false, false),
                Json::Obj(fields) => {
                    let field = |key: &str| fields.iter().find(|(k, _)| k == key).map(|(_, v)| v);
                    let Some(Json::Str(value)) = field("value") else { return None };
                    (value.clone(), matches!(field("force"), Some(Json::Bool(true))), matches!(field("relative"), Some(Json::Bool(true))))
                }
                _ => return None,
            };
            let value = match root {
                Some(root) if relative => root.join(&value).to_string_lossy().into_owned(),
                _ => value,
            };
            Some((name.clone(), value, force))
        })
        .collect()
}

/// `None` leaves resolution to Cargo. A list may have more entries in a
/// lower-priority config, so finish walking the hierarchy before using it.
fn read_targets(dirs: impl Iterator<Item = PathBuf>, env_target: Option<&OsStr>) -> Result<Option<Vec<String>>, String> {
    let mut array_targets = None;
    for dir in dirs {
        let path = config_file(&dir);
        let data = match fs::read_to_string(&path) {
            Ok(data) => data,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) if array_targets.is_some() => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let doc = match toml_edit::Document::parse(data) {
            Ok(doc) => doc,
            Err(_) if array_targets.is_some() => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let target = doc.get("build").and_then(|b| b.get("target"));
        if array_targets.is_none() && let Some(target) = target.and_then(|t| t.as_str()) {
            return Ok(Some(vec![env_target.and_then(OsStr::to_str).unwrap_or(target).to_owned()]));
        }
        if doc.contains_key("include") {
            return Ok(None);
        }
        if let Some(target) = target {
            if array_targets.is_some() || env_target.is_some() {
                return Ok(None);
            }
            let Some(array) = target.as_array() else { return Ok(None) };
            let Some(values) = array.iter().map(|v| v.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>() else { return Ok(None) };
            array_targets = Some(values);
        }
    }
    let targets = array_targets.unwrap_or_else(|| env_target.and_then(OsStr::to_str).into_iter().map(str::to_owned).collect());
    Ok(Some(targets))
}

/// The value cargo itself gives `key`.
fn query_config(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace, key: &str) -> Result<Option<Json>, String> {
    config_output(tc, opts, place, key, "--format=json-value")?.map(|text| Json::parse(&text).ok_or_else(|| format!("expected JSON for Cargo {key}"))).transpose()
}

fn config_output(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace, key: &str, format: &str) -> Result<Option<String>, String> {
    let ConfigPlace { cwd, cargo_home, start } = place;
    let start = start.as_deref();
    let mut query = Command::new(&tc.cargo);
    query.current_dir(start.unwrap_or(Path::new("/"))).env("CARGO_HOME", cargo_home);
    if !tc.nightly() || crate::wrapper::rustc_bootstrap_disabled() {
        query.env("RUSTC_BOOTSTRAP", "1");
    }
    for flag in &opts.unstable {
        query.arg("-Z").arg(flag);
    }
    for value in &opts.overrides {
        // Cargo resolves --config paths relative to the invocation directory,
        // even when an install discovers config from a different directory.
        query.arg("--config");
        let path = cwd.join(value);
        if start != Some(cwd) && path.is_file() {
            query.arg(path);
        } else {
            query.arg(value);
        }
    }
    let output = query.args(["-Zunstable-options", "config", "get", key, format, "--color=never"])
        .output().map_err(|e| format!("querying Cargo {key}: {e}"))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        if err.lines().any(|l| l == format!("error: config value `{key}` is not set")) {
            return Ok(None);
        }
        return Err(format!("querying Cargo {key}: {}", err.trim()));
    }
    Ok(Some(String::from_utf8_lossy(&output.stdout).into_owned()))
}

fn query_targets(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace) -> Result<Vec<String>, String> {
    match query_config(tc, opts, place, "build.target")? {
        None => Ok(Vec::new()),
        Some(Json::Str(target)) => Ok(vec![target]),
        Some(Json::Arr(targets)) => targets.into_iter().map(|t| match t {
            Json::Str(target) => Ok(target),
            _ => Err("expected a string in Cargo build.target".into()),
        }).collect(),
        _ => Err("expected a string or array in Cargo build.target".into()),
    }
}

/// Why a build is LLVM's.
#[derive(Debug, PartialEq, Eq)]
enum Llvm {
    /// Nothing to generate.
    NoCode,
    /// The user asked for it, or the target is not one of Forge's.
    Expected(String),
    /// The plugin is missing or not this rustc's: `forge doctor`.
    Broken(String),
}

impl From<String> for Llvm {
    fn from(why: String) -> Llvm {
        Llvm::Expected(why)
    }
}

/// Why a rustc whose host is `host` cannot load the plugin this `forge`
/// goes with: the plugin is built for the machine `forge` runs on.
pub(crate) fn host_mismatch(host: &str) -> Option<String> {
    if !crate::wrapper::host_supported(HOST_TARGET) {
        return Some(format!("the Forge plugin does not run on {HOST_TARGET} hosts"));
    }
    (host != HOST_TARGET).then(|| format!("the Forge plugin requires a {HOST_TARGET} host (host is {host})"))
}

/// The backend and effective target list for this build, or why LLVM is used.
fn choose_backend(args: &CargoArgs, kind: Kind, tc: &Toolchain) -> Result<(PathBuf, Vec<String>), Llvm> {
    if args.llvm {
        return Err(Llvm::Expected("--llvm".into()));
    }
    match kind {
        Kind::Codegen | Kind::Tests => {}
        _ => return Err(Llvm::NoCode),
    }
    if crate::wrapper::rustc_bootstrap_disabled() {
        return Err(Llvm::Expected("RUSTC_BOOTSTRAP=-1 disables -Zcodegen-backend".into()));
    }
    let toolchain = |why: String| if tc.source.chosen() { Llvm::Expected(why) } else { Llvm::Broken(why) };
    if let Some(why) = host_mismatch(tc.host()) {
        return Err(toolchain(why));
    }
    let mut targets = effective_targets(args, tc)?;
    for t in &mut targets {
        if t == "host-tuple" {
            *t = tc.host().to_owned();
        }
    }
    if let Some(t) = targets.iter().map(String::as_str).chain(targets.is_empty().then_some(tc.host()))
        .find(|t| crate::wrapper::is_experimental_windows(t))
        && !crate::wrapper::supported_target(t)
    {
        return Err(Llvm::Expected(crate::wrapper::WINDOWS_OPT_IN.into()));
    }
    if let Some(t) = targets.iter().find(|t| !crate::wrapper::supported_target(t)) {
        return Err(Llvm::Expected(format!("the Forge backend only targets {} (not {t})", FORGE_TARGETS.join(", "))));
    }
    let plugin = find_plugin_for(tc).ok_or_else(|| Llvm::Broken("the Forge plugin is missing".into()))?;
    // rustc runs the plugin's code: one that another user could have
    // replaced is not loaded unless the user says so. rustc gets the path
    // that was checked, with no link left in it that could be swapped.
    let checked = match trusted_plugin(&plugin) {
        Ok(checked) => checked,
        Err(why) => {
            if !allow_untrusted_plugin() {
                return Err(Llvm::Broken(format!("{why}: not loading it (set FORGE_ALLOW_UNTRUSTED_BACKEND=1 to load it anyway)")));
            }
            eprintln!("forge: warning: {why}; loading it because FORGE_ALLOW_UNTRUSTED_BACKEND is set");
            plugin.clone()
        }
    };
    // The plugin links against rustc's internals: it only loads into the
    // exact rustc it was built for.
    if let Some(why) = plugin_mismatch(&plugin, tc) {
        return Err(Llvm::Broken(why));
    }
    Ok((checked, targets))
}

/// `FORGE_BUILD_STD=1`: the cargo arguments that also build the standard
/// library (`-Zbuild-std`) with the profile of the build, so that Forge
/// compiles it too. The store shares it like any dependency: one build per
/// toolchain, target and set of flags, whatever the project.
///
/// Opt-in: measured on synbench and realworld, a Forge-built std makes the
/// binary larger and slower than the toolchain's LLVM-built one today.
fn build_std_args(parsed: &CargoArgs, tc: &Toolchain, targets: &[String]) -> Result<Vec<String>, String> {
    if !tc.nightly() {
        return Err("requires a nightly toolchain".into());
    }
    if !matches!(parsed.subcommand.as_deref(), Some("build" | "b" | "run" | "r")) {
        return Err("only for `build` and `run`".into());
    }
    if parsed.cargo.iter().any(|a| a.starts_with("-Zbuild-std") || a == "build-std") {
        return Ok(parsed.cargo.clone());
    }
    let sysroot = tc.rustc.parent().and_then(Path::parent).unwrap_or(Path::new(""));
    if !sysroot.join("lib/rustlib/src/rust/library/std/Cargo.toml").exists() {
        return Err("the toolchain has no `rust-src` component (`rustup component add rust-src`)".into());
    }
    // WebAssembly only aborts: `panic_unwind` does not build there, and
    // cargo builds what the program needs from `std,panic_abort`. One
    // `-Zbuild-std` list serves every target of the build, so wasm32 next
    // to a native target (which needs `panic_unwind`) has none that fits.
    let all = || targets.iter().map(String::as_str).chain(targets.is_empty().then_some(tc.host()));
    let wasm = all().filter(|t| t.starts_with("wasm32")).count();
    if wasm != 0 && wasm != all().count() {
        return Err("wasm32 and native targets in one build (build them separately)".into());
    }
    let crates = if wasm != 0 { "std,panic_abort" } else { "std,panic_unwind,panic_abort" };
    let mut extra = vec![format!("-Zbuild-std={crates}")];
    if targets.is_empty() {
        // `-Zbuild-std` needs an explicit target: the binary goes to
        // `target/<triple>/<profile>` instead of `target/<profile>`.
        extra.push(format!("--target={}", tc.host()));
    }
    // After the subcommand, before the program's own arguments.
    let mut args = parsed.cargo.clone();
    let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
    args.splice(end..end, extra);
    Ok(args)
}

/// The line that says a whole build is LLVM's because the installation is
/// broken.
fn broken_warning(why: &str) -> String {
    format!("forge: warning: {why}: compiling everything with LLVM (`forge doctor` says what is wrong, `forge setup` installs the plugin again)")
}

/// `__FORGE_THREADS` (or `__FORGE_LLVM_THREADS`) for this build: none,
/// rustc's default. `threads` is the mode's number, or `FORGE_THREADS`'s when
/// that is set (`asked`). A build LLVM got by accident does not pay for the
/// parallel frontend too.
fn frontend_threads(threads: usize, asked: bool, broken: bool) -> Option<usize> {
    if broken && !asked { Some(1) } else { (threads > 1).then_some(threads) }
}

/// The line that says a crate is compiled with LLVM because the Forge
/// backend failed on it: now (`earlier` false) or in a build before this
/// one. A panic of the plugin is named as such, with its message.
fn fallback_warning(krate: &str, reason: &str, earlier: bool) -> String {
    // A proc-macro compiled by Forge (`--host-macros`) that rustc could
    // not load or run: it goes back to LLVM with its host libraries.
    if let Some(what) = reason.strip_prefix(crate::wrapper::HOST_REASON) {
        let what = format!("the proc-macro `{krate}`, compiled by the Forge backend, {what}");
        return if earlier {
            format!("forge: warning: {what} in an earlier build: `{krate}` and the host libraries it links are compiled with LLVM")
        } else {
            format!("forge: warning: {what}: using LLVM for it and for the host libraries it links, and continuing the build")
        };
    }
    let what = backend_failure(krate, reason);
    if earlier {
        format!("forge: warning: {what} in an earlier build: `{krate}` is compiled with LLVM")
    } else {
        format!("forge: warning: {what}: using LLVM for that crate and continuing the build")
    }
}

/// A profile with `lto = "off"` passes `-C lto=off` to rustc, which then
/// does not hand an optimized crate's codegen units back to be linked into
/// one module: Forge optimizes each codegen unit alone (no inlining across
/// them, duplicated `#[inline]` bodies), and the executable gets no
/// whole-program mode either. `lto = false` keeps the per-crate merge.
/// Nothing is said when `FORGE_LTO` is set: the user chose.
fn lto_off_warning(profile: &str, lto: Option<&str>, user_set_lto: bool) -> Option<String> {
    (lto == Some("off") && !user_set_lto).then(|| {
        format!(
            "forge: warning: profile `{profile}` sets lto = \"off\": rustc then skips Forge's per-crate merge of codegen units and whole-program mode, \
             which makes binaries larger; use `lto = false` to keep the per-crate merge, or remove the key for whole-program mode too \
             (set FORGE_LTO=0 to keep \"off\" and silence this)"
        )
    })
}

fn exdev_note(text: &str) -> Option<String> {
    let store = text
        .lines()
        .find_map(|line| line.strip_prefix("exdev\t"))
        .filter(|s| !s.is_empty())?;
    Some(format!(
        "forge: note: store ({store}) and target are on different filesystems; reflinks disabled — move store with 'forge store config set --project <path>'"
    ))
}

fn s3_note(text: &str) -> Option<String> {
    let mut first_reason: Option<&str> = None;
    let mut count = 0u64;
    for line in text.lines() {
        let mut fields = line.split('\t');
        let (Some("s3-err"), Some(_), Some(_), Some(_), Some(detail), None) =
            (fields.next(), fields.next(), fields.next(), fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if first_reason.is_none() && !detail.is_empty() {
            first_reason = Some(detail);
        }
        count += 1;
    }
    let reason = first_reason?;
    if count > 1 {
        let extra = count - 1;
        Some(format!(
            "forge: warning: remote S3 cache error ({reason}; +{extra} more); fell back to local compilation"
        ))
    } else {
        Some(format!(
            "forge: warning: remote S3 cache error ({reason}); fell back to local compilation"
        ))
    }
}

/// What the Forge backend did on `krate`: it panicked, or does not support
/// something in it yet.
fn backend_failure(krate: &str, reason: &str) -> String {
    match reason.strip_prefix(crate::wrapper::PANIC_REASON) {
        Some(p) => format!("the Forge backend panicked on `{krate}` ({p})"),
        None => format!("the Forge backend cannot compile `{krate}` yet ({reason})"),
    }
}

/// `--no-llvm-fallback` (or `FORGE_NO_LLVM_FALLBACK=1`): the build fails
/// rather than compile target code with LLVM.
fn no_llvm_fallback(parsed: &CargoArgs) -> bool {
    parsed.no_llvm_fallback || std::env::var("FORGE_NO_LLVM_FALLBACK").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The error of a `--no-llvm-fallback` build that would have compiled
/// target code with LLVM: `why` says which.
fn refused_error(why: &str) -> String {
    format!("forge: error: {why}, and --no-llvm-fallback forbids that (drop the option to allow LLVM)")
}

/// Ends a `--no-llvm-fallback` build that would give target code to LLVM,
/// before cargo runs and before anything in the target directory changes.
fn refuse(errors: Vec<String>, link_tools: LinkTools, rustc_version: String) -> CargoRun {
    // Even with --quiet.
    for error in &errors {
        eprintln!("{error}");
    }
    link_tools.remove();
    CargoRun { code: 101, stdout: String::new(), rustc_version }
}

/// Does this command run doc tests? As cargo decides: `test`, without
/// `--no-run`, and either `--doc` or no selection of other targets.
fn runs_doctests(parsed: &CargoArgs) -> bool {
    if !matches!(parsed.subcommand.as_deref(), Some("test" | "t")) {
        return false;
    }
    let (mut no_run, mut doc, mut selected) = (false, false, false);
    for arg in parsed.cargo.iter().skip(parsed.subcommand_at + 1).take_while(|a| *a != "--") {
        match arg.split_once('=').map_or(arg.as_str(), |(flag, _)| flag) {
            "--no-run" => no_run = true,
            "--doc" => doc = true,
            "--lib" | "--bins" | "--bin" | "--tests" | "--test" | "--examples" | "--example" | "--benches" | "--bench" | "--all-targets" => selected = true,
            _ => {}
        }
    }
    !no_run && (doc || !selected)
}

/// The error of a `--no-llvm-fallback` build for a whole build LLVM would
/// get; `None` when there is no code to generate.
fn whole_build_refusal(llvm: &Llvm) -> Option<String> {
    match llvm {
        Llvm::NoCode => None,
        Llvm::Expected(why) if why == "--llvm" => Some("forge: error: --llvm and --no-llvm-fallback contradict each other".into()),
        Llvm::Expected(why) | Llvm::Broken(why) => Some(refused_error(&format!("this build would compile everything with LLVM ({why})"))),
    }
}

/// `--explain-misses` (or `FORGE_EXPLAIN_MISSES=1`): record key inputs and
/// explain the misses of this build.
fn explain_misses(parsed: &CargoArgs) -> bool {
    parsed.explain_misses || std::env::var_os("FORGE_EXPLAIN_MISSES").is_some_and(|v| !v.is_empty() && v != "0")
}

fn summarize(text: &str) -> Option<String> {
    let (mut hits, mut hit_bytes, mut hit_ms, mut misses, mut stored) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut cloned, mut hardlinked, mut copied) = (false, false, false);
    let (mut native_hits, mut native_misses) = (0u64, 0u64);
    let (mut s3_hits, mut s3_puts) = (0u64, 0u64);
    for line in text.lines() {
        let mut fields = line.split('\t');
        let (Some(kind), Some(_), Some(bytes), Some(ms), Some(detail), None) =
            (fields.next(), fields.next(), fields.next(), fields.next(), fields.next(), fields.next())
        else { continue };
        match kind {
            "hit" => {
                hits += 1;
                hit_bytes += bytes.parse::<u64>().unwrap_or(0);
                hit_ms += ms.parse::<u64>().unwrap_or(0);
                match detail {
                    "clone" => cloned = true,
                    "hardlink" => hardlinked = true,
                    _ => copied = true,
                }
            }
            "miss" => {
                misses += 1;
                stored += detail.starts_with("stored") as u64;
            }
            "cc-hit" => native_hits += 1,
            "cc-miss" => native_misses += 1,
            "s3-hit" => s3_hits += 1,
            "s3-put" => s3_puts += 1,
            _ => {}
        }
    }
    if hits + misses == 0 {
        return None;
    }
    let how = match (cloned, hardlinked, copied) {
        (_, true, false) => "hardlinked, no extra disk",
        (_, true, true) => "hardlinked & copied",
        (_, false, true) => "copied",
        (_, false, false) => "cloned, no extra disk",
    };
    let mut s = format!("forge: {hits} unit{} from the store", if hits == 1 { "" } else { "s" });
    if hits > 0 {
        s += &format!(" ({} {how}; {:.1} s of rustc skipped)", human(hit_bytes), hit_ms as f64 / 1000.0);
    }
    s += &format!(", {misses} compiled ({stored} added to the store)");
    if s3_hits + s3_puts > 0 {
        s += &format!("; remote S3: {s3_hits} hit{}, {s3_puts} uploaded", if s3_hits == 1 { "" } else { "s" });
    }
    if native_hits + native_misses > 0 {
        s += &format!("; C/C++: {native_hits} objects reused, {native_misses} compiled");
    }
    Some(s)
}

/// Whether the build compiled a unit or a C/C++ object, and so may have
/// added to the stores.
fn compiled_anything(log: &str) -> bool {
    log.lines().any(|line| line.starts_with("miss\t") || line.starts_with("cc-miss\t"))
}

/// The stores `forge store gc --auto` collects: the build's, and (on Unix)
/// the C/C++ object cache.
fn auto_gc_roots(store_root: &Path) -> Vec<PathBuf> {
    vec![
        store_root.to_path_buf(),
        #[cfg(unix)]
        crate::native_objects::default_root(),
    ]
}

/// Whether a build starts `forge store gc --auto`: when one of the stores it
/// collects (`auto_gc_roots`) is due.
fn auto_gc_due(roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| Store::new(root).auto_gc_due())
}

/// With `store.max_size` set, starts `forge store gc --auto` on the store
/// the build used, and returns without waiting for it. Not while each store
/// it collects is within [`store::AUTO_GC_INTERVAL`] of its last one:
/// back-to-back builds start no process.
fn collect_after_build(store_root: &Path) {
    let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&store::forge_home()) else { return };
    if cfg.max_size.is_none() || !auto_gc_due(&auto_gc_roots(store_root)) {
        return;
    }
    let Ok(exe) = std::env::current_exe() else { return };
    let mut cmd = Command::new(exe);
    cmd.args(["store", "gc", "--auto"])
        .env("FORGE_STORE", store_root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // Out of the terminal's process group: a Ctrl-C meant for the next
    // command does not stop a collection halfway.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    #[cfg(windows)]
    {
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::os::windows::process::CommandExt::creation_flags(&mut cmd, CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
    if let Ok(mut child) = cmd.spawn() {
        // Reaped here when this process outlives it; adopted by init otherwise.
        std::thread::spawn(move || child.wait());
    }
}

/// Runs cargo for `args` (everything after `forge`). Returns the exit code.
pub fn cargo(args: &[String]) -> i32 {
    cargo_with(args, None)
}

/// [`cargo`], with `FORGE_TIMINGS_LOG` set to `timings_log` in the
/// environment of cargo (and so of every process it starts).
pub fn cargo_with(args: &[String], timings_log: Option<&Path>) -> i32 {
    let mut parsed = parse_cargo_args(args);
    parsed.timings_log = timings_log.map(Path::to_path_buf);
    let kind = parsed.subcommand.as_deref().map_or(Kind::Plain, kind_of);
    if kind == Kind::Plain {
        // Nothing to accelerate: this is exactly `cargo <args>`.
        // (With every argument as given: `--llvm` may mean something to a
        // third-party subcommand.)
        let cargo_bin = pass_through_cargo();
        if !parsed.quiet && non_proxy_cargo(&cargo_bin) {
            let dir = invocation_dir(&parsed);
            if let Ok(tc) = find_toolchain_in(parsed.toolchain.as_deref(), &dir)
                && let Some(notice) = cargo_notice(tc.cargo(), &cargo_bin)
            {
                eprintln!("forge: {notice}");
            }
        }
        let mut cmd = Command::new(cargo_bin);
        if offline_mode() && std::env::var_os("CARGO_NET_OFFLINE").is_none() {
            cmd.env("CARGO_NET_OFFLINE", "true");
        }
        if let Some(log) = timings_log {
            cmd.env(crate::timings::ENV, log);
        }
        return finish(cmd.args(args).status());
    }
    if parsed.subcommand.as_deref() == Some("install") {
        // `install --path`: the project's release build, and a copy.
        if let Some(code) = crate::install::run(&parsed) {
            return code;
        }
    }
    run_cargo(&parsed, kind, false).code
}

/// What a cargo run left behind.
pub struct CargoRun {
    pub code: i32,
    /// cargo's standard output, when it was captured.
    pub stdout: String,
    /// `rustc -vV` of the toolchain that compiled.
    pub rustc_version: String,
}

fn rustc_version_at_least(version: &str, min_major: u32, min_minor: u32) -> bool {
    let Some(release) = version.lines().find_map(|l| l.strip_prefix("release: ")) else {
        return false;
    };
    let mut parts = release.split(['.', '-']);
    let Some(major) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    let Some(minor) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    (major, minor) >= (min_major, min_minor)
}

/// Value of `__FORGE_NO_LLD` forwarded to the wrapper on native Linux GNU hosts.
/// Returns `None` on non-Linux-GNU hosts so `FORGE_NO_LLD=1` never alters Cargo's
/// `compilation_config` digest where it has no effect.
fn linux_gnu_no_lld_env(host: &str, rustc_version: &str, no_lld: bool) -> Option<&'static str> {
    if !no_lld || !host.ends_with("-unknown-linux-gnu") {
        return None;
    }
    // Rust 1.90 enabled `rust-lld` by default and stabilized `-Clinker-features=-lld`
    // on `x86_64-unknown-linux-gnu`; the flag remains unstable on other Linux GNU
    // targets (such as `aarch64-unknown-linux-gnu`) and on Rust < 1.90.
    if host == "x86_64-unknown-linux-gnu" && rustc_version_at_least(rustc_version, 1, 90) {
        Some("disable-rustc")
    } else {
        Some("1")
    }
}

/// Settings added by the wrapper are invisible to Cargo's command-line
/// fingerprint. The wrapper records this digest as an environment dependency
/// in every successful compilation's dep-info, including store hits.
fn compilation_config<'a>(
    inherited: impl Iterator<Item = (OsString, OsString)>,
    overrides: impl Iterator<Item = (&'a OsStr, Option<&'a OsStr>)>,
) -> String {
    // Not `__FORGE_THREADS`: what rustc compiles with another number of
    // front-end threads is as good (the option is UNTRACKED there), and the
    // power mode sets it. A laptop that is unplugged does not build
    // everything again.
    const SETTINGS: &[&str] = &["__FORGE_BACKEND_ID", "__FORGE_UNWIND", "__FORGE_CROSS"];
    // Only hashed when the option is on: the id of a build without it is
    // what it always was.
    // `__FORGE_NO_LLVM_FALLBACK`: cargo must compile again what an earlier
    // build may have given to LLVM.
    const OPTIONS: &[&str] = &["__FORGE_HOST_MACROS", "__FORGE_RELOCATE", "__FORGE_EAGER_CRATES", "__FORGE_NO_LLD", "__FORGE_NO_LLVM_FALLBACK"];
    let codegen = |name: &str| {
        (name.starts_with("FORGE_") || name.ends_with("_DEPLOYMENT_TARGET")) && crate::wrapper::tracks_env(name)
    };
    let keep = |name: &str| SETTINGS.contains(&name) || OPTIONS.contains(&name) || codegen(name);
    let mut vars: BTreeMap<String, OsString> = inherited.filter_map(|(name, value)| {
        let name = name.into_string().ok().filter(|name| keep(name))?;
        Some((name, value))
    }).collect();
    for (name, value) in overrides {
        let Some(name) = name.to_str().filter(|name| keep(name)) else { continue };
        if let Some(value) = value {
            vars.insert(name.to_owned(), value.to_owned());
        } else {
            vars.remove(name);
        }
    }
    let mut h = Hasher::derive_key("forge store v2 cargo config");
    for &name in SETTINGS {
        h.field(name);
        h.field(vars.get(name).and_then(|v| v.to_str()).unwrap_or_default());
    }
    for &name in OPTIONS {
        if let Some(value) = vars.get(name).and_then(|v| v.to_str()) {
            h.field(name);
            h.field(value);
        }
    }
    for (name, value) in vars {
        if codegen(&name) && let Some(value) = value.to_str() {
            h.field(name);
            h.field(value);
        }
    }
    h.hex()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RlibRoots {
    Library,
    Examples,
    LibraryAndExamples,
}

/// Fast check of whether a single package manifest unambiguously publishes an
/// rlib/lib target without invoking `cargo metadata`.
fn manifest_package_publishes_rlib(pkg_dir: &Path, doc: &toml_edit::Document<String>) -> Option<bool> {
    let pkg = doc.get("package")?.as_table()?;
    if let Some(lib) = doc.get("lib") {
        let lib = lib.as_table()?;
        if lib.get("required-features").is_some() {
            return None;
        }
        if lib.get("proc-macro").and_then(|v| v.as_bool()) == Some(true) {
            return Some(false);
        }
        let crate_types = lib.get("crate-type").or_else(|| lib.get("crate_type"));
        return match crate_types {
            None => Some(true),
            Some(item) => {
                let arr = item.as_array()?;
                let mut publishes = false;
                for v in arr {
                    let s = v.as_str()?;
                    if s == "lib" || s == "rlib" {
                        publishes = true;
                    }
                }
                Some(publishes)
            }
        };
    }
    let autolib = pkg.get("autolib").and_then(|v| v.as_bool()) != Some(false);
    Some(autolib && pkg_dir.join("src/lib.rs").is_file())
}

fn manifest_has_path_dep_outside(pkg_dir: &Path, doc: &toml_edit::Document<String>, known: &HashSet<PathBuf>) -> bool {
    let has_outside = |table: &toml_edit::Table| -> bool {
        table.iter().any(|(_, item)| {
            let Some(path) = item.get("path").and_then(|v| v.as_str()) else { return false };
            let dep_dir = pkg_dir.join(path);
            if known.contains(&dep_dir) {
                return false;
            }
            dep_dir.canonicalize().ok().is_none_or(|c| !known.contains(&c))
        })
    };
    for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(t) = doc.get(key).and_then(|v| v.as_table()) && has_outside(t) {
            return true;
        }
    }
    if let Some(ws_deps) = doc.get("workspace").and_then(|w| w.get("dependencies")).and_then(|v| v.as_table())
        && has_outside(ws_deps)
    {
        return true;
    }
    if let Some(targets) = doc.get("target").and_then(|v| v.as_table()) {
        for (_, target) in targets.iter() {
            let Some(target) = target.as_table() else { continue };
            for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
                if let Some(t) = target.get(key).and_then(|v| v.as_table()) && has_outside(t) {
                    return true;
                }
            }
        }
    }
    false
}

/// Fast local check for common `[lib]`, `-p <pkg>`, and `--workspace` /
/// virtual-workspace manifests to avoid spawning `cargo metadata --no-deps --offline`.
/// Returns `None` whenever the manifest uses features, excludes, implicit
/// path-dependency members, or globs that Cargo itself should resolve.
fn fast_workspace_rlib_selection(dir: &Path, workspace: bool, packages: &[&str]) -> Option<bool> {
    if packages.iter().any(|p| p.contains(['*', '?', '[', '@', ':', '/', '#'])) {
        return None;
    }
    let doc = read_manifest(dir)?;
    let ws = doc.get("workspace").and_then(|w| w.as_table());
    if let Some(exclude) = ws.and_then(|w| w.get("exclude"))
        && !exclude.as_array()?.is_empty()
    {
        return None;
    }
    let wanted: HashSet<&str> = packages.iter().copied().collect();
    if wanted.is_empty() {
        if !workspace && doc.get("package").is_some() && ws.is_none_or(|w| w.get("default-members").is_none()) {
            return manifest_package_publishes_rlib(dir, &doc);
        }
    } else if ws.is_none() {
        if wanted.len() == 1
            && let Some(name) = doc.get("package").and_then(|p| p.get("name")).and_then(|n| n.as_str())
            && wanted.contains(name)
        {
            return manifest_package_publishes_rlib(dir, &doc);
        }
        return None;
    }
    let ws = ws?;
    if wanted.is_empty() && !workspace && (doc.get("package").is_some() || ws.get("default-members").is_some()) {
        return None;
    }
    let members = ws.get("members")?.as_array()?;
    let mut member_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    let mut push_dir = |p: PathBuf| {
        if let Ok(canon) = p.canonicalize() {
            if seen_dirs.insert(canon) {
                seen_dirs.insert(p.clone());
                member_dirs.push(p);
            }
        } else if seen_dirs.insert(p.clone()) {
            member_dirs.push(p);
        }
    };
    if doc.get("package").is_some() {
        push_dir(dir.to_path_buf());
    }
    let mut complete = true;
    for item in members {
        let pat = item.as_str()?.trim_end_matches('/');
        if pat.is_empty() || pat == "." {
            push_dir(dir.to_path_buf());
        } else if !pat.contains(['*', '?', '[']) {
            let mdir = dir.join(pat);
            if !mdir.join("Cargo.toml").is_file() {
                return None;
            }
            push_dir(mdir);
        } else if let Some(prefix) = pat.strip_suffix("/*")
            && !prefix.contains(['*', '?', '['])
        {
            let Ok(entries) = fs::read_dir(dir.join(prefix)) else {
                return None;
            };
            for entry in entries {
                let Ok(entry) = entry else { return None };
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                if entry.file_name().to_str().is_none() {
                    complete = false;
                    continue;
                }
                if path.join("Cargo.toml").is_file() {
                    push_dir(path);
                }
            }
        } else {
            complete = false;
        }
    }
    let mut matched: HashSet<String> = HashSet::new();
    let mut publishes = false;
    let mut inspected: Vec<(PathBuf, toml_edit::Document<String>)> = Vec::new();
    let mut any_unknown = false;
    for mdir in member_dirs {
        let Some(mdoc) = read_manifest(&mdir) else {
            complete = false;
            continue;
        };
        if mdir != dir && mdoc.contains_key("workspace") {
            complete = false;
            continue;
        }
        let Some(name) = mdoc.get("package").and_then(|p| p.get("name")).and_then(|n| n.as_str()) else {
            complete = false;
            continue;
        };
        if !wanted.is_empty() {
            if !wanted.contains(name) {
                continue;
            }
            matched.insert(name.to_owned());
            match manifest_package_publishes_rlib(&mdir, &mdoc) {
                Some(true) => publishes = true,
                Some(false) => {}
                None => return None,
            }
            if matched.len() == wanted.len() {
                return Some(publishes);
            }
        } else {
            match manifest_package_publishes_rlib(&mdir, &mdoc) {
                Some(true) => return Some(true),
                Some(false) => inspected.push((mdir, mdoc)),
                None => any_unknown = true,
            }
        }
    }
    if !wanted.is_empty() {
        return (matched.len() == wanted.len()).then_some(publishes);
    }
    if !complete || any_unknown {
        return None;
    }
    if manifest_has_path_dep_outside(dir, &doc, &seen_dirs)
        || inspected.iter().any(|(mdir, mdoc)| manifest_has_path_dep_outside(mdir, mdoc, &seen_dirs))
    {
        return None;
    }
    Some(false)
}

/// Cargo's local metadata already contains the selected workspace's packages,
/// default members and target kinds. Asking for --no-deps leaves registry
/// access, lockfile resolution and downloads to the actual build.
fn workspace_rlib_selection(tc: &Toolchain, dir: &Path, overrides: &[String], workspace: bool, packages: &[&str], roots: RlibRoots) -> Option<bool> {
    if workspace && !packages.is_empty() {
        return None;
    }
    if overrides.is_empty() && roots == RlibRoots::Library
        && let Some(publishes) = fast_workspace_rlib_selection(dir, workspace, packages)
    {
        return Some(publishes);
    }
    let metadata = workspace_metadata(tc, &dir.join("Cargo.toml"), overrides).ok()?;
    metadata_publishes_rlib(&metadata, workspace, packages, roots)
}

pub(crate) fn workspace_metadata(tc: &Toolchain, manifest: &Path, overrides: &[String]) -> Result<serde_json::Value, String> {
    let mut query = Command::new(&tc.cargo);
    for value in overrides {
        query.arg("--config").arg(value);
    }
    let output = query.env("RUSTC", &tc.rustc)
        .args(["metadata", "--format-version=1", "--no-deps", "--offline", "--manifest-path"])
        .arg(manifest).output().map_err(|e| format!("cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!("cargo metadata: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    serde_json::from_slice(&output.stdout).map_err(|e| format!("cargo metadata: {e}"))
}

fn metadata_publishes_rlib(metadata: &serde_json::Value, workspace: bool, packages: &[&str], roots: RlibRoots) -> Option<bool> {
    let defaults = metadata["workspace_default_members"].as_array()?;
    let defaults: HashSet<_> = if !workspace && packages.is_empty() {
        defaults.iter().filter_map(|id| id.as_str()).collect()
    } else {
        HashSet::new()
    };
    let packages: HashSet<_> = packages.iter().copied().collect();
    let mut matched = HashSet::new();
    let mut publishes = false;
    for package in metadata["packages"].as_array()? {
        let name = package["name"].as_str()?;
        if !packages.is_empty() {
            if !packages.contains(&name) {
                continue;
            }
            matched.insert(name);
        } else if !workspace && !package["id"].as_str().is_some_and(|id| defaults.contains(id)) {
            continue;
        }
        for target in package["targets"].as_array()? {
            let kinds = target["kind"].as_array()?;
            if roots != RlibRoots::Library && kinds.iter().any(|k| k == "example")
                && target["crate_types"].as_array()?.iter().any(|ty| ty == "lib" || ty == "rlib")
            {
                // Cargo resolves example names, globs and required features.
                return None;
            }
            if roots != RlibRoots::Examples && kinds.iter().any(|k| k == "lib" || k == "rlib") {
                if target.get("required-features").is_some_and(|f| f.as_array().is_none_or(|a| !a.is_empty())) {
                    return None;
                }
                publishes = true;
            }
        }
    }
    // Globs, package IDs and non-workspace packages need Cargo's full selector.
    (packages.len() == matched.len()).then_some(publishes)
}

/// Decide simple root selections from the local manifest. A unit-graph
/// query would resolve the registry and download packages before the actual
/// build, even when its only question is whether src/lib.rs is a root.
fn local_rlib_selection(args: &[String], dir: &Path, manifest: Option<&toml_edit::Document<String>>, workspace_selection: impl FnOnce(bool, &[&str], RlibRoots) -> Option<bool>) -> Option<bool> {
    let mut args = args.iter().map(String::as_str);
    let mut executable_roots = false;
    let mut examples = false;
    let mut configured = false;
    let mut lib = false;
    let mut packages = Vec::new();
    let mut workspace = false;
    while let Some(arg) = args.next() {
        let (flag, inline) = arg.split_once('=').map_or((arg, None), |(k, v)| (k, Some(v)));
        let mut value = || inline.or_else(|| args.next());
        match flag {
            "build" | "b" | "--release" | "-r" | "--locked" | "--offline" | "--frozen" | "--quiet" | "-q"
            | "--all-features" | "--no-default-features" | "--verbose" | "-v" | "-vv"
            | "--keep-going" | "--ignore-rust-version" | "--timings" | "--future-incompat-report" if inline.is_none() => {}
            "--target" | "--target-dir" | "--jobs" | "-j" | "--features" | "-F" | "--profile" | "--message-format" | "--color"
                if value().is_some() => {}
            "--manifest-path" if Path::new(value()?).file_name()? == "Cargo.toml" => {}
            "--config" if value().is_some() => configured = true,
            // Cargo builds test and bench roots in test mode (including the
            // library harness). None publishes a standalone library.
            "--bins" | "--tests" | "--benches" if inline.is_none() => executable_roots = true,
            "--bin" | "--test" | "--bench" if value().is_some() => executable_roots = true,
            "--lib" if inline.is_none() => lib = true,
            "--examples" if inline.is_none() => examples = true,
            "--example" if value().is_some() => examples = true,
            "--all-targets" if inline.is_none() => { lib = true; examples = true; }
            "-p" | "--package" => packages.push(value()?),
            "--workspace" | "--all" if inline.is_none() => workspace = true,
            _ if arg.starts_with("-j") && arg.len() > 2 && arg[2..].bytes().all(|c| c.is_ascii_digit()) => {}
            // Short flags with an attached value, as Cargo accepts them.
            _ if arg.starts_with("-p") && arg.len() > 2 => packages.push(&arg[2..]),
            _ if arg.starts_with("-F") && arg.len() > 2 => {}
            _ => return None,
        }
    }
    if examples {
        let roots = if lib { RlibRoots::LibraryAndExamples } else { RlibRoots::Examples };
        return workspace_selection(workspace, &packages, roots);
    }
    if executable_roots && !lib {
        return Some(false);
    }
    // A command-line config can change Cargo's workspace interpretation.
    // Let Cargo read it from the original invocation directory.
    if configured || workspace || !packages.is_empty() {
        return workspace_selection(workspace, &packages, RlibRoots::Library);
    }
    let doc = manifest?;
    let package = doc.get("package").and_then(|p| p.as_table());
    if package.is_none() || doc.contains_key("lib") || doc.get("workspace").is_some_and(|w| w.get("default-members").is_some()) {
        return workspace_selection(false, &[], RlibRoots::Library);
    }
    let package = package?;
    let implicit = package.get("autolib").and_then(|v| v.as_bool()) != Some(false) && dir.join("src/lib.rs").is_file();
    Some(implicit)
}

/// Cargo can publish an rlib for use by plain rustc. Its whole dependency
/// closure needs native objects, including when Cargo reuses a dependency
/// from a previous executable build. Ask Cargo which targets it selected:
/// a workspace's default members and explicit package/target selectors can
/// both change the answer without changing any compiler arguments.
fn publishes_rlib(parsed: &CargoArgs, toolchain: &Toolchain, dir: &Path, manifest: Option<&toml_edit::Document<String>>) -> bool {
    match parsed.subcommand.as_deref() {
        Some("rustc") => return true, // arbitrary trailing rustc arguments
        Some("b" | "build") => {}
        _ => return false,
    }
    if let Some(publishes) = local_rlib_selection(&parsed.cargo, dir, manifest, |all, names, roots| workspace_rlib_selection(toolchain, dir, &parsed.config_args.overrides, all, names, roots)) {
        return publishes;
    }
    let mut query = Command::new(&toolchain.cargo);
    if !toolchain.nightly() {
        query.env("RUSTC_BOOTSTRAP", "1");
    }
    let graph = query.env("RUSTC", &toolchain.rustc).args(&parsed.cargo).args(["-Zunstable-options", "--unit-graph"]).output();
    let roots_publish = || -> Option<bool> {
        let output = graph.ok()?;
        if !output.status.success() {
            return None;
        }
        let graph: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
        let units = graph["units"].as_array()?;
        for index in graph["roots"].as_array()? {
            let unit = units.get(usize::try_from(index.as_u64()?).ok()?)?;
            if unit["mode"].as_str()? == "build" && unit["target"]["crate_types"].as_array()?.iter().any(|ty| ty == "lib" || ty == "rlib") {
                return Some(true);
            }
        }
        Some(false)
    };
    roots_publish().unwrap_or(true)
}

/// Where it is noted that the builds of `dir` with this plugin have a
/// unit LLVM links, and keep the native code of their libraries
/// (`FORGE_LAZY_LIBS=0`).
fn eager_note_path(cmd: &Command, store_root: &Path, dir: &Path) -> Option<PathBuf> {
    let backend = cmd.get_envs().find(|(k, _)| *k == "__FORGE_BACKEND_ID")?.1?.to_owned();
    let mut h = Hasher::derive_key("forge store v2 eager libs");
    h.field(backend.to_string_lossy().as_bytes());
    h.field(dir.to_string_lossy().as_bytes());
    Some(store_root.join(store::STORE_VERSION).join("eager").join(h.hex()))
}

/// The configuration id of the build `cmd` runs: from the effective
/// settings, such as the automatic FORGE_LTO value, rather than just the
/// environment that launched this process.
fn config_id(cmd: &Command) -> String {
    compilation_config(std::env::vars_os(), cmd.get_envs())
}

#[cfg(windows)]
fn windows_session(path: &Path) -> std::io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
    // Windows closes this non-inherited handle even when the front-end is
    // terminated before Cargo exits. A live wrapper can still append.
    fs::File::options().write(true).create_new(true)
        .custom_flags(FILE_FLAG_DELETE_ON_CLOSE).open(path)
        .or_else(|_| fs::File::create_new(path))
}

/// A fresh private directory for one build's session, and the log in it.
/// The log's siblings (`wrapper::link_tools_file`, `wrapper::memo_dir`)
/// are named after it, so they land in the same directory.
fn private_session() -> Option<(crate::private_tmp::PrivateDir, PathBuf)> {
    let dir = crate::private_tmp::PrivateDir::new("session").ok()?;
    let log = dir.path().join("session.log");
    Some((dir, log))
}

/// Resolves Cargo's build directory (where `.fingerprint/` or `build/<pkg>/<hash>/`
/// lives) for this invocation. Uses fast local checks first and only queries
/// Cargo config when config files or `--config` overrides mention `build-dir` or
/// `target-dir`.
fn resolve_build_dir(parsed: &CargoArgs, cwd: &Path, project_dir: &Path, tc: &Toolchain) -> PathBuf {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let expand_dir = |raw: PathBuf| -> PathBuf {
        if let Some(s) = raw.to_str()
            && s.contains("{workspace-root}")
            && let Some(root) = workspace_root(project_dir)
        {
            return PathBuf::from(s.replace("{workspace-root}", &root.to_string_lossy()));
        }
        cwd.join(raw)
    };
    if let Some(dir) = var("CARGO_BUILD_BUILD_DIR") {
        return expand_dir(dir);
    }
    let config_mentions = |needle: &str| {
        parsed.config_args.overrides.iter().any(|o| o.contains(needle) || Path::new(o).is_file())
            || cargo_config_mentions_from(cwd, &[needle])
    };
    let query_dir = |key: &str| -> Option<PathBuf> {
        let place = ConfigPlace::of(parsed).ok()?;
        match query_config(tc, &parsed.config_args, &place, key) {
            Ok(Some(Json::Str(s))) if !s.is_empty() => Some(expand_dir(PathBuf::from(s))),
            _ => None,
        }
    };
    if config_mentions("build-dir")
        && let Some(dir) = query_dir("build.build-dir")
    {
        return dir;
    }
    if let Some(dir) = target_dir_arg(&parsed.cargo)
        .or_else(|| var("CARGO_TARGET_DIR"))
        .or_else(|| var("CARGO_BUILD_TARGET_DIR"))
    {
        return cwd.join(dir);
    }
    if config_mentions("target-dir")
        && let Some(dir) = query_dir("build.target-dir")
    {
        return dir;
    }
    workspace_root(project_dir).unwrap_or_else(|| project_dir.to_path_buf()).join("target")
}

fn profile_dir_name<'a>(manifest: Option<&'a toml_edit::Document<String>>, profile: &'a str) -> &'a str {
    if let Some(name) = manifest
        .and_then(|doc| doc.get("profile"))
        .and_then(|p| p.get(profile))
        .and_then(|p| p.get("dir-name"))
        .and_then(|v| v.as_str())
    {
        return name;
    }
    match profile {
        "dev" | "test" => "debug",
        "bench" => "release",
        name => name,
    }
}

const FP_SCAN_CACHE_FILE: &str = ".forge-fp-scan";
#[cfg(unix)]
const FP_SCAN_CACHE_MAGIC: &[u8; 5] = b"FFPS\x01";

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mtime: i64,
    mtime_nsec: i64,
    ctime: i64,
    ctime_nsec: i64,
}

impl FileStamp {
    #[cfg(unix)]
    fn from_metadata(md: &fs::Metadata) -> Option<Self> {
        Some(Self {
            dev: md.dev(),
            ino: md.ino(),
            len: md.len(),
            mtime: md.mtime(),
            mtime_nsec: md.mtime_nsec(),
            ctime: md.ctime(),
            ctime_nsec: md.ctime_nsec(),
        })
    }

    #[cfg(not(unix))]
    fn from_metadata(_md: &fs::Metadata) -> Option<Self> {
        None
    }

    #[cfg(unix)]
    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.dev.to_le_bytes());
        out.extend_from_slice(&self.ino.to_le_bytes());
        out.extend_from_slice(&self.len.to_le_bytes());
        out.extend_from_slice(&self.mtime.to_le_bytes());
        out.extend_from_slice(&self.mtime_nsec.to_le_bytes());
        out.extend_from_slice(&self.ctime.to_le_bytes());
        out.extend_from_slice(&self.ctime_nsec.to_le_bytes());
    }

    #[cfg(unix)]
    fn decode(bytes: &[u8], pos: &mut usize) -> Option<Self> {
        let take_u64 = |pos: &mut usize| -> Option<u64> {
            let slice: [u8; 8] = bytes.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            Some(u64::from_le_bytes(slice))
        };
        let take_i64 = |pos: &mut usize| -> Option<i64> {
            let slice: [u8; 8] = bytes.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            Some(i64::from_le_bytes(slice))
        };
        Some(Self {
            dev: take_u64(pos)?,
            ino: take_u64(pos)?,
            len: take_u64(pos)?,
            mtime: take_i64(pos)?,
            mtime_nsec: take_i64(pos)?,
            ctime: take_i64(pos)?,
            ctime_nsec: take_i64(pos)?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum WatchedDirKind {
    Root = 0,
    Pkg = 1,
    OtherHashDir = 2,
    FpFineGrained = 3,
    FpClassic = 4,
}

#[cfg(unix)]
impl WatchedDirKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Root),
            1 => Some(Self::Pkg),
            2 => Some(Self::OtherHashDir),
            3 => Some(Self::FpFineGrained),
            4 => Some(Self::FpClassic),
            _ => None,
        }
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
struct WatchedDir {
    kind: WatchedDirKind,
    rel_path: OsString,
    stamp: Option<FileStamp>,
}

#[cfg_attr(not(unix), allow(dead_code))]
struct WatchedUnit {
    dir_idx: u32,
    dep_name: OsString,
    stamp: FileStamp,
}

#[cfg_attr(not(unix), allow(dead_code))]
struct FpScanCache {
    flags: u8,
    non_forge_lib_hashes: Vec<u64>,
    dirs: Vec<WatchedDir>,
    units: Vec<WatchedUnit>,
}

#[cfg(unix)]
impl FpScanCache {
    fn encode(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(self.dirs.len() * 96 + self.units.len() * 80 + 64);
        out.extend_from_slice(FP_SCAN_CACHE_MAGIC);
        out.push(self.flags);
        out.extend_from_slice(&u32::try_from(self.non_forge_lib_hashes.len()).ok()?.to_le_bytes());
        for &h in &self.non_forge_lib_hashes {
            out.extend_from_slice(&h.to_le_bytes());
        }
        out.extend_from_slice(&u32::try_from(self.dirs.len()).ok()?.to_le_bytes());
        for d in &self.dirs {
            out.push(d.kind as u8);
            let raw = d.rel_path.as_bytes();
            out.extend_from_slice(&u16::try_from(raw.len()).ok()?.to_le_bytes());
            out.extend_from_slice(raw);
            match d.stamp {
                None => out.push(0),
                Some(st) => {
                    out.push(1);
                    st.encode(&mut out);
                }
            }
        }
        out.extend_from_slice(&u32::try_from(self.units.len()).ok()?.to_le_bytes());
        for u in &self.units {
            out.extend_from_slice(&u.dir_idx.to_le_bytes());
            let raw = u.dep_name.as_bytes();
            out.extend_from_slice(&u16::try_from(raw.len()).ok()?.to_le_bytes());
            out.extend_from_slice(raw);
            u.stamp.encode(&mut out);
        }
        Some(out)
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.get(..FP_SCAN_CACHE_MAGIC.len()) != Some(FP_SCAN_CACHE_MAGIC) {
            return None;
        }
        let mut pos = FP_SCAN_CACHE_MAGIC.len();
        let take_u8 = |pos: &mut usize| -> Option<u8> {
            let b = *bytes.get(*pos)?;
            *pos += 1;
            Some(b)
        };
        let take_u16 = |pos: &mut usize| -> Option<u16> {
            let s: [u8; 2] = bytes.get(*pos..*pos + 2)?.try_into().ok()?;
            *pos += 2;
            Some(u16::from_le_bytes(s))
        };
        let take_u32 = |pos: &mut usize| -> Option<u32> {
            let s: [u8; 4] = bytes.get(*pos..*pos + 4)?.try_into().ok()?;
            *pos += 4;
            Some(u32::from_le_bytes(s))
        };
        let take_u64 = |pos: &mut usize| -> Option<u64> {
            let s: [u8; 8] = bytes.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            Some(u64::from_le_bytes(s))
        };
        let flags = take_u8(&mut pos)?;
        let lib_count = take_u32(&mut pos)? as usize;
        let mut non_forge_lib_hashes = Vec::with_capacity(lib_count.min(1024));
        for _ in 0..lib_count {
            non_forge_lib_hashes.push(take_u64(&mut pos)?);
        }
        let dir_count = take_u32(&mut pos)? as usize;
        let mut dirs = Vec::with_capacity(dir_count.min(4096));
        for _ in 0..dir_count {
            let kind = WatchedDirKind::from_u8(take_u8(&mut pos)?)?;
            let path_len = take_u16(&mut pos)? as usize;
            let raw = bytes.get(pos..pos + path_len)?;
            pos += path_len;
            let rel_path = OsString::from_vec(raw.to_vec());
            let stamp = match take_u8(&mut pos)? {
                0 => None,
                1 => Some(FileStamp::decode(bytes, &mut pos)?),
                _ => return None,
            };
            dirs.push(WatchedDir { kind, rel_path, stamp });
        }
        let unit_count = take_u32(&mut pos)? as usize;
        let mut units = Vec::with_capacity(unit_count.min(4096));
        for _ in 0..unit_count {
            let dir_idx = take_u32(&mut pos)?;
            if dir_idx as usize >= dirs.len() {
                return None;
            }
            let name_len = take_u16(&mut pos)? as usize;
            let raw = bytes.get(pos..pos + name_len)?;
            pos += name_len;
            let dep_name = OsString::from_vec(raw.to_vec());
            let stamp = FileStamp::decode(bytes, &mut pos)?;
            units.push(WatchedUnit { dir_idx, dep_name, stamp });
        }
        if pos != bytes.len() {
            return None;
        }
        Some(Self { flags, non_forge_lib_hashes, dirs, units })
    }
}

#[cfg(unix)]
fn write_fp_scan_cache(profile_dir: &Path, cache: &FpScanCache) {
    let Some(bytes) = cache.encode() else { return };
    let path = profile_dir.join(FP_SCAN_CACHE_FILE);
    let (tmp, mut file) = loop {
        let tmp = store::temp_sibling(&path);
        if tmp == path {
            continue;
        }
        match fs::File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(_) => return,
        }
    };
    let result = file.write_all(&bytes);
    drop(file);
    if result.and_then(|_| fs::rename(&tmp, &path)).is_err() {
        let _ = fs::remove_file(tmp);
    }
}

#[cfg(not(unix))]
fn write_fp_scan_cache(_profile_dir: &Path, _cache: &FpScanCache) {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ScanOutcome {
    CacheHit,
    CleanWritten,
    NeedsPostBuildRefresh,
}

fn fp_scan_flags(include_host_macros: bool, host_macros_only: bool) -> u8 {
    (include_host_macros as u8) | ((host_macros_only as u8) << 1)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitLayout {
    FineGrained,
    Classic,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitClass {
    CheckOnly,
    BuildScript,
    ProcMacro,
    Lib,
    TargetCodegen,
}

struct DiscoveredUnit {
    out_dir: Option<PathBuf>,
    unit_hash: String,
    fp_stem: String,
    hash_file: PathBuf,
    dep_file: PathBuf,
    json_file: PathBuf,
    has_forge_dep: bool,
    layout: UnitLayout,
    dir_idx: u32,
    dep_name: OsString,
    dep_stamp: Option<FileStamp>,
}

struct FingerprintMeta {
    profile: u64,
    dep_hashes: Vec<u64>,
}

fn is_hex16(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_fingerprint_hash(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let hex = text.trim();
    if hex.len() != 16 {
        return None;
    }
    let mut bytes = [0u8; 8];
    for (i, slot) in bytes.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(u64::from_le_bytes(bytes))
}

fn parse_fingerprint_json(path: &Path) -> Option<FingerprintMeta> {
    let text = fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    let profile = val.get("profile")?.as_u64()?;
    let dep_hashes = val
        .get("deps")
        .and_then(|d| d.as_array())
        .map(|arr| arr.iter().filter_map(|item| item.as_array()?.get(3)?.as_u64()).collect())
        .unwrap_or_default();
    Some(FingerprintMeta { profile, dep_hashes })
}

fn invalidate_unit(u: &DiscoveredUnit) {
    let _ = fs::remove_file(&u.hash_file);
    let _ = fs::remove_file(&u.dep_file);
}

fn proc_macro_cache_file(artifact: &Path) -> PathBuf {
    let mut name = artifact.file_name().unwrap_or_default().to_os_string();
    name.push(".proc-macro");
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

fn is_proc_macro_dylib(path: &Path) -> bool {
    let started = SystemTime::now();
    let cache = proc_macro_cache_file(path);
    if let Ok(md) = fs::metadata(path)
        && store::settled(&md, started)
        && let Some(cur_stamp) = crate::wrapper::extern_stamp(&md)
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
    let Ok((data, stamp)) = crate::wrapper::read_with_stamp(path) else {
        return false;
    };
    let is_pm = crate::wrapper::contains(&data, b"__rustc_proc_macro_decls_");
    if let Some(st) = stamp {
        let _ = crate::wrapper::write_artifact_record(&cache, &format!("1\t{}\t{st}\n", is_pm as u8));
    }
    is_pm
}

fn depfile_target_paths(text: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((target, deps)) = line.split_once(": ") else { continue };
        if deps.trim().is_empty() {
            continue;
        }
        out.push(PathBuf::from(target.replace("\\ ", " ")));
    }
    out
}

fn classify_artifact_paths(paths: impl IntoIterator<Item = PathBuf>, fp_stem: &str) -> UnitClass {
    let mut has_codegen = false;
    let mut has_rmeta = false;
    let mut non_dylib_codegen = false;
    let mut dylib_artifact: Option<PathBuf> = None;

    for path in paths {
        let Some(name) = path.file_name().and_then(OsStr::to_str) else { continue };
        if name.starts_with('.') || name.ends_with(".dll.lib") {
            continue;
        }
        match path.extension().and_then(OsStr::to_str) {
            Some("d" | "pdb" | "dwp" | "forge-lto" | "o" | "obj" | "exp") => {}
            Some("rmeta") => has_rmeta = true,
            Some("dylib" | "so" | "dll") => {
                has_codegen = true;
                dylib_artifact = Some(path);
            }
            _ => {
                has_codegen = true;
                non_dylib_codegen = true;
            }
        }
    }

    if !has_codegen {
        return UnitClass::CheckOnly;
    }
    if !has_rmeta && !non_dylib_codegen && dylib_artifact.as_deref().is_some_and(is_proc_macro_dylib) {
        return UnitClass::ProcMacro;
    }
    if fp_stem.starts_with("lib-") {
        UnitClass::Lib
    } else {
        UnitClass::TargetCodegen
    }
}

struct DiscoverState {
    scan_started: SystemTime,
    all_settled: bool,
    units: Vec<DiscoveredUnit>,
}

fn discover_units_in_fp_dir(
    fp_dir: &Path,
    out_dir: Option<PathBuf>,
    unit_hash: &str,
    layout: UnitLayout,
    dir_idx: u32,
    state: &mut DiscoverState,
) {
    let Ok(entries) = fs::read_dir(fp_dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(fp_stem) = name.strip_suffix(".json") else { continue };
        if fp_stem.starts_with("run-build-script-") || fp_stem.starts_with("doc-") {
            continue;
        }
        let hash_file = fp_dir.join(fp_stem);
        if !hash_file.is_file() {
            continue;
        }
        let dep_name = OsString::from(format!("dep-{fp_stem}"));
        let dep_file = fp_dir.join(&dep_name);
        let Ok(mut f) = fs::File::open(&dep_file) else { continue };
        let mut dep_bytes = Vec::new();
        if f.read_to_end(&mut dep_bytes).is_err() {
            continue;
        }
        let dep_stamp = f
            .metadata()
            .ok()
            .filter(|m| dep_bytes.len() as u64 == m.len() && store::settled(m, state.scan_started))
            .and_then(|m| FileStamp::from_metadata(&m));
        if dep_stamp.is_none() {
            state.all_settled = false;
        }
        let has_forge_dep = crate::wrapper::contains(&dep_bytes, b"__FORGE_CONFIG_ID");
        state.units.push(DiscoveredUnit {
            out_dir: out_dir.clone(),
            unit_hash: unit_hash.to_owned(),
            fp_stem: fp_stem.to_owned(),
            hash_file,
            dep_file,
            json_file: entry.path(),
            has_forge_dep,
            layout,
            dir_idx,
            dep_name,
            dep_stamp,
        });
    }
}

#[cfg(unix)]
fn try_fp_scan_cache(profile_dir: &Path, flags: u8, scan_started: SystemTime) -> bool {
    let cache_path = profile_dir.join(FP_SCAN_CACHE_FILE);
    let Ok(raw) = fs::read(&cache_path) else { return false };
    let Some(mut cache) = FpScanCache::decode(&raw) else { return false };
    if cache.flags != flags {
        return false;
    }

    let mut path_buf = PathBuf::with_capacity(profile_dir.as_os_str().len() + 96);
    let mut changed_fp_dirs: HashSet<usize> = HashSet::new();

    for (idx, dir) in cache.dirs.iter().enumerate() {
        path_buf.clear();
        path_buf.push(profile_dir);
        path_buf.push(&dir.rel_path);
        match dir.stamp {
            None => match fs::metadata(&path_buf) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                _ => return false,
            },
            Some(expected) => {
                let matched = fs::metadata(&path_buf).ok().is_some_and(|md| {
                    store::settled(&md, scan_started) && FileStamp::from_metadata(&md) == Some(expected)
                });
                if !matched {
                    match dir.kind {
                        WatchedDirKind::Root | WatchedDirKind::Pkg | WatchedDirKind::OtherHashDir => return false,
                        WatchedDirKind::FpFineGrained | WatchedDirKind::FpClassic => {
                            changed_fp_dirs.insert(idx);
                        }
                    }
                }
            }
        }
    }

    for unit in &cache.units {
        let dir_idx = unit.dir_idx as usize;
        if changed_fp_dirs.contains(&dir_idx) {
            continue;
        }
        path_buf.clear();
        path_buf.push(profile_dir);
        path_buf.push(&cache.dirs[dir_idx].rel_path);
        path_buf.push(&unit.dep_name);
        let matched = fs::metadata(&path_buf).ok().is_some_and(|md| {
            store::settled(&md, scan_started) && FileStamp::from_metadata(&md) == Some(unit.stamp)
        });
        if !matched {
            changed_fp_dirs.insert(dir_idx);
        }
    }

    if changed_fp_dirs.is_empty() {
        return true;
    }

    // Incremental fast path: when only a handful of fingerprint dirs changed
    // (e.g. an edit-compile loop rebuilding 1-2 crates with Forge or rust-analyzer
    // updating a check-only unit), inspect only those dirs instead of rescanning
    // the whole profile directory.
    if changed_fp_dirs.len() > 32 {
        return false;
    }
    let non_forge_lib_set: HashSet<u64> = cache.non_forge_lib_hashes.iter().copied().collect();
    let empty_classic_depfiles: HashMap<(bool, String), PathBuf> = HashMap::new();
    let mut all_settled = true;
    let mut new_dir_stamps: HashMap<usize, FileStamp> = HashMap::with_capacity(changed_fp_dirs.len());
    let mut new_units: Vec<WatchedUnit> = Vec::new();

    for &dir_idx in &changed_fp_dirs {
        let dir = &cache.dirs[dir_idx];
        let fp_dir = profile_dir.join(&dir.rel_path);
        let Ok(md) = fs::metadata(&fp_dir) else { return false };
        if !md.is_dir() {
            return false;
        }
        let Some(new_stamp) = FileStamp::from_metadata(&md) else { return false };
        if !store::settled(&md, scan_started) {
            all_settled = false;
        }
        new_dir_stamps.insert(dir_idx, new_stamp);

        let (layout, out_dir, unit_hash) = match dir.kind {
            WatchedDirKind::FpFineGrained => {
                let Some(hash_dir) = fp_dir.parent() else { return false };
                let Some(unit_hash) = hash_dir.file_name().and_then(OsStr::to_str) else { return false };
                (UnitLayout::FineGrained, Some(hash_dir.join("out")), unit_hash.to_owned())
            }
            WatchedDirKind::FpClassic => {
                let Some(name) = fp_dir.file_name().and_then(OsStr::to_str) else { return false };
                let Some((_, unit_hash)) = name.rsplit_once('-') else { return false };
                (UnitLayout::Classic, None, unit_hash.to_owned())
            }
            _ => return false,
        };

        let mut discovered = DiscoverState { scan_started, all_settled, units: Vec::new() };
        discover_units_in_fp_dir(
            &fp_dir,
            out_dir,
            &unit_hash,
            layout,
            dir_idx as u32,
            &mut discovered,
        );
        all_settled = discovered.all_settled;

        for u in &discovered.units {
            if u.has_forge_dep {
                if !non_forge_lib_set.is_empty() {
                    let Some(meta) = parse_fingerprint_json(&u.json_file) else { return false };
                    if meta.dep_hashes.iter().any(|h| non_forge_lib_set.contains(h)) {
                        return false;
                    }
                }
            } else if layout == UnitLayout::FineGrained {
                if classify_unit(u, &empty_classic_depfiles) != UnitClass::CheckOnly {
                    return false;
                }
            } else {
                return false;
            }
            if let Some(st) = u.dep_stamp {
                new_units.push(WatchedUnit { dir_idx: u.dir_idx, dep_name: u.dep_name.clone(), stamp: st });
            }
        }
    }

    if all_settled {
        for (dir_idx, st) in new_dir_stamps {
            cache.dirs[dir_idx].stamp = Some(st);
        }
        cache.units.retain(|u| !changed_fp_dirs.contains(&(u.dir_idx as usize)));
        cache.units.extend(new_units);
        write_fp_scan_cache(profile_dir, &cache);
    }
    true
}

#[cfg(not(unix))]
fn try_fp_scan_cache(_profile_dir: &Path, _flags: u8, _scan_started: SystemTime) -> bool {
    false
}

fn index_classic_depfiles(dir: &Path, is_example: bool, map: &mut HashMap<(bool, String), PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(stem) = name.strip_suffix(".d") else { continue };
        let Some((_, hash)) = stem.rsplit_once('-') else { continue };
        if is_hex16(hash) {
            map.insert((is_example, hash.to_owned()), entry.path());
        }
    }
}

fn classify_unit(u: &DiscoveredUnit, classic_depfiles: &HashMap<(bool, String), PathBuf>) -> UnitClass {
    if u.fp_stem.starts_with("build-script-") {
        return UnitClass::BuildScript;
    }
    match u.layout {
        UnitLayout::FineGrained => {
            let Some(out_dir) = u.out_dir.as_deref() else { return UnitClass::CheckOnly };
            let Ok(entries) = fs::read_dir(out_dir) else { return UnitClass::CheckOnly };
            let paths = entries.flatten().filter_map(|e| {
                let ft = e.file_type().ok()?;
                (!ft.is_dir()).then(|| e.path())
            });
            classify_artifact_paths(paths, &u.fp_stem)
        }
        UnitLayout::Classic => {
            let is_example = u.fp_stem.starts_with("example-");
            let Some(dep_path) = classic_depfiles.get(&(is_example, u.unit_hash.clone())) else {
                return UnitClass::CheckOnly;
            };
            let Ok(text) = fs::read_to_string(dep_path) else { return UnitClass::CheckOnly };
            classify_artifact_paths(depfile_target_paths(&text), &u.fp_stem)
        }
    }
}

/// Invalidates Cargo fingerprints for target codegen units in `profile_dir`
/// that were built by plain `cargo` (LLVM, lacking `__FORGE_CONFIG_ID` in their
/// recorded dep-info), while preserving check-only `.rmeta` units, build
/// scripts, proc-macros (unless `include_host_macros`), and host-only
/// dependencies so `cargo check` ↔ `forge check` and `cargo check` ↔ `forge build`
/// never thrash.
fn invalidate_plain_cargo_units(profile_dir: &Path, include_host_macros: bool, host_macros_only: bool) -> ScanOutcome {
    scan_plain_cargo_units(profile_dir, include_host_macros, host_macros_only, true)
}

fn refresh_plain_cargo_scan_cache(profile_dir: &Path, include_host_macros: bool, host_macros_only: bool) {
    let _ = scan_plain_cargo_units(profile_dir, include_host_macros, host_macros_only, false);
}

fn scan_plain_cargo_units(
    profile_dir: &Path,
    include_host_macros: bool,
    host_macros_only: bool,
    invalidate: bool,
) -> ScanOutcome {
    if !profile_dir.is_dir() {
        return ScanOutcome::NeedsPostBuildRefresh;
    }
    let scan_started = SystemTime::now();
    let flags = fp_scan_flags(include_host_macros, host_macros_only);
    if try_fp_scan_cache(profile_dir, flags, scan_started) {
        return ScanOutcome::CacheHit;
    }

    let mut discover = DiscoverState { scan_started, all_settled: cfg!(unix), units: Vec::new() };
    let mut watched_dirs = Vec::new();

    let record_dir = |watched_dirs: &mut Vec<WatchedDir>,
                      all_settled: &mut bool,
                      kind: WatchedDirKind,
                      rel_path: OsString,
                      md: Option<&fs::Metadata>|
     -> u32 {
        let stamp = match md {
            Some(m) => {
                if !store::settled(m, scan_started) {
                    *all_settled = false;
                }
                let st = FileStamp::from_metadata(m);
                if st.is_none() {
                    *all_settled = false;
                }
                st
            }
            None => None,
        };
        let idx = watched_dirs.len() as u32;
        watched_dirs.push(WatchedDir { kind, rel_path, stamp });
        idx
    };

    // Cargo 1.100+ fine-grained layout: `<profile>/build/<pkg>/<hash>/{fingerprint,out}`.
    let build_dir = profile_dir.join("build");
    match fs::metadata(&build_dir) {
        Ok(md) if md.is_dir() => {
            record_dir(&mut watched_dirs, &mut discover.all_settled, WatchedDirKind::Root, OsString::from("build"), Some(&md));
            if let Ok(pkgs) = fs::read_dir(&build_dir) {
                for pkg in pkgs.flatten() {
                    let pkg_path = pkg.path();
                    let Ok(pkg_md) = fs::metadata(&pkg_path) else { continue };
                    if !pkg_md.is_dir() {
                        continue;
                    }
                    let mut pkg_rel = PathBuf::from("build");
                    pkg_rel.push(pkg.file_name());
                    record_dir(
                        &mut watched_dirs,
                        &mut discover.all_settled,
                        WatchedDirKind::Pkg,
                        pkg_rel.clone().into_os_string(),
                        Some(&pkg_md),
                    );
                    let Ok(hashes) = fs::read_dir(&pkg_path) else { continue };
                    for hash_entry in hashes.flatten() {
                        let hash_name = hash_entry.file_name();
                        let Some(unit_hash) = hash_name.to_str() else { continue };
                        let hash_path = hash_entry.path();
                        let fp_dir = hash_path.join("fingerprint");
                        match fs::metadata(&fp_dir) {
                            Ok(fp_md) if fp_md.is_dir() => {
                                let fp_rel = pkg_rel.join(&hash_name).join("fingerprint");
                                let dir_idx = record_dir(
                                    &mut watched_dirs,
                                    &mut discover.all_settled,
                                    WatchedDirKind::FpFineGrained,
                                    fp_rel.into_os_string(),
                                    Some(&fp_md),
                                );
                                discover_units_in_fp_dir(
                                    &fp_dir,
                                    Some(hash_path.join("out")),
                                    unit_hash,
                                    UnitLayout::FineGrained,
                                    dir_idx,
                                    &mut discover,
                                );
                            }
                            _ => {
                                if let Ok(hash_md) = fs::metadata(&hash_path)
                                    && hash_md.is_dir()
                                {
                                    let hash_rel = pkg_rel.join(&hash_name);
                                    record_dir(
                                        &mut watched_dirs,
                                        &mut discover.all_settled,
                                        WatchedDirKind::OtherHashDir,
                                        hash_rel.into_os_string(),
                                        Some(&hash_md),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            record_dir(&mut watched_dirs, &mut discover.all_settled, WatchedDirKind::Root, OsString::from("build"), None);
        }
        _ => {
            discover.all_settled = false;
        }
    }

    // Classic Cargo layout: `<profile>/.fingerprint/<pkg>-<hash>/` + `deps/`.
    let fp_root = profile_dir.join(".fingerprint");
    match fs::metadata(&fp_root) {
        Ok(md) if md.is_dir() => {
            record_dir(
                &mut watched_dirs,
                &mut discover.all_settled,
                WatchedDirKind::Root,
                OsString::from(".fingerprint"),
                Some(&md),
            );
            if let Ok(entries) = fs::read_dir(&fp_root) {
                for entry in entries.flatten() {
                    let dir_path = entry.path();
                    let Ok(dir_md) = fs::metadata(&dir_path) else { continue };
                    if !dir_md.is_dir() {
                        continue;
                    }
                    let name = entry.file_name();
                    let Some(name_str) = name.to_str() else { continue };
                    let Some((_, unit_hash)) = name_str.rsplit_once('-') else { continue };
                    if !is_hex16(unit_hash) {
                        continue;
                    }
                    let fp_rel = Path::new(".fingerprint").join(&name);
                    let dir_idx = record_dir(
                        &mut watched_dirs,
                        &mut discover.all_settled,
                        WatchedDirKind::FpClassic,
                        fp_rel.into_os_string(),
                        Some(&dir_md),
                    );
                    discover_units_in_fp_dir(
                        &dir_path,
                        None,
                        unit_hash,
                        UnitLayout::Classic,
                        dir_idx,
                        &mut discover,
                    );
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            record_dir(
                &mut watched_dirs,
                &mut discover.all_settled,
                WatchedDirKind::Root,
                OsString::from(".fingerprint"),
                None,
            );
        }
        _ => {
            discover.all_settled = false;
        }
    }
    let DiscoverState { mut all_settled, units, .. } = discover;

    let finish_clean = |watched_dirs: Vec<WatchedDir>,
                        units: &[DiscoveredUnit],
                        non_forge_lib_hashes: Vec<u64>,
                        all_settled: bool|
     -> ScanOutcome {
        if all_settled {
            let watched_units: Option<Vec<WatchedUnit>> = units
                .iter()
                .map(|u| {
                    u.dep_stamp.map(|stamp| WatchedUnit {
                        dir_idx: u.dir_idx,
                        dep_name: u.dep_name.clone(),
                        stamp,
                    })
                })
                .collect();
            if let Some(watched_units) = watched_units {
                let cache = FpScanCache {
                    flags,
                    non_forge_lib_hashes,
                    dirs: watched_dirs,
                    units: watched_units,
                };
                write_fp_scan_cache(profile_dir, &cache);
                return ScanOutcome::CleanWritten;
            }
        }
        let _ = fs::remove_file(profile_dir.join(FP_SCAN_CACHE_FILE));
        ScanOutcome::NeedsPostBuildRefresh
    };

    // Fast path: every unit in this profile directory already came from Forge.
    if !units.iter().any(|u| !u.has_forge_dep) {
        return finish_clean(watched_dirs, &units, Vec::new(), all_settled);
    }

    let mut classic_depfiles = HashMap::new();
    if units.iter().any(|u| !u.has_forge_dep && u.layout == UnitLayout::Classic) {
        index_classic_depfiles(&profile_dir.join("deps"), false, &mut classic_depfiles);
        index_classic_depfiles(&profile_dir.join("examples"), true, &mut classic_depfiles);
    }

    let mut classes: Vec<Option<UnitClass>> = vec![None; units.len()];
    let mut has_non_forge_lib = false;
    let mut has_non_forge_candidate = false;
    for (i, u) in units.iter().enumerate() {
        if u.has_forge_dep {
            continue;
        }
        let cls = classify_unit(u, &classic_depfiles);
        classes[i] = Some(cls);
        match cls {
            UnitClass::Lib => {
                has_non_forge_lib = true;
                has_non_forge_candidate = true;
            }
            UnitClass::TargetCodegen if !host_macros_only => has_non_forge_candidate = true,
            UnitClass::ProcMacro if include_host_macros => has_non_forge_candidate = true,
            _ => {}
        }
    }
    if !has_non_forge_candidate {
        return finish_clean(watched_dirs, &units, Vec::new(), all_settled);
    }

    // If there are no non-forge `Lib` units, every remaining non-forge unit is
    // already unambiguously classified without parsing fingerprint JSONs.
    if !has_non_forge_lib {
        let mut invalidated_any = false;
        for (i, u) in units.iter().enumerate() {
            if u.has_forge_dep {
                continue;
            }
            let should_invalidate = match classes[i] {
                Some(UnitClass::TargetCodegen) => !host_macros_only,
                Some(UnitClass::ProcMacro) => include_host_macros,
                _ => false,
            };
            if should_invalidate {
                invalidated_any = true;
                if invalidate {
                    invalidate_unit(u);
                }
            }
        }
        if invalidated_any {
            if invalidate {
                let _ = fs::remove_file(profile_dir.join(FP_SCAN_CACHE_FILE));
            }
            return ScanOutcome::NeedsPostBuildRefresh;
        }
        return finish_clean(watched_dirs, &units, Vec::new(), all_settled);
    }

    // Classify forge-built units too so we can see target profiles and target
    // dependency edges even when only a library dependency was rebuilt by plain cargo.
    if units.iter().any(|u| u.has_forge_dep && u.layout == UnitLayout::Classic) && classic_depfiles.is_empty() {
        index_classic_depfiles(&profile_dir.join("deps"), false, &mut classic_depfiles);
        index_classic_depfiles(&profile_dir.join("examples"), true, &mut classic_depfiles);
    }
    for (i, u) in units.iter().enumerate() {
        if u.has_forge_dep {
            classes[i] = Some(classify_unit(u, &classic_depfiles));
        }
    }

    let metas: Vec<Option<FingerprintMeta>> = units
        .iter()
        .enumerate()
        .map(|(i, u)| match classes[i] {
            Some(UnitClass::CheckOnly) | None => None,
            _ => parse_fingerprint_json(&u.json_file),
        })
        .collect();

    let mut target_profiles: HashSet<u64> = HashSet::new();
    let mut build_script_profiles: HashSet<u64> = HashSet::new();
    let mut libs_by_hash: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut lib_hashes: Vec<Option<u64>> = vec![None; units.len()];
    for (i, u) in units.iter().enumerate() {
        let Some(meta) = metas[i].as_ref() else { continue };
        match classes[i] {
            Some(UnitClass::TargetCodegen) => {
                target_profiles.insert(meta.profile);
            }
            Some(UnitClass::BuildScript) => {
                build_script_profiles.insert(meta.profile);
            }
            Some(UnitClass::Lib) => {
                if let Some(fp_hash) = parse_fingerprint_hash(&u.hash_file) {
                    lib_hashes[i] = Some(fp_hash);
                    libs_by_hash.entry(fp_hash).or_default().push(i);
                }
            }
            _ => {}
        }
    }
    build_script_profiles.retain(|p| !target_profiles.contains(p));

    let bfs_libs = |seeds: Vec<usize>| -> HashSet<usize> {
        let mut visited: HashSet<usize> = HashSet::new();
        let mut queue: VecDeque<usize> = seeds.into_iter().collect();
        while let Some(cur) = queue.pop_front() {
            let Some(meta) = metas[cur].as_ref() else { continue };
            for &dep_hash in &meta.dep_hashes {
                let Some(candidates) = libs_by_hash.get(&dep_hash) else { continue };
                for &idx in candidates {
                    if visited.insert(idx) {
                        queue.push_back(idx);
                    }
                }
            }
        }
        visited
    };

    let bs_seeds: Vec<usize> = classes
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (*c == Some(UnitClass::BuildScript)).then_some(i))
        .collect();
    let pm_seeds: Vec<usize> = classes
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (*c == Some(UnitClass::ProcMacro)).then_some(i))
        .collect();
    let build_script_reachable = bfs_libs(bs_seeds);
    let proc_macro_reachable = bfs_libs(pm_seeds);

    let mut target_seeds: Vec<usize> = Vec::new();
    for (i, c) in classes.iter().enumerate() {
        match c {
            Some(UnitClass::TargetCodegen) => target_seeds.push(i),
            Some(UnitClass::Lib) => {
                let Some(meta) = metas[i].as_ref() else { continue };
                let is_host_dep = build_script_reachable.contains(&i)
                    || proc_macro_reachable.contains(&i)
                    || build_script_profiles.contains(&meta.profile);
                if !is_host_dep || target_profiles.contains(&meta.profile) {
                    target_seeds.push(i);
                }
            }
            _ => {}
        }
    }
    let mut target_reachable = bfs_libs(target_seeds.clone());
    target_reachable.extend(target_seeds);

    let mut invalidated_any = false;
    let mut non_forge_lib_hashes = Vec::new();
    for (i, u) in units.iter().enumerate() {
        if u.has_forge_dep {
            continue;
        }
        let should_invalidate = match classes[i] {
            Some(UnitClass::CheckOnly) | Some(UnitClass::BuildScript) | None => false,
            Some(UnitClass::ProcMacro) => include_host_macros,
            Some(UnitClass::TargetCodegen) => !host_macros_only,
            Some(UnitClass::Lib) => {
                let profile = metas[i].as_ref().map(|m| m.profile);
                let is_pm_host_lib = proc_macro_reachable.contains(&i) && !build_script_reachable.contains(&i);
                let is_host_only = !target_reachable.contains(&i)
                    && !profile.is_some_and(|p| target_profiles.contains(&p))
                    && (profile.is_some_and(|p| build_script_profiles.contains(&p))
                        || build_script_reachable.contains(&i)
                        || proc_macro_reachable.contains(&i));
                if host_macros_only {
                    is_pm_host_lib
                } else if include_host_macros {
                    !is_host_only || is_pm_host_lib
                } else {
                    !is_host_only
                }
            }
        };
        if should_invalidate {
            invalidated_any = true;
            if invalidate {
                invalidate_unit(u);
            }
        } else if classes[i] == Some(UnitClass::Lib) {
            match lib_hashes[i] {
                Some(h) => non_forge_lib_hashes.push(h),
                None => all_settled = false,
            }
        }
    }

    if invalidated_any {
        if invalidate {
            let _ = fs::remove_file(profile_dir.join(FP_SCAN_CACHE_FILE));
        }
        ScanOutcome::NeedsPostBuildRefresh
    } else {
        finish_clean(watched_dirs, &units, non_forge_lib_hashes, all_settled)
    }
}

fn invalidate_plain_cargo_fingerprints(
    parsed: &CargoArgs,
    cwd: &Path,
    project_dir: &Path,
    tc: &Toolchain,
    manifest: Option<&toml_edit::Document<String>>,
    targets: &[String],
    include_host_macros: bool,
) -> Vec<(PathBuf, bool, bool)> {
    let build_dir = resolve_build_dir(parsed, cwd, project_dir, tc);
    let prof = profile_dir_name(manifest, &parsed.profile);
    let mut refresh = Vec::new();
    let mut run_one = |dir: PathBuf, inc_host: bool, host_only: bool| {
        if invalidate_plain_cargo_units(&dir, inc_host, host_only) != ScanOutcome::CacheHit {
            refresh.push((dir, inc_host, host_only));
        }
    };
    if targets.is_empty() {
        run_one(build_dir.join(prof), include_host_macros, false);
        return refresh;
    }
    for t in targets {
        let triple_dir = if t.ends_with(".json") {
            Path::new(t).file_stem().map(OsStr::to_os_string)
        } else {
            Some(OsString::from(t))
        };
        if let Some(triple_dir) = triple_dir {
            run_one(build_dir.join(triple_dir).join(prof), false, false);
        }
    }
    if include_host_macros {
        run_one(build_dir.join(prof), true, true);
    }
    refresh
}

/// Runs the cargo command `parsed` with the backend, the store and the
/// parallel frontend set up. A path install builds only its selected
/// binaries and consumes Cargo's JSON artifact messages.
pub fn run_cargo(parsed: &CargoArgs, kind: Kind, install_bins: bool) -> CargoRun {
    let note = |msg: &str| {
        if !parsed.quiet {
            eprintln!("forge: {msg}");
        }
    };
    let cwd = invocation_dir(parsed);
    let project_dir = parsed.project.as_ref().map_or_else(|| cwd.clone(), |p| cwd.join(p));
    let store_root = Store::resolve_root(&project_dir).path;
    let tc = match find_toolchain_in(parsed.toolchain.as_deref(), &cwd) {
        Ok(tc) => tc,
        Err(e) => {
            eprintln!("forge: {e}");
            return CargoRun { code: 101, stdout: String::new(), rustc_version: String::new() };
        }
    };
    if !parsed.quiet
        && let Some(notice) = cargo_notice(tc.cargo(), &pass_through_cargo())
    {
        note(&notice);
    }
    let (budget, jobs) = match power_plan(parsed, &tc) {
        Ok(plan) => plan,
        Err(e) => {
            eprintln!("forge: {e}");
            return CargoRun { code: 101, stdout: String::new(), rustc_version: String::new() };
        }
    };
    // The session log, its link-tool answers and memos live in a fresh
    // private directory: a predictable name in a shared `/tmp` could be a
    // symlink planted by another user (see `private_tmp`).
    let session_dir = private_session();
    let session_path = session_dir.as_ref().map(|(_, log)| log.clone());
    let link_tools = if is_frontend_check(parsed.subcommand.as_deref()) {
        LinkTools(None)
    } else {
        session_path.as_deref().map_or(LinkTools(None), LinkTools::find)
    };
    #[cfg(windows)]
    let owner = session_path.as_deref().and_then(|path| windows_session(path).ok());
    #[cfg(windows)]
    let session = owner.as_ref().and(session_path.as_deref());
    #[cfg(not(windows))]
    let session = session_path.as_deref();
    let read_log = || session.and_then(|path| fs::read_to_string(path).ok()).unwrap_or_default();
    let mut cmd = Command::new(&tc.cargo);
    if let Some(log) = &parsed.timings_log {
        cmd.env(crate::timings::ENV, log);
    }
    let mut cargo_args = parsed.cargo.clone();
    // Run the toolchain's binaries directly: no rustup proxy in front of
    // each of the hundreds of rustc processes.
    let bin = tc.rustc.parent().unwrap_or(Path::new(""));
    cmd.env("RUSTC", &tc.rustc);
    let rustdoc = bin.join(format!("rustdoc{}", std::env::consts::EXE_SUFFIX));
    cmd.env_remove("__FORGE_RUSTDOC").env_remove("__FORGE_RUSTDOC_BACKEND_FLAG");
    if rustdoc.exists() {
        cmd.env("RUSTDOC", &rustdoc);
    }
    if tc.name().is_some()
        && let Some(name) = bin.parent().and_then(|t| t.file_name())
    {
        cmd.env("RUSTUP_TOOLCHAIN", name);
    }
    if parsed.offline || offline_mode() {
        cmd.env("__FORGE_OFFLINE", "1");
    } else {
        cmd.env_remove("__FORGE_OFFLINE");
    }
    if offline_mode() && std::env::var_os("CARGO_NET_OFFLINE").is_none() {
        cmd.env("CARGO_NET_OFFLINE", "true");
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(bin.to_path_buf()).chain(std::env::split_paths(&path))).unwrap_or(path);
    #[cfg(windows)]
    let native_cache_root: Option<PathBuf> = {
        cmd.env("PATH", path);
        None
    };
    #[cfg(unix)]
    let native_cache_root = crate::native_cache::configure(&mut cmd, path, parsed.no_store);
    if let Some(lib) = bin.parent().map(|t| t.join("lib")) {
        let old = std::env::var("DYLD_FALLBACK_LIBRARY_PATH").ok().filter(|v| !v.is_empty());
        let old = old.unwrap_or_else(|| format!("{}/lib:/usr/local/lib:/usr/lib", home().display()));
        cmd.env("DYLD_FALLBACK_LIBRARY_PATH", format!("{}:{old}", lib.display()));
    }

    // `install <crate>` (from a registry or a git repository): cargo builds
    // in a temporary directory it does not mark as a target directory,
    // which the wrapper needs to find to use the store. Give it one.
    let elsewhere = parsed.subcommand.as_deref() == Some("install") && parsed.project.is_none();
    let mut temp_target: Option<crate::private_tmp::PrivateDir> = None;
    let has_target_dir = || ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"].iter().any(|v| std::env::var_os(v).is_some())
        || parsed.cargo.iter().any(|a| a.starts_with("--target-dir") || a == "--list")
        || cargo_config_mentions_from(&cwd, &["target-dir", "build-dir"]);
    if elsewhere && !has_target_dir() {
        // Private and fresh: another user cannot pre-create it and swap
        // the binaries cargo is about to install.
        match crate::private_tmp::PrivateDir::new("install") {
            Ok(dir) => {
                cmd.env("CARGO_TARGET_DIR", dir.path());
                temp_target = Some(dir);
            }
            Err(e) => note(&format!("no private temporary target directory ({e}); cargo picks its own")),
        }
    }

    let mut rustc_id = Hasher::derive_key("forge store v2 rustc id");
    rustc_id.field(&tc.version);
    rustc_id.field(tc.rustc.as_os_str().as_encoded_bytes());
    let rustc_id = rustc_id.hex();
    cmd.env("__FORGE_RUSTC_ID", &rustc_id);
    if tc.nightly() {
        cmd.env("__FORGE_RUSTC_NIGHTLY", "1");
    } else {
        cmd.env_remove("__FORGE_RUSTC_NIGHTLY");
    }
    cmd.env("__FORGE_HOST", tc.host());
    cmd.env("__FORGE_RUSTC_COMMIT", tc.version.lines().find_map(|l| l.strip_prefix("commit-hash: ")).unwrap_or(""));
    if !tc.sysroot().as_os_str().is_empty() {
        cmd.env("__FORGE_SYSROOT", tc.sysroot());
    } else {
        cmd.env_remove("__FORGE_SYSROOT");
    }
    let no_lld = std::env::var_os("FORGE_NO_LLD").is_some_and(|v| !v.is_empty() && v != "0");
    cmd.env_remove("FORGE_NO_LLD").env_remove("__FORGE_NO_LLD");
    if let Some(mode) = linux_gnu_no_lld_env(tc.host(), &tc.version, no_lld) {
        cmd.env("__FORGE_NO_LLD", mode);
    }
    cmd.env_remove("__FORGE_CROSS");
    // `--host-macros` / `FORGE_HOST_MACROS=1`: proc-macros and host
    // libraries through Forge too (see `wrapper.rs`, "Host code"). The
    // wrapper is told with `__FORGE_HOST_MACROS`; the variable itself is
    // the front-end's, and the plugin never sees it.
    let host_macros = parsed.host_macros || std::env::var("FORGE_HOST_MACROS").is_ok_and(|v| !v.is_empty() && v != "0");
    cmd.env_remove("FORGE_HOST_MACROS").env_remove("__FORGE_HOST_MACROS");
    // `--no-llvm-fallback` / `FORGE_NO_LLVM_FALLBACK=1`: the wrapper is told
    // with `__FORGE_NO_LLVM_FALLBACK`. Target code this build would give to
    // LLVM is a note, or with the option, an error that stops the build.
    let strict = no_llvm_fallback(parsed);
    cmd.env_remove("FORGE_NO_LLVM_FALLBACK").env_remove("__FORGE_NO_LLVM_FALLBACK");
    if strict {
        cmd.env("__FORGE_NO_LLVM_FALLBACK", "1");
    }
    // The store, the compiler and the plugin whose host code can go back
    // to LLVM during the build (`wrapper::host_generation`).
    let mut host_state = None;
    let mut broken = false;
    let mut refresh_after_build = Vec::new();
    match choose_backend(parsed, kind, &tc) {
        Ok((plugin, targets)) => {
            // Cargo omits --target for build scripts and their host dependencies.
            if targets.iter().any(|t| t != tc.host()) {
                cmd.env("__FORGE_CROSS", "1");
            }
            // The panic strategy stays what cargo makes it (unwinding by
            // default, and always for tests and benches). The wrapper only
            // needs to know which it is: in a `panic = "abort"` build, the
            // units that still unwind are host code and stay on LLVM.
            let var = format!("CARGO_PROFILE_{}_PANIC", parsed.profile.to_uppercase().replace('-', "_"));
            let mut dir = cwd.clone();
            if let Some(project) = &parsed.project {
                dir = dir.join(project);
            }
            // `install <crate>` builds a package from the registry or a git
            // repository: the manifest here says nothing about its profile.
            let project = (!elsewhere).then(|| read_manifest(&dir)).flatten();
            let manifest = (!elsewhere).then(|| workspace_manifest(&dir, project.as_ref())).flatten();
            let profile = profile_settings(manifest.as_deref(), &parsed.profile);
            let configured = std::env::var(&var).ok();
            let panic = configured.as_deref().or(profile.panic).unwrap_or("unwind");
            let wasm_target = targets.iter().any(|t| crate::wrapper::is_wasm32(t));
            // Doc tests: rustdoc compiles them itself, without the wrapper.
            let doc_flags = (kind == Kind::Tests).then(|| {
                let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
                let in_config = cargo_config_mentions_from(&cwd, &["rustdocflags"]);
                doctest_flags(var("CARGO_ENCODED_RUSTDOCFLAGS").as_deref(), var("RUSTDOCFLAGS").as_deref(), in_config, &plugin.to_string_lossy())
            });
            let rustdoc_wrapper = rustdoc.is_file().then(|| std::env::current_exe().ok()).flatten();
            // The target code this build gives to LLVM, known before
            // anything is changed: `--no-llvm-fallback` stops here.
            let mut llvm_units: Vec<&str> = Vec::new();
            if wasm_target && (panic != "abort" || kind == Kind::Tests) {
                llvm_units.push("wasm32 units without -Cpanic=abort use LLVM");
            }
            if runs_doctests(parsed) {
                let forge_plugin = plugin.to_string_lossy();
                match &doc_flags {
                    Some(None) => llvm_units.push("rustdocflags are set in a cargo config: doc tests are compiled with LLVM"),
                    Some(Some((_, true))) if wasm_target && rustdoc_wrapper.is_none() => {
                        llvm_units.push("cannot wrap rustdoc: doc tests are compiled with LLVM");
                    }
                    // The user's choice, without the option.
                    Some(Some((flags, false))) if strict && doctest_backend(flags) != Some(forge_plugin.as_ref()) => {
                        llvm_units.push("rustdocflags select another codegen backend (-Zcodegen-backend): doc tests are compiled with it");
                    }
                    _ => {}
                }
            }
            if strict && !llvm_units.is_empty() {
                return refuse(llvm_units.into_iter().map(refused_error).collect(), link_tools, tc.version);
            }
            for why in llvm_units {
                note(why);
            }
            // The Forge backend has no LTO. Left on, the crate that links
            // would go to LLVM and find no bitcode in its dependencies.
            let prefix = var.strip_suffix("_PANIC").unwrap_or(&var);
            let configured_lto = std::env::var(format!("{prefix}_LTO")).ok();
            let lto = configured_lto.as_deref().or(profile.lto);
            // The profile's LTO becomes Forge's whole-program mode
            // (`FORGE_LTO=1`): rustc itself is told nothing, and the
            // executable links its dependencies' Forge IR. A release
            // profile that does not mention LTO gets the mode too
            // (`FORGE_LTO=auto`: not for test harnesses, and without a
            // warning when a dependency has no IR); one that sets
            // `lto = false` or "off" does not. `FORGE_LTO` set by the user
            // decides either way (`FORGE_LTO=0`: off).
            let user_set_lto = std::env::var_os("FORGE_LTO").is_some();
            if profile.release
                && let Some(warning) = lto_off_warning(&parsed.profile, lto, user_set_lto)
            {
                eprintln!("{warning}");
            }
            if !user_set_lto {
                match lto {
                    Some("false" | "off") => {}
                    Some(_) => {
                        cmd.env("FORGE_LTO", "1");
                    }
                    None if profile.release => {
                        cmd.env("FORGE_LTO", "auto");
                    }
                    None => {}
                }
            }
            // `false` is cargo's default: no `-C lto` flag, the same
            // command lines (and store keys) as a profile that does not
            // mention LTO. Not "off": `-C lto=off` changes what rustc
            // inlines across a crate's codegen units, and costs run time.
            if lto != Some("off") {
                cmd.env(format!("{prefix}_LTO"), "false");
                if kind == Kind::Tests {
                    cmd.env("CARGO_PROFILE_TEST_LTO", "false").env("CARGO_PROFILE_BENCH_LTO", "false");
                }
            }
            cmd.env_remove("__FORGE_EAGER_CRATES");
            let lto_mode = cmd.get_envs().find(|(k, _)| *k == "FORGE_LTO").and_then(|(_, v)| v.map(OsStr::to_owned)).or_else(|| std::env::var_os("FORGE_LTO"));
            let has_deferred_target = if targets.is_empty() {
                is_deferred_target(tc.host())
            } else {
                targets.iter().any(|t| is_deferred_target(t))
            };
            let user_lazy = std::env::var_os("FORGE_LAZY_LIBS");
            let auto_lto = lto_mode.as_deref() == Some(OsStr::new("auto"));
            let profile_lto = !user_set_lto && lto_mode.as_deref() == Some(OsStr::new("1"));
            if has_deferred_target && user_lazy.as_deref() != Some(OsStr::new("0")) && (auto_lto || profile_lto) {
                if profile.eager_all || (!install_bins && publishes_rlib(parsed, &tc, &dir, project.as_ref())) {
                    cmd.env("FORGE_LAZY_LIBS", "0");
                } else {
                    if profile_lto && user_lazy.is_none() {
                        cmd.env("FORGE_LAZY_LIBS", "1");
                    }
                    if !profile.eager_crates.is_empty() {
                        cmd.env("__FORGE_EAGER_CRATES", profile.eager_crates.join(","));
                    }
                }
            }
            if panic != "abort" || kind == Kind::Tests || parsed.unwind {
                cmd.env("__FORGE_UNWIND", "1");
            } else {
                cmd.env_remove("__FORGE_UNWIND");
            }
            let hash = backend_digest(&plugin).unwrap_or_default();
            let backend_id = format!("forge:{hash}");
            cmd.env("__FORGE_BACKEND", &plugin).env("__FORGE_BACKEND_ID", &backend_id);
            if !tc.nightly() {
                cmd.env("__FORGE_RUSTC_BOOTSTRAP", "1");
            } else {
                cmd.env_remove("__FORGE_RUSTC_BOOTSTRAP");
            }
            // Host code is compiled for the machine that builds: the one
            // the plugin runs on (`choose_backend` checked the toolchain's).
            if host_macros && HOST_MACRO_HOST {
                let state = (store_root.clone(), rustc_id.clone(), backend_id);
                cmd.env("__FORGE_HOST_MACROS", crate::wrapper::host_generation(&state.0, &state.1, &state.2));
                host_state = Some(state);
            } else if host_macros {
                note("--host-macros needs an Apple Arm64 or Linux (glibc, Arm64/x64) host: proc-macros and host libraries are compiled with LLVM");
            }
            // Invalidate any plain-Cargo LLVM target codegen fingerprints in
            // this profile directory so Forge compiles target units instead of
            // silently reusing LLVM artifacts, without touching `check` `.rmeta`,
            // build scripts, or host proc-macro fingerprints.
            if !elsewhere || temp_target.is_none() {
                refresh_after_build = invalidate_plain_cargo_fingerprints(
                    parsed,
                    &cwd,
                    &dir,
                    &tc,
                    manifest.as_deref(),
                    &targets,
                    host_state.is_some(),
                );
            }
            if let Some(doc_flags) = doc_flags {
                match doc_flags {
                    Some((flags, added_backend)) => {
                        let mut forward_flags = true;
                        if added_backend && rustdoc.is_file() {
                            cmd.env("__FORGE_RUSTDOC_BACKEND_FLAG", format!("-Zcodegen-backend={}", plugin.display()));
                        }
                        if added_backend && wasm_target {
                            // LLVM doc tests need the native objects even
                            // when some libraries were built with panic=abort.
                            cmd.env("FORGE_LAZY_LIBS", "0");
                            match &rustdoc_wrapper {
                                Some(exe) => {
                                    cmd.env("RUSTDOC", exe).env("__FORGE_RUSTDOC", &rustdoc);
                                }
                                None => forward_flags = false,
                            }
                        }
                        // Another backend's doc tests link the libraries'
                        // own objects.
                        if doctest_backend(&flags) != Some(plugin.to_string_lossy().as_ref()) {
                            cmd.env("FORGE_LAZY_LIBS", "0");
                        }
                        if forward_flags {
                            cmd.env("CARGO_ENCODED_RUSTDOCFLAGS", flags);
                        }
                    }
                    None => {
                        // They link the libraries' own objects.
                        cmd.env("FORGE_LAZY_LIBS", "0");
                    }
                }
            }
            if !install_bins && std::env::var("FORGE_BUILD_STD").is_ok_and(|v| !v.is_empty() && v != "0") {
                match build_std_args(parsed, &tc, &targets) {
                    Ok(args) => cargo_args = args,
                    Err(why) => note(&format!("FORGE_BUILD_STD: {why}: linking the toolchain's std")),
                }
            }
        }
        Err(llvm) => {
            if strict && let Some(error) = whole_build_refusal(&llvm) {
                return refuse(vec![error], link_tools, tc.version);
            }
            match &llvm {
                Llvm::NoCode => {}
                Llvm::Expected(why) => note(&format!("compiling with LLVM: {why}")),
                // Even with --quiet.
                Llvm::Broken(why) => {
                    eprintln!("{}", broken_warning(why));
                    broken = true;
                }
            }
            cmd.env_remove("__FORGE_BACKEND").env_remove("__FORGE_BACKEND_ID").env_remove("__FORGE_RUSTC_BOOTSTRAP");
        }
    }
    if jobs.forward {
        // Right after the subcommand: what follows can be the program's.
        let at = parsed.subcommand_at + 1;
        cargo_args.splice(at..at, ["-j".to_string(), jobs.count.to_string()]);
    }
    cmd.args(&cargo_args);
    // Workspace crates are shared between checkouts (see `wrapper.rs`,
    // "Workspace crates"). Cargo's dev builds are incremental, and the
    // store takes none of those: the first build of a target directory has
    // no incremental cache to lose, so the wrapper does without one there.
    cmd.env_remove("__FORGE_WORKSPACE_ROOT")
        .env_remove("__FORGE_COLD_TARGET")
        .env_remove("__FORGE_RELOCATE")
        .env_remove("__FORGE_ALLOW_UNSTABLE_REMAP");
    let relocate = cfg!(unix) && !elsewhere && std::env::var("FORGE_RELOCATE_WORKSPACE").map_or(true, |v| v != "0");
    if relocate {
        // What rustc writes depends on it: cargo must compile again when it
        // changes (see `compilation_config`).
        cmd.env("__FORGE_RELOCATE", "1");
    }
    let mut seeded_markers = Vec::new();
    if relocate && !parsed.no_store {
        let start = parsed.project.as_ref().map_or_else(|| cwd.clone(), |p| cwd.join(p));
        if let Some(root) = workspace_root(&start) {
            let builds = matches!(parsed.subcommand.as_deref(), Some("build" | "b" | "run" | "r" | "test" | "t"));
            let chosen = ["CARGO_INCREMENTAL", "CARGO_BUILD_INCREMENTAL"].iter().any(|v| std::env::var_os(v).is_some());
            if builds && !chosen && cold_target(parsed, &cwd, &root) {
                cmd.env("__FORGE_COLD_TARGET", "1");
                seeded_markers = seeded_markers_to_clear(parsed, &cwd, &root);
            }
            if !crate::wrapper::rustc_bootstrap_disabled() {
                cmd.env("__FORGE_ALLOW_UNSTABLE_REMAP", "1");
            }
            cmd.env("__FORGE_WORKSPACE_ROOT", root);
        }
    }
    // rustc's parallel frontend (nightly). Measured on cold release builds:
    // 19-26% less wall time for 13-24% more CPU with 4 threads, which is why
    // only `max` has 4 (see `power.rs`). rustc takes the extra threads from
    // its jobserver, so the machine is not oversubscribed.
    let asked = std::env::var("FORGE_THREADS").is_ok_and(|v| !v.is_empty());
    let allow_nightly_flags = tc.nightly() && !crate::wrapper::rustc_bootstrap_disabled();
    for (name, threads) in [("__FORGE_THREADS", budget.threads), ("__FORGE_LLVM_THREADS", budget.llvm_threads)] {
        match frontend_threads(threads, asked, broken).filter(|_| allow_nightly_flags) {
            Some(threads) => cmd.env(name, threads.to_string()),
            None => cmd.env_remove(name),
        };
    }
    // Every build of the machine shares its cores. A number of jobs the user
    // asked for is theirs to have, if it is more than the mode's.
    let scheduled = if std::env::var("FORGE_SCHEDULER").is_ok_and(|v| v == "0") {
        None
    } else {
        scheduler::Build::start(&store::forge_home().join("scheduler"), budget.jobs.max(jobs.count), jobs.count)
            .map(|build| build.with_jobserver(power::inherited_jobserver(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))))
            .ok()
    };
    match &scheduled {
        Some(build) => build.configure(&mut cmd),
        None => scheduler::disable(&mut cmd),
    }
    // The programs `run`, `test` and `bench` start are the user's: there,
    // only the compilers are clamped, by the wrapper.
    let clamp = budget.background && power::can_clamp();
    let runs_programs = matches!(parsed.subcommand.as_deref(), Some("run" | "r" | "test" | "t" | "bench"));
    cmd.env_remove("__FORGE_CLAMP");
    if clamp && runs_programs {
        cmd.env("__FORGE_CLAMP", "1");
    }
    if std::env::var_os("FORGE_VERBOSE").is_some() {
        note(&format!("{} jobs, {} front-end thread(s){}", jobs.count, frontend_threads(budget.threads, asked, broken).unwrap_or(1), if clamp { ", utility QoS" } else { "" }));
    }
    // A unit LLVM links was found here by an earlier build (see below):
    // the libraries keep their native code.
    let note_dir = fs::canonicalize(&project_dir).unwrap_or_else(|_| project_dir.clone());
    let eager_note = eager_note_path(&cmd, &store_root, &note_dir);
    if eager_note.as_ref().is_some_and(|p| p.exists()) && std::env::var_os("FORGE_LAZY_LIBS").is_none() {
        cmd.env("FORGE_LAZY_LIBS", "0");
    }
    let config = config_id(&cmd);
    cmd.env("__FORGE_CONFIG_ID", config);
    match std::env::current_exe() {
        Ok(exe) => {
            if !parsed.quiet && let Some(other) = configured_rustc_wrapper(parsed, &tc) {
                note(&wrapper_override_note(&other, parsed.no_store, &store_root, native_cache_root.as_deref()));
            }
            if kind == Kind::Tests && rustdoc.exists() {
                cmd.env("RUSTDOC", &exe).env("__FORGE_RUSTDOC", &rustdoc);
            }
            cmd.env("RUSTC_WRAPPER", exe).env("__FORGE_WRAPPER", "1");
            cmd.env("__FORGE_STORE", &store_root);
            if let Some(path) = session {
                cmd.env("__FORGE_SESSION", path);
            } else {
                cmd.env_remove("__FORGE_SESSION");
            }
            if parsed.no_store {
                cmd.env("__FORGE_NO_STORE", "1");
            }
            // The wrapper's own switch: rustc and the plugin never see it.
            cmd.env_remove("FORGE_EXPLAIN_MISSES");
            if explain_misses(parsed) {
                cmd.env("__FORGE_EXPLAIN", "1");
            } else {
                cmd.env_remove("__FORGE_EXPLAIN");
            }
        }
        Err(e) => note(&format!("cannot find my own path ({e}): building without the store or the Forge backend")),
    }
    // A crate the Forge backend cannot compile yet fails the build once; the
    // wrapper records it, and cargo is run again with LLVM for that crate.
    let mut stdout = String::new();
    let mut spawn = |cmd: &mut Command| -> std::io::Result<std::process::ExitStatus> {
        let mut clamped = None;
        let cmd = if clamp && !runs_programs { clamped.insert(power::clamped(cmd)) } else { cmd };
        if install_bins {
            cmd.stdout(Stdio::piped());
        }
        let mut cargo = scheduler::Build::spawn(scheduled.as_ref(), cmd)?;
        stdout.clear();
        let read = cargo.child.stdout.take().map(|mut out| out.read_to_string(&mut stdout));
        let status = cargo.child.wait()?;
        read.transpose().map(|_| status)
    };
    let mut status = spawn(&mut cmd);
    let mut fallbacks = 0;
    let mut warned: Vec<String> = Vec::new();
    let mut log = read_log();
    let mut eager = false;
    for _ in 0..100 {
        let new: Vec<&str> = log.lines().filter(|l| l.starts_with("fallback\t")).skip(fallbacks).collect();
        // A unit LLVM links needs the native code of its dependencies
        // (the wrapper's `Invocation::deferred_side`): once, the build
        // goes on with the libraries compiled whole, and the next builds
        // of this directory start that way.
        let persist_eager = log.lines().any(|l| l.starts_with("eager\t"));
        let wants_eager = !eager && (persist_eager || log.lines().any(|l| l.starts_with("repair\t")));
        if (new.is_empty() && !wants_eager) || status.as_ref().is_ok_and(|s| s.success()) {
            break;
        }
        if wants_eager {
            eager = true;
            cmd.env("FORGE_LAZY_LIBS", "0");
            if persist_eager && let Some(p) = &eager_note {
                let _ = p.parent().map(fs::create_dir_all);
                let _ = fs::write(p, b"");
            }
            let config = config_id(&cmd);
            cmd.env("__FORGE_CONFIG_ID", config);
        }
        for line in &new {
            let f: Vec<&str> = line.split('\t').collect();
            eprintln!("{}", fallback_warning(f[1], f.get(4).unwrap_or(&""), false));
            warned.push(f[1].to_string());
        }
        fallbacks += new.len();
        // Host code that went back to LLVM did compile: cargo only
        // compiles it again under another configuration id.
        if let Some((store, rustc_id, backend_id)) = &host_state {
            cmd.env("__FORGE_HOST_MACROS", crate::wrapper::host_generation(store, rustc_id, backend_id));
            let config = config_id(&cmd);
            cmd.env("__FORGE_CONFIG_ID", config);
        }
        status = spawn(&mut cmd);
        log = read_log();
    }
    if status.as_ref().is_ok_and(std::process::ExitStatus::success) {
        for marker in seeded_markers {
            let _ = fs::remove_file(marker);
        }
    }
    // The units an earlier build gave up on are compiled with LLVM without
    // another attempt: say it in every build that has them.
    for line in log.lines().filter(|l| l.starts_with("llvm\t")) {
        let f: Vec<&str> = line.split('\t').collect();
        // A host library that went back to LLVM with a proc-macro: the
        // proc-macro's line says it.
        if f.get(4).is_some_and(|r| r.starts_with(crate::wrapper::HOST_LIB_REASON)) {
            continue;
        }
        if !warned.iter().any(|w| w == f[1]) {
            eprintln!("{}", fallback_warning(f[1], f.get(4).unwrap_or(&""), true));
            warned.push(f[1].to_string());
        }
    }
    // `--no-llvm-fallback`: what the backend failed on, and LLVM did not
    // compile instead, and the units the wrapper stopped before rustc.
    let mut errors: Vec<String> = Vec::new();
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let why = match f[0] {
            "refused" => format!("{}: LLVM would compile it", backend_failure(f[1], f.get(4).unwrap_or(&""))),
            crate::wrapper::REFUSED_UNIT => format!("`{}` {}", f[1], f.get(4).unwrap_or(&"")),
            _ => continue,
        };
        let error = refused_error(&why);
        if !errors.contains(&error) {
            eprintln!("{error}");
            errors.push(error);
        }
    }
    // What `--host-macros` saw and did not act on (see `wrapper.rs`, "Host
    // code"), once per crate.
    if host_state.is_some() {
        let failed = !status.as_ref().is_ok_and(|s| s.success());
        let mut noted: Vec<String> = Vec::new();
        for line in log.lines().filter(|line| line.starts_with("host")) {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() != 5 || noted.iter().any(|n| n == line) {
                continue;
            }
            match f[0] {
                // rustc died once: something else may have killed it.
                "hostretry" => eprintln!("forge: note: rustc {} while compiling `{}`, and compiled it when run again: nothing is blamed", f[4], f[1]),
                // The crate fails the same way whoever compiled its proc-macros.
                "hostclear" => eprintln!(
                    "forge: note: `{}` fails the same way with proc-macros compiled by LLVM: the Forge backend was not to blame, and the fallback is not remembered",
                    f[1]
                ),
                // A proc-macro that panics says what its author made it say,
                // whoever compiled it; a build that fails on one names the
                // option.
                "hostnote" if failed => eprintln!(
                    "forge: note: a proc-macro panicked while compiling `{}`; with --host-macros the Forge backend compiled the proc-macros it can load ({}). If the panic is not the macro's own, build without the option to compare.",
                    f[1], f[4]
                ),
                _ => continue,
            }
            noted.push(line.to_string());
        }
    }
    if status.as_ref().is_ok_and(|s| s.success()) {
        for (profile_dir, inc_host, host_only) in refresh_after_build {
            refresh_plain_cargo_scan_cache(&profile_dir, inc_host, host_only);
        }
    }
    let run = matches!(parsed.subcommand.as_deref(), Some("run" | "r"));
    if std::env::var_os("FORGE_VERBOSE").is_some() {
        // One line per rustc invocation: hit / miss, crate, bytes, ms, detail.
        for line in log.lines() {
            let line = if line.starts_with("explain\t") { crate::explain::readable(line) } else { line.to_owned() };
            eprintln!("forge:   {}", line.replace('\t', " "));
        }
    }
    if !parsed.quiet
        && !run
        && let Some(s) = summarize(&log)
    {
        eprintln!("{s}");
    }
    // Asked for: even with `--quiet` or `run`.
    if explain_misses(parsed)
        && let Some(why) = crate::explain::summary(&log)
    {
        eprintln!("{why}");
    }
    if !parsed.quiet
        && !run
        && let Some(note) = exdev_note(&log)
    {
        eprintln!("{note}");
    }
    if !parsed.quiet
        && !run
        && let Some(note) = s3_note(&log)
    {
        eprintln!("{note}");
    }
    if !parsed.no_store && compiled_anything(&log) {
        collect_after_build(&store_root);
    }
    if let Some(path) = session {
        let _ = fs::remove_file(path);
        let _ = fs::remove_file(crate::s3::breaker_file(path));
        let _ = fs::remove_dir_all(crate::wrapper::memo_dir(path));
    }
    link_tools.remove();
    drop(scheduled);
    // The store keeps what was compiled; dropping the directory removes it.
    drop(temp_target);
    CargoRun { code: finish(status), stdout, rustc_version: tc.version }
}

fn finish(status: std::io::Result<std::process::ExitStatus>) -> i32 {
    match status {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => {
            eprintln!("forge: cannot run cargo: {e}");
            127
        }
    }
}

fn parse_age(s: &str) -> Option<Duration> {
    let s = s.trim();
    let days: f64 = s.strip_suffix('d').unwrap_or(s).parse().ok()?;
    if days.is_sign_negative() {
        return None;
    }
    Duration::try_from_secs_f64(days * 86400.0).ok()
}

fn store_config_usage(to_stderr: bool) {
    let text = "usage:\n  \
        forge store config                                show active store and config file\n  \
        forge store config set <PATH>                     set global store path\n  \
        forge store config set --project [DIR] <PATH>     set store path for a project directory (default: .)\n  \
        forge store config unset [--project [DIR]]        remove global or per-project store override\n  \
        forge store config set --max-size <N[K|M|G]>      after a build, collect a store above this size\n  \
        \x20                                                 in the background to 90% of it (store.max_size)\n  \
        forge store config unset --max-size               stop collecting the store after builds";
    if to_stderr {
        eprintln!("{text}");
    } else {
        println!("{text}");
    }
}

/// Refuses to rewrite `config.toml` while `[store.s3]` has a parse error so
/// `config set`/`unset` never silently drops the user's `[store.s3]` section.
fn check_s3_preservable(cfg: &store::StoreConfig, cfg_file: &Path) -> Result<(), ()> {
    if let Some(why) = &cfg.s3_error {
        eprintln!(
            "forge: cannot update {}: invalid [store.s3] ({why}); fix or remove [store.s3] first",
            cfg_file.display()
        );
        return Err(());
    }
    Ok(())
}

/// Sets (`Some`) or removes `store.max_size` in `config.toml`.
fn update_max_size(home: &Path, cfg_file: &Path, max_size: Option<u64>) -> i32 {
    if !home.is_absolute() {
        eprintln!("forge: cannot update {}: FORGE_HOME ({}) must be an absolute path", cfg_file.display(), home.display());
        return 1;
    }
    let mut cfg = match store::load_trusted_config_strict(home) {
        Ok(Some((_, cfg))) => cfg,
        Ok(None) => store::StoreConfig::default(),
        Err(why) => {
            eprintln!("forge: cannot update {}: {why}", cfg_file.display());
            return 1;
        }
    };
    if max_size.is_none() && cfg.max_size.is_none() {
        println!("no store max_size configured");
        return 0;
    }
    if check_s3_preservable(&cfg, cfg_file).is_err() {
        return 1;
    }
    cfg.max_size = max_size;
    if let Err(e) = store::save_store_config(home, &cfg) {
        eprintln!("forge: cannot write {}: {e}", cfg_file.display());
        return 1;
    }
    match max_size {
        Some(bytes) => println!("store max_size set to {} ({}): builds collect the store in the background above it", store::format_size(bytes), human(bytes)),
        None => println!("removed store max_size"),
    }
    0
}

fn store_config_cmd(args: &[String]) -> i32 {
    let home = store::forge_home();
    let cwd = std::env::current_dir().unwrap_or_default();
    let cfg_file = store::config_path(&home);
    match args.first().map(String::as_str) {
        None => {
            let env_store = std::env::var_os("FORGE_STORE").filter(|s| !s.is_empty());
            let loaded = store::load_trusted_config_strict(&home);
            if let Err(ref why) = loaded {
                eprintln!("forge: warning: {why}");
            } else if let Ok(Some((_, ref cfg))) = loaded
                && let Some(ref why) = cfg.s3_error
            {
                eprintln!("forge: warning: invalid [store.s3] in {}: {why}", cfg_file.display());
            }
            let resolved = if let Some(s) = env_store {
                store::ResolvedStore { path: PathBuf::from(s), source: store::StoreSource::Env }
            } else if let Ok(Some((_, ref cfg))) = loaded {
                store::resolve_from_config(&home, &cwd, cfg)
            } else {
                store::ResolvedStore { path: home.join("store"), source: store::StoreSource::Default }
            };
            println!("store            {}", resolved.path.display());
            println!("source           {}", resolved.source.label());
            match loaded {
                Ok(Some((raw, _))) if raw.trim().is_empty() => {
                    println!("config           {} (empty)", cfg_file.display());
                }
                Ok(Some((raw, _))) => {
                    println!("config           {}", cfg_file.display());
                    println!("\n{}", raw.trim_end());
                }
                Ok(None) => {
                    println!("config           {} (not set)", cfg_file.display());
                }
                Err(_) => {
                    println!("config           {} (ignored)", cfg_file.display());
                }
            }
            0
        }
        Some("-h" | "--help") => {
            store_config_usage(false);
            0
        }
        Some("set") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") {
                store_config_usage(false);
                return 0;
            }
            let max_size = match rest {
                [flag, size] if flag == "--max-size" => Some(size.as_str()),
                [flag] if flag.starts_with("--max-size=") => Some(&flag["--max-size=".len()..]),
                _ => None,
            };
            if let Some(size) = max_size {
                let Some(bytes) = parse_size(size).filter(|&bytes| bytes > 0) else {
                    eprintln!("forge: invalid size `{size}`: expected N[K|M|G] above 0, such as 8G");
                    return 2;
                };
                return update_max_size(&home, &cfg_file, Some(bytes));
            }
            let (project_dir, store_arg) = match rest {
                [path] if !path.starts_with('-') => (None, path.as_str()),
                [flag, path] if flag == "--project" && !path.starts_with('-') => (Some("."), path.as_str()),
                [flag, dir, path] if flag == "--project" && !dir.starts_with('-') && !path.starts_with('-') => {
                    (Some(dir.as_str()), path.as_str())
                }
                [flag, path] if flag.starts_with("--project=") && !path.starts_with('-') => {
                    (Some(&flag["--project=".len()..]), path.as_str())
                }
                [path, flag] if !path.starts_with('-') && flag == "--project" => (Some("."), path.as_str()),
                [path, flag] if !path.starts_with('-') && flag.starts_with("--project=") => {
                    (Some(&flag["--project=".len()..]), path.as_str())
                }
                _ => {
                    store_config_usage(true);
                    return 2;
                }
            };
            if store_arg.trim().is_empty() || project_dir.is_some_and(|d| d.trim().is_empty()) {
                store_config_usage(true);
                return 2;
            }
            if !home.is_absolute() {
                eprintln!(
                    "forge: cannot update {}: FORGE_HOME ({}) must be an absolute path",
                    cfg_file.display(),
                    home.display()
                );
                return 1;
            }
            let mut cfg = match store::load_trusted_config_strict(&home) {
                Ok(Some((_, cfg))) => cfg,
                Ok(None) => store::StoreConfig::default(),
                Err(why) => {
                    eprintln!("forge: cannot update {}: {why}", cfg_file.display());
                    return 1;
                }
            };
            let resolved_store = store::resolve_cli_path(store_arg, &cwd);
            let Some(store_str) = resolved_store.to_str() else {
                eprintln!("forge: store path is not valid UTF-8: {}", resolved_store.display());
                return 1;
            };
            if check_s3_preservable(&cfg, &cfg_file).is_err() {
                return 1;
            }
            if let Some(dir_arg) = project_dir {
                let resolved_dir = store::resolve_cli_path(dir_arg, &cwd);
                let Some(dir_str) = resolved_dir.to_str() else {
                    eprintln!("forge: project path is not valid UTF-8: {}", resolved_dir.display());
                    return 1;
                };
                cfg.projects.retain(|k, _| store::canonicalize_project_key(k, &home) != resolved_dir);
                cfg.projects.insert(dir_str.to_owned(), store_str.to_owned());
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("store for {} set to {}", resolved_dir.display(), resolved_store.display());
            } else {
                cfg.path = Some(store_str.to_owned());
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("global store set to {}", resolved_store.display());
            }
            if std::env::var_os("FORGE_STORE").is_some_and(|v| !v.is_empty()) {
                eprintln!("forge: note: FORGE_STORE is set in the environment and overrides {}", cfg_file.display());
            }
            0
        }
        Some("unset") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") {
                store_config_usage(false);
                return 0;
            }
            if let [flag] = rest
                && flag == "--max-size"
            {
                return update_max_size(&home, &cfg_file, None);
            }
            let project_dir = match rest {
                [] => None,
                [flag] if flag == "--project" => Some("."),
                [flag, dir] if flag == "--project" && !dir.starts_with('-') => Some(dir.as_str()),
                [flag] if flag.starts_with("--project=") => Some(&flag["--project=".len()..]),
                _ => {
                    store_config_usage(true);
                    return 2;
                }
            };
            if project_dir.is_some_and(|d| d.trim().is_empty()) {
                store_config_usage(true);
                return 2;
            }
            let mut cfg = match store::load_trusted_config_strict(&home) {
                Ok(Some((_, cfg))) => cfg,
                Ok(None) => {
                    println!("no store override configured");
                    return 0;
                }
                Err(why) => {
                    eprintln!("forge: cannot update {}: {why}", cfg_file.display());
                    return 1;
                }
            };
            if let Some(dir_arg) = project_dir {
                let resolved_dir = store::resolve_cli_path(dir_arg, &cwd);
                let before = cfg.projects.len();
                cfg.projects.retain(|k, _| store::canonicalize_project_key(k, &home) != resolved_dir);
                if cfg.projects.len() == before {
                    println!("no project store override configured for {}", resolved_dir.display());
                    return 0;
                }
                if check_s3_preservable(&cfg, &cfg_file).is_err() {
                    return 1;
                }
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("removed project store override for {}", resolved_dir.display());
            } else {
                if cfg.path.take().is_none() {
                    println!("no global store override configured");
                    return 0;
                }
                if check_s3_preservable(&cfg, &cfg_file).is_err() {
                    return 1;
                }
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("removed global store override");
            }
            0
        }
        Some(_) => {
            store_config_usage(true);
            2
        }
    }
}

fn store_s3_cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("-h" | "--help") => {
            println!("usage: forge store s3 check");
            return 0;
        }
        Some("check") if args.len() == 1 => {}
        Some("check") => {
            eprintln!("usage: forge store s3 check");
            return 2;
        }
        _ => {
            eprintln!("usage: forge store s3 check");
            return 2;
        }
    }
    let home = store::forge_home();
    let cfg = match crate::s3::resolve_active_config(&home) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => {
            eprintln!(
                "forge: no S3 remote cache configured (set `[store.s3]` in {} or FORGE_STORE_S3_BUCKET)",
                store::config_path(&home).display()
            );
            return 1;
        }
        Err(e) => {
            eprintln!("forge: invalid S3 remote cache config: {e}");
            return 1;
        }
    };
    let endpoint_label = match &cfg.endpoint_raw {
        Some(ep) => ep.as_str(),
        None => "AWS S3 (default)",
    };
    let style = if cfg.path_style { "path-style" } else { "virtual-hosted" };
    let mode = if !cfg.is_read_only() {
        "read-write"
    } else if cfg.read_only_configured {
        "read-only (configured)"
    } else {
        "read-only (no credentials)"
    };
    let creds = cfg.auth.describe();
    println!("bucket           {}", cfg.bucket);
    println!("region           {}", cfg.region);
    println!("endpoint         {endpoint_label}");
    println!("style            {style}");
    println!("prefix           {}", cfg.prefix.as_deref().unwrap_or("(none)"));
    println!("mode             {mode}");
    println!("credentials      {creds}");
    println!("timeout          {}s", cfg.timeout_secs);

    let client = crate::s3::S3Client::new(cfg);
    match client.check_bucket() {
        Ok(code @ 200..=299) => {
            let readiness = if !client.is_read_only() {
                "read-write ready"
            } else {
                "read-only ready (writes disabled)"
            };
            println!("connection       ok (HTTP {code}; {readiness})");
            match client.head_missing_probe() {
                Ok(404) => {
                    println!("missing-key      ok (HTTP 404; s3:ListBucket confirmed)");
                    0
                }
                Ok(403) => {
                    eprintln!(
                        "forge: warning: S3 HEAD on missing key returned HTTP 403 instead of 404 (grant `s3:ListBucket` on this bucket/prefix so cache misses return 404 rather than 403)"
                    );
                    1
                }
                Ok(probe_code @ 200..=299) => {
                    println!("missing-key      ok (HTTP {probe_code})");
                    0
                }
                Ok(probe_code) => {
                    eprintln!(
                        "forge: warning: S3 HEAD on missing key returned unexpected HTTP {probe_code}"
                    );
                    1
                }
                Err(e) => {
                    eprintln!("forge: warning: S3 missing-key probe failed: {e}");
                    1
                }
            }
        }
        Ok(401) => {
            eprintln!("forge: S3 bucket check returned HTTP 401 Unauthorized (check credentials)");
            1
        }
        Ok(403) => {
            eprintln!(
                "forge: S3 bucket check returned HTTP 403 Forbidden (check credentials, region, or s3:ListBucket permission)"
            );
            1
        }
        Ok(404) => {
            eprintln!("forge: S3 bucket check returned HTTP 404 Not Found (bucket does not exist)");
            1
        }
        Ok(code @ (301 | 307)) => {
            eprintln!(
                "forge: S3 bucket check returned HTTP {code} redirect (check region or custom endpoint)"
            );
            1
        }
        Ok(code) => {
            eprintln!("forge: S3 bucket check returned HTTP {code}");
            1
        }
        Err(e) => {
            eprintln!("forge: S3 connectivity check failed: {e}");
            1
        }
    }
}

/// `forge store status | gc | verify | explain | path | config | s3 check`.
pub fn store_cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("-h" | "--help") => {
            println!(
                "usage: forge store status | gc [--older-than DAYS] [--max-size N[K|M|G]] [--all] | verify [--dry-run] | path | config [set [--project [DIR]] PATH | unset [--project [DIR]] | set --max-size N[K|M|G] | unset --max-size] | s3 check"
            );
            println!("       forge store explain PACKAGE[@VERSION]   {}", crate::explain::STORE_EXPLAIN_HELP);
            return 0;
        }
        Some("config") => return store_config_cmd(&args[1..]),
        Some("s3") => return store_s3_cmd(&args[1..]),
        // These take nothing: a typo'd option must not run them.
        Some(cmd @ ("status" | "path")) if args.len() > 1 => {
            eprintln!("usage: forge store {cmd}");
            return 2;
        }
        _ => {}
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    let resolved = Store::resolve_root(&cwd);
    let root = resolved.path;
    let open = || Store::open(&root).map_err(|e| eprintln!("forge: cannot open the store at {}: {e}", root.display()));
    match args.first().map(String::as_str) {
        Some("path") => println!("{}", root.display()),
        Some("explain") => {
            let usage = format!("usage: forge store explain PACKAGE[@VERSION]   {}", crate::explain::STORE_EXPLAIN_HELP);
            let spec = match &args[1..] {
                [flag] if flag == "-h" || flag == "--help" => {
                    println!("{usage}");
                    return 0;
                }
                [spec] if !spec.starts_with('-') => spec,
                _ => {
                    eprintln!("{usage}");
                    return 2;
                }
            };
            let (package, version) = match spec.split_once('@') {
                Some((package, version)) => (package, Some(version)),
                None => (spec.as_str(), None),
            };
            let records: Vec<_> = Store::new(&root)
                .key_records(package, usize::MAX)
                .into_iter()
                .filter_map(|(_, time, text)| Some((time, crate::explain::KeyRecord::parse(&text)?)))
                .collect();
            print!("{}", crate::explain::report(package, version, &records));
        }
        Some("status") | None => {
            let Ok(store) = open() else { return 1 };
            let st = store.status();
            println!("store            {} ({})", root.display(), resolved.source.label());
            println!("compiled units   {} ({} of manifests)", st.units, human(st.manifest_bytes));
            println!("files            {} ({})", st.blobs, human(st.blob_bytes));
            if st.quarantine_bytes > 0 {
                println!("quarantined      {} (failed verification; collected with units as old)", human(st.quarantine_bytes));
            }
            if let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&store::forge_home())
                && let Some(max) = cfg.max_size
            {
                println!("max size         {} (store.max_size: collected in the background after builds)", human(max));
            }
            println!("reused           {} times, {:.1} s of rustc skipped", st.hits, st.hit_ms as f64 / 1000.0);
            println!("space saved      {} cloned into target dirs instead of rebuilt and stored again", human(st.hit_bytes_cloned));
            if st.hit_bytes_hardlinked > 0 {
                println!("                 {} hardlinked (read-only) into target dirs", human(st.hit_bytes_hardlinked));
            }
            if st.hit_bytes_copied > 0 {
                println!("                 {} copied (the filesystem cannot clone, or the store is on another volume)", human(st.hit_bytes_copied));
            }
            println!("                 {} of the store shares its blocks with the target dir that built it", human(st.put_bytes_cloned));
            #[cfg(unix)]
            let native_legacy_bytes = {
                let native = Store::new(&crate::native_objects::default_root()).status();
                println!(
                    "C/C++ objects    {} ({}), reused {} times, {:.1} s of compilation skipped",
                    native.units, human(native.bytes()), native.hits, native.hit_ms as f64 / 1000.0
                );
                native.legacy_bytes
            };
            #[cfg(not(unix))]
            let native_legacy_bytes = 0;
            let legacy_bytes = st.legacy_bytes + native_legacy_bytes;
            if legacy_bytes > 0 {
                println!("legacy v1        {} left by an older Forge (`forge store gc` removes it)", human(legacy_bytes));
            }
            match crate::s3::resolve_active_config(&store::forge_home()) {
                Ok(Some(s3)) => {
                    let ep = s3.endpoint_raw.as_deref().unwrap_or("AWS S3");
                    let mode = if s3.is_read_only() { "read-only" } else { "read-write" };
                    let creds = if s3.has_credentials() { "yes" } else { "no" };
                    println!(
                        "remote S3        {} (region {}, {}, {}, credentials: {})",
                        s3.display_uri(),
                        s3.region,
                        ep,
                        mode,
                        creds
                    );
                }
                Ok(None) => {}
                Err(why) => {
                    println!("remote S3        invalid config ({why})");
                }
            }
            if st.s3_hits + st.s3_misses + st.s3_puts + st.s3_errors > 0 {
                println!(
                    "remote stats     {} hits ({}), {} misses, {} uploaded ({}), {} errors",
                    st.s3_hits,
                    human(st.s3_hit_bytes),
                    st.s3_misses,
                    st.s3_puts,
                    human(st.s3_put_bytes),
                    st.s3_errors
                );
            }
            let target = project_target_dir(&cwd);
            if store::link_mode() != store::LinkMode::Copy && store::different_filesystems(&root, &target) {
                println!(
                    "note             store and {} are on different filesystems; reflinks disabled",
                    target.display()
                );
                println!("                 move the store with `forge store config set --project <path>`");
            }
        }
        // What a build starts in the background when `store.max_size` is
        // set (see `collect_after_build`). It waits for nothing: a build
        // storing a unit, or another collection, and it leaves.
        Some("gc") if args[1..] == ["--auto"] => {
            let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&store::forge_home()) else { return 0 };
            let Some(max) = cfg.max_size else { return 0 };
            for root in auto_gc_roots(&root) {
                if let Err(e) = Store::new(&root).auto_gc(max) {
                    eprintln!("forge: cannot collect the store at {}: {e}", root.display());
                    return 1;
                }
            }
        }
        Some("gc") => {
            let mut opts = GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false };
            let mut it = args[1..].iter();
            while let Some(a) = it.next() {
                let ok = match a.as_str() {
                    "--all" => {
                        opts.all = true;
                        true
                    }
                    "--older-than" => it.next().and_then(|s| parse_age(s)).map(|age| opts.older_than = Some(age)).is_some(),
                    "--max-size" => it.next().and_then(|s| parse_size(s)).map(|b| opts.max_bytes = Some(b)).is_some(),
                    flag if flag.starts_with("--max-size=") => {
                        parse_size(&flag["--max-size=".len()..]).map(|b| opts.max_bytes = Some(b)).is_some()
                    }
                    _ => false,
                };
                if !ok {
                    eprintln!("usage: forge store gc [--older-than DAYS] [--max-size N[K|M|G]] [--all]");
                    return 2;
                }
            }
            // Without `--max-size`, the configured `store.max_size` bounds it.
            if opts.max_bytes.is_none()
                && let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&store::forge_home())
            {
                opts.max_bytes = cfg.max_size;
            }
            let Ok(store) = open() else { return 1 };
            let r = match store.gc(&opts) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("forge: cannot collect the store at {}: {e}", root.display());
                    return 1;
                }
            };
            println!(
                "removed {} units and {} files ({}); {} units left ({})",
                r.units_removed,
                r.blobs_removed,
                human(r.bytes_freed),
                r.units_kept,
                human(r.bytes_left)
            );
            #[cfg(unix)]
            {
                let native = crate::native_objects::default_root();
                let r = match Store::new(&native).gc(&opts) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("forge: cannot collect the C/C++ object cache at {}: {e}", native.display());
                        return 1;
                    }
                };
                println!("removed {} C/C++ objects ({}); {} left ({})", r.units_removed, human(r.bytes_freed), r.units_kept, human(r.bytes_left));
            }
        }
        Some("verify") => {
            let dry_run = match &args[1..] {
                [] => false,
                [flag] if flag == "--dry-run" => true,
                _ => {
                    eprintln!("usage: forge store verify [--dry-run]");
                    return 2;
                }
            };
            let stores = vec![("store", root.clone())];
            #[cfg(unix)]
            let stores = [stores, vec![("C/C++ objects", crate::native_objects::default_root())]].concat();
            let (mut problems, mut moved, mut gone, mut left) = (0, 0, 0, 0);
            for (what, root) in stores {
                // A version dir that is a link (even a dangling one) is a problem
                // `verify` reports, not an empty store. Only skip NotFound;
                // permission or I/O errors must fail the audit.
                let version_dir = root.join(store::STORE_VERSION);
                match fs::symlink_metadata(&version_dir) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        eprintln!("forge: cannot inspect {}: {e}", version_dir.display());
                        problems += 1;
                        continue;
                    }
                    Ok(_) => {}
                }
                let r = Store::new(&root).verify(dry_run);
                for line in &r.problems {
                    eprintln!("forge: {line}");
                }
                problems += r.problems.len();
                moved += r.quarantined;
                gone += r.vanished;
                left += r.not_moved;
                println!(
                    "{what:<16} {}: {} files verified, {} damaged; {} units verified, {} damaged; {} quarantined",
                    root.display(), r.blobs_ok, r.blobs_bad, r.units_ok, r.units_bad, r.quarantined
                );
            }
            if problems > 0 {
                if dry_run {
                    eprintln!("forge: {problems} problem(s) found; run `forge store verify` to quarantine them");
                } else {
                    let mut summary = format!("forge: {problems} problem(s) found: {moved} moved to the quarantine");
                    if gone > 0 {
                        summary += &format!(", {gone} already gone");
                    }
                    if left > 0 {
                        summary += &format!(", {left} left in place (see above)");
                    }
                    eprintln!("{summary}; affected units will be rebuilt");
                }
                return 1;
            }

        }
        Some(other) => {
            eprintln!("forge store: unknown command `{other}` (status, gc, verify, path, config, s3)");
            return 2;
        }
    }
    0
}

/// `forge du [DIR]...`: what a directory really costs on disk, given that
/// cloned files share their blocks with the store.
pub fn du_cmd(args: &[String]) -> i32 {
    fn walk(dir: &Path, seen: &mut HashSet<(u64, u64)>, total: &mut (u64, u64, bool)) {
        // Windows has no inode to tell hard links apart.
        #[cfg(not(unix))]
        let _ = &seen;
        let Ok(rd) = fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let Ok(md) = fs::symlink_metadata(e.path()) else { continue };
            if md.is_dir() {
                walk(&e.path(), seen, total);
            } else if md.is_file() {
                #[cfg(unix)]
                if !seen.insert((md.dev(), md.ino())) { continue; }
                #[cfg(windows)]
                let allocated = md.len();
                #[cfg(unix)]
                let allocated = md.blocks() * 512;
                total.0 += allocated;
                match store::private_size(&e.path()) {
                    Some(p) => total.1 += p.min(allocated),
                    None => {
                        total.1 += allocated;
                        total.2 = true;
                    }
                }
            }
        }
    }
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("usage: forge du [DIR]...");
        return 0;
    }
    if let Some(opt) = args.iter().find(|a| a.starts_with('-')) {
        eprintln!("forge du: unknown option {opt}\nusage: forge du [DIR]...");
        return 2;
    }
    let dirs: Vec<PathBuf> = if args.is_empty() { vec![PathBuf::from("target")] } else { args.iter().map(PathBuf::from).collect() };
    // A mistyped or missing directory is not an empty one.
    if let Some(dir) = dirs.iter().find(|d| !d.is_dir()) {
        eprintln!("forge du: {} is not a directory", dir.display());
        return 1;
    }
    for dir in dirs {
        let mut total = (0, 0, false);
        walk(&dir, &mut HashSet::new(), &mut total);
        #[cfg(windows)]
        println!("{}: {} across files", dir.display(), human(total.0));
        #[cfg(unix)]
        println!("{}: {} allocated across files, {} shared with clones, {} exclusive to individual files", dir.display(), human(total.0), human(total.0 - total.1), human(total.1));
        #[cfg(unix)]
        if total.2 {
            println!("  (this filesystem does not report shared blocks)");
        }
    }
    0
}

fn sanitize_slot(name: &str) -> Option<String> {
    let valid = !name.is_empty()
        && !name.starts_with(['-', '.'])
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'));
    valid.then(|| name.to_owned())
}

/// Where inside `backend_dir` to install a plugin built for `tc`. Keeps
/// `$FORGE_HOME/backend/<PLUGIN>` as the primary slot, and places additional
/// plugins for other toolchains in `$FORGE_HOME/backend/<toolchain>/<PLUGIN>`.
fn plugin_dest(backend_dir: &Path, source: &Path, tc: &Toolchain) -> PathBuf {
    if source.starts_with(backend_dir) {
        return source.to_path_buf();
    }
    let top = backend_dir.join(PLUGIN);
    // A plugin for another machine is not kept: nothing here can load it.
    let top_is_other = top.is_file()
        && !Marker::read(&top).is_some_and(|m| m.built_for(tc) || m.foreign())
        && plugin_driver(&top).is_some_and(|d| !tc.has_driver(&d));
    if !top_is_other {
        return top;
    }
    // Reuse an existing per-toolchain slot if one already holds this toolchain.
    for existing in installed_plugins(backend_dir).into_iter().skip(1) {
        if plugin_mismatch(&existing, tc).is_none() || Marker::read(&existing).is_some_and(|m| m.built_for(tc)) {
            return existing;
        }
    }
    let slot = tc
        .pinned_name()
        .or_else(|| tc.name())
        .or_else(|| tc.release().map(str::to_owned))
        .and_then(|s| sanitize_slot(&s))
        .unwrap_or_else(|| "extra".to_owned());
    backend_dir.join(slot).join(PLUGIN)
}

/// `forge setup [--backend PATH]...`: installs the plugin(s) (and this binary)
/// under `~/.forge`, and records the toolchain each plugin was built for.
pub fn setup_cmd(args: &[String]) -> i32 {
    let mut explicit = Vec::new();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if arg == "--backend" {
            let Some(path) = it.next() else {
                eprintln!("usage: forge setup [--backend PATH/{PLUGIN}]");
                return 2;
            };
            explicit.push(PathBuf::from(path));
        } else if let Some(path) = arg.strip_prefix("--backend=") {
            explicit.push(PathBuf::from(path));
        } else if arg == "-h" || arg == "--help" {
            println!("usage: forge setup [--backend PATH/{PLUGIN}]");
            return 0;
        } else {
            eprintln!("usage: forge setup [--backend PATH/{PLUGIN}]");
            return 2;
        }
    }
    let is_explicit = !explicit.is_empty();
    let plugins = if is_explicit { explicit } else { find_plugins() };
    if plugins.is_empty() {
        eprintln!("forge: {PLUGIN} not found. Build it in Forge's checkout with\n  cargo build --release -p rustc_codegen_forge\nand pass --backend <path>.");
        return 1;
    }
    // Validate every source plugin up front before touching FORGE_HOME.
    let mut sources = Vec::with_capacity(plugins.len());
    for plugin in &plugins {
        let checked = match trusted_plugin(plugin) {
            Ok(checked) => checked,
            Err(why) => {
                if !allow_untrusted_plugin() {
                    eprintln!("forge: {why}: not installing it (set FORGE_ALLOW_UNTRUSTED_BACKEND=1 to install it anyway)");
                    return 1;
                }
                eprintln!("forge: warning: {why}; installing it because FORGE_ALLOW_UNTRUSTED_BACKEND is set");
                plugin.clone()
            }
        };
        sources.push((plugin.clone(), checked));
    }
    // Where it goes must be no one else's to change either: builds load
    // whatever is there. Checked before anything is written, and we write
    // through the resolved trusted directories rather than the raw paths.
    let home = store::forge_home();
    let check_dest = |dir: PathBuf| -> Result<PathBuf, i32> {
        if let Err(e) = store::create_private_dir_all(&dir) {
            eprintln!("forge: setup failed: {}: {e}", dir.display());
            return Err(1);
        }
        match trusted_dir(&dir) {
            Ok(resolved) => Ok(resolved),
            Err(why) => {
                eprintln!(
                    "forge: {} is untrusted: {why}: not installing there (make it private to you, e.g. `chmod 700 {}`, or choose another FORGE_HOME)",
                    dir.display(), dir.display()
                );
                Err(1)
            }
        }
    };
    let Ok(backend_dir) = check_dest(home.join("backend")) else { return 1 };
    let Ok(bin_dir) = check_dest(home.join("bin")) else { return 1 };

    let mut resolved = Vec::new();
    let mut skipped: Vec<(PathBuf, String)> = Vec::new();
    // Installed plugins built for another machine: no rustc here loads them,
    // and their marker must not be written again (over a new plugin in
    // their slot, say).
    let mut foreign: Vec<PathBuf> = Vec::new();
    for (plugin, source) in sources {
        if !is_explicit && Marker::read(&plugin).is_some_and(|m| m.foreign()) {
            foreign.push(plugin);
            continue;
        }
        // What the plugin links against decides: the marker must not name the
        // toolchain of another rustc, whatever is selected here. When a
        // rustc_driver hash is present, prefer a pinned rustup toolchain over
        // a floating `stable`/`nightly` alias with the same driver.
        let mut tc = find_toolchain_for(None, std::slice::from_ref(&plugin), None);
        if let Some(driver) = plugin_driver(&plugin) {
            let matches_driver = tc.as_ref().is_ok_and(|tc| tc.has_driver(&driver));
            let floating = tc.as_ref().ok().and_then(Toolchain::name).is_some_and(|n| matches!(n.as_str(), "stable" | "nightly" | "beta"));
            if !matches_driver || floating {
                match toolchain_with_driver(&rustup_home(), &driver) {
                    Some(found) => tc = Ok(found),
                    None if !matches_driver => {
                        if is_explicit || plugins.len() == 1 {
                            eprintln!("forge: {} was built for a rustc that is not installed ({driver}). Install its toolchain, or build the plugin again.", plugin.display());
                            return 1;
                        }
                        skipped.push((plugin, driver));
                        continue;
                    }
                    None => {}
                }
            }
        }
        let tc = match tc {
            Ok(tc) => tc,
            Err(e) => {
                if is_explicit || plugins.len() == 1 {
                    eprintln!("forge: {e}");
                    return 1;
                }
                skipped.push((plugin, e));
                continue;
            }
        };
        resolved.push((source, tc));
    }
    if resolved.is_empty() {
        // Every reason there is.
        for plugin in &foreign {
            eprintln!("forge: {} was built for another machine. Build the plugin on this one and pass --backend <path>.", plugin.display());
        }
        if let Some((plugin, driver)) = skipped.first() {
            eprintln!("forge: {} was built for a rustc that is not installed ({driver}). Install its toolchain, or build the plugin again.", plugin.display());
        } else if foreign.is_empty() {
            eprintln!("forge: no Rust toolchain found (install rustup, or ensure rustc and cargo are on PATH)");
        }
        return 1;
    }

    let bin = bin_dir.join(format!("forge{}", std::env::consts::EXE_SUFFIX));
    // Where each plugin went, and whether it is a new one (not the plugin
    // already in that slot, installed again in place).
    let mut installed: Vec<(PathBuf, Toolchain, Marker, bool)> = Vec::with_capacity(resolved.len());
    // New plugins whose slot an earlier one took: (plugin, slot).
    let mut shadowed: Vec<(PathBuf, PathBuf)> = Vec::new();
    let same = |a: &Path, b: &Path| a == b || a.canonicalize().is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b));
    for (source, tc) in resolved {
        let marker = Marker { version: tc.version.clone(), toolchain: tc.pinned_name() };
        let dest = plugin_dest(&backend_dir, &source, &tc);
        let new = !same(&source, &dest);
        // Each slot is listed, and has its marker written, once. A new plugin
        // takes the slot of the one installed there; between new plugins,
        // the first found (`find_plugins`' order) keeps it.
        let slot = installed.iter().position(|(d, ..)| same(d, &dest));
        match slot {
            // An installed plugin whose slot a new one took in this run: gone.
            Some(_) if !new => continue,
            Some(i) if installed[i].3 => {
                shadowed.push((source, dest));
                continue;
            }
            _ => {}
        }
        let step = || -> std::io::Result<()> {
            if let Some(parent) = dest.parent() {
                store::create_private_dir_all(parent)?;
            }
            install_binary(&source, &dest)?;

            // Replaced in one go: a build that runs now reads one or the other.
            let tmp = store::temp_sibling(&version_marker(&dest));
            let written = store::create_private_file(&tmp).and_then(|mut f| std::io::Write::write_all(&mut f, marker.to_text().as_bytes()));
            if let Err(e) = written.and_then(|()| fs::rename(&tmp, version_marker(&dest))) {
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
            Ok(())
        };
        if let Err(e) = step() {
            eprintln!("forge: setup failed: {e}");
            return 1;
        }
        match slot {
            Some(i) => installed[i] = (dest, tc, marker, new),
            None => installed.push((dest, tc, marker, new)),
        }
    }
    let bin_step = || -> std::io::Result<()> {
        store::create_private_dir_all(&bin_dir)?;
        install_binary(&std::env::current_exe()?, &bin)
    };
    if let Err(e) = bin_step() {
        eprintln!("forge: setup failed: {e}");
        return 1;
    }
    for (dest, tc, marker, _) in &installed {
        println!("backend    {}\n           for {}", dest.display(), tc.version.lines().next().unwrap_or(""));
        match &marker.toolchain {
            Some(name) if tc.name().as_ref() == Some(name) => println!("toolchain  {name}"),
            // Floating `nightly` or `stable`, for now.
            Some(name) => println!("toolchain  {name}, not installed under that name: `rustup update` would replace it\n           {}", crate::doctor::install_hint(name)),
            None => println!("toolchain  {} (not rustup's)", tc.rustc.display()),
        }
    }
    for (plugin, driver) in &skipped {
        println!("backend    {} (skipped: matching rustc not installed, {driver})", plugin.display());
    }
    for (plugin, dest) in &shadowed {
        println!("backend    {} (skipped: {} has the plugin found before it)", plugin.display(), dest.display());
    }
    // Unless a plugin for this machine took its place.
    for plugin in foreign.iter().filter(|p| !installed.iter().any(|(d, ..)| same(d, p))) {
        println!("backend    {} (skipped: built for another machine)", plugin.display());
    }
    println!("forge      {}", bin.display());
    for check in [crate::doctor::forge_on_path(), crate::doctor::ccache()].into_iter().flatten() {
        println!("{check}");
    }
    println!("store      {}", Store::default_root().display());
    0
}

fn install_binary(source: &Path, dest: &Path) -> std::io::Result<()> {
    if source.canonicalize()? == dest.canonicalize().unwrap_or_default() {
        return Ok(());
    }
    // Into a fresh file beside the destination, renamed over it: a build
    // that runs now loads the old file or the whole new one, and a link
    // planted at the destination is replaced rather than written through.
    let copy = |from: &Path, to: &Path| -> std::io::Result<()> {
        let tmp = store::temp_sibling(to);
        let result = store::copy_new(from, &tmp).and_then(|_| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::metadata(&tmp)?.permissions().mode();
                fs::set_permissions(&tmp, fs::Permissions::from_mode(mode & 0o755))?;
            }
            fs::rename(&tmp, to)
        });
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    };
    copy(source, dest)?;
    // The GNU release package keeps the matching DWARF beside each binary.
    #[cfg(windows)]
    {
        let debug = source.with_added_extension("debug");
        if debug.is_file() {
            copy(&debug, &dest.with_added_extension("debug"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_help_is_not_an_unknown_argument() {
        for help in ["--help", "-h"] {
            assert_eq!(setup_cmd(&[help.to_string()]), 0, "{help}");
        }
        assert_eq!(setup_cmd(&["--bogus".to_string()]), 2);
    }

    /// A Rust-only build has no C/C++ object cache: once the store's
    /// collection has run, the next build starts none, rather than one for
    /// a cache that never gets a `gc.auto`.
    #[test]
    fn a_missing_object_cache_starts_no_collection_on_the_next_build() {
        let dir = store::test_dir("auto-gc-no-object-cache");
        let (store_root, cache) = (dir.join("store"), dir.join("native-cache"));
        Store::open(&store_root).unwrap();
        let roots = [store_root.clone(), cache.clone()];
        assert!(auto_gc_due(&roots), "the first build starts none");
        // What `forge store gc --auto` does with both.
        for root in &roots {
            assert_eq!(Store::new(root).auto_gc(u64::MAX).unwrap(), store::AutoGc::WithinBudget);
        }
        assert!(!cache.exists());
        assert!(!auto_gc_due(&roots), "the second build starts one");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A minimal 64-bit little-endian ELF shared object whose dynamic
    /// section needs `needed`: the string table is in a segment loaded at
    /// another address than its file offset, as in real ones.
    fn fake_elf(needed: &[&str], padding: usize) -> Vec<u8> {
        const VADDR: u64 = 0x10000;
        let phoff = 64usize;
        let strtab = phoff + 2 * 56 + padding;
        let mut strings = vec![0u8];
        let mut offsets = Vec::new();
        for (i, name) in needed.iter().enumerate() {
            // Symbol names first, as a linker writes them.
            strings.extend_from_slice(format!("_ZN4sym{i}rustc_driver-zz\0").as_bytes());
            offsets.push(strings.len() as u64);
            strings.extend_from_slice(name.as_bytes());
            strings.push(0);
        }
        let dynamic = (strtab + strings.len()).next_multiple_of(8);
        let mut entries: Vec<(u64, u64)> = offsets.iter().map(|&o| (1, o)).collect();
        entries.extend([(14, 0), (5, VADDR + strtab as u64), (0, 0)]);
        let end = dynamic + entries.len() * 16;
        let mut data = vec![0u8; end];
        data[..6].copy_from_slice(b"\x7fELF\x02\x01");
        data[0x10..0x12].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        data[0x20..0x28].copy_from_slice(&(phoff as u64).to_le_bytes());
        data[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        data[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        let ph = |data: &mut [u8], at: usize, kind: u32, offset: u64, vaddr: u64, size: u64| {
            data[at..at + 4].copy_from_slice(&kind.to_le_bytes());
            data[at + 0x08..at + 0x10].copy_from_slice(&offset.to_le_bytes());
            data[at + 0x10..at + 0x18].copy_from_slice(&vaddr.to_le_bytes());
            data[at + 0x20..at + 0x28].copy_from_slice(&size.to_le_bytes());
        };
        ph(&mut data, phoff, 1, 0, VADDR, end as u64);
        ph(&mut data, phoff + 56, 2, dynamic as u64, VADDR + dynamic as u64, (entries.len() * 16) as u64);
        data[strtab..strtab + strings.len()].copy_from_slice(&strings);
        for (i, (tag, value)) in entries.iter().enumerate() {
            let at = dynamic + i * 16;
            data[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            data[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        data
    }

    #[test]
    fn the_linux_plugin_is_a_shared_object() {
        assert_eq!(plugin_file_name("linux"), "librustc_codegen_forge.so");
        assert_eq!(plugin_file_name("macos"), "librustc_codegen_forge.dylib");
        assert_eq!(plugin_file_name("windows"), "rustc_codegen_forge.dll");
        assert_eq!(PLUGIN, plugin_file_name(std::env::consts::OS));
        #[cfg(target_os = "linux")]
        assert!(PLUGIN.ends_with(".so"));
    }

    #[test]
    fn elf_plugins_name_their_rustc_driver_in_the_dynamic_section() {
        const DRIVER: &str = "rustc_driver-0123456789abcdef";
        let libs = ["libstd-fedcba9876543210.so", &format!("lib{DRIVER}.so"), "libc.so.6"];
        for padding in [0, 128 << 10] {
            let elf = fake_elf(&libs, padding);
            assert_eq!(elf_needed(&elf), Some(libs.to_vec()));
            // Not the symbol names before it, even past the first 64 KiB.
            assert_eq!(elf_plugin_driver(&elf).as_deref(), Some(DRIVER));
            assert_eq!(scan_plugin_driver(&elf).as_deref(), Some(DRIVER));
        }
        // An ELF plugin without the driver, a truncated one, and Mach-O.
        let without = fake_elf(&["libstd-fedcba9876543210.so", "librustc_driver-xyz.so"], 0);
        assert_eq!(elf_plugin_driver(&without), None);
        let full = fake_elf(&libs, 0);
        for cut in [3, 16, 64, 100, full.len() - 20] {
            assert_eq!(elf_plugin_driver(&full[..cut]), None, "cut at {cut}");
        }
        let mut big_endian = full.clone();
        big_endian[5] = 2;
        assert_eq!(elf_needed(&big_endian), None);
        let macho = b"\xcf\xfa\xed\xfe....@rpath/librustc_driver-0123456789abcdef.dylib\0";
        assert_eq!(elf_needed(macho), None);
        assert_eq!(scan_plugin_driver(macho).as_deref(), Some(DRIVER));
    }

    #[test]
    fn an_elf_plugin_finds_the_toolchain_with_its_driver() {
        let home = store::test_dir("elf-driver");
        let lib = home.join("toolchains/nightly-2026-11-13-x86_64-unknown-linux-gnu/lib");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("librustc_driver-0123456789abcdef.so"), "").unwrap();
        let sysroot = lib.parent().unwrap();
        assert!(has_driver(sysroot, "rustc_driver-0123456789abcdef"));
        assert!(!has_driver(sysroot, "rustc_driver-fedcba9876543210"));
        let elf = fake_elf(&["librustc_driver-0123456789abcdef.so"], 0);
        assert!(has_driver(sysroot, &elf_plugin_driver(&elf).unwrap()));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn only_this_host_s_rustc_loads_the_plugin() {
        assert_eq!(host_mismatch(HOST_TARGET), None);
        let other = if HOST_TARGET == "x86_64-unknown-linux-gnu" { "aarch64-unknown-linux-gnu" } else { "x86_64-unknown-linux-gnu" };
        assert!(host_mismatch(other).unwrap().contains(&format!("requires a {HOST_TARGET} host (host is {other})")));
        for host in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "aarch64-apple-darwin", "x86_64-apple-darwin"] {
            assert!(crate::wrapper::host_supported(host), "{host}");
            assert!(crate::wrapper::supported_target(host), "{host}");
        }
        for host in ["aarch64-unknown-linux-musl", "riscv64gc-unknown-linux-gnu", "i686-unknown-linux-gnu"] {
            assert!(!crate::wrapper::host_supported(host), "{host}");
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        assert_eq!(HOST_TARGET, "x86_64-apple-darwin");
        #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
        assert_eq!(HOST_TARGET, "aarch64-unknown-linux-gnu");
        #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
        assert_eq!(HOST_TARGET, "x86_64-unknown-linux-gnu");
    }

    #[cfg(unix)]
    #[test]
    fn plugins_other_users_could_replace_are_untrusted() {
        use std::os::unix::fs::PermissionsExt;
        let dir = store::test_dir("plugin-trust").canonicalize().unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        let md = fs::metadata(&dir).unwrap();
        let (uid, gid) = (md.uid(), md.gid());
        // The test's group stands for this user's private group.
        let own_group = crate::trust::Writers { euid: uid, groups: vec![0, gid], unmapped: None };
        let check = |path: &Path| resolve_trusted(path, false, &own_group).err();
        let chmod = |path: &Path, mode| fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        chmod(&plugin, 0o644);
        assert_eq!(check(&plugin), None);
        assert_eq!(resolve_trusted(&plugin, false, &own_group), Ok(plugin.clone()));
        if uid != 0 {
            let other = crate::trust::Writers { euid: uid + 1, ..own_group.clone() };
            assert!(resolve_trusted(&plugin, false, &other).unwrap_err().contains("belongs to another user"));
        }
        chmod(&plugin, 0o666);
        assert!(check(&plugin).unwrap().contains("writable by every user"));
        // The user's private group may write; a shared one (macOS's
        // `staff`) or another group may not.
        chmod(&plugin, 0o664);
        assert_eq!(check(&plugin), None);
        assert!(resolve_trusted(&plugin, false, &crate::trust::Writers::strict(uid)).unwrap_err().contains("writable by group"));
        chmod(&plugin, 0o644);
        // A directory above it that everyone can write to, unless it is sticky.
        chmod(&dir, 0o777);
        assert!(check(&plugin).unwrap().contains("the directory"));
        chmod(&dir, 0o1777);
        assert_eq!(check(&plugin), None);
        chmod(&dir, 0o755);
        // A trusted link to a plugin in an open directory, and an open
        // directory holding a link to a trusted plugin.
        let open = dir.join("open");
        fs::create_dir(&open).unwrap();
        chmod(&open, 0o777);
        let elsewhere = open.join(PLUGIN);
        fs::write(&elsewhere, "plugin").unwrap();
        chmod(&elsewhere, 0o644);
        let link = dir.join("link");
        std::os::unix::fs::symlink(&elsewhere, &link).unwrap();
        assert!(check(&link).unwrap().contains("open"));
        fs::remove_file(&elsewhere).unwrap();
        std::os::unix::fs::symlink(&plugin, &elsewhere).unwrap();
        assert!(check(&elsewhere).unwrap().contains("open"));
        // An intermediate link: `dir/via` -> `open/sub`, a directory others
        // could swap, even though the file it reaches is trusted.
        let sub = open.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(PLUGIN), "plugin").unwrap();
        std::os::unix::fs::symlink(&sub, dir.join("via")).unwrap();
        assert!(check(&dir.join("via").join(PLUGIN)).unwrap().contains("open"));
        // A relative link through a trusted directory resolves to the real
        // path, which is what rustc gets.
        chmod(&open, 0o755);
        std::os::unix::fs::symlink(format!("open/../open/sub/{PLUGIN}"), dir.join("relative")).unwrap();
        assert_eq!(resolve_trusted(&dir.join("relative"), false, &own_group), Ok(sub.join(PLUGIN)));
        // What cannot be inspected is not trusted.
        assert!(check(&dir.join("missing")).unwrap().contains("cannot inspect"));
        std::os::unix::fs::symlink("loop", dir.join("loop")).unwrap();
        assert!(check(&dir.join("loop")).unwrap().contains("too many symbolic links"));
        assert!(check(&dir).unwrap().contains("not a regular file"));
        assert_eq!(resolve_trusted(&dir, true, &own_group), Ok(dir.clone()));
        // In a user namespace, the directories above home may belong to
        // the unmapped owner; nothing else may. (This user stands for it.)
        if uid != 0 {
            let above_home = dir.ancestors().skip(1).map(Path::to_path_buf).collect();
            let sandbox = crate::trust::Writers {
                euid: uid + 1,
                unmapped: Some(crate::trust::Unmapped { uid, above_home }),
                ..own_group.clone()
            };
            let err = resolve_trusted(&plugin, false, &sandbox).unwrap_err();
            assert!(err.contains(&format!("the directory {} belongs to another user outside this user namespace", dir.display())), "{err}");
            let above_dir = crate::trust::Writers {
                unmapped: Some(crate::trust::Unmapped { uid, above_home: dir.ancestors().map(Path::to_path_buf).collect() }),
                ..sandbox.clone()
            };
            assert!(resolve_trusted(&plugin, false, &above_dir).unwrap_err().contains(&format!("{} belongs to another user", plugin.display())));
            assert_eq!(resolve_trusted(&dir, true, &above_dir), Ok(dir.clone()));
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// The usual places on this machine pass with the real rules: root's
    /// directories, `/tmp` (a link to `/private/tmp` on macOS), the temporary
    /// directory (under `/var`, a link to `/private/var` on macOS) and home.
    #[cfg(unix)]
    #[test]
    fn standard_directories_are_trusted() {
        let temp = std::env::temp_dir();
        for dir in [Path::new("/"), Path::new("/tmp"), temp.as_path()] {
            assert_eq!(untrusted_dir(dir), None, "{}", dir.display());
        }
        let dir = store::test_dir("plugin-trust-standard");
        // The trust check deliberately rejects group-writable files and directories.
        fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        fs::set_permissions(&plugin, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
        assert_eq!(trusted_plugin(&plugin), Ok(plugin.canonicalize().unwrap()));
        fs::remove_dir_all(dir).unwrap();
        if let Some(home) = std::env::home_dir() {
            // CI homes can be anything; only check one that looks private.
            let writers = crate::trust::Writers::current();
            if fs::metadata(&home).is_ok_and(|md| md.uid() == writers.euid && !writers.others_can_write(md.mode(), md.gid())) {
                assert_eq!(untrusted_dir(&home), None);
            }
        }
    }

    #[test]
    fn plugin_driver_hash_crosses_the_prefix_boundary() {
        const DRIVER: &str = "rustc_driver-0123456789abcdef";
        let mut data = vec![0; (64 << 10) - "rustc_driver-0123456789".len()];
        data.extend_from_slice(DRIVER.as_bytes());
        data.push(0);
        assert_eq!(scan_plugin_driver(&data).as_deref(), Some(DRIVER));
    }

    #[test]
    fn session_files_live_in_a_fresh_private_directory() {
        let (dir, log) = private_session().unwrap();
        let tmp = std::env::temp_dir();
        // Not a guessable name straight in the shared temporary directory.
        assert_ne!(log.parent(), Some(tmp.as_path()));
        assert_eq!(log.parent(), Some(dir.path()));
        for sibling in [crate::wrapper::link_tools_file(&log), crate::wrapper::memo_dir(&log)] {
            assert_eq!(sibling.parent(), Some(dir.path()), "{}", sibling.display());
        }
        #[cfg(unix)]
        assert_eq!(fs::metadata(dir.path()).unwrap().mode() & 0o777, 0o700);
        let (other, _) = private_session().unwrap();
        assert_ne!(other.path(), dir.path());
        let path = dir.path().to_path_buf();
        drop(dir);
        assert!(!path.exists());
    }

    #[cfg(windows)]
    #[test]
    fn session_handle_removes_log_without_frontend_cleanup() {
        use std::io::Write;
        let dir = store::test_dir("session-owner");
        let path = dir.join("session");
        let owner = windows_session(&path).unwrap();
        fs::File::options().append(true).open(&path).unwrap().write_all(b"unit").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"unit");
        drop(owner);
        assert!(!path.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn selected_rustup_toolchain_wins_over_a_newer_nightly_directory() {
        use std::os::unix::fs::PermissionsExt;
        let home = store::test_dir("rustup-selection");
        for (dir, release) in [("nightly", "1.102.0-nightly"), ("nightly-2026-11-13", "1.101.0-nightly")] {
            let bin = home.join("toolchains").join(format!("{dir}-{HOST_TARGET}")).join("bin");
            fs::create_dir_all(&bin).unwrap();
            let rustc = bin.join("rustc");
            fs::write(&rustc, format!("#!/bin/sh\necho 'rustc {release}'\necho 'host: {HOST_TARGET}'\necho 'release: {release}'\n")).unwrap();
            fs::set_permissions(&rustc, fs::Permissions::from_mode(0o755)).unwrap();
            fs::write(bin.join("cargo"), "#!/bin/sh\necho 'cargo 1.102.0-nightly'\n").unwrap();
            fs::set_permissions(bin.join("cargo"), fs::Permissions::from_mode(0o755)).unwrap();
        }
        let select = |name| find_rustup_toolchain(&home, Some((name, Source::Argument)), &[], None).unwrap();
        let pinned = select("nightly-2026-11-13");
        assert!(pinned.version.contains("release: 1.101.0-nightly"), "{}", pinned.version);
        let full = format!("nightly-2026-11-13-{HOST_TARGET}");
        assert!(select(&full).version.contains("1.101.0"));
        assert!(find_rustup_toolchain(&home, None, &[], None).unwrap().version.contains("1.102.0"));

        // The plugin's toolchain, under its full name or not, comes before a
        // newer `nightly`, and after a selected one.
        let plugin = home.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        let mark = |toolchain: Option<&str>| {
            let marker = Marker { version: pinned.version.clone(), toolchain: toolchain.map(str::to_owned) };
            fs::write(version_marker(&plugin), marker.to_text()).unwrap();
        };
        let default = || find_rustup_toolchain(&home, None, std::slice::from_ref(&plugin), None).unwrap();
        for name in ["nightly-2026-11-13", &full] {
            mark(Some(name));
            let tc = default();
            assert_eq!((tc.source, tc.name().as_deref()), (Source::Marker, Some("nightly-2026-11-13")));
            assert_eq!(plugin_mismatch(&plugin, &tc), None);
        }
        let nightly = find_rustup_toolchain(&home, Some(("nightly", Source::Env)), std::slice::from_ref(&plugin), None).unwrap();
        assert_eq!(nightly.source, Source::Env);
        assert!(plugin_mismatch(&plugin, &nightly).unwrap().contains("built for `rustc 1.101.0-nightly`, not `rustc 1.102.0-nightly`"));
        // Not installed, or an older marker: `nightly`.
        for name in [Some("nightly-2026-11-01"), None] {
            mark(name);
            assert_eq!(default().source, Source::Nightly);
        }
        // Unless the plugin says which rustc it links against.
        let lib = pinned.sysroot().join("lib");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("librustc_driver-0123456789abcdef.dylib"), "").unwrap();
        fs::write(&plugin, b"rustc_driver-x \0@rpath/librustc_driver-0123456789abcdef.dylib\0").unwrap();
        assert_eq!((default().source, default().name().as_deref()), (Source::Plugin, Some("nightly-2026-11-13")));
        fs::remove_file(version_marker(&plugin)).unwrap();
        assert_eq!(default().source, Source::Plugin);
        assert!(plugin_mismatch(&plugin, &nightly).unwrap().contains("rustc_driver-0123456789abcdef"));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn markers_name_the_toolchain_and_the_older_ones_still_read() {
        let version = "rustc 1.102.0-nightly (8eb778d04 2026-11-12)\ncommit-hash: 8eb778d04094\nhost: h\n";
        let marker = Marker { version: version.into(), toolchain: Some("nightly-2026-11-13".into()) };
        assert_eq!(marker.to_text(), format!("{version}toolchain: nightly-2026-11-13\n"));
        assert_eq!(Marker::parse(&marker.to_text()), marker);
        assert_eq!(Marker::parse(version), Marker { version: version.into(), toolchain: None });
        assert_eq!(Marker::parse(&format!("{version}toolchain:\n")).toolchain, None);
        let tc = |version: &str| Toolchain { cargo: PathBuf::new(), rustc: PathBuf::new(), version: version.into(), source: Source::Nightly };
        assert!(marker.built_for(&tc(version)));
        assert!(!marker.built_for(&tc(&version.replace("8eb778d04094", "6181cc4f077f"))));
    }

    #[cfg(unix)]
    #[test]
    fn toolchain_with_driver_prefers_patch_pin_over_minor_channel() {
        use std::os::unix::fs::PermissionsExt;
        let home = store::test_dir("driver-patch-pin");
        let driver = "rustc_driver-fedcba9876543210";
        for dir_name in [format!("1.99-{HOST_TARGET}"), format!("1.99.1-{HOST_TARGET}"), format!("stable-{HOST_TARGET}")] {
            let dir = home.join("toolchains").join(dir_name);
            let bin = dir.join("bin");
            let lib = dir.join("lib");
            fs::create_dir_all(&bin).unwrap();
            fs::create_dir_all(&lib).unwrap();
            let rustc = bin.join("rustc");
            fs::write(&rustc, format!("#!/bin/sh\nprintf 'rustc 1.99.1 (58cf8f9c3)\\nhost: {HOST_TARGET}\\nrelease: 1.99.1\\n'\n")).unwrap();
            fs::set_permissions(&rustc, fs::Permissions::from_mode(0o755)).unwrap();
            let cargo = bin.join("cargo");
            fs::write(&cargo, "#!/bin/sh\necho cargo 1.99.1\n").unwrap();
            fs::set_permissions(&cargo, fs::Permissions::from_mode(0o755)).unwrap();
            fs::write(lib.join(format!("lib{driver}.dylib")), "").unwrap();
        }
        let chosen = toolchain_with_driver(&home, driver).unwrap();
        assert_eq!(chosen.name().as_deref(), Some("1.99.1"));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_floating_nightly_is_recorded_under_its_date() {
        let home = store::test_dir("nightly-date");
        let dir = home.join("toolchains").join(format!("nightly-{HOST_TARGET}"));
        fs::create_dir_all(dir.join("lib/rustlib")).unwrap();
        let tc = Toolchain { cargo: PathBuf::new(), rustc: dir.join("bin/rustc"), version: String::new(), source: Source::Nightly };
        assert_eq!(tc.pinned_name().as_deref(), Some("nightly"));
        fs::write(dir.join("lib/rustlib/multirust-channel-manifest.toml"), "manifest-version = \"2\"\ndate = \"2026-11-29\"\n").unwrap();
        assert_eq!(tc.pinned_name().as_deref(), Some("nightly-2026-11-29"));
        assert_eq!(tc.name().as_deref(), Some("nightly"));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_build_llvm_got_by_accident_has_one_frontend_thread() {
        assert_eq!(frontend_threads(4, false, false), Some(4));
        assert_eq!(frontend_threads(4, false, true), Some(1));
        assert_eq!(frontend_threads(1, false, true), Some(1));
        assert_eq!(frontend_threads(6, true, true), Some(6));
        assert_eq!(frontend_threads(1, true, true), None);
        assert_eq!(frontend_threads(1, true, false), None);
        assert_eq!(frontend_threads(1, false, false), None);
        let warning = broken_warning("the Forge plugin is missing");
        assert!(warning.contains("forge doctor") && warning.contains("forge setup") && !warning.contains('\n'));
    }

    #[test]
    fn local_library_selection_skips_resolution_only_for_known_roots() {
        let dir = crate::store::test_dir("local-rlib");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("Cargo.toml"), "[package]\nname='example'\nversion='1.0.0'\n").unwrap();
        let selection = |cmd: &str| local_rlib_selection(&cmd.split_whitespace().map(String::from).collect::<Vec<_>>(), &dir, read_manifest(&dir).as_ref(), |_, _, _| None);
        assert_eq!(selection("build --release -j4 --features=one,two"), Some(false));
        fs::write(dir.join("src/lib.rs"), "").unwrap();
        assert_eq!(selection("build -j 4 --manifest-path Cargo.toml --all-features"), Some(true));
        assert_eq!(selection("build --lib --bin test --offline"), Some(true));
        assert_eq!(selection("build -p example --bin test --target=x86_64-unknown-linux-gnu"), Some(false));
        assert_eq!(selection("b --bins --bin=other"), Some(false));
        assert_eq!(selection("build --tests --bench=perf --keep-going --timings"), Some(false));
        assert_eq!(selection("build --bins --config local.toml"), Some(false));
        assert_eq!(selection("build --config=local.toml --lib"), None);
        assert_eq!(selection("build --benches --lib"), Some(true));
        assert_eq!(selection("build --bench perf --example rlib"), None);
        assert_eq!(selection("build --all-targets --bins"), None);
        assert_eq!(selection("build --package=example"), None);
        assert_eq!(selection("build -pexample -Fone --bin test"), Some(false));
        for (flags, all, names, roots) in [
            ("build --workspace", true, vec![], RlibRoots::Library),
            ("build -p a --package=b", false, vec!["a", "b"], RlibRoots::Library),
            ("build -pa -Fone --package=b", false, vec!["a", "b"], RlibRoots::Library),
            ("build --config=mirror.toml --lib", false, vec![], RlibRoots::Library),
            ("build --bench perf --example foo", false, vec![], RlibRoots::Examples),
            ("build --lib --examples", false, vec![], RlibRoots::LibraryAndExamples),
            ("build --all-targets --bins", false, vec![], RlibRoots::LibraryAndExamples),
        ] {
            let args = flags.split_whitespace().map(String::from).collect::<Vec<_>>();
            assert_eq!(local_rlib_selection(&args, &dir, None, |w, p, r| Some(w == all && p == names && r == roots)), Some(true));
        }
        fs::write(dir.join("Cargo.toml"), "[package]\nautolib=false\n").unwrap();
        assert_eq!(selection("build"), Some(false));
        fs::write(dir.join("Cargo.toml"), "[package]\n[lib]\nproc-macro=true\n").unwrap();
        assert_eq!(selection("build"), None);
        fs::write(dir.join("Cargo.toml"), "[package]\n[workspace]\ndefault-members=['member']\n").unwrap();
        assert_eq!(selection("build"), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn du_rejects_missing_directories_and_options() {
        let dir = std::env::temp_dir().join(format!("forge-du-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a"), b"bytes").unwrap();
        let arg = |p: &Path| p.display().to_string();
        assert_eq!(du_cmd(&[arg(&dir)]), 0);
        assert_eq!(du_cmd(&[arg(&dir.join("missing"))]), 1);
        assert_eq!(du_cmd(&[arg(&dir), arg(&dir.join("missing"))]), 1);
        assert_eq!(du_cmd(&[arg(&dir.join("a"))]), 1);
        assert_eq!(du_cmd(&["--bogus".into()]), 2);
        assert_eq!(du_cmd(&["--help".into()]), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gc_limits_reject_invalid_numbers() {
        assert_eq!(parse_size("0"), Some(0));
        assert_eq!(parse_size("1.25M"), Some(1_250_000));
        assert_eq!(parse_size("18446744073709551615"), Some(u64::MAX));
        assert_eq!(parse_size("18446744073709551K"), Some(18_446_744_073_709_551_000));
        for invalid in ["-1", "-1e-999", "NaN", "inf", "1e99G", "18446744073709551616", "18446744073709552K"] {
            assert_eq!(parse_size(invalid), None, "{invalid}");
        }
        assert_eq!(parse_age("0"), Some(Duration::ZERO));
        assert_eq!(parse_age("0.5d"), Some(Duration::from_secs(43200)));
        for invalid in ["-1", "-1e-999", "NaN", "inf", "1e99", "1dd"] {
            assert_eq!(parse_age(invalid), None, "{invalid}");
        }
    }

    fn parse(s: &str) -> CargoArgs {
        parse_cargo_args(&s.split_whitespace().map(str::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn target_list_needs_cargo_only_when_resolution_is_ambiguous() {
        let root = std::env::temp_dir().join(format!("forge-config-list-{}", std::process::id()));
        let local = root.join("local");
        let parent = root.join("parent");
        fs::create_dir_all(&local).unwrap();
        fs::create_dir_all(&parent).unwrap();
        let read = |env| read_targets([local.clone(), parent.clone()].into_iter(), env).unwrap();

        let config = root.join("targets.toml");
        fs::write(&config, "build.target = ['one', 'two']").unwrap();
        #[cfg(windows)]
        fs::hard_link(&config, parent.join("config.toml")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&config, parent.join("config.toml")).unwrap();
        assert_eq!(read(None).unwrap(), ["one", "two"]);
        assert!(read(Some(OsStr::new("three"))).is_none());

        fs::write(local.join("config"), "build.target = ['local']").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "include = ['other.toml']").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "build.target = 'scalar'").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "invalid = [").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "net.offline = true").unwrap();
        assert_eq!(read(None).unwrap(), ["local"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cargo_fingerprint_tracks_backend_contents_and_codegen_settings() {
        let key = |pairs: &[(&str, &str)]| compilation_config(pairs.iter().map(|(k, v)| (k.into(), v.into())), std::iter::empty());
        let base = [("__FORGE_BACKEND_ID", "forge:old"), ("FORGE_LTO", "auto")];
        assert_eq!(key(&base), key(&[base[1], base[0]]));
        assert_eq!(key(&base), "ce95a3b88e4b188056a04f4bbbea7238b633b0a5c89090479434e9a0dea4dbe9");
        for extra in [
            ("__FORGE_BACKEND_ID", "forge:new"),
            ("__FORGE_UNWIND", "1"),
            ("__FORGE_RELOCATE", "1"),
            ("__FORGE_NO_LLD", "1"),
            ("__FORGE_NO_LLD", "disable-rustc"),
            ("__FORGE_NO_LLVM_FALLBACK", "1"),
            ("FORGE_OPT", "0"),
            ("FORGE_LTO", "0"),
        ] {
            assert_ne!(key(&base), key(&[base[0], base[1], extra]), "{extra:?}");
        }
        assert_ne!(key(&base), key(&[("FORGE_LTO", "auto")]));
        for extra in [
            ("FORGE_HOME", "/elsewhere"), ("FORGE_STORE", "/store"),
            ("FORGE_VERBOSE", "1"), ("FORGE_NATIVE_CACHE", "0"), ("FORGE_HOST_MACROS", "1"), ("FORGE_NO_LLD", "1"),
            ("FORGE_NO_LLVM_FALLBACK", "1"),
            // A build unplugged half way goes on where it was.
            ("__FORGE_THREADS", "4"), ("__FORGE_LLVM_THREADS", "4"), ("__FORGE_SYSROOT", "/sysroot"),
            ("FORGE_THREADS", "4"),
            ("FORGE_POWER", "eco"), ("FORGE_JOBS", "2"), ("FORGE_SCHEDULER", "0"), ("FORGE_SCHEDULER_MEM", "0"),
            ("FORGE_MAX_MEMORY", "4G"), ("FORGE_SINGLE_FLIGHT", "0"), ("FORGE_CODEGEN_THREADS", "2"),
        ] {
            assert_eq!(key(&base), key(&[base[0], base[1], extra]), "{extra:?}");
        }
        // `--host-macros` reaches cargo as what the wrapper is told: on or
        // off, and again when host code goes back to LLVM.
        let host = |generation| key(&[base[0], base[1], ("__FORGE_HOST_MACROS", generation)]);
        assert_ne!(key(&base), host("1"));
        assert_ne!(host("1"), host("1-0123456789abcdef"));
    }

    #[test]
    fn linux_gnu_no_lld_env_scopes_to_linux_gnu_hosts_and_x86_64_rustc_1_90() {
        let v1_89 = "rustc 1.89.0\nrelease: 1.89.0\n";
        let v1_90 = "rustc 1.90.0\nrelease: 1.90.0\n";
        let v1_90_beta = "rustc 1.90.0-beta.1\nrelease: 1.90.0-beta.1\n";
        let v1_100 = "rustc 1.100.1\nrelease: 1.100.1\n";
        let v2_0 = "rustc 2.0.0\nrelease: 2.0.0\n";

        // Disabled -> None everywhere.
        for host in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            assert_eq!(linux_gnu_no_lld_env(host, v1_100, false), None, "{host}");
        }
        // Non-Linux-GNU hosts never set `__FORGE_NO_LLD` (keeps `compilation_config` untouched).
        for host in ["aarch64-apple-darwin", "x86_64-apple-darwin", "x86_64-pc-windows-msvc", "x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"] {
            assert_eq!(linux_gnu_no_lld_env(host, v1_100, true), None, "{host}");
        }
        // Linux GNU hosts: only x86_64 on Rust 1.90+ asks wrapper to also pass `-Clinker-features=-lld`.
        assert_eq!(linux_gnu_no_lld_env("aarch64-unknown-linux-gnu", v1_100, true), Some("1"));
        assert_eq!(linux_gnu_no_lld_env("x86_64-unknown-linux-gnu", v1_89, true), Some("1"));
        assert_eq!(linux_gnu_no_lld_env("x86_64-unknown-linux-gnu", "rustc unknown\n", true), Some("1"));
        for version in [v1_90, v1_90_beta, v1_100, v2_0] {
            assert_eq!(linux_gnu_no_lld_env("x86_64-unknown-linux-gnu", version, true), Some("disable-rustc"), "{version}");
        }
    }

    #[test]
    fn cargo_fingerprint_applies_overrides_and_removals_before_hashing() {
        let inherited = [
            ("FORGE_LTO", "auto"), ("__FORGE_UNWIND", "1"), ("__FORGE_HOST_MACROS", "1"),
            ("FORGE_VERBOSE", "1"), ("MACOSX_DEPLOYMENT_TARGET", "14.0"), ("PATH", "inherited"),
        ];
        let mut cmd = Command::new("cargo");
        cmd.env("FORGE_LTO", "0").env("MACOSX_DEPLOYMENT_TARGET", "15.0").env("PATH", "overridden")
            .env_remove("__FORGE_UNWIND").env_remove("__FORGE_HOST_MACROS");
        let env = |pairs: &[(&str, &str)]| pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).collect::<Vec<_>>();
        let expected = compilation_config(env(&[("FORGE_LTO", "0"), ("MACOSX_DEPLOYMENT_TARGET", "15.0")]).into_iter(), std::iter::empty());
        assert_eq!(compilation_config(env(&inherited).into_iter(), cmd.get_envs()), expected);
        cmd.env("MACOSX_DEPLOYMENT_TARGET", "16.0");
        assert_ne!(compilation_config(env(&inherited).into_iter(), cmd.get_envs()), expected);
    }

    #[test]
    fn workspace_metadata_matches_default_members_and_package_selectors() {
        use serde_json::json;
        let metadata = json!({
            "workspace_default_members": ["member#bin"],
            "packages": [
                {"name": "app", "id": "member#bin", "targets": [{"kind": ["bin"], "crate_types": ["bin"]}]},
                {"name": "lib", "id": "member#lib", "targets": [{"kind": ["lib"], "crate_types": ["lib"]}]},
                {"name": "demo", "id": "member#example", "targets": [{"kind": ["example"], "crate_types": ["rlib"]}]},
            ],
        });
        assert_eq!(metadata_publishes_rlib(&metadata, false, &[], RlibRoots::Library), Some(false));
        assert_eq!(metadata_publishes_rlib(&metadata, true, &[], RlibRoots::Library), Some(true));
        assert_eq!(metadata_publishes_rlib(&metadata, false, &["lib", "app", "lib"], RlibRoots::Library), Some(true));
        assert_eq!(metadata_publishes_rlib(&metadata, false, &["lib", "absent"], RlibRoots::Library), None);
        assert_eq!(metadata_publishes_rlib(&metadata, false, &["demo"], RlibRoots::Examples), None);
    }

    #[test]
    fn fallbacks_say_what_failed_and_what_forge_does() {
        let plain = fallback_warning("crc", "inline assembly", false);
        assert_eq!(plain, "forge: warning: the Forge backend cannot compile `crc` yet (inline assembly): using LLVM for that crate and continuing the build");
        let reason = format!("{}could not be loaded by rustc (can't find crate for `mac`, compiling `app`)", crate::wrapper::HOST_REASON);
        assert_eq!(
            fallback_warning("mac", &reason, false),
            "forge: warning: the proc-macro `mac`, compiled by the Forge backend, could not be loaded by rustc (can't find crate for `mac`, compiling `app`): \
             using LLVM for it and for the host libraries it links, and continuing the build"
        );
        assert!(fallback_warning("mac", &reason, true).ends_with("in an earlier build: `mac` and the host libraries it links are compiled with LLVM"));
    }

    #[test]
    fn doc_tests_get_the_backend() {
        assert_eq!(doctest_flags(None, None, false, "/p/lib f.dylib"), Some(("-Zcodegen-backend=/p/lib f.dylib".into(), true)));
        // The user's flags stay, in either form; the encoded one wins, as in cargo.
        assert_eq!(doctest_flags(None, Some("--cfg docsrs  -Dwarnings"), true, "/p"), Some(("--cfg\x1fdocsrs\x1f-Dwarnings\x1f-Zcodegen-backend=/p".into(), true)));
        assert_eq!(doctest_flags(Some("--cfg\x1fa b"), Some("-Dwarnings"), false, "/p"), Some(("--cfg\x1fa b\x1f-Zcodegen-backend=/p".into(), true)));
        // A backend the user chose is not replaced.
        assert_eq!(doctest_flags(None, Some("-Zcodegen-backend=cranelift"), false, "/p"), Some(("-Zcodegen-backend=cranelift".into(), false)));
        // In each of rustc's spellings.
        for chosen in ["-Zcodegen_backend=cranelift", "-Z codegen-backend=cranelift", "-Z codegen_backend=cranelift"] {
            assert!(doctest_flags(None, Some(chosen), false, "/p").is_some_and(|(_, added)| !added), "{chosen}");
        }
        // Flags from a cargo config would be lost behind a variable.
        assert_eq!(doctest_flags(None, None, true, "/p"), None);
        // The backend rustdoc gets: the last one, in either form.
        assert_eq!(doctest_backend("--cfg\x1fdocsrs"), None);
        assert_eq!(doctest_backend("-Zcodegen-backend=/p\x1f-Zcodegen-backend=cranelift"), Some("cranelift"));
        assert_eq!(doctest_backend("-Z\x1fcodegen-backend=cranelift\x1f-Zcodegen-backend=/p"), Some("/p"));
        assert_eq!(doctest_backend("-Zcodegen-backend=/p\x1f-Zcodegen_backend=cranelift"), Some("cranelift"));
        assert_eq!(doctest_backend("-Zcodegen-backend=/p\x1f-Z\x1fcodegen_backend=cranelift"), Some("cranelift"));
    }

    #[test]
    fn doctest_backend_gate_uses_each_rustdoc_invocations_target_and_panic_strategy() {
        let backend_flag = "-Zcodegen-backend=/forge/plugin";
        let keeps_backend = |host, flags: &[&str]| {
            let mut args: Vec<OsString> = ["--test", "src/lib.rs"].into_iter()
                .chain(flags.iter().copied()).chain([backend_flag]).map(OsString::from).collect();
            gate_doctest_backend(&mut args, OsStr::new(backend_flag), host);
            assert_eq!(args[1], "src/lib.rs");
            args.iter().any(|arg| arg == backend_flag)
        };
        let msvc = crate::wrapper::WINDOWS_MSVC;
        let gnu = crate::wrapper::WINDOWS_GNU;
        // MSVC keeps the backend when it unwinds, like every other target.
        assert!(keeps_backend(gnu, &["--target", msvc]));
        assert!(keeps_backend(msvc, &[]));
        assert!(keeps_backend(gnu, &["--target=x86_64-pc-windows-msvc", "-Cpanic=abort"]));
        assert!(keeps_backend(msvc, &["-C", "panic=abort"]));
        assert!(keeps_backend(msvc, &["-Cpanic=abort", "--codegen=panic=unwind"]));
        // wasm32 doc tests that unwind are LLVM's.
        assert!(!keeps_backend(gnu, &["--target=wasm32-unknown-unknown"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=abort"]));
        assert!(!keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=abort", "--codegen=panic=unwind"]));
    }

    #[test]
    fn doc_tests_run_as_cargo_decides() {
        for runs in ["test", "t -p foo --release", "test --doc", "test --lib --doc", "test -- --bins --no-run", "+stable test --features=x"] {
            assert!(runs_doctests(&parse(runs)), "{runs}");
        }
        for skips in [
            "bench", "build", "test --no-run", "test --doc --no-run", "test --lib", "test --bins", "test --bin app", "test --bin=app",
            "test --tests", "test --test it", "test --examples", "test --example=x", "test --benches", "test --bench b", "test --all-targets",
        ] {
            assert!(!runs_doctests(&parse(skips)), "{skips}");
        }
    }

    #[test]
    fn forge_flags_are_removed_and_the_rest_is_cargo_s() {
        let a = parse("build --release --llvm -p foo --features a,b");
        assert_eq!(a.cargo, ["build", "--release", "-p", "foo", "--features", "a,b"]);
        assert!(a.llvm && !a.unwind && !a.host_macros && a.profile == "release");
        let a = parse("build --host-macros --release -- --host-macros");
        assert_eq!(a.cargo, ["build", "--release", "--", "--host-macros"]);
        assert!(a.host_macros && !a.no_llvm_fallback);
        assert_eq!(a.subcommand.as_deref(), Some("build"));
        let a = parse("test --no-llvm-fallback -p foo -- --no-llvm-fallback");
        assert_eq!(a.cargo, ["test", "-p", "foo", "--", "--no-llvm-fallback"]);
        assert!(a.no_llvm_fallback);

        let a = parse("+stable -Z unstable-options --config x=1 test --profile=ci --target wasm32-wasip1 -q -- --llvm --nocapture");
        assert_eq!(a.toolchain.as_deref(), Some("stable"));
        assert_eq!(a.subcommand.as_deref(), Some("test"));
        assert_eq!(a.cargo.join(" "), "-Z unstable-options --config x=1 test --profile=ci --target wasm32-wasip1 -q -- --llvm --nocapture");
        assert!(!a.llvm, "arguments after -- belong to the test binary");
        assert_eq!((a.profile.as_str(), a.targets.as_slice(), a.quiet), ("ci", &["wasm32-wasip1".to_string()][..], true));

        let a = parse("run --profile bench-fast --target=aarch64-apple-darwin");
        assert_eq!((a.profile.as_str(), a.targets[0].as_str()), ("bench-fast", "aarch64-apple-darwin"));
        assert_eq!(a.cargo.join(" "), "run --profile bench-fast --target=aarch64-apple-darwin");
        assert_eq!(parse("--version").subcommand, None);
        assert_eq!(parse("install ripgrep").profile, "release");
        assert_eq!(parse("install ripgrep").project, None);
        let a = parse("install --path app --debug");
        assert_eq!((a.profile.as_str(), a.project.as_deref()), ("dev", Some(Path::new("app"))));
        assert_eq!(parse("install --path=app --profile fast").profile, "fast");
        for flag in ["--manifest-path sub/Cargo.toml", "-m sub/Cargo.toml", "-msub/Cargo.toml", "-m=sub/Cargo.toml"] {
            assert_eq!(parse(&format!("build {flag}")).project.as_deref(), Some(Path::new("sub")), "{flag}");
        }
        assert_eq!(parse("build --path x").project, None);
    }

    #[test]
    fn every_command_has_a_kind_and_unknown_ones_pass_through() {
        assert_eq!(kind_of("build"), Kind::Codegen);
        assert_eq!(kind_of("r"), Kind::Codegen);
        assert_eq!(kind_of("test"), Kind::Tests);
        assert_eq!(kind_of("clippy"), Kind::Check);
        assert_eq!(kind_of("package"), Kind::Check);
        assert_eq!(kind_of("publish"), Kind::Check);
        for check in ["check", "c", "clippy", "doc", "d", "rustdoc", "fix"] {
            assert!(is_frontend_check(Some(check)), "{check}");
        }
        for not_check in ["package", "publish", "build", "b", "run", "r", "test", "t", "bench", "install"] {
            assert!(!is_frontend_check(Some(not_check)), "{not_check}");
        }
        assert!(!is_frontend_check(None));
        for plain in ["fmt", "metadata", "add", "tree", "update", "nextest", "clean", "new", "publish-something"] {
            assert_eq!(kind_of(plain), Kind::Plain, "{plain}");
        }
    }

    #[test]
    fn invalidate_plain_cargo_units_preserves_check_and_host_units_in_both_layouts() {
        let dir = store::test_dir("invalidate-fingerprints");
        let fp_hex = |n: u64| -> String {
            let mut s = String::with_capacity(16);
            for b in n.to_le_bytes() {
                use std::fmt::Write as _;
                let _ = write!(&mut s, "{b:02x}");
            }
            s
        };

        // 1. Fine-grained layout (`build/<pkg>/<hash>/{fingerprint,out}`).
        let fg = dir.join("fg/debug");
        let add_fg = |pkg: &str, hash: &str, stem: &str, fp_id: u64, json: &str, dep: &[u8], files: &[(&str, &[u8])]| -> (PathBuf, PathBuf) {
            let unit = fg.join("build").join(pkg).join(hash);
            let fp = unit.join("fingerprint");
            let out = unit.join("out");
            fs::create_dir_all(&fp).unwrap();
            fs::create_dir_all(&out).unwrap();
            let hash_file = fp.join(stem);
            let dep_file = fp.join(format!("dep-{stem}"));
            fs::write(&hash_file, fp_hex(fp_id)).unwrap();
            fs::write(fp.join(format!("{stem}.json")), json).unwrap();
            fs::write(&dep_file, dep).unwrap();
            for (name, content) in files {
                fs::write(out.join(name), content).unwrap();
            }
            (hash_file, dep_file)
        };
        let (bs, _) = add_fg(
            "app", "1111111111111111", "build-script-build-script-build", 10,
            r#"{"profile":100,"deps":[[1,"bhren",false,20],[2,"shared",false,90]]}"#,
            b"build.rs",
            &[("build_script_build", b"bin"), ("build_script_build.d", b"")],
        );
        // Renamed host-only build-dep (`bhren` -> `bh_real`) with a distinct host profile hash.
        let (bs_dep, _) = add_fg(
            "bh_real", "2222222222222222", "lib-bh_real", 20,
            r#"{"profile":150,"deps":[]}"#,
            b"lib.rs",
            &[("libbh_real-2222222222222222.rlib", b"rlib"), ("bh_real-2222222222222222.d", b"")],
        );
        let (pm, _) = add_fg(
            "pm", "3333333333333333", "lib-pm", 30,
            r#"{"profile":100,"deps":[[3,"pm_helper",false,40],[2,"shared",false,90]]}"#,
            b"lib.rs",
            &[
                ("libpm-3333333333333333.dylib", b"macho__rustc_proc_macro_decls_xyz"),
                ("pm-3333333333333333.abc.rcgu.o", b"obj"),
                ("pm-3333333333333333.d", b""),
            ],
        );
        let (pm_dep, pm_dep_dep) = add_fg(
            "pm_helper", "4444444444444444", "lib-pm_helper", 40,
            r#"{"profile":150,"deps":[]}"#,
            b"lib.rs",
            &[("libpm_helper-4444444444444444.rlib", b"rlib"), ("pm_helper-4444444444444444.d", b"")],
        );
        let (check_lib, _) = add_fg(
            "mylib", "5555555555555555", "lib-mylib", 50,
            r#"{"profile":200,"deps":[]}"#,
            b"lib.rs",
            &[("libmylib-5555555555555555.rmeta", b"meta"), ("mylib-5555555555555555.d", b"")],
        );
        let (target_lib_cargo, target_lib_dep) = add_fg(
            "mylib", "6666666666666666", "lib-mylib", 60,
            r#"{"profile":300,"deps":[]}"#,
            b"lib.rs",
            &[("libmylib-6666666666666666.rlib", b"rlib"), ("libmylib-6666666666666666.rmeta", b"meta"), ("mylib-6666666666666666.d", b"")],
        );
        let (shared_lib_cargo, shared_lib_dep) = add_fg(
            "shared", "9999999999999999", "lib-shared", 90,
            r#"{"profile":300,"deps":[]}"#,
            b"lib.rs",
            &[("libshared-9999999999999999.rlib", b"rlib"), ("shared-9999999999999999.d", b"")],
        );
        let (target_bin_cargo, target_bin_dep) = add_fg(
            "app", "7777777777777777", "bin-app", 70,
            r#"{"profile":300,"deps":[[5,"mylib",false,60],[7,"pm",false,30],[2,"shared",false,90]]}"#,
            b"main.rs",
            &[("app", b"bin"), ("app.d", b"")],
        );
        #[cfg_attr(not(unix), allow(unused_variables))]
        let (target_bin_forge, target_bin_forge_dep) = add_fg(
            "other", "8888888888888888", "bin-other", 80,
            r#"{"profile":300,"deps":[]}"#,
            b"main.rs\0__FORGE_CONFIG_ID\0deadbeef",
            &[("other", b"bin"), ("other.d", b"")],
        );

        invalidate_plain_cargo_units(&fg, false, false);
        assert!(bs.exists(), "build script must stay intact");
        assert!(bs_dep.exists(), "renamed build script dep must stay intact");
        assert!(pm.exists(), "proc-macro must stay intact without --host-macros");
        assert!(pm_dep.exists(), "proc-macro dep must stay intact without --host-macros");
        assert!(check_lib.exists(), "check-only .rmeta unit must stay intact");
        assert!(target_bin_forge.exists(), "forge-built unit must stay intact");
        assert!(!target_lib_cargo.exists() && !target_lib_dep.exists(), "plain-cargo target lib hash+dep must be invalidated");
        assert!(!shared_lib_cargo.exists() && !shared_lib_dep.exists(), "shared host+target lib hash+dep must be invalidated");
        assert!(!target_bin_cargo.exists() && !target_bin_dep.exists(), "plain-cargo target bin hash+dep must be invalidated");

        // Second clean pass writes `.forge-fp-scan`, and third pass hits it directly.
        #[cfg(unix)]
        {
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(invalidate_plain_cargo_units(&fg, false, false), ScanOutcome::CleanWritten);
            assert!(fg.join(FP_SCAN_CACHE_FILE).is_file());
            assert_eq!(invalidate_plain_cargo_units(&fg, false, false), ScanOutcome::CacheHit);

            // Editing a single Forge-built unit hits the incremental cache path.
            fs::write(&target_bin_forge_dep, b"main.rs\0__FORGE_CONFIG_ID\0cafebabe").unwrap();
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(invalidate_plain_cargo_units(&fg, false, false), ScanOutcome::CacheHit);
            assert!(target_bin_forge.exists());

            // Switching to plain-cargo on that unit misses the cache and invalidates it.
            fs::write(&target_bin_forge_dep, b"main.rs").unwrap();
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(invalidate_plain_cargo_units(&fg, false, false), ScanOutcome::NeedsPostBuildRefresh);
            assert!(!target_bin_forge.exists() && !target_bin_forge_dep.exists());
        }

        // With `--host-macros`, proc-macro and its host lib are invalidated while build script stays intact.
        invalidate_plain_cargo_units(&fg, true, false);
        assert!(bs.exists(), "build script stays intact even with --host-macros");
        assert!(bs_dep.exists(), "renamed build script dep stays intact even with --host-macros");
        assert!(!pm.exists(), "proc-macro invalidated with --host-macros");
        assert!(!pm_dep.exists() && !pm_dep_dep.exists(), "proc-macro dep hash+dep invalidated with --host-macros");

        // 2. Classic layout (`.fingerprint/<pkg>-<hash>/` + `deps/`).
        let cl = dir.join("cl/debug");
        let cl_deps = cl.join("deps");
        fs::create_dir_all(&cl_deps).unwrap();
        let add_cl = |pkg: &str, hash: &str, stem: &str, fp_id: u64, json: &str, dep: &[u8], d_targets: &[&str]| -> (PathBuf, PathBuf) {
            let fp = cl.join(".fingerprint").join(format!("{pkg}-{hash}"));
            fs::create_dir_all(&fp).unwrap();
            let hash_file = fp.join(stem);
            let dep_file = fp.join(format!("dep-{stem}"));
            fs::write(&hash_file, fp_hex(fp_id)).unwrap();
            fs::write(fp.join(format!("{stem}.json")), json).unwrap();
            fs::write(&dep_file, dep).unwrap();
            let mut d_text = String::new();
            for t in d_targets {
                let p = cl_deps.join(t);
                d_text.push_str(&format!("{}: src/lib.rs\n\n", p.display()));
            }
            fs::write(cl_deps.join(format!("{pkg}-{hash}.d")), d_text).unwrap();
            (hash_file, dep_file)
        };
        let cl_pm_dylib = cl_deps.join("libpm-aaaaaaaaaaaaaaaa.dylib");
        fs::write(&cl_pm_dylib, b"elf__rustc_proc_macro_decls_abc").unwrap();
        let (cl_pm, _) = add_cl(
            "pm", "aaaaaaaaaaaaaaaa", "lib-pm", 101,
            r#"{"profile":100,"deps":[]}"#,
            b"lib.rs",
            &["pm-aaaaaaaaaaaaaaaa.d", "libpm-aaaaaaaaaaaaaaaa.dylib"],
        );
        let (cl_check, _) = add_cl(
            "mylib", "bbbbbbbbbbbbbbbb", "lib-mylib", 102,
            r#"{"profile":200,"deps":[]}"#,
            b"lib.rs",
            &["mylib-bbbbbbbbbbbbbbbb.d", "libmylib-bbbbbbbbbbbbbbbb.rmeta"],
        );
        let (cl_bin, cl_bin_dep) = add_cl(
            "app", "cccccccccccccccc", "bin-app", 103,
            r#"{"profile":300,"deps":[]}"#,
            b"main.rs",
            &["app-cccccccccccccccc.d", "app-cccccccccccccccc"],
        );
        invalidate_plain_cargo_units(&cl, false, false);
        assert!(cl_pm.exists(), "classic proc-macro must stay intact");
        assert!(cl_check.exists(), "classic check-only .rmeta must stay intact");
        assert!(!cl_bin.exists() && !cl_bin_dep.exists(), "classic plain-cargo bin hash+dep must be invalidated");

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_plugin_for_the_same_rustc_on_another_host_says_so() {
        let dir = store::test_dir("plugin-other-host");
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        let version = |host: &str| format!("rustc 1.102.0-nightly (8eb778d04 2026-11-12)\nhost: {host}\nrelease: 1.102.0-nightly\n");
        let marker = Marker { version: version("x86_64-apple-darwin"), toolchain: None };
        fs::write(version_marker(&plugin), marker.to_text()).unwrap();
        let tc = |host: &str| Toolchain { cargo: "/tc/bin/cargo".into(), rustc: "/tc/bin/rustc".into(), version: version(host), source: Source::Nightly };
        assert_eq!(plugin_mismatch(&plugin, &tc("x86_64-apple-darwin")), None);
        let why = plugin_mismatch(&plugin, &tc("aarch64-apple-darwin")).unwrap();
        assert!(why.ends_with("on x86_64-apple-darwin, not on aarch64-apple-darwin"), "{why}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_std_adds_the_flag_and_a_target() {
        let tc = Toolchain {
            cargo: "/tc/bin/cargo".into(),
            rustc: "/tc/bin/rustc".into(),
            version: "host: aarch64-apple-darwin\nrelease: 1.102.0-nightly\n".into(),
            source: Source::Nightly,
        };
        // No rust-src in that toolchain.
        assert!(build_std_args(&parse("build --release"), &tc, &[]).is_err());
        let dir = std::env::temp_dir().join(format!("forge-build-std-{}", std::process::id()));
        let lib = dir.join("lib/rustlib/src/rust/library/std");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("Cargo.toml"), "").unwrap();
        let tc = Toolchain { cargo: dir.join("bin/cargo"), rustc: dir.join("bin/rustc"), ..tc };
        let args = |s: &str| {
            let parsed = parse(s);
            build_std_args(&parsed, &tc, &parsed.targets).map(|a| a.join(" "))
        };
        let configured = build_std_args(&parse("build --release"), &tc, &["aarch64-apple-ios-sim".into()]).unwrap();
        assert!(!configured.iter().any(|a| a.starts_with("--target")));
        assert_eq!(args("build --release").unwrap(), "build --release -Zbuild-std=std,panic_unwind,panic_abort --target=aarch64-apple-darwin");
        assert_eq!(
            args("run --target aarch64-apple-darwin -- --flag x").unwrap(),
            "run --target aarch64-apple-darwin -Zbuild-std=std,panic_unwind,panic_abort -- --flag x"
        );
        assert_eq!(args("build -Zbuild-std=core --target x").unwrap(), "build -Zbuild-std=core --target x");
        let wasm = build_std_args(&parse("build --release"), &tc, &["wasm32-wasip1".into()]).unwrap();
        assert_eq!(wasm.join(" "), "build --release -Zbuild-std=std,panic_abort");
        // No `-Zbuild-std` list fits wasm32 and a native target at once:
        // `panic_unwind` does not build for wasm32, the native one needs it.
        let mixed = build_std_args(&parse("build"), &tc, &["wasm32-unknown-unknown".into(), "aarch64-apple-darwin".into()]);
        assert!(mixed.unwrap_err().contains("wasm32 and native"));
        let both = build_std_args(&parse("build"), &tc, &["wasm32-unknown-unknown".into(), "wasm32-wasip1".into()]).unwrap();
        assert_eq!(both.join(" "), "build -Zbuild-std=std,panic_abort");
        assert!(args("test").is_err() && args("install --path .").is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn workspace_rlib_shortcut_defers_ancestor_exclusions_to_cargo() {
        let dir = store::test_dir("workspace-excluded-rlib");
        let lib = dir.join("crates/lib");
        fs::create_dir_all(lib.join("src")).unwrap();
        fs::write(lib.join("Cargo.toml"), "[package]\nname = 'lib'\nversion = '0.1.0'\n").unwrap();
        fs::write(lib.join("src/lib.rs"), "").unwrap();
        fs::create_dir_all(dir.join("app/src")).unwrap();
        fs::write(dir.join("app/Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\n").unwrap();
        fs::write(dir.join("app/src/main.rs"), "fn main() {}").unwrap();

        let manifest = dir.join("Cargo.toml");
        let members = "[workspace]\nresolver = '3'\nmembers = ['app', 'crates/*']\n";
        fs::write(&manifest, format!("{members}exclude = []\n")).unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), Some(true));
        fs::write(&manifest, format!("{members}exclude = ['crates']\n")).unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), None);
        let tc = Toolchain {
            cargo: env!("CARGO").into(),
            rustc: option_env!("RUSTC").unwrap_or("rustc").into(),
            version: String::new(),
            source: Source::Nightly,
        };
        assert_eq!(workspace_rlib_selection(&tc, &dir, &[], true, &[], RlibRoots::Library), Some(false));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fast_workspace_rlib_selection_handles_packages_and_bin_only_workspaces() {
        let dir = store::test_dir("workspace-fast-rlib");
        let lib = dir.join("crates/lib");
        fs::create_dir_all(lib.join("src")).unwrap();
        fs::write(lib.join("Cargo.toml"), "[package]\nname = 'lib'\nversion = '0.1.0'\n").unwrap();
        fs::write(lib.join("src/lib.rs"), "").unwrap();
        let app = dir.join("crates/app");
        fs::create_dir_all(app.join("src")).unwrap();
        fs::write(app.join("Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\n").unwrap();
        fs::write(app.join("src/main.rs"), "fn main() {}").unwrap();
        fs::write(dir.join("Cargo.toml"), "[workspace]\nresolver = '2'\nmembers = ['crates/*']\n").unwrap();

        // `-p` selects member package names directly without spawning cargo metadata.
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["app"]), Some(false));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["lib"]), Some(true));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["app", "lib"]), Some(true));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["app", "app"]), Some(false));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["lib", "missing"]), None);
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["lib*"]), None);

        // Single-package invocation inside member directory.
        assert_eq!(fast_workspace_rlib_selection(&app, false, &["app"]), Some(false));
        assert_eq!(fast_workspace_rlib_selection(&lib, false, &["lib"]), Some(true));
        assert_eq!(fast_workspace_rlib_selection(&app, false, &["lib"]), None);

        // Binary-only workspace returns Some(false) cleanly instead of None.
        fs::remove_dir_all(&lib).unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), Some(false));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &[]), Some(false));

        // Unlisted path dependency (implicit workspace member) defers to Cargo.
        let extra = dir.join("extra");
        fs::create_dir_all(extra.join("src")).unwrap();
        fs::write(extra.join("Cargo.toml"), "[package]\nname = 'extra'\nversion = '0.1.0'\n").unwrap();
        fs::write(extra.join("src/lib.rs"), "").unwrap();
        fs::write(
            app.join("Cargo.toml"),
            "[package]\nname = 'app'\nversion = '0.1.0'\n[dependencies]\nextra = { path = '../../extra' }\n",
        )
        .unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), None);
        // `-p app` still resolves `app` directly since `app` is the only selected root.
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["app"]), Some(false));

        // Complex glob defers to Cargo.
        fs::write(dir.join("Cargo.toml"), "[workspace]\nresolver = '2'\nmembers = ['crates/*/sub']\n").unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), None);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn workspace_root_and_cold_targets() {
        let dir = store::test_dir("workspace-root");
        let root = dir.join("ws");
        fs::create_dir_all(root.join("crates/a/src")).unwrap();
        fs::write(root.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/a\"]\n").unwrap();
        fs::write(root.join("crates/a/Cargo.toml"), "[package]\nname = \"a\"\n").unwrap();
        let real = root.canonicalize().unwrap();
        for start in ["", "crates/a", "crates/a/src"] {
            assert_eq!(workspace_root(&root.join(start)), Some(real.clone()), "{start}");
        }
        let alone = dir.join("alone");
        fs::create_dir_all(&alone).unwrap();
        fs::write(alone.join("Cargo.toml"), "[package]\nname = \"b\"\n").unwrap();
        assert_eq!(workspace_root(&alone), Some(alone.canonicalize().unwrap()));

        let target = root.join("target");
        let triple = ["aarch64-apple-darwin".to_string()];
        let is_cold = |profile: &str, triples: &[String]| {
            profile_dirs(&target, profile, triples).is_some_and(|dirs| dirs_are_cold(&dirs))
        };
        assert!(is_cold("dev", &[]) && is_cold("release", &[]));
        fs::create_dir_all(target.join("debug")).unwrap();
        assert!(!is_cold("dev", &[]) && !is_cold("test", &[]) && is_cold("release", &[]));
        fs::write(target.join("debug").join(SEEDED_MARKER), b"").unwrap();
        assert!(is_cold("dev", &[]));
        fs::remove_file(target.join("debug").join(SEEDED_MARKER)).unwrap();
        assert!(is_cold("dev", &triple));
        fs::create_dir_all(target.join("aarch64-apple-darwin/debug")).unwrap();
        assert!(!is_cold("dev", &triple));
        let args = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        assert_eq!(target_dir_arg(&args("build --target-dir a")), Some("a".into()));
        assert_eq!(target_dir_arg(&args("run --target-dir=b -- --target-dir c")), Some("b".into()));
        assert_eq!(target_dir_arg(&args("build")), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn panic_strategy_comes_from_the_profile() {
        let manifest = toml_edit::Document::parse("\
            [profile.release]\npanic = 'abort' # no unwinding\nlto = true\n\
            [profile.'ci']\ninherits = 'release'\nlto = false\n\
            [profile.ship]\ninherits = 'release'\n\
            [profile.dev]\npanic = 'unwind'\n\
            [profile.fast]\ninherits = 'dev'\npanic = 'abort'\nlto = 'off'\n").unwrap();
        for (name, panic, lto, release) in [
            ("release", Some("abort"), Some("true"), true),
            ("ci", Some("abort"), Some("false"), true),
            ("ship", Some("abort"), Some("true"), true),
            ("dev", Some("unwind"), None, false),
            ("fast", Some("abort"), Some("off"), false),
            ("bench", None, None, true),
            ("test", None, None, false),
            ("unknown", None, None, false),
        ] {
            let profile = profile_settings(Some(&manifest), name);
            assert_eq!((profile.panic, profile.lto, profile.release), (panic, lto, release), "{name}");
        }
    }

    #[test]
    fn profile_settings_parses_eager_package_overrides_and_specs() {
        let manifest = toml_edit::Document::parse(r#"
            [profile.release]
            lto = "thin"
            [profile.release.package.syn]
            opt-level = 3
            [profile.release.package."proc-macro2@1.0.86"]
            opt-level = "s"
            [profile.release.package."quote:1.0.35"]
            opt-level = 2
            [profile.release.package."registry+https://github.com/rust-lang/crates.io-index#serde@1.0"]
            opt-level = 3
            [profile.release.package."path+file:///tmp/ws/my-pkg#0.1.0"]
            opt-level = 1
            [profile.release.package."git+https://github.com/org/git-dep?rev=abc#0.2.0"]
            opt-level = 2
            [profile.release.package.zero_int]
            opt-level = 0
            [profile.release.package.zero_str]
            opt-level = "0"
            [profile.release.package.debug_only]
            debug = true

            [profile.child]
            inherits = "release"
            [profile.child.package.syn]
            opt-level = 0
            [profile.child.package.extra]
            opt-level = "z"

            [profile.all_opt]
            inherits = "release"
            [profile.all_opt.package."*"]
            opt-level = 3

            [profile.all_reset]
            inherits = "all_opt"
            [profile.all_reset.package."*"]
            opt-level = 0
        "#).unwrap();

        let rel = profile_settings(Some(&manifest), "release");
        assert!(!rel.eager_all);
        assert_eq!(rel.eager_crates, ["git-dep", "my-pkg", "proc-macro2", "quote", "serde", "syn"]);

        let child = profile_settings(Some(&manifest), "child");
        assert!(!child.eager_all);
        assert_eq!(child.eager_crates, ["extra", "git-dep", "my-pkg", "proc-macro2", "quote", "serde"]);

        let all_opt = profile_settings(Some(&manifest), "all_opt");
        assert!(all_opt.eager_all);

        let all_reset = profile_settings(Some(&manifest), "all_reset");
        assert!(!all_reset.eager_all);
    }

    #[test]
    fn deferred_targets_match_backend_support() {
        for yes in [
            "aarch64-apple-darwin",
            "x86_64-apple-darwin",
            "aarch64-apple-ios",
            "x86_64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "aarch64-unknown-linux-gnu",
            "aarch64-unknown-linux-musl",
            "x86_64-pc-windows-msvc",
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "x86_64-uwp-windows-msvc",
        ] {
            assert!(is_deferred_target(yes), "{yes}");
        }
        for no in [
            "x86_64-unknown-linux-gnux32",
            "aarch64_be-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu_ilp32",
            "wasm32-unknown-unknown",
            "wasm32-wasip1",
            "i686-unknown-linux-gnu",
            "aarch64-pc-windows-msvc",
        ] {
            assert!(!is_deferred_target(no), "{no}");
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_size("500M"), Some(500_000_000));
        assert_eq!(parse_size("2g"), Some(2_000_000_000));
        assert_eq!(parse_size("1024"), Some(1024));
        assert_eq!(parse_size("x"), None);
    }

    #[test]
    fn cfg_expressions_are_evaluated() {
        let cfgs: Vec<String> = ["unix", "target_os=\"linux\"", "target_arch=\"x86_64\"", "target_feature=\"sse\"", "target_feature=\"sse2\"", "debug_assertions"].iter().map(|s| s.to_string()).collect();
        for yes in ["unix", " unix ", "target_os = \"linux\"", "target_os=\"linux\"", "target_feature = \"sse2\"", "all()", "all(unix, target_arch = \"x86_64\")", "any(windows, unix)", "not(windows)", "all(unix, not(any(windows, target_os = \"macos\")),)"] {
            assert_eq!(cfg_matches(yes, &cfgs), Some(true), "{yes}");
        }
        for no in ["windows", "target_os = \"macos\"", "target_os", "uni", "any()", "all(unix, windows)", "not(unix)", "target_feature = \"ss\""] {
            assert_eq!(cfg_matches(no, &cfgs), Some(false), "{no}");
        }
        for bad in ["", "unix)", "all(unix", "not(unix, windows)", "some(unix)", "target_os = linux", "unix windows", "all(unix windows)"] {
            assert_eq!(cfg_matches(bad, &cfgs), None, "{bad}");
        }
    }

    #[test]
    fn a_runner_is_the_triples_or_a_matching_cfgs() {
        let cwd = Path::new("where-cargo-runs");
        let words = |list: &[&str]| Some(list.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let unix = || vec!["unix".to_string(), "target_os=\"linux\"".to_string()];
        let never = || -> Vec<String> { panic!("no cfg is needed") };

        let config = toml_edit::Document::parse(r#"
            target.wasm32-wasip1.runner = "wasmtime  run --dir=."
            target.'cfg(windows)'.runner = "wine"
            target.'cfg(unix)'.linker = "cc"
            target.'cfg(unix)'.runner = ["env", "A=1 2"]
            target.x86_64-unknown-linux-gnu.linker = "cc"
            target.'cfg(not a cfg'.runner = "x"
        "#).unwrap();
        // The triple's own table wins, and rustc is not asked for its cfgs.
        assert_eq!(runner_in(&config, cwd, "wasm32-wasip1", never), words(&["wasmtime", "run", "--dir=."]));
        // A table without a runner leaves it to the cfg ones; an array keeps its words whole.
        assert_eq!(runner_in(&config, cwd, "x86_64-unknown-linux-gnu", unix), words(&["env", "A=1 2"]));
        assert_eq!(runner_in(&config, cwd, "x86_64-pc-windows-msvc", || vec!["windows".to_string()]), words(&["wine"]));
        assert_eq!(runner_in(&config, cwd, "thumbv7em-none-eabi", Vec::new), None);
        // Nothing to run with: no runner at all.
        let none = toml_edit::Document::parse(r#"
            target.'cfg(unix)'.linker = "cc"
            target.aarch64-apple-darwin.runner = ""
            target.'cfg(all())'.runner = []
            target.'cfg(any())'.runner = ["a", 1]
        "#).unwrap();
        assert_eq!(runner_in(&none, cwd, "aarch64-apple-darwin", never), None);
        assert_eq!(runner_in(&toml_edit::Document::new(), cwd, "aarch64-apple-darwin", never), None);
    }

    #[test]
    fn config_env_entries() {
        let parse = |text: &str| match Json::parse(text) {
            Some(Json::Obj(vars)) => vars,
            other => panic!("{other:?}"),
        };
        let vars = parse(r#"{"FORCED":{"force":true,"value":"forced"},"PLAIN":"yes","REL":{"relative":true,"value":"data/x"},"ODD":1,"NOVALUE":{"force":true}}"#);
        let root = Path::new("/work");
        assert_eq!(
            env_entries(&vars, Some(root)),
            [("FORCED".into(), "forced".into(), true), ("PLAIN".into(), "yes".into(), false), ("REL".into(), root.join("data/x").to_string_lossy().into_owned(), false)]
        );
        // Without a known root, a relative value stays as written.
        assert_eq!(env_entries(&vars, None)[2], ("REL".into(), "data/x".into(), false));
    }

    #[test]
    fn relative_runners_use_the_origin_of_the_program() {
        let cwd = std::env::current_dir().unwrap();
        let root = cwd.join("workspace #1");
        let file = root.join(".cargo/config.toml");
        let config = format!(
            "target.file.runner = [\n  'tools/run #1', # {}\n  'arg', # --config cli option\n]\ntarget.cli.runner = './local' # --config cli option\n",
            file.display()
        );
        let doc = toml_edit::Document::parse(config).unwrap();
        assert_eq!(runner_in(&doc, &cwd, "file", Vec::new).unwrap(), [root.join("tools/run #1").to_str().unwrap(), "arg"]);
        assert_eq!(runner_in(&doc, &cwd, "cli", Vec::new).unwrap(), [cwd.join("./local").to_str().unwrap()]);
    }

    #[test]
    fn package_variables_come_from_cargo_metadata() {
        let metadata = serde_json::json!({ "packages": [
            { "manifest_path": "/w/app/Cargo.toml", "authors": ["A <a@x>", "B"], "description": "An app", "homepage": null,
              "repository": "https://example.com/app", "license": "MIT", "license_file": null, "rust_version": "1.80", "readme": "README.md" },
            { "manifest_path": "/w/bare/Cargo.toml", "authors": [] },
        ] });
        let env = package_env_of(&metadata);
        let get = |manifest: &str, k: &str| env[Path::new(manifest)].iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()).unwrap();
        assert_eq!(get("/w/app/Cargo.toml", "CARGO_PKG_AUTHORS"), "A <a@x>:B");
        assert_eq!(get("/w/app/Cargo.toml", "CARGO_PKG_RUST_VERSION"), "1.80");
        assert_eq!(get("/w/app/Cargo.toml", "CARGO_PKG_HOMEPAGE"), "");
        // Unset fields are there, empty, as cargo sets them.
        assert_eq!(get("/w/bare/Cargo.toml", "CARGO_PKG_DESCRIPTION"), "");
        assert_eq!(env[Path::new("/w/bare/Cargo.toml")].len(), 8);
    }

    /// A tool replaced by another of the same length and modification time
    /// (renamed over it, as when a toolchain directory is moved) is asked
    /// again, not answered from the first one's cache.
    #[cfg(unix)]
    #[test]
    fn a_replaced_tool_is_not_answered_from_the_cache() {
        use std::os::unix::fs::PermissionsExt;
        let dir = crate::store::test_dir("tool-version-cache");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let script = |name: &str, hash: &str| {
            let path = dir.join(name);
            fs::write(&path, format!("#!/bin/sh\nprintf 'rustc 1.0.0 ({hash})\nhost: x\n'\n")).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        let (rustc, other) = (script("rustc", "aaaaaaaaa"), script("other", "bbbbbbbbb"));
        assert!(rustc_version(&rustc).unwrap().contains("aaaaaaaaa"));
        // Same path, length and modification time; another file.
        let time = fs::metadata(&rustc).unwrap().modified().unwrap();
        fs::rename(&other, &rustc).unwrap();
        fs::File::options().write(true).open(&rustc).unwrap().set_modified(time).unwrap();
        assert!(rustc_version(&rustc).unwrap().contains("bbbbbbbbb"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cargo_config_mentions_from_follows_the_directory() {
        let dir = store::test_dir("config-mentions-from");
        let caller = dir.join("caller");
        let target = dir.join("other");
        fs::create_dir_all(&caller).unwrap();
        fs::create_dir_all(target.join(".cargo")).unwrap();
        fs::write(target.join(".cargo/config.toml"), "[build]\nrustdocflags = [\"--cfg\", \"docsrs\"]\n").unwrap();
        assert!(!cargo_config_mentions_from(&caller, &["rustdocflags"]));
        assert!(cargo_config_mentions_from(&target, &["rustdocflags"]));
        let parsed = parse("-Z unstable-options -C other build");
        assert_eq!(invocation_dir(&parsed), std::env::current_dir().unwrap().join("other"));
        let nested = caller.join("nested");
        fs::create_dir_all(&nested).unwrap();
        let up = format!("{}/nested/..", caller.display());
        assert_eq!(
            invocation_dir(&parse(&format!("-Z unstable-options -C {up} build"))),
            fs::canonicalize(&caller).unwrap()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn exdev_note_parses_session_log_once_and_does_not_affect_summary() {
        assert_eq!(exdev_note(""), None);
        assert_eq!(exdev_note("hit\tfoo\t1024\t10\tcloned\n"), None);
        assert_eq!(exdev_note("exdev\t\n"), None);

        let log = "miss\ta\t0\t5\tstored\nexdev\t/mnt/ssd/forge-store\nexdev\t/mnt/ssd/forge-store\nhit\tb\t2048\t20\tcopy\n";
        let note = exdev_note(log).expect("expected exdev note");
        assert_eq!(
            note,
            "forge: note: store (/mnt/ssd/forge-store) and target are on different filesystems; reflinks disabled — move store with 'forge store config set --project <path>'"
        );
        let summary = summarize(log).expect("expected summary");
        assert!(summary.contains("1 unit from the store"), "{summary}");
        assert!(summary.contains("1 compiled (1 added to the store)"), "{summary}");
    }

    #[test]
    fn detects_replaced_rustc_wrapper_from_env_and_cargo_config() {
        let dir = store::test_dir("rustc-wrapper-config");
        let parent = dir.join("parent");
        let child = parent.join("child");
        let cargo_home = dir.join("cargo-home");
        fs::create_dir_all(parent.join(".cargo")).unwrap();
        fs::create_dir_all(child.join(".cargo")).unwrap();
        fs::create_dir_all(&cargo_home).unwrap();
        let dirs = || vec![child.join(".cargo"), parent.join(".cargo"), cargo_home.clone()];

        // Nothing configured.
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Ok(None));

        // CARGO_HOME config.toml.
        fs::write(cargo_home.join("config.toml"), "[build]\nrustc-wrapper = \"sccache\"\n").unwrap();
        let from_home = read_rustc_wrapper(dirs(), None, None).unwrap().unwrap();
        assert_eq!(from_home, ReplacedWrapper { source: "build.rustc-wrapper", value: "sccache".into() });
        let store_path = Path::new("/custom/forge-store");
        let native_path = Path::new("/custom/forge-home/native-cache");
        assert_eq!(
            wrapper_override_note(&from_home, false, store_path, Some(native_path)),
            "replacing build.rustc-wrapper=sccache for this build (first build populates /custom/forge-store and /custom/forge-home/native-cache)"
        );
        assert_eq!(
            wrapper_override_note(&from_home, false, store_path, None),
            "replacing build.rustc-wrapper=sccache for this build (first build populates /custom/forge-store)"
        );
        assert_eq!(
            wrapper_override_note(&from_home, true, store_path, Some(native_path)),
            "replacing build.rustc-wrapper=sccache for this build"
        );

        // Parent .cargo/config.toml overrides CARGO_HOME.
        fs::write(parent.join(".cargo/config.toml"), "[build]\nrustc-wrapper = \"/usr/local/bin/sccache\"\n").unwrap();
        assert_eq!(
            read_rustc_wrapper(dirs(), None, None),
            Ok(Some(ReplacedWrapper { source: "build.rustc-wrapper", value: "/usr/local/bin/sccache".into() }))
        );

        // Child empty string disables inherited build.rustc-wrapper.
        fs::write(child.join(".cargo/config.toml"), "[build]\nrustc-wrapper = \"\"\n").unwrap();
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Ok(None));
        fs::remove_file(child.join(".cargo/config.toml")).unwrap();

        // CARGO_BUILD_RUSTC_WRAPPER overrides config files; empty disables.
        assert_eq!(
            read_rustc_wrapper(dirs(), None, Some(OsStr::new("sccache"))),
            Ok(Some(ReplacedWrapper { source: "CARGO_BUILD_RUSTC_WRAPPER", value: "sccache".into() }))
        );
        assert_eq!(read_rustc_wrapper(dirs(), None, Some(OsStr::new(""))), Ok(None));

        // RUSTC_WRAPPER beats everything; empty disables.
        assert_eq!(
            read_rustc_wrapper(dirs(), Some(OsStr::new("env-wrap")), Some(OsStr::new("sccache"))),
            Ok(Some(ReplacedWrapper { source: "RUSTC_WRAPPER", value: "env-wrap".into() }))
        );
        assert_eq!(read_rustc_wrapper(dirs(), Some(OsStr::new("")), Some(OsStr::new("sccache"))), Ok(None));

        // `include` defers to cargo config resolution.
        fs::write(child.join(".cargo/config.toml"), "include = [\"other.toml\"]\n").unwrap();
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Err(()));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn eager_note_path_hashes_given_dir_not_process_cwd() {
        let mut cmd = Command::new("cargo");
        cmd.env("__FORGE_BACKEND_ID", "backend-1");
        let store = Path::new("/tmp/store");
        let cwd = std::env::current_dir().unwrap();
        let other = cwd.join("other-project");
        assert_ne!(eager_note_path(&cmd, store, &other), eager_note_path(&cmd, store, &cwd));
        assert_eq!(eager_note_path(&cmd, store, &other), eager_note_path(&cmd, store, &other));
    }
}

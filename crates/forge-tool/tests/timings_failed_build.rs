//! `forge timings` on a build that cargo refuses outright (an unknown flag):
//! cargo's error and exit code, and no report of a build that did not run.

use std::process::{Command, Output};

fn cargo_bin() -> std::ffi::OsString {
    std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into())
}

fn forge(dir: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge"))
        .args(args)
        .current_dir(dir)
        .env("FORGE_HOME", dir.join("forge-home"))
        .env("FORGE_CARGO", cargo_bin())
        .output()
        .unwrap()
}

#[test]
fn a_build_cargo_rejects_has_no_report() {
    let dir = std::env::temp_dir().join(format!("forge-timings-failed-build-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cargo = Command::new(cargo_bin()).args(["build", "--no-such-flag"]).current_dir(&dir).output().unwrap();
    for args in [&["timings", "--no-such-flag"][..], &["timings", "--json", "--no-such-flag"]] {
        let out = forge(&dir, args);
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), cargo.status.code(), "{args:?}: {stderr}");
        assert!(stderr.contains("--no-such-flag"), "{args:?}: cargo's error is shown: {stderr}");
        assert!(!stderr.contains("rustc invocations"), "{args:?}: {stderr}");
        assert_eq!(stdout, "", "{args:?}");
    }
    let _ = std::fs::remove_dir_all(dir);
}

//! `forge du` measures every directory it is given, and its usage says so.

use std::process::{Command, Output};

fn forge(dir: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge")).args(args).current_dir(dir).env("FORGE_HOME", dir.join("forge-home")).output().unwrap()
}

#[test]
fn du_takes_several_directories() {
    let dir = std::env::temp_dir().join(format!("forge-du-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["a", "b"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
        std::fs::write(dir.join(d).join("f"), vec![7u8; 10_000]).unwrap();
    }
    let out = forge(&dir, &["du", "a", "b"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(stdout.lines().filter(|l| l.starts_with("a: ") || l.starts_with("b: ")).count(), 2, "{stdout}");
    let help = forge(&dir, &["du", "--help"]);
    assert_eq!(String::from_utf8_lossy(&help.stdout).trim_end(), "usage: forge du [DIR]...");
    let bad = forge(&dir, &["du", "--bogus"]);
    assert_eq!(bad.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad.stderr).contains("usage: forge du [DIR]..."));
    let _ = std::fs::remove_dir_all(dir);
}

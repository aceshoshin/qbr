use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../.git/HEAD");
    println!("cargo:rerun-if-changed=../.git/refs/heads");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-changed=build.rs");

    // Archive builds (git archive tarballs shipped to measurement boxes)
    // have no .git; the shipper passes the true source commit explicitly.
    // The env override is honest only when set to the archived commit.
    println!("cargo:rerun-if-env-changed=QBR_ENGINE_SHA_OVERRIDE");
    let sha = std::env::var("QBR_ENGINE_SHA_OVERRIDE")
        .ok()
        .map(|sha| sha.trim().to_owned())
        .filter(|sha| !sha.is_empty())
        .or_else(|| {
            Command::new("git")
                .args(["rev-parse", "HEAD"])
                .current_dir("..")
                .output()
                .ok()
                .filter(|output| output.status.success())
                .and_then(|output| String::from_utf8(output.stdout).ok())
                .map(|sha| sha.trim().to_owned())
                .filter(|sha| !sha.is_empty())
        })
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=QBR_ENGINE_SHA={sha}");

    // Scope dirtiness to the Rust implementation. Unrelated experiments in
    // the shared worktree must not taint this engine's provenance. A failed
    // status query is conservatively dirty rather than falsely claiming a
    // clean build.
    let dirty = Command::new("git")
        .args([
            "status",
            "--porcelain=v1",
            "--untracked-files=normal",
            "--",
            "rust",
        ])
        .current_dir("..")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map_or(true, |output| !output.stdout.is_empty());
    println!("cargo:rustc-env=QBR_ENGINE_DIRTY={dirty}");
}

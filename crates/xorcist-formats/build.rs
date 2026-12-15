use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=XORCIST_BCPACK_TABLES");
    let path = env::var_os("XORCIST_BCPACK_TABLES").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("src/bcpack-tables.bin"));
    if env::var_os("XORCIST_BCPACK_TABLES").is_none() && !path.exists() {
        println!("cargo:rerun-if-changed=src");
        let empty = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR")).join("no-tables");
        std::fs::write(&empty, []).expect("write empty BCPack build input");
        println!("cargo:rustc-env=XORCIST_BCPACK_TABLES_FILE={}", empty.display());
        return;
    }
    println!("cargo:rerun-if-changed={}", path.display());
    let path = path.canonicalize().unwrap_or_else(|error| panic!(
        "Open BCPack tables at {}: {error}. Set XORCIST_BCPACK_TABLES to your local bcpack-tables.bin.",
        path.display(),
    ));
    let size = path.metadata().expect("read BCPack tables metadata").len();
    assert_eq!(size, 77_982, "Unexpected BCPack table size at {}", path.display());
    println!("cargo:rustc-env=XORCIST_BCPACK_TABLES_FILE={}", path.display());
}

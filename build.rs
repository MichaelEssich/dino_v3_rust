// build.rs — glibc 2.43 symbol version compatibility
//
// Compiles glibc_compat.S and links it into the binary. The assembly wrappers
// override the default (GLIBC_2.43) symbol resolution by defining hidden local
// versions that tail-call the old GLIBC_2.2.5 versions via .symver directives.
//
// This only affects the main binary (cargo:rustc-link is crate-scoped).

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let asm_file = manifest_dir.join("glibc_compat.S");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_file = out_dir.join("glibc_compat.o");

    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());

    let status = Command::new(&cc)
        .arg("-c")
        .arg(&asm_file)
        .arg("-o")
        .arg(&obj_file)
        .status()
        .expect("failed to compile glibc_compat.S");

    assert!(status.success(), "compiling glibc_compat.S failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-arg={}", obj_file.display());
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=glibc_compat.S");
}

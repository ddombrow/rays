// Let the binary find the OIDN shared libraries at run time without
// LD_LIBRARY_PATH: embed OIDN_DIR/lib as an rpath.
fn main() {
    println!("cargo:rerun-if-env-changed=OIDN_DIR");
    let Ok(dir) = std::env::var("OIDN_DIR") else { return };
    let lib = std::path::Path::new(&dir).join("lib");
    if !lib.join("libOpenImageDenoise.so").exists() {
        println!(
            "cargo:warning=OpenImageDenoise not found in {}; run `just setup` (scripts/fetch-oidn.sh)",
            lib.display()
        );
        return;
    }
    if cfg!(target_os = "linux") {
        // DT_RPATH, not the newer DT_RUNPATH: RUNPATH covers only the
        // binary's own dependencies, but OIDN's SYCL runtime (libur_loader)
        // dlopens its Level Zero adapter, which then is not found and the
        // GPU silently falls back to the CPU. RPATH is inherited.
        println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");
    }
    if cfg!(target_os = "linux") || cfg!(target_os = "macos") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    }
}

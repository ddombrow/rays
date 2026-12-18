fn main() {
    // Find the Open Image Denoise libraries at run time, as the rays CLI does
    // (see ../build.rs). No `rerun-if` line here: one would stop Cargo from
    // rerunning this script when sources change, and Tailwind needs that.
    if let Ok(dir) = std::env::var("OIDN_DIR") {
        let lib = std::path::Path::new(&dir).join("lib");
        if cfg!(target_os = "linux") && lib.exists() {
            // RPATH, not RUNPATH, so the GPU (SYCL) backend can load: see ../build.rs
            println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");
        }
        if cfg!(any(target_os = "linux", target_os = "macos")) && lib.exists() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
        }
    }

    // Scan the package for Tailwind classes and generate the stylesheet.
    topcoat::tailwind::BuildConfig::new()
        .input("styles.css")
        .render()
        .unwrap();

    // Download the Iconify sets used by `iconify_icon!` and stage them for compilation.
    topcoat::icon::iconify::BuildConfig::new()
        .icon_set("lucide")
        .stage()
        .unwrap();
}

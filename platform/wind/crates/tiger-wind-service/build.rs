fn main() {
    println!("cargo:rustc-check-cfg=cfg(ext_presenter)");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let linux_host = os == "linux" && std::env::var_os("CARGO_FEATURE_LINUX_HOST").is_some();
    if os == "macos" || linux_host {
        println!("cargo:rustc-cfg=ext_presenter");
    }
}

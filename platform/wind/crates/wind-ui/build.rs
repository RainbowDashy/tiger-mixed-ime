fn main() {
    println!("cargo:rustc-check-cfg=cfg(ext_presenter)");
    println!("cargo:rustc-check-cfg=cfg(mock_text)");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "macos" {
        println!("cargo:rustc-cfg=ext_presenter");
    }
    if os != "windows" && os != "macos" {
        println!("cargo:rustc-cfg=mock_text");
    }
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(ext_presenter)");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cfg=ext_presenter");
    }
}

//! Standalone host-side UniFFI binding generator (`uniffi/cli` only, zero engine deps).
#![forbid(unsafe_code)]

fn main() {
    uniffi::uniffi_bindgen_main()
}

//! Lets a graphics driver find the function of `src/memory/low_addresses.rs` in this crate's test programs; `apps/vesuvite/build.rs` does it for vesuvite.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg=-Wl,--export-dynamic-symbol=amdgpu_va_range_alloc");
    }
}

//! What the linker must do for the Linux program, here and not in a config file: `RUSTFLAGS` would switch that off.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    // A driver that is loaded later finds our function (`src/low.rs`) before libdrm's.
    println!("cargo:rustc-link-arg=-Wl,--export-dynamic-symbol=amdgpu_va_range_alloc");
}

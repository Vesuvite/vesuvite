//! See `linux`: the load is pinned by Linux calls, for the CCDs `/sys` names.

#[cfg(target_os = "linux")]
mod linux;

#[cfg(target_os = "linux")]
fn main() {
    linux::main();
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("placement_load runs on Linux only");
    std::process::exit(1);
}

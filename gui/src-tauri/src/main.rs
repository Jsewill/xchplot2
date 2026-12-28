#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

#[cfg(feature = "app")]
fn main() {
    xchplot2_gui::run()
}

#[cfg(not(feature = "app"))]
fn main() {
    eprintln!("This build contains only xchplot2-controller. Build with the default app feature for the native window.");
    std::process::exit(2)
}

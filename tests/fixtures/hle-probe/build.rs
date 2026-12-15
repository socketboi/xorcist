fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:xorcist-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}

use std::env;

fn main() {
    // keep the cli runnable outside cargo without setting the library path again
    if matches!(
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("linux" | "macos")
    ) && let Some(path) = env::var_os("DEP_TCH_LIBTORCH_LIB")
    {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", path.to_string_lossy());
    }
}

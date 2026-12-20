//! Cargo binary entry point. The Kathamo UI itself lives in src/frontend/.
//! src/bin means "binary executable target" in Rust, not a backend directory.
#[path = "../frontend/mod.rs"]
mod frontend;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(windows)]
    {
        // Child backend probes inherit this process error mode. Report loader
        // failures as exit codes instead of blocking on Windows error dialogs.
        #[link(name = "kernel32")]
        extern "system" {
            fn GetErrorMode() -> u32;
            fn SetErrorMode(mode: u32) -> u32;
        }
        // SAFETY: called once before any GUI workers start; preserves existing flags.
        unsafe { SetErrorMode(GetErrorMode() | 0x0001 | 0x0002 | 0x8000); }
    }
    frontend::run()
}

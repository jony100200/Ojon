//! Ojon CLI dispatch router and domain submodules.

pub mod audio;
pub mod lora;
pub mod patch;
pub mod ocr;
pub mod kld;
pub mod auto;
pub mod common;
pub mod diffusion;
pub mod echo;
pub mod flint;
pub mod gguf_tools;
pub mod inspect;
pub mod quant;
pub mod three_d;
pub mod uncensor;
pub mod w4a8;
pub mod checkpoint_merge;

use std::env;
use std::ffi::OsString;
use std::io;

pub fn run() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let cmd_os = args.next().unwrap_or_else(|| OsString::from("--help"));
    let cmd = match cmd_os.to_str() {
        Some(c) => c,
        None => return Err(common::invalid("command must be valid Unicode")),
    };

    if auto::handle(cmd, &mut args)? {
        return Ok(());
    }
    if inspect::handle(cmd, &mut args)? {
        return Ok(());
    }
    if quant::handle(cmd, &mut args)? {
        return Ok(());
    }
    if uncensor::handle(cmd, &mut args)? {
        return Ok(());
    }
    if flint::handle(cmd, &mut args)? {
        return Ok(());
    }
    if diffusion::handle(cmd, &mut args)? {
        return Ok(());
    }
    if ocr::handle(cmd, &mut args)? {
        return Ok(());
    }
    if kld::handle(cmd, &mut args)? {
        return Ok(());
    }
    if patch::handle(cmd, &mut args)? {
        return Ok(());
    }
    if lora::handle(cmd, &mut args)? {
        return Ok(());
    }
    if gguf_tools::handle(cmd, &mut args)? {
        return Ok(());
    }
    if checkpoint_merge::handle(cmd, &mut args)? {
        return Ok(());
    }
    if w4a8::handle(cmd, &mut args)? {
        return Ok(());
    }
    if three_d::handle(cmd, &mut args)? {
        return Ok(());
    }
    if echo::handle(cmd, &mut args)? {
        return Ok(());
    }
    if audio::handle(cmd, &mut args)? {
        return Ok(());
    }

    match cmd {
        "--help" | "-h" | "help" => common::usage(),
        _ => {
            common::usage();
            return Err(common::invalid("unknown command"));
        }
    }
    Ok(())
}

//! Explicit plan/run boundary for native checkpoint merging.
use crate::cli::common::{invalid, next_argument};
use ojon_backend::models::checkpoint_merge::{plan, read_recipe, run};
use std::{ffi::OsString, io, path::PathBuf};

pub fn handle(cmd: &str, mut args: impl Iterator<Item = OsString>) -> io::Result<bool> {
    if cmd == "checkpoint-merge-search" {
        let path = PathBuf::from(next_argument(&mut args, "merge search spec JSON")?);
        if args.next().is_some() {
            return Err(invalid("checkpoint-merge-search expects one JSON spec"));
        }
        use ojon_backend::models::checkpoint_merge::search;
        let spec = search::read(&path)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&search::run(&spec, |m| eprintln!("{m}"))?)?
        );
        return Ok(true);
    }
    if cmd != "checkpoint-merge-plan" && cmd != "checkpoint-merge-run" {
        return Ok(false);
    }
    let recipe = PathBuf::from(next_argument(&mut args, "merge recipe JSON")?);
    let output = PathBuf::from(next_argument(&mut args, "output safetensors")?);
    let mut confirm = false;
    for opt in args {
        if opt == "--confirm" && !confirm {
            confirm = true;
        } else {
            return Err(invalid("unexpected merge argument"));
        }
    }
    if cmd == "checkpoint-merge-run" && !confirm {
        return Err(invalid("checkpoint-merge-run requires --confirm"));
    }
    if cmd == "checkpoint-merge-plan" && confirm {
        return Err(invalid("plan is read-only; omit --confirm"));
    }
    let r = read_recipe(&recipe)?;
    let result = if cmd == "checkpoint-merge-plan" {
        plan(&r, &output)?
    } else {
        run(&r, &output, |m| eprintln!("{m}"))?
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(true)
}

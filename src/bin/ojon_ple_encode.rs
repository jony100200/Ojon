//! Bounded PQ25 encoding. GPU-first auto mode, exact CPU oracle, explicit overrides.
use ojon_backend::quant::ple::{
    encode_ple_range, load_ple_encoder, PleEncodeJob, PleGpuBackend, PleGpuVerification,
};
use ojon_backend::resource::{discover_runtime_gpu_devices, RuntimeGpuDevice};
use std::{env, path::{Path, PathBuf}, ffi::OsString};

fn ranked_devices(devices: &[RuntimeGpuDevice], intel: Option<PathBuf>, cuda: Option<PathBuf>, busy: &str)
    -> Vec<(PleGpuBackend, PathBuf)> {
    // Workers allocate one bounded batch; reserve a conservative GiB.
    const FLOOR:u64=1<<30;
    let mut choices=Vec::new();
    for (vendor,backend,worker) in [("intel",PleGpuBackend::Intel,intel),("nvidia",PleGpuBackend::Cuda,cuda)] {
        let Some(worker)=worker.filter(|p|p.is_file()) else {continue};
        if busy.split(',').any(|x|x.trim().eq_ignore_ascii_case(vendor) ||
            (vendor=="nvidia" && x.trim().eq_ignore_ascii_case("cuda"))) {continue;}
        let candidates:Vec<_>=devices.iter().filter(|d|d.vendor==vendor && !d.is_integrated).collect();
        // Native workers choose the default device. Fail closed if the
        // visible vendor has several distinct device names or low headroom.
        if candidates.is_empty() || candidates.iter().any(|d|d.name!=candidates[0].name){continue;}
        let free=candidates.iter().map(|d|d.free_vram_bytes).min().unwrap_or(0);
        if free>=FLOOR{choices.push((free,backend,worker));}
    }
    choices.sort_by_key(|x|std::cmp::Reverse(x.0));
    choices.into_iter().map(|(_,b,p)|(b,p)).collect()
}
fn worker(env_key:&str,stem:&str)->Option<PathBuf>{
    if let Some(p)=env::var_os(env_key){return Some(PathBuf::from(p));}
    let name=if cfg!(windows){format!("{stem}.exe")}else{stem.to_string()};
    env::current_exe().ok()?.parent().map(|p|p.join(name))
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args:Vec<OsString>=env::args_os().collect();
    // No explicit backend is the new default: auto with exact verification.
    if args.len()==9{args.insert(1,"auto".into());args.insert(2,"-".into());}
    if args.len()!=11 && args.len()!=13{
        return Err("usage: ojon_ple_encode [auto -|cpu -|cuda WORKER|intel WORKER] BASE_BOOK RESIDUAL_BOOK GRAM_F32 SOURCE SOURCE_BYTE_OFFSET HEAD ROWS OUTPUT_RAW [--experimental-sample-stride N]".into());
    }
    let backend=args[1].to_str().ok_or("invalid backend")?;
    let auto=backend=="auto" && args[2]=="-";
    let gpu=match backend{
        "auto" | "cpu" if args[2]=="-"=>None,
        "cuda"=>Some(PleGpuBackend::Cuda),
        "intel"=>Some(PleGpuBackend::Intel),
        _=>return Err("choose auto, cpu, cuda or intel; auto/cpu require worker '-'".into()),
    };
    let verification=if args.len()==13{
        if gpu.is_none() || args[11]!="--experimental-sample-stride"{
            return Err("sampling requires explicit GPU backend; auto is exact".into());
        }
        PleGpuVerification::Sampled{stride:args[12].to_str().ok_or("invalid stride")?.parse()?}
    }else{PleGpuVerification::Exact};
    let mut job=PleEncodeJob{
        gpu:gpu.map(|g|(g,PathBuf::from(&args[2]))),
        verification,source:PathBuf::from(&args[6]),
        offset:args[7].to_str().ok_or("invalid offset")?.parse()?,
        head:args[8].to_str().ok_or("invalid head")?.parse()?,
        rows:args[9].to_str().ok_or("invalid row count")?.parse()?,
        output:PathBuf::from(&args[10]),
    };
    job.validate()?;
    let encoder=load_ple_encoder(Path::new(&args[3]),Path::new(&args[4]),Path::new(&args[5]))?;
    let log=|line:&str|{if !line.starts_with("PQ25 rows encoded"){println!("{line}");}};
    if auto{
        let intel=worker("OJON_PLE_INTEL_WORKER","pq25-intel-worker");
        let cuda=worker("OJON_PLE_CUDA_WORKER","pq25-cuda-worker");
        let devices=if intel.as_ref().is_some_and(|p|p.is_file()) || cuda.as_ref().is_some_and(|p|p.is_file()){
            discover_runtime_gpu_devices()
        }else{Vec::new()};
        let busy=env::var("OJON_GPU_BUSY").unwrap_or_default();
        let candidates=ranked_devices(&devices,intel,cuda,&busy);
        for (b,path) in candidates{
            job.gpu=Some((b,path));
            println!("AUTO_GPU_ATTEMPT backend={b:?}");
            match encode_ple_range(&encoder,&job,log,||false){
                Ok(_)=>return Ok(()),
                Err(e)=>{
                    eprintln!("AUTO_GPU_REJECTED backend={b:?} error={e}");
                    let mut temp=job.output.as_os_str().to_os_string();temp.push(".partial");
                    if job.output.exists() || Path::new(&temp).exists(){return Err(e.into());}
                }
            }
        }
        job.gpu=None;
        println!("AUTO_CPU_FALLBACK no admitted GPU worker succeeded");
    }
    encode_ple_range(&encoder,&job,log,||false)?;
    Ok(())
}
fn main(){
    if let Err(e)=run(){eprintln!("PLE_ENCODE_FAILED: {e}");std::process::exit(1);}
}
#[cfg(test)]
mod tests{
    use super::*;
    fn dev(v:&str,n:&str,free:u64,i:bool)->RuntimeGpuDevice{
        RuntimeGpuDevice{runtime_id:"test".into(),vendor:v.into(),name:n.into(),
            total_vram_bytes:24<<30,free_vram_bytes:free<<30,is_integrated:i,telemetry_source:"fixture".into()}
    }
    #[test]fn auto_policy(){
        let w=env::current_exe().unwrap();
        let a=dev("intel","B60",20,false);let b=dev("nvidia","RTX",12,false);
        let pair=|ds:&[RuntimeGpuDevice],busy:&str|ranked_devices(ds,Some(w.clone()),Some(w.clone()),busy);
        assert_eq!(pair(&[a.clone(),b.clone()],"")[0].0,PleGpuBackend::Intel);
        assert_eq!(pair(&[a.clone(),b.clone()],"intel")[0].0,PleGpuBackend::Cuda);
        assert!(pair(&[a.clone(),b.clone()],"intel,cuda").is_empty());
        assert!(pair(&[dev("intel","iGPU",8,true)],"").is_empty());
        assert!(pair(&[dev("intel","B60",0,false)],"").is_empty());
        assert!(pair(&[a.clone(),dev("intel","B580",4,false)],"").is_empty());
        assert!(ranked_devices(&[a],None,None,"").is_empty());
    }
}

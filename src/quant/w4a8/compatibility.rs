//! Header-only structural compatibility check. Matching shapes do not prove semantic compatibility.
use super::convert::read_metadata;
use crate::models::weight_patch::read_safetensors_header;
use serde_json::{json, Value};
use std::{io, path::Path};

pub fn audit(left: &Path, right: &Path) -> io::Result<Value> {
    let a = read_safetensors_header(left)?;
    let b = read_safetensors_header(right)?;
    let ma = read_metadata(left)?;
    let mb = read_metadata(right)?;
    let mut missing = Vec::new();
    let mut extra = Vec::new();
    let mut shape = Vec::new();
    let mut dtype = Vec::new();
    let mut nonfloat = Vec::new();
    for (name, t) in &a {
        match b.get(name) {
            None => missing.push(name),
            Some(other) => {
                if t.shape != other.shape {
                    shape.push(json!({"name":name,"left":t.shape,"right":other.shape}));
                }
                if t.dtype != other.dtype {
                    dtype.push(json!({"name":name,"left":t.dtype,"right":other.dtype}));
                }
                if !matches!(t.dtype.as_str(), "BF16" | "F16" | "F32")
                    || !matches!(other.dtype.as_str(), "BF16" | "F16" | "F32")
                {
                    nonfloat.push(name);
                }
            }
        }
    }
    for name in b.keys() {
        if !a.contains_key(name) {
            extra.push(name);
        }
    }
    let packed = a.keys().chain(b.keys()).any(|name| {
        name.ends_with(".comfy_quant")
            || name.ends_with(".weight_s_rel")
            || name.ends_with(".weight_codebook")
    });
    let shapes_match = missing.is_empty() && extra.is_empty() && shape.is_empty() && !a.is_empty();
    Ok(
        json!({"schema":"ojon.safetensors_compatibility.v1","left":left,"right":right,
       "left_tensors":a.len(),"right_tensors":b.len(),"missing_in_right":missing,"extra_in_right":extra,
       "shape_mismatches":shape,"dtype_mismatches":dtype,"nonfloating_shared_tensors":nonfloat,
       "metadata_equal":ma==mb,"packed_format_detected":packed,"structural_match":shapes_match,
       "strict_float_merge_preflight":shapes_match&&dtype.is_empty()&&nonfloat.is_empty()&&!packed,
       "semantic_compatibility_verified":false,"quality_verified":false,
       "warning":"Header-only check; confirm architecture, conditioning, model lineage and runtime separately."}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::w4a8::st_writer::{header, Entry};
    use std::{fs, io::Write};
    #[test]
    fn rejects_shape_name_and_dtype_mismatch() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojon-o1-o5-{}-{stamp}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let a = dir.join("a.safetensors");
        let b = dir.join("b.safetensors");
        let write = |p: &Path, name: &str, shape: Vec<usize>, dtype: &'static str| {
            let bytes = shape.iter().product::<usize>() * 2;
            let mut f = fs::File::create(p).unwrap();
            f.write_all(&header(
                &[Entry {
                    name: name.into(),
                    dtype,
                    shape,
                    bytes: bytes as u64,
                }],
                &Default::default(),
            ))
            .unwrap();
            f.write_all(&vec![0; bytes]).unwrap();
        };
        write(&a, "w", vec![2, 4], "BF16");
        write(&b, "w", vec![2, 4], "BF16");
        assert_eq!(audit(&a, &b).unwrap()["strict_float_merge_preflight"], true);
        write(&b, "w", vec![4, 2], "F16");
        let r = audit(&a, &b).unwrap();
        assert_eq!(r["structural_match"], false);
        assert_eq!(r["dtype_mismatches"].as_array().unwrap().len(), 1);
        write(&b, "other", vec![2, 4], "BF16");
        assert_eq!(
            audit(&a, &b).unwrap()["strict_float_merge_preflight"],
            false
        );
    }
}

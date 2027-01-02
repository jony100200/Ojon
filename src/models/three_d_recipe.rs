//! 3D quant recipes: one small JSON file per model family says which block linears get which K-quant,
//! so the same `3d-quant` works for TRELLIS.2, Pixal3D, Direct3D-V3 and the next family without new
//! code. `draft` writes a first recipe from a `3d-probe` report (measured weight error); the geometry
//! gate (render and geometry checks on real generations) then decides what ships.
//!
//! ```json
//! { "schema": "ojon.3d_recipe.v1", "family": "trellis2-flow-dit", "default": "Q5_K",
//!   "rules": [ { "match": "*cross_attn.proj_linear*", "quant": "keep" },
//!              { "match": "blocks.*.mlp.mlp.2", "quant": "Q6_K" } ],
//!   "blocks": { "0": "Q6_K" } }
//! ```
//! Order of decision for a tensor: the first matching rule, then the block override, then `default`.
//! `"keep"` leaves the tensor at its source precision. Matching is on the full tensor name with `*`
//! standing for any run of characters.
use crate::quant::kquant::KQuant;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io;
use std::path::Path;

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

/// What a recipe decides for one tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    Keep,
    Quant(KQuant),
}

impl Choice {
    pub fn parse(s: &str) -> io::Result<Self> {
        Ok(match s {
            "keep" => Self::Keep,
            "Q4_K" | "Q4_K_M" => Self::Quant(KQuant::Q4K),
            "Q5_K" => Self::Quant(KQuant::Q5K),
            "Q6_K" => Self::Quant(KQuant::Q6K),
            other => return Err(bad(format!("recipe quant {other:?}: use keep, Q4_K, Q5_K or Q6_K"))),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Rule {
    #[serde(rename = "match")]
    pub pattern: String,
    pub quant: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Recipe {
    pub schema: String,
    pub family: String,
    pub default: String,
    #[serde(default)]
    pub rules: Vec<Rule>,
    #[serde(default)]
    pub blocks: BTreeMap<usize, String>,
    /// Free text: where the numbers came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// `*` matches any run of characters (including none); everything else is literal.
pub fn glob(pattern: &str, name: &str) -> bool {
    let (p, n) = (pattern.as_bytes(), name.as_bytes());
    let (mut i, mut j, mut star, mut mark) = (0, 0, None, 0);
    while j < n.len() {
        if i < p.len() && p[i] != b'*' && p[i] == n[j] {
            i += 1;
            j += 1;
        } else if i < p.len() && p[i] == b'*' {
            star = Some(i);
            mark = j;
            i += 1;
        } else if let Some(s) = star {
            i = s + 1;
            mark += 1;
            j = mark;
        } else {
            return false;
        }
    }
    p[i..].iter().all(|&c| c == b'*')
}

impl Recipe {
    pub fn load(path: &Path) -> io::Result<Self> {
        let r: Recipe = serde_json::from_slice(&std::fs::read(path)?).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        r.validate()?;
        Ok(r)
    }

    /// Every quant name parses and the schema is known; checked at load, never halfway through a run.
    pub fn validate(&self) -> io::Result<()> {
        if self.schema != "ojon.3d_recipe.v1" {
            return Err(bad(format!("unknown recipe schema {:?}", self.schema)));
        }
        Choice::parse(&self.default)?;
        for r in &self.rules {
            Choice::parse(&r.quant)?;
            if r.pattern.is_empty() {
                return Err(bad("empty rule pattern"));
            }
        }
        for q in self.blocks.values() {
            Choice::parse(q)?;
        }
        Ok(())
    }

    /// Decision for a block linear `name` in block `block`.
    pub fn choose(&self, name: &str, block: usize) -> Choice {
        // validate() ran at load, so parse cannot fail here.
        let pick = |s: &str| Choice::parse(s).unwrap_or(Choice::Keep);
        if let Some(r) = self.rules.iter().find(|r| glob(&r.pattern, name)) {
            return pick(&r.quant);
        }
        if let Some(q) = self.blocks.get(&block) {
            return pick(q);
        }
        pick(&self.default)
    }
}

/// A first recipe from a `3d-probe` report: kinds whose Q4 error is above `ratio` x the median kind
/// error are kept (if tiny) or raised to Q6_K; everything else gets `default`.
pub fn draft(probe: &Value, family: &str, default: &str, ratio: f64) -> io::Result<Recipe> {
    Choice::parse(default)?;
    let files = probe["files"].as_array().ok_or_else(|| bad("not an ojon.3d_probe_set.v1 report"))?;
    let mut kinds: Vec<(String, f64, u64)> = Vec::new();
    for f in files {
        for k in f["kinds"].as_array().into_iter().flatten() {
            if let (Some(kind), Some(e), Some(b)) = (k["kind"].as_str(), k["q4k"].as_f64(), k["source_bytes"].as_u64()) {
                kinds.push((kind.to_owned(), e, b));
            }
        }
    }
    if kinds.is_empty() {
        return Err(bad("probe report has no per-kind errors"));
    }
    let mut errs: Vec<f64> = kinds.iter().map(|k| k.1).collect();
    errs.sort_by(f64::total_cmp);
    let median = errs[errs.len() / 2];
    let mut rules: BTreeMap<String, String> = BTreeMap::new();
    for (kind, e, bytes) in &kinds {
        if *e > ratio * median {
            // Tiny tensors cost nothing to keep; larger sensitive ones get the most bits we quantize to.
            let q = if *bytes < 4 << 20 { "keep" } else { "Q6_K" };
            rules.insert(format!("*.{kind}.weight"), q.to_owned());
        }
    }
    Ok(Recipe {
        schema: "ojon.3d_recipe.v1".into(),
        family: family.into(),
        default: default.into(),
        rules: rules.into_iter().map(|(pattern, quant)| Rule { pattern, quant }).collect(),
        blocks: BTreeMap::new(),
        note: Some(format!("draft from 3d-probe: kinds with Q4_K error > {ratio} x median ({median:.4}) protected")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn glob_matches_like_a_shell_star() {
        assert!(glob("blocks.*.mlp.mlp.2.weight", "blocks.17.mlp.mlp.2.weight"));
        assert!(glob("*proj_linear*", "blocks.3.cross_attn.proj_linear.weight"));
        assert!(glob("*", ""));
        assert!(!glob("blocks.*.to_kv", "blocks.1.to_q"));
        assert!(glob("a*b*c", "axxbyyc") && !glob("a*b*c", "axxbyy"));
    }

    #[test]
    fn first_rule_then_block_then_default() {
        let r = Recipe {
            schema: "ojon.3d_recipe.v1".into(),
            family: "t".into(),
            default: "Q5_K".into(),
            rules: vec![
                Rule { pattern: "*proj_linear*".into(), quant: "keep".into() },
                Rule { pattern: "*mlp.mlp.2*".into(), quant: "Q6_K".into() },
            ],
            blocks: BTreeMap::from([(0, "Q6_K".into())]),
            note: None,
        };
        r.validate().unwrap();
        assert_eq!(r.choose("blocks.5.cross_attn.proj_linear.weight", 5), Choice::Keep);
        assert_eq!(r.choose("blocks.5.mlp.mlp.2.weight", 5), Choice::Quant(KQuant::Q6K));
        assert_eq!(r.choose("blocks.0.self_attn.to_qkv.weight", 0), Choice::Quant(KQuant::Q6K));
        assert_eq!(r.choose("blocks.9.self_attn.to_qkv.weight", 9), Choice::Quant(KQuant::Q5K));
        let mut broken = r.clone();
        broken.default = "Q3_K".into();
        assert!(broken.validate().is_err());
    }

    #[test]
    fn draft_protects_the_outlier_kinds() {
        let probe = json!({ "files": [ { "kinds": [
            { "kind": "self_attn.to_qkv", "q4k": 0.075, "source_bytes": 100_000_000u64 },
            { "kind": "mlp.mlp.0", "q4k": 0.074, "source_bytes": 100_000_000u64 },
            { "kind": "mlp.mlp.2", "q4k": 0.076, "source_bytes": 100_000_000u64 },
            { "kind": "cross_attn.proj_linear", "q4k": 0.103, "source_bytes": 50_000_000u64 },
            { "kind": "adaLN_modulation.1", "q4k": 0.084, "source_bytes": 1_000_000u64 } ] } ] });
        let r = draft(&probe, "pixal3d", "Q5_K", 1.1).unwrap();
        assert_eq!(r.choose("blocks.2.cross_attn.proj_linear.weight", 2), Choice::Quant(KQuant::Q6K));
        assert_eq!(r.choose("blocks.2.adaLN_modulation.1.weight", 2), Choice::Keep);
        assert_eq!(r.choose("blocks.2.mlp.mlp.0.weight", 2), Choice::Quant(KQuant::Q5K));
    }
}

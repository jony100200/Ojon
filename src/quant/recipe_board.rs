//! Recipes board: every measured recipe per model, with the best one marked.
//!
//! Two sources, both read-only:
//! - the measured-results ledger `OJON_PRODUCTION_RESULTS.csv` in the user's results folder
//!   (one row per model + quant/recipe, with size, speed, quality text and a keeper verdict);
//! - the stored family recipes in the recipe library (what `auto-quant` reuses automatically).
//!
//! "Best" is chosen only from recorded verdicts, never from invented scores: only a keep verdict
//! qualifies (held and rejected rows never do), the strongest wins, and a smaller file breaks a
//! tie. Reference/source rows are shown as the baseline and are never picked as best. Quality text
//! is shown exactly as recorded.
use std::io;
use std::path::Path;

/// File name of the measured-results ledger inside the results folder.
pub const RESULTS_FILE: &str = "OJON_PRODUCTION_RESULTS.csv";

#[derive(Clone, Debug, PartialEq)]
pub struct BoardRow {
    pub quant: String,
    pub producer: String,
    pub size_gb: Option<f64>,
    pub speed: String,
    pub quality: String,
    pub keeper: String,
    pub evidence: String,
    /// Source or comparator the others are measured against.
    pub reference: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelGroup {
    /// Category and exact variant, e.g. `Specialists/Nanbeige4.2-3B`.
    pub model: String,
    pub rows: Vec<BoardRow>,
    /// Index into `rows` of the best recipe, if any row qualifies.
    pub best: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StoredRecipe {
    pub signature: String,
    pub preset: String,
    pub measured_on: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Board {
    pub groups: Vec<ModelGroup>,
    pub stored: Vec<StoredRecipe>,
    /// Why the ledger could not be read, if it could not.
    pub ledger_problem: Option<String>,
}

/// Lowest rank that may be called "best": a held or rejected recipe never is.
pub const KEEP_RANK: u8 = 3;

/// Rank of a keeper verdict; higher is better. `None` means never "best".
pub fn verdict_rank(keeper: &str) -> Option<u8> {
    let k = keeper.trim().to_ascii_uppercase();
    if k.starts_with("REJECT") || k == "KEEP_REFERENCE" || k.is_empty() {
        return None;
    }
    Some(match k.as_str() {
        "KEEP_ESTABLISHED_ROUTE" => 6,
        "KEEP_TESTED_WORKFLOW" => 5,
        "KEEP_CANDIDATE" => 4,
        "KEEP_HISTORICAL_ACCEPTED" => 3,
        _ if k.starts_with("KEEP") => 3,
        "HOLD_EVIDENCE" => 2,
        _ if k.starts_with("HOLD") => 1,
        _ => return None,
    })
}

/// Plain-words label for a keeper verdict.
pub fn verdict_label(keeper: &str) -> &'static str {
    match keeper.trim().to_ascii_uppercase().as_str() {
        "KEEP_ESTABLISHED_ROUTE" => "Proven route",
        "KEEP_TESTED_WORKFLOW" => "Tested",
        "KEEP_CANDIDATE" => "Candidate",
        "KEEP_HISTORICAL_ACCEPTED" => "Accepted before",
        "KEEP_REFERENCE" => "Reference",
        "HOLD_EVIDENCE" => "Hold: evidence",
        k if k.starts_with("REJECT") => "Rejected",
        k if k.starts_with("HOLD") => "Hold",
        k if k.starts_with("KEEP") => "Keep",
        _ => "Unrated",
    }
}

/// RFC 4180 CSV: quoted fields, doubled quotes, CRLF or LF, optional UTF-8 BOM.
pub fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if quoted {
            match c {
                '"' if chars.peek() == Some(&'"') => {
                    field.push('"');
                    chars.next();
                }
                '"' => quoted = false,
                _ => field.push(c),
            }
            continue;
        }
        match c {
            '"' => quoted = true,
            ',' => row.push(std::mem::take(&mut field)),
            '\r' => {}
            '\n' => {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
            }
            _ => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows.retain(|r| r.iter().any(|f| !f.trim().is_empty()));
    rows
}

fn recorded(v: &str) -> String {
    let v = v.trim();
    if v.eq_ignore_ascii_case("NOT_RECORDED") || v.eq_ignore_ascii_case("NOT_RUN") {
        String::new()
    } else {
        v.to_string()
    }
}

/// Group ledger rows by model and mark the best recipe of each.
pub fn groups_from_csv(text: &str) -> io::Result<Vec<ModelGroup>> {
    let rows = parse_csv(text);
    let header = rows
        .first()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "results ledger is empty"))?;
    let col = |name: &str| {
        header
            .iter()
            .position(|h| h.trim().eq_ignore_ascii_case(name))
    };
    let need = |name: &str| {
        col(name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("results ledger has no {name} column"),
            )
        })
    };
    let (model, quant, keeper) = (need("Model")?, need("Quant")?, need("Keeper")?);
    let (producer, size, speed, quality, evidence) = (
        col("Producer"),
        col("SizeGB"),
        col("InferenceSpeed"),
        col("Quality"),
        col("Evidence"),
    );
    let get = |r: &[String], i: Option<usize>| {
        i.and_then(|i| r.get(i))
            .map_or(String::new(), |v| v.trim().to_string())
    };
    let mut groups: Vec<ModelGroup> = Vec::new();
    for r in rows.iter().skip(1) {
        let name = get(r, Some(model));
        if name.is_empty() {
            continue;
        }
        let producer_text = get(r, producer);
        let keeper_text = get(r, Some(keeper));
        let row = BoardRow {
            quant: get(r, Some(quant)),
            reference: keeper_text.eq_ignore_ascii_case("KEEP_REFERENCE")
                || producer_text.eq_ignore_ascii_case("REFERENCE_OR_SOURCE"),
            producer: producer_text,
            size_gb: get(r, size)
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0),
            speed: recorded(&get(r, speed)),
            quality: recorded(&get(r, quality)),
            keeper: keeper_text,
            evidence: get(r, evidence),
        };
        match groups.iter_mut().find(|g| g.model == name) {
            Some(g) => g.rows.push(row),
            None => groups.push(ModelGroup {
                model: name,
                rows: vec![row],
                best: None,
            }),
        }
    }
    for g in &mut groups {
        g.best = best_index(&g.rows);
    }
    Ok(groups)
}

fn best_index(rows: &[BoardRow]) -> Option<usize> {
    rows.iter()
        .enumerate()
        .filter(|(_, r)| !r.reference)
        .filter_map(|(i, r)| {
            verdict_rank(&r.keeper)
                .filter(|rank| *rank >= KEEP_RANK)
                .map(|rank| (i, rank, r.size_gb))
        })
        .max_by(|a, b| {
            a.1.cmp(&b.1).then_with(|| {
                // smaller file wins a tie; an unknown size loses to a known one
                let (x, y) = (a.2.unwrap_or(f64::INFINITY), b.2.unwrap_or(f64::INFINITY));
                y.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal)
            })
        })
        .map(|(i, _, _)| i)
}

/// Stored family recipes (`<library>/<signature>/<preset>/entry.json`).
pub fn stored_recipes(library: &Path) -> Vec<StoredRecipe> {
    let mut out = Vec::new();
    for fam in std::fs::read_dir(library).into_iter().flatten().flatten() {
        for preset in std::fs::read_dir(fam.path())
            .into_iter()
            .flatten()
            .flatten()
        {
            if !preset.path().join("recipe-receipt.json").is_file() {
                continue;
            }
            let measured_on = std::fs::read(preset.path().join("entry.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|v| {
                    v.get("measured_on")
                        .and_then(|m| m.as_str())
                        .map(str::to_owned)
                })
                .unwrap_or_default();
            out.push(StoredRecipe {
                signature: fam.file_name().to_string_lossy().into_owned(),
                preset: preset.file_name().to_string_lossy().into_owned(),
                measured_on,
            });
        }
    }
    out.sort_by(|a, b| (&a.signature, &a.preset).cmp(&(&b.signature, &b.preset)));
    out
}

/// The Recipes board keeps its folder choice in its own file next to Ojon's settings,
/// never in `settings.json`, so older Ojon builds keep reading their settings unchanged.
pub fn folder_file() -> io::Result<std::path::PathBuf> {
    let library = crate::quant::recipe_library::library_dir()?;
    let base = library.parent().map(Path::to_path_buf).unwrap_or(library);
    Ok(base.join("recipes-board.json"))
}

/// The saved results folder, if one was chosen.
pub fn saved_results_folder() -> Option<String> {
    let bytes = std::fs::read(folder_file().ok()?).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    v.get("results_directory")?.as_str().map(str::to_owned).filter(|s| !s.is_empty())
}

/// Remember the results folder for the Recipes board.
pub fn save_results_folder(folder: &str) -> io::Result<()> {
    let path = folder_file()?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let body = serde_json::json!({ "schema": "ojon.recipes_board.v1", "results_directory": folder });
    std::fs::write(path, serde_json::to_vec_pretty(&body)?)
}

/// Load the whole board. A missing or unreadable ledger is reported, not fatal.
pub fn load(results_dir: Option<&Path>, library: Option<&Path>) -> Board {
    let mut board = Board {
        stored: library.map(stored_recipes).unwrap_or_default(),
        ..Board::default()
    };
    match results_dir {
        None => {
            board.ledger_problem =
                Some("Choose the folder that holds your measured results.".into())
        }
        Some(dir) => match std::fs::read_to_string(dir.join(RESULTS_FILE)) {
            Ok(text) => match groups_from_csv(&text) {
                Ok(groups) => board.groups = groups,
                Err(e) => board.ledger_problem = Some(e.to_string()),
            },
            Err(_) => {
                board.ledger_problem = Some(format!("{RESULTS_FILE} was not found in that folder."))
            }
        },
    }
    board
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEDGER: &str = "\u{feff}Model,Quant,Producer,SizeGB,SizeDecision,BuildSeconds,InferenceSpeed,Quality,Keeper,ArtifactState,Evidence\r\n\
LLM/A,Q6_K comparator,REFERENCE_OR_SOURCE,51.0,SIZE_UNDECIDED,NOT_RECORDED,NOT_RECORDED,Reference,KEEP_REFERENCE,X,ev0\r\n\
LLM/A,Ojon V1,OJON,6.1,S,NOT_RECORDED,23.8 tok/s,\"8/8, strict 5/8\",KEEP_CANDIDATE,X,ev1\r\n\
LLM/A,Ojon V2,OJON,4.9,S,NOT_RECORDED,17 tok/s,\"said \"\"ok\"\"\",KEEP_CANDIDATE,X,ev2\r\n\
LLM/A,Ojon V3,OJON,3.0,S,NOT_RECORDED,NOT_RECORDED,bad,REJECT,X,ev3\r\n\
LLM/B,only hold,OJON,2.0,S,NOT_RECORDED,NOT_RECORDED,pending,HOLD,X,ev4\r\n\
LLM/C,ref only,REFERENCE_OR_SOURCE,9.0,S,NOT_RECORDED,NOT_RECORDED,src,KEEP_REFERENCE,X,ev5\r\n";

    #[test]
    fn csv_handles_quotes_commas_and_bom() {
        let rows = parse_csv(LEDGER);
        assert_eq!(rows.len(), 7);
        assert_eq!(rows[0][0], "Model");
        assert_eq!(rows[2][7], "8/8, strict 5/8");
        assert_eq!(rows[3][7], "said \"ok\"");
    }

    #[test]
    fn best_is_strongest_verdict_then_smallest_and_never_reference_or_rejected() {
        let g = groups_from_csv(LEDGER).unwrap();
        assert_eq!(g.len(), 3);
        // A: two candidates tie on verdict; the 4.9 GB one wins; the 3.0 GB reject and the reference never win.
        assert_eq!(
            g[0].best.map(|i| g[0].rows[i].quant.as_str()),
            Some("Ojon V2")
        );
        assert!(g[0].rows[0].reference);
        assert_eq!(g[0].rows[0].speed, "");
        // B: a held row is never best; C: references only, so no best.
        assert_eq!(g[1].best, None);
        assert_eq!(g[2].best, None);
    }

    #[test]
    fn verdict_order_and_labels() {
        assert!(verdict_rank("KEEP_ESTABLISHED_ROUTE") > verdict_rank("KEEP_CANDIDATE"));
        assert!(verdict_rank("KEEP_CANDIDATE") > verdict_rank("HOLD"));
        assert_eq!(verdict_rank("REJECT_OR_HOLD_GATE"), None);
        assert_eq!(verdict_label("KEEP_TESTED_WORKFLOW"), "Tested");
        assert_eq!(verdict_label("REJECT"), "Rejected");
    }

    #[test]
    fn missing_ledger_is_reported_not_fatal() {
        let b = load(Some(Path::new("Z:/definitely/not/here")), None);
        assert!(b.groups.is_empty() && b.ledger_problem.is_some());
        assert!(load(None, None).ledger_problem.is_some());
    }

    #[test]
    fn missing_required_column_is_an_error() {
        assert!(groups_from_csv("Model,Quant\nA,B\n").is_err());
    }
}

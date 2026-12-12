//! Builds DTM tablebases and saves one file per endgame (`KQvKR.dtm`, ...).
//!
//! ```text
//! dtm-build <output-dir> [ENDGAME...] [--force]
//! ```
//!
//! With no endgame, builds every pawnless endgame up to 4 pieces. Endgames
//! are names such as `KQvKR` or `KRRvK`, in either orientation; the endgames
//! they reach by captures are built (and saved) too. Tables already in the
//! output directory are loaded instead of rebuilt, unless `--force`.
//!
//! Tables are built on all cores (set `RAYON_NUM_THREADS` to cap it). Each
//! 4-piece table takes about 5 MB on disk and in memory.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use oxidenet::tablebase::{MAX_PIECES, Material, Tablebase};
use oxidenet::types::Color;

struct Args {
    output: PathBuf,
    endgames: Vec<Material>,
    force: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut output = None;
    let mut endgames = Vec::new();
    let mut force = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--force" => force = true,
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}")),
            _ if output.is_none() => output = Some(PathBuf::from(arg)),
            _ => {
                let m = Material::parse(&arg)
                    .ok_or_else(|| format!("{arg}: not a pawnless endgame like KQvKR"))?;
                if m.piece_count() > MAX_PIECES {
                    return Err(format!("{arg}: more than {MAX_PIECES} pieces"));
                }
                if m.is_insufficient() {
                    return Err(format!("{arg}: insufficient material, no table needed"));
                }
                endgames.push(m.canonical());
            }
        }
    }
    let output = output.ok_or("expected <output-dir> [ENDGAME...] [--force]")?;
    if endgames.is_empty() {
        endgames = Material::all(MAX_PIECES);
    }
    Ok(Args {
        output,
        endgames,
        force,
    })
}

/// `endgames` plus everything they reach by captures, smallest first.
fn with_dependencies(endgames: &[Material]) -> Vec<Material> {
    let mut out: Vec<Material> = Vec::new();
    let mut todo = endgames.to_vec();
    while let Some(m) = todo.pop() {
        if m.is_insufficient() || out.contains(&m) {
            continue;
        }
        out.push(m);
        todo.extend(m.captures());
    }
    out.sort_by_key(|m| (m.piece_count(), m.to_string()));
    out
}

fn run(args: Args) -> Result<(), String> {
    std::fs::create_dir_all(&args.output).map_err(|e| format!("{}: {e}", args.output.display()))?;
    let mut tb = if args.force {
        Tablebase::new()
    } else {
        Tablebase::load_dir(&args.output).map_err(|e| e.to_string())?
    };
    for m in with_dependencies(&args.endgames) {
        if tb.table(m).is_some() {
            println!("{:<6}  already in {}", m.to_string(), args.output.display());
            continue;
        }
        let start = Instant::now();
        tb.build(m);
        let table = tb.table(m).expect("just built");
        let path = args.output.join(table.file_name());
        table
            .save(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        println!(
            "{:<6}  {:6.1}s  longest mate: white to move {:>3} moves, black to move {:>3} moves",
            m.to_string(),
            start.elapsed().as_secs_f64(),
            table.longest_win(Color::White).div_ceil(2),
            table.longest_win(Color::Black).div_ceil(2),
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("dtm-build: {e}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dtm-build: {e}");
            ExitCode::FAILURE
        }
    }
}

//! Converts a SCID database (.si4 or .si5) into an OxideNET `.oxg` game file.
//!
//! ```text
//! scid-convert <database.si5|.si4> <output.oxg> [--min-elo N] [--id-base N] [--limit N]
//! ```
//!
//! Each game's id is `id-base + its index in the database`. Give each source
//! database its own `--id-base` so that ids stay unique across files.
//! `--limit N` stops after N games have been written (filtered games don't count).
//!
//! Games are decoded and parsed on all cores (set `RAYON_NUM_THREADS` to cap
//! it) and written in database order, so the output doesn't depend on the
//! thread count.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use chess_scid_rw::{Si4Database, Si4Paths, Si5Database, Si5Paths};
use oxidenet::gamefile::{GameRecord, GameWriter};
use oxidenet::pgn::parse_game;
use rayon::prelude::*;

/// Games converted in parallel per batch, before being written in order.
const CHUNK: usize = 16_384;
/// Progress is printed every this many games (a multiple of `CHUNK`).
const PROGRESS_EVERY: usize = 32 * CHUNK;

struct Args {
    input: PathBuf,
    output: PathBuf,
    min_elo: u16,
    id_base: u64,
    limit: Option<u64>,
}

fn parse_args() -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut min_elo = 0;
    let mut id_base = 0;
    let mut limit = None;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--min-elo" => {
                min_elo = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or("--min-elo needs a number")?
            }
            "--id-base" => {
                id_base = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or("--id-base needs a number")?
            }
            "--limit" => {
                limit = Some(
                    it.next()
                        .and_then(|v| v.parse().ok())
                        .ok_or("--limit needs a number")?,
                )
            }
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}")),
            _ => positional.push(PathBuf::from(arg)),
        }
    }
    let [input, output] = <[PathBuf; 2]>::try_from(positional)
        .map_err(|_| "expected <database.si5|.si4> <output.oxg>".to_string())?;
    Ok(Args {
        input,
        output,
        min_elo,
        id_base,
        limit,
    })
}

/// The two SCID database versions share an API but not a trait.
enum Database {
    Si4(Si4Database),
    Si5(Si5Database),
}

impl Database {
    fn open(path: &Path) -> Result<Self, String> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        match ext.to_ascii_lowercase().as_str() {
            "si4" => Si4Database::open(&Si4Paths::from_index_path(path))
                .map(Database::Si4)
                .map_err(|e| e.to_string()),
            "si5" => Si5Database::open(&Si5Paths::from_index_path(path))
                .map(Database::Si5)
                .map_err(|e| e.to_string()),
            _ => Err(format!("{}: expected a .si4 or .si5 file", path.display())),
        }
    }

    fn game_count(&self) -> usize {
        match self {
            Database::Si4(db) => db.game_count(),
            Database::Si5(db) => db.game_count(),
        }
    }

    fn game_pgn(&self, n: usize) -> Result<String, String> {
        match self {
            Database::Si4(db) => db.game_pgn(n),
            Database::Si5(db) => db.game_pgn(n),
        }
        .map_err(|e| e.to_string())
    }
}

#[derive(Default)]
struct Stats {
    written: u64,
    decode_errors: u64,
    pgn_errors: u64,
    empty: u64,
    below_elo: u64,
}

/// What became of one database game.
enum Converted {
    Keep(GameRecord),
    DecodeError(String),
    PgnError(String),
    Empty,
    BelowElo,
}

/// Decodes game `n` and turns it into a record, or says why it is skipped.
fn convert(db: &Database, n: usize, args: &Args) -> Converted {
    let pgn = match db.game_pgn(n) {
        Ok(pgn) => pgn,
        Err(e) => return Converted::DecodeError(e),
    };
    let game = match parse_game(&pgn) {
        Ok(g) => g,
        Err(e) => return Converted::PgnError(e.to_string()),
    };
    if game.moves.is_empty() {
        return Converted::Empty;
    }
    let elo = |tag| {
        game.tag(tag)
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(0)
    };
    let (white_elo, black_elo) = (elo("WhiteElo"), elo("BlackElo"));
    if white_elo.min(black_elo) < args.min_elo {
        return Converted::BelowElo;
    }
    Converted::Keep(GameRecord {
        game_id: args.id_base + n as u64,
        white_elo,
        black_elo,
        outcome: game.outcome,
        start_fen: game.start_fen,
        moves: game.moves,
    })
}

fn run(args: &Args) -> Result<Stats, String> {
    let db = Database::open(&args.input)?;
    let total = db.game_count();
    eprintln!(
        "{}: {total} games, {} threads",
        args.input.display(),
        rayon::current_num_threads()
    );

    let mut writer =
        GameWriter::create(&args.output).map_err(|e| format!("{}: {e}", args.output.display()))?;
    let mut stats = Stats::default();

    'chunks: for start in (0..total).step_by(CHUNK) {
        if start % PROGRESS_EVERY == 0 && start > 0 {
            eprintln!("  {start}/{total}");
        }
        let end = (start + CHUNK).min(total);
        let outcomes: Vec<Converted> = (start..end)
            .into_par_iter()
            .map(|n| convert(&db, n, args))
            .collect();

        // Written and counted in database order, as a sequential run would.
        for (n, converted) in (start..end).zip(outcomes) {
            if args.limit.is_some_and(|limit| stats.written >= limit) {
                break 'chunks;
            }
            match converted {
                Converted::Keep(record) => {
                    writer
                        .write(&record)
                        .map_err(|e| format!("{}: {e}", args.output.display()))?;
                    stats.written += 1;
                }
                Converted::DecodeError(e) => {
                    stats.decode_errors += 1;
                    eprintln!("game {n}: SCID decode failed: {e}");
                }
                Converted::PgnError(e) => {
                    stats.pgn_errors += 1;
                    eprintln!("game {n}: {e}");
                }
                Converted::Empty => stats.empty += 1,
                Converted::BelowElo => stats.below_elo += 1,
            }
        }
    }

    writer
        .finish()
        .map_err(|e| format!("{}: {e}", args.output.display()))?;
    Ok(stats)
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            eprintln!(
                "usage: scid-convert <database.si5|.si4> <output.oxg> [--min-elo N] [--id-base N] [--limit N]"
            );
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(s) => {
            eprintln!(
                "wrote {} games to {} (skipped: {} SCID decode errors, {} PGN errors, {} empty, {} below Elo)",
                s.written,
                args.output.display(),
                s.decode_errors,
                s.pgn_errors,
                s.empty,
                s.below_elo
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

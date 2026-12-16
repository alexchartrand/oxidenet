//! Writes endgame training games to an `.oxg` file (docs/loopnet.md, "Endgames:
//! learning to mate", fix 3).
//!
//! ```text
//! endgame-gen <tablebase-dir> <output.oxg> [ENDGAME...] [--games N] [--seed S] [--long-mates]
//! ```
//!
//! Each game starts from a random won position of one of the endgames (taken
//! in turn), with a random board symmetry and either color attacking. The
//! winning side plays a random fastest mate, the defender a random slowest
//! loss, until mate. Games have a custom start FEN, Elo 0 and the mating
//! side's win as result. The same seed writes the same file.
//!
//! Start positions are drawn uniformly over each table's positions, so some
//! endgames get mostly short games (KRRvK and KQQvK average 8 and 4 plies).
//! With `--long-mates`, each game first draws a mate length uniformly among
//! the lengths the endgame has, then a position of that length, so long
//! mates are as common as short ones.
//!
//! The default endgames are the ones with real winning chances: KQvK, KRvK,
//! KBBvK, KBNvK, KRRvK, KQQvK, KQvKR, KRvKB, KRvKN, KQvKB, KQvKN. Their
//! tables (and the tables they reach by captures) must be in
//! `<tablebase-dir>`; build them with `dtm-build`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use oxidenet::endgame::{Rng, Starts, random_game};
use oxidenet::gamefile::GameWriter;
use oxidenet::pgn::Outcome;
use oxidenet::tablebase::{MAX_PIECES, Material, Tablebase};

const DEFAULT_ENDGAMES: [&str; 11] = [
    "KQvK", "KRvK", "KBBvK", "KBNvK", "KRRvK", "KQQvK", "KQvKR", "KRvKB", "KRvKN", "KQvKB", "KQvKN",
];

struct Args {
    tablebases: PathBuf,
    output: PathBuf,
    endgames: Vec<Material>,
    games: u64,
    seed: u64,
    long_mates: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut paths = Vec::new();
    let mut endgames = Vec::new();
    let mut games = 100_000;
    let mut seed = 0;
    let mut long_mates = false;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| -> Result<u64, String> {
            let v = it.next().ok_or_else(|| format!("{name} needs a value"))?;
            v.parse().map_err(|_| format!("{name}: not a number: {v}"))
        };
        match arg.as_str() {
            "--games" => games = value("--games")?,
            "--seed" => seed = value("--seed")?,
            "--long-mates" => long_mates = true,
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}")),
            _ if paths.len() < 2 => paths.push(PathBuf::from(arg)),
            _ => {
                let m = Material::parse(&arg)
                    .ok_or_else(|| format!("{arg}: not a pawnless endgame like KQvKR"))?;
                if m.piece_count() > MAX_PIECES {
                    return Err(format!("{arg}: more than {MAX_PIECES} pieces"));
                }
                if m.is_insufficient() {
                    return Err(format!("{arg}: insufficient material, nobody can mate"));
                }
                endgames.push(m.canonical());
            }
        }
    }
    let [tablebases, output]: [PathBuf; 2] = paths
        .try_into()
        .map_err(|_| "expected <tablebase-dir> <output.oxg> [ENDGAME...] [--games N] [--seed S] [--long-mates]")?;
    if endgames.is_empty() {
        endgames = DEFAULT_ENDGAMES
            .iter()
            .map(|n| Material::parse(n).expect("valid name"))
            .collect();
    }
    Ok(Args {
        tablebases,
        output,
        endgames,
        games,
        seed,
        long_mates,
    })
}

#[derive(Default)]
struct Stats {
    games: u64,
    plies: u64,
    longest: usize,
    white_wins: u64,
}

fn run(args: Args) -> Result<(), String> {
    let tb = Tablebase::load_dir(&args.tablebases)
        .map_err(|e| format!("{}: {e}", args.tablebases.display()))?;
    let starts = args
        .endgames
        .iter()
        .map(|&m| {
            let starts = if args.long_mates {
                Starts::by_mate_length(&tb, m)
            } else {
                Starts::uniform(&tb, m)
            };
            starts.ok_or_else(|| {
                format!(
                    "no {m} table in {} (build it with dtm-build)",
                    args.tablebases.display()
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let start = Instant::now();
    let mut rng = Rng::new(args.seed);
    let mut out =
        GameWriter::create(&args.output).map_err(|e| format!("{}: {e}", args.output.display()))?;
    let mut stats: Vec<Stats> = args.endgames.iter().map(|_| Stats::default()).collect();
    for id in 0..args.games {
        let k = (id % args.endgames.len() as u64) as usize;
        let m = args.endgames[k];
        let rec = random_game(&tb, &starts[k], id, &mut rng)
            .map_err(|e| format!("{m}: {e}"))?
            .ok_or_else(|| format!("{m}: no won position found"))?;
        out.write(&rec)
            .map_err(|e| format!("{}: {e}", args.output.display()))?;
        let s = &mut stats[k];
        s.games += 1;
        s.plies += rec.moves.len() as u64;
        s.longest = s.longest.max(rec.moves.len());
        s.white_wins += u64::from(rec.outcome == Outcome::WhiteWins);
    }
    out.finish()
        .map_err(|e| format!("{}: {e}", args.output.display()))?;

    println!(
        "{:<6}  {:>8}  {:>10}  {:>11}  {:>10}",
        "", "games", "avg plies", "max plies", "white wins"
    );
    for (m, s) in args.endgames.iter().zip(&stats) {
        println!(
            "{:<6}  {:>8}  {:>10.1}  {:>11}  {:>9.0}%",
            m.to_string(),
            s.games,
            s.plies as f64 / s.games.max(1) as f64,
            s.longest,
            100.0 * s.white_wins as f64 / s.games.max(1) as f64,
        );
    }
    let plies: u64 = stats.iter().map(|s| s.plies).sum();
    println!(
        "{} games, {plies} positions -> {} in {:.1}s",
        args.games,
        args.output.display(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("endgame-gen: {e}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("endgame-gen: {e}");
            ExitCode::FAILURE
        }
    }
}

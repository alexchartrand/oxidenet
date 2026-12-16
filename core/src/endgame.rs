//! Endgame training games played out with the DTM tablebases.
//!
//! See docs/loopnet.md, "Endgames: learning to mate", fix 3. A game starts from a
//! random won position of an endgame; the winning side picks at random among
//! its fastest mates and the losing side among its slowest losses (both from
//! [`Tablebase::best_moves`]), so every game ends in the shortest possible
//! mate against the most stubborn defence. Across many games the random
//! choice among equally fast mates becomes a soft policy target.

use crate::board::Board;
use crate::game::{Game, Move, State};
use crate::gamefile::GameRecord;
use crate::pgn::Outcome;
use crate::tablebase::{Dtm, Material, ProbeError, Table, Tablebase, transform};
use crate::types::{Color, Piece, Square};

/// Small deterministic generator (SplitMix64), so a seed reproduces a file.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (`n > 0`; the modulo bias is negligible here).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Slots tried before [`Starts::sample`] gives up on an endgame with
/// (almost) no won positions, when drawing uniformly.
const MAX_TRIES: usize = 1_000_000;

/// Bit of a [`Starts::ByMateLength`] entry set when black is to move; the
/// other bits are the slot index.
const BLACK_TO_MOVE: u32 = 1 << 31;

/// How start positions are drawn from an endgame's table. Only positions
/// where the side to move mates or is mated (not yet) are drawn.
pub enum Starts<'a> {
    /// Uniformly over the table's positions. Short mates dominate some
    /// endgames: in KRRvK and KQQvK most positions are mates in a few moves.
    Uniform(&'a Table),
    /// The mate length (in plies) uniformly among the lengths the table has,
    /// then a position of that length uniformly, so long mates are as common
    /// as short ones.
    ByMateLength {
        table: &'a Table,
        /// Slots of each mate length that occurs (`BLACK_TO_MOVE` marks the
        /// side to move), shortest first.
        by_plies: Vec<Vec<u32>>,
    },
}

impl<'a> Starts<'a> {
    /// `None` if the table of `material` isn't loaded.
    pub fn uniform(tb: &'a Tablebase, material: Material) -> Option<Self> {
        Some(Starts::Uniform(tb.table(material)?))
    }

    /// `None` if the table of `material` isn't loaded. Indexes every won or
    /// lost position of the table (4 bytes each, up to ~20 MB for 4 pieces).
    pub fn by_mate_length(tb: &'a Tablebase, material: Material) -> Option<Self> {
        let table = tb.table(material)?;
        let mut by_plies: Vec<Vec<u32>> = vec![Vec::new(); 256];
        for stm in Color::ALL {
            let flag = if stm == Color::Black {
                BLACK_TO_MOVE
            } else {
                0
            };
            for (index, &v) in table.values(stm).iter().enumerate() {
                if let Some(Dtm::Win(p) | Dtm::Loss(p)) = Dtm::from_byte(v)
                    && p > 0
                {
                    by_plies[p as usize].push(index as u32 | flag);
                }
            }
        }
        by_plies.retain(|v| !v.is_empty());
        Some(Starts::ByMateLength { table, by_plies })
    }

    /// A random start position, moved by a random board symmetry and, half
    /// the time, with colors swapped, so both colors attack and every square
    /// is used. `None` if the table has no won position.
    pub fn sample(&self, rng: &mut Rng) -> Option<Game> {
        let game = match self {
            Starts::Uniform(table) => (0..MAX_TRIES).find_map(|_| {
                let stm = if rng.below(2) == 0 {
                    Color::White
                } else {
                    Color::Black
                };
                match table.position(stm, rng.below(table.slots()))? {
                    (_, Dtm::Draw | Dtm::Loss(0)) => None,
                    (game, _) => Some(game),
                }
            })?,
            Starts::ByMateLength { table, by_plies } => {
                if by_plies.is_empty() {
                    return None;
                }
                let bucket = &by_plies[rng.below(by_plies.len())];
                let entry = bucket[rng.below(bucket.len())];
                let stm = if entry & BLACK_TO_MOVE != 0 {
                    Color::Black
                } else {
                    Color::White
                };
                table
                    .position(stm, (entry & !BLACK_TO_MOVE) as usize)
                    .expect("indexed a valid slot")
                    .0
            }
        };
        Some(transformed(&game, rng.below(8) as u8, rng.below(2) == 1))
    }
}

/// `game` (no castling, no en passant) under board symmetry `t` (see
/// [`transform`]), with colors swapped if `swap` (ranks mirrored too, so
/// each side keeps its orientation).
fn transformed(game: &Game, t: u8, swap: bool) -> Game {
    let mut board = Board::empty();
    for sq in game.board().occupied() {
        let mut piece = game.board().piece_at(sq).expect("occupied");
        let mut to = transform(t, sq.index());
        if swap {
            piece = Piece {
                color: piece.color.opposite(),
                kind: piece.kind,
            };
            to ^= 56;
        }
        board.put(piece, Square::new(to).expect("transformed square"));
    }
    let stm = if swap {
        game.side_to_move().opposite()
    } else {
        game.side_to_move()
    };
    let state = State {
        side_to_move: stm,
        castling: 0,
        ep_square: None,
        halfmove_clock: 0,
        fullmove_number: 1,
    };
    Game::from_parts(board, state)
}

/// Plays `start` out to mate, both sides choosing at random among their
/// [`Tablebase::best_moves`]. Returns the moves; empty if `start` is already
/// mate.
///
/// # Errors
/// If a position on the way can't be probed (e.g. a table is missing).
///
/// # Panics
/// If `start` is a draw.
pub fn play_to_mate(tb: &Tablebase, start: &Game, rng: &mut Rng) -> Result<Vec<Move>, ProbeError> {
    let dtm = tb.try_probe_game(start)?;
    let plies = match dtm {
        Dtm::Win(p) | Dtm::Loss(p) => p as usize,
        Dtm::Draw => panic!("{}: drawn position, nobody mates", start.to_fen()),
    };
    let mut game = start.clone();
    let mut moves = Vec::with_capacity(plies);
    loop {
        let best = tb.try_best_moves(&game)?;
        if best.is_empty() {
            break;
        }
        let mv = best[rng.below(best.len())];
        game.make_move(mv);
        moves.push(mv);
    }
    debug_assert!(game.is_checkmate());
    debug_assert_eq!(
        moves.len(),
        plies,
        "{}: optimal play must take exactly the DTM",
        start.to_fen()
    );
    Ok(moves)
}

/// One endgame game from a start drawn from `starts`, played out with
/// [`play_to_mate`]. Elos are 0 (unknown); the result is the mating side's
/// win. `None` if the table has no won position.
pub fn random_game(
    tb: &Tablebase,
    starts: &Starts<'_>,
    game_id: u64,
    rng: &mut Rng,
) -> Result<Option<GameRecord>, ProbeError> {
    let Some(start) = starts.sample(rng) else {
        return Ok(None);
    };
    let moves = play_to_mate(tb, &start, rng)?;
    // The side to move after the last move is mated: odd plies mean the
    // side to move at the start delivers mate.
    let mated = if moves.len() % 2 == 1 {
        start.side_to_move().opposite()
    } else {
        start.side_to_move()
    };
    let outcome = match mated {
        Color::White => Outcome::BlackWins,
        Color::Black => Outcome::WhiteWins,
    };
    Ok(Some(GameRecord {
        game_id,
        white_elo: 0,
        black_elo: 0,
        outcome,
        start_fen: Some(start.to_fen()),
        moves,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tb(names: &[&str]) -> Tablebase {
        let mut tb = Tablebase::new();
        for name in names {
            tb.build(Material::parse(name).unwrap());
        }
        tb
    }

    fn mat(name: &str) -> Material {
        Material::parse(name).unwrap()
    }

    #[test]
    fn games_end_in_the_shortest_mate() {
        let tb = tb(&["KQvK", "KRvK"]);
        let starts = [
            Starts::uniform(&tb, mat("KQvK")).unwrap(),
            Starts::by_mate_length(&tb, mat("KRvK")).unwrap(),
            Starts::uniform(&tb, mat("KRvK")).unwrap(),
            Starts::by_mate_length(&tb, mat("KQvK")).unwrap(),
        ];
        let mut rng = Rng::new(7);
        let mut colors = [0; 2];
        for i in 0..200 {
            let rec = random_game(&tb, &starts[i as usize % 4], i, &mut rng)
                .unwrap()
                .expect("KQK and KRK have wins");
            let start = rec.start();
            let dtm = tb.probe_game(&start).unwrap();
            assert!(
                matches!(dtm, Dtm::Win(p) | Dtm::Loss(p) if p as usize == rec.moves.len() && p > 0)
            );
            // Round-trips through the stored FEN.
            assert_eq!(
                Game::from_fen(rec.start_fen.as_deref().unwrap())
                    .unwrap()
                    .to_fen(),
                start.to_fen()
            );

            let mut game = start.clone();
            for &mv in &rec.moves {
                assert!(tb.best_moves(&game).contains(&mv));
                game.make_move(mv);
            }
            assert!(game.is_checkmate());
            let winner = game.side_to_move().opposite();
            let expected = if winner == Color::White {
                Outcome::WhiteWins
            } else {
                Outcome::BlackWins
            };
            assert_eq!(rec.outcome, expected);
            colors[winner.index()] += 1;
        }
        // Both colors get to attack.
        assert!(colors[0] > 50 && colors[1] > 50, "{colors:?}");
    }

    #[test]
    fn same_seed_same_games() {
        let tb = tb(&["KRvK"]);
        for starts in [
            Starts::uniform(&tb, mat("KRvK")).unwrap(),
            Starts::by_mate_length(&tb, mat("KRvK")).unwrap(),
        ] {
            let (mut a, mut b) = (Rng::new(1), Rng::new(1));
            for i in 0..20 {
                assert_eq!(
                    random_game(&tb, &starts, i, &mut a).unwrap(),
                    random_game(&tb, &starts, i, &mut b).unwrap()
                );
            }
        }
    }

    #[test]
    fn missing_table() {
        let tb = tb(&["KRvK"]);
        assert!(Starts::uniform(&tb, mat("KQvK")).is_none());
        assert!(Starts::by_mate_length(&tb, mat("KQvK")).is_none());
    }

    #[test]
    fn by_mate_length_draws_every_length_equally() {
        let tb = tb(&["KRvK"]);
        let starts = Starts::by_mate_length(&tb, mat("KRvK")).unwrap();
        let Starts::ByMateLength { by_plies, .. } = &starts else {
            unreachable!()
        };
        // KRK: every length from 1 ply to the longest mate (16 moves).
        let longest = tb.table(mat("KRvK")).unwrap().longest_win(Color::White) as usize;
        assert_eq!(longest, 31);
        assert_eq!(by_plies.len(), longest + 1); // wins 1..=31 plies, losses 2..=32

        let mut rng = Rng::new(3);
        let mut counts = vec![0usize; 33];
        let n = 6600;
        for _ in 0..n {
            let game = starts.sample(&mut rng).unwrap();
            let (Dtm::Win(p) | Dtm::Loss(p)) = tb.probe_game(&game).unwrap() else {
                panic!("drawn start")
            };
            counts[p as usize] += 1;
        }
        // About n / 32 = 206 each.
        assert!(
            counts[1..].iter().all(|&c| (130..300).contains(&c)),
            "{counts:?}"
        );
    }

    #[test]
    fn symmetries_keep_the_dtm() {
        let tb = tb(&["KRvK"]);
        let game = Game::from_fen("8/8/8/3k4/8/8/2R5/4K3 b - - 0 1").unwrap();
        let dtm = tb.probe_game(&game).unwrap();
        for t in 0..8 {
            for swap in [false, true] {
                assert_eq!(
                    tb.probe_game(&transformed(&game, t, swap)),
                    Some(dtm),
                    "t={t} swap={swap}"
                );
            }
        }
    }
}

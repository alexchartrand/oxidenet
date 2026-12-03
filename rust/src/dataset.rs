//! Training samples drawn from `.oxg` files.
//!
//! Every ply of every kept game is one position, numbered globally from 0.
//! A sample is rebuilt on demand by replaying its game up to that ply, which
//! costs well under a microsecond for typical games, so batches can be drawn
//! from any shuffled order without keeping positions in memory.

use std::io;

use rayon::prelude::*;

use crate::encode::{ENCODED_LEN, encode_into};
use crate::game::Move;
use crate::gamefile::{GameFile, RecordHeader};
use crate::pgn::Outcome;
use crate::types::{Color, PieceKind};

/// Size of the policy head: `from * 64 + to` for every move (queen
/// promotions included), then 144 slots for under-promotions.
pub const POLICY_SIZE: usize = 64 * 64 + UNDERPROMOTION_SLOTS;
const UNDERPROMOTION_SLOTS: usize = 2 * 8 * 3 * 3;

/// Index of `mv` in the policy head, in `0..POLICY_SIZE`.
///
/// Squares are absolute (a1 = 0 .. h8 = 63), not relative to the side to
/// move. Under-promotions (to knight, bishop or rook) get their own slots:
/// `4096 + ((color * 8 + from_file) * 3 + direction) * 3 + piece`, where
/// direction is 0/1/2 for capturing toward the a-file / straight / toward
/// the h-file, and piece is 0/1/2 for knight / bishop / rook.
pub fn policy_index(mv: Move) -> usize {
    let (from, to) = (mv.from(), mv.to());
    let piece = match mv.promotion_piece() {
        Some(PieceKind::Knight) => 0,
        Some(PieceKind::Bishop) => 1,
        Some(PieceKind::Rook) => 2,
        _ => return from.index() as usize * 64 + to.index() as usize,
    };
    let color = usize::from(to.rank() == 0); // black promotes on rank 1
    let direction = (to.file() as i8 - from.file() as i8 + 1) as usize;
    4096 + ((color * 8 + from.file() as usize) * 3 + direction) * 3 + piece
}

/// Which games of a file to train on.
#[derive(Debug, Clone, Copy, Default)]
pub struct Filter {
    /// Both players must be rated at least this (0 keeps unrated games).
    pub min_elo: u16,
    /// Skip games whose result is unknown.
    pub require_result: bool,
}

impl Filter {
    fn keeps(&self, h: &RecordHeader) -> bool {
        h.plies > 0
            && h.white_elo.min(h.black_elo) >= self.min_elo
            && !(self.require_result && h.outcome == Outcome::Unknown)
    }
}

/// Labels for one position; the input planes are written separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Labels {
    /// 1 if white is to move.
    pub turn: u8,
    /// [`policy_index`] of the move played.
    pub policy: u16,
    /// Game result for the side to move: 1 win, 0 draw (or unknown), -1 loss.
    pub value: i8,
}

/// A [`GameFile`] plus a global position numbering over its kept games.
pub struct PositionSet {
    file: GameFile,
    /// Kept game indices into `file`.
    games: Vec<u32>,
    /// `starts[k]` = number of positions in `games[..k]`; one extra entry for the total.
    starts: Vec<u64>,
}

impl PositionSet {
    pub fn new(file: GameFile, filter: Filter) -> io::Result<Self> {
        let mut games = Vec::new();
        let mut starts = vec![0u64];
        for i in 0..file.len() {
            let h = file.header(i)?;
            if filter.keeps(&h) {
                games.push(u32::try_from(i).map_err(|_| io::Error::other("too many games"))?);
                starts.push(starts.last().unwrap() + h.plies as u64);
            }
        }
        Ok(Self { file, games, starts })
    }

    /// Number of positions.
    pub fn len(&self) -> u64 {
        *self.starts.last().unwrap()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of kept games.
    pub fn num_games(&self) -> usize {
        self.games.len()
    }

    /// (index into the file, ply) of position `pos`. Panics if `pos >= len()`.
    pub fn locate(&self, pos: u64) -> (usize, usize) {
        assert!(pos < self.len(), "position {pos} out of range ({} positions)", self.len());
        // Last k with starts[k] <= pos.
        let k = self.starts.partition_point(|&s| s <= pos) - 1;
        (self.games[k] as usize, (pos - self.starts[k]) as usize)
    }

    /// Writes position `pos` into `planes` (`ENCODED_LEN` bytes) and returns its labels.
    pub fn sample_into(&self, pos: u64, planes: &mut [u8]) -> io::Result<Labels> {
        let (game_idx, ply) = self.locate(pos);
        let record = self.file.record(game_idx)?;
        let (game, mv) = record.position(ply)?;
        encode_into(game.board(), planes);
        let stm = game.side_to_move();
        let value = match (record.header.outcome, stm) {
            (Outcome::WhiteWins, Color::White) | (Outcome::BlackWins, Color::Black) => 1,
            (Outcome::WhiteWins, Color::Black) | (Outcome::BlackWins, Color::White) => -1,
            (Outcome::Draw | Outcome::Unknown, _) => 0,
        };
        Ok(Labels {
            turn: u8::from(stm == Color::White),
            policy: policy_index(mv) as u16,
            value,
        })
    }

    /// Fills one batch in parallel. `planes` must hold `positions.len() * ENCODED_LEN`
    /// bytes and `labels` `positions.len()` entries.
    pub fn sample_batch(&self, positions: &[u64], planes: &mut [u8], labels: &mut [Labels]) -> io::Result<()> {
        assert_eq!(planes.len(), positions.len() * ENCODED_LEN);
        assert_eq!(labels.len(), positions.len());
        positions
            .par_iter()
            .zip(planes.par_chunks_exact_mut(ENCODED_LEN))
            .zip(labels.par_iter_mut())
            // A sample takes ~1.5 µs; smaller tasks cost more in thread wake-ups than they save.
            .with_min_len(128)
            .try_for_each(|((&pos, out), label)| {
                *label = self.sample_into(pos, out)?;
                Ok(())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Game;
    use crate::gamefile::{GameRecord, GameWriter};
    use crate::pgn::parse_game;

    fn file(pgns: &[(&str, u16)]) -> GameFile {
        let mut w = GameWriter::new(Vec::new()).unwrap();
        for (i, &(pgn, elo)) in pgns.iter().enumerate() {
            let g = parse_game(pgn).unwrap();
            w.write(&GameRecord {
                game_id: i as u64,
                white_elo: elo,
                black_elo: elo,
                outcome: g.outcome,
                start_fen: g.start_fen,
                moves: g.moves,
            })
            .unwrap();
        }
        GameFile::from_bytes(w.finish().unwrap()).unwrap()
    }

    fn idx(game: &Game, uci: &str) -> usize {
        policy_index(game.parse_uci(uci).unwrap())
    }

    #[test]
    fn policy_indices() {
        assert_eq!(idx(&Game::new(), "e2e4"), 12 * 64 + 28);
        let white = Game::from_fen("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(idx(&white, "a7a8q"), 48 * 64 + 56);
        assert_eq!(idx(&white, "a7a8n"), 4096 + 3);
        assert_eq!(idx(&white, "a7b8r"), 4096 + 2 * 3 + 2);
        let black = Game::from_fen("4k3/8/8/8/8/8/6p1/4K2R b - - 0 1").unwrap();
        assert_eq!(idx(&black, "g2h1b"), 4096 + ((8 + 6) * 3 + 2) * 3 + 1);
        assert_eq!(idx(&black, "g2g1n"), 4096 + ((8 + 6) * 3 + 1) * 3);
    }

    #[test]
    fn policy_indices_are_distinct_and_in_range() {
        let mut seen = std::collections::HashSet::new();
        for fen in ["1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/6p1/4K2R b - - 0 1"] {
            for mv in Game::from_fen(fen).unwrap().legal_moves().iter() {
                let i = policy_index(*mv);
                assert!(i < POLICY_SIZE);
                assert!(seen.insert((fen, i)), "duplicate index for {mv}");
            }
        }
    }

    #[test]
    fn numbering_and_labels() {
        let set = PositionSet::new(
            file(&[("1. f3 e5 2. g4 Qh4# 0-1", 1500), ("1. e4 *", 1500), ("1. d4 d5 1/2-1/2", 1000)]),
            Filter { min_elo: 1200, require_result: true },
        )
        .unwrap();
        assert_eq!((set.num_games(), set.len()), (1, 4));
        assert_eq!(set.locate(3), (0, 3));

        let mut planes = vec![0; 4 * ENCODED_LEN];
        let mut labels = vec![Labels { turn: 0, policy: 0, value: 0 }; 4];
        set.sample_batch(&[3, 0, 1, 2], &mut planes, &mut labels).unwrap();
        let start = Game::new();
        assert_eq!(labels[1], Labels { turn: 1, policy: idx(&start, "f2f3") as u16, value: -1 });
        assert_eq!(labels[0].turn, 0);
        assert_eq!(labels[0].value, 1); // black to move, black wins
        assert_eq!(&planes[ENCODED_LEN..2 * ENCODED_LEN], crate::encode::encode(start.board()));
    }

    #[test]
    fn unknown_results_kept_as_draws_when_allowed() {
        let set = PositionSet::new(file(&[("1. e4 *", 0)]), Filter::default()).unwrap();
        let mut planes = vec![0; ENCODED_LEN];
        assert_eq!(set.sample_into(0, &mut planes).unwrap().value, 0);
    }
}

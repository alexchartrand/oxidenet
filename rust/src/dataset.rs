//! Training samples drawn from `.oxg` files.
//!
//! Every ply of every kept game is one position, numbered globally from 0.
//! A sample is rebuilt on demand by replaying its game up to that ply, which
//! costs well under a microsecond for typical games, so batches can be drawn
//! from any shuffled order without keeping positions in memory.

use std::io;

use rayon::prelude::*;

use crate::encode::{ENCODED_LEN, encode_into, relative_square};
use crate::game::{Game, Move};
use crate::gamefile::{GameFile, RecordHeader};
use crate::pgn::Outcome;
use crate::types::{Color, PieceKind};

/// Size of the policy head: `from * 64 + to` for every move (queen
/// promotions included), then 72 slots for under-promotions.
pub const POLICY_SIZE: usize = 64 * 64 + UNDERPROMOTION_SLOTS;
const UNDERPROMOTION_SLOTS: usize = 8 * 3 * 3;

/// Index of `mv`, played by `side`, in the policy head, in `0..POLICY_SIZE`.
///
/// Squares are relative to the side to move, as in [`crate::encode`]: for
/// black they are mirrored (a8 -> a1), so every move is scored as if white
/// played it. Under-promotions (to knight, bishop or rook) get their own
/// slots: `4096 + (from_file * 3 + direction) * 3 + piece`, where direction is
/// 0/1/2 for capturing toward the a-file / straight / toward the h-file, and
/// piece is 0/1/2 for knight / bishop / rook.
pub fn policy_index(mv: Move, side: Color) -> usize {
    let (from, to) = (mv.from(), mv.to());
    let piece = match mv.promotion_piece() {
        Some(PieceKind::Knight) => 0,
        Some(PieceKind::Bishop) => 1,
        Some(PieceKind::Rook) => 2,
        _ => return relative_square(from, side) * 64 + relative_square(to, side),
    };
    let direction = (to.file() as i8 - from.file() as i8 + 1) as usize;
    4096 + (from.file() as usize * 3 + direction) * 3 + piece
}

/// Writes the legal-move mask of `game` into `out` (`POLICY_SIZE` entries):
/// `true` at the [`policy_index`] of every legal move, `false` elsewhere.
pub fn legal_mask_into(game: &Game, out: &mut [bool]) {
    assert_eq!(out.len(), POLICY_SIZE);
    out.fill(false);
    let side = game.side_to_move();
    for &mv in game.legal_moves().iter() {
        out[policy_index(mv, side)] = true;
    }
}

/// Which side of a train / validation split to keep.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Split {
    /// Every game.
    #[default]
    All,
    /// Games not held out for validation.
    Train,
    /// Games held out for validation.
    Validation,
}

/// Which games of a file to train on.
#[derive(Debug, Clone, Copy, Default)]
pub struct Filter {
    /// Both players must be rated at least this (0 keeps unrated games).
    pub min_elo: u16,
    /// Skip games whose result is unknown.
    pub require_result: bool,
    /// Train / validation side to keep.
    pub split: Split,
    /// Fraction of games held out for validation, in `0.0..=1.0`. Games are
    /// assigned by a hash of their id, so the split is stable across runs and
    /// independent of the other filters, and no game is split between sides.
    pub val_fraction: f64,
}

impl Filter {
    fn keeps(&self, h: &RecordHeader) -> bool {
        h.plies > 0
            && h.white_elo.min(h.black_elo) >= self.min_elo
            && !(self.require_result && h.outcome == Outcome::Unknown)
            && match self.split {
                Split::All => true,
                Split::Train => !self.held_out(h.game_id),
                Split::Validation => self.held_out(h.game_id),
            }
    }

    fn held_out(&self, game_id: u64) -> bool {
        let threshold = self.val_fraction.clamp(0.0, 1.0) * 2f64.powi(64);
        (splitmix64(game_id) as f64) < threshold
    }
}

/// Game `i` of `file` ends in checkmate, with a result that agrees (the mated side lost).
/// Only decisive games are replayed.
fn ends_in_mate(file: &GameFile, i: usize) -> io::Result<bool> {
    let record = file.record(i)?;
    let loser = match record.header.outcome {
        Outcome::WhiteWins => Color::Black,
        Outcome::BlackWins => Color::White,
        Outcome::Draw | Outcome::Unknown => return Ok(false),
    };
    let mut game = record.start()?;
    for mv in record.moves() {
        game.make_move(mv);
    }
    Ok(game.side_to_move() == loser && game.is_checkmate())
}

/// Mixes game ids so that consecutive ids land on either side of the split at random.
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Labels for one position; the input planes are written separately.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Labels {
    /// 1 if white is to move.
    pub turn: u8,
    /// [`policy_index`] of the move played.
    pub policy: u16,
    /// Game result for the side to move: 1 win, 0 draw (or unknown), -1 loss.
    pub value: i8,
    /// Elo of the side to move (0 = unrated).
    pub mover_elo: u16,
    /// Elo of the opponent (0 = unrated).
    pub opponent_elo: u16,
    /// Half-moves since the last capture or pawn move, capped at 255.
    pub rule50: u8,
    /// If the game ends in checkmate: plies left until mate, counting the move played from this
    /// position (1 = this move mates). 0 if the game doesn't end in checkmate.
    pub mate_plies: u16,
}

/// A [`GameFile`] plus a global position numbering over its kept games.
pub struct PositionSet {
    file: GameFile,
    /// Kept game indices into `file`.
    games: Vec<u32>,
    /// `starts[k]` = number of positions in `games[..k]`; one extra entry for the total.
    starts: Vec<u64>,
    /// `mated[k]`: kept game k ends in checkmate (and its result says the mated side lost).
    mated: Vec<bool>,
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
        let mated = games
            .par_iter()
            .map(|&i| ends_in_mate(&file, i as usize))
            .collect::<io::Result<_>>()?;
        Ok(Self {
            file,
            games,
            starts,
            mated,
        })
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
        let (k, ply) = self.locate_kept(pos);
        (self.games[k] as usize, ply)
    }

    /// (kept game index, ply) of position `pos`. Panics if `pos >= len()`.
    fn locate_kept(&self, pos: u64) -> (usize, usize) {
        assert!(
            pos < self.len(),
            "position {pos} out of range ({} positions)",
            self.len()
        );
        // Last k with starts[k] <= pos.
        let k = self.starts.partition_point(|&s| s <= pos) - 1;
        (k, (pos - self.starts[k]) as usize)
    }

    /// The game at position `pos`, replayed from its start (so its history counts for repetitions),
    /// and the move played there.
    pub fn game_at(&self, pos: u64) -> io::Result<(Game, Move)> {
        let (k, ply) = self.locate_kept(pos);
        self.file.record(self.games[k] as usize)?.position(ply)
    }

    /// Writes position `pos` into `planes` (`ENCODED_LEN` bytes) and its legal-move
    /// mask into `legal` (`POLICY_SIZE` entries), and returns its labels.
    pub fn sample_into(
        &self,
        pos: u64,
        planes: &mut [u8],
        legal: &mut [bool],
    ) -> io::Result<Labels> {
        let (k, ply) = self.locate_kept(pos);
        let record = self.file.record(self.games[k] as usize)?;
        let (game, mv) = record.position(ply)?;
        encode_into(&game, planes);
        legal_mask_into(&game, legal);
        let stm = game.side_to_move();
        let h = &record.header;
        let (mover_elo, opponent_elo) = match stm {
            Color::White => (h.white_elo, h.black_elo),
            Color::Black => (h.black_elo, h.white_elo),
        };
        let value = match (h.outcome, stm) {
            (Outcome::WhiteWins, Color::White) | (Outcome::BlackWins, Color::Black) => 1,
            (Outcome::WhiteWins, Color::Black) | (Outcome::BlackWins, Color::White) => -1,
            (Outcome::Draw | Outcome::Unknown, _) => 0,
        };
        let mate_plies = if self.mated[k] {
            (h.plies - ply) as u16
        } else {
            0
        };
        Ok(Labels {
            turn: u8::from(stm == Color::White),
            policy: policy_index(mv, stm) as u16,
            value,
            mover_elo,
            opponent_elo,
            rule50: game.halfmove_clock().min(255) as u8,
            mate_plies,
        })
    }

    /// Fills one batch in parallel. For N = `positions.len()`, `planes` must hold
    /// `N * ENCODED_LEN` bytes, `legal` `N * POLICY_SIZE` entries and `labels` N entries.
    pub fn sample_batch(
        &self,
        positions: &[u64],
        planes: &mut [u8],
        legal: &mut [bool],
        labels: &mut [Labels],
    ) -> io::Result<()> {
        assert_eq!(planes.len(), positions.len() * ENCODED_LEN);
        assert_eq!(legal.len(), positions.len() * POLICY_SIZE);
        assert_eq!(labels.len(), positions.len());
        positions
            .par_iter()
            .zip(planes.par_chunks_exact_mut(ENCODED_LEN))
            .zip(legal.par_chunks_exact_mut(POLICY_SIZE))
            .zip(labels.par_iter_mut())
            // A sample takes ~1.5 µs; smaller tasks cost more in thread wake-ups than they save.
            .with_min_len(128)
            .try_for_each(|(((&pos, out), mask), label)| {
                *label = self.sample_into(pos, out, mask)?;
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

    /// Games with the given white Elo; black is rated 100 points higher.
    fn file(pgns: &[(&str, u16)]) -> GameFile {
        let mut w = GameWriter::new(Vec::new()).unwrap();
        for (i, &(pgn, elo)) in pgns.iter().enumerate() {
            let g = parse_game(pgn).unwrap();
            w.write(&GameRecord {
                game_id: i as u64,
                white_elo: elo,
                black_elo: if elo == 0 { 0 } else { elo + 100 },
                outcome: g.outcome,
                start_fen: g.start_fen,
                moves: g.moves,
            })
            .unwrap();
        }
        GameFile::from_bytes(w.finish().unwrap()).unwrap()
    }

    fn idx(game: &Game, uci: &str) -> usize {
        policy_index(game.parse_uci(uci).unwrap(), game.side_to_move())
    }

    #[test]
    fn policy_indices() {
        assert_eq!(idx(&Game::new(), "e2e4"), 12 * 64 + 28);
        let white = Game::from_fen("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(idx(&white, "a7a8q"), 48 * 64 + 56);
        assert_eq!(idx(&white, "a7a8n"), 4096 + 3);
        assert_eq!(idx(&white, "a7b8r"), 4096 + 2 * 3 + 2);
        // Black's moves are mirrored: g2-g1 scores like g7-g8, e7-e5 like e2-e4.
        let black = Game::from_fen("4k3/8/8/8/8/8/6p1/4K2R b - - 0 1").unwrap();
        assert_eq!(idx(&black, "g2h1b"), 4096 + (6 * 3 + 2) * 3 + 1);
        assert_eq!(idx(&black, "g2g1n"), 4096 + (6 * 3 + 1) * 3);
        assert_eq!(idx(&black, "g2g1q"), 54 * 64 + 62);
        let mut after_e4 = Game::new();
        after_e4.play_uci("e2e4").unwrap();
        assert_eq!(idx(&after_e4, "e7e5"), idx(&Game::new(), "e2e4"));
    }

    #[test]
    fn policy_indices_are_distinct_and_in_range() {
        let mut seen = std::collections::HashSet::new();
        for fen in [
            "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/6p1/4K2R b - - 0 1",
        ] {
            let game = Game::from_fen(fen).unwrap();
            for mv in game.legal_moves().iter() {
                let i = policy_index(*mv, game.side_to_move());
                assert!(i < POLICY_SIZE);
                assert!(seen.insert((fen, i)), "duplicate index for {mv}");
            }
        }
    }

    #[test]
    fn game_at_keeps_the_history() {
        let set = PositionSet::new(
            file(&[("1. Nf3 Nf6 2. Ng1 Ng8 3. e4 1-0", 1500)]),
            Filter::default(),
        )
        .unwrap();
        let (game, mv) = set.game_at(4).unwrap();
        assert_eq!(game.ply(), 4);
        assert_eq!(mv.to_string(), "e2e4");
        // Back at the start position: seen once before.
        assert_eq!(game.repetition_count(), 1);
    }

    #[test]
    fn numbering_and_labels() {
        let set = PositionSet::new(
            file(&[
                ("1. f3 e5 2. g4 Qh4# 0-1", 1500),
                ("1. e4 *", 1500),
                ("1. d4 d5 1/2-1/2", 1000),
            ]),
            Filter {
                min_elo: 1200,
                require_result: true,
                ..Filter::default()
            },
        )
        .unwrap();
        assert_eq!((set.num_games(), set.len()), (1, 4));
        assert_eq!(set.locate(3), (0, 3));

        let mut planes = vec![0; 4 * ENCODED_LEN];
        let mut legal = vec![false; 4 * POLICY_SIZE];
        let mut labels = vec![Labels::default(); 4];
        set.sample_batch(&[3, 0, 1, 2], &mut planes, &mut legal, &mut labels)
            .unwrap();
        let start = Game::new();
        let first = Labels {
            turn: 1,
            policy: idx(&start, "f2f3") as u16,
            value: -1,
            mover_elo: 1500,
            opponent_elo: 1600,
            rule50: 0,
            mate_plies: 4,
        };
        assert_eq!(labels[1], first);
        // Ply 3, 2... Qh4#: black to move and black wins; the queen move is mirrored (d1-h5).
        let last = Labels {
            turn: 0,
            policy: (3 * 64 + 39) as u16,
            value: 1,
            mover_elo: 1600,
            opponent_elo: 1500,
            rule50: 0,
            mate_plies: 1,
        };
        assert_eq!(labels[0], last);
        assert_eq!(
            &planes[ENCODED_LEN..2 * ENCODED_LEN],
            crate::encode::encode(&start)
        );

        // Masks: 20 legal moves at the start, and the move played is always among them.
        let masks: Vec<&[bool]> = legal.chunks_exact(POLICY_SIZE).collect();
        assert_eq!(masks[1].iter().filter(|&&b| b).count(), 20);
        for (mask, label) in masks.iter().zip(&labels) {
            assert!(mask[label.policy as usize]);
        }
    }

    #[test]
    fn mate_plies_only_for_games_ending_in_mate() {
        let set = PositionSet::new(
            file(&[
                ("1. f3 e5 2. g4 Qh4# 0-1", 0),
                ("1. f3 e5 2. g4 Qf6 0-1", 0),  // resigned, not mated
                ("1. f3 e5 2. g4 Qh4# 1-0", 0), // result contradicts the mate
                ("1. d4 d5 1/2-1/2", 0),
            ]),
            Filter::default(),
        )
        .unwrap();
        let n = set.len() as usize;
        let mut planes = vec![0; n * ENCODED_LEN];
        let mut legal = vec![false; n * POLICY_SIZE];
        let mut labels = vec![Labels::default(); n];
        let all: Vec<u64> = (0..set.len()).collect();
        set.sample_batch(&all, &mut planes, &mut legal, &mut labels)
            .unwrap();
        let mate_plies: Vec<u16> = labels.iter().map(|l| l.mate_plies).collect();
        assert_eq!(mate_plies, [4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn legal_mask_matches_legal_moves() {
        let game = Game::from_fen("4k3/8/8/8/8/8/6p1/4K2R b - - 0 1").unwrap();
        let mut mask = vec![false; POLICY_SIZE];
        legal_mask_into(&game, &mut mask);
        let expected: std::collections::BTreeSet<usize> = game
            .legal_moves()
            .iter()
            .map(|&m| policy_index(m, Color::Black))
            .collect();
        let got: std::collections::BTreeSet<usize> =
            (0..POLICY_SIZE).filter(|&i| mask[i]).collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn train_and_validation_partition_the_games() {
        let pgns: Vec<(&str, u16)> = (0..200).map(|_| ("1. e4 e5 1-0", 0)).collect();
        let count = |split, val_fraction| {
            PositionSet::new(
                file(&pgns),
                Filter {
                    split,
                    val_fraction,
                    ..Filter::default()
                },
            )
            .unwrap()
            .num_games()
        };
        let (train, val) = (count(Split::Train, 0.25), count(Split::Validation, 0.25));
        assert_eq!(train + val, 200);
        assert!(
            (30..70).contains(&val),
            "{val} of 200 games held out at 25%"
        );
        assert_eq!(
            (count(Split::Train, 0.0), count(Split::Validation, 1.0)),
            (200, 200)
        );
    }

    #[test]
    fn unknown_results_kept_as_draws_when_allowed() {
        let set = PositionSet::new(file(&[("1. e4 *", 0)]), Filter::default()).unwrap();
        let mut planes = vec![0; ENCODED_LEN];
        let mut legal = vec![false; POLICY_SIZE];
        assert_eq!(
            set.sample_into(0, &mut planes, &mut legal).unwrap().value,
            0
        );
    }
}

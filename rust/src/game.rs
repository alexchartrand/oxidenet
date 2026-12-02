//! A game: a [`Board`] plus the dynamics around it (making/unmaking moves,
//! history, draw detection) and an incrementally maintained Zobrist key.

use std::fmt;

use crate::board::{Board, FenError, castling};
use crate::types::{Color, Piece, PieceKind, Square};

// ---------------------------------------------------------------------------
// Zobrist hashing
// ---------------------------------------------------------------------------

/// Random 64-bit keys used to hash a position.
///
/// The key of a position is the XOR of:
/// - one entry per piece on the board (`pieces[color][kind][square]`),
/// - `castling[rights]` for the current 4-bit castling mask,
/// - `ep_file[file]` if an en passant square is set,
/// - `side` if black is to move.
#[derive(Clone, Debug)]
pub struct ZobristRandoms {
    pieces: [[[u64; 64]; 6]; 2],
    castling: [u64; 16],
    ep_file: [u64; 8],
    side: u64,
}

/// The global, compile-time generated Zobrist table.
pub static ZOBRIST: ZobristRandoms = ZobristRandoms::new(0x9E37_79B9_7F4A_7C15);

impl ZobristRandoms {
    /// Deterministically fills the table from `seed` using SplitMix64.
    pub const fn new(seed: u64) -> Self {
        let mut state = seed;
        let mut pieces = [[[0u64; 64]; 6]; 2];
        let mut c = 0;
        while c < 2 {
            let mut k = 0;
            while k < 6 {
                let mut sq = 0;
                while sq < 64 {
                    pieces[c][k][sq] = splitmix64(&mut state);
                    sq += 1;
                }
                k += 1;
            }
            c += 1;
        }

        // Castling keys are built from 4 independent per-right keys so that
        // `castling[a] ^ castling[b] == castling[a ^ b]`.
        let mut per_right = [0u64; 4];
        let mut i = 0;
        while i < 4 {
            per_right[i] = splitmix64(&mut state);
            i += 1;
        }
        let mut castling = [0u64; 16];
        let mut mask = 0;
        while mask < 16 {
            let mut bit = 0;
            while bit < 4 {
                if mask & (1 << bit) != 0 {
                    castling[mask] ^= per_right[bit];
                }
                bit += 1;
            }
            mask += 1;
        }

        let mut ep_file = [0u64; 8];
        let mut f = 0;
        while f < 8 {
            ep_file[f] = splitmix64(&mut state);
            f += 1;
        }

        let side = splitmix64(&mut state);
        Self { pieces, castling, ep_file, side }
    }

    pub fn piece(&self, piece: Piece, sq: Square) -> u64 {
        self.pieces[piece.color.index()][piece.kind.index()][sq.index() as usize]
    }

    pub fn castling(&self, rights: u8) -> u64 {
        self.castling[(rights & 0b1111) as usize]
    }

    pub fn ep_file(&self, file: u8) -> u64 {
        self.ep_file[file as usize]
    }

    pub fn side(&self) -> u64 {
        self.side
    }

    /// Computes the key of `board` from scratch.
    pub fn hash(&self, board: &Board) -> u64 {
        let mut key = 0;
        for i in 0..64u8 {
            let sq = Square::new_unchecked(i);
            if let Some(p) = board.piece_at(sq) {
                key ^= self.piece(p, sq);
            }
        }
        key ^= self.castling(board.castling_rights());
        if let Some(ep) = board.ep_square() {
            key ^= self.ep_file(ep.file());
        }
        if board.side_to_move() == Color::Black {
            key ^= self.side;
        }
        key
    }
}

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------------
// Moves
// ---------------------------------------------------------------------------

/// A move in from/to form. Castling is encoded as the king moving two files;
/// en passant and double pushes are inferred from the position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Move {
    pub from: Square,
    pub to: Square,
    pub promotion: Option<PieceKind>,
}

impl Move {
    pub const fn new(from: Square, to: Square) -> Self {
        Self { from, to, promotion: None }
    }

    /// Parses UCI notation, e.g. `"e2e4"` or `"e7e8q"`.
    pub fn parse_uci(s: &str) -> Option<Self> {
        let from = Square::parse(s.get(0..2)?)?;
        let to = Square::parse(s.get(2..4)?)?;
        let promotion = match s.get(4..) {
            Some("") => None,
            Some(p) => Some(match p {
                "n" => PieceKind::Knight,
                "b" => PieceKind::Bishop,
                "r" => PieceKind::Rook,
                "q" => PieceKind::Queen,
                _ => return None,
            }),
            None => return None,
        };
        Some(Self { from, to, promotion })
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.from, self.to)?;
        if let Some(p) = self.promotion {
            write!(f, "{}", p.char())?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Game
// ---------------------------------------------------------------------------

/// Castling rights that survive a piece leaving or arriving on each square.
const CASTLING_KEEP: [u8; 64] = {
    let mut t = [0b1111u8; 64];
    t[0] = !castling::WHITE_QUEENSIDE & 0b1111; // a1
    t[4] = !(castling::WHITE_KINGSIDE | castling::WHITE_QUEENSIDE) & 0b1111; // e1
    t[7] = !castling::WHITE_KINGSIDE & 0b1111; // h1
    t[56] = !castling::BLACK_QUEENSIDE & 0b1111; // a8
    t[60] = !(castling::BLACK_KINGSIDE | castling::BLACK_QUEENSIDE) & 0b1111; // e8
    t[63] = !castling::BLACK_KINGSIDE & 0b1111; // h8
    t
};

/// Everything needed to take a move back.
#[derive(Clone, Copy, Debug)]
struct Undo {
    mv: Move,
    captured: Option<(Piece, Square)>,
    castling: u8,
    ep_square: Option<Square>,
    halfmove_clock: u16,
    fullmove_number: u16,
    /// Zobrist key of the position *before* `mv`.
    key: u64,
}

#[derive(Clone, Debug)]
pub struct Game {
    board: Board,
    key: u64,
    history: Vec<Undo>,
}

impl Default for Game {
    fn default() -> Self {
        Self::new()
    }
}

impl Game {
    pub fn new() -> Self {
        Self::from_board(Board::startpos())
    }

    pub fn from_board(board: Board) -> Self {
        let key = ZOBRIST.hash(&board);
        Self { board, key, history: Vec::new() }
    }

    pub fn from_fen(fen: &str) -> Result<Self, FenError> {
        Board::from_fen(fen).map(Self::from_board)
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    /// Zobrist key of the current position.
    pub fn key(&self) -> u64 {
        self.key
    }

    pub fn side_to_move(&self) -> Color {
        self.board.side_to_move()
    }

    /// Moves played so far, oldest first.
    pub fn moves(&self) -> impl Iterator<Item = Move> + '_ {
        self.history.iter().map(|u| u.mv)
    }

    pub fn ply(&self) -> usize {
        self.history.len()
    }

    /// Plays `mv`, updating the board and the Zobrist key incrementally.
    ///
    /// Legality is *not* checked; the only requirement is that `mv.from`
    /// holds a piece.
    ///
    /// # Panics
    /// If `mv.from` is empty, or a castling move has no rook in the corner.
    pub fn make_move(&mut self, mv: Move) {
        let z = &ZOBRIST;
        let piece = self.board.piece_at(mv.from).expect("make_move: no piece on from-square");
        let us = piece.color;
        let old_castling = self.board.castling_rights();
        let old_ep = self.board.ep_square();

        let mut undo = Undo {
            mv,
            captured: None,
            castling: old_castling,
            ep_square: old_ep,
            halfmove_clock: self.board.halfmove_clock(),
            fullmove_number: self.board.fullmove_number(),
            key: self.key,
        };

        // Strip the state-dependent parts of the key; re-added at the end.
        self.key ^= z.castling(old_castling);
        if let Some(ep) = old_ep {
            self.key ^= z.ep_file(ep.file());
        }

        // Capture (the victim sits beside `to` for en passant).
        let is_pawn = piece.kind == PieceKind::Pawn;
        let capture_sq = if is_pawn && Some(mv.to) == old_ep && mv.from.file() != mv.to.file() {
            Square::new_unchecked(mv.from.rank() * 8 + mv.to.file())
        } else {
            mv.to
        };
        if let Some(victim) = self.take(capture_sq) {
            undo.captured = Some((victim, capture_sq));
        }

        // Move (and possibly promote) the piece.
        self.take(mv.from);
        let placed = match mv.promotion {
            Some(kind) => Piece { color: us, kind },
            None => piece,
        };
        self.place(placed, mv.to);

        // Castling: bring the rook across.
        if piece.kind == PieceKind::King && mv.from.file().abs_diff(mv.to.file()) == 2 {
            let rank = mv.from.rank() * 8;
            let (rook_from, rook_to) = if mv.to.file() == 6 { (7, 5) } else { (0, 3) };
            let rook = self
                .take(Square::new_unchecked(rank + rook_from))
                .expect("make_move: castling without a rook");
            self.place(rook, Square::new_unchecked(rank + rook_to));
        }

        // New state.
        let new_castling = old_castling
            & CASTLING_KEEP[mv.from.index() as usize]
            & CASTLING_KEEP[mv.to.index() as usize];
        let new_ep = (is_pawn && mv.from.rank().abs_diff(mv.to.rank()) == 2)
            .then(|| Square::new_unchecked((mv.from.index() + mv.to.index()) / 2));

        self.board.set_castling_rights(new_castling);
        self.board.set_ep_square(new_ep);
        self.board.set_halfmove_clock(if is_pawn || undo.captured.is_some() {
            0
        } else {
            undo.halfmove_clock.saturating_add(1)
        });
        if us == Color::Black {
            self.board.set_fullmove_number(undo.fullmove_number.saturating_add(1));
        }
        self.board.set_side_to_move(us.opposite());

        self.key ^= z.castling(new_castling) ^ z.side();
        if let Some(ep) = new_ep {
            self.key ^= z.ep_file(ep.file());
        }

        self.history.push(undo);
    }

    /// Takes back the last move, returning it, or `None` at the root.
    pub fn unmake_move(&mut self) -> Option<Move> {
        let undo = self.history.pop()?;
        let mv = undo.mv;
        let b = &mut self.board;

        let moved = b.remove(mv.to).expect("unmake_move: to-square empty");
        let original = if mv.promotion.is_some() {
            Piece { color: moved.color, kind: PieceKind::Pawn }
        } else {
            moved
        };
        b.put(original, mv.from);

        if original.kind == PieceKind::King && mv.from.file().abs_diff(mv.to.file()) == 2 {
            let rank = mv.from.rank() * 8;
            let (rook_from, rook_to) = if mv.to.file() == 6 { (7, 5) } else { (0, 3) };
            let rook = b.remove(Square::new_unchecked(rank + rook_to)).expect("unmake_move: rook missing");
            b.put(rook, Square::new_unchecked(rank + rook_from));
        }

        if let Some((victim, sq)) = undo.captured {
            b.put(victim, sq);
        }

        b.set_side_to_move(original.color);
        b.set_castling_rights(undo.castling);
        b.set_ep_square(undo.ep_square);
        b.set_halfmove_clock(undo.halfmove_clock);
        b.set_fullmove_number(undo.fullmove_number);
        self.key = undo.key;
        Some(mv)
    }

    /// How many times the current position occurred earlier in the game
    /// (within the reversible window since the last capture/pawn move).
    pub fn repetition_count(&self) -> usize {
        self.history
            .iter()
            .rev()
            .take(self.board.halfmove_clock() as usize)
            .skip(1)
            .step_by(2)
            .filter(|u| u.key == self.key)
            .count()
    }

    pub fn is_threefold_repetition(&self) -> bool {
        self.repetition_count() >= 2
    }

    pub fn is_fifty_move_draw(&self) -> bool {
        self.board.halfmove_clock() >= 100
    }

    fn place(&mut self, piece: Piece, sq: Square) {
        self.board.put(piece, sq);
        self.key ^= ZOBRIST.piece(piece, sq);
    }

    fn take(&mut self, sq: Square) -> Option<Piece> {
        let piece = self.board.remove(sq)?;
        self.key ^= ZOBRIST.piece(piece, sq);
        Some(piece)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::STARTING_FEN;

    fn play(game: &mut Game, moves: &str) {
        for m in moves.split_whitespace() {
            game.make_move(Move::parse_uci(m).unwrap());
            assert_eq!(game.key(), ZOBRIST.hash(game.board()), "key drift after {m}");
        }
    }

    #[test]
    fn zobrist_table_is_distinct() {
        let mut all: Vec<u64> = ZOBRIST.pieces.iter().flatten().flatten().copied().collect();
        all.extend(&ZOBRIST.castling[1..]);
        all.extend(&ZOBRIST.ep_file);
        all.push(ZOBRIST.side);
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), n);
    }

    #[test]
    fn incremental_key_matches_full_hash_and_unmake_restores() {
        // Captures, en passant, double pushes.
        let mut g = Game::new();
        play(&mut g, "e2e4 d7d5 e4d5 c7c5 d5c6 b8c6 g1f3 e7e5");
        // Castling both ways and a promotion.
        let mut g2 = Game::from_fen("r3k2r/1P6/8/8/8/8/6p1/R3K2R w KQkq - 0 1").unwrap();
        play(&mut g2, "e1g1 e8c8 b7b8q g2f1n a1a8");
        assert_eq!(g2.board().castling_rights(), 0);

        for (game, fen) in [
            (&mut g, STARTING_FEN),
            (&mut g2, "r3k2r/1P6/8/8/8/8/6p1/R3K2R w KQkq - 0 1"),
        ] {
            while game.unmake_move().is_some() {
                assert_eq!(game.key(), ZOBRIST.hash(game.board()));
            }
            assert_eq!(game.board().to_fen(), fen);
        }
    }

    #[test]
    fn en_passant_capture() {
        let mut g = Game::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        play(&mut g, "e5d6");
        assert_eq!(g.board().to_fen(), "4k3/8/3P4/8/8/8/8/4K3 b - - 0 1");
    }

    #[test]
    fn transpositions_share_a_key() {
        let mut a = Game::new();
        let mut b = Game::new();
        play(&mut a, "g1f3 g8f6 b1c3");
        play(&mut b, "b1c3 g8f6 g1f3");
        assert_eq!(a.key(), b.key());
        assert_ne!(a.key(), Game::new().key());
    }

    #[test]
    fn threefold_repetition() {
        let mut g = Game::new();
        assert_eq!(g.repetition_count(), 0);
        play(&mut g, "g1f3 g8f6 f3g1 f6g8");
        assert_eq!(g.repetition_count(), 1);
        assert!(!g.is_threefold_repetition());
        play(&mut g, "g1f3 g8f6 f3g1 f6g8");
        assert!(g.is_threefold_repetition());
        // A pawn move resets the window.
        play(&mut g, "e2e4");
        assert_eq!(g.repetition_count(), 0);
    }

    #[test]
    fn uci_round_trip() {
        for s in ["e2e4", "e7e8q", "a2a1n"] {
            assert_eq!(Move::parse_uci(s).unwrap().to_string(), s);
        }
        for s in ["", "e2", "e2e9", "e7e8k", "e7e8qq"] {
            assert!(Move::parse_uci(s).is_none(), "accepted {s:?}");
        }
    }
}

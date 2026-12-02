//! A game: a [`Board`] (piece placement) plus the rest of the position state
//! (side to move, castling rights, en passant, move counters), the dynamics
//! around it (making/unmaking moves, history, draw detection) and an
//! incrementally maintained Zobrist key.

use std::fmt;

use crate::board::Board;
use crate::types::{Color, Piece, PieceKind, Square};
use crate::zobrist::ZOBRIST;

pub const STARTING_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

pub mod castling {
    pub const WHITE_KINGSIDE: u8 = 1;
    pub const WHITE_QUEENSIDE: u8 = 2;
    pub const BLACK_KINGSIDE: u8 = 4;
    pub const BLACK_QUEENSIDE: u8 = 8;
    pub const ALL: [(u8, char); 4] = [
        (WHITE_KINGSIDE, 'K'),
        (WHITE_QUEENSIDE, 'Q'),
        (BLACK_KINGSIDE, 'k'),
        (BLACK_QUEENSIDE, 'q'),
    ];
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenError {
    MissingField(&'static str),
    TooManyFields,
    Placement(String),
    SideToMove(String),
    Castling(String),
    EnPassant(String),
    Counter(String),
}

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FenError::MissingField(name) => write!(f, "FEN is missing the {name} field"),
            FenError::TooManyFields => write!(f, "FEN has more than 6 fields"),
            FenError::Placement(s) => write!(f, "invalid piece placement: {s:?}"),
            FenError::SideToMove(s) => write!(f, "invalid side to move: {s:?}"),
            FenError::Castling(s) => write!(f, "invalid castling rights: {s:?}"),
            FenError::EnPassant(s) => write!(f, "invalid en passant square: {s:?}"),
            FenError::Counter(s) => write!(f, "invalid move counter: {s:?}"),
        }
    }
}

impl std::error::Error for FenError {}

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

/// Position state beyond piece placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct State {
    pub side_to_move: Color,
    /// 4-bit mask of [`castling`] flags.
    pub castling: u8,
    pub ep_square: Option<Square>,
    pub halfmove_clock: u16,
    pub fullmove_number: u16,
}

impl Default for State {
    fn default() -> Self {
        Self {
            side_to_move: Color::White,
            castling: castling::WHITE_KINGSIDE
                | castling::WHITE_QUEENSIDE
                | castling::BLACK_KINGSIDE
                | castling::BLACK_QUEENSIDE,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
        }
    }
}

/// Everything needed to take a move back.
#[derive(Clone, Copy, Debug)]
struct Undo {
    mv: Move,
    captured: Option<(Piece, Square)>,
    /// State *before* `mv`.
    state: State,
    /// Zobrist key of the position *before* `mv`.
    key: u64,
}

#[derive(Clone, Debug)]
pub struct Game {
    board: Board,
    state: State,
    key: u64,
    history: Vec<Undo>,
}

impl Default for Game {
    fn default() -> Self {
        Self::new()
    }
}

impl Game {
    /// The standard starting position.
    pub fn new() -> Self {
        Self::from_parts(Board::startpos(), State::default())
    }

    pub fn from_parts(board: Board, mut state: State) -> Self {
        state.castling &= 0b1111;
        let key = ZOBRIST.hash(&board, &state);
        Self { board, state, key, history: Vec::new() }
    }

    pub fn from_fen(fen: &str) -> Result<Self, FenError> {
        let mut fields = fen.split_whitespace();
        let placement = fields.next().ok_or(FenError::MissingField("piece placement"))?;
        let side = fields.next().ok_or(FenError::MissingField("side to move"))?;
        let castling = fields.next().ok_or(FenError::MissingField("castling"))?;
        let ep = fields.next().ok_or(FenError::MissingField("en passant"))?;
        let halfmove = fields.next().unwrap_or("0");
        let fullmove = fields.next().unwrap_or("1");
        if fields.next().is_some() {
            return Err(FenError::TooManyFields);
        }

        let board = Board::from_placement(placement)
            .ok_or_else(|| FenError::Placement(placement.to_string()))?;

        let side_to_move = match side {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err(FenError::SideToMove(side.to_string())),
        };

        let mut rights = 0;
        if castling != "-" {
            for c in castling.chars() {
                let (flag, _) = castling::ALL
                    .into_iter()
                    .find(|&(_, ch)| ch == c)
                    .ok_or_else(|| FenError::Castling(castling.to_string()))?;
                rights |= flag;
            }
        }

        let ep_square = if ep == "-" {
            None
        } else {
            Some(
                Square::parse(ep)
                    .filter(|s| s.rank() == 2 || s.rank() == 5)
                    .ok_or_else(|| FenError::EnPassant(ep.to_string()))?,
            )
        };

        let halfmove_clock = halfmove
            .parse()
            .map_err(|_| FenError::Counter(halfmove.to_string()))?;
        let fullmove_number = fullmove
            .parse()
            .map_err(|_| FenError::Counter(fullmove.to_string()))?;

        let state = State { side_to_move, castling: rights, ep_square, halfmove_clock, fullmove_number };
        Ok(Self::from_parts(board, state))
    }

    pub fn to_fen(&self) -> String {
        let st = &self.state;
        let mut s = self.board.to_placement();

        s.push_str(match st.side_to_move {
            Color::White => " w ",
            Color::Black => " b ",
        });

        if st.castling == 0 {
            s.push('-');
        } else {
            for (flag, c) in castling::ALL {
                if st.castling & flag != 0 {
                    s.push(c);
                }
            }
        }

        match st.ep_square {
            Some(sq) => s.push_str(&format!(" {sq}")),
            None => s.push_str(" -"),
        }

        s.push_str(&format!(" {} {}", st.halfmove_clock, st.fullmove_number));
        s
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    /// Zobrist key of the current position.
    pub fn key(&self) -> u64 {
        self.key
    }

    pub fn side_to_move(&self) -> Color {
        self.state.side_to_move
    }

    pub fn castling_rights(&self) -> u8 {
        self.state.castling
    }

    pub fn ep_square(&self) -> Option<Square> {
        self.state.ep_square
    }

    pub fn halfmove_clock(&self) -> u16 {
        self.state.halfmove_clock
    }

    pub fn fullmove_number(&self) -> u16 {
        self.state.fullmove_number
    }

    /// True if both games are at the same position (board and state),
    /// regardless of how they got there.
    pub fn same_position(&self, other: &Self) -> bool {
        self.board == other.board && self.state == other.state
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
        let old = self.state;
        let old_castling = old.castling;
        let old_ep = old.ep_square;

        let mut undo = Undo { mv, captured: None, state: old, key: self.key };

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

        self.state = State {
            side_to_move: us.opposite(),
            castling: new_castling,
            ep_square: new_ep,
            halfmove_clock: if is_pawn || undo.captured.is_some() {
                0
            } else {
                old.halfmove_clock.saturating_add(1)
            },
            fullmove_number: if us == Color::Black {
                old.fullmove_number.saturating_add(1)
            } else {
                old.fullmove_number
            },
        };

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

        self.state = undo.state;
        self.key = undo.key;
        Some(mv)
    }

    /// How many times the current position occurred earlier in the game
    /// (within the reversible window since the last capture/pawn move).
    pub fn repetition_count(&self) -> usize {
        self.history
            .iter()
            .rev()
            .take(self.state.halfmove_clock as usize)
            .skip(1)
            .step_by(2)
            .filter(|u| u.key == self.key)
            .count()
    }

    pub fn is_threefold_repetition(&self) -> bool {
        self.repetition_count() >= 2
    }

    pub fn is_fifty_move_draw(&self) -> bool {
        self.state.halfmove_clock >= 100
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

    fn play(game: &mut Game, moves: &str) {
        for m in moves.split_whitespace() {
            game.make_move(Move::parse_uci(m).unwrap());
            assert_eq!(game.key(), ZOBRIST.hash(game.board(), game.state()), "key drift after {m}");
        }
    }

    #[test]
    fn incremental_key_matches_full_hash_and_unmake_restores() {
        // Captures, en passant, double pushes.
        let mut g = Game::new();
        play(&mut g, "e2e4 d7d5 e4d5 c7c5 d5c6 b8c6 g1f3 e7e5");
        // Castling both ways and a promotion.
        let mut g2 = Game::from_fen("r3k2r/1P6/8/8/8/8/6p1/R3K2R w KQkq - 0 1").unwrap();
        play(&mut g2, "e1g1 e8c8 b7b8q g2f1n a1a8");
        assert_eq!(g2.castling_rights(), 0);

        for (game, fen) in [
            (&mut g, STARTING_FEN),
            (&mut g2, "r3k2r/1P6/8/8/8/8/6p1/R3K2R w KQkq - 0 1"),
        ] {
            while game.unmake_move().is_some() {
                assert_eq!(game.key(), ZOBRIST.hash(game.board(), game.state()));
            }
            assert_eq!(game.to_fen(), fen);
        }
    }

    #[test]
    fn en_passant_capture() {
        let mut g = Game::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        play(&mut g, "e5d6");
        assert_eq!(g.to_fen(), "4k3/8/3P4/8/8/8/8/4K3 b - - 0 1");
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
    fn fens_round_trip() {
        assert_eq!(Game::new().to_fen(), STARTING_FEN);
        for fen in [
            STARTING_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
            "4k3/8/8/8/8/8/8/4K3 b Kq - 12 40",
        ] {
            assert_eq!(Game::from_fen(fen).unwrap().to_fen(), fen);
        }
    }

    #[test]
    fn fen_counters_are_optional() {
        let g = Game::from_fen("4k3/8/8/8/8/8/8/4K3 w - -").unwrap();
        assert_eq!(g.to_fen(), "4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    }

    #[test]
    fn rejects_bad_fens() {
        for fen in [
            "",
            "8/8/8/8/8/8/8 w - - 0 1",
            "9/8/8/8/8/8/8/8 w - - 0 1",
            "8/8/8/8/8/8/8/8 x - - 0 1",
            "8/8/8/8/8/8/8/8 w X - 0 1",
            "8/8/8/8/8/8/8/8 w - e4 0 1",
            "8/8/8/8/8/8/8/8 w - - a 1",
            "8/8/8/8/8/8/8/8 w - - 0 1 x",
        ] {
            assert!(Game::from_fen(fen).is_err(), "accepted {fen:?}");
        }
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

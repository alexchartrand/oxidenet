//! A game: a [`Board`] (piece placement) plus the rest of the position state
//! (side to move, castling rights, en passant, move counters), the dynamics
//! around it (making/unmaking moves, history, draw detection) and an
//! incrementally maintained Zobrist key.

use std::fmt;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::move_generator::{MOVE_GEN, MoveList};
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

/// A move packed into 16 bits: from-square (bits 0–5), to-square (6–11) and
/// a 4-bit flag (12–15) saying what kind of move it is, so making it never
/// has to inspect the board to tell castling, en passant or a double push
/// apart from an ordinary move.
///
/// Castling is encoded as the king moving two files. Moves are produced by
/// the move generator or by [`Game::parse_uci`], which fills in the flag.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Move(u16);

impl Move {
    // Flags (the standard "from-to-flags" layout). Bit 2 marks a capture,
    // bit 3 a promotion; for promotions the low two bits pick the piece.
    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const KING_CASTLE: u16 = 2;
    pub const QUEEN_CASTLE: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EN_PASSANT: u16 = 5;
    pub const PROMOTION: u16 = 8;
    pub const PROMOTION_CAPTURE: u16 = 12;

    /// The null move (a1a1, quiet). Placeholder only; never playable.
    pub const NULL: Self = Self(0);

    pub const fn new(from: Square, to: Square, flag: u16) -> Self {
        debug_assert!(flag < 16 && flag != 6 && flag != 7);
        Self(from.index() as u16 | (to.index() as u16) << 6 | flag << 12)
    }

    /// A promotion to `kind` (knight, bishop, rook or queen).
    pub const fn promotion(from: Square, to: Square, kind: PieceKind, capture: bool) -> Self {
        let piece = match kind {
            PieceKind::Knight => 0,
            PieceKind::Bishop => 1,
            PieceKind::Rook => 2,
            PieceKind::Queen => 3,
            _ => panic!("promotion to a pawn or king"),
        };
        let base = if capture {
            Self::PROMOTION_CAPTURE
        } else {
            Self::PROMOTION
        };
        Self::new(from, to, base | piece)
    }

    #[inline]
    pub const fn from(self) -> Square {
        Square::new_unchecked((self.0 & 0x3F) as u8)
    }

    #[inline]
    pub const fn to(self) -> Square {
        Square::new_unchecked((self.0 >> 6 & 0x3F) as u8)
    }

    #[inline]
    pub const fn flag(self) -> u16 {
        self.0 >> 12
    }

    /// The raw 16-bit encoding.
    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Rebuilds a move from [`Move::bits`]. The bits are not checked against
    /// any position: only pass values that came from `bits()` on a legal move.
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Captures, including en passant and capturing promotions.
    #[inline]
    pub const fn is_capture(self) -> bool {
        self.flag() & Self::CAPTURE != 0
    }

    #[inline]
    pub const fn is_en_passant(self) -> bool {
        self.flag() == Self::EN_PASSANT
    }

    #[inline]
    pub const fn is_double_push(self) -> bool {
        self.flag() == Self::DOUBLE_PUSH
    }

    #[inline]
    pub const fn is_castle(self) -> bool {
        matches!(self.flag(), Self::KING_CASTLE | Self::QUEEN_CASTLE)
    }

    /// The piece promoted to, if this is a promotion.
    #[inline]
    pub const fn promotion_piece(self) -> Option<PieceKind> {
        if self.flag() & Self::PROMOTION == 0 {
            return None;
        }
        Some(match self.flag() & 3 {
            0 => PieceKind::Knight,
            1 => PieceKind::Bishop,
            2 => PieceKind::Rook,
            _ => PieceKind::Queen,
        })
    }
}

impl fmt::Display for Move {
    /// UCI notation, e.g. `e2e4` or `e7e8q`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.from(), self.to())?;
        if let Some(p) = self.promotion_piece() {
            write!(f, "{}", p.char())?;
        }
        Ok(())
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Move({self}, flag {})", self.flag())
    }
}

/// Why a UCI string couldn't be played in a position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoveError {
    /// Not of the form `e2e4` / `e7e8q`.
    Malformed(String),
    /// Well-formed, but not a legal move in the position.
    Illegal(String),
}

impl fmt::Display for MoveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MoveError::Malformed(s) => write!(f, "invalid UCI move: {s:?}"),
            MoveError::Illegal(s) => write!(f, "illegal move: {s:?}"),
        }
    }
}

impl std::error::Error for MoveError {}

/// Splits UCI notation into from, to and promotion piece, without a position.
fn parse_uci_parts(s: &str) -> Option<(Square, Square, Option<PieceKind>)> {
    let from = Square::parse(s.get(0..2)?)?;
    let to = Square::parse(s.get(2..4)?)?;
    let promotion = match s.get(4..)? {
        "" => None,
        "n" => Some(PieceKind::Knight),
        "b" => Some(PieceKind::Bishop),
        "r" => Some(PieceKind::Rook),
        "q" => Some(PieceKind::Queen),
        _ => return None,
    };
    Some((from, to, promotion))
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

/// Rook (from, to) squares for a castling move.
fn castling_rook_squares(mv: Move) -> (Square, Square) {
    let rank = mv.from().rank() * 8;
    let (from_file, to_file) = if mv.flag() == Move::KING_CASTLE {
        (7, 5)
    } else {
        (0, 3)
    };
    (
        Square::new_unchecked(rank + from_file),
        Square::new_unchecked(rank + to_file),
    )
}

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
        Self {
            board,
            state,
            key,
            history: Vec::new(),
        }
    }

    pub fn from_fen(fen: &str) -> Result<Self, FenError> {
        let mut fields = fen.split_whitespace();
        let placement = fields
            .next()
            .ok_or(FenError::MissingField("piece placement"))?;
        let side = fields
            .next()
            .ok_or(FenError::MissingField("side to move"))?;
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

        let state = State {
            side_to_move,
            castling: rights,
            ep_square,
            halfmove_clock,
            fullmove_number,
        };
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

    /// Enemy pieces giving check to the side to move (0, 1 or 2 of them).
    pub fn checkers(&self) -> Bitboard {
        let us = self.state.side_to_move;
        let king = self.board.king_square(us);
        MOVE_GEN.attackers_to(&self.board, king, self.board.occupied())
            & self.board.by_color(us.opposite())
    }

    /// Legal moves for the side to move.
    pub fn legal_moves(&self) -> MoveList {
        let mut list = MoveList::new();
        MOVE_GEN.legal_moves(&self.board, &self.state, &mut list);
        list
    }

    /// Pseudo-legal moves for the side to move: they may leave the mover's
    /// king in check. See [`crate::move_generator::MoveGenerator::pseudo_legal_moves`].
    pub fn pseudo_legal_moves(&self) -> MoveList {
        let mut list = MoveList::new();
        MOVE_GEN.pseudo_legal_moves(&self.board, &self.state, &mut list);
        list
    }

    /// Whether the side to move is in check.
    pub fn in_check(&self) -> bool {
        !self.checkers().is_empty()
    }

    /// Finds the legal move written in UCI notation (`e2e4`, `e7e8q`,
    /// castling as `e1g1`), with its flag filled in from the position.
    pub fn parse_uci(&self, uci: &str) -> Result<Move, MoveError> {
        let (from, to, promotion) =
            parse_uci_parts(uci).ok_or_else(|| MoveError::Malformed(uci.to_string()))?;
        self.legal_moves()
            .iter()
            .copied()
            .find(|m| m.from() == from && m.to() == to && m.promotion_piece() == promotion)
            .ok_or_else(|| MoveError::Illegal(uci.to_string()))
    }

    /// Parses and plays a UCI move, rejecting illegal ones.
    pub fn play_uci(&mut self, uci: &str) -> Result<Move, MoveError> {
        let mv = self.parse_uci(uci)?;
        self.make_move(mv);
        Ok(mv)
    }

    /// Counts the leaf positions reached by playing every legal move
    /// sequence of length `depth` (perft). Used to verify the move generator
    /// against known counts and to benchmark it. The last ply is counted
    /// from the move list without making the moves ("bulk counting").
    pub fn perft(&mut self, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let moves = self.legal_moves();
        if depth == 1 {
            return moves.len() as u64;
        }
        let mut nodes = 0;
        for &mv in &moves {
            self.make_move(mv);
            nodes += self.perft(depth - 1);
            self.unmake_move();
        }
        nodes
    }

    /// The side to move is in check and has no legal move.
    pub fn is_checkmate(&self) -> bool {
        self.in_check() && self.legal_moves().is_empty()
    }

    /// The side to move is not in check but has no legal move.
    pub fn is_stalemate(&self) -> bool {
        !self.in_check() && self.legal_moves().is_empty()
    }

    /// Neither side can ever checkmate: no pawns, rooks or queens, and either
    /// at most one minor piece in total, or only bishops all on the same
    /// square color (any number, either side).
    pub fn is_insufficient_material(&self) -> bool {
        let b = &self.board;
        let both = |kind| b.pieces(Color::White, kind) | b.pieces(Color::Black, kind);
        let heavy = both(PieceKind::Pawn) | both(PieceKind::Rook) | both(PieceKind::Queen);
        if !heavy.is_empty() {
            return false;
        }
        let knights = both(PieceKind::Knight);
        let bishops = both(PieceKind::Bishop);
        if (knights | bishops).count() <= 1 {
            return true;
        }
        const DARK_SQUARES: Bitboard = Bitboard(0xAA55_AA55_AA55_AA55);
        knights.is_empty()
            && ((bishops & DARK_SQUARES).is_empty() || (bishops & !DARK_SQUARES).is_empty())
    }

    pub fn ply(&self) -> usize {
        self.history.len()
    }

    /// Plays `mv`, updating the board and the Zobrist key incrementally.
    ///
    /// The move is trusted: it should come from [`Self::legal_moves`] or
    /// [`Self::parse_uci`] in this position. Its flag decides captures,
    /// castling, en passant and promotion without inspecting the board.
    ///
    /// # Panics
    /// If `mv.from()` is empty, or a castling move has no rook in the corner.
    pub fn make_move(&mut self, mv: Move) {
        let z = &ZOBRIST;
        let (from, to) = (mv.from(), mv.to());
        let piece = self
            .board
            .piece_at(from)
            .expect("make_move: no piece on from-square");
        let us = piece.color;
        let old = self.state;

        let mut undo = Undo {
            mv,
            captured: None,
            state: old,
            key: self.key,
        };

        // Strip the state-dependent parts of the key; re-added at the end.
        self.key ^= z.castling(old.castling);
        if let Some(ep) = old.ep_square {
            self.key ^= z.ep_file(ep.file());
        }

        // Capture (the victim sits beside `to` for en passant).
        if mv.is_capture() {
            let capture_sq = if mv.is_en_passant() {
                Square::new_unchecked(from.rank() * 8 + to.file())
            } else {
                to
            };
            let victim = self
                .take(capture_sq)
                .expect("make_move: capture of an empty square");
            undo.captured = Some((victim, capture_sq));
        }

        // Move (and possibly promote) the piece.
        self.take(from);
        let placed = match mv.promotion_piece() {
            Some(kind) => Piece { color: us, kind },
            None => piece,
        };
        self.place(placed, to);

        // Castling: bring the rook across.
        if mv.is_castle() {
            let (rook_from, rook_to) = castling_rook_squares(mv);
            let rook = self
                .take(rook_from)
                .expect("make_move: castling without a rook");
            self.place(rook, rook_to);
        }

        // New state.
        let new_castling = old.castling
            & CASTLING_KEEP[from.index() as usize]
            & CASTLING_KEEP[to.index() as usize];
        let new_ep = mv
            .is_double_push()
            .then(|| Square::new_unchecked((from.index() + to.index()) / 2));

        self.state = State {
            side_to_move: us.opposite(),
            castling: new_castling,
            ep_square: new_ep,
            halfmove_clock: if piece.kind == PieceKind::Pawn || mv.is_capture() {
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

        let moved = b.remove(mv.to()).expect("unmake_move: to-square empty");
        let original = if mv.promotion_piece().is_some() {
            Piece {
                color: moved.color,
                kind: PieceKind::Pawn,
            }
        } else {
            moved
        };
        b.put(original, mv.from());

        if mv.is_castle() {
            let (rook_from, rook_to) = castling_rook_squares(mv);
            let rook = b.remove(rook_to).expect("unmake_move: rook missing");
            b.put(rook, rook_from);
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
            game.play_uci(m).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(
                game.key(),
                ZOBRIST.hash(game.board(), game.state()),
                "key drift after {m}"
            );
        }
    }

    #[test]
    fn incremental_key_matches_full_hash_and_unmake_restores() {
        // Captures, en passant, double pushes.
        let mut g = Game::new();
        play(&mut g, "e2e4 d7d5 e4d5 c7c5 d5c6 b8c6 g1f3 e7e5");
        // Castling both ways, capturing promotions for both sides, a king capture.
        let mut g2 = Game::from_fen("r3k2r/6P1/8/8/8/8/1p6/R3K2R w KQkq - 0 1").unwrap();
        play(&mut g2, "e1g1 e8c8 g7h8q b2a1n h8d8 c8d8");
        assert_eq!(g2.castling_rights(), 0);

        for (game, fen) in [
            (&mut g, STARTING_FEN),
            (&mut g2, "r3k2r/6P1/8/8/8/8/1p6/R3K2R w KQkq - 0 1"),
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
    fn checkers() {
        let g = Game::new();
        assert!(!g.in_check());

        // Scholar's mate: queen on f7 checks, protected by the c4 bishop.
        let mut g = Game::new();
        play(&mut g, "e2e4 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7");
        assert_eq!(g.checkers(), Bitboard::from_square(Square::F7));

        // Double check: knight d6 and rook e1 against the e8 king.
        let g = Game::from_fen("4k3/8/3N4/8/8/8/8/4R1K1 b - - 0 1").unwrap();
        assert_eq!(
            g.checkers(),
            Bitboard::from_squares(&[Square::D6, Square::E1])
        );

        // Pawn check, and checks only count against the side to move.
        let g = Game::from_fen("8/8/8/3k4/4P3/8/8/4K3 b - - 0 1").unwrap();
        assert_eq!(g.checkers(), Bitboard::from_square(Square::E4));
        let g = Game::from_fen("8/8/8/3k4/4P3/8/8/4K3 w - - 0 1").unwrap();
        assert!(!g.in_check());
    }

    #[test]
    fn move_encoding() {
        let m = Move::new(Square::E2, Square::E4, Move::DOUBLE_PUSH);
        assert_eq!((m.from(), m.to()), (Square::E2, Square::E4));
        assert!(m.is_double_push() && !m.is_capture() && m.promotion_piece().is_none());
        assert_eq!(std::mem::size_of::<Move>(), 2);

        for kind in [
            PieceKind::Knight,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::Queen,
        ] {
            for capture in [false, true] {
                let m = Move::promotion(Square::B7, Square::A8, kind, capture);
                assert_eq!(m.promotion_piece(), Some(kind));
                assert_eq!(m.is_capture(), capture);
                assert_eq!((m.from(), m.to()), (Square::B7, Square::A8));
            }
        }
        let ep = Move::new(Square::E5, Square::D6, Move::EN_PASSANT);
        assert!(ep.is_capture() && ep.is_en_passant() && !ep.is_castle());
        assert!(Move::new(Square::E1, Square::C1, Move::QUEEN_CASTLE).is_castle());
    }

    #[test]
    fn parse_uci_fills_in_flags() {
        let g = Game::from_fen("r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1").unwrap();
        assert_eq!(g.parse_uci("e1g1").unwrap().flag(), Move::KING_CASTLE);
        assert_eq!(g.parse_uci("e1c1").unwrap().flag(), Move::QUEEN_CASTLE);
        assert_eq!(g.parse_uci("e5d6").unwrap().flag(), Move::EN_PASSANT);
        assert_eq!(
            g.parse_uci("b7a8q").unwrap().flag(),
            Move::PROMOTION_CAPTURE | 3
        );
        assert_eq!(g.parse_uci("b7b8n").unwrap().flag(), Move::PROMOTION);
        assert_eq!(g.parse_uci("a1a8").unwrap().flag(), Move::CAPTURE);
        assert_eq!(g.parse_uci("e5e6").unwrap().flag(), Move::QUIET);
    }

    #[test]
    fn uci_round_trip() {
        let g = Game::from_fen("r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1").unwrap();
        for &mv in &g.legal_moves() {
            assert_eq!(g.parse_uci(&mv.to_string()), Ok(mv));
        }
        for s in ["", "e2", "e2e9", "e7e8k", "e7e8qq", "b7b8"] {
            let err = g.parse_uci(s).unwrap_err();
            let expected_illegal = s == "b7b8"; // well-formed, but a promotion piece is required
            assert_eq!(
                matches!(err, MoveError::Illegal(_)),
                expected_illegal,
                "{s:?}"
            );
        }
        assert!(matches!(g.parse_uci("a2a3"), Err(MoveError::Illegal(_)))); // empty square
        assert!(matches!(g.parse_uci("e8e7"), Err(MoveError::Illegal(_)))); // not our piece
    }

    #[test]
    fn checkmate_and_stalemate() {
        let mut g = Game::new();
        play(&mut g, "f2f3 e7e5 g2g4 d8h4"); // fool's mate
        assert!(g.is_checkmate() && !g.is_stalemate());

        let g = Game::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        assert!(g.is_stalemate() && !g.is_checkmate());

        let g = Game::new();
        assert!(!g.is_checkmate() && !g.is_stalemate());
    }

    #[test]
    fn insufficient_material() {
        for (fen, expected) in [
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", true),      // K v K
            ("4k3/8/8/8/8/8/8/4KN2 w - - 0 1", true),     // K+N v K
            ("4k3/8/8/8/8/8/8/4KB2 w - - 0 1", true),     // K+B v K
            ("4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1", true),   // bishops on same color (c1, f8)
            ("4k1b1/8/8/8/8/8/8/2B1K3 w - - 0 1", false), // opposite colors (c1, g8)
            ("4k3/8/8/8/8/8/8/3NKN2 w - - 0 1", false),   // two knights
            ("4kn2/8/8/8/8/8/8/4KB2 w - - 0 1", false),   // knight v bishop
            ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", false),   // pawn
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", false),    // rook
        ] {
            let g = Game::from_fen(fen).unwrap();
            assert_eq!(g.is_insufficient_material(), expected, "{fen}");
        }
    }
}

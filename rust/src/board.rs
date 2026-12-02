use std::fmt;

use crate::bitboard::Bitboard;
use crate::types::{Color, Piece, PieceKind, Square};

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

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Board {
    /// `pieces[color][kind]`
    pieces: [[Bitboard; 6]; 2],
    /// `colors[color]`: union of that side's pieces.
    colors: [Bitboard; 2],
    /// Mailbox indexed by square, mirroring the bitboards for O(1) `piece_at`.
    mailbox: [Option<Piece>; 64],
    side_to_move: Color,
    castling: u8,
    ep_square: Option<Square>,
    halfmove_clock: u16,
    fullmove_number: u16,
}

impl Default for Board {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Board {
    pub fn empty() -> Self {
        Self {
            pieces: [[Bitboard::EMPTY; 6]; 2],
            colors: [Bitboard::EMPTY; 2],
            mailbox: [None; 64],
            side_to_move: Color::White,
            castling: 0,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
        }
    }

    pub fn startpos() -> Self {
        Self::from_fen(STARTING_FEN).expect("starting FEN is valid")
    }

    pub fn pieces(&self, color: Color, kind: PieceKind) -> Bitboard {
        self.pieces[color.index()][kind.index()]
    }

    pub fn by_color(&self, color: Color) -> Bitboard {
        self.colors[color.index()]
    }

    pub fn occupied(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    pub fn side_to_move(&self) -> Color {
        self.side_to_move
    }

    pub fn castling_rights(&self) -> u8 {
        self.castling
    }

    pub fn ep_square(&self) -> Option<Square> {
        self.ep_square
    }

    pub fn halfmove_clock(&self) -> u16 {
        self.halfmove_clock
    }

    pub fn fullmove_number(&self) -> u16 {
        self.fullmove_number
    }

    pub fn set_side_to_move(&mut self, color: Color) {
        self.side_to_move = color;
    }

    pub fn set_castling_rights(&mut self, rights: u8) {
        self.castling = rights & 0b1111;
    }

    pub fn set_ep_square(&mut self, sq: Option<Square>) {
        self.ep_square = sq;
    }

    pub fn set_halfmove_clock(&mut self, n: u16) {
        self.halfmove_clock = n;
    }

    pub fn set_fullmove_number(&mut self, n: u16) {
        self.fullmove_number = n;
    }

    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq.index() as usize]
    }

    /// Places `piece` on `sq`, replacing whatever was there.
    pub fn put(&mut self, piece: Piece, sq: Square) {
        self.remove(sq);
        let bb = Bitboard::from_square(sq);
        self.pieces[piece.color.index()][piece.kind.index()] |= bb;
        self.colors[piece.color.index()] |= bb;
        self.mailbox[sq.index() as usize] = Some(piece);
    }

    /// Removes and returns the piece on `sq`, if any.
    pub fn remove(&mut self, sq: Square) -> Option<Piece> {
        let piece = self.mailbox[sq.index() as usize].take()?;
        let mask = !Bitboard::from_square(sq);
        self.pieces[piece.color.index()][piece.kind.index()] &= mask;
        self.colors[piece.color.index()] &= mask;
        Some(piece)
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

        let mut board = Self::empty();
        let bad_placement = || FenError::Placement(placement.to_string());

        let ranks: Vec<&str> = placement.split('/').collect();
        if ranks.len() != 8 {
            return Err(bad_placement());
        }
        for (i, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - i as u8;
            let mut file = 0u8;
            for c in rank_str.chars() {
                if let Some(d) = c.to_digit(10) {
                    if !(1..=8).contains(&d) {
                        return Err(bad_placement());
                    }
                    file += d as u8;
                } else {
                    let piece = Piece::from_fen_char(c).ok_or_else(bad_placement)?;
                    let sq = Square::from_file_rank(file, rank).ok_or_else(bad_placement)?;
                    board.put(piece, sq);
                    file += 1;
                }
                if file > 8 {
                    return Err(bad_placement());
                }
            }
            if file != 8 {
                return Err(bad_placement());
            }
        }

        board.side_to_move = match side {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err(FenError::SideToMove(side.to_string())),
        };

        if castling != "-" {
            for c in castling.chars() {
                let (flag, _) = castling::ALL
                    .into_iter()
                    .find(|&(_, ch)| ch == c)
                    .ok_or_else(|| FenError::Castling(castling.to_string()))?;
                board.castling |= flag;
            }
        }

        if ep != "-" {
            let sq = Square::parse(ep)
                .filter(|s| s.rank() == 2 || s.rank() == 5)
                .ok_or_else(|| FenError::EnPassant(ep.to_string()))?;
            board.ep_square = Some(sq);
        }

        board.halfmove_clock = halfmove
            .parse()
            .map_err(|_| FenError::Counter(halfmove.to_string()))?;
        board.fullmove_number = fullmove
            .parse()
            .map_err(|_| FenError::Counter(fullmove.to_string()))?;

        Ok(board)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(90);
        for rank in (0..8u8).rev() {
            let mut empty = 0u8;
            for file in 0..8u8 {
                match self.piece_at(Square::new_unchecked(rank * 8 + file)) {
                    Some(p) => {
                        if empty > 0 {
                            s.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        s.push(p.to_fen_char());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }

        s.push_str(match self.side_to_move {
            Color::White => " w ",
            Color::Black => " b ",
        });

        if self.castling == 0 {
            s.push('-');
        } else {
            for (flag, c) in castling::ALL {
                if self.castling & flag != 0 {
                    s.push(c);
                }
            }
        }

        match self.ep_square {
            Some(sq) => s.push_str(&format!(" {sq}")),
            None => s.push_str(" -"),
        }

        s.push_str(&format!(" {} {}", self.halfmove_clock, self.fullmove_number));
        s
    }
}

impl fmt::Display for Board {
    /// ASCII board, rank 8 on top.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in (0..8u8).rev() {
            for file in 0..8u8 {
                let c = self
                    .piece_at(Square::new_unchecked(rank * 8 + file))
                    .map_or('.', Piece::to_fen_char);
                write!(f, "{c}")?;
                if file < 7 {
                    f.write_str(" ")?;
                }
            }
            if rank > 0 {
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_round_trips() {
        let b = Board::startpos();
        assert_eq!(b.to_fen(), STARTING_FEN);
        assert_eq!(b.occupied().count(), 32);
        assert_eq!(b.pieces(Color::White, PieceKind::Pawn).0, 0x0000_0000_0000_FF00);
        assert_eq!(b.pieces(Color::Black, PieceKind::King).0, 1u64 << 60);
    }

    #[test]
    fn other_fens_round_trip() {
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
            "4k3/8/8/8/8/8/8/4K3 b Kq - 12 40",
        ] {
            assert_eq!(Board::from_fen(fen).unwrap().to_fen(), fen);
        }
    }

    #[test]
    fn counters_are_optional() {
        let b = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - -").unwrap();
        assert_eq!(b.to_fen(), "4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    }

    #[test]
    fn rejects_bad_fens() {
        for fen in [
            "",
            "8/8/8/8/8/8/8 w - - 0 1",
            "9/8/8/8/8/8/8/8 w - - 0 1",
            "ppppppppp/8/8/8/8/8/8/8 w - - 0 1",
            "x7/8/8/8/8/8/8/8 w - - 0 1",
            "8/8/8/8/8/8/8/8 x - - 0 1",
            "8/8/8/8/8/8/8/8 w X - 0 1",
            "8/8/8/8/8/8/8/8 w - e4 0 1",
            "8/8/8/8/8/8/8/8 w - - a 1",
        ] {
            assert!(Board::from_fen(fen).is_err(), "accepted {fen:?}");
        }
    }

    #[test]
    fn put_and_remove() {
        let mut b = Board::empty();
        let e4 = Square::parse("e4").unwrap();
        let wq = Piece { color: Color::White, kind: PieceKind::Queen };
        let bn = Piece { color: Color::Black, kind: PieceKind::Knight };
        b.put(wq, e4);
        b.put(bn, e4);
        assert_eq!(b.piece_at(e4), Some(bn));
        assert!(b.by_color(Color::White).is_empty());
        assert_eq!(b.remove(e4), Some(bn));
        assert!(b.occupied().is_empty());
        assert_eq!(b.piece_at(e4), None);
    }

    #[test]
    fn mailbox_matches_bitboards() {
        let b = Board::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        for i in 0..64u8 {
            let sq = Square::new_unchecked(i);
            let from_bb = [Color::White, Color::Black].into_iter().find_map(|color| {
                PieceKind::ALL
                    .into_iter()
                    .find(|k| b.pieces(color, *k).contains(sq))
                    .map(|kind| Piece { color, kind })
            });
            assert_eq!(b.piece_at(sq), from_bb, "mismatch on {sq}");
        }
    }
}

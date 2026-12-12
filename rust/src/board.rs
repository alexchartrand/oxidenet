use std::fmt;

use crate::bitboard::Bitboard;
use crate::types::{Color, Piece, PieceKind, Square};

/// Piece-placement field of the standard starting position.
pub const STARTING_PLACEMENT: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";

/// Piece placement only. Side to move, castling rights, en passant and the
/// move counters live in [`crate::game::Game`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Board {
    /// `pieces[color][kind]`
    pieces: [[Bitboard; 6]; 2],
    /// `colors[color]`: union of that side's pieces.
    colors: [Bitboard; 2],
    /// Mailbox indexed by square, mirroring the bitboards for O(1) `piece_at`.
    mailbox: [Option<Piece>; 64],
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
        }
    }

    pub fn startpos() -> Self {
        Self::from_placement(STARTING_PLACEMENT).expect("starting placement is valid")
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

    pub fn empty_squares(&self) -> Bitboard {
        !self.occupied()
    }

    pub fn king_square(&self, color: Color) -> Square {
        self.pieces(color, PieceKind::King)
            .lsb()
            .expect("king is always present")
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

    /// Parses the piece-placement field of a FEN, e.g.
    /// `"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"`.
    pub fn from_placement(placement: &str) -> Option<Self> {
        let mut board = Self::empty();
        let ranks: Vec<&str> = placement.split('/').collect();
        if ranks.len() != 8 {
            return None;
        }
        for (i, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - i as u8;
            let mut file = 0u8;
            for c in rank_str.chars() {
                if let Some(d) = c.to_digit(10) {
                    if !(1..=8).contains(&d) {
                        return None;
                    }
                    file += d as u8;
                } else {
                    let piece = Piece::from_fen_char(c)?;
                    let sq = Square::from_file_rank(file, rank)?;
                    board.put(piece, sq);
                    file += 1;
                }
                if file > 8 {
                    return None;
                }
            }
            if file != 8 {
                return None;
            }
        }
        Some(board)
    }

    /// The piece-placement field of a FEN.
    pub fn to_placement(&self) -> String {
        let mut s = String::with_capacity(71);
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
        assert_eq!(b.to_placement(), STARTING_PLACEMENT);
        assert_eq!(b.occupied().count(), 32);
        assert_eq!(
            b.pieces(Color::White, PieceKind::Pawn).0,
            0x0000_0000_0000_FF00
        );
        assert_eq!(b.pieces(Color::Black, PieceKind::King).0, 1u64 << 60);
    }

    #[test]
    fn other_placements_round_trip() {
        for placement in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8",
            "4k3/8/8/8/8/8/8/4K3",
        ] {
            assert_eq!(
                Board::from_placement(placement).unwrap().to_placement(),
                placement
            );
        }
    }

    #[test]
    fn rejects_bad_placements() {
        for placement in [
            "",
            "8/8/8/8/8/8/8",
            "9/8/8/8/8/8/8/8",
            "ppppppppp/8/8/8/8/8/8/8",
            "x7/8/8/8/8/8/8/8",
            "8/8/8/8/8/8/8/8/8",
        ] {
            assert!(
                Board::from_placement(placement).is_none(),
                "accepted {placement:?}"
            );
        }
    }

    #[test]
    fn put_and_remove() {
        let mut b = Board::empty();
        let e4 = Square::parse("e4").unwrap();
        let wq = Piece {
            color: Color::White,
            kind: PieceKind::Queen,
        };
        let bn = Piece {
            color: Color::Black,
            kind: PieceKind::Knight,
        };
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
        let b = Board::from_placement("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R")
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

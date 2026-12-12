use std::fmt;

/// A board square, 0 = a1, 1 = b1, ..., 63 = h8 (little-endian rank-file mapping).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Square(u8);

/// Defines the eight square constants of one rank, files a..h in order.
macro_rules! rank_squares {
    ($rank:expr; $a:ident $b:ident $c:ident $d:ident $e:ident $f:ident $g:ident $h:ident) => {
        pub const $a: Square = Square($rank * 8);
        pub const $b: Square = Square($rank * 8 + 1);
        pub const $c: Square = Square($rank * 8 + 2);
        pub const $d: Square = Square($rank * 8 + 3);
        pub const $e: Square = Square($rank * 8 + 4);
        pub const $f: Square = Square($rank * 8 + 5);
        pub const $g: Square = Square($rank * 8 + 6);
        pub const $h: Square = Square($rank * 8 + 7);
    };
}

impl Square {
    rank_squares!(0; A1 B1 C1 D1 E1 F1 G1 H1);
    rank_squares!(1; A2 B2 C2 D2 E2 F2 G2 H2);
    rank_squares!(2; A3 B3 C3 D3 E3 F3 G3 H3);
    rank_squares!(3; A4 B4 C4 D4 E4 F4 G4 H4);
    rank_squares!(4; A5 B5 C5 D5 E5 F5 G5 H5);
    rank_squares!(5; A6 B6 C6 D6 E6 F6 G6 H6);
    rank_squares!(6; A7 B7 C7 D7 E7 F7 G7 H7);
    rank_squares!(7; A8 B8 C8 D8 E8 F8 G8 H8);

    pub const fn new(index: u8) -> Option<Self> {
        if index < 64 { Some(Self(index)) } else { None }
    }

    pub(crate) const fn new_unchecked(index: u8) -> Self {
        debug_assert!(index < 64);
        Self(index)
    }

    pub const fn from_file_rank(file: u8, rank: u8) -> Option<Self> {
        if file < 8 && rank < 8 {
            Some(Self(rank * 8 + file))
        } else {
            None
        }
    }

    pub const fn index(self) -> u8 {
        self.0
    }

    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }

    /// Parses algebraic notation such as `"e4"`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.as_bytes() {
            [f @ b'a'..=b'h', r @ b'1'..=b'8'] => Self::from_file_rank(f - b'a', r - b'1'),
            _ => None,
        }
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}{}",
            (b'a' + self.file()) as char,
            (b'1' + self.rank()) as char
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    pub const ALL: [Color; 2] = [Color::White, Color::Black];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn opposite(self) -> Self {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PieceKind {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl PieceKind {
    pub const ALL: [PieceKind; 6] = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::Queen,
        PieceKind::King,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    /// Lowercase letter used in FEN (`p`, `n`, `b`, `r`, `q`, `k`).
    pub const fn char(self) -> char {
        match self {
            PieceKind::Pawn => 'p',
            PieceKind::Knight => 'n',
            PieceKind::Bishop => 'b',
            PieceKind::Rook => 'r',
            PieceKind::Queen => 'q',
            PieceKind::King => 'k',
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    pub color: Color,
    pub kind: PieceKind,
}

impl Piece {
    /// Uppercase = white, lowercase = black, as in FEN.
    pub fn from_fen_char(c: char) -> Option<Self> {
        let color = if c.is_ascii_uppercase() {
            Color::White
        } else {
            Color::Black
        };
        let lower = c.to_ascii_lowercase();
        let kind = PieceKind::ALL.into_iter().find(|k| k.char() == lower)?;
        Some(Self { color, kind })
    }

    pub fn to_fen_char(self) -> char {
        match self.color {
            Color::White => self.kind.char().to_ascii_uppercase(),
            Color::Black => self.kind.char(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_constants_match_names() {
        assert_eq!(Square::A1.index(), 0);
        assert_eq!(Square::H1.index(), 7);
        assert_eq!(Square::E4, Square::parse("e4").unwrap());
        assert_eq!(Square::H8.index(), 63);
        assert_eq!(Square::C2.to_string(), "c2");
    }
}

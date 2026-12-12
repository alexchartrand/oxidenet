use std::fmt;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::types::Square;

/// A set of squares, one bit per square (bit 0 = a1, bit 63 = h8).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Bitboard(pub u64);

impl Bitboard {
    pub const EMPTY: Self = Self(0);
    pub const FULL: Self = Self(u64::MAX);
    pub const FILE_A: Self = Self(0x0101_0101_0101_0101);
    pub const FILE_H: Self = Self(0x8080_8080_8080_8080);
    pub const RANK_1: Self = Self(0x0000_0000_0000_00FF);
    pub const RANK_8: Self = Self(0xFF00_0000_0000_0000);

    pub const fn from_square(sq: Square) -> Self {
        Self(1u64 << sq.index())
    }

    /// Bitboard with every listed square set. Usable in `const` items.
    pub const fn from_squares(squares: &[Square]) -> Self {
        let mut bits = 0u64;
        let mut i = 0;
        // `for` loops aren't allowed in const fn yet, hence `while`.
        while i < squares.len() {
            bits |= 1u64 << squares[i].index();
            i += 1;
        }
        Self(bits)
    }

    /// Union of all listed bitboards. Usable in `const` items, where `|` is not.
    pub const fn union(boards: &[Bitboard]) -> Self {
        let mut bits = 0u64;
        let mut i = 0;
        while i < boards.len() {
            bits |= boards[i].0;
            i += 1;
        }
        Self(bits)
    }

    /// All squares on `rank` (0 = rank 1).
    pub const fn rank(rank: u8) -> Self {
        Self(Self::RANK_1.0 << (8 * rank))
    }

    /// All squares on `file` (0 = a-file).
    pub const fn file(file: u8) -> Self {
        Self(Self::FILE_A.0 << file)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    pub const fn contains(self, sq: Square) -> bool {
        self.0 & (1u64 << sq.index()) != 0
    }

    pub fn set(&mut self, sq: Square) {
        self.0 |= 1u64 << sq.index();
    }

    pub fn clear(&mut self, sq: Square) {
        self.0 &= !(1u64 << sq.index());
    }

    /// Lowest set square, if any.
    pub const fn lsb(self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(Square::new_unchecked(self.0.trailing_zeros() as u8))
        }
    }

    /// Removes and returns the lowest set square.
    pub fn pop_lsb(&mut self) -> Option<Square> {
        let sq = self.lsb()?;
        self.0 &= self.0 - 1;
        Some(sq)
    }

    // One-step shifts. u64 shifts drop bits that fall off the board;
    // east/west mask out squares that would wrap onto the other side.
    pub const fn north(self) -> Self {
        Self(self.0 << 8)
    }

    pub const fn south(self) -> Self {
        Self(self.0 >> 8)
    }

    pub const fn east(self) -> Self {
        Self((self.0 << 1) & !Self::FILE_A.0)
    }

    pub const fn west(self) -> Self {
        Self((self.0 >> 1) & !Self::FILE_H.0)
    }

    pub const fn north_west(self) -> Self {
        Self((self.0 << 7) & !Self::FILE_H.0)
    }

    pub const fn north_east(self) -> Self {
        Self((self.0 << 9) & !Self::FILE_A.0)
    }

    pub const fn south_west(self) -> Self {
        Self((self.0 >> 9) & !Self::FILE_H.0)
    }

    pub const fn south_east(self) -> Self {
        Self((self.0 >> 7) & !Self::FILE_A.0)
    }
}

/// Iterates over set squares from a1 to h8.
pub struct Squares(Bitboard);

impl Iterator for Squares {
    type Item = Square;

    fn next(&mut self) -> Option<Square> {
        self.0.pop_lsb()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.0.count() as usize;
        (n, Some(n))
    }
}

impl ExactSizeIterator for Squares {}

impl IntoIterator for Bitboard {
    type Item = Square;
    type IntoIter = Squares;

    fn into_iter(self) -> Squares {
        Squares(self)
    }
}

macro_rules! impl_bitop {
    ($Trait:ident, $method:ident, $AssignTrait:ident, $assign:ident, $op:tt) => {
        impl $Trait for Bitboard {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                Self(self.0 $op rhs.0)
            }
        }
        impl $AssignTrait for Bitboard {
            fn $assign(&mut self, rhs: Self) {
                self.0 = self.0 $op rhs.0;
            }
        }
    };
}

impl_bitop!(BitAnd, bitand, BitAndAssign, bitand_assign, &);
impl_bitop!(BitOr, bitor, BitOrAssign, bitor_assign, |);
impl_bitop!(BitXor, bitxor, BitXorAssign, bitxor_assign, ^);

impl Not for Bitboard {
    type Output = Self;
    fn not(self) -> Self {
        Self(!self.0)
    }
}

impl fmt::Debug for Bitboard {
    /// Prints the board with rank 8 on top, `1` for set squares.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Bitboard({:#018x})", self.0)?;
        for rank in (0..8u8).rev() {
            for file in 0..8u8 {
                let sq = Square::new_unchecked(rank * 8 + file);
                f.write_str(if self.contains(sq) { "1 " } else { ". " })?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_squares_sets_each_square() {
        let bb = Bitboard::from_squares(&[Square::A1, Square::C2, Square::D3]);
        assert_eq!(bb.count(), 3);
        assert!(bb.contains(Square::A1) && bb.contains(Square::C2) && bb.contains(Square::D3));
        assert_eq!(Bitboard::from_squares(&[]), Bitboard::EMPTY);
    }

    fn sq(s: &str) -> Square {
        Square::parse(s).unwrap()
    }

    #[test]
    fn shifts_do_not_wrap() {
        assert_eq!(Bitboard::FILE_H.east(), Bitboard::EMPTY);
        assert_eq!(Bitboard::FILE_A.west(), Bitboard::EMPTY);
        assert_eq!(Bitboard::RANK_8.north(), Bitboard::EMPTY);
        assert_eq!(Bitboard::RANK_1.south(), Bitboard::EMPTY);
        assert_eq!(
            Bitboard::from_square(sq("e4")).north(),
            Bitboard::from_square(sq("e5"))
        );
        assert_eq!(
            Bitboard::from_square(sq("e4")).east(),
            Bitboard::from_square(sq("f4"))
        );
    }

    #[test]
    fn iterates_squares_in_order() {
        let bb = Bitboard::from_square(sq("h8")) | Bitboard::from_square(sq("a1"));
        let squares: Vec<_> = bb.into_iter().collect();
        assert_eq!(squares, vec![sq("a1"), sq("h8")]);
        assert_eq!(bb.count(), 2);
    }

    #[test]
    fn set_and_clear() {
        let mut bb = Bitboard::EMPTY;
        bb.set(sq("d4"));
        assert!(bb.contains(sq("d4")));
        bb.clear(sq("d4"));
        assert!(bb.is_empty());
    }

    #[test]
    fn diagonal_shifts() {
        let b2 = Bitboard(1 << 9);
        assert_eq!(b2.north_west(), Bitboard(1 << 16)); // a3
        assert_eq!(b2.north_east(), Bitboard(1 << 18)); // c3
        assert_eq!(b2.south_west(), Bitboard(1 << 0)); // a1
        assert_eq!(b2.south_east(), Bitboard(1 << 2)); // c1
        assert!(Bitboard::FILE_A.north_west().is_empty());
        assert!(Bitboard::FILE_H.north_east().is_empty());
    }
}

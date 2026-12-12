//! Zobrist hashing: a compile-time table of random keys and from-scratch
//! hashing of a position. [`crate::game::Game`] keeps its key up to date
//! incrementally using the same table.

use crate::board::Board;
use crate::game::State;
use crate::types::{Color, Piece, Square};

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
        Self {
            pieces,
            castling,
            ep_file,
            side,
        }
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

    /// Computes the key of a position from scratch.
    pub fn hash(&self, board: &Board, state: &State) -> u64 {
        let mut key = 0;
        for i in 0..64u8 {
            let sq = Square::new_unchecked(i);
            if let Some(p) = board.piece_at(sq) {
                key ^= self.piece(p, sq);
            }
        }
        key ^= self.castling(state.castling);
        if let Some(ep) = state.ep_square {
            key ^= self.ep_file(ep.file());
        }
        if state.side_to_move == Color::Black {
            key ^= self.side;
        }
        key
    }
}

pub(crate) const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

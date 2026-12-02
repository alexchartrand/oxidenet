//! Board -> neural-network input planes.

use crate::board::Board;
use crate::types::{Color, PieceKind};

/// 6 white piece planes followed by 6 black piece planes (P, N, B, R, Q, K).
pub const NUM_PLANES: usize = 12;
pub const PLANE_SIZE: usize = 64;
pub const ENCODED_LEN: usize = NUM_PLANES * PLANE_SIZE;

/// Writes `board` into `out` as `[plane][rank][file]` (rank 1 = row 0), 0/1 values.
///
/// `out` must be exactly `ENCODED_LEN` long. It is fully overwritten.
pub fn encode_into(board: &Board, out: &mut [u8]) {
    assert_eq!(out.len(), ENCODED_LEN);
    out.fill(0);
    for color in Color::ALL {
        for kind in PieceKind::ALL {
            let plane = color.index() * 6 + kind.index();
            let base = plane * PLANE_SIZE;
            // Square index = rank * 8 + file, which matches the row-major plane layout.
            for sq in board.pieces(color, kind) {
                out[base + sq.index() as usize] = 1;
            }
        }
    }
}

pub fn encode(board: &Board) -> Vec<u8> {
    let mut out = vec![0; ENCODED_LEN];
    encode_into(board, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_planes() {
        let planes = encode(&Board::startpos());
        assert_eq!(planes.iter().map(|&v| v as u32).sum::<u32>(), 32);
        // White pawns (plane 0) fill rank 2 (row 1).
        assert!(planes[8..16].iter().all(|&v| v == 1));
        // Black king (plane 11) is on e8 (row 7, file 4).
        assert_eq!(planes[11 * 64 + 7 * 8 + 4], 1);
    }
}

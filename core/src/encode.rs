//! Position -> neural-network input planes.
//!
//! Everything is encoded from the point of view of the side to move: when
//! black is to move the board is mirrored vertically (rank 1 <-> rank 8) and
//! the colors are swapped, so "our" pieces always start on ranks 1-2 and
//! move up the board. The policy indices in [`crate::dataset::policy_index`]
//! use the same mirroring.

use crate::game::{Game, castling};
use crate::types::{Color, PieceKind, Square};

/// Planes 0-5: our P, N, B, R, Q, K. Planes 6-11: their P, N, B, R, Q, K.
pub const PIECE_PLANES: usize = 12;
/// All ones if we may still castle kingside.
pub const OUR_KINGSIDE_PLANE: usize = 12;
/// All ones if we may still castle queenside.
pub const OUR_QUEENSIDE_PLANE: usize = 13;
/// All ones if the opponent may still castle kingside.
pub const THEIR_KINGSIDE_PLANE: usize = 14;
/// All ones if the opponent may still castle queenside.
pub const THEIR_QUEENSIDE_PLANE: usize = 15;
/// A single 1 on the en passant target square (set after every double push).
pub const EP_PLANE: usize = 16;
/// All ones if the current position already occurred earlier in the game.
pub const REPETITION_PLANE: usize = 17;

pub const NUM_PLANES: usize = 18;
pub const PLANE_SIZE: usize = 64;
pub const ENCODED_LEN: usize = NUM_PLANES * PLANE_SIZE;

/// `sq` as seen by `side`: unchanged for white, rank-mirrored for black.
pub const fn relative_square(sq: Square, side: Color) -> usize {
    match side {
        Color::White => sq.index() as usize,
        Color::Black => (sq.index() ^ 56) as usize,
    }
}

/// Writes the current position of `game` into `out` as `[plane][rank][file]`
/// (relative rank 1 = row 0), 0/1 values. See the `*_PLANE` constants for the layout.
///
/// `out` must be exactly `ENCODED_LEN` long. It is fully overwritten.
pub fn encode_into(game: &Game, out: &mut [u8]) {
    assert_eq!(out.len(), ENCODED_LEN);
    out.fill(0);
    let us = game.side_to_move();
    let board = game.board();

    for (offset, color) in [(0, us), (6, us.opposite())] {
        for kind in PieceKind::ALL {
            let base = (offset + kind.index()) * PLANE_SIZE;
            for sq in board.pieces(color, kind) {
                out[base + relative_square(sq, us)] = 1;
            }
        }
    }

    let rights = game.castling_rights();
    let (our_k, our_q, their_k, their_q) = match us {
        Color::White => (
            castling::WHITE_KINGSIDE,
            castling::WHITE_QUEENSIDE,
            castling::BLACK_KINGSIDE,
            castling::BLACK_QUEENSIDE,
        ),
        Color::Black => (
            castling::BLACK_KINGSIDE,
            castling::BLACK_QUEENSIDE,
            castling::WHITE_KINGSIDE,
            castling::WHITE_QUEENSIDE,
        ),
    };
    let mut fill = |plane: usize, on: bool| {
        if on {
            out[plane * PLANE_SIZE..(plane + 1) * PLANE_SIZE].fill(1);
        }
    };
    fill(OUR_KINGSIDE_PLANE, rights & our_k != 0);
    fill(OUR_QUEENSIDE_PLANE, rights & our_q != 0);
    fill(THEIR_KINGSIDE_PLANE, rights & their_k != 0);
    fill(THEIR_QUEENSIDE_PLANE, rights & their_q != 0);
    fill(REPETITION_PLANE, game.repetition_count() > 0);

    if let Some(ep) = game.ep_square() {
        out[EP_PLANE * PLANE_SIZE + relative_square(ep, us)] = 1;
    }
}

pub fn encode(game: &Game) -> Vec<u8> {
    let mut out = vec![0; ENCODED_LEN];
    encode_into(game, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(planes: &[u8], p: usize) -> &[u8] {
        &planes[p * PLANE_SIZE..(p + 1) * PLANE_SIZE]
    }

    #[test]
    fn startpos_planes() {
        let planes = encode(&Game::new());
        assert_eq!(
            planes[..PIECE_PLANES * PLANE_SIZE]
                .iter()
                .map(|&v| v as u32)
                .sum::<u32>(),
            32
        );
        // Our pawns (plane 0) fill rank 2 (row 1).
        assert!(planes[8..16].iter().all(|&v| v == 1));
        // Their king (plane 11) is on e8 (row 7, file 4).
        assert_eq!(planes[11 * 64 + 7 * 8 + 4], 1);
        for p in OUR_KINGSIDE_PLANE..=THEIR_QUEENSIDE_PLANE {
            assert!(plane(&planes, p).iter().all(|&v| v == 1));
        }
        assert!(plane(&planes, EP_PLANE).iter().all(|&v| v == 0));
        assert!(plane(&planes, REPETITION_PLANE).iter().all(|&v| v == 0));
    }

    #[test]
    fn black_to_move_is_mirrored() {
        // Black to move after 1. e4 must look like white to move in the color-flipped
        // position (ranks mirrored, colors swapped): a black pawn on e5, ep square e6.
        let mut game = Game::new();
        game.play_uci("e2e4").unwrap();
        let flipped =
            Game::from_fen("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 1").unwrap();
        assert_eq!(encode(&game), encode(&flipped));
        // Their e-pawn sits on relative e5 (row 4), the ep square on relative e6 (row 5).
        assert_eq!(encode(&game)[6 * 64 + 4 * 8 + 4], 1);
        assert_eq!(plane(&encode(&game), EP_PLANE)[5 * 8 + 4], 1);
    }

    #[test]
    fn castling_planes_follow_the_mover() {
        // White may only castle kingside, black only queenside; black to move.
        let game = Game::from_fen("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1").unwrap();
        let planes = encode(&game);
        assert!(plane(&planes, OUR_KINGSIDE_PLANE).iter().all(|&v| v == 0));
        assert!(plane(&planes, OUR_QUEENSIDE_PLANE).iter().all(|&v| v == 1));
        assert!(plane(&planes, THEIR_KINGSIDE_PLANE).iter().all(|&v| v == 1));
        assert!(
            plane(&planes, THEIR_QUEENSIDE_PLANE)
                .iter()
                .all(|&v| v == 0)
        );
    }

    #[test]
    fn repetition_plane() {
        let mut game = Game::new();
        for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            assert!(
                plane(&encode(&game), REPETITION_PLANE)
                    .iter()
                    .all(|&v| v == 0)
            );
            game.play_uci(uci).unwrap();
        }
        assert!(
            plane(&encode(&game), REPETITION_PLANE)
                .iter()
                .all(|&v| v == 1)
        );
    }
}

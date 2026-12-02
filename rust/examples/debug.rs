//! Scratch playground for poking at the core.
//!
//!     cargo run --example debug                      # starting position
//!     cargo run --example debug -- "<fen>"           # any FEN
//!
//! Edit `main` freely; this file isn't part of the library or the Python build.

use _core::bitboard::Bitboard;
use _core::game::{Game, STARTING_FEN};
use _core::types::{Color, PieceKind, Square};

fn main() {
    let fen = std::env::args().nth(1).unwrap_or_else(|| STARTING_FEN.to_string());
    let game = Game::from_fen(&fen).unwrap_or_else(|e| panic!("{e}"));
    let mut board = game.board().clone();

    println!("FEN: {fen}\n");
    println!("{board}");

    for color in [Color::White, Color::Black] {
        for kind in PieceKind::ALL {
            show(&format!("{color:?} {kind:?}"), board.pieces(color, kind));
        }
    }
    show("White", board.by_color(Color::White));
    show("Black", board.by_color(Color::Black));
    show("Occupied", board.occupied());

    // --- scratch area ---

    let del_piece = board.remove(Square::parse("e2").unwrap());
    show("White", board.by_color(Color::White));
}

fn show(label: &str, bb: Bitboard) {
    println!("{label} ({} squares)\n{bb:?}", bb.count());
}

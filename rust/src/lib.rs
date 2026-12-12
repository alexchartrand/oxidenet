//! Bitboard chess core, exposed to Python as `oxidenet._core`.

pub mod bitboard;
pub mod board;
pub mod dataset;
pub mod encode;
pub mod endgame;
pub mod game;
pub mod gamefile;
mod magic;
pub mod move_generator;
pub mod pgn;
mod python;
pub mod tablebase;
pub mod types;
pub mod zobrist;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register(m)
}

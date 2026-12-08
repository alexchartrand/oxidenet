//! Bitboard chess core, exposed to Python as `oxidenet._core`.

pub mod bitboard;
pub mod board;
pub mod dataset;
pub mod endgame;
pub mod encode;
pub mod game;
pub mod gamefile;
pub mod types;
pub mod zobrist;
mod magic;
pub mod move_generator;
pub mod pgn;
pub mod tablebase;
mod python;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register(m)
}

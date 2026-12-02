//! PyO3 bindings. Python-facing API lives here; the core modules stay pure Rust.

use numpy::ndarray::{Array3, Array4};
use numpy::{IntoPyArray, PyArray3, PyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::board::{Board, STARTING_FEN};
use crate::encode::{ENCODED_LEN, NUM_PLANES, encode, encode_into};
use crate::types::{Color, Piece, Square};

#[pyclass(name = "Board", module = "chess._core")]
pub struct PyBoard {
    inner: Board,
}

fn square_arg(square: u8) -> PyResult<Square> {
    Square::new(square).ok_or_else(|| PyValueError::new_err(format!("square out of range: {square}")))
}

#[pymethods]
impl PyBoard {
    #[new]
    #[pyo3(signature = (fen = None))]
    fn new(fen: Option<&str>) -> PyResult<Self> {
        let inner = match fen {
            Some(fen) => Board::from_fen(fen).map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => Board::startpos(),
        };
        Ok(Self { inner })
    }

    fn fen(&self) -> String {
        self.inner.to_fen()
    }

    /// True if white is to move.
    #[getter]
    fn turn(&self) -> bool {
        self.inner.side_to_move() == Color::White
    }

    /// Bitboard of one piece type, given as a FEN letter (`"P"` = white pawns, `"k"` = black king).
    fn bitboard(&self, piece: char) -> PyResult<u64> {
        let p = Piece::from_fen_char(piece)
            .ok_or_else(|| PyValueError::new_err(format!("unknown piece: {piece:?}")))?;
        Ok(self.inner.pieces(p.color, p.kind).0)
    }

    fn occupied(&self) -> u64 {
        self.inner.occupied().0
    }

    /// FEN letter of the piece on `square` (0 = a1 .. 63 = h8), or None.
    fn piece_at(&self, square: u8) -> PyResult<Option<char>> {
        Ok(self.inner.piece_at(square_arg(square)?).map(Piece::to_fen_char))
    }

    /// `(12, 8, 8)` uint8 array indexed `[plane, rank, file]`.
    fn encode<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<u8>> {
        Array3::from_shape_vec((NUM_PLANES, 8, 8), encode(&self.inner))
            .expect("encode returns NUM_PLANES * 64 values")
            .into_pyarray(py)
    }

    fn copy(&self) -> Self {
        Self { inner: self.inner.clone() }
    }

    fn __copy__(&self) -> Self {
        self.copy()
    }

    fn __eq__(&self, other: PyRef<'_, Self>) -> bool {
        self.inner == other.inner
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!("Board({:?})", self.inner.to_fen())
    }
}

/// Encodes many boards into one `(N, 12, 8, 8)` uint8 array.
#[pyfunction]
fn encode_batch<'py>(py: Python<'py>, boards: Vec<PyRef<'py, PyBoard>>) -> Bound<'py, PyArray4<u8>> {
    let mut data = vec![0u8; boards.len() * ENCODED_LEN];
    for (board, out) in boards.iter().zip(data.chunks_exact_mut(ENCODED_LEN)) {
        encode_into(&board.inner, out);
    }
    Array4::from_shape_vec((boards.len(), NUM_PLANES, 8, 8), data)
        .expect("buffer sized to N * NUM_PLANES * 64")
        .into_pyarray(py)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBoard>()?;
    m.add_function(wrap_pyfunction!(encode_batch, m)?)?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("STARTING_FEN", STARTING_FEN)?;
    Ok(())
}

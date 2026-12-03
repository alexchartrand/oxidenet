//! PyO3 bindings. Python-facing API lives here; the core modules stay pure Rust.

use numpy::ndarray::{Array3, Array4};
use numpy::{IntoPyArray, PyArray3, PyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::encode::{ENCODED_LEN, NUM_PLANES, encode, encode_into};
use crate::game::{Game, STARTING_FEN};
use crate::types::{Color, Piece, Square};

#[pyclass(name = "Game", module = "oxidenet._core")]
pub struct PyGame {
    inner: Game,
}

fn square_arg(square: u8) -> PyResult<Square> {
    Square::new(square).ok_or_else(|| PyValueError::new_err(format!("square out of range: {square}")))
}

#[pymethods]
impl PyGame {
    #[new]
    #[pyo3(signature = (fen = None))]
    fn new(fen: Option<&str>) -> PyResult<Self> {
        let inner = match fen {
            Some(fen) => Game::from_fen(fen).map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => Game::new(),
        };
        Ok(Self { inner })
    }

    fn fen(&self) -> String {
        self.inner.to_fen()
    }

    // --- position state ---

    /// True if white is to move.
    #[getter]
    fn turn(&self) -> bool {
        self.inner.side_to_move() == Color::White
    }

    /// 4-bit mask: 1 = K, 2 = Q, 4 = k, 8 = q.
    #[getter]
    fn castling_rights(&self) -> u8 {
        self.inner.castling_rights()
    }

    /// En passant target square (0 = a1 .. 63 = h8), or None.
    #[getter]
    fn ep_square(&self) -> Option<u8> {
        self.inner.ep_square().map(Square::index)
    }

    #[getter]
    fn halfmove_clock(&self) -> u16 {
        self.inner.halfmove_clock()
    }

    #[getter]
    fn fullmove_number(&self) -> u16 {
        self.inner.fullmove_number()
    }

    /// Zobrist key of the current position.
    #[getter]
    fn key(&self) -> u64 {
        self.inner.key()
    }

    /// Number of moves played since the game was created.
    #[getter]
    fn ply(&self) -> usize {
        self.inner.ply()
    }

    // --- moves ---

    /// Plays a legal move in UCI notation (e.g. `"e2e4"`, `"e7e8q"`, castling as `"e1g1"`).
    /// Raises ValueError if the move is malformed or illegal.
    fn make_move(&mut self, uci: &str) -> PyResult<()> {
        self.inner.play_uci(uci).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Legal moves for the side to move in UCI notation.
    fn legal_moves(&self) -> Vec<String> {
        self.inner.legal_moves().iter().map(|m| m.to_string()).collect()
    }

    /// Takes back the last move and returns it in UCI notation, or None at the start.
    fn unmake_move(&mut self) -> Option<String> {
        self.inner.unmake_move().map(|m| m.to_string())
    }

    /// Moves played so far in UCI notation, oldest first.
    fn moves(&self) -> Vec<String> {
        self.inner.moves().map(|m| m.to_string()).collect()
    }

    // --- game end ---

    /// True if the side to move is in check.
    fn is_check(&self) -> bool {
        self.inner.in_check()
    }

    fn is_checkmate(&self) -> bool {
        self.inner.is_checkmate()
    }

    fn is_stalemate(&self) -> bool {
        self.inner.is_stalemate()
    }

    /// Neither side has enough material to ever checkmate.
    fn is_insufficient_material(&self) -> bool {
        self.inner.is_insufficient_material()
    }

    // --- draws ---

    fn repetition_count(&self) -> usize {
        self.inner.repetition_count()
    }

    fn is_threefold_repetition(&self) -> bool {
        self.inner.is_threefold_repetition()
    }

    fn is_fifty_move_draw(&self) -> bool {
        self.inner.is_fifty_move_draw()
    }

    // --- board queries ---

    /// Bitboard of one piece type, given as a FEN letter (`"P"` = white pawns, `"k"` = black king).
    fn bitboard(&self, piece: char) -> PyResult<u64> {
        let p = Piece::from_fen_char(piece)
            .ok_or_else(|| PyValueError::new_err(format!("unknown piece: {piece:?}")))?;
        Ok(self.inner.board().pieces(p.color, p.kind).0)
    }

    fn occupied(&self) -> u64 {
        self.inner.board().occupied().0
    }

    /// FEN letter of the piece on `square` (0 = a1 .. 63 = h8), or None.
    fn piece_at(&self, square: u8) -> PyResult<Option<char>> {
        Ok(self.inner.board().piece_at(square_arg(square)?).map(Piece::to_fen_char))
    }

    /// `(12, 8, 8)` uint8 array indexed `[plane, rank, file]`.
    fn encode<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<u8>> {
        Array3::from_shape_vec((NUM_PLANES, 8, 8), encode(self.inner.board()))
            .expect("encode returns NUM_PLANES * 64 values")
            .into_pyarray(py)
    }

    // --- dunder ---

    /// Copies the game, including its move history.
    fn copy(&self) -> Self {
        Self { inner: self.inner.clone() }
    }

    fn __copy__(&self) -> Self {
        self.copy()
    }

    /// Equal if both are at the same position, regardless of move history.
    fn __eq__(&self, other: PyRef<'_, Self>) -> bool {
        self.inner.same_position(&other.inner)
    }

    fn __str__(&self) -> String {
        self.inner.board().to_string()
    }

    fn __repr__(&self) -> String {
        format!("Game({:?})", self.inner.to_fen())
    }
}

/// Encodes the current positions of many games into one `(N, 12, 8, 8)` uint8 array.
#[pyfunction]
fn encode_batch<'py>(py: Python<'py>, games: Vec<PyRef<'py, PyGame>>) -> Bound<'py, PyArray4<u8>> {
    let mut data = vec![0u8; games.len() * ENCODED_LEN];
    for (game, out) in games.iter().zip(data.chunks_exact_mut(ENCODED_LEN)) {
        encode_into(game.inner.board(), out);
    }
    Array4::from_shape_vec((games.len(), NUM_PLANES, 8, 8), data)
        .expect("buffer sized to N * NUM_PLANES * 64")
        .into_pyarray(py)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGame>()?;
    m.add_function(wrap_pyfunction!(encode_batch, m)?)?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("STARTING_FEN", STARTING_FEN)?;
    Ok(())
}

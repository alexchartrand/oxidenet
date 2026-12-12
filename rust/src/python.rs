//! PyO3 bindings. Python-facing API lives here; the core modules stay pure Rust.

use numpy::ndarray::{Array1, Array2, Array3, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1};
use pyo3::exceptions::{PyIOError, PyIndexError, PyValueError};
use pyo3::prelude::*;

use crate::dataset::{
    Filter, Labels, POLICY_SIZE, PositionSet, Split, legal_mask_into, policy_index,
};
use crate::encode::{ENCODED_LEN, NUM_PLANES, encode, encode_into};
use crate::game::{Game, STARTING_FEN};
use crate::gamefile::GameFile;
use crate::tablebase::{Dtm, MAX_PIECES, Material, Tablebase};
use crate::types::{Color, Piece, Square};

#[pyclass(name = "Game", module = "oxidenet._core")]
pub struct PyGame {
    inner: Game,
}

fn square_arg(square: u8) -> PyResult<Square> {
    Square::new(square)
        .ok_or_else(|| PyValueError::new_err(format!("square out of range: {square}")))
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
        self.inner
            .play_uci(uci)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Legal moves for the side to move in UCI notation.
    fn legal_moves(&self) -> Vec<String> {
        self.inner
            .legal_moves()
            .iter()
            .map(|m| m.to_string())
            .collect()
    }

    /// Policy-head index (`0..POLICY_SIZE`) of each legal move, in the same order
    /// as `legal_moves()`. Indices are relative to the side to move (mirrored for
    /// black), matching `encode()`. Use them to mask the network's policy output;
    /// the move for a chosen index is the `legal_moves()` entry at the same position.
    fn legal_move_indices(&self) -> Vec<u16> {
        let side = self.inner.side_to_move();
        self.inner
            .legal_moves()
            .iter()
            .map(|&m| policy_index(m, side) as u16)
            .collect()
    }

    /// `(POLICY_SIZE,)` bool array, True at the policy index of every legal move.
    /// Set the other logits to -inf before the softmax.
    fn legal_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        let mut mask = vec![false; POLICY_SIZE];
        legal_mask_into(&self.inner, &mut mask);
        Array1::from_vec(mask).into_pyarray(py)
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
        Ok(self
            .inner
            .board()
            .piece_at(square_arg(square)?)
            .map(Piece::to_fen_char))
    }

    /// `(NUM_PLANES, 8, 8)` uint8 array indexed `[plane, rank, file]`, from the
    /// side to move's point of view (mirrored and colors swapped for black).
    fn encode<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<u8>> {
        Array3::from_shape_vec((NUM_PLANES, 8, 8), encode(&self.inner))
            .expect("encode returns NUM_PLANES * 64 values")
            .into_pyarray(py)
    }

    // --- dunder ---

    /// Copies the game, including its move history.
    fn copy(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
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

/// Encodes the current positions of many games into one `(N, NUM_PLANES, 8, 8)` uint8 array.
#[pyfunction]
fn encode_batch<'py>(py: Python<'py>, games: Vec<PyRef<'py, PyGame>>) -> Bound<'py, PyArray4<u8>> {
    let mut data = vec![0u8; games.len() * ENCODED_LEN];
    for (game, out) in games.iter().zip(data.chunks_exact_mut(ENCODED_LEN)) {
        encode_into(&game.inner, out);
    }
    Array4::from_shape_vec((games.len(), NUM_PLANES, 8, 8), data)
        .expect("buffer sized to N * NUM_PLANES * 64")
        .into_pyarray(py)
}

/// Every position of the kept games in an `.oxg` file, numbered `0..len()`.
#[pyclass(name = "PositionSet", module = "oxidenet._core", frozen)]
pub struct PyPositionSet {
    inner: PositionSet,
}

type Batch<'py> = (
    Bound<'py, PyArray4<u8>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray1<u16>>,
    Bound<'py, PyArray1<u16>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<u16>>,
);

#[pymethods]
impl PyPositionSet {
    #[new]
    #[pyo3(signature = (path, *, min_elo = 0, require_result = true, split = None, val_fraction = 0.0))]
    fn new(
        py: Python<'_>,
        path: std::path::PathBuf,
        min_elo: u16,
        require_result: bool,
        split: Option<&str>,
        val_fraction: f64,
    ) -> PyResult<Self> {
        let split = match split {
            None => Split::All,
            Some("train") => Split::Train,
            Some("val") => Split::Validation,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "split must be 'train', 'val' or None, not {other:?}"
                )));
            }
        };
        if !(0.0..=1.0).contains(&val_fraction) {
            return Err(PyValueError::new_err(format!(
                "val_fraction must be in [0, 1], not {val_fraction}"
            )));
        }
        let filter = Filter {
            min_elo,
            require_result,
            split,
            val_fraction,
        };
        let inner = py
            .detach(|| GameFile::open(&path).and_then(|f| PositionSet::new(f, filter)))
            .map_err(|e| PyIOError::new_err(format!("{}: {e}", path.display())))?;
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len() as usize
    }

    #[getter]
    fn num_games(&self) -> usize {
        self.inner.num_games()
    }

    /// The games at `positions`, each replayed from its start up to the position (so repetitions see
    /// the game's history), with the move played there (UCI).
    fn games(&self, positions: Vec<u64>) -> PyResult<Vec<(PyGame, String)>> {
        let len = self.inner.len();
        positions
            .iter()
            .map(|&pos| {
                if pos >= len {
                    return Err(PyIndexError::new_err(format!(
                        "position {pos} out of range ({len} positions)"
                    )));
                }
                let (game, mv) = self
                    .inner
                    .game_at(pos)
                    .map_err(|e| PyIOError::new_err(e.to_string()))?;
                Ok((PyGame { inner: game }, mv.to_string()))
            })
            .collect()
    }

    /// Builds the samples at `positions` (any order, repeats allowed), in parallel.
    ///
    /// Returns `(planes, legal, turn, policy, value, mover_elo, opponent_elo, rule50)`:
    /// `(N, NUM_PLANES, 8, 8)` uint8, `(N, POLICY_SIZE)` bool legal-move mask,
    /// `(N,)` uint8 (1 = white to move), `(N,)` int64
    /// policy index of the move played, `(N,)` int8 result for the side to move
    /// (1 win, 0 draw, -1 loss), `(N,)` uint16 Elos (0 = unrated), and `(N,)` uint8
    /// half-moves since the last capture or pawn move (capped at 255).
    fn get_batch<'py>(
        &self,
        py: Python<'py>,
        positions: PyReadonlyArray1<'py, u64>,
    ) -> PyResult<Batch<'py>> {
        let positions = positions.as_slice()?.to_vec();
        let len = self.inner.len();
        if let Some(&bad) = positions.iter().find(|&&p| p >= len) {
            return Err(PyIndexError::new_err(format!(
                "position {bad} out of range ({len} positions)"
            )));
        }
        let n = positions.len();
        let mut planes = vec![0u8; n * ENCODED_LEN];
        let mut legal = vec![false; n * POLICY_SIZE];
        let mut labels = vec![Labels::default(); n];
        py.detach(|| {
            self.inner
                .sample_batch(&positions, &mut planes, &mut legal, &mut labels)
        })
        .map_err(|e| PyIOError::new_err(e.to_string()))?;

        let planes = Array4::from_shape_vec((n, NUM_PLANES, 8, 8), planes)
            .expect("sized to N * ENCODED_LEN");
        let legal =
            Array2::from_shape_vec((n, POLICY_SIZE), legal).expect("sized to N * POLICY_SIZE");
        Ok((
            planes.into_pyarray(py),
            legal.into_pyarray(py),
            Array1::from_iter(labels.iter().map(|l| l.turn)).into_pyarray(py),
            Array1::from_iter(labels.iter().map(|l| i64::from(l.policy))).into_pyarray(py),
            Array1::from_iter(labels.iter().map(|l| l.value)).into_pyarray(py),
            Array1::from_iter(labels.iter().map(|l| l.mover_elo)).into_pyarray(py),
            Array1::from_iter(labels.iter().map(|l| l.opponent_elo)).into_pyarray(py),
            Array1::from_iter(labels.iter().map(|l| l.rule50)).into_pyarray(py),
            Array1::from_iter(labels.iter().map(|l| l.mate_plies)).into_pyarray(py),
        ))
    }
}

/// DTM tablebases for pawnless endgames up to 4 pieces.
#[pyclass(name = "Tablebase", module = "oxidenet._core")]
pub struct PyTablebase {
    inner: Tablebase,
}

fn game_from_fen(fen: &str) -> PyResult<Game> {
    Game::from_fen(fen).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn probe_err(fen: &str, e: crate::tablebase::ProbeError) -> PyErr {
    PyValueError::new_err(format!("{fen}: {e}"))
}

#[pymethods]
impl PyTablebase {
    #[new]
    #[pyo3(signature = (path = None))]
    fn new(py: Python<'_>, path: Option<std::path::PathBuf>) -> PyResult<Self> {
        let inner = match path {
            Some(path) => py
                .detach(|| Tablebase::load_dir(&path))
                .map_err(|e| PyIOError::new_err(format!("{}: {e}", path.display())))?,
            None => Tablebase::new(),
        };
        Ok(Self { inner })
    }

    /// Builds the table for an endgame such as "KQvKR" (either orientation),
    /// and the smaller ones it reaches by captures, if not loaded yet.
    fn build(&mut self, py: Python<'_>, endgame: &str) -> PyResult<()> {
        let m = Material::parse(endgame).ok_or_else(|| {
            PyValueError::new_err(format!("not a pawnless endgame like KQvKR: {endgame:?}"))
        })?;
        if m.piece_count() > MAX_PIECES {
            return Err(PyValueError::new_err(format!(
                "{endgame}: more than {MAX_PIECES} pieces"
            )));
        }
        let inner = &mut self.inner;
        py.detach(|| inner.build(m));
        Ok(())
    }

    /// Endgames with a table, smallest first.
    #[getter]
    fn endgames(&self) -> Vec<String> {
        self.inner
            .materials()
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// Plies to mate for the side to move: positive (odd) if it mates, zero or
    /// negative (even) if it is mated, None for a draw.
    fn probe_dtm(&self, fen: &str) -> PyResult<Option<i32>> {
        let game = game_from_fen(fen)?;
        Ok(
            match self
                .inner
                .try_probe_game(&game)
                .map_err(|e| probe_err(fen, e))?
            {
                Dtm::Win(p) => Some(i32::from(p)),
                Dtm::Loss(p) => Some(-i32::from(p)),
                Dtm::Draw => None,
            },
        )
    }

    /// Legal moves (UCI) that keep the best result: the fastest mates, the
    /// slowest losses, or the drawing moves. Empty if there is no legal move.
    fn best_moves(&self, fen: &str) -> PyResult<Vec<String>> {
        let game = game_from_fen(fen)?;
        let moves = self
            .inner
            .try_best_moves(&game)
            .map_err(|e| probe_err(fen, e))?;
        Ok(moves.iter().map(ToString::to_string).collect())
    }

    fn __repr__(&self) -> String {
        format!("Tablebase({})", self.endgames().join(", "))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGame>()?;
    m.add_class::<PyPositionSet>()?;
    m.add_class::<PyTablebase>()?;
    m.add_function(wrap_pyfunction!(encode_batch, m)?)?;
    m.add("POLICY_SIZE", POLICY_SIZE)?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("STARTING_FEN", STARTING_FEN)?;
    Ok(())
}

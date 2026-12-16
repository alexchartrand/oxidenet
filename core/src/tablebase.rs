//! Depth-to-mate (DTM) tablebases for pawnless endgames with up to 4 pieces.
//!
//! See docs/loopnet.md, "Endgames: learning to mate".
//!
//! # Layout
//!
//! An endgame is a [`Material`] signature such as `KQvKR`. Tables are stored
//! with the stronger side as white; a position where black is stronger is
//! probed with colors swapped. Each table holds one byte per position and per
//! side to move, indexed by
//!
//! ```text
//! tri(white king) · 64^(n-1) + black king · 64^(n-2) + other pieces (base 64)
//! ```
//!
//! where the white king is folded into the a1–d1–d4 triangle (10 squares)
//! with one of the 8 board symmetries (pawnless, so all of them apply). Other
//! pieces come in the order white Q, R, B, N then black Q, R, B, N. Slots
//! that don't hold a legal position are marked invalid; identical pieces
//! (e.g. the two rooks of KRRvK) and kings on the long diagonal store some
//! positions twice, which is wasteful but harmless.
//!
//! # Values
//!
//! `0` is a draw, `255` an invalid slot, and `d + 1` a mate in `d` plies:
//! the side to move wins if `d` is odd and is mated if `d` is even. The
//! 50-move rule is ignored and castling rights are assumed absent.
//!
//! # Algorithm
//!
//! Forward iteration to a fixpoint with the legal-move generator. Pass 0
//! marks checkmates. Pass `p` (odd) marks a win in `p` plies for every
//! unresolved position with a move to a loss in `p - 1`; pass `p` (even)
//! marks a loss in `p` for every unresolved position whose moves all lead to
//! wins in at most `p - 1`. Captures leave the table and read the smaller
//! endgame's table, which is built first; captures into insufficient material
//! are draws. What is left unresolved at the end is a draw.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::board::Board;
use crate::game::{Game, Move, State};
use crate::move_generator::{MOVE_GEN, MoveList};
use crate::types::{Color, Piece, PieceKind, Square};

/// Most pieces (kings included) in a table.
pub const MAX_PIECES: usize = 4;

/// Table byte for a draw (also "not resolved yet" while building).
const DRAW: u8 = 0;
/// Table byte for a slot that is not a legal position.
const INVALID: u8 = 255;

/// Non-king piece kinds, in slot order.
const KINDS: [PieceKind; 4] = [
    PieceKind::Queen,
    PieceKind::Rook,
    PieceKind::Bishop,
    PieceKind::Knight,
];

/// Material values used only to decide which side is the stronger one.
const KIND_VALUES: [u32; 4] = [9, 5, 3, 3];

// ---------------------------------------------------------------------------
// Symmetry
// ---------------------------------------------------------------------------

/// The 10 squares of the a1–d1–d4 triangle, in index order.
const TRIANGLE: [u8; 10] = [0, 1, 2, 3, 9, 10, 11, 18, 19, 27];

/// `TRIANGLE_INDEX[sq]`: position of `sq` in [`TRIANGLE`], or 255.
const TRIANGLE_INDEX: [u8; 64] = {
    let mut t = [255u8; 64];
    let mut i = 0;
    while i < TRIANGLE.len() {
        t[TRIANGLE[i] as usize] = i as u8;
        i += 1;
    }
    t
};

/// Applies symmetry `t` to `sq`: bit 0 mirrors files, bit 1 mirrors ranks,
/// bit 2 then swaps file and rank (reflection in the a1–h8 diagonal).
pub(crate) const fn transform(t: u8, sq: u8) -> u8 {
    let mut file = sq & 7;
    let mut rank = sq >> 3;
    if t & 1 != 0 {
        file = 7 - file;
    }
    if t & 2 != 0 {
        rank = 7 - rank;
    }
    if t & 4 != 0 {
        std::mem::swap(&mut file, &mut rank);
    }
    rank * 8 + file
}

/// `SYMMETRY[t][sq]` = `transform(t, sq)`.
const SYMMETRY: [[u8; 64]; 8] = {
    let mut s = [[0u8; 64]; 8];
    let mut t = 0;
    while t < 8 {
        let mut sq = 0;
        while sq < 64 {
            s[t][sq] = transform(t as u8, sq as u8);
            sq += 1;
        }
        t += 1;
    }
    s
};

/// `TO_TRIANGLE[sq]`: a symmetry that maps `sq` into the triangle (the
/// identity for squares already in it).
const TO_TRIANGLE: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut sq = 0;
    while sq < 64 {
        let mut file = (sq & 7) as u8;
        let mut rank = (sq >> 3) as u8;
        let mut x = 0u8;
        if file > 3 {
            x |= 1;
            file = 7 - file;
        }
        if rank > 3 {
            x |= 2;
            rank = 7 - rank;
        }
        if rank > file {
            x |= 4;
        }
        t[sq] = x;
        sq += 1;
    }
    t
};

// ---------------------------------------------------------------------------
// Material
// ---------------------------------------------------------------------------

/// Non-king material of both sides, e.g. `KQvKR`. Pawnless.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Material {
    /// `counts[color][i]` for the kinds in [`KINDS`] order (Q, R, B, N).
    counts: [[u8; 4]; 2],
}

fn kind_slot(kind: PieceKind) -> Option<usize> {
    KINDS.iter().position(|&k| k == kind)
}

impl Material {
    /// Parses a name such as `"KQvKR"` or `"KBNvK"` (either side may be the
    /// stronger one). Returns `None` for anything else, including pawns.
    pub fn parse(name: &str) -> Option<Self> {
        let (white, black) = name.split_once('v')?;
        let mut counts = [[0u8; 4]; 2];
        for (color, side) in [white, black].into_iter().enumerate() {
            let rest = side.strip_prefix('K')?;
            for c in rest.chars() {
                let kind = Piece::from_fen_char(c.to_ascii_lowercase())?.kind;
                counts[color][kind_slot(kind)?] += 1;
            }
        }
        Some(Self { counts })
    }

    /// Material on `board`, or `None` if it has pawns.
    pub fn from_board(board: &Board) -> Option<Self> {
        let mut counts = [[0u8; 4]; 2];
        for color in Color::ALL {
            if !board.pieces(color, PieceKind::Pawn).is_empty() {
                return None;
            }
            for (i, kind) in KINDS.into_iter().enumerate() {
                counts[color.index()][i] = board.pieces(color, kind).count() as u8;
            }
        }
        Some(Self { counts })
    }

    /// Number of pieces, kings included.
    pub fn piece_count(&self) -> usize {
        2 + self
            .counts
            .iter()
            .flatten()
            .map(|&c| c as usize)
            .sum::<usize>()
    }

    /// The same material with colors swapped.
    pub fn flipped(&self) -> Self {
        Self {
            counts: [self.counts[1], self.counts[0]],
        }
    }

    /// Key used to order the two sides: material value, then counts.
    fn strength(&self, color: Color) -> (u32, [u8; 4]) {
        let c = self.counts[color.index()];
        let value = c.iter().zip(KIND_VALUES).map(|(&n, v)| n as u32 * v).sum();
        (value, c)
    }

    /// Whether white is at least as strong as black (how tables are stored).
    pub fn is_canonical(&self) -> bool {
        self.strength(Color::White) >= self.strength(Color::Black)
    }

    /// The orientation tables are stored in: stronger side as white.
    pub fn canonical(&self) -> Self {
        if self.is_canonical() {
            *self
        } else {
            self.flipped()
        }
    }

    /// No rook or queen and at most one minor piece: nobody can ever mate.
    pub fn is_insufficient(&self) -> bool {
        let [w, b] = self.counts;
        w[0] + w[1] + b[0] + b[1] == 0 && w[2] + w[3] + b[2] + b[3] <= 1
    }

    /// Every endgame with a table, up to `max_pieces` pieces (kings
    /// included): canonical orientation, sufficient material, smallest first.
    pub fn all(max_pieces: usize) -> Vec<Self> {
        fn extend(m: Material, from: usize, left: usize, out: &mut Vec<Material>) {
            if left == 0 {
                let m = m.canonical();
                if !m.is_insufficient() && !out.contains(&m) {
                    out.push(m);
                }
                return;
            }
            for slot in from..8 {
                let mut next = m;
                next.counts[slot / 4][slot % 4] += 1;
                extend(next, slot, left - 1, out);
            }
        }
        let mut out = Vec::new();
        for extra in 1..=max_pieces.min(MAX_PIECES).saturating_sub(2) {
            extend(
                Material {
                    counts: [[0; 4]; 2],
                },
                0,
                extra,
                &mut out,
            );
        }
        out
    }

    /// Endgames reachable by one capture, in canonical orientation, without
    /// duplicates.
    pub fn captures(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for color in 0..2 {
            for i in 0..4 {
                if self.counts[color][i] > 0 {
                    let mut child = *self;
                    child.counts[color][i] -= 1;
                    let child = child.canonical();
                    if !out.contains(&child) {
                        out.push(child);
                    }
                }
            }
        }
        out
    }

    /// Color and kind of each slot, in index order (kings first).
    fn slots(&self) -> ([(Color, PieceKind); MAX_PIECES], usize) {
        let mut slots = [(Color::White, PieceKind::King); MAX_PIECES];
        slots[1] = (Color::Black, PieceKind::King);
        let mut n = 2;
        for color in Color::ALL {
            for (i, kind) in KINDS.into_iter().enumerate() {
                for _ in 0..self.counts[color.index()][i] {
                    slots[n] = (color, kind);
                    n += 1;
                }
            }
        }
        (slots, n)
    }

    /// Number of slots per side to move.
    fn table_size(&self) -> usize {
        10 * 64usize.pow(self.piece_count() as u32 - 1)
    }
}

impl fmt::Display for Material {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (color, side) in self.counts.iter().enumerate() {
            if color == 1 {
                f.write_str("v")?;
            }
            f.write_str("K")?;
            for (i, &n) in side.iter().enumerate() {
                for _ in 0..n {
                    write!(f, "{}", KINDS[i].char().to_ascii_uppercase())?;
                }
            }
        }
        Ok(())
    }
}

impl fmt::Debug for Material {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

// ---------------------------------------------------------------------------
// Positions as piece lists
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PieceSq {
    color: Color,
    kind: PieceKind,
    sq: u8,
}

/// Slot order key: white king, black king, then white Q R B N, black Q R B N.
fn slot_key(p: &PieceSq) -> usize {
    match p.kind {
        PieceKind::King => p.color.index(),
        kind => 2 + 4 * p.color.index() + kind_slot(kind).expect("pawnless"),
    }
}

/// Where a position lives: table, side to move and slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Location {
    material: Material,
    stm: Color,
    index: usize,
}

/// Canonical location of a position given as a piece list (kings included).
fn locate(pieces: &[PieceSq], stm: Color) -> Location {
    let mut counts = [[0u8; 4]; 2];
    for p in pieces {
        if p.kind != PieceKind::King {
            counts[p.color.index()][kind_slot(p.kind).expect("pawnless")] += 1;
        }
    }
    let mut material = Material { counts };
    let mut stm = stm;
    let mut ps = [PieceSq {
        color: Color::White,
        kind: PieceKind::King,
        sq: 0,
    }; MAX_PIECES];
    let n = pieces.len();
    ps[..n].copy_from_slice(pieces);
    if !material.is_canonical() {
        material = material.flipped();
        stm = stm.opposite();
        for p in &mut ps[..n] {
            p.color = p.color.opposite();
            p.sq ^= 56;
        }
    }
    ps[..n].sort_unstable_by_key(slot_key);
    let sym = &SYMMETRY[TO_TRIANGLE[ps[0].sq as usize] as usize];
    let mut index = TRIANGLE_INDEX[sym[ps[0].sq as usize] as usize] as usize;
    for p in &ps[1..n] {
        index = index * 64 + sym[p.sq as usize] as usize;
    }
    Location {
        material,
        stm,
        index,
    }
}

/// Squares of each slot for `index` (white king already in the triangle).
fn decode(index: usize, n: usize) -> [u8; MAX_PIECES] {
    let mut sqs = [0u8; MAX_PIECES];
    let mut rest = index;
    for i in (1..n).rev() {
        sqs[i] = (rest % 64) as u8;
        rest /= 64;
    }
    sqs[0] = TRIANGLE[rest];
    sqs
}

fn pieces_of(board: &Board) -> Option<([PieceSq; MAX_PIECES], usize)> {
    let mut ps = [PieceSq {
        color: Color::White,
        kind: PieceKind::King,
        sq: 0,
    }; MAX_PIECES];
    let mut n = 0;
    for sq in board.occupied() {
        let piece = board.piece_at(sq).expect("occupied");
        if n == MAX_PIECES {
            return None;
        }
        ps[n] = PieceSq {
            color: piece.color,
            kind: piece.kind,
            sq: sq.index(),
        };
        n += 1;
    }
    Some((ps, n))
}

fn state_for(stm: Color) -> State {
    State {
        side_to_move: stm,
        castling: 0,
        ep_square: None,
        halfmove_clock: 0,
        fullmove_number: 1,
    }
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

/// Result of a probe, from the side to move's point of view, in plies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtm {
    /// The side to move mates in this many plies (odd).
    Win(u8),
    /// The side to move is mated in this many plies (even; 0 = checkmated).
    Loss(u8),
    Draw,
}

impl Dtm {
    /// Decodes a table byte (see the module docs); `None` for an invalid slot.
    pub fn from_byte(v: u8) -> Option<Self> {
        match v {
            DRAW => Some(Dtm::Draw),
            INVALID => None,
            v if (v - 1) % 2 == 1 => Some(Dtm::Win(v - 1)),
            v => Some(Dtm::Loss(v - 1)),
        }
    }

    /// Full moves until mate (1 = mate in one; 0 = already mated), if any.
    pub fn moves_to_mate(self) -> Option<u8> {
        match self {
            Dtm::Win(p) => Some(p.div_ceil(2)),
            Dtm::Loss(p) => Some(p / 2),
            Dtm::Draw => None,
        }
    }
}

/// One endgame, both sides to move.
pub struct Table {
    material: Material,
    /// `values[stm]`, one byte per slot.
    values: [Vec<u8>; 2],
}

impl Table {
    pub fn material(&self) -> Material {
        self.material
    }

    /// Raw bytes for `stm` (see the module docs for the encoding).
    pub fn values(&self, stm: Color) -> &[u8] {
        &self.values[stm.index()]
    }

    /// Number of slots per side to move (valid or not).
    pub fn slots(&self) -> usize {
        self.material.table_size()
    }

    /// The position in slot `index` with `stm` to move and its DTM, or `None`
    /// for an invalid slot. White is the stronger side and its king is in
    /// the a1–d1–d4 triangle; no castling rights, no en passant square.
    ///
    /// # Panics
    /// If `index >= self.slots()`.
    pub fn position(&self, stm: Color, index: usize) -> Option<(Game, Dtm)> {
        let dtm = Dtm::from_byte(self.values[stm.index()][index])?;
        let (slots, n) = self.material.slots();
        let sqs = decode(index, n);
        let mut board = Board::empty();
        for (&(color, kind), &sq) in slots[..n].iter().zip(&sqs) {
            board.put(
                Piece { color, kind },
                Square::new(sq).expect("decoded square"),
            );
        }
        Some((Game::from_parts(board, state_for(stm)), dtm))
    }

    /// Longest win, in plies, for the side to move `stm` (0 if none).
    pub fn longest_win(&self, stm: Color) -> u8 {
        self.values[stm.index()]
            .iter()
            .filter_map(|&v| match Dtm::from_byte(v) {
                Some(Dtm::Win(p)) => Some(p),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    fn max_dtm(&self) -> u8 {
        self.values
            .iter()
            .flatten()
            .filter(|&&v| v != INVALID && v != DRAW)
            .max()
            .map_or(0, |v| v - 1)
    }

    /// File name the table is saved under, e.g. `KQvKR.dtm`.
    pub fn file_name(&self) -> String {
        format!("{}.{FILE_EXTENSION}", self.material)
    }

    /// Writes the table (see [`FILE_MAGIC`] for the format).
    pub fn write_to(&self, mut w: impl Write) -> io::Result<()> {
        let mut name = [0u8; NAME_LEN];
        let s = self.material.to_string();
        name[..s.len()].copy_from_slice(s.as_bytes());
        w.write_all(FILE_MAGIC)?;
        w.write_all(&name)?;
        for v in &self.values {
            w.write_all(v)?;
        }
        w.flush()
    }

    /// Reads a table written by [`Table::write_to`].
    pub fn read_from(mut r: impl Read) -> io::Result<Self> {
        let bad = |msg: String| io::Error::new(io::ErrorKind::InvalidData, msg);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != FILE_MAGIC {
            return Err(bad("not a DTM table (bad magic)".into()));
        }
        let mut name = [0u8; NAME_LEN];
        r.read_exact(&mut name)?;
        let name = std::str::from_utf8(&name)
            .map_err(|_| bad("bad endgame name".into()))?
            .trim_end_matches('\0');
        let material =
            Material::parse(name).ok_or_else(|| bad(format!("bad endgame name {name:?}")))?;
        if material != material.canonical()
            || material.is_insufficient()
            || material.piece_count() > MAX_PIECES
        {
            return Err(bad(format!("unsupported endgame {name:?}")));
        }
        let size = material.table_size();
        let mut values = [vec![0u8; size], vec![0u8; size]];
        for v in &mut values {
            r.read_exact(v)?;
        }
        if r.read(&mut [0u8; 1])? != 0 {
            return Err(bad(format!("{name}: trailing data")));
        }
        Ok(Table { material, values })
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        // Write to a temporary file first so an interrupted run leaves no
        // truncated table behind.
        let tmp = path.with_extension("tmp");
        self.write_to(BufWriter::new(File::create(&tmp)?))?;
        fs::rename(&tmp, path)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        Self::read_from(BufReader::new(File::open(path)?))
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
    }
}

/// Extension of saved tables.
pub const FILE_EXTENSION: &str = "dtm";

/// A saved table is this 8-byte magic (format version in the last byte),
/// the endgame name in canonical orientation padded with zeros to
/// [`NAME_LEN`] bytes, then the white-to-move bytes and the black-to-move
/// bytes (`10 · 64^(n-1)` each).
pub const FILE_MAGIC: &[u8; 8] = b"OXDTM\0\0\x01";
const NAME_LEN: usize = 16;

/// Why a position can't be probed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeError {
    Pawns,
    TooManyPieces,
    /// The endgame's table isn't built or loaded.
    Missing(Material),
    /// The side not to move is in check.
    Illegal,
}

impl fmt::Display for ProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProbeError::Pawns => write!(f, "positions with pawns are not covered"),
            ProbeError::TooManyPieces => write!(f, "more than {MAX_PIECES} pieces"),
            ProbeError::Missing(m) => write!(f, "no {m} table loaded"),
            ProbeError::Illegal => write!(f, "illegal position: the side not to move is in check"),
        }
    }
}

impl std::error::Error for ProbeError {}

/// A set of DTM tables, built on demand.
#[derive(Default)]
pub struct Tablebase {
    tables: HashMap<Material, Table>,
}

impl Tablebase {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds the table for `material` (any orientation), after every
    /// endgame it can reach by captures. Does nothing for insufficient
    /// material or tables already built.
    ///
    /// # Panics
    /// If `material` has more than [`MAX_PIECES`] pieces.
    pub fn build(&mut self, material: Material) {
        let material = material.canonical();
        if material.is_insufficient() || self.tables.contains_key(&material) {
            return;
        }
        assert!(
            material.piece_count() <= MAX_PIECES,
            "{material}: more than {MAX_PIECES} pieces"
        );
        for child in material.captures() {
            self.build(child);
        }
        let table = Builder::new(self, material).run();
        self.tables.insert(material, table);
    }

    pub fn table(&self, material: Material) -> Option<&Table> {
        self.tables.get(&material.canonical())
    }

    /// Endgames with a table, smallest first.
    pub fn materials(&self) -> Vec<Material> {
        let mut out: Vec<Material> = self.tables.keys().copied().collect();
        out.sort_by_key(|m| (m.piece_count(), m.to_string()));
        out
    }

    /// Adds a loaded table, replacing any table for the same endgame.
    pub fn insert(&mut self, table: Table) {
        self.tables.insert(table.material, table);
    }

    /// Loads every `*.dtm` file in `dir`.
    pub fn load_dir(dir: &Path) -> io::Result<Self> {
        let mut tb = Self::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == FILE_EXTENSION) {
                tb.insert(Table::load(&path)?);
            }
        }
        Ok(tb)
    }

    /// DTM of the position, or `None` if it has pawns, too many pieces, its
    /// table isn't built, or it is illegal (side not to move in check).
    pub fn probe(&self, board: &Board, stm: Color) -> Option<Dtm> {
        self.try_probe(board, stm).ok()
    }

    /// Like [`Tablebase::probe`], with the reason when it fails.
    pub fn try_probe(&self, board: &Board, stm: Color) -> Result<Dtm, ProbeError> {
        let material = Material::from_board(board).ok_or(ProbeError::Pawns)?;
        if material.is_insufficient() {
            return Ok(Dtm::Draw);
        }
        if material.piece_count() > MAX_PIECES {
            return Err(ProbeError::TooManyPieces);
        }
        let (ps, n) = pieces_of(board).ok_or(ProbeError::TooManyPieces)?;
        let loc = locate(&ps[..n], stm);
        let byte = self.byte(loc).ok_or(ProbeError::Missing(loc.material))?;
        Dtm::from_byte(byte).ok_or(ProbeError::Illegal)
    }

    pub fn probe_game(&self, game: &Game) -> Option<Dtm> {
        self.probe(game.board(), game.side_to_move())
    }

    pub fn try_probe_game(&self, game: &Game) -> Result<Dtm, ProbeError> {
        self.try_probe(game.board(), game.side_to_move())
    }

    /// The legal moves that keep the best result: among wins the fastest
    /// mates, among losses the slowest, otherwise the drawing moves. Empty if
    /// the position can't be probed or has no legal move.
    pub fn best_moves(&self, game: &Game) -> Vec<Move> {
        self.try_best_moves(game).unwrap_or_default()
    }

    /// Like [`Tablebase::best_moves`], with the reason when the position
    /// (or one of its children) can't be probed.
    pub fn try_best_moves(&self, game: &Game) -> Result<Vec<Move>, ProbeError> {
        self.try_probe_game(game)?;
        let mut scored = Vec::new();
        let mut g = game.clone();
        for mv in game.legal_moves().iter().copied() {
            g.make_move(mv);
            let child = self.try_probe_game(&g);
            g.unmake_move();
            let child = child?;
            // Higher is better for the mover: win fast > draw > lose slowly.
            let score: i32 = match child {
                Dtm::Loss(p) => 1000 - p as i32,
                Dtm::Draw => 0,
                Dtm::Win(p) => -1000 + p as i32,
            };
            scored.push((mv, score));
        }
        let best = scored.iter().map(|&(_, s)| s).max();
        Ok(scored
            .into_iter()
            .filter(|&(_, s)| Some(s) == best)
            .map(|(mv, _)| mv)
            .collect())
    }

    fn byte(&self, loc: Location) -> Option<u8> {
        let table = self.tables.get(&loc.material)?;
        Some(table.values[loc.stm.index()][loc.index])
    }
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

const CHUNK: usize = 1 << 14;

struct Builder<'a> {
    tb: &'a Tablebase,
    material: Material,
    slots: [(Color, PieceKind); MAX_PIECES],
    n: usize,
}

/// What a position's moves lead to, as seen by one pass.
enum Step {
    Skip,
    Set(u8),
}

impl<'a> Builder<'a> {
    fn new(tb: &'a Tablebase, material: Material) -> Self {
        let (slots, n) = material.slots();
        Self {
            tb,
            material,
            slots,
            n,
        }
    }

    fn run(self) -> Table {
        let size = self.material.table_size();
        let mut values = [vec![DRAW; size], vec![DRAW; size]];
        for stm in Color::ALL {
            values[stm.index()]
                .par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    for (j, v) in chunk.iter_mut().enumerate() {
                        *v = self.initial(ci * CHUNK + j, stm);
                    }
                });
        }

        // A capture into a smaller table can still create a new value after a
        // quiet stretch here, so don't stop before those are used up.
        let max_external = self
            .material
            .captures()
            .iter()
            .filter_map(|m| self.tb.tables.get(m))
            .map(Table::max_dtm)
            .max()
            .unwrap_or(0) as usize;

        let mut quiet = 0;
        let mut ply = 1usize;
        loop {
            assert!(
                ply < INVALID as usize - 1,
                "{}: DTM does not fit in a byte",
                self.material
            );
            let mut changed = 0;
            for stm in Color::ALL {
                let [white, black] = &mut values;
                let (cur, other) = match stm {
                    Color::White => (white, &*black),
                    Color::Black => (black, &*white),
                };
                changed += cur
                    .par_chunks_mut(CHUNK)
                    .enumerate()
                    .map(|(ci, chunk)| {
                        let mut count = 0;
                        for (j, v) in chunk.iter_mut().enumerate() {
                            if *v != DRAW {
                                continue;
                            }
                            if let Step::Set(x) = self.step(ci * CHUNK + j, stm, ply, other) {
                                *v = x;
                                count += 1;
                            }
                        }
                        count
                    })
                    .sum::<usize>();
            }
            quiet = if changed == 0 { quiet + 1 } else { 0 };
            if quiet >= 2 && ply > max_external + 1 {
                break;
            }
            ply += 1;
        }
        Table {
            material: self.material,
            values,
        }
    }

    /// Board for slot `index`, or `None` if two pieces share a square.
    fn board(&self, index: usize) -> Option<([PieceSq; MAX_PIECES], Board)> {
        let sqs = decode(index, self.n);
        let mut ps = [PieceSq {
            color: Color::White,
            kind: PieceKind::King,
            sq: 0,
        }; MAX_PIECES];
        let mut board = Board::empty();
        for i in 0..self.n {
            let (color, kind) = self.slots[i];
            let sq = Square::new(sqs[i]).expect("decoded square");
            if board.piece_at(sq).is_some() {
                return None;
            }
            board.put(Piece { color, kind }, sq);
            ps[i] = PieceSq {
                color,
                kind,
                sq: sqs[i],
            };
        }
        Some((ps, board))
    }

    /// Pass 0: invalid slots and checkmates.
    fn initial(&self, index: usize, stm: Color) -> u8 {
        let Some((_, board)) = self.board(index) else {
            return INVALID;
        };
        let them = stm.opposite();
        if MOVE_GEN.is_attacked(&board, board.king_square(them), stm) {
            return INVALID; // also covers adjacent kings
        }
        let mut list = MoveList::new();
        MOVE_GEN.legal_moves(&board, &state_for(stm), &mut list);
        if list.is_empty() && MOVE_GEN.is_attacked(&board, board.king_square(stm), them) {
            1 // mated: DTM 0
        } else {
            DRAW
        }
    }

    /// Pass `ply` for an unresolved slot.
    fn step(&self, index: usize, stm: Color, ply: usize, other: &[u8]) -> Step {
        let Some((ps, board)) = self.board(index) else {
            return Step::Skip;
        };
        let mut list = MoveList::new();
        MOVE_GEN.legal_moves(&board, &state_for(stm), &mut list);
        if list.is_empty() {
            return Step::Skip; // stalemate
        }
        // Children's bytes: a loss in ply-1 is `ply`, a win in ≤ ply-1 is
        // an even byte ≤ `ply`.
        let target = ply as u8;
        let win_pass = ply % 2 == 1;
        for &mv in list.iter() {
            let v = self.child(&ps, stm, mv, other);
            if win_pass {
                if v == target {
                    return Step::Set(target + 1);
                }
            } else {
                let is_win = v != DRAW && v != INVALID && (v - 1) % 2 == 1;
                if !is_win || v > target {
                    return Step::Skip;
                }
            }
        }
        if win_pass {
            Step::Skip
        } else {
            Step::Set(target + 1)
        }
    }

    /// Byte of the position after `mv`.
    fn child(&self, ps: &[PieceSq; MAX_PIECES], stm: Color, mv: Move, other: &[u8]) -> u8 {
        let (from, to) = (mv.from().index(), mv.to().index());
        let mut child = [PieceSq {
            color: Color::White,
            kind: PieceKind::King,
            sq: 0,
        }; MAX_PIECES];
        let mut n = 0;
        for p in &ps[..self.n] {
            if p.sq == to {
                continue; // captured
            }
            child[n] = *p;
            if p.sq == from {
                child[n].sq = to;
            }
            n += 1;
        }
        let loc = locate(&child[..n], stm.opposite());
        if loc.material == self.material {
            debug_assert_ne!(loc.stm, stm);
            other[loc.index]
        } else if loc.material.is_insufficient() {
            DRAW
        } else {
            self.tb.byte(loc).expect("smaller table is built first")
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn mat(name: &str) -> Material {
        Material::parse(name).unwrap()
    }

    fn built(names: &[&str]) -> Tablebase {
        let mut tb = Tablebase::new();
        for name in names {
            tb.build(mat(name));
        }
        tb
    }

    fn probe(tb: &Tablebase, fen: &str) -> Option<Dtm> {
        tb.probe_game(&Game::from_fen(fen).unwrap())
    }

    /// Longest white-to-move mate, in moves.
    fn longest_mate(tb: &Tablebase, name: &str) -> u8 {
        tb.table(mat(name))
            .unwrap()
            .longest_win(Color::White)
            .div_ceil(2)
    }

    #[test]
    fn symmetry_tables() {
        for &sq in &TRIANGLE {
            assert_eq!(
                TO_TRIANGLE[sq as usize], 0,
                "triangle square {sq} must map to itself"
            );
        }
        for sq in 0..64u8 {
            let t = TO_TRIANGLE[sq as usize];
            assert_ne!(
                TRIANGLE_INDEX[transform(t, sq) as usize],
                255,
                "square {sq}"
            );
        }
        for t in 0..8 {
            let mut seen = [false; 64];
            for sq in 0..64 {
                seen[SYMMETRY[t][sq] as usize] = true;
            }
            assert!(seen.iter().all(|&s| s), "symmetry {t} is not a permutation");
        }
    }

    #[test]
    fn material_names() {
        for (name, canon) in [
            ("KQvKR", "KQvKR"),
            ("KRvKQ", "KQvKR"),
            ("KvKBN", "KBNvK"),
            ("KRRvK", "KRRvK"),
        ] {
            let m = mat(name);
            assert_eq!(m.to_string(), name);
            assert_eq!(m.canonical().to_string(), canon);
        }
        assert!(Material::parse("KPvK").is_none());
        assert!(Material::parse("QvK").is_none());
        assert!(mat("KBvK").is_insufficient());
        assert!(mat("KvKN").is_insufficient());
        assert!(!mat("KBNvK").is_insufficient());
        assert_eq!(mat("KQvKR").piece_count(), 4);
        let caps: Vec<String> = mat("KQvKR")
            .captures()
            .iter()
            .map(|m| m.to_string())
            .collect();
        assert_eq!(
            caps,
            ["KvKR", "KQvK"].map(|s| mat(s).canonical().to_string())
        );
    }

    #[test]
    fn decode_round_trips_through_locate() {
        let m = mat("KRvK");
        let (slots, n) = m.slots();
        for index in (0..m.table_size()).step_by(97) {
            let sqs = decode(index, n);
            let ps: Vec<PieceSq> = (0..n)
                .map(|i| PieceSq {
                    color: slots[i].0,
                    kind: slots[i].1,
                    sq: sqs[i],
                })
                .collect();
            let loc = locate(&ps, Color::Black);
            assert_eq!((loc.material, loc.stm, loc.index), (m, Color::Black, index));
        }
    }

    #[test]
    fn spot_positions() {
        let tb = built(&["KQvK", "KRvK"]);
        // Checkmate and stalemate in the corner.
        assert_eq!(
            probe(&tb, "k7/1Q6/1K6/8/8/8/8/8 b - - 0 1"),
            Some(Dtm::Loss(0))
        );
        assert_eq!(probe(&tb, "k7/8/1Q6/8/8/8/8/7K b - - 0 1"), Some(Dtm::Draw));
        // Mate in one: Qh8#.
        assert_eq!(
            probe(&tb, "k7/8/1K6/8/8/8/7Q/8 w - - 0 1"),
            Some(Dtm::Win(1))
        );
        // Black takes the hanging rook: insufficient material, a draw.
        assert_eq!(
            probe(&tb, "8/8/8/8/8/2k5/1R6/7K b - - 0 1"),
            Some(Dtm::Draw)
        );
        // Same position, white to move: the rook escapes and wins.
        assert!(matches!(
            probe(&tb, "8/8/8/8/8/2k5/1R6/7K w - - 0 1"),
            Some(Dtm::Win(_))
        ));
        // Colors swapped: black has the queen.
        assert_eq!(
            probe(&tb, "K7/1q6/1k6/8/8/8/8/8 w - - 0 1"),
            Some(Dtm::Loss(0))
        );
        // Insufficient material needs no table; pawns aren't covered.
        assert_eq!(
            probe(&tb, "8/8/8/4k3/8/8/2B5/4K3 w - - 0 1"),
            Some(Dtm::Draw)
        );
        assert_eq!(probe(&tb, "8/8/8/4k3/8/8/2P5/4K3 w - - 0 1"), None);
        // Illegal: side not to move in check.
        assert_eq!(probe(&tb, "k7/8/1K6/8/8/8/8/Q7 w - - 0 1"), None);
    }

    #[test]
    fn symmetric_positions_agree() {
        let tb = built(&["KRvK"]);
        let base = "8/8/8/3k4/8/8/1R6/6K1 w - - 0 1";
        let mirrored = "8/8/8/4k3/8/8/6R1/1K6 w - - 0 1"; // files mirrored
        let swapped = "6k1/1r6/8/8/3K4/8/8/8 b - - 0 1"; // ranks mirrored, colors swapped
        let a = probe(&tb, base).unwrap();
        assert!(matches!(a, Dtm::Win(_)));
        assert_eq!(probe(&tb, mirrored), Some(a));
        assert_eq!(probe(&tb, swapped), Some(a));
    }

    /// Every slot of the table must agree with its children's values.
    fn check_consistency(tb: &Tablebase, name: &str) {
        let table = tb.table(mat(name)).unwrap();
        let b = Builder::new(tb, table.material);
        for stm in Color::ALL {
            let other = &table.values[stm.opposite().index()];
            for (index, &v) in table.values[stm.index()].iter().enumerate() {
                let Some((ps, board)) = b.board(index) else {
                    assert_eq!(v, INVALID);
                    continue;
                };
                if v == INVALID {
                    assert!(MOVE_GEN.is_attacked(&board, board.king_square(stm.opposite()), stm));
                    continue;
                }
                let mut list = MoveList::new();
                MOVE_GEN.legal_moves(&board, &state_for(stm), &mut list);
                let children: Vec<Dtm> = list
                    .iter()
                    .map(|&mv| Dtm::from_byte(b.child(&ps, stm, mv, other)).unwrap())
                    .collect();
                let expected = if children.is_empty() {
                    if MOVE_GEN.is_attacked(&board, board.king_square(stm), stm.opposite()) {
                        Dtm::Loss(0)
                    } else {
                        Dtm::Draw
                    }
                } else if let Some(p) = children
                    .iter()
                    .filter_map(|c| match c {
                        Dtm::Loss(p) => Some(*p),
                        _ => None,
                    })
                    .min()
                {
                    Dtm::Win(p + 1)
                } else if children.iter().all(|c| matches!(c, Dtm::Win(_))) {
                    let p = children
                        .iter()
                        .map(|c| match c {
                            Dtm::Win(p) => *p,
                            _ => 0,
                        })
                        .max()
                        .unwrap();
                    Dtm::Loss(p + 1)
                } else {
                    Dtm::Draw
                };
                assert_eq!(
                    Dtm::from_byte(v),
                    Some(expected),
                    "{name} {stm:?} index {index}\n{board}"
                );
            }
        }
    }

    #[test]
    fn three_piece_tables_are_consistent() {
        let tb = built(&["KQvK", "KRvK"]);
        check_consistency(&tb, "KQvK");
        check_consistency(&tb, "KRvK");
    }

    #[test]
    fn longest_mates_three_pieces() {
        let tb = built(&["KQvK", "KRvK"]);
        assert_eq!(longest_mate(&tb, "KQvK"), 10);
        assert_eq!(longest_mate(&tb, "KRvK"), 16);
    }

    #[test]
    fn best_moves_mate_in_one() {
        let tb = built(&["KQvK"]);
        let game = Game::from_fen("k7/8/1K6/8/8/8/7Q/8 w - - 0 1").unwrap();
        let best: Vec<String> = tb.best_moves(&game).iter().map(|m| m.to_string()).collect();
        assert_eq!(best, ["h2h8"]);
    }

    #[test]
    fn all_endgames() {
        let three: Vec<String> = Material::all(3).iter().map(|m| m.to_string()).collect();
        assert_eq!(three, ["KQvK", "KRvK"]);
        let four = Material::all(4);
        // 2 three-piece, then 10 pairs on one side and 10 split between the
        // sides (two minors aren't "insufficient": helpmates exist).
        assert_eq!(four.len(), 2 + 10 + 10);
        assert!(
            four.iter()
                .all(|m| m.is_canonical() && !m.is_insufficient())
        );
        assert!(
            four.windows(2)
                .all(|w| w[0].piece_count() <= w[1].piece_count())
        );
        for name in ["KQvKR", "KRRvK", "KBNvK", "KNNvK", "KBvKN"] {
            assert!(four.contains(&mat(name).canonical()), "{name}");
        }
    }

    #[test]
    fn save_and_load() {
        let tb = built(&["KRvK"]);
        let table = tb.table(mat("KRvK")).unwrap();
        assert_eq!(table.file_name(), "KRvK.dtm");
        let mut bytes = Vec::new();
        table.write_to(&mut bytes).unwrap();
        assert_eq!(bytes.len(), 8 + NAME_LEN + 2 * mat("KRvK").table_size());
        let loaded = Table::read_from(&bytes[..]).unwrap();
        assert_eq!(loaded.material(), table.material());
        assert_eq!(loaded.values, table.values);

        assert!(
            Table::read_from(&bytes[..bytes.len() - 1]).is_err(),
            "truncated"
        );
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(Table::read_from(&extra[..]).is_err(), "trailing data");
        let mut magic = bytes.clone();
        magic[0] = b'X';
        assert!(Table::read_from(&magic[..]).is_err(), "bad magic");

        let dir = std::env::temp_dir().join(format!("oxidenet-dtm-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        table.save(&dir.join(table.file_name())).unwrap();
        let tb2 = Tablebase::load_dir(&dir).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(tb2.materials(), [mat("KRvK")]);
        let fen = "8/8/8/3k4/8/8/1R6/6K1 w - - 0 1";
        assert_eq!(probe(&tb2, fen), probe(&tb, fen));
    }

    #[test]
    fn probe_errors() {
        let tb = built(&["KQvK"]);
        let err = |fen: &str| {
            tb.try_probe_game(&Game::from_fen(fen).unwrap())
                .unwrap_err()
        };
        assert_eq!(err("8/8/8/4k3/8/8/2P5/4K3 w - - 0 1"), ProbeError::Pawns);
        assert_eq!(
            err("8/8/8/4k3/8/8/2R5/4K3 w - - 0 1"),
            ProbeError::Missing(mat("KRvK"))
        );
        assert_eq!(err("k7/8/1K6/8/8/8/8/Q7 w - - 0 1"), ProbeError::Illegal);
        assert_eq!(
            err("8/8/8/4k3/8/8/1QRB4/4K3 w - - 0 1"),
            ProbeError::TooManyPieces
        );
        let game = Game::from_fen("8/8/8/8/8/2k5/1Q6/r6K w - - 0 1").unwrap();
        assert_eq!(
            tb.try_best_moves(&game).unwrap_err(),
            ProbeError::Missing(mat("KQvKR"))
        );
    }

    // Four-piece tables take a while; run with
    // `cargo test --release -j 2 tablebase -- --ignored`.

    #[test]
    #[ignore]
    fn longest_mate_kbnk() {
        let tb = built(&["KBNvK"]);
        assert_eq!(longest_mate(&tb, "KBNvK"), 33);
    }

    #[test]
    #[ignore]
    fn longest_mate_kqkr() {
        let tb = built(&["KQvKR"]);
        assert_eq!(longest_mate(&tb, "KQvKR"), 35);
        // Black takes the undefended queen and wins with the rook (KRvK
        // probed with colors swapped).
        assert!(matches!(
            probe(&tb, "7K/8/8/8/8/2k5/1Q6/r7 b - - 0 1"),
            Some(Dtm::Win(_))
        ));
    }
}

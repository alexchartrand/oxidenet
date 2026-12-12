//! `.oxg`: OxideNET's compact game file for training data.
//!
//! Games are stored as their main-line moves in the core's 16-bit [`Move`]
//! encoding, and positions are rebuilt by replaying them with [`Game`]. This
//! keeps the files about 2 bytes per ply. All integers are little-endian.
//!
//! ```text
//! File header (16 bytes)
//!   0   [u8; 8]  magic "OXGAMES\0"
//!   8   u16      format version (1)
//!   10  u16      reserved, 0
//!   12  u32      reserved, 0
//!
//! Then records, back to back until end of file:
//!   0   u64      game_id    key into the metadata table (source, players, date...)
//!   8   u16      ply_count
//!   10  u16      white_elo  0 = unknown
//!   12  u16      black_elo  0 = unknown
//!   14  u8       result     0 = unknown, 1 = white wins, 2 = black wins, 3 = draw
//!   15  u8       flags      bit 0: a custom start position follows
//!   16  [if flags & 1] u8 fen_len, then fen_len bytes of ASCII FEN
//!   ..  ply_count × u16       moves, `Move::bits()`
//! ```
//!
//! The fixed 16-byte record header lets a reader skip a game without decoding
//! its moves, so it can filter by Elo or result cheaply. Anything else about a
//! game (players, event, date, source file) belongs in a separate metadata
//! table keyed by `game_id`, not in this file.
//!
//! Writers must only store legal moves (for example from
//! [`crate::pgn::parse_game`]): readers replay the bits without checking them.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::game::{Game, Move};
use crate::pgn::Outcome;

pub const MAGIC: [u8; 8] = *b"OXGAMES\0";
pub const VERSION: u16 = 1;
const FILE_HEADER_LEN: usize = 16;
const RECORD_HEADER_LEN: usize = 16;
const FLAG_CUSTOM_START: u8 = 1;

fn outcome_to_u8(o: Outcome) -> u8 {
    match o {
        Outcome::Unknown => 0,
        Outcome::WhiteWins => 1,
        Outcome::BlackWins => 2,
        Outcome::Draw => 3,
    }
}

fn outcome_from_u8(b: u8) -> io::Result<Outcome> {
    Ok(match b {
        0 => Outcome::Unknown,
        1 => Outcome::WhiteWins,
        2 => Outcome::BlackWins,
        3 => Outcome::Draw,
        _ => return Err(invalid("bad result byte")),
    })
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// One game, owned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameRecord {
    pub game_id: u64,
    pub white_elo: u16,
    pub black_elo: u16,
    pub outcome: Outcome,
    /// `None` for the standard starting position.
    pub start_fen: Option<String>,
    pub moves: Vec<Move>,
}

impl GameRecord {
    pub fn start(&self) -> Game {
        match &self.start_fen {
            Some(fen) => Game::from_fen(fen).expect("FEN validated when the record was read"),
            None => Game::new(),
        }
    }

    /// Replays the game, calling `f(position, move_played)` once per ply with
    /// the position *before* the move. This is the (input, target) pair for
    /// policy training. Pair it with [`GameRecord::outcome`] for value training.
    pub fn replay(&self, mut f: impl FnMut(&Game, Move)) {
        let mut game = self.start();
        for &mv in &self.moves {
            debug_assert!(
                game.legal_moves().contains(&mv),
                "illegal move {mv} in record"
            );
            f(&game, mv);
            game.make_move(mv);
        }
    }
}

/// The fixed 16-byte part of a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordHeader {
    pub game_id: u64,
    pub plies: usize,
    pub white_elo: u16,
    pub black_elo: u16,
    pub outcome: Outcome,
}

/// A record borrowed from a [`GameFile`]; moves are decoded lazily.
#[derive(Debug, Clone, Copy)]
pub struct RecordRef<'a> {
    pub header: RecordHeader,
    pub start_fen: Option<&'a str>,
    move_bytes: &'a [u8],
}

impl RecordRef<'_> {
    pub fn moves(&self) -> impl ExactSizeIterator<Item = Move> + '_ {
        self.move_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| Move::from_bits(u16::from_le_bytes(b)))
    }

    /// Move number `ply` (0-based). Panics if `ply >= header.plies`.
    pub fn move_at(&self, ply: usize) -> Move {
        Move::from_bits(u16::from_le_bytes([
            self.move_bytes[2 * ply],
            self.move_bytes[2 * ply + 1],
        ]))
    }

    pub fn start(&self) -> io::Result<Game> {
        match self.start_fen {
            Some(fen) => Game::from_fen(fen).map_err(|_| invalid("bad FEN")),
            None => Ok(Game::new()),
        }
    }

    /// The position after `ply` moves, and the move played from it.
    /// Panics if `ply >= header.plies`.
    pub fn position(&self, ply: usize) -> io::Result<(Game, Move)> {
        let mut game = self.start()?;
        for mv in self.moves().take(ply) {
            game.make_move(mv);
        }
        Ok((game, self.move_at(ply)))
    }
}

/// Streams records into an `.oxg` file.
pub struct GameWriter<W: Write> {
    out: W,
    count: u64,
}

impl GameWriter<BufWriter<File>> {
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::new(BufWriter::new(File::create(path)?))
    }
}

impl<W: Write> GameWriter<W> {
    pub fn new(mut out: W) -> io::Result<Self> {
        out.write_all(&MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&[0; 6])?;
        Ok(Self { out, count: 0 })
    }

    pub fn write(&mut self, rec: &GameRecord) -> io::Result<()> {
        let plies = u16::try_from(rec.moves.len()).map_err(|_| invalid("game too long"))?;
        let mut header = [0u8; RECORD_HEADER_LEN];
        header[0..8].copy_from_slice(&rec.game_id.to_le_bytes());
        header[8..10].copy_from_slice(&plies.to_le_bytes());
        header[10..12].copy_from_slice(&rec.white_elo.to_le_bytes());
        header[12..14].copy_from_slice(&rec.black_elo.to_le_bytes());
        header[14] = outcome_to_u8(rec.outcome);
        header[15] = if rec.start_fen.is_some() {
            FLAG_CUSTOM_START
        } else {
            0
        };
        self.out.write_all(&header)?;

        if let Some(fen) = &rec.start_fen {
            let len = u8::try_from(fen.len()).map_err(|_| invalid("FEN too long"))?;
            self.out.write_all(&[len])?;
            self.out.write_all(fen.as_bytes())?;
        }

        let mut buf = Vec::with_capacity(rec.moves.len() * 2);
        for mv in &rec.moves {
            buf.extend_from_slice(&mv.bits().to_le_bytes());
        }
        self.out.write_all(&buf)?;
        self.count += 1;
        Ok(())
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    /// Flushes and returns the inner writer.
    pub fn finish(mut self) -> io::Result<W> {
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Bytes of an `.oxg` file: memory-mapped when opened from disk, so the OS pages
/// it in on demand and shares it between every `GameFile` open on the same file.
enum Bytes {
    Owned(Vec<u8>),
    Mapped(memmap2::Mmap),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Owned(v) => v,
            Bytes::Mapped(m) => m,
        }
    }
}

/// An `.oxg` file with random access by game index.
pub struct GameFile {
    data: Bytes,
    offsets: Vec<usize>,
}

impl GameFile {
    /// Memory-maps `path`: the file must not be modified while it is open.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the mapping is read-only; .oxg files are written once and not
        // modified afterwards (truncating one while open would fault the reader).
        let map = unsafe { memmap2::Mmap::map(&file)? };
        // Training samples games in random order.
        #[cfg(unix)]
        let _ = map.advise(memmap2::Advice::Random);
        Self::index(Bytes::Mapped(map))
    }

    /// Validates the header and indexes every record, without decoding moves.
    pub fn from_bytes(data: Vec<u8>) -> io::Result<Self> {
        Self::index(Bytes::Owned(data))
    }

    fn index(data: Bytes) -> io::Result<Self> {
        if data.len() < FILE_HEADER_LEN || data[0..8] != MAGIC {
            return Err(invalid("not an .oxg file"));
        }
        let version = u16::from_le_bytes([data[8], data[9]]);
        if version != VERSION {
            return Err(invalid("unsupported .oxg version"));
        }

        let mut offsets = Vec::new();
        let mut pos = FILE_HEADER_LEN;
        while pos < data.len() {
            let header = data
                .get(pos..pos + RECORD_HEADER_LEN)
                .ok_or_else(|| invalid("truncated record header"))?;
            let plies = u16::from_le_bytes([header[8], header[9]]) as usize;
            let mut end = pos + RECORD_HEADER_LEN;
            if header[15] & FLAG_CUSTOM_START != 0 {
                let len = *data.get(end).ok_or_else(|| invalid("truncated FEN"))? as usize;
                end += 1 + len;
            }
            end += plies * 2;
            if end > data.len() {
                return Err(invalid("truncated record"));
            }
            offsets.push(pos);
            pos = end;
        }
        Ok(Self { data, offsets })
    }

    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Fixed header of game `i`, without touching its moves. Panics if `i >= len()`.
    pub fn header(&self, i: usize) -> io::Result<RecordHeader> {
        let h = &self.data[self.offsets[i]..self.offsets[i] + RECORD_HEADER_LEN];
        Ok(RecordHeader {
            game_id: u64::from_le_bytes(h[0..8].try_into().unwrap()),
            plies: u16::from_le_bytes([h[8], h[9]]) as usize,
            white_elo: u16::from_le_bytes([h[10], h[11]]),
            black_elo: u16::from_le_bytes([h[12], h[13]]),
            outcome: outcome_from_u8(h[14])?,
        })
    }

    /// Borrowed view of game `i`, without allocating. Panics if `i >= len()`.
    pub fn record(&self, i: usize) -> io::Result<RecordRef<'_>> {
        let pos = self.offsets[i];
        let header = self.header(i)?;
        let mut cur = pos + RECORD_HEADER_LEN;
        let start_fen = if self.data[pos + 15] & FLAG_CUSTOM_START != 0 {
            let len = self.data[cur] as usize;
            let fen = std::str::from_utf8(&self.data[cur + 1..cur + 1 + len])
                .map_err(|_| invalid("FEN is not UTF-8"))?;
            cur += 1 + len;
            Some(fen)
        } else {
            None
        };
        let move_bytes = &self.data[cur..cur + header.plies * 2];
        Ok(RecordRef {
            header,
            start_fen,
            move_bytes,
        })
    }

    /// Decodes game `i`. Panics if `i >= len()`.
    pub fn get(&self, i: usize) -> io::Result<GameRecord> {
        let r = self.record(i)?;
        let start_fen = match r.start_fen {
            Some(fen) => {
                Game::from_fen(fen).map_err(|_| invalid("bad FEN"))?;
                Some(fen.to_string())
            }
            None => None,
        };
        Ok(GameRecord {
            game_id: r.header.game_id,
            white_elo: r.header.white_elo,
            black_elo: r.header.black_elo,
            outcome: r.header.outcome,
            start_fen,
            moves: r.moves().collect(),
        })
    }

    pub fn iter(&self) -> impl Iterator<Item = io::Result<GameRecord>> + '_ {
        (0..self.len()).map(|i| self.get(i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pgn::parse_game;

    fn record(pgn: &str, game_id: u64) -> GameRecord {
        let g = parse_game(pgn).unwrap();
        GameRecord {
            game_id,
            white_elo: 2100,
            black_elo: 0,
            outcome: g.outcome,
            start_fen: g.start_fen,
            moves: g.moves,
        }
    }

    #[test]
    fn round_trip() {
        let games = [
            record("1. f3 e5 2. g4 Qh4# 0-1", 7),
            record(
                "[FEN \"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1\"]\n\n1. e4 Kd7 1/2-1/2",
                8,
            ),
            record("*", 9),
        ];
        let mut w = GameWriter::new(Vec::new()).unwrap();
        for g in &games {
            w.write(g).unwrap();
        }
        assert_eq!(w.count(), 3);
        let bytes = w.finish().unwrap();
        assert_eq!(bytes.len(), 16 + (16 + 8) + (16 + 1 + 31 + 4) + 16);

        let file = GameFile::from_bytes(bytes).unwrap();
        assert_eq!(file.len(), 3);
        for (i, g) in games.iter().enumerate() {
            assert_eq!(&file.get(i).unwrap(), g);
        }
    }

    #[test]
    fn replay_yields_position_before_each_move() {
        let rec = record("1. e4 e5 2. Nf3 *", 1);
        let mut seen = Vec::new();
        rec.replay(|pos, mv| seen.push((pos.ply(), mv.to_string())));
        assert_eq!(
            seen,
            [(0, "e2e4".into()), (1, "e7e5".into()), (2, "g1f3".into())]
        );
    }

    #[test]
    fn rejects_truncated_file() {
        let mut w = GameWriter::new(Vec::new()).unwrap();
        w.write(&record("1. e4 e5 *", 1)).unwrap();
        let mut bytes = w.finish().unwrap();
        bytes.pop();
        assert!(GameFile::from_bytes(bytes).is_err());
    }
}

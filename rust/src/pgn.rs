//! Minimal PGN reading: tags plus the main line, with SAN moves resolved
//! against the position into [`Move`]s.
//!
//! Comments (`{...}`, `;...`), variations (`(...)`), NAGs (`$n`), move
//! numbers and annotation glyphs (`!`, `?`) are skipped. Only one game per
//! call; splitting a multi-game PGN file is up to the caller.

use std::fmt;

use crate::game::{FenError, Game, Move};
use crate::types::{PieceKind, Square};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PgnError {
    BadFen(FenError),
    /// The SAN token at this ply (0-based) is malformed, illegal or ambiguous.
    BadMove {
        ply: usize,
        san: String,
    },
    UnclosedComment,
}

impl fmt::Display for PgnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PgnError::BadFen(e) => write!(f, "invalid FEN tag: {e}"),
            PgnError::BadMove { ply, san } => write!(f, "bad move {san:?} at ply {ply}"),
            PgnError::UnclosedComment => write!(f, "unclosed comment or variation"),
        }
    }
}

impl std::error::Error for PgnError {}

/// Game result from the `Result` tag (or the result token in the move text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    WhiteWins,
    BlackWins,
    Draw,
    Unknown,
}

impl Outcome {
    pub fn parse(s: &str) -> Self {
        match s {
            "1-0" => Outcome::WhiteWins,
            "0-1" => Outcome::BlackWins,
            "1/2-1/2" => Outcome::Draw,
            _ => Outcome::Unknown,
        }
    }
}

/// One parsed game: its tags, the starting position and the main-line moves.
#[derive(Debug, Clone)]
pub struct PgnGame {
    pub tags: Vec<(String, String)>,
    /// `Some` when the game has a `FEN` tag.
    pub start_fen: Option<String>,
    pub moves: Vec<Move>,
    pub outcome: Outcome,
}

impl PgnGame {
    pub fn tag(&self, key: &str) -> Option<&str> {
        self.tags
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// The starting position of the game.
    pub fn start(&self) -> Game {
        match &self.start_fen {
            // Already validated by `parse_game`.
            Some(fen) => Game::from_fen(fen).expect("FEN validated on parse"),
            None => Game::new(),
        }
    }
}

/// Parses one PGN game and resolves every main-line SAN move.
pub fn parse_game(text: &str) -> Result<PgnGame, PgnError> {
    let mut tags = Vec::new();
    let mut movetext = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if movetext.is_empty() && trimmed.starts_with('[') {
            if let Some(tag) = parse_tag(trimmed) {
                tags.push(tag);
            }
        } else {
            movetext.push_str(line);
            movetext.push('\n');
        }
    }

    let start_fen = tags
        .iter()
        .find(|(k, _)| k == "FEN")
        .map(|(_, v)| v.clone());
    let mut game = match &start_fen {
        Some(fen) => Game::from_fen(fen).map_err(PgnError::BadFen)?,
        None => Game::new(),
    };

    let mut outcome = tags
        .iter()
        .find(|(k, _)| k == "Result")
        .map_or(Outcome::Unknown, |(_, v)| Outcome::parse(v));
    let mut moves = Vec::new();
    for token in mainline_tokens(&movetext)? {
        match token {
            "1-0" | "0-1" | "1/2-1/2" | "*" => {
                if outcome == Outcome::Unknown {
                    outcome = Outcome::parse(token);
                }
                break;
            }
            san => {
                let mv = parse_san(&game, san).ok_or_else(|| PgnError::BadMove {
                    ply: moves.len(),
                    san: san.to_string(),
                })?;
                game.make_move(mv);
                moves.push(mv);
            }
        }
    }

    Ok(PgnGame {
        tags,
        start_fen,
        moves,
        outcome,
    })
}

/// `[Key "Value"]` -> `(Key, Value)`, unescaping `\"` and `\\`.
fn parse_tag(line: &str) -> Option<(String, String)> {
    let inner = line.strip_prefix('[')?.strip_suffix(']')?;
    let (key, rest) = inner.split_once(char::is_whitespace)?;
    let quoted = rest.trim().strip_prefix('"')?.strip_suffix('"')?;
    let mut value = String::with_capacity(quoted.len());
    let mut chars = quoted.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                value.push(next);
            }
        } else {
            value.push(c);
        }
    }
    Some((key.to_string(), value))
}

/// Splits move text into main-line SAN tokens and result tokens, dropping
/// comments, variations, NAGs and move numbers.
fn mainline_tokens(text: &str) -> Result<Vec<&str>, PgnError> {
    let mut tokens = Vec::new();
    let mut depth = 0usize; // variation nesting
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        match c {
            '{' => {
                let end = rest.find('}').ok_or(PgnError::UnclosedComment)?;
                rest = &rest[end + 1..];
            }
            ';' => {
                let end = rest.find('\n').unwrap_or(rest.len());
                rest = &rest[end..];
            }
            '(' => {
                depth += 1;
                rest = &rest[1..];
            }
            ')' => {
                depth = depth.saturating_sub(1);
                rest = &rest[1..];
            }
            c if c.is_whitespace() => rest = &rest[c.len_utf8()..],
            _ => {
                let end = rest
                    .find(|c: char| c.is_whitespace() || "{}();".contains(c))
                    .unwrap_or(rest.len());
                let word = &rest[..end];
                rest = &rest[end..];
                if depth == 0 {
                    push_word(word, &mut tokens);
                }
            }
        }
    }
    if depth != 0 {
        return Err(PgnError::UnclosedComment);
    }
    Ok(tokens)
}

/// Strips a leading move number (`12.`, `12...`, `12.e4`) and drops NAGs.
fn push_word<'a>(word: &'a str, tokens: &mut Vec<&'a str>) {
    if word.starts_with('$') {
        return;
    }
    if matches!(word, "1-0" | "0-1" | "1/2-1/2" | "*") {
        tokens.push(word);
        return;
    }
    let digits = word
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(word.len());
    let after_number = if digits > 0 {
        word[digits..].trim_start_matches('.')
    } else {
        word
    };
    if !after_number.is_empty() {
        tokens.push(after_number);
    }
}

/// Resolves a SAN move (`e4`, `Nbd7`, `exd8=Q+`, `O-O-O`) in `game`'s
/// position. Returns `None` if it is malformed, illegal or ambiguous.
pub fn parse_san(game: &Game, san: &str) -> Option<Move> {
    let san = san.trim_end_matches(['+', '#', '!', '?']);
    let legal = game.legal_moves();
    let us = game.side_to_move();

    if matches!(san, "O-O" | "0-0" | "O-O-O" | "0-0-0") {
        let kingside = san.len() == 3;
        let king = game.board().king_square(us);
        return legal.iter().copied().find(|m| {
            m.is_castle() && m.from() == king && (m.to().file() > king.file()) == kingside
        });
    }

    let bytes = san.as_bytes();
    let (kind, body) = match bytes.first()? {
        b'N' => (PieceKind::Knight, &san[1..]),
        b'B' => (PieceKind::Bishop, &san[1..]),
        b'R' => (PieceKind::Rook, &san[1..]),
        b'Q' => (PieceKind::Queen, &san[1..]),
        b'K' => (PieceKind::King, &san[1..]),
        b'a'..=b'h' => (PieceKind::Pawn, san),
        _ => return None,
    };

    // Promotion suffix: "=Q", or a bare trailing piece letter ("e8Q").
    let (body, promotion) = match body.char_indices().last()? {
        (i, c @ ('N' | 'B' | 'R' | 'Q')) if kind == PieceKind::Pawn => {
            let piece = match c {
                'N' => PieceKind::Knight,
                'B' => PieceKind::Bishop,
                'R' => PieceKind::Rook,
                _ => PieceKind::Queen,
            };
            (body[..i].trim_end_matches('='), Some(piece))
        }
        _ => (body, None),
    };

    let body: String = body.chars().filter(|&c| c != 'x' && c != '-').collect();
    if body.len() < 2 {
        return None;
    }
    let to = Square::parse(&body[body.len() - 2..])?;
    let mut from_file = None;
    let mut from_rank = None;
    for c in body[..body.len() - 2].bytes() {
        match c {
            b'a'..=b'h' => from_file = Some(c - b'a'),
            b'1'..=b'8' => from_rank = Some(c - b'1'),
            _ => return None,
        }
    }

    let board = game.board();
    let mut found = None;
    for &m in legal.iter() {
        if m.to() != to
            || m.promotion_piece() != promotion
            || board.piece_at(m.from()).map(|p| p.kind) != Some(kind)
            || from_file.is_some_and(|f| m.from().file() != f)
            || from_rank.is_some_and(|r| m.from().rank() != r)
        {
            continue;
        }
        if found.is_some() {
            return None; // ambiguous
        }
        found = Some(m);
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn san_basics() {
        let g = Game::new();
        assert_eq!(parse_san(&g, "e4").unwrap().to_string(), "e2e4");
        assert_eq!(parse_san(&g, "Nf3").unwrap().to_string(), "g1f3");
        assert!(parse_san(&g, "e5").is_none());
        assert!(parse_san(&g, "Ke2").is_none());
    }

    #[test]
    fn san_disambiguation_castling_promotion() {
        // Knights on b3 and f3 can both reach d2; white can castle both ways.
        let g = Game::from_fen("r3k2r/1P6/8/8/8/1N3N2/8/R3K2R w KQkq - 0 1").unwrap();
        assert!(parse_san(&g, "Nd2").is_none(), "ambiguous");
        assert_eq!(parse_san(&g, "Nbd2").unwrap().to_string(), "b3d2");
        assert_eq!(parse_san(&g, "Nfd2").unwrap().to_string(), "f3d2");
        assert_eq!(parse_san(&g, "O-O").unwrap().to_string(), "e1g1");
        assert_eq!(parse_san(&g, "O-O-O").unwrap().to_string(), "e1c1");
        assert_eq!(parse_san(&g, "bxa8=Q+").unwrap().to_string(), "b7a8q");
        assert_eq!(parse_san(&g, "b8N").unwrap().to_string(), "b7b8n");
    }

    #[test]
    fn full_game_with_noise() {
        let pgn = r#"[Event "Test"]
[White "A"]
[Black "B"]
[Result "0-1"]
[WhiteElo "2100"]

1. f3 {weak} e5 (1... e6 2. g4 Qh4#) 2. g4?? $4 Qh4# 0-1
"#;
        let game = parse_game(pgn).unwrap();
        assert_eq!(game.outcome, Outcome::BlackWins);
        assert_eq!(game.tag("WhiteElo"), Some("2100"));
        let uci: Vec<_> = game.moves.iter().map(|m| m.to_string()).collect();
        assert_eq!(uci, ["f2f3", "e7e5", "g2g4", "d8h4"]);
    }

    #[test]
    fn illegal_move_reports_ply() {
        let err = parse_game("1. e4 e5 2. Ke3 *").unwrap_err();
        assert_eq!(
            err,
            PgnError::BadMove {
                ply: 2,
                san: "Ke3".into()
            }
        );
    }
}

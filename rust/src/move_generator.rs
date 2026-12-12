use std::fmt;
use std::ops::Deref;
use std::sync::LazyLock;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::game::{Move, State, castling};
use crate::magic::SliderAttacks;
use crate::types::{Color, Piece, PieceKind, Square};

/// The one shared move generator. Slider tables are built on first use
/// (about 1 ms); afterwards every access is a plain read.
pub static MOVE_GEN: LazyLock<MoveGenerator> = LazyLock::new(MoveGenerator::new);

/// Attack lookups for every piece type. Immutable once built: use [`MOVE_GEN`].
pub struct MoveGenerator {
    rooks: SliderAttacks,
    bishops: SliderAttacks,
    /// `between[a][b]`: see [`MoveGenerator::between`].
    between: Box<[[Bitboard; 64]; 64]>,
    /// `line[a][b]`: see [`MoveGenerator::line`].
    line: Box<[[Bitboard; 64]; 64]>,
}

impl MoveGenerator {
    fn new() -> Self {
        let rooks = SliderAttacks::rook();
        let bishops = SliderAttacks::bishop();
        let mut between = Box::new([[Bitboard::EMPTY; 64]; 64]);
        let mut line = Box::new([[Bitboard::EMPTY; 64]; 64]);
        for a in 0..64u8 {
            let sa = Square::new_unchecked(a);
            let a_bb = Bitboard::from_square(sa);
            for b in 0..64u8 {
                let sb = Square::new_unchecked(b);
                let b_bb = Bitboard::from_square(sb);
                for sliders in [&rooks, &bishops] {
                    if sliders.attacks(sa, Bitboard::EMPTY).contains(sb) {
                        // Rays toward each other, each blocked by the other end.
                        between[a as usize][b as usize] =
                            sliders.attacks(sa, b_bb) & sliders.attacks(sb, a_bb);
                        line[a as usize][b as usize] = (sliders.attacks(sa, Bitboard::EMPTY)
                            & sliders.attacks(sb, Bitboard::EMPTY))
                            | a_bb
                            | b_bb;
                    }
                }
            }
        }
        Self {
            rooks,
            bishops,
            between,
            line,
        }
    }

    #[inline]
    pub fn king_attacks(&self, sq: Square) -> Bitboard {
        KING_ATTACKS[sq.index() as usize]
    }

    #[inline]
    pub fn knight_attacks(&self, sq: Square) -> Bitboard {
        KNIGHT_ATTACKS[sq.index() as usize]
    }

    /// Squares a pawn of `color` on `sq` attacks (diagonal captures only).
    /// Defined for every square, including the back ranks, so the reverse
    /// lookup `pawn_attacks(enemy, sq)` ("which enemy pawns hit sq?") works
    /// everywhere.
    #[inline]
    pub fn pawn_attacks(&self, color: Color, sq: Square) -> Bitboard {
        PAWN_ATTACKS[color.index()][sq.index() as usize]
    }

    /// Squares a rook on `sq` attacks, given all occupied squares (both colors).
    /// The first blocker on each ray is included; mask out own pieces for moves.
    #[inline]
    pub fn rook_attacks(&self, sq: Square, occupied: Bitboard) -> Bitboard {
        self.rooks.attacks(sq, occupied)
    }

    /// Squares a bishop on `sq` attacks; see [`Self::rook_attacks`].
    #[inline]
    pub fn bishop_attacks(&self, sq: Square, occupied: Bitboard) -> Bitboard {
        self.bishops.attacks(sq, occupied)
    }

    /// Squares a queen on `sq` attacks; see [`Self::rook_attacks`].
    #[inline]
    pub fn queen_attacks(&self, sq: Square, occupied: Bitboard) -> Bitboard {
        self.rook_attacks(sq, occupied) | self.bishop_attacks(sq, occupied)
    }

    /// Pieces of either color that attack `sq`, with sliders blocked by
    /// `occupied` rather than the board's own occupancy. Passing a modified
    /// occupancy answers "what if" questions, e.g. with the king removed so
    /// it can't hide behind itself when stepping back along a checking ray.
    ///
    /// Each lookup is done from `sq` outward: a knight on `sq` would hit
    /// exactly the knights that hit `sq`, and likewise for the other pieces.
    /// Pawns are the exception: a white pawn attacks `sq` iff a black pawn on
    /// `sq` would attack it.
    pub fn attackers_to(&self, board: &Board, sq: Square, occupied: Bitboard) -> Bitboard {
        let both = |kind| board.pieces(Color::White, kind) | board.pieces(Color::Black, kind);
        let queens = both(PieceKind::Queen);

        (self.pawn_attacks(Color::Black, sq) & board.pieces(Color::White, PieceKind::Pawn))
            | (self.pawn_attacks(Color::White, sq) & board.pieces(Color::Black, PieceKind::Pawn))
            | (self.knight_attacks(sq) & both(PieceKind::Knight))
            | (self.king_attacks(sq) & both(PieceKind::King))
            | (self.rook_attacks(sq, occupied) & (both(PieceKind::Rook) | queens))
            | (self.bishop_attacks(sq, occupied) & (both(PieceKind::Bishop) | queens))
    }

    /// Whether any piece of color `by` attacks `sq` on the current board.
    /// `sq` may be empty or hold a piece of either color.
    pub fn is_attacked(&self, board: &Board, sq: Square, by: Color) -> bool {
        !(self.attackers_to(board, sq, board.occupied()) & board.by_color(by)).is_empty()
    }
}

// Move generation.

/// Capacity of a [`MoveList`]. The most legal moves known in any position is
/// 218; pseudo-legal counts in reachable positions stay below 256 too.
pub const MAX_MOVES: usize = 256;

/// A fixed-capacity move list that lives on the stack. Derefs to `[Move]`.
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl MoveList {
    pub const fn new() -> Self {
        Self {
            moves: [Move::NULL; MAX_MOVES],
            len: 0,
        }
    }

    /// # Panics
    /// If the list already holds [`MAX_MOVES`] moves.
    #[inline]
    pub fn push(&mut self, mv: Move) {
        self.moves[self.len] = mv;
        self.len += 1;
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for MoveList {
    type Target = [Move];
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl fmt::Debug for MoveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.iter().map(|m| m.to_string()))
            .finish()
    }
}

/// Promotion pieces, most valuable first (better move ordering later).
const PROMOTIONS: [PieceKind; 4] = [
    PieceKind::Queen,
    PieceKind::Knight,
    PieceKind::Rook,
    PieceKind::Bishop,
];

/// Restrictions on where non-king pieces may move, derived from checks and
/// pins. Pseudo-legal generation uses [`Restrictions::NONE`].
#[derive(Clone, Copy)]
struct Restrictions {
    /// Destinations that resolve the current check: the checker's square and
    /// the squares between it and the king. Everything when not in check.
    check_mask: Bitboard,
    /// Own pieces pinned to the king.
    pinned: Bitboard,
    king: Square,
}

impl Restrictions {
    const NONE: Self = Self {
        check_mask: Bitboard::FULL,
        pinned: Bitboard::EMPTY,
        king: Square::A1,
    };
}

impl MoveGenerator {
    /// Squares strictly between `a` and `b` if they share a rank, file or
    /// diagonal; otherwise empty.
    #[inline]
    pub fn between(&self, a: Square, b: Square) -> Bitboard {
        self.between[a.index() as usize][b.index() as usize]
    }

    /// The whole rank, file or diagonal through `a` and `b` (edge to edge),
    /// or empty if they aren't aligned or are the same square.
    #[inline]
    pub fn line(&self, a: Square, b: Square) -> Bitboard {
        self.line[a.index() as usize][b.index() as usize]
    }

    /// Appends every legal move for the side to move to `list`.
    pub fn legal_moves(&self, board: &Board, state: &State, list: &mut MoveList) {
        let us = state.side_to_move;
        let them = us.opposite();
        let king = board.king_square(us);
        let own = board.by_color(us);
        let enemy = board.by_color(them);
        let occupied = board.occupied();

        // King: a destination is safe if nothing attacks it once the king has
        // left its square. Removing the king matters when stepping back along
        // a slider's checking ray, which the king itself would otherwise block.
        let without_king = occupied & !Bitboard::from_square(king);
        for to in self.king_attacks(king) & !own {
            if (self.attackers_to(board, to, without_king) & enemy).is_empty() {
                let flag = if enemy.contains(to) {
                    Move::CAPTURE
                } else {
                    Move::QUIET
                };
                list.push(Move::new(king, to, flag));
            }
        }

        let checkers = self.attackers_to(board, king, occupied) & enemy;
        let check_mask = match checkers.count() {
            0 => Bitboard::FULL,
            1 => {
                let checker = checkers.lsb().expect("one checker");
                checkers | self.between(king, checker)
            }
            // Double check: only the king can move.
            _ => return,
        };

        // Pinned pieces: for each enemy slider that would see the king if our
        // pieces weren't there, exactly one own piece in between is pinned.
        let rooks_queens =
            board.pieces(them, PieceKind::Rook) | board.pieces(them, PieceKind::Queen);
        let bishops_queens =
            board.pieces(them, PieceKind::Bishop) | board.pieces(them, PieceKind::Queen);
        let snipers = (self.rook_attacks(king, enemy) & rooks_queens)
            | (self.bishop_attacks(king, enemy) & bishops_queens);
        let mut pinned = Bitboard::EMPTY;
        for sniper in snipers {
            let blockers = self.between(king, sniper) & occupied;
            if blockers.count() == 1 {
                pinned |= blockers & own;
            }
        }

        let r = Restrictions {
            check_mask,
            pinned,
            king,
        };
        self.piece_moves(board, us, r, list);
        self.pawn_moves(board, state, r, list);
        self.legal_en_passant(board, state, king, list);
        if checkers.is_empty() {
            self.castling_moves(board, state, list);
        }
    }

    /// Appends every pseudo-legal move for the side to move to `list`.
    ///
    /// Pseudo-legal means the moves follow piece movement rules but may leave
    /// the mover's own king in check (moving a pinned piece, ignoring a check,
    /// king stepping into an attack). Castling is the exception: it is fully
    /// checked, including that the king does not start in, pass through or
    /// land on an attacked square. Mainly useful to cross-check
    /// [`Self::legal_moves`].
    pub fn pseudo_legal_moves(&self, board: &Board, state: &State, list: &mut MoveList) {
        let us = state.side_to_move;
        for from in board.pieces(us, PieceKind::King) {
            push_moves(
                list,
                from,
                self.king_attacks(from) & !board.by_color(us),
                board.by_color(us.opposite()),
            );
        }
        self.piece_moves(board, us, Restrictions::NONE, list);
        self.pawn_moves(board, state, Restrictions::NONE, list);
        if let Some(ep) = state.ep_square {
            // Our pawns that would attack `ep` are those an enemy pawn on
            // `ep` would attack.
            for from in self.pawn_attacks(us.opposite(), ep) & board.pieces(us, PieceKind::Pawn) {
                list.push(Move::new(from, ep, Move::EN_PASSANT));
            }
        }
        self.castling_moves(board, state, list);
    }

    /// Knight, bishop, rook and queen moves.
    fn piece_moves(&self, board: &Board, us: Color, r: Restrictions, list: &mut MoveList) {
        let occupied = board.occupied();
        let enemy = board.by_color(us.opposite());
        let targets = !board.by_color(us) & r.check_mask;

        // A pinned knight can never stay on its pin line.
        for from in board.pieces(us, PieceKind::Knight) & !r.pinned {
            push_moves(list, from, self.knight_attacks(from) & targets, enemy);
        }

        let diagonal = board.pieces(us, PieceKind::Bishop) | board.pieces(us, PieceKind::Queen);
        let straight = board.pieces(us, PieceKind::Rook) | board.pieces(us, PieceKind::Queen);
        for from in diagonal {
            let to = self.bishop_attacks(from, occupied) & targets;
            push_moves(list, from, self.pin_filter(r, from, to), enemy);
        }
        for from in straight {
            let to = self.rook_attacks(from, occupied) & targets;
            push_moves(list, from, self.pin_filter(r, from, to), enemy);
        }
    }

    /// Restricts a pinned piece's destinations to the line through its king.
    #[inline]
    fn pin_filter(&self, r: Restrictions, from: Square, targets: Bitboard) -> Bitboard {
        if r.pinned.contains(from) {
            targets & self.line(r.king, from)
        } else {
            targets
        }
    }

    /// Pushes, double pushes, captures and promotions (not en passant), all
    /// generated set-wise: shift the whole pawn bitboard, then recover each
    /// from-square by subtracting the shift from the to-square.
    fn pawn_moves(&self, board: &Board, state: &State, r: Restrictions, list: &mut MoveList) {
        let us = state.side_to_move;
        let pawns = board.pieces(us, PieceKind::Pawn);
        let empty = board.empty_squares();
        let enemy = board.by_color(us.opposite());

        // Square-index offset of each step for `us`, and the rank a single
        // push must land on for a double push to follow.
        let (forward, west, east, double_rank) = match us {
            Color::White => (8, 7, 9, Bitboard::rank(2)),
            Color::Black => (-8, -9, -7, Bitboard::rank(5)),
        };
        let (single, west_caps, east_caps) = match us {
            Color::White => (
                pawns.north() & empty,
                pawns.north_west(),
                pawns.north_east(),
            ),
            Color::Black => (
                pawns.south() & empty,
                pawns.south_west(),
                pawns.south_east(),
            ),
        };
        // Computed before masking: a double push can block a check even when
        // the single push can't.
        let double = match us {
            Color::White => (single & double_rank).north() & empty,
            Color::Black => (single & double_rank).south() & empty,
        };

        let mask = r.check_mask;
        self.push_pawn_moves(list, r, single & mask, forward, Move::QUIET);
        self.push_pawn_moves(list, r, double & mask, 2 * forward, Move::DOUBLE_PUSH);
        self.push_pawn_moves(list, r, west_caps & enemy & mask, west, Move::CAPTURE);
        self.push_pawn_moves(list, r, east_caps & enemy & mask, east, Move::CAPTURE);
    }

    /// Pushes a move for each pawn target, where the pawn came from `offset`
    /// squares behind, tagged with `flag` (quiet, double push or capture).
    /// Moves onto the last rank expand into four promotions.
    #[inline]
    fn push_pawn_moves(
        &self,
        list: &mut MoveList,
        r: Restrictions,
        targets: Bitboard,
        offset: i8,
        flag: u16,
    ) {
        const LAST_RANKS: Bitboard = Bitboard(Bitboard::RANK_1.0 | Bitboard::RANK_8.0);
        for to in targets {
            let from = Square::new_unchecked((to.index() as i8 - offset) as u8);
            if r.pinned.contains(from) && !self.line(r.king, from).contains(to) {
                continue;
            }
            if LAST_RANKS.contains(to) {
                for kind in PROMOTIONS {
                    list.push(Move::promotion(from, to, kind, flag == Move::CAPTURE));
                }
            } else {
                list.push(Move::new(from, to, flag));
            }
        }
    }

    /// En passant, checked exactly by replaying the capture on the occupancy.
    /// Pin and check masks don't cover it: the capture removes two pawns from
    /// one rank (a rook or queen on that rank may then see the king), and it
    /// can resolve a check by taking a pawn that isn't on the destination.
    fn legal_en_passant(&self, board: &Board, state: &State, king: Square, list: &mut MoveList) {
        let Some(ep) = state.ep_square else { return };
        let us = state.side_to_move;
        let them = us.opposite();
        let captured = match us {
            Color::White => Square::new_unchecked(ep.index() - 8),
            Color::Black => Square::new_unchecked(ep.index() + 8),
        };
        let captured_bb = Bitboard::from_square(captured);
        let enemy_after = board.by_color(them) & !captured_bb;

        for from in self.pawn_attacks(them, ep) & board.pieces(us, PieceKind::Pawn) {
            let occupied_after = (board.occupied() & !Bitboard::from_square(from) & !captured_bb)
                | Bitboard::from_square(ep);
            if (self.attackers_to(board, king, occupied_after) & enemy_after).is_empty() {
                list.push(Move::new(from, ep, Move::EN_PASSANT));
            }
        }
    }

    /// Castling, encoded as the king moving two files. Requires the right,
    /// king and rook on their home squares, empty squares between them, and
    /// no attack on the king's start, crossing or destination square, so
    /// these moves are fully legal.
    fn castling_moves(&self, board: &Board, state: &State, list: &mut MoveList) {
        let us = state.side_to_move;
        let them = us.opposite();
        let (rank, kingside, queenside) = match us {
            Color::White => (0, castling::WHITE_KINGSIDE, castling::WHITE_QUEENSIDE),
            Color::Black => (7, castling::BLACK_KINGSIDE, castling::BLACK_QUEENSIDE),
        };
        let rights = state.castling & (kingside | queenside);
        if rights == 0 {
            return;
        }

        let sq = |file: u8| Square::new_unchecked(rank * 8 + file);
        let king = sq(4);
        if board.piece_at(king)
            != Some(Piece {
                color: us,
                kind: PieceKind::King,
            })
            || self.is_attacked(board, king, them)
        {
            return;
        }
        let occupied = board.occupied();
        let rook = Some(Piece {
            color: us,
            kind: PieceKind::Rook,
        });

        if rights & kingside != 0
            && board.piece_at(sq(7)) == rook
            && (occupied & Bitboard::from_squares(&[sq(5), sq(6)])).is_empty()
            && !self.is_attacked(board, sq(5), them)
            && !self.is_attacked(board, sq(6), them)
        {
            list.push(Move::new(king, sq(6), Move::KING_CASTLE));
        }
        // b-file must be empty for the rook to pass, but may be attacked.
        if rights & queenside != 0
            && board.piece_at(sq(0)) == rook
            && (occupied & Bitboard::from_squares(&[sq(1), sq(2), sq(3)])).is_empty()
            && !self.is_attacked(board, sq(3), them)
            && !self.is_attacked(board, sq(2), them)
        {
            list.push(Move::new(king, sq(2), Move::QUEEN_CASTLE));
        }
    }
}

#[inline]
fn push_moves(list: &mut MoveList, from: Square, targets: Bitboard, enemy: Bitboard) {
    for to in targets & enemy {
        list.push(Move::new(from, to, Move::CAPTURE));
    }
    for to in targets & !enemy {
        list.push(Move::new(from, to, Move::QUIET));
    }
}

// Leaper tables, computed at compile time.

/// Builds a `[Bitboard; 64]` in a `const` context by calling `$f(args.., sq)`
/// for every square. (`for` loops and closures aren't allowed there.)
macro_rules! square_table {
    ($f:path $(, $arg:expr)*) => {{
        let mut table = [Bitboard::EMPTY; 64];
        let mut i = 0;
        while i < 64 {
            table[i] = $f($($arg,)* Square::new_unchecked(i as u8));
            i += 1;
        }
        table
    }};
}

const KING_ATTACKS: [Bitboard; 64] = square_table!(king_moves);
const KNIGHT_ATTACKS: [Bitboard; 64] = square_table!(knight_moves);
/// Indexed as `PAWN_ATTACKS[color.index()][square]`.
const PAWN_ATTACKS: [[Bitboard; 64]; 2] = [
    square_table!(pawn_captures, Color::White),
    square_table!(pawn_captures, Color::Black),
];

const fn king_moves(sq: Square) -> Bitboard {
    let king = Bitboard::from_square(sq);
    Bitboard::union(&[
        king.north(),
        king.south(),
        king.east(),
        king.west(),
        king.north_east(),
        king.north_west(),
        king.south_east(),
        king.south_west(),
    ])
}

/// Each jump is one straight step followed by one diagonal step away from
/// the start. Both steps already mask board-edge wrapping, so no extra
/// file masks are needed.
const fn knight_moves(sq: Square) -> Bitboard {
    let knight = Bitboard::from_square(sq);
    Bitboard::union(&[
        knight.north().north_east(),
        knight.north().north_west(),
        knight.south().south_east(),
        knight.south().south_west(),
        knight.east().north_east(),
        knight.east().south_east(),
        knight.west().north_west(),
        knight.west().south_west(),
    ])
}

const fn pawn_captures(color: Color, sq: Square) -> Bitboard {
    let pawn = Bitboard::from_square(sq);
    match color {
        Color::White => Bitboard::union(&[pawn.north_east(), pawn.north_west()]),
        Color::Black => Bitboard::union(&[pawn.south_east(), pawn.south_west()]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::magic::{BISHOP_STEPS, ROOK_STEPS, slide};

    #[test]
    fn king_attacks_in_corner() {
        let sq = Square::A1;
        let moves = king_moves(sq);
        let expected = Bitboard::from_squares(&[Square::A2, Square::B1, Square::B2]);
        assert_eq!(moves, expected);
    }

    #[test]
    fn king_attacks_in_middle() {
        let sq = Square::E4;
        let moves = king_moves(sq);
        let expected = Bitboard::from_squares(&[
            Square::E3,
            Square::E5,
            Square::D3,
            Square::D4,
            Square::D5,
            Square::F3,
            Square::F4,
            Square::F5,
        ]);
        assert_eq!(moves, expected);
    }

    #[test]
    fn king_table_matches_function() {
        let mg = &*MOVE_GEN;
        for i in 0..64u8 {
            let sq = Square::new_unchecked(i);
            assert_eq!(mg.king_attacks(sq), king_moves(sq), "square {sq}");
        }
    }

    #[test]
    fn total_king_moves_on_empty_board() {
        // 4 corners x 3 + 24 edge squares x 5 + 36 inner squares x 8 = 420.
        let total: u32 = KING_ATTACKS.iter().map(|bb| bb.count()).sum();
        assert_eq!(total, 420);
    }

    #[test]
    fn knight_attacks_in_corner() {
        let moves = knight_moves(Square::A1);
        let expected = Bitboard::from_squares(&[Square::B3, Square::C2]);
        assert_eq!(moves, expected);
    }

    #[test]
    fn knight_attacks_in_middle() {
        let moves = knight_moves(Square::E4);
        let expected = Bitboard::from_squares(&[
            Square::D2,
            Square::F2,
            Square::C3,
            Square::G3,
            Square::C5,
            Square::G5,
            Square::D6,
            Square::F6,
        ]);
        assert_eq!(moves, expected);
    }

    #[test]
    fn knight_attacks_near_edge_do_not_wrap() {
        // g-file: two steps east would land on the a-file of another rank.
        let moves = knight_moves(Square::G5);
        let expected = Bitboard::from_squares(&[
            Square::E4,
            Square::E6,
            Square::F3,
            Square::F7,
            Square::H3,
            Square::H7,
        ]);
        assert_eq!(moves, expected);

        let moves = knight_moves(Square::B8);
        let expected = Bitboard::from_squares(&[Square::A6, Square::C6, Square::D7]);
        assert_eq!(moves, expected);
    }

    #[test]
    fn knight_table_matches_function() {
        let mg = &*MOVE_GEN;
        for i in 0..64u8 {
            let sq = Square::new_unchecked(i);
            assert_eq!(mg.knight_attacks(sq), knight_moves(sq), "square {sq}");
        }
    }

    #[test]
    fn total_knight_moves_on_empty_board() {
        // Well-known count: sum of knight moves from all 64 squares is 336.
        let total: u32 = KNIGHT_ATTACKS.iter().map(|bb| bb.count()).sum();
        assert_eq!(total, 336);
    }

    #[test]
    fn pawn_attacks_in_middle() {
        assert_eq!(
            pawn_captures(Color::White, Square::E4),
            Bitboard::from_squares(&[Square::D5, Square::F5])
        );
        assert_eq!(
            pawn_captures(Color::Black, Square::E4),
            Bitboard::from_squares(&[Square::D3, Square::F3])
        );
    }

    #[test]
    fn pawn_attacks_on_edge_files_do_not_wrap() {
        assert_eq!(
            pawn_captures(Color::White, Square::A2),
            Bitboard::from_square(Square::B3)
        );
        assert_eq!(
            pawn_captures(Color::White, Square::H2),
            Bitboard::from_square(Square::G3)
        );
        assert_eq!(
            pawn_captures(Color::Black, Square::A7),
            Bitboard::from_square(Square::B6)
        );
        assert_eq!(
            pawn_captures(Color::Black, Square::H7),
            Bitboard::from_square(Square::G6)
        );
    }

    #[test]
    fn pawn_attacks_off_the_board_are_empty() {
        assert!(pawn_captures(Color::White, Square::D8).is_empty());
        assert!(pawn_captures(Color::Black, Square::D1).is_empty());
    }

    #[test]
    fn pawn_table_matches_function() {
        let mg = &*MOVE_GEN;
        for color in Color::ALL {
            for i in 0..64u8 {
                let sq = Square::new_unchecked(i);
                assert_eq!(
                    mg.pawn_attacks(color, sq),
                    pawn_captures(color, sq),
                    "{color:?} {sq}"
                );
            }
        }
    }

    #[test]
    fn pawn_attacks_are_symmetric_between_colors() {
        // A white pawn on `from` attacks `to` exactly when a black pawn on `to` attacks `from`.
        let mg = &*MOVE_GEN;
        for from in 0..64usize {
            for to in mg.pawn_attacks(Color::White, Square::new_unchecked(from as u8)) {
                let back = mg.pawn_attacks(Color::Black, to);
                assert!(back.contains(Square::new_unchecked(from as u8)));
            }
        }
    }

    // Rook and bishop (magic bitboards).

    /// Deterministic pseudo-random occupancies, sparse and dense.
    fn random_occupancies(n: usize) -> Vec<Bitboard> {
        let mut state = 42;
        (0..n)
            .map(|i| {
                let r = crate::zobrist::splitmix64(&mut state);
                let r2 = crate::zobrist::splitmix64(&mut state);
                Bitboard(if i % 2 == 0 { r & r2 } else { r | r2 })
            })
            .collect()
    }

    #[test]
    fn slider_tables_match_slow_reference() {
        let mg = &*MOVE_GEN;
        let occupancies = random_occupancies(2000);
        for i in 0..64u8 {
            let sq = Square::new_unchecked(i);
            for &occ in &occupancies {
                assert_eq!(
                    mg.rook_attacks(sq, occ),
                    slide(sq, occ, &ROOK_STEPS),
                    "rook {sq}"
                );
                assert_eq!(
                    mg.bishop_attacks(sq, occ),
                    slide(sq, occ, &BISHOP_STEPS),
                    "bishop {sq}"
                );
            }
        }
    }

    #[test]
    fn slider_table_sizes() {
        // Sum over squares of 2^(relevant blockers): well-known fancy-magic sizes.
        let mg = &*MOVE_GEN;
        assert_eq!(mg.rooks.table_len(), 102_400);
        assert_eq!(mg.bishops.table_len(), 5_248);
    }

    #[test]
    fn sliders_on_empty_board() {
        let mg = &*MOVE_GEN;
        let mut bishop_total = 0;
        for i in 0..64u8 {
            let sq = Square::new_unchecked(i);
            assert_eq!(mg.rook_attacks(sq, Bitboard::EMPTY).count(), 14, "{sq}");
            bishop_total += mg.bishop_attacks(sq, Bitboard::EMPTY).count();
        }
        assert_eq!(bishop_total, 560);
    }

    #[test]
    fn rook_attacks_stop_at_blockers() {
        let mg = &*MOVE_GEN;
        let occ =
            Bitboard::from_squares(&[Square::E6, Square::C4, Square::E2, Square::H4, Square::A1]);
        let expected = Bitboard::from_squares(&[
            Square::E5,
            Square::E6,
            Square::D4,
            Square::C4,
            Square::E3,
            Square::E2,
            Square::F4,
            Square::G4,
            Square::H4,
        ]);
        assert_eq!(mg.rook_attacks(Square::E4, occ), expected);
    }

    #[test]
    fn bishop_attacks_stop_at_blockers() {
        let mg = &*MOVE_GEN;
        let occ = Bitboard::from_squares(&[Square::G6, Square::C2, Square::B7, Square::E1]);
        let expected = Bitboard::from_squares(&[
            Square::F5,
            Square::G6,
            Square::D5,
            Square::C6,
            Square::B7,
            Square::F3,
            Square::G2,
            Square::H1,
            Square::D3,
            Square::C2,
        ]);
        assert_eq!(mg.bishop_attacks(Square::E4, occ), expected);
    }

    #[test]
    fn queen_is_rook_plus_bishop() {
        let mg = &*MOVE_GEN;
        let occ = Bitboard::from_squares(&[Square::D5, Square::F4]);
        assert_eq!(
            mg.queen_attacks(Square::D4, occ),
            mg.rook_attacks(Square::D4, occ) | mg.bishop_attacks(Square::D4, occ)
        );
        assert_eq!(mg.queen_attacks(Square::D4, Bitboard::EMPTY).count(), 27);
    }

    // Attack queries.

    fn board(placement: &str) -> Board {
        Board::from_placement(placement).expect("valid placement")
    }

    /// Slow reference: generate every piece's attacks and keep those hitting `sq`.
    fn attackers_reference(board: &Board, sq: Square, occupied: Bitboard) -> Bitboard {
        let mut result = Bitboard::EMPTY;
        for from in occupied {
            let Some(piece) = board.piece_at(from) else {
                continue;
            };
            let attacks = match piece.kind {
                PieceKind::Pawn => pawn_captures(piece.color, from),
                PieceKind::Knight => knight_moves(from),
                PieceKind::King => king_moves(from),
                PieceKind::Bishop => slide(from, occupied, &BISHOP_STEPS),
                PieceKind::Rook => slide(from, occupied, &ROOK_STEPS),
                PieceKind::Queen => {
                    slide(from, occupied, &BISHOP_STEPS) | slide(from, occupied, &ROOK_STEPS)
                }
            };
            if attacks.contains(sq) {
                result.set(from);
            }
        }
        result
    }

    const TEST_PLACEMENTS: [&str; 5] = [
        crate::board::STARTING_PLACEMENT,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R",
    ];

    #[test]
    fn attackers_to_matches_slow_reference() {
        let mg = &*MOVE_GEN;
        for placement in TEST_PLACEMENTS {
            let b = board(placement);
            let occ = b.occupied();
            for i in 0..64u8 {
                let sq = Square::new_unchecked(i);
                assert_eq!(
                    mg.attackers_to(&b, sq, occ),
                    attackers_reference(&b, sq, occ),
                    "{placement} {sq}"
                );
            }
        }
    }

    #[test]
    fn attackers_in_start_position() {
        let mg = &*MOVE_GEN;
        let b = Board::startpos();
        // f3: e2 and g2 pawns, g1 knight.
        assert_eq!(
            mg.attackers_to(&b, Square::F3, b.occupied()),
            Bitboard::from_squares(&[Square::E2, Square::G2, Square::G1])
        );
        // Each side covers its own third rank; the middle is untouched.
        assert!(!mg.is_attacked(&b, Square::E4, Color::White));
        assert!(mg.is_attacked(&b, Square::C3, Color::White));
        assert!(!mg.is_attacked(&b, Square::C3, Color::Black));
        assert!(mg.is_attacked(&b, Square::C6, Color::Black));
    }

    #[test]
    fn sliders_are_blocked_and_occupancy_override_works() {
        let mg = &*MOVE_GEN;
        // Black rook a8 checks the white king on d8.
        let b = board("r2K4/8/8/8/8/8/8/8");
        assert!(mg.is_attacked(&b, Square::D8, Color::Black));
        // e8 is shielded by the king itself...
        assert!(!mg.is_attacked(&b, Square::E8, Color::Black));
        // ...but not once the king is lifted off the board.
        let without_king = b.occupied() & !Bitboard::from_square(Square::D8);
        assert!(
            mg.attackers_to(&b, Square::E8, without_king)
                .contains(Square::A8)
        );
    }

    #[test]
    fn pawn_attack_direction() {
        let mg = &*MOVE_GEN;
        let b = board("8/8/8/3p4/8/3P4/8/8"); // black d5, white d3
        assert!(mg.is_attacked(&b, Square::E4, Color::White));
        assert!(mg.is_attacked(&b, Square::E4, Color::Black));
        assert!(!mg.is_attacked(&b, Square::E2, Color::White)); // white pawns attack forward only
        assert!(!mg.is_attacked(&b, Square::E6, Color::Black));
        assert!(!mg.is_attacked(&b, Square::D4, Color::White)); // pushes aren't attacks
    }

    // Pseudo-legal move generation.

    use crate::game::Game;

    fn game(fen: &str) -> Game {
        Game::from_fen(fen).expect("valid FEN")
    }

    fn uci_moves(g: &Game) -> Vec<String> {
        let mut v: Vec<String> = g
            .pseudo_legal_moves()
            .iter()
            .map(|m| m.to_string())
            .collect();
        v.sort();
        v
    }

    fn has(g: &Game, uci: &str) -> bool {
        uci_moves(g).iter().any(|m| m == uci)
    }

    /// Slow reference for legal moves: pseudo-legal moves that don't leave
    /// the mover's king attacked, found by make → test → unmake.
    fn filtered_pseudo_legal(g: &mut Game) -> Vec<Move> {
        let us = g.side_to_move();
        let mut legal = Vec::new();
        for &mv in &g.pseudo_legal_moves() {
            g.make_move(mv);
            let king = g.board().king_square(us);
            if !MOVE_GEN.is_attacked(g.board(), king, us.opposite()) {
                legal.push(mv);
            }
            g.unmake_move();
        }
        legal
    }

    fn legal_uci(g: &Game) -> Vec<String> {
        let mut v: Vec<String> = g.legal_moves().iter().map(|m| m.to_string()).collect();
        v.sort();
        v
    }

    /// Asserts that `mv`'s flag agrees with what the board says it is.
    fn check_flag(g: &Game, mv: Move) {
        let b = g.board();
        let piece = b.piece_at(mv.from()).expect("piece on from-square");
        let target = b.piece_at(mv.to());
        let is_pawn = piece.kind == PieceKind::Pawn;
        let is_ep = is_pawn && Some(mv.to()) == g.ep_square() && mv.from().file() != mv.to().file();
        let ctx = format!("{mv:?} in {}", g.to_fen());
        assert!(target.is_none_or(|t| t.color != piece.color), "{ctx}");
        assert_eq!(mv.is_capture(), target.is_some() || is_ep, "{ctx}");
        assert_eq!(mv.is_en_passant(), is_ep, "{ctx}");
        assert_eq!(
            mv.is_double_push(),
            is_pawn && mv.from().rank().abs_diff(mv.to().rank()) == 2,
            "{ctx}"
        );
        assert_eq!(
            mv.is_castle(),
            piece.kind == PieceKind::King && mv.from().file().abs_diff(mv.to().file()) == 2,
            "{ctx}"
        );
        assert_eq!(
            mv.promotion_piece().is_some(),
            is_pawn && matches!(mv.to().rank(), 0 | 7),
            "{ctx}"
        );
    }

    /// Walks the tree to `depth`, asserting at every node that the legal
    /// generator agrees with the slow reference.
    fn compare_generators(g: &mut Game, depth: u32) {
        let mut fast: Vec<String> = g.legal_moves().iter().map(|m| m.to_string()).collect();
        let mut slow: Vec<String> = filtered_pseudo_legal(g)
            .iter()
            .map(|m| m.to_string())
            .collect();
        fast.sort();
        slow.sort();
        assert_eq!(fast, slow, "{}", g.to_fen());
        for &mv in &g.legal_moves() {
            check_flag(g, mv);
        }
        if depth > 1 {
            for &mv in &g.legal_moves() {
                g.make_move(mv);
                compare_generators(g, depth - 1);
                g.unmake_move();
            }
        }
    }

    // Standard perft positions with known node counts
    // (https://www.chessprogramming.org/Perft_Results).
    const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    const POSITION_3: &str = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
    const POSITION_4: &str = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
    const POSITION_5: &str = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";

    fn check_perft(fen: &str, expected: &[u64]) {
        let mut g = game(fen);
        for (i, &nodes) in expected.iter().enumerate() {
            let depth = i as u32 + 1;
            assert_eq!(g.perft(depth), nodes, "{fen} depth {depth}");
        }
    }

    #[test]
    fn perft_start_position() {
        check_perft(crate::game::STARTING_FEN, &[20, 400, 8_902, 197_281]);
    }

    #[test]
    fn perft_kiwipete() {
        check_perft(KIWIPETE, &[48, 2_039, 97_862]);
    }

    #[test]
    fn perft_position_3() {
        check_perft(POSITION_3, &[14, 191, 2_812, 43_238]);
    }

    #[test]
    fn perft_position_4() {
        check_perft(POSITION_4, &[6, 264, 9_467]);
    }

    #[test]
    fn perft_position_5() {
        check_perft(POSITION_5, &[44, 1_486, 62_379]);
    }

    /// Deeper runs; slow in debug builds. `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn perft_deep() {
        check_perft(
            crate::game::STARTING_FEN,
            &[20, 400, 8_902, 197_281, 4_865_609],
        );
        check_perft(KIWIPETE, &[48, 2_039, 97_862, 4_085_603]);
        check_perft(POSITION_3, &[14, 191, 2_812, 43_238, 674_624]);
        check_perft(POSITION_4, &[6, 264, 9_467, 422_333]);
        check_perft(POSITION_5, &[44, 1_486, 62_379, 2_103_487]);
    }

    #[test]
    fn legal_matches_reference_on_perft_trees() {
        for fen in [
            crate::game::STARTING_FEN,
            KIWIPETE,
            POSITION_3,
            POSITION_4,
            POSITION_5,
        ] {
            compare_generators(&mut game(fen), 3);
        }
    }

    #[test]
    fn between_and_line_tables() {
        let mg = &*MOVE_GEN;
        assert_eq!(
            mg.between(Square::A1, Square::D4),
            Bitboard::from_squares(&[Square::B2, Square::C3])
        );
        assert_eq!(
            mg.between(Square::E8, Square::E5),
            Bitboard::from_squares(&[Square::E7, Square::E6])
        );
        assert!(mg.between(Square::E4, Square::E5).is_empty()); // adjacent
        assert!(mg.between(Square::A1, Square::B3).is_empty()); // not aligned
        assert_eq!(mg.line(Square::C3, Square::E5).count(), 8); // a1-h8 diagonal
        assert!(mg.line(Square::C3, Square::E5).contains(Square::H8));
        assert_eq!(mg.line(Square::B1, Square::B7), Bitboard::file(1));
        assert!(mg.line(Square::A1, Square::B3).is_empty());
        assert!(mg.line(Square::D4, Square::D4).is_empty());
    }

    #[test]
    fn double_check_allows_only_king_moves() {
        // Knight d6 and rook e1 both check; the d7 bishop could take the knight but mustn't.
        let g = game("4k3/3b4/3N4/8/8/8/8/4R1K1 b - - 0 1");
        let moves = legal_uci(&g);
        assert!(moves.iter().all(|m| m.starts_with("e8")), "{moves:?}");
        assert_eq!(moves, ["e8d8", "e8f8"]);
    }

    #[test]
    fn single_check_capture_or_block() {
        // Rook e8 checks e1. The a1 rook can't reach the e-file, so only king moves.
        let g = game("4r1k1/8/8/8/8/8/8/R3K3 w - - 0 1");
        assert_eq!(legal_uci(&g), ["e1d1", "e1d2", "e1f1", "e1f2"]);

        // The f3 knight can block on e5; its other moves don't address the check.
        let g = game("4r1k1/8/8/8/8/5N2/8/4K2R w - - 0 1");
        assert_eq!(legal_uci(&g), ["e1d1", "e1d2", "e1f1", "e1f2", "f3e5"]);

        // The b5 bishop can capture the checker on e8.
        let g = game("4r1k1/8/8/1B6/8/8/8/4K3 w - - 0 1");
        assert!(legal_uci(&g).contains(&"b5e8".to_string()));
        assert!(!legal_uci(&g).contains(&"b5c6".to_string()));
    }

    #[test]
    fn king_cannot_step_back_along_checking_ray() {
        // Rook a1 checks along the first rank; f1 looks free only if the king blocks it.
        let g = game("4k3/8/8/8/8/8/8/r3K3 w - - 0 1");
        let moves = legal_uci(&g);
        assert!(!moves.contains(&"e1f1".to_string()), "{moves:?}");
        assert!(!moves.contains(&"e1d1".to_string()));
        assert_eq!(moves, ["e1d2", "e1e2", "e1f2"]);
    }

    #[test]
    fn pinned_pieces_stay_on_the_pin_line() {
        // Rook e2 pinned by rook e8: may slide along the e-file or capture the pinner.
        let g = game("4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1");
        let rook: Vec<_> = legal_uci(&g)
            .into_iter()
            .filter(|m| m.starts_with("e2"))
            .collect();
        assert_eq!(rook, ["e2e3", "e2e4", "e2e5", "e2e6", "e2e7", "e2e8"]);
        // A pinned knight can't move at all.
        let g = game("4r1k1/8/8/8/8/8/4N3/4K3 w - - 0 1");
        assert!(!legal_uci(&g).iter().any(|m| m.starts_with("e2")));
        // A diagonally pinned pawn may capture the pinner but not push.
        let g = game("4k3/8/8/8/8/2b5/3P4/4K3 w - - 0 1");
        let pawn: Vec<_> = legal_uci(&g)
            .into_iter()
            .filter(|m| m.starts_with("d2"))
            .collect();
        assert_eq!(pawn, ["d2c3"]);
    }

    #[test]
    fn en_passant_rank_pin() {
        // Capturing e6 would remove d5 and e5 together, exposing the a5 king to the h5 rook.
        let g = game("4k3/8/8/K2Pp2r/8/8/8/8 w - e6 0 1");
        assert!(has(&g, "d5e6")); // pseudo-legal
        assert!(!legal_uci(&g).contains(&"d5e6".to_string()));
    }

    #[test]
    fn en_passant_resolves_pawn_check() {
        // Black's e5 double push checks the d4 king; taking it en passant is legal
        // even though e6 is not the checker's square.
        let g = game("4k3/8/8/4pP2/3K4/8/8/8 w - e6 0 1");
        assert!(g.in_check());
        assert!(legal_uci(&g).contains(&"f5e6".to_string()));
    }

    #[test]
    fn start_position_moves() {
        let g = Game::new();
        assert_eq!(
            uci_moves(&g),
            [
                "a2a3", "a2a4", "b1a3", "b1c3", "b2b3", "b2b4", "c2c3", "c2c4", "d2d3", "d2d4",
                "e2e3", "e2e4", "f2f3", "f2f4", "g1f3", "g1h3", "g2g3", "g2g4", "h2h3", "h2h4",
            ]
        );
    }

    #[test]
    fn pseudo_legal_includes_moves_that_leave_king_in_check() {
        // The e2 knight is pinned by the e8 rook, but pseudo-legal moves ignore pins.
        let g = game("4r1k1/8/8/8/8/8/4N3/4K3 w - - 0 1");
        assert!(has(&g, "e2c3"));
    }

    #[test]
    fn pawn_double_push_needs_both_squares_empty() {
        let g = game("4k3/8/8/8/8/4n3/3PP3/4K3 w - - 0 1");
        assert!(has(&g, "d2d4"));
        assert!(!has(&g, "e2e3"));
        assert!(!has(&g, "e2e4")); // can't jump over the e3 knight
        let g = game("4k3/8/8/8/4n3/8/4P3/4K3 w - - 0 1");
        assert!(has(&g, "e2e3"));
        assert!(!has(&g, "e2e4"));
    }

    #[test]
    fn promotions_expand_to_four_moves() {
        // b7 can push to b8 or capture on a8 or c8.
        let g = game("r1n1k3/1P6/8/8/8/8/8/4K3 w - - 0 1");
        let promos: Vec<_> = uci_moves(&g)
            .into_iter()
            .filter(|m| m.starts_with("b7"))
            .collect();
        assert_eq!(promos.len(), 12);
        for m in ["b7b8q", "b7b8n", "b7a8r", "b7c8b"] {
            assert!(promos.iter().any(|p| p == m), "{m}");
        }
        // Black promotes on rank 1.
        let g = game("4k3/8/8/8/8/8/6p1/4K2R b - - 0 1");
        assert!(has(&g, "g2g1q") && has(&g, "g2h1n"));
    }

    #[test]
    fn en_passant() {
        let g = game("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
        assert!(has(&g, "d4e3"));
        // Both neighbouring pawns may capture.
        let g = game("4k3/8/8/3PpP2/8/8/8/4K3 w - e6 0 1");
        assert!(has(&g, "d5e6") && has(&g, "f5e6"));
        let g = game("4k3/8/8/3PpP2/8/8/8/4K3 w - - 0 1");
        assert!(!has(&g, "d5e6"));
    }

    #[test]
    fn castling_rules() {
        let open = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        let g = game(open);
        assert!(has(&g, "e1g1") && has(&g, "e1c1"));
        let g = game(&open.replace(" w ", " b "));
        assert!(has(&g, "e8g8") && has(&g, "e8c8"));

        // No rights.
        assert!(!has(&game("r3k2r/8/8/8/8/8/8/R3K2R w kq - 0 1"), "e1g1"));
        // Piece in the way, including b1 on the queenside.
        let g = game("r3k2r/8/8/8/8/8/8/RN2K1NR w KQkq - 0 1");
        assert!(!has(&g, "e1g1") && !has(&g, "e1c1"));
        // In check.
        let g = game("r3k2r/8/8/8/4r3/8/8/R3K2R w KQkq - 0 1");
        assert!(!has(&g, "e1g1") && !has(&g, "e1c1"));
        // Crossing square attacked (f1, d1).
        let g = game("r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1");
        assert!(!has(&g, "e1g1"));
        let g = game("r3k2r/8/8/8/8/8/3r4/R3K2R w KQkq - 0 1");
        assert!(!has(&g, "e1c1"));
        // Destination attacked (g1, c1).
        let g = game("r3k2r/8/8/8/8/8/6r1/R3K2R w KQkq - 0 1");
        assert!(!has(&g, "e1g1"));
        // Attacked b1 doesn't matter: the king never crosses it.
        let g = game("r3k2r/8/8/8/8/8/1r6/R3K2R w KQkq - 0 1");
        assert!(has(&g, "e1c1"));
        // Rights claimed but the rook is gone.
        let g = game("r3k3/8/8/8/8/8/8/4K2R w KQq - 0 1");
        assert!(has(&g, "e1g1") && !has(&g, "e1c1"));
    }

    #[test]
    fn total_pawn_attacks_per_color() {
        // 7 ranks with a rank ahead x (2 edge files x 1 + 6 inner files x 2) = 98.
        for color in Color::ALL {
            let total: u32 = PAWN_ATTACKS[color.index()]
                .iter()
                .map(|bb| bb.count())
                .sum();
            assert_eq!(total, 98, "{color:?}");
        }
    }
}

"""Random endgame positions labelled by the DTM tablebases."""

from __future__ import annotations

import random

from oxidenet._core import Tablebase

ENDGAMES = ("KRvK", "KQvK", "KRRvK")
"""The sandbox's default endgames: the attacker's pieces, then the bare defending king."""


def exact_value(dtm: int | None, gamma: float) -> float:
    """The exact value of a position for the side to move under the sandbox's convention, from its
    tablebase DTM (`Tablebase.probe_dtm`): gamma^dtm if it mates in dtm plies, -gamma^-dtm if it is
    mated in -dtm plies (-1 when checkmated now), 0 for a draw."""
    if dtm is None:
        return 0.0
    return gamma**dtm if dtm > 0 else -(gamma**-dtm)


def _fen(pieces: dict[int, str], white_to_move: bool) -> str:
    ranks = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for file in range(8):
            piece = pieces.get(rank * 8 + file)
            if piece is None:
                empty += 1
                continue
            if empty:
                row, empty = row + str(empty), 0
            row += piece
        ranks.append(row + (str(empty) if empty else ""))
    return f"{'/'.join(ranks)} {'w' if white_to_move else 'b'} - - 0 1"


def random_positions(
    tb: Tablebase,
    endgame: str,
    count: int,
    rng: random.Random,
    attacker_to_move: bool | None = None,
    max_dtm: int | None = None,
) -> list[tuple[str, int]]:
    """`count` (FEN, DTM) pairs drawn uniformly from the legal placements of `endgame` (e.g. "KRvK")
    that the stronger side wins and that are not already over, with at most `max_dtm` plies to mate
    if given. The attacker's color is random; the side to move is random unless `attacker_to_move`
    is given."""
    strong, weak = endgame.split("v")
    out: list[tuple[str, int]] = []
    while len(out) < count:
        attacker_white = rng.random() < 0.5
        letters = [c if attacker_white else c.lower() for c in strong]
        letters += [c.lower() if attacker_white else c for c in weak]
        squares = rng.sample(range(64), len(letters))
        stm_attacker = rng.random() < 0.5 if attacker_to_move is None else attacker_to_move
        fen = _fen(dict(zip(squares, letters)), white_to_move=attacker_white == stm_attacker)
        try:
            dtm = tb.probe_dtm(fen)
        except ValueError:  # illegal: adjacent kings, or the side not to move in check
            continue
        if dtm is None or dtm == 0 or (dtm > 0) != stm_attacker:
            continue
        if max_dtm is not None and abs(dtm) > max_dtm:
            continue
        out.append((fen, dtm))
    return out

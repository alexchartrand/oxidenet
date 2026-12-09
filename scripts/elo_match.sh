#!/usr/bin/env bash
# Plays OxideNET against Stockfish limited to a given Elo with cutechess-cli, then rates the
# match with BayesElo (scripts/bayeselo.sh), Stockfish anchored at its UCI_Elo. Games are saved
# next to the checkpoint as match_sf<ELO>.pgn, the ratings as match_sf<ELO>.txt.
#
# Usage: scripts/elo_match.sh ELO [GAMES] [CHECKPOINT]
#   ELO         Stockfish's UCI_Elo, 1320..3190
#   GAMES       number of games, colors alternate (default 200)
#   CHECKPOINT  default runs/best.pt
# Environment: CONCURRENCY (default 2) games at once, ENGINE_ARGS extra oxidenet-uci arguments
# (e.g. "--iterations 8").
#
# Needs Stockfish and cutechess-cli in ~/.local/opt (see the README), and BayesElo for the rating.
set -euo pipefail

ELO=${1:?usage: elo_match.sh ELO [GAMES] [CHECKPOINT]}
GAMES=${2:-200}
REPO=$(cd "$(dirname "$0")/.." && pwd)
CKPT=$(realpath "${3:-$REPO/runs/best.pt}")
CONCURRENCY=${CONCURRENCY:-2}
CUTECHESS=~/.local/opt/cutechess/squashfs-root/usr/bin/cutechess-cli
STOCKFISH=~/.local/opt/stockfish/stockfish/stockfish-linux-x86-64-universal
PGN="$(dirname "$CKPT")/match_sf$ELO.pgn"
SF="Stockfish-$ELO"

# cutechess appends to an existing PGN, which would mix two matches into one rating.
if [[ -e "$PGN" ]]; then
    echo "$PGN already exists: move it away first" >&2
    exit 1
fi

ENGINE_CMD=(-engine name=OxideNET cmd="$REPO/.venv/bin/oxidenet-uci" arg="$CKPT" tscale=5)
for a in ${ENGINE_ARGS:-}; do
    ENGINE_CMD+=(arg="$a")
done

"$CUTECHESS" \
    "${ENGINE_CMD[@]}" \
    -engine name="$SF" cmd="$STOCKFISH" \
        option.UCI_LimitStrength=true option.UCI_Elo="$ELO" option.Threads=1 option.Hash=16 \
    -each proto=uci tc=10+0.1 \
    -games 2 -rounds $((GAMES / 2)) -repeat \
    -concurrency "$CONCURRENCY" \
    -recover \
    -pgnout "$PGN" \
    -ratinginterval 10

"$REPO/scripts/bayeselo.sh" "$PGN" "$SF" "$ELO" | tee "${PGN%.pgn}.txt"

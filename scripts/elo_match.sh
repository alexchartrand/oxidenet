#!/usr/bin/env bash
# Plays OxideNET against Stockfish limited to a given Elo with cutechess-cli, and prints the
# score and Elo difference. Games are saved to runs/match_<elo>.pgn.
#
# Usage: scripts/elo_match.sh [ELO] [GAMES] [CHECKPOINT]
#   ELO         Stockfish's UCI_Elo, 1320..3190 (default 1320)
#   GAMES       number of games, colors alternate (default 100)
#   CHECKPOINT  default runs/best.pt
#
# Needs Stockfish and cutechess-cli in ~/.local/opt (see the README).
set -euo pipefail

ELO=${1:-1320}
GAMES=${2:-100}
REPO=$(cd "$(dirname "$0")/.." && pwd)
CKPT=$(realpath "${3:-$REPO/runs/best.pt}")
CUTECHESS=~/.local/opt/cutechess/squashfs-root/usr/bin/cutechess-cli
STOCKFISH=~/.local/opt/stockfish/stockfish/stockfish-linux-x86-64-universal

"$CUTECHESS" \
    -engine name=OxideNET cmd="$REPO/.venv/bin/oxidenet-uci" arg="$CKPT" tscale=5 \
    -engine name="Stockfish-$ELO" cmd="$STOCKFISH" \
        option.UCI_LimitStrength=true option.UCI_Elo="$ELO" option.Threads=1 option.Hash=16 \
    -each proto=uci tc=10+0.1 \
    -games 2 -rounds $((GAMES / 2)) -repeat \
    -concurrency 2 \
    -recover \
    -pgnout "$REPO/runs/match_$ELO.pgn" \
    -ratinginterval 10

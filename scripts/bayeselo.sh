#!/usr/bin/env bash
# Rates the players of a PGN with BayesElo, as DeepMind's searchless_chess does (elo, mm,
# exactdist, ratings), with one player anchored at a known rating.
#
# Usage: scripts/bayeselo.sh PGN [ANCHOR_PLAYER ANCHOR_ELO]
#   e.g. scripts/bayeselo.sh runs/loopnet/<run>/match_sf1800.pgn Stockfish-1800 1800
#
# Needs bayeselo in ~/.local/opt/bayeselo (or set BAYESELO). Build it from
# https://www.remi-coulom.fr/Bayesian-Elo/ (bayeselo.tar.bz2: `make` in BayesElo/).
set -euo pipefail

PGN=${1:?usage: bayeselo.sh PGN [ANCHOR_PLAYER ANCHOR_ELO]}
BAYESELO=${BAYESELO:-~/.local/opt/bayeselo/bayeselo}
OFFSET=""
if [[ $# -ge 3 ]]; then
    OFFSET="offset $3 $2"
fi

"$BAYESELO" <<EOF
readpgn $PGN
elo
mm
exactdist
$OFFSET
ratings
x
x
EOF

#!/usr/bin/env bash
# Installs the tools for scripts/elo_match.sh into ~/.local/opt: Stockfish 19, cutechess-cli 1.5.1
# and BayesElo. Run after scripts/setup_vm.sh (needs build-essential and curl). Safe to re-run.
set -euo pipefail

OPT=~/.local/opt
mkdir -p "$OPT"
step() { printf '\n==> %s\n' "$*"; }

step "Stockfish 19"
if [[ ! -x "$OPT/stockfish/stockfish/stockfish-linux-x86-64-universal" ]]; then
    mkdir -p "$OPT/stockfish"
    curl -fL -o "$OPT/stockfish/stockfish-linux-x86-64-universal.tar.gz" \
        https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
    tar xzf "$OPT/stockfish/stockfish-linux-x86-64-universal.tar.gz" -C "$OPT/stockfish"
fi
echo quit | "$OPT/stockfish/stockfish/stockfish-linux-x86-64-universal" | head -1

step "cutechess-cli 1.5.1"
if [[ ! -x "$OPT/cutechess/squashfs-root/usr/bin/cutechess-cli" ]]; then
    mkdir -p "$OPT/cutechess"
    cd "$OPT/cutechess"
    curl -fL -o Cute_Chess-1.5.1-x86_64.AppImage \
        https://github.com/cutechess/cutechess/releases/download/v1.5.1/Cute_Chess-1.5.1-x86_64.AppImage
    chmod +x Cute_Chess-1.5.1-x86_64.AppImage
    # Extract instead of mounting: no FUSE needed.
    ./Cute_Chess-1.5.1-x86_64.AppImage --appimage-extract >/dev/null
fi
"$OPT/cutechess/squashfs-root/usr/bin/cutechess-cli" --version | head -1

step "BayesElo"
if [[ ! -x "$OPT/bayeselo/bayeselo" ]]; then
    mkdir -p "$OPT/bayeselo"
    cd "$OPT/bayeselo"
    curl -fL -o bayeselo.tar.bz2 https://www.remi-coulom.fr/Bayesian-Elo/bayeselo.tar.bz2
    tar xjf bayeselo.tar.bz2
    make -C BayesElo -j2
    cp BayesElo/bayeselo .
fi
echo "BayesElo: $OPT/bayeselo/bayeselo"

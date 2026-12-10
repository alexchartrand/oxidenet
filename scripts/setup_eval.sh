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
# Built from source: the release AppImage bundles libraries that need glibc >= 2.38, which
# Ubuntu 22.04 (glibc 2.35) doesn't have.
if [[ ! -x "$OPT/cutechess/cutechess-cli" ]]; then
    sudo_() { if [[ $EUID -eq 0 ]]; then "$@"; else sudo "$@"; fi; }
    sudo_ env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
        cmake qt6-base-dev libqt6svg6-dev libqt6core5compat6-dev libgl-dev
    mkdir -p "$OPT/cutechess"
    cd "$OPT/cutechess"
    curl -fsSL https://github.com/cutechess/cutechess/archive/refs/tags/v1.5.1.tar.gz | tar xz
    cmake -S cutechess-1.5.1 -B build -DWITH_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build build --target cli -j 4
    cp build/cutechess-cli .
fi
"$OPT/cutechess/cutechess-cli" --version | head -1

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

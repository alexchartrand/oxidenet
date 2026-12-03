# OxideNET

A deep learning chess engine with a Rust bitboard core exposed to Python.

- `rust/`: bitboard move generation, Zobrist hashing, board encoding (built as `oxidenet._core` via maturin)
- `rust/tools/scid-convert`: converts SCID databases (.si4/.si5) into `.oxg` game files (format in `rust/src/gamefile.rs`). GPL-licensed because it links `chess-scid-rw`; run with `cargo run --release -p scid-convert --manifest-path rust/Cargo.toml -- <db.si5> <out.oxg>`
- `src/oxidenet/game.py`: Python wrapper around the Rust core
- `src/oxidenet/data.py`: training batches from `.oxg` files (`PositionSet`, `iter_batches`, and `OxgDataset` for a PyTorch `DataLoader`)
- `src/oxidenet/chesscom`: chess.com API client for fetching games

```sh
uv sync --extra cpu      # dev machine: CPU-only PyTorch
uv sync --extra cu132    # training machine: PyTorch with CUDA 13.2
uv run pytest
cargo bench --manifest-path rust/Cargo.toml
```

# OxideNET

A deep learning chess engine with a Rust bitboard core exposed to Python.

- `rust/`: bitboard move generation, Zobrist hashing, board encoding (built as `oxidenet._core` via maturin)
- `src/oxidenet/game`: Python wrapper around the Rust core
- `src/oxidenet/chesscom`: chess.com API client for fetching games

```sh
uv sync
uv run pytest
cargo bench --manifest-path rust/Cargo.toml
```

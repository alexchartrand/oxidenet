# OxideNET

A deep learning chess engine with a Rust bitboard core exposed to Python.

- `rust/`: bitboard move generation, Zobrist hashing, board encoding (built as `oxidenet._core` via maturin)
- `rust/tools/scid-convert`: converts SCID databases (.si4/.si5) into `.oxg` game files (format in `rust/src/gamefile.rs`). GPL-licensed because it links `chess-scid-rw`; run with `cargo run --release -p scid-convert --manifest-path rust/Cargo.toml -- <db.si5> <out.oxg>`
- `src/oxidenet/game.py`: Python wrapper around the Rust core
- `src/oxidenet/data.py`: training batches from `.oxg` files (`PositionSet`, `iter_batches`, and `OxgDataset` for a PyTorch `DataLoader`)
- `src/oxidenet/models`: network architectures (`MLP`)
- `src/oxidenet/training`: training loop, metrics, checkpoints and loss / accuracy plots
- `src/oxidenet/main.py`: training entry point (see [Training](#training))
- `src/oxidenet/uci.py`: UCI engine to play against a trained checkpoint (see [Playing against the network](#playing-against-the-network))
- `src/oxidenet/chesscom`: chess.com API client for fetching games

```sh
uv sync --extra cpu      # dev machine: CPU-only PyTorch
uv sync --extra cu132    # training machine: PyTorch with CUDA 13.2
uv run pytest
cargo bench --manifest-path rust/Cargo.toml
```

## GPU instance setup

Training runs on a rented [GPU.ai](https://gpu.ai) instance, managed with the `gpu` CLI. On a fresh
Ubuntu instance with the NVIDIA driver installed (`gpu instances ssh <id>` to log in):

```sh
git clone https://github.com/alexchartrand/oxidenet.git && cd oxidenet
scripts/setup_vm.sh
```

It installs Rust, uv and the CUDA PyTorch environment. Then copy the training data from your
machine with scp, taking the host and port from `gpu instances ssh <id> --print`:

```sh
scp -P <port> output/otb.oxg output/endgames.oxg <user>@<host>:~/oxidenet/output/
```

Before training, load the data into the OS page cache (again after every reboot):

```sh
cat output/*.oxg > /dev/null
```

Training reads `.oxg` files through a memory map in shuffled order, i.e. one random 4 KB read per
position. On a network-attached cloud disk that leaves the GPU and CPU idle, waiting on I/O
(`iostat -x 1` shows high `%iowait` and `%util`). Reading the file once sequentially makes every
later access hit RAM. It also works while a training is already running. This needs the data to
fit in free RAM (`free -h`); otherwise put it on a local SSD.

## Training

```sh
uv run python -m oxidenet.main --data output/otb.oxg --epochs 10
```

Trains the network to predict the move played in each position (policy head) and the game's
result from the side to move's point of view (value head: win / draw / loss). The loss that is
minimised is `policy loss + value_weight * value loss`. Every position of a game shares the same
result, so the value head overfits much sooner than the policy: watch its validation loss. A fraction of the games
(`--val-fraction`) is held out for validation; games are assigned by a hash of their id, so the
split is the same on every run and no game is split between training and validation.

Each run writes to `runs/<timestamp>/` (or `--out`):

| File | Contents |
|---|---|
| `last.pt` | latest checkpoint, saved every `--save-every` steps and at the end of each epoch (model, optimizer, scheduler, progress) |
| `best.pt` | checkpoint with the lowest validation total loss so far |
| `metrics.csv` | one row per training log / validation: total, policy and value losses, top-1 / top-5 move accuracy, win / draw / loss accuracy, learning rate |
| `curves.png` | policy / value loss and accuracy curves, redrawn after every validation |

Resume an interrupted run with `--resume runs/<timestamp>/last.pt` (it continues the interrupted
epoch after the last saved batch and keeps writing to the checkpoint's directory). The run's
settings are restored from the checkpoint, so no other option is needed. Options given alongside `--resume` override the saved
ones, except those that define the data split, learning-rate schedule and layer sizes (`--data`,
`--min-elo`, `--val-fraction`, `--batch-size`, `--seed`, `--warmup-steps`, `--hidden`, `--depth`):
changing those is an error. A larger
`--epochs` extends the run, but the cosine decay is then stretched over the new total, so the
learning rate jumps back up a little.

| Option | Default | Description |
|---|---|---|
| `--data PATH` | `output/otb.oxg` | `.oxg` game file to train on |
| `--out DIR` | `runs/<timestamp>` | run directory (when resuming: the checkpoint's directory) |
| `--epochs N` | `10` | total epochs, counting those already done when resuming |
| `--batch-size N` | `1024` | positions per batch |
| `--min-elo N` | `1800` | keep only games where both players are rated at least this |
| `--val-fraction F` | `0.02` | fraction of games held out for validation |
| `--val-every N` | `0` | also validate every N steps (0: only at the end of each epoch) |
| `--max-val-batches N` | `0` | cap on batches per validation (0: the whole validation set) |
| `--log-every N` | `100` | steps between training-metric logs |
| `--warmup-steps N` | `500` | linear learning-rate warmup, followed by cosine decay to 0 |
| `--lr F` | model's (`5e-4` LoopNet, `1e-3` MLP) | peak learning rate, reached at the end of the warmup; lower it when fine-tuning with `--init-from`. Fixed for the life of a run |
| `--grad-clip F` | `1.0` | max gradient norm (0: off) |
| `--value-weight F` | `0.5` | weight of the value loss in the total loss |
| `--num-workers N` | `0` | DataLoader worker processes preparing training batches in the background while the GPU computes (0: in the main process) |
| `--save-every N` | `5000` | also save `last.pt` every N steps, so an interrupted epoch resumes where it stopped (0: only at the end of each epoch) |
| `--amp` / `--no-amp` | on | mixed precision on CUDA: float16 autocast with a gradient scaler (much faster on tensor-core GPUs such as the T4) |
| `--hidden N` | `1024` | width of the MLP's hidden layers |
| `--depth N` | `2` | number of hidden layers in the MLP |
| `--seed N` | `0` | seed for weight init and data shuffling |
| `--resume PATH` | | checkpoint to resume from, with its run's settings |

The learning rate comes from the model's `getOptimizer()`. Run with `--help` for the same list.

## Playing against the network

```sh
uv run oxidenet-uci runs/<timestamp>/best.pt
```

`oxidenet-uci` speaks UCI, so any chess GUI (Cute Chess, Arena, En Croissant, ...) can run it: add
an engine whose command is `.venv/bin/oxidenet-uci` with the checkpoint path as its argument. From a
Windows GUI with the repo in WSL, use `wsl.exe` as the command and
`-e /path/to/oxidenet/.venv/bin/oxidenet-uci /path/to/best.pt` as the arguments.

There is no search yet: each move is the policy's most likely legal move, from one forward pass
on the CPU (well under a millisecond). The engine reports the value head's evaluation of the
position as `info score cp`, so the GUI can show it. Set the `Temperature` option (or `--temperature`) above 0
to sample moves from the policy instead, for more varied games.

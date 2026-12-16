# OxideNET

A deep learning chess engine with a Rust bitboard core exposed to Python. It plays without a classic search:
the moves come from the network alone.

| Folder | Contents |
|---|---|
| `core/` | Rust: chess rules, move generation, board encoding, endgame tablebases, the `.oxg` game format. Python imports it as `oxidenet._core` |
| `tools/` | Rust programs that make data: `scid-convert` (SCID databases to `.oxg`), `dtm-build` (tablebases), `endgame-gen` (endgame games) |
| `oxidenet/` | Python: networks (`models/`), settings (`config/`), training (`training/`), playing (`engine/`), thinking on the board (`thinking/`), endgame self-play (`sandbox/`), measuring (`evaluation/`) |
| `configs/` | the settings of training runs, one folder per trainer |
| `scripts/` | machine setup, Elo matches; `experiments/` has the one-off checks cited in `docs/results.md` |
| `docs/` | `loopnet.md` and `thinknet.md` (design and ideas), `backlog.md` (what's next), `results.md` (every trained model) |
| `data/`, `runs/` | training data and training outputs, not in git |

## Setup

```sh
uv sync --extra cpu      # dev machine: CPU-only PyTorch
uv sync --extra cu132    # training machine: PyTorch with CUDA 13.2
uv run pytest
cargo test --workspace
cargo bench
```

`uv` rebuilds the Rust core when its sources change.

### Data

```sh
cargo run --release -p scid-convert -- <db.si5> data/otb.oxg                            # --limit 200000 for a sample
cargo run --release -p dtm-build -- data/tablebases                                     # ~1.5 min, 101 MB
cargo run --release -p endgame-gen -- data/tablebases data/endgames.oxg --games 100000
```

`scid-convert` is GPL-licensed because it links `chess-scid-rw`.

## Training

There are three trainers:

```sh
# An MLP or a LoopNet on recorded games: the move played and the game's result
uv run oxidenet train policy --config configs/policy/sample.yaml data.min_elo=2700

# A ThinkNet on full chess, starting from a trained LoopNet: it learns to read lines played on the board
uv run oxidenet train thinknet --config configs/thinknet/sample.yaml --init-from runs/best.pt

# A tiny network learning endgames by self-play, measured against the tablebases
uv run oxidenet train sandbox --config configs/sandbox/loopnet.yaml
```

Options come from the YAML file and from `section.option=value` arguments, which override it:

```sh
uv run oxidenet train policy --config configs/policy/sample.yaml training.epochs=2 model.dim=64
uv run oxidenet train policy --print-config     # every option, its value and what it does
```

Each run writes to its own folder in `runs/` (or `--out`):

| File | Contents |
|---|---|
| `config.yaml` | the run's options; give it to `--config` to run it again |
| `last.pt` | the latest checkpoint, with the optimizer's state |
| `best.pt` | policy trainer: the lowest validation loss so far |
| `gen-<n>.pt` | the two other trainers: the weights after generation n, every `training.save_every` generations |
| `metrics.csv` / `metrics.jsonl` | losses and evaluations |
| `curves.png` | policy trainer: loss and accuracy curves |

`--init-from <checkpoint>` starts a new run from a checkpoint's weights. `--resume runs/<run>/last.pt` (policy trainer)
continues an interrupted run after its last saved batch, with its own options. Options given with it override the saved
ones, except those that define the data split, the learning-rate schedule and the network, which can't change.

Validation games are held out by a hash of their id: the split is the same on every run.

## Measuring

```sh
uv run oxidenet eval puzzles runs/best.pt                              # Lichess puzzles solved
uv run oxidenet eval legality runs/best.pt --data data/sample.oxg      # does it know the rules without the legal-move mask
uv run oxidenet eval ablation runs/sandbox/<run>/gen-020.pt            # sandbox ThinkNet: does reading deeper lines help
uv run oxidenet eval defense runs/sandbox/<run>/gen-020.pt             # sandbox ThinkNet: the defender's replies in its lines
scripts/elo_match.sh 2300 200 runs/best.pt                             # Elo against Stockfish (scripts/setup_eval.sh first)
```

`docs/results.md` says how each number is measured.

## Playing against the network

```sh
uv run oxidenet uci runs/best.pt
```

It speaks UCI, so any chess GUI (Cute Chess, Arena, En Croissant, ...) can run it: add an engine whose command is
`.venv/bin/oxidenet-uci` with the checkpoint path as its argument. From a Windows GUI with the repo in WSL, use
`wsl.exe` as the command and `-e /path/to/oxidenet/.venv/bin/oxidenet-uci /path/to/best.pt` as the arguments.

An MLP or a LoopNet plays its policy's best legal move, or the fastest mate it predicts when winning. A ThinkNet plays a few lines on the board, then picks the
move from what it read (`--lines`, `--depth`, `--branch`, `--wide`). Exact rules come first in both cases: mate in
one, and no stalemate or repetition when winning. The `Temperature` option (or `--temperature`) above 0 samples moves
instead, for more varied games.

## Training on a GPU instance

Training runs on a rented [GPU.ai](https://gpu.ai) instance, managed with the `gpu` CLI. On a fresh
Ubuntu instance with the NVIDIA driver installed (`gpu instances ssh <id>` to log in):

```sh
git clone https://github.com/alexchartrand/oxidenet.git && cd oxidenet
scripts/setup_vm.sh
```

It installs Rust, uv and the CUDA PyTorch environment. Then copy the training data from your
machine with scp, taking the host and port from `gpu instances ssh <id> --print`:

```sh
scp -P <port> data/otb.oxg data/endgames.oxg <user>@<host>:~/oxidenet/data/
```

Before training, load the data into the OS page cache (again after every reboot):

```sh
cat data/*.oxg > /dev/null
```

Training reads `.oxg` files through a memory map in shuffled order, i.e. one random 4 KB read per
position. On a network-attached cloud disk that leaves the GPU and CPU idle, waiting on I/O
(`iostat -x 1` shows high `%iowait` and `%util`). Reading the file once sequentially makes every
later access hit RAM. It also works while a training is already running. This needs the data to
fit in free RAM (`free -h`); otherwise put it on a local SSD.

An instance cloned when the data folder was still called `output/` needs `mv output data` after pulling.

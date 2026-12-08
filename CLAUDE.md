# CLAUDE.md

## Data: use `output/sample.oxg`, never `output/otb.oxg`

- For any local test, training run, benchmark or experiment, use `output/sample.oxg`.
  It holds about 200k games (~37 MB).
- `output/otb.oxg` is the full database (~2.3 GB). Don't open, read, `cat`, memory-map
  or train on it on this machine. It's meant for the GPU.ai training instance only.
- `oxidenet.main` defaults to `--data output/otb.oxg`, so always pass
  `--data output/sample.oxg` explicitly.
- To rebuild the sample:
  `cargo run --release -p scid-convert --manifest-path rust/Cargo.toml -- <db.si5> output/sample.oxg --limit 200000`

## Memory: this runs in WSL with only ~10 GB of RAM

WSL is capped at 10 GB of RAM plus 8 GB of swap (`C:\Users\alexc\.wslconfig`), on a
16 GB machine that also runs Windows and VS Code. Running out of memory crashes WSL and
the whole editor session with it, and heavy swapping makes everything crawl. Keep every
command small:

- **Training / model runs**: use small settings, e.g.
  `uv run python -m oxidenet.main --data output/sample.oxg --epochs 1 --batch-size 256 --max-val-batches 10 --num-workers 0`.
  Keep `--num-workers 0` (each worker is a full extra process). Keep models small
  (`--hidden`, `--depth`) unless asked otherwise.
- **Tests**: run the relevant test file or test (`uv run pytest tests/test_data.py -x`)
  instead of the whole suite when possible. Never run pytest with `-n` / xdist.
- **Cargo**: build with limited parallelism, `cargo build -j 2` / `cargo test -j 2`.
  Release builds of many crates at once can use several GB.
- **One heavy job at a time**: don't start a training run, a cargo build and pytest at
  the same time, and don't run heavy commands in the background while doing other work.
  Check for leftover python/cargo processes (`pgrep -af "python|cargo"`) before starting
  a new one.
- **Cap memory for anything risky**: wrap it in a hard limit so it fails instead of
  crashing WSL, e.g. `systemd-run --user --scope -p MemoryMax=3G <cmd>` or
  `(ulimit -v 3000000; <cmd>)`. Note: `ulimit -v` can break CUDA/PyTorch; prefer
  `systemd-run` there.
- **Large outputs**: don't print huge tensors or files; use `head`, `tail`, or sampling.
- If a task really needs more memory (full dataset, big model), stop and ask. It can
  run on the GPU.ai instance instead.

## Training machine: GPU.ai, not GCP

Real training runs on a rented GPU.ai instance, managed with the `gpu` CLI (see the gpu-ai
skill). It is not on GCP: don't use `gcloud`.

- Configs for full runs are in `configs/*.yaml`, e.g.
  `uv run python -m oxidenet.main --config configs/loopnet-step2.yaml`.
- Copy data files to the instance with scp/rsync, taking the host and port from
  `gpu instances ssh <id> --print`, e.g. `scp -P <port> output/endgames.oxg <user>@<host>:~/oxidenet/output/`.
- Run remote commands with `gpu instances ssh <id> -- '<cmd>'`.
- Creating instances, deploys and jobs costs money: never run one without the user's explicit OK
  after they've seen the hourly price. Never delete an instance the user didn't ask to touch.

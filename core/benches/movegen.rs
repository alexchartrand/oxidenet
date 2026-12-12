//! Move generation benchmarks: `cargo bench` (HTML reports in
//! `target/criterion/`). Compare against a saved run with
//! `cargo bench -- --save-baseline before` then `--baseline before`.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use _core::game::{Game, STARTING_FEN};

/// Standard perft positions with a depth that takes a few milliseconds,
/// and the known node count at that depth.
const POSITIONS: [(&str, &str, u32, u64); 5] = [
    ("startpos", STARTING_FEN, 4, 197_281),
    (
        "kiwipete",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        3,
        97_862,
    ),
    (
        "position3",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        4,
        43_238,
    ),
    (
        "position4",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        3,
        9_467,
    ),
    (
        "position5",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        3,
        62_379,
    ),
];

/// Full perft: move generation plus make/unmake. Throughput is in leaf
/// nodes, so criterion reports nodes per second.
fn perft(c: &mut Criterion) {
    let mut group = c.benchmark_group("perft");
    for (name, fen, depth, nodes) in POSITIONS {
        let mut game = Game::from_fen(fen).unwrap();
        // Never time a broken generator.
        assert_eq!(game.perft(depth), nodes, "{name} depth {depth}");
        group.throughput(Throughput::Elements(nodes));
        group.bench_function(BenchmarkId::new(name, depth), |b| {
            b.iter(|| game.perft(black_box(depth)))
        });
    }
    group.finish();
}

/// Generating the legal moves of a single position, without playing them.
fn legal_moves(c: &mut Criterion) {
    let mut group = c.benchmark_group("legal_moves");
    for (name, fen, _, _) in POSITIONS {
        let game = Game::from_fen(fen).unwrap();
        group.throughput(Throughput::Elements(game.legal_moves().len() as u64));
        group.bench_function(name, |b| b.iter(|| black_box(&game).legal_moves()));
    }
    group.finish();
}

/// What the Python `make_move` pays per call on the Rust side: resolving a
/// UCI string against the legal moves, then making and unmaking it.
fn play_uci(c: &mut Criterion) {
    let mut game = Game::from_fen(POSITIONS[1].1).unwrap();
    c.bench_function("play_uci/kiwipete_e2a6", |b| {
        b.iter(|| {
            game.play_uci(black_box("e2a6")).unwrap();
            game.unmake_move();
        })
    });
}

criterion_group!(benches, perft, legal_moves, play_uci);
criterion_main!(benches);

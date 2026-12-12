//! Fancy magic bitboards for rook and bishop attacks.
//!
//! For each square only the *relevant* blockers matter: squares on the piece's
//! rays, minus the last square of each ray (a piece there can't hide anything
//! further). Multiplying those blockers by a per-square "magic" constant and
//! keeping the top bits gives a collision-free index into a precomputed attack
//! table. All 64 per-square tables are packed into one shared `Vec`.
//!
//! The magics below were found with `find_magic` (see the ignored
//! `print_magics` test). Startup only fills the tables, and every magic is
//! re-validated while doing so.

use crate::bitboard::Bitboard;
use crate::types::Square;

/// One step along a ray. The `Bitboard` shifts already stop at the board edge.
type Step = fn(Bitboard) -> Bitboard;

pub(crate) const ROOK_STEPS: [Step; 4] = [
    Bitboard::north,
    Bitboard::south,
    Bitboard::east,
    Bitboard::west,
];
pub(crate) const BISHOP_STEPS: [Step; 4] = [
    Bitboard::north_east,
    Bitboard::north_west,
    Bitboard::south_east,
    Bitboard::south_west,
];

/// Magic lookup parameters for one square.
#[derive(Clone, Copy, Default)]
struct Magic {
    /// Relevant blocker squares.
    mask: Bitboard,
    magic: u64,
    /// `64 - mask.count()`: keeps exactly enough bits to index this square's slice.
    shift: u32,
    /// Start of this square's slice in the shared attack table.
    offset: usize,
}

impl Magic {
    fn new(sq: Square, steps: &[Step; 4], magic: u64, offset: usize) -> Self {
        let mask = relevant_blockers(sq, steps);
        Self {
            mask,
            magic,
            shift: 64 - mask.count(),
            offset,
        }
    }

    /// Number of table slots this square needs.
    fn table_size(&self) -> usize {
        1 << (64 - self.shift)
    }

    #[inline(always)]
    fn index(&self, occupied: Bitboard) -> usize {
        let blockers = (occupied & self.mask).0;
        self.offset + (blockers.wrapping_mul(self.magic) >> self.shift) as usize
    }

    /// Writes the attacks for every blocker configuration into `table` (which
    /// must start out EMPTY in this square's slice). Returns `false` if two
    /// configurations with different attacks land on the same slot.
    /// Slider attacks are never empty, so EMPTY marks an unused slot.
    fn fill(&self, sq: Square, steps: &[Step; 4], table: &mut [Bitboard]) -> bool {
        subsets(self.mask).all(|blockers| {
            let attacks = slide(sq, blockers, steps);
            let slot = &mut table[self.index(blockers)];
            if slot.is_empty() {
                *slot = attacks;
            }
            *slot == attacks
        })
    }
}

/// Attack lookup for one slider type (rook or bishop).
pub(crate) struct SliderAttacks {
    magics: [Magic; 64],
    table: Vec<Bitboard>,
}

impl SliderAttacks {
    pub(crate) fn rook() -> Self {
        Self::new(&ROOK_STEPS, &ROOK_MAGICS)
    }

    pub(crate) fn bishop() -> Self {
        Self::new(&BISHOP_STEPS, &BISHOP_MAGICS)
    }

    fn new(steps: &[Step; 4], magic_numbers: &[u64; 64]) -> Self {
        let mut magics = [Magic::default(); 64];
        let mut offset = 0;
        for (i, magic) in magics.iter_mut().enumerate() {
            *magic = Magic::new(
                Square::new_unchecked(i as u8),
                steps,
                magic_numbers[i],
                offset,
            );
            offset += magic.table_size();
        }

        let mut table = vec![Bitboard::EMPTY; offset];
        for (i, magic) in magics.iter().enumerate() {
            let sq = Square::new_unchecked(i as u8);
            assert!(magic.fill(sq, steps, &mut table), "bad magic for {sq}");
        }

        Self { magics, table }
    }

    /// Squares attacked from `sq` given the board occupancy (both colors).
    /// Includes the first blocker on each ray, whatever its color.
    #[inline(always)]
    pub(crate) fn attacks(&self, sq: Square, occupied: Bitboard) -> Bitboard {
        self.table[self.magics[sq.index() as usize].index(occupied)]
    }

    #[cfg(test)]
    pub(crate) fn table_len(&self) -> usize {
        self.table.len()
    }
}

/// Attacks from `sq` along each step direction, stopping at (and including)
/// the first occupied square. Slow; used to build tables and in tests.
pub(crate) fn slide(sq: Square, occupied: Bitboard, steps: &[Step; 4]) -> Bitboard {
    let mut attacks = Bitboard::EMPTY;
    for step in steps {
        let mut ray = Bitboard::from_square(sq);
        loop {
            ray = step(ray);
            attacks |= ray;
            if ray.is_empty() || !(ray & occupied).is_empty() {
                break;
            }
        }
    }
    attacks
}

/// Ray squares whose occupancy can change the attacks: everything except the
/// board edge at the end of each ray. Edges the piece stands on still count,
/// e.g. a rook on a1 cares about b1..g1 but not h1.
fn relevant_blockers(sq: Square, steps: &[Step; 4]) -> Bitboard {
    let own_rank = Bitboard::rank(sq.rank());
    let own_file = Bitboard::file(sq.file());
    let edges = ((Bitboard::RANK_1 | Bitboard::RANK_8) & !own_rank)
        | ((Bitboard::FILE_A | Bitboard::FILE_H) & !own_file);
    slide(sq, Bitboard::EMPTY, steps) & !edges
}

/// All subsets of `mask`, starting with the empty set (Carry-Rippler trick).
fn subsets(mask: Bitboard) -> impl Iterator<Item = Bitboard> {
    let mut subset = 0u64;
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        let current = subset;
        subset = subset.wrapping_sub(mask.0) & mask.0;
        done = subset == 0;
        Some(Bitboard(current))
    })
}

#[rustfmt::skip]
const ROOK_MAGICS: [u64; 64] = [
    0x0080_0012_2C80_4000, 0xA840_0040_1000_2004, 0x1080_0810_0080_2000, 0x8100_0408_1000_2100,
    0x0200_0200_2010_0804, 0x0500_0400_1228_0100, 0x0400_4A01_009C_1008, 0x2100_0052_8209_2100,
    0x2100_8000_8030_4000, 0x0001_0020_9040_0102, 0x0101_0020_0100_1040, 0x4000_8008_0010_0080,
    0x0020_8004_0008_0080, 0x010A_0010_4200_0408, 0x0446_0001_0804_0200, 0x8002_0001_0210_40A4,
    0x0100_8880_0040_1020, 0x0A40_0180_2000_4082, 0x12A0_0100_2012_4300, 0x8081_0100_2010_0009,
    0x4001_0100_1008_0004, 0x0400_8080_0400_0200, 0x0080_8400_0881_0210, 0x3140_5200_0B80_C421,
    0x4000_4001_8000_6092, 0x0110_0040_4000_2004, 0x4010_1000_8020_0085, 0x03C0_4202_0020_1008,
    0x0148_0004_0400_4020, 0xA002_0002_8004_0080, 0x0200_2164_0010_0882, 0xA002_0342_0000_9124,
    0x04C0_0080_2080_0040, 0x0860_2000_8080_4000, 0x8A05_0010_4100_2008, 0x05E0_8010_0080_0804,
    0x0402_2800_8280_0400, 0x1180_2004_0801_1040, 0x00A8_8821_0400_0210, 0x0116_2040_A200_0401,
    0x2080_0081_4002_8020, 0x0820_0040_1001_4024, 0x2201_0040_2009_0011, 0x2003_0010_0009_0021,
    0x0008_0080_0400_8008, 0x0006_0004_0009_0100, 0x0001_501A_0824_0081, 0x0020_B100_8042_0004,
    0x0040_2440_800D_0100, 0x0060_1000_2840_0040, 0x0000_4010_8022_0200, 0x0002_1000_0800_8280,
    0x0488_2080_4100_1002, 0x2022_0200_8004_0080, 0x8482_0208_1001_0400, 0x0080_1400_9C45_0200,
    0x4090_2080_1041_0202, 0x2046_0021_0040_8016, 0x1404_8008_1120_4202, 0x0051_0884_2010_0101,
    0x0181_0002_0800_1005, 0x0011_0004_0008_0201, 0x0008_1090_0A01_480C, 0x0080_4412_8041_08E2,
];

#[rustfmt::skip]
const BISHOP_MAGICS: [u64; 64] = [
    0x0408_0870_0400_4013, 0x8020_2821_0050_8020, 0x0008_8081_0200_8400, 0x008C_1052_0C18_0100,
    0x1501_1041_1010_2000, 0x0032_0210_8405_0400, 0x4014_0404_2288_0000, 0x0004_1049_0820_1041,
    0x0001_4408_0214_2428, 0x0148_0830_0102_0C20, 0x0502_1000_8200_5231, 0x0040_0404_0082_8400,
    0x4185_0202_1000_0080, 0x4008_0088_2008_0A00, 0x5005_8208_0188_0842, 0x8001_8441_0410_0220,
    0x0028_0021_2004_08C8, 0x0004_0208_8800_8400, 0x0040_8301_0400_8180, 0x0006_8028_0200_4000,
    0x1402_104C_0120_0103, 0x0001_0000_88A0_1000, 0x4004_1012_0084_0400, 0x0A80_3002_4114_1000,
    0x8408_0A00_0420_8800, 0x1801_08C4_1090_0100, 0x0080_4802_1404_2408, 0x8004_0801_1402_0508,
    0x0901_0804_0100_4000, 0x0208_0200_3020_8400, 0x0802_4081_0048_0820, 0x0042_0780_0030_8809,
    0x0058_A008_0010_0220, 0x0008_0808_1004_4122, 0xC020_4048_0410_0023, 0x0090_A020_2008_0080,
    0x0114_5100_4094_0040, 0x0830_1841_1002_0100, 0x0008_0084_9424_0204, 0x8011_0400_2801_0100,
    0x8002_02A0_8402_2000, 0x0404_8801_08A0_1000, 0x0000_2023_B004_0804, 0x0213_08A0_1801_0101,
    0x00C0_0212_0A00_0400, 0x1120_2044_0640_0020, 0x0010_0298_0040_0108, 0x0110_0200_6040_C304,
    0x8000_8290_3012_0200, 0x0001_0100_8221_0009, 0x0089_0094_0088_0841, 0x1026_2020_8424_0A00,
    0x0003_2440_0822_0400, 0x4020_2008_4148_4100, 0x2884_5022_0214_0000, 0x0008_0808_0050_4004,
    0x2032_0501_0082_2000, 0x0228_0100_4104_A040, 0x0138_2040_4064_1000, 0x8020_0081_A42A_0801,
    0x4001_0852_4010_8380, 0x2300_0020_2102_0C88, 0x0004_100A_C288_0600, 0x0040_0228_0901_009A,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zobrist::splitmix64;

    /// Trial-and-error search for a magic for `sq`.
    fn find_magic(sq: Square, steps: &[Step; 4], rng: &mut u64) -> u64 {
        let mut magic = Magic::new(sq, steps, 0, 0);
        let mut table = vec![Bitboard::EMPTY; magic.table_size()];
        loop {
            // Sparse random numbers make good candidates.
            magic.magic = splitmix64(rng) & splitmix64(rng) & splitmix64(rng);
            // Cheap filter: good magics spread the mask's bits into the top byte.
            if (magic.mask.0.wrapping_mul(magic.magic) >> 56).count_ones() < 6 {
                continue;
            }
            table.fill(Bitboard::EMPTY);
            if magic.fill(sq, steps, &mut table) {
                return magic.magic;
            }
        }
    }

    /// Regenerates the magic constants:
    /// `cargo test --release print_magics -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn print_magics() {
        let mut rng = 0x0123_4567_89AB_CDEF;
        for (name, steps) in [("ROOK", &ROOK_STEPS), ("BISHOP", &BISHOP_STEPS)] {
            println!("const {name}_MAGICS: [u64; 64] = [");
            for i in 0..64u8 {
                let magic = find_magic(Square::new_unchecked(i), steps, &mut rng);
                println!("    {magic:#018X},");
            }
            println!("];");
        }
    }

    #[test]
    fn find_magic_finds_valid_magics() {
        let mut rng = 1;
        for sq in [Square::A1, Square::E4, Square::H8] {
            for steps in [&ROOK_STEPS, &BISHOP_STEPS] {
                let magic = Magic::new(sq, steps, find_magic(sq, steps, &mut rng), 0);
                let mut table = vec![Bitboard::EMPTY; magic.table_size()];
                assert!(magic.fill(sq, steps, &mut table));
            }
        }
    }

    #[test]
    fn subsets_enumerates_every_subset_once() {
        let mask = Bitboard::from_squares(&[Square::A1, Square::D4, Square::H8]);
        let all: Vec<_> = subsets(mask).collect();
        assert_eq!(all.len(), 8);
        assert_eq!(all[0], Bitboard::EMPTY);
        assert!(all.iter().all(|&s| (s & !mask).is_empty()));
        let mut raw: Vec<u64> = all.iter().map(|b| b.0).collect();
        raw.sort();
        raw.dedup();
        assert_eq!(raw.len(), 8);
    }

    #[test]
    fn relevant_blockers_exclude_ray_ends() {
        // Rook on a1: a2..a7 and b1..g1.
        let mask = relevant_blockers(Square::A1, &ROOK_STEPS);
        assert_eq!(mask.count(), 12);
        assert!(!mask.contains(Square::A8) && !mask.contains(Square::H1));

        // Rook on e4: 10 relevant squares; bishop on e4: 9.
        assert_eq!(relevant_blockers(Square::E4, &ROOK_STEPS).count(), 10);
        assert_eq!(relevant_blockers(Square::E4, &BISHOP_STEPS).count(), 9);
    }
}

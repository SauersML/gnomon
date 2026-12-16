//! Synthetic PLINK 1 cohorts and score files for `compare.py`, from the standard library alone:
//! `rustc -O fixture.rs`.
//!
//!   fixture cohort PREFIX PEOPLE ROWS LOW HIGH   minor allele frequencies log-uniform in LOW..HIGH
//!   fixture panel PREFIX OUT SCORES ROWS         one native table, every score on ROWS even rows
//!   fixture catalog PREFIX DIR SCORES MAX        one PGS Catalog file a score, 10..MAX rows each
//!
//! Allele 1 is the minor allele and allele 2 the reference, as PLINK 2 writes a `.bed`, so most
//! calls of a rare variant are code 11. Up to 2% of a row's calls are missing.
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Write};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }
    fn weight(&mut self) -> String {
        let size = 10f64.powf(self.unit() * 4.0 - 6.0);
        format!("{:.*e}", 3 + self.below(5), if self.next() % 2 == 0 { size } else { -size })
    }
}

fn create(path: &str) -> BufWriter<File> {
    BufWriter::with_capacity(1 << 22, File::create(path).unwrap_or_else(|e| panic!("{path}: {e}")))
}

/// Row `r` of every cohort of `rows` rows: chromosome, position, allele 1, allele 2.
fn site(r: usize, rows: usize) -> (usize, usize, char, char) {
    let per = rows.div_ceil(22);
    let mut rng = Rng(r as u64 * 0x9e37_79b9 + 0x1234_5678_9abc);
    let first = rng.below(4);
    let second = (first + 1 + rng.below(3)) % 4;
    let bases = ['A', 'C', 'G', 'T'];
    (r / per + 1, 10_000 + (r % per) * 97, bases[first], bases[second])
}

fn cohort(prefix: &str, people: usize, rows: usize, low: f64, high: f64) {
    let mut fam = create(&format!("{prefix}.fam"));
    for p in 0..people {
        writeln!(fam, "F{p} I{p} 0 0 0 -9").unwrap();
    }
    let mut bim = create(&format!("{prefix}.bim"));
    for r in 0..rows {
        let (chrom, pos, a1, a2) = site(r, rows);
        writeln!(bim, "{chrom}\trs{r}\t0\t{pos}\t{a1}\t{a2}").unwrap();
    }
    // Rows are rotations of a pool of independent ones, so a large file costs a copy a row.
    let mut rng = Rng(20_261_215);
    let width = people.div_ceil(4);
    let pool: Vec<Vec<u8>> = (0..256)
        .map(|_| {
            let frequency = low * (high / low).powf(rng.unit());
            let absent = 0.02 * rng.unit() * rng.unit();
            let mut row = vec![0u8; width];
            for byte in &mut row {
                for slot in 0..4 {
                    let minor = (rng.unit() < frequency) as u8 + (rng.unit() < frequency) as u8;
                    let code = if rng.unit() < absent { 1 } else { [3u8, 2, 0][minor as usize] };
                    *byte |= code << (2 * slot);
                }
            }
            row
        })
        .collect();
    let used = if people % 4 == 0 { 0xff } else { (1u8 << (2 * (people % 4))) - 1 };
    let mut bed = create(&format!("{prefix}.bed"));
    bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    let mut row = vec![0u8; width];
    for _ in 0..rows {
        row.copy_from_slice(&pool[rng.below(256)]);
        row.rotate_left(rng.below(width));
        row[width - 1] &= used;
        bed.write_all(&row).unwrap();
    }
}

fn rows_of(prefix: &str) -> usize {
    let bim = std::fs::read(format!("{prefix}.bim")).unwrap();
    bim.iter().filter(|&&b| b == b'\n').count()
}

fn alleles(rng: &mut Rng, a1: char, a2: char) -> (char, char) {
    if rng.next() % 2 == 0 { (a1, a2) } else { (a2, a1) }
}

fn panel(prefix: &str, out: &str, scores: usize, wanted: usize) {
    let rows = rows_of(prefix);
    let mut rng = Rng(77);
    let mut file = create(out);
    write!(file, "variant_id\teffect_allele\tother_allele").unwrap();
    for s in 0..scores {
        write!(file, "\tS{s:05}").unwrap();
    }
    writeln!(file).unwrap();
    for i in 0..wanted.min(rows) {
        let (chrom, pos, a1, a2) = site((i as u128 * rows as u128 / wanted.min(rows) as u128) as usize, rows);
        let (effect, other) = alleles(&mut rng, a1, a2);
        write!(file, "{chrom}:{pos}\t{effect}\t{other}").unwrap();
        for _ in 0..scores {
            write!(file, "\t{}", rng.weight()).unwrap();
        }
        writeln!(file).unwrap();
    }
}

fn catalog(prefix: &str, dir: &str, scores: usize, most: usize) {
    let rows = rows_of(prefix);
    create_dir_all(dir).unwrap();
    let mut rng = Rng(99);
    let mut entries = 0usize;
    for s in 0..scores {
        let wanted = (10.0 * (most as f64 / 10.0).powf(rng.unit())) as usize;
        let mut file = create(&format!("{dir}/C{s:05}.txt"));
        writeln!(file, "#pgs_id=C{s:05}\n#genome_build=GRCh38").unwrap();
        writeln!(file, "chr_name\tchr_position\teffect_allele\tother_allele\teffect_weight").unwrap();
        let step = rows as f64 / wanted as f64;
        for i in 0..wanted {
            let at = ((i as f64 + rng.unit()) * step) as usize;
            let (chrom, pos, a1, a2) = site(at.min(rows - 1), rows);
            let (effect, other) = alleles(&mut rng, a1, a2);
            writeln!(file, "{chrom}\t{pos}\t{effect}\t{other}\t{}", rng.weight()).unwrap();
        }
        entries += wanted;
    }
    println!("catalog: {scores} scores, {entries} weights");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize| args[i].parse::<usize>().unwrap();
    match args[0].as_str() {
        "cohort" => cohort(&args[1], number(2), number(3), args[4].parse().unwrap(), args[5].parse().unwrap()),
        "panel" => panel(&args[1], &args[2], number(3), number(4)),
        "catalog" => catalog(&args[1], &args[2], number(3), number(4)),
        other => panic!("unknown command {other}"),
    }
}

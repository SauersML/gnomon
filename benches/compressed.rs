//! What `compressed.py` needs beside gnomon: the files whose scoring it times, and the least that any
//! program which reads them must do, which is to inflate every block.
//!
//!     compressed make DIR RECORDS DOSED_RECORDS
//!     compressed inflate FILE THREADS check|trust
//!
//! `make` writes calls of 3,200 people as `calls.vcf.gz` and `calls.bcf`, calls with dosages as
//! `doses.vcf.gz` and `doses.bcf`, and for each pair a score with a weight for every record and one for
//! every fiftieth. The same arguments give the same bytes. `inflate` holds each block to its checksum, or
//! trusts it.

use libdeflater::{CompressionLvl, Compressor, Decompressor, crc32};
use memmap2::Mmap;
use rayon::prelude::*;
use std::error::Error;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const PEOPLE: usize = 3200;
const CHROMOSOMES: usize = 22;
/// Records made at once by one thread.
const TOGETHER: usize = 250;
/// Every so many records, one has another ALT at the position of the one ahead of it.
const SHARED: usize = 33;
const FEW: usize = 50;
/// The most bytes that BGZF writers put into a block.
const BLOCK: usize = 65_280;
const END: [u8; 28] = [
    0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 0xff, 6, 0, b'B', b'C', 2, 0, 0x1b, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

fn main() -> Result<(), Box<dyn Error>> {
    // Cargo adds a word of its own.
    let words: Vec<String> = std::env::args().skip(1).filter(|word| word != "--bench").collect();
    match &words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["make", dir, calls, doses] => {
            make(&Path::new(dir).join("calls"), calls.parse()?, false)?;
            make(&Path::new(dir).join("doses"), doses.parse()?, true)
        }
        ["inflate", file, threads, check @ ("check" | "trust")] => inflate(file, threads.parse()?, *check == "check"),
        _ => Err("compressed make DIR RECORDS DOSED_RECORDS | compressed inflate FILE THREADS check|trust".into()),
    }
}

/// A well-mixed number for each `seed`.
fn mixed(seed: u64) -> u64 {
    let mut mixed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    mixed = (mixed ^ mixed >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ mixed >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ mixed >> 31
}

struct Record {
    chromosome: usize,
    position: usize,
    reference: char,
    alternate: char,
}

impl Record {
    /// Record number `at` of `records`.
    fn new(at: usize, records: usize) -> Self {
        let each = records.div_ceil(CHROMOSOMES);
        let second = at % SHARED == SHARED - 1 && !at.is_multiple_of(each);
        let site = at - usize::from(second);
        let draw = mixed(site as u64) as usize;
        let base = |step: usize| ['A', 'C', 'G', 'T'][(draw % 4 + step) % 4];
        Self {
            chromosome: 1 + site / each,
            position: 10_000 + 150 * (site % each) + draw / 4 % 100,
            reference: base(0),
            alternate: base(1 + (draw / 400 + usize::from(second)) % 3),
        }
    }
}

/// Everyone's two alleles and hundredths of a copy, for record number `at`. Most ALTs are rare.
fn draw(at: usize, people: &mut Vec<([u8; 2], u8)>) {
    let mut seed = mixed(!(at as u64));
    let share = (seed >> 11) as f64 / (1u64 << 53) as f64;
    let below = (share.powi(3) / 2.0 * f64::from(u32::MAX)) as u32;
    people.clear();
    people.extend((0..PEOPLE).map(|_| {
        seed = seed.wrapping_add(1);
        let (first, second) = (mixed(seed), mixed(seed ^ 1 << 63));
        let alleles = [first as u32, (first >> 32) as u32].map(|allele| u8::from(allele < below));
        // One dosage in four is not certain.
        let off = if second % 4 == 0 { (second >> 8) as i32 % 25 } else { 0 };
        let copies = 100 * i32::from(alleles[0] + alleles[1]);
        let doubted = if second >> 63 == 0 { copies + off.abs() } else { copies - off.abs() };
        (alleles, doubted.clamp(0, 200) as u8)
    }));
}

fn vcf_row(at: usize, records: usize, dosed: bool, people: &[([u8; 2], u8)], out: &mut Vec<u8>) {
    let Record { chromosome, position, reference, alternate } = Record::new(at, records);
    let format = if dosed { "GT:DS" } else { "GT" };
    out.extend(format!("{chromosome}\t{position}\t.\t{reference}\t{alternate}\t.\tPASS\t.\t{format}").bytes());
    for &([first, second], hundredths) in people {
        out.extend([b'\t', b'0' + first, b'|', b'0' + second]);
        if dosed {
            out.extend([b':', b'0' + hundredths / 100, b'.', b'0' + hundredths / 10 % 10, b'0' + hundredths % 10]);
        }
    }
    out.push(b'\n');
}

fn bcf_row(at: usize, records: usize, dosed: bool, people: &[([u8; 2], u8)], out: &mut Vec<u8>) {
    let Record { chromosome, position, reference, alternate } = Record::new(at, records);
    let mut site = Vec::new();
    for number in [chromosome as i32 - 1, position as i32 - 1, 1] {
        site.extend(number.to_le_bytes());
    }
    // No QUAL, no INFO, two alleles, and one or two FORMAT fields.
    site.extend(0x7f80_0001u32.to_le_bytes());
    site.extend([0, 0, 2, 0]);
    site.extend((PEOPLE as u32 | (1 + u32::from(dosed)) << 24).to_le_bytes());
    // The ID and the alleles are strings of one byte, and the FILTER is the header's first word.
    site.extend([0x17, b'.', 0x17, reference as u8, 0x17, alternate as u8, 0x11, 0]);
    let calls = 3 + 2 * PEOPLE + if dosed { 3 + 4 * PEOPLE } else { 0 };
    out.extend((site.len() as u32).to_le_bytes());
    out.extend((calls as u32).to_le_bytes());
    out.extend(site);
    out.extend([0x11, 1, 0x21]);
    out.extend(people.iter().flat_map(|&([first, second], _)| [2 * first + 2, 2 * second + 3]));
    if dosed {
        out.extend([0x11, 2, 0x15]);
        out.extend(people.iter().flat_map(|&(_, hundredths)| (f32::from(hundredths) / 100.0).to_le_bytes()));
    }
}

/// Writes `records` as a VCF and a BCF at `path`, and their scores.
fn make(path: &Path, records: usize, dosed: bool) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(path.parent().ok_or("no directory")?)?;
    let mut header = String::from("##fileformat=VCFv4.2\n##FILTER=<ID=PASS,Description=\"All filters passed\">\n");
    (1..=CHROMOSOMES).try_for_each(|chromosome| writeln!(header, "##contig=<ID={chromosome}>"))?;
    header += "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n";
    header += "##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Copies of the ALT\">\n";
    header += "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT";
    (0..PEOPLE).try_for_each(|person| write!(header, "\tS{person:04}"))?;
    header.push('\n');
    let mut typed = b"BCF\x02\x02".to_vec();
    typed.extend((header.len() as u32 + 1).to_le_bytes());
    typed.extend(header.bytes().chain([0]));
    let row = [vcf_row, bcf_row];
    let mut files = Vec::new();
    for (extension, header) in [("vcf.gz", header.as_bytes()), ("bcf", &typed[..])] {
        let mut file = BufWriter::new(File::create(path.with_extension(extension))?);
        file.write_all(&compress(header))?;
        files.push(file);
    }
    let parts: Vec<usize> = (0..records).step_by(TOGETHER).collect();
    for parts in parts.chunks(4 * rayon::current_num_threads()) {
        let made: Vec<[Vec<u8>; 2]> = parts
            .par_iter()
            .map(|&start| {
                let (mut people, mut texts) = (Vec::new(), [Vec::new(), Vec::new()]);
                for at in start..records.min(start + TOGETHER) {
                    draw(at, &mut people);
                    texts.iter_mut().zip(row).for_each(|(text, row)| row(at, records, dosed, &people, text));
                }
                texts.map(|text| compress(&text))
            })
            .collect();
        for made in made {
            files.iter_mut().zip(made).try_for_each(|(file, made)| file.write_all(&made))?;
        }
    }
    files.iter_mut().try_for_each(|file| file.write_all(&END).and_then(|()| file.flush()))?;
    for (name, step) in [("all", 1), ("few", FEW)] {
        let mut score = String::from("variant_id\teffect_allele\tother_allele\tSCORE\n");
        for at in (0..records).step_by(step) {
            let Record { chromosome, position, reference, alternate } = Record::new(at, records);
            let draw = mixed(at as u64 ^ 1 << 40);
            // Some weights are of the REF.
            let (effect, other) = if draw % 4 == 0 { (reference, alternate) } else { (alternate, reference) };
            let weight = (draw >> 8) % 1_000_000;
            let sign = if draw >> 7 & 1 == 0 { "" } else { "-" };
            writeln!(score, "{chromosome}:{position}\t{effect}\t{other}\t{sign}0.{weight:06}")?;
        }
        fs::write(path.with_extension(format!("{name}.tsv")), score)?;
    }
    Ok(())
}

/// `text` as BGZF blocks.
fn compress(text: &[u8]) -> Vec<u8> {
    let mut compressor = Compressor::new(CompressionLvl::default());
    let mut out = Vec::new();
    for text in text.chunks(BLOCK) {
        let start = out.len();
        out.extend(&END[..18]);
        out.resize(start + 18 + compressor.deflate_compress_bound(text.len()), 0);
        let len = compressor.deflate_compress(text, &mut out[start + 18..]).expect("there is room for it");
        out.truncate(start + 18 + len);
        out.extend(crc32(text).to_le_bytes());
        out.extend((text.len() as u32).to_le_bytes());
        let last = (out.len() - start - 1) as u16;
        out[start + 16..start + 18].copy_from_slice(&last.to_le_bytes());
    }
    out
}

/// Inflates every block of `file` on `threads` threads and says how many bytes there are.
fn inflate(file: &str, threads: usize, check: bool) -> Result<(), Box<dyn Error>> {
    // SAFETY: nothing writes to the file while this runs.
    let file = unsafe { Mmap::map(&File::open(file)?)? };
    let mut starts = Vec::new();
    let mut at = 0;
    while at < file.len() {
        if file[at..at + 4] != END[..4] || file[at + 10..at + 16] != END[10..16] {
            return Err(format!("no BGZF block at byte {at}").into());
        }
        starts.push(at);
        at += 1 + usize::from(u16::from_le_bytes([file[at + 16], file[at + 17]]));
    }
    starts.push(at);
    let (next, bytes) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let (mut decompressor, mut data) = (Decompressor::new(), vec![0; 1 << 16]);
                while let Some(&[start, end]) = starts.windows(2).nth(next.fetch_add(1, Ordering::Relaxed)) {
                    let (block, sums) = file[start..end].split_at(end - start - 8);
                    let len = decompressor.deflate_decompress(&block[18..], &mut data).expect("a whole block");
                    assert!(!check || crc32(&data[..len]).to_le_bytes() == sums[..4], "a damaged block");
                    bytes.fetch_add(len, Ordering::Relaxed);
                }
            });
        }
    });
    println!("{} bytes", bytes.into_inner());
    Ok(())
}

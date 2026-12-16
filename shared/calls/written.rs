//! Files of every kind with the records of a VCF's text, for tests.

use crate::reader::bgzf::compress;
use std::path::{Path, PathBuf};

/// Writes `text` to `<stem>.vcf` and the same records as BGZF BCF to `<stem>.bcf`.
pub(crate) fn write_vcf_and_bcf(dir: &Path, stem: &str, text: &str) -> (PathBuf, PathBuf) {
    let [vcf, bcf] = ["vcf", "bcf"].map(|kind| dir.join(format!("{stem}.{kind}")));
    std::fs::write(&vcf, text).expect("write vcf");
    std::fs::write(&bcf, compress(&bcf_bytes(text), 1 << 15)).expect("write bcf");
    (vcf, bcf)
}

/// Writes `text` as a plain VCF, as a BGZF VCF in small blocks and as a BCF.
pub(crate) fn cohort_files(dir: &Path, text: &str) -> [PathBuf; 3] {
    let (vcf, bcf) = write_vcf_and_bcf(dir, "cohort", text);
    let bgzf = dir.join("cohort.vcf.gz");
    std::fs::write(&bgzf, compress(text.as_bytes(), 64)).expect("write bgzf vcf");
    [vcf, bgzf, bcf]
}

/// One value of a FORMAT vector.
#[derive(Clone, Copy)]
enum Slot {
    Value(f64),
    Missing,
    /// Where a person has fewer values than the widest.
    End,
}

/// `slots` as typed values: type code 1, 2 or 3 for integers, 5 for floats.
fn slot_bytes(ty: u8, slots: &[Slot]) -> Vec<u8> {
    let mut out = Vec::new();
    for &slot in slots {
        if ty == 5 {
            let bits = match slot {
                Slot::Value(value) => (value as f32).to_bits(),
                Slot::Missing => 0x7f80_0001,
                Slot::End => 0x7f80_0002,
            };
            out.extend_from_slice(&bits.to_le_bytes());
        } else {
            let size = 1usize << (ty - 1);
            let least = -(1i64 << (8 * size - 1));
            let value = match slot {
                Slot::Value(value) => value as i64,
                Slot::Missing => least,
                Slot::End => least + 1,
            };
            out.extend_from_slice(&value.to_le_bytes()[..size]);
        }
    }
    out
}

/// `text`, a VCF with no INFO but END, as uncompressed BCF. noodles writes neither a genotype of `.`
/// nor, beside one of three alleles, a genotype of two.
pub(crate) fn bcf_bytes(text: &str) -> Vec<u8> {
    let names = text.find("\n#CHROM").expect("column names") + 1;
    let (header, rows) = text.split_at(names + text[names..].find('\n').expect("a whole line") + 1);
    let (mut contigs, mut strings, mut floats) = (Vec::new(), vec!["PASS"], Vec::new());
    for line in header.lines() {
        let Some((kind, definition)) = line.split_once("=<ID=") else {
            continue;
        };
        let id = definition.split([',', '>']).next().expect("an ID");
        let ids = match kind {
            "##contig" => &mut contigs,
            "##FILTER" | "##INFO" | "##FORMAT" => &mut strings,
            _ => continue,
        };
        if !ids.contains(&id) {
            ids.push(id);
        }
        if definition.contains("Type=Float") {
            floats.push(id);
        }
    }
    let index = |ids: &[&str], id: &str| {
        let place = ids.iter().position(|&known| known == id);
        u8::try_from(place.unwrap_or_else(|| panic!("{id} is not in the header"))).expect("a small header")
    };
    let mut out = b"BCF\x02\x02".to_vec();
    out.extend_from_slice(&(header.len() as u32 + 1).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.push(0);
    for row in rows.lines() {
        let columns: Vec<&str> = row.split('\t').collect();
        let [chromosome, position, id, reference, alternates, quality, filter, info, format, samples @ ..] = &columns[..]
        else {
            panic!("a record without samples: {row}")
        };
        let position: i32 = position.parse().expect("a position");
        let end: Option<i32> = info.strip_prefix("END=").map(|end| end.parse().expect("a position"));
        assert!(end.is_some() || *info == ".", "{row}");
        let alleles: Vec<&str> =
            std::iter::once(*reference).chain(alternates.split(',').filter(|&allele| allele != ".")).collect();
        let keys: Vec<&str> = format.split(':').collect();
        let mut site = Vec::new();
        let length = end.map_or(reference.len() as i32, |end| end - position + 1);
        for number in [i32::from(index(&contigs, chromosome)), position - 1, length] {
            site.extend_from_slice(&number.to_le_bytes());
        }
        site.extend_from_slice(&quality.parse().map_or(0x7f80_0001, f32::to_bits).to_le_bytes());
        site.extend_from_slice(&u16::from(end.is_some()).to_le_bytes());
        site.extend_from_slice(&(alleles.len() as u16).to_le_bytes());
        site.extend_from_slice(&(samples.len() as u32 | (keys.len() as u32) << 24).to_le_bytes());
        for value in std::iter::once(*id).chain(alleles) {
            if value.len() < 15 {
                site.push((value.len() as u8) << 4 | 7);
            } else {
                site.extend_from_slice(&[0xf7, 0x13]);
                site.extend_from_slice(&(value.len() as i32).to_le_bytes());
            }
            site.extend_from_slice(value.as_bytes());
        }
        if *filter == "." {
            site.push(0x00);
        } else {
            let filters: Vec<u8> = filter.split(';').map(|filter| index(&strings, filter)).collect();
            site.push((filters.len() as u8) << 4 | 1);
            site.extend_from_slice(&filters);
        }
        if let Some(end) = end {
            site.extend_from_slice(&[0x11, index(&strings, "END"), 0x13]);
            site.extend_from_slice(&end.to_le_bytes());
        }
        let mut calls = Vec::new();
        for (place, &name) in keys.iter().enumerate() {
            let values = |sample: &&str| -> Vec<Slot> {
                let value = sample.split(':').nth(place).unwrap_or(".");
                if name != "GT" {
                    return value.split(',').map(|value| value.parse().map_or(Slot::Missing, Slot::Value)).collect();
                }
                // An allele is stored as twice its number plus two, and one more after a `|`, which may
                // stand ahead of the first as well.
                let mut phased = if value.starts_with('|') { 1.0 } else { 0.0 };
                let alleles = value.trim_start_matches(['/', '|']).split_inclusive(['/', '|']).map(|allele| {
                    let number = allele.trim_end_matches(['/', '|']).parse::<f64>();
                    let stored = number.map_or(0.0, |number| 2.0 * number + 2.0) + phased;
                    phased = if allele.ends_with('|') { 1.0 } else { 0.0 };
                    Slot::Value(stored)
                });
                alleles.collect()
            };
            let people: Vec<Vec<Slot>> = samples.iter().map(values).collect();
            let width = people.iter().map(Vec::len).max().unwrap_or(0);
            let mut slots = Vec::new();
            for mut person in people {
                person.resize(width, Slot::End);
                slots.extend(person);
            }
            let most = slots.iter().fold(0.0, |most: f64, slot| if let Slot::Value(value) = slot { most.max(*value) } else { most });
            let ty = match most {
                _ if floats.contains(&name) => 5,
                ..128.0 => 1,
                ..32768.0 => 2,
                _ => 3,
            };
            calls.extend_from_slice(&[0x11, index(&strings, name), (width as u8) << 4 | ty]);
            calls.extend_from_slice(&slot_bytes(ty, &slots));
        }
        out.extend_from_slice(&(site.len() as u32).to_le_bytes());
        out.extend_from_slice(&(calls.len() as u32).to_le_bytes());
        out.extend_from_slice(&site);
        out.extend_from_slice(&calls);
    }
    out
}

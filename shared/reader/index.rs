//! Tabix (`.tbi`) and CSI (`.csi`) indexes of position-sorted BGZF files.
//!
//! An index files every record under the smallest bin that holds its whole span, keeps where each
//! bin's records lie in the file, and says where the first record over a window starts. A caller
//! here asks for the records that start at given positions or reach over them, as a gVCF's blocks
//! do. In a sorted file they lie together: from the first record over the position's window on, and
//! ahead of every record of a bin that begins past it. Two searches per window therefore give the
//! one stretch of the file that holds them.
//!
//! A `.csi` keeps such an offset for each bin. It must be that of the first record over the bin's
//! first window, as htslib writes it. With the first record filed in the bin instead, a long block
//! that is filed in a wider one could be missed.

use super::bgzf;
use super::object::Object;
use super::VariantFormat;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// A place in a BGZF file: a block's offset, and an offset in the data it inflates to. In text
/// that is not compressed, every byte is a block of its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Place {
    pub(crate) block: u64,
    pub(crate) within: usize,
}

impl Place {
    fn of(virtual_offset: u64) -> Self {
        Self {
            block: virtual_offset >> 16,
            within: (virtual_offset & 0xffff) as usize,
        }
    }
}

/// The index of one file.
#[derive(Debug)]
pub(crate) struct Index {
    /// The sequence names a tabix header gives, in the order of `sequences`. A BCF's index has
    /// none: its sequences are numbered as the BCF header numbers its contigs.
    names: Option<Vec<String>>,
    sequences: Vec<Sequence>,
    /// Bases a window holds, as a power of two.
    window_shift: u32,
}

/// Where the records of one sequence lie.
#[derive(Debug, Default)]
struct Sequence {
    /// Windows, ascending, with where the first record over each starts. No record over a window
    /// after one of them starts ahead of that one's.
    overlaps: Vec<(u64, u64)>,
    /// Each bin's first window, ascending, with where the records of every bin from it on start.
    starts: Vec<(u64, u64)>,
    /// Where the last record ends.
    end: u64,
}

impl Sequence {
    /// The stretch of the file that holds every record over `window`, if any can.
    fn stretch(&self, window: u64) -> Option<Range<u64>> {
        let known = self.overlaps.partition_point(|&(first, _)| first <= window);
        let start = match known.checked_sub(1) {
            Some(last) => self.overlaps[last].1,
            None => self.starts.first()?.1,
        };
        let past = self.starts.partition_point(|&(first, _)| first <= window);
        let end = self.starts.get(past).map_or(self.end, |&(_, start)| start);
        (start < end).then_some(start..end)
    }
}

/// The first window that `bin` holds in an index of `depth` levels under its first bin, or `None`
/// for a number past the last bin, under which an index keeps counts.
fn first_window(bin: u64, depth: u32) -> Option<u64> {
    // Level `l` holds 8^l bins, the first numbered (8^l - 1) / 7.
    let first_bin = |level: u32| ((1u64 << (3 * level)) - 1) / 7;
    if bin >= first_bin(depth + 1) {
        return None;
    }
    let level = (0..=depth).rev().find(|&level| first_bin(level) <= bin)?;
    Some((bin - first_bin(level)) << (3 * (depth - level)))
}

impl Index {
    /// The index beside the `format` file at `path`, with where it was read: a `.tbi`, which only
    /// a VCF has, or a `.csi`. `None` when there is none, or a web address carries a query, which
    /// names one file only.
    pub(crate) fn beside(path: &Path, format: VariantFormat) -> Option<(PathBuf, io::Result<Self>)> {
        let location = path.to_str()?;
        let remote = location.contains("://");
        if remote && location.contains('?') {
            return None;
        }
        let extensions: &[&str] = match format {
            VariantFormat::Vcf => &[".tbi", ".csi"],
            VariantFormat::Bcf => &[".csi"],
        };
        extensions.iter().find_map(|extension| {
            let index = PathBuf::from(format!("{location}{extension}"));
            if !remote && !index.is_file() {
                return None;
            }
            // A remote index that cannot be opened is taken as absent, as servers answer an
            // object that is not there in more than one way.
            match Object::read_whole(&index) {
                Ok(bytes) => {
                    let parsed = Self::parse(&bytes);
                    Some((index, parsed))
                }
                Err(_) if remote => None,
                Err(err) => Some((index, Err(io::Error::other(err)))),
            }
        })
    }

    /// Reads the bytes of a `.tbi` or `.csi` file.
    pub(crate) fn parse(file: &[u8]) -> io::Result<Self> {
        let data = bgzf::inflate_all(file)?;
        let mut fields = Fields(&data);
        match fields.take(4)? {
            b"TBI\x01" => {
                let sequences = fields.count()?;
                let names = tabix_names(&mut fields, sequences)?;
                Self::read_sequences(&mut fields, sequences, Some(names), 14, 5, true)
            }
            b"CSI\x01" => {
                let (window_shift, depth) = (fields.u32()?, fields.u32()?);
                if window_shift >= 32 || depth > 9 {
                    return Err(malformed());
                }
                let auxiliary = fields.count()?;
                let mut auxiliary = Fields(fields.take(auxiliary)?);
                let sequences = fields.count()?;
                let names = if auxiliary.0.is_empty() {
                    None
                } else {
                    Some(tabix_names(&mut auxiliary, sequences)?)
                };
                Self::read_sequences(&mut fields, sequences, names, window_shift, depth, false)
            }
            _ => Err(malformed()),
        }
    }

    fn read_sequences(
        fields: &mut Fields<'_>,
        sequences: usize,
        names: Option<Vec<String>>,
        window_shift: u32,
        depth: u32,
        tabix: bool,
    ) -> io::Result<Self> {
        let mut read = Vec::new();
        for _ in 0..sequences {
            let mut sequence = Sequence::default();
            for _ in 0..fields.count()? {
                let window = first_window(u64::from(fields.u32()?), depth);
                // A CSI index says of each bin where the first record over its first window starts.
                let overlap = if tabix { 0 } else { fields.u64()? };
                let mut records: Option<Range<u64>> = None;
                for _ in 0..fields.count()? {
                    let (start, end) = (fields.u64()?, fields.u64()?);
                    let held = records.unwrap_or(start..end);
                    records = Some(held.start.min(start)..held.end.max(end));
                }
                if let (Some(window), Some(records)) = (window, records) {
                    sequence.overlaps.push((window, overlap));
                    sequence.starts.push((window, records.start));
                    sequence.end = sequence.end.max(records.end);
                }
            }
            if tabix {
                sequence.overlaps.clear();
                for window in 0..fields.count()? {
                    sequence.overlaps.push((window as u64, fields.u64()?));
                }
            }
            // An index writes 0 where it knows of no record.
            sequence.overlaps.retain(|&(_, start)| start > 0);
            sequence.overlaps.sort_unstable();
            sequence.starts.sort_unstable();
            let mut earliest = u64::MAX;
            for (_, start) in sequence.starts.iter_mut().rev() {
                earliest = earliest.min(*start);
                *start = earliest;
            }
            read.push(sequence);
        }
        Ok(Self {
            names,
            sequences: read,
            window_shift,
        })
    }

    /// Where the last record the index knows ends.
    pub(crate) fn end(&self) -> Place {
        let end = self.sequences.iter().map(|sequence| sequence.end).max();
        Place::of(end.unwrap_or(0))
    }

    /// Whether the index knows its file up to its end: past its last record, `object` holds only
    /// blocks without data, down to its last byte. An index of another file, or of this one when
    /// it was shorter or longer, does not.
    pub(crate) fn covers(&self, object: &Object) -> io::Result<bool> {
        // The rest of the block of data that the last record ends in, and the empty blocks.
        const LONGEST_TAIL: u64 = 2 * bgzf::MAX_DATA_LEN as u64;
        let end = self.end();
        let Some(tail) = object
            .len()
            .and_then(|len| len.checked_sub(end.block))
            .filter(|&tail| tail > 0 && tail <= LONGEST_TAIL)
        else {
            return Ok(false);
        };
        let mut bytes = vec![0u8; tail as usize];
        object.read_at(end.block, &mut bytes)?;
        let mut rest = &bytes[..];
        let mut known = end.within;
        while !rest.is_empty() {
            let block = bgzf::block_len(rest).and_then(|len| rest.get(..len));
            if block.and_then(bgzf::data_len) != Some(known) {
                return Ok(false);
            }
            rest = &rest[block.map_or(0, <[u8]>::len)..];
            // Past the last record, no block holds data; the file's last must be such a block.
            if rest.is_empty() && known > 0 {
                return Ok(false);
            }
            known = 0;
        }
        Ok(true)
    }

    /// The name of sequence `number`: that of the tabix header, or of the BCF's contig, which `contig` gives.
    fn name<'n>(&'n self, number: usize, contig: &impl Fn(usize) -> Option<&'n str>) -> Option<&'n str> {
        match &self.names {
            Some(names) => names.get(number).map(String::as_str),
            None => contig(number),
        }
    }

    /// The sequences that the file has records of. `contig` names a BCF's contigs by number.
    pub(crate) fn sequences<'n>(&'n self, contig: impl Fn(usize) -> Option<&'n str>) -> Vec<String> {
        let held = self.sequences.iter().enumerate().filter(|(_, sequence)| sequence.end > 0);
        held.filter_map(|(number, _)| self.name(number, &contig)).map(str::to_string).collect()
    }

    /// The stretches of the file that hold every wanted record, ascending and disjoint, no two in
    /// one block. `contig` names a BCF's contigs by number, and `positions` gives the 1-based
    /// positions of a sequence, ascending: the records that start at one or reach over it are wanted.
    pub(crate) fn stretches<'n, 'p>(
        &'n self,
        contig: impl Fn(usize) -> Option<&'n str>,
        positions: impl Fn(&str) -> &'p [u32],
    ) -> Vec<Range<Place>> {
        let mut stretches: Vec<Range<u64>> = Vec::new();
        for (number, sequence) in self.sequences.iter().enumerate() {
            let wanted = self.name(number, &contig).map_or(&[][..], &positions);
            let window = |position: u32| (u64::from(position).saturating_sub(1)) >> self.window_shift;
            for group in wanted.chunk_by(|&a, &b| window(a) == window(b)) {
                stretches.extend(sequence.stretch(window(group[0])));
            }
        }
        stretches.sort_unstable_by_key(|stretch| stretch.start);
        join(stretches.into_iter().map(|stretch| Place::of(stretch.start)..Place::of(stretch.end)))
    }
}

/// `stretches`, which ascend, with those that meet in a block made one.
pub(crate) fn join(stretches: impl IntoIterator<Item = Range<Place>>) -> Vec<Range<Place>> {
    let mut joined: Vec<Range<Place>> = Vec::new();
    for stretch in stretches {
        match joined.last_mut() {
            Some(last) if stretch.start.block <= last.end.block => last.end = last.end.max(stretch.end),
            _ => joined.push(stretch),
        }
    }
    joined
}

/// The sequence names of a tabix header, which follow its column numbers. Only the header of a
/// VCF's index is read: another kind of file, or a column layout of the user's own, would give
/// its positions another meaning.
fn tabix_names(fields: &mut Fields<'_>, sequences: usize) -> io::Result<Vec<String>> {
    const VCF: u32 = 2;
    if fields.u32()? != VCF {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "it does not index a VCF"));
    }
    // The sequence, begin and end columns, the comment character and the lines to skip.
    fields.take(5 * 4)?;
    let len = fields.count()?;
    // Each name ends with a NUL.
    let text = fields.take(len)?;
    let names: Vec<String> = text
        .strip_suffix(b"\0")
        .map(|text| text.split(|&byte| byte == 0).map(|name| String::from_utf8_lossy(name).into_owned()).collect())
        .unwrap_or_default();
    if names.len() != sequences {
        return Err(malformed());
    }
    Ok(names)
}

fn malformed() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "it is not a whole tabix or CSI index")
}

/// Little-endian fields read off the front of an index.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn take(&mut self, len: usize) -> io::Result<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len).ok_or_else(malformed)?;
        self.0 = rest;
        Ok(taken)
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| malformed())?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| malformed())?))
    }

    /// A count or a length, which a signed 32-bit field holds.
    fn count(&mut self) -> io::Result<usize> {
        i32::try_from(self.u32()?)
            .ok()
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(malformed)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::Arc;

    /// The virtual offset at which each byte offset of `text` lies in [`bgzf::compress`]'s file of
    /// blocks of `block_len` bytes.
    fn places(file: &[u8], block_len: usize) -> impl Fn(usize) -> u64 + '_ {
        let mut blocks = vec![0u64];
        let mut offset = 0;
        while let Some(len) = bgzf::block_len(&file[offset..]) {
            offset += len;
            blocks.push(offset as u64);
            if offset == file.len() {
                break;
            }
        }
        move |byte| blocks[byte / block_len] << 16 | (byte % block_len) as u64
    }

    /// The bin of `window_shift` and `depth` that holds bases `start..end`, counted from 0.
    fn bin_of(start: u64, end: u64, window_shift: u32, depth: u32) -> u64 {
        for level in (0..=depth).rev() {
            let shift = window_shift + 3 * (depth - level);
            if start >> shift == (end - 1) >> shift {
                return ((1 << (3 * level)) - 1) / 7 + (start >> shift);
            }
        }
        0
    }

    /// One record of a file to index: its sequence's number, the bases it spans, counted from 0,
    /// and its bytes in the file's data.
    struct Indexed {
        sequence: usize,
        bases: Range<u64>,
        bytes: Range<usize>,
    }

    /// An index, as tabix or `bcftools index` would write it, of the VCF `text` that
    /// [`bgzf::compress`] cut into blocks of `block_len` bytes, as `file`: a `.tbi` when `csi`
    /// gives no window and depth.
    pub(crate) fn index_vcf(text: &str, file: &[u8], block_len: usize, csi: Option<(u32, u32)>) -> Vec<u8> {
        let mut names: Vec<&str> = Vec::new();
        let mut records = Vec::new();
        let mut offset = 0;
        for line in text.split_inclusive('\n') {
            let bytes = offset..offset + line.len();
            offset = bytes.end;
            if line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            if names.last() != Some(&fields[0]) {
                names.push(fields[0]);
            }
            let first = fields[1].parse::<u64>().expect("position") - 1;
            let end = fields.get(7).and_then(|info| info.strip_prefix("END="));
            let end = end.map_or(first + fields[3].len() as u64, |end| end.parse().expect("END"));
            records.push(Indexed {
                sequence: names.len() - 1,
                bases: first..end,
                bytes,
            });
        }
        index_records(&names, names.len(), &records, file, block_len, csi)
    }

    /// The `.csi` that `bcftools index` would write of the BCF `data` in `file`'s blocks of
    /// `block_len` bytes, which names no sequences.
    pub(crate) fn index_bcf(data: &[u8], file: &[u8], block_len: usize) -> Vec<u8> {
        let field = |offset: usize| {
            let bytes: [u8; 4] = data[offset..offset + 4].try_into().expect("four bytes");
            u32::from_le_bytes(bytes) as usize
        };
        let mut offset = 9 + field(5);
        let mut records = Vec::new();
        while offset < data.len() {
            let end = offset + 8 + field(offset) + field(offset + 4);
            let first = field(offset + 12) as u64;
            records.push(Indexed {
                sequence: field(offset + 8),
                bases: first..first + field(offset + 16) as u64,
                bytes: offset..end,
            });
            offset = end;
        }
        let sequences = records.iter().map(|record| record.sequence + 1).max().unwrap_or(0);
        index_records(&[], sequences, &records, file, block_len, Some((14, 5)))
    }

    fn index_records(
        names: &[&str],
        sequences: usize,
        records: &[Indexed],
        file: &[u8],
        block_len: usize,
        csi: Option<(u32, u32)>,
    ) -> Vec<u8> {
        let place = places(file, block_len);
        let (window_shift, depth) = csi.unwrap_or((14, 5));
        // By sequence: each bin's stretches, and the first record over each window.
        let mut bins: Vec<Vec<(u64, Vec<(u64, u64)>)>> = vec![Vec::new(); sequences];
        let mut windows: Vec<Vec<u64>> = vec![Vec::new(); sequences];
        for Indexed { sequence, bases, bytes } in records {
            let (start, end) = (place(bytes.start), place(bytes.end));
            let bin = bin_of(bases.start, bases.end, window_shift, depth);
            let held = &mut bins[*sequence];
            match held.iter_mut().find(|(number, _)| *number == bin) {
                Some((_, stretches)) => match stretches.last_mut() {
                    Some(last) if last.1 == start => last.1 = end,
                    _ => stretches.push((start, end)),
                },
                None => held.push((bin, vec![(start, end)])),
            }
            let last_window = ((bases.end - 1) >> window_shift) as usize;
            // A window no record overlaps takes the place of the next that one does.
            while windows[*sequence].len() <= last_window {
                windows[*sequence].push(start);
            }
        }
        let mut data = Vec::new();
        let u32s = |data: &mut Vec<u8>, values: &[u32]| {
            for value in values {
                data.extend_from_slice(&value.to_le_bytes());
            }
        };
        let name_bytes: Vec<u8> = names.iter().flat_map(|name| name.bytes().chain([0])).collect();
        let columns = [2, 1, 2, 0, u32::from(b'#'), 0, name_bytes.len() as u32];
        match csi {
            None => {
                data.extend_from_slice(b"TBI\x01");
                u32s(&mut data, &[sequences as u32]);
                u32s(&mut data, &columns);
                data.extend_from_slice(&name_bytes);
            }
            Some(_) if names.is_empty() => {
                data.extend_from_slice(b"CSI\x01");
                u32s(&mut data, &[window_shift, depth, 0, sequences as u32]);
            }
            Some(_) => {
                data.extend_from_slice(b"CSI\x01");
                u32s(&mut data, &[window_shift, depth, 28 + name_bytes.len() as u32]);
                u32s(&mut data, &columns);
                data.extend_from_slice(&name_bytes);
                u32s(&mut data, &[sequences as u32]);
            }
        }
        for (bins, windows) in bins.iter().zip(&windows) {
            // One more bin holds the sequence's record counts.
            u32s(&mut data, &[bins.len() as u32 + 1]);
            let counts = (((1u64 << (3 * (depth + 1))) - 1) / 7 + 1, vec![(1, u64::MAX), (3, 0)]);
            for (bin, stretches) in bins.iter().chain([&counts]) {
                u32s(&mut data, &[*bin as u32]);
                if csi.is_some() {
                    let overlap = first_window(*bin, depth).map_or(0, |window| windows[window as usize]);
                    data.extend_from_slice(&overlap.to_le_bytes());
                }
                u32s(&mut data, &[stretches.len() as u32]);
                for (start, end) in stretches {
                    data.extend_from_slice(&start.to_le_bytes());
                    data.extend_from_slice(&end.to_le_bytes());
                }
            }
            if csi.is_none() {
                u32s(&mut data, &[windows.len() as u32]);
                for start in windows {
                    data.extend_from_slice(&start.to_le_bytes());
                }
            }
        }
        bgzf::compress(&data, 60_000)
    }

    /// Every record that starts at a wanted position or reaches over it lies in the stretches, and
    /// for a position alone they are a small part of the file, over deletions that span windows
    /// with other records inside them, positions that repeat, empty windows and two sequences.
    #[test]
    fn stretches_hold_every_wanted_record() {
        let mut text = String::from("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\n");
        let mut records = Vec::new();
        for (chromosome, count) in [("chr1", 3_000u32), ("chr2", 700)] {
            let mut position = 1;
            for record in 0..count {
                position += [0, 1, 17, 400, 9_000, 70_000][(record * 7 % 6) as usize];
                let reference = "A".repeat([1, 1, 1, 2, 30_000][(record % 5) as usize * usize::from(record % 40 < 5)]);
                let start = text.len();
                text.push_str(&format!("{chromosome}\t{position}\t.\t{reference}\tC\n"));
                records.push((chromosome, position, reference.len() as u32, start..text.len()));
            }
        }
        let block_len = 5_000;
        let file = bgzf::compress(text.as_bytes(), block_len);
        let place = places(&file, block_len);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("calls.vcf.gz");
        std::fs::write(&path, &file).expect("write");
        let object = Arc::new(Object::open(&path).expect("open"));
        for csi in [None, Some((14, 5)), Some((9, 7))] {
            let index = Index::parse(&index_vcf(&text, &file, block_len, csi)).expect("index");
            assert!(index.covers(&object).expect("covers"), "{csi:?}");
            for step in [1usize, 97, 1_500, 5_000] {
                let wanted: Vec<(&str, u32)> = records
                    .iter()
                    .step_by(step)
                    .map(|&(chromosome, position, ..)| (chromosome, position))
                    .collect();
                let of = |name: &str| -> Vec<u32> {
                    wanted.iter().filter(|(chromosome, _)| *chromosome == name).map(|&(_, position)| position).collect()
                };
                let (first, second) = (of("chr1"), of("chr2"));
                let stretches = index.stretches(
                    |_| None,
                    |name| match name {
                        "chr1" => &first,
                        "chr2" => &second,
                        _ => &[],
                    },
                );
                assert!(stretches.windows(2).all(|pair| pair[0].end.block < pair[1].start.block));
                for (chromosome, position, len, bytes) in &records {
                    let on = if *chromosome == "chr1" { &first } else { &second };
                    let next = on.get(on.partition_point(|wanted| wanted < position));
                    if next.is_some_and(|wanted| *wanted < position + len) {
                        let (start, end) = (Place::of(place(bytes.start)), Place::of(place(bytes.end)));
                        assert!(
                            stretches.iter().any(|stretch| stretch.start <= start && end <= stretch.end),
                            "{csi:?} {chromosome}:{position} at {start:?}"
                        );
                    }
                }
                if step == 5_000 {
                    let held: u64 = stretches.iter().map(|stretch| stretch.end.block - stretch.start.block).sum();
                    assert!(held * 20 < file.len() as u64, "{csi:?}: {held} of {} bytes", file.len());
                }
            }
        }

        // The file as it is with a record more or fewer, or cut short, is another file.
        let index = Index::parse(&index_vcf(&text, &file, block_len, None)).expect("index");
        let shorter = &text[..text.trim_end().rfind('\n').expect("a line") + 1];
        for other in [
            bgzf::compress(format!("{text}chr2\t99999999\t.\tA\tC\n").as_bytes(), block_len),
            bgzf::compress(shorter.as_bytes(), block_len),
            file[..file.len() - bgzf::EOF_BLOCK.len()].to_vec(),
        ] {
            std::fs::write(&path, &other).expect("write");
            let object = Object::open(&path).expect("open");
            assert!(!index.covers(&object).expect("covers"));
        }
    }

    #[test]
    fn a_damaged_index_is_refused() {
        let text = "##fileformat=VCFv4.2\nchr1\t5\t.\tA\tC\n";
        let file = bgzf::compress(text.as_bytes(), 100);
        let whole = bgzf::inflate_all(&index_vcf(text, &file, 100, None)).expect("inflate");
        assert!(Index::parse(&bgzf::compress(&whole, 60_000)).is_ok());
        for cut in 0..whole.len() {
            assert!(Index::parse(&bgzf::compress(&whole[..cut], 60_000)).is_err(), "cut at {cut}");
        }
        assert!(Index::parse(&whole).is_err(), "an index is BGZF");
        // The columns of a BED file's index name other positions.
        let mut bed = whole;
        bed[8..12].copy_from_slice(&0x10000u32.to_le_bytes());
        assert!(Index::parse(&bgzf::compress(&bed, 60_000)).is_err());
    }
}

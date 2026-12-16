//! Records in inflated bytes: where the header ends, which records are whole, and how to cut them
//! into parts.

use memchr::{memchr, memchr_iter, memrchr};
use std::io;
use std::ops::Range;
use std::simd::prelude::*;

/// How records sit in inflated bytes.
#[derive(Clone, Copy)]
pub(crate) enum Layout<'h> {
    /// Newline-terminated text lines.
    Vcf,
    /// Length-prefixed binary records under the header whose string maps they index.
    Bcf(&'h noodles_vcf::Header),
}

/// How many leading bytes of `bytes` hold complete records, and whether what
/// follows them is a BCF record that states it has no site fields, which none
/// lacks: nothing after it can be read. At the end of input the last VCF line
/// needs no newline.
pub(crate) fn complete_records(layout: Layout<'_>, bytes: &[u8], at_end: bool) -> (usize, bool) {
    match layout {
        Layout::Vcf if at_end => (bytes.len(), false),
        Layout::Vcf => (memrchr(b'\n', bytes).map_or(0, |last| last + 1), false),
        Layout::Bcf(_) => {
            let mut offset = 0usize;
            loop {
                let Some(site_len) = read_u32(bytes, offset) else {
                    return (offset, false);
                };
                if site_len == 0 {
                    return (offset, true);
                }
                let Some(samples_len) = read_u32(bytes, offset + 4) else {
                    return (offset, false);
                };
                let end = offset + 8 + site_len + samples_len;
                if end > bytes.len() {
                    return (offset, false);
                }
                offset = end;
            }
        }
    }
}

/// Refuses a file whose last bytes, `filled`, of which `complete` hold whole records, show that it
/// was cut or damaged: a BCF record that states no length or stops short of the one it states, or
/// a VCF line without a newline that lacks columns.
pub(crate) fn check_end(layout: Layout<'_>, filled: &[u8], complete: usize, broken: bool, samples: usize) -> io::Result<()> {
    match layout {
        Layout::Bcf(_) if broken => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the file is corrupt: a BCF record states that it is empty",
        )),
        Layout::Bcf(_) if complete < filled.len() => {
            // A final record cut short fails as noodles fails to read it.
            noodles_bcf::io::Reader::from(&filled[complete..])
                .read_record(&mut noodles_bcf::Record::default())
                .and(Err(io::ErrorKind::UnexpectedEof.into()))
        }
        Layout::Bcf(_) => Ok(()),
        Layout::Vcf => {
            let last = memrchr(b'\n', filled).map_or(0, |end| end + 1);
            let line = &filled[last..];
            let columns = memchr_iter(b'\t', line).count() + 1;
            if line.is_empty() || columns >= 9 + samples {
                return Ok(());
            }
            Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "the file is truncated: its last line stops after {columns} of {} columns",
                    9 + samples
                ),
            ))
        }
    }
}

/// The little-endian `u32` at `offset`, when four bytes are there.
pub(crate) fn read_u32(bytes: &[u8], offset: usize) -> Option<usize> {
    let field: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?;
    usize::try_from(u32::from_le_bytes(field)).ok()
}

/// The length of the complete BCF record at `offset`.
pub(crate) fn bcf_record_len(bytes: &[u8], offset: usize) -> usize {
    let site_len = read_u32(bytes, offset).expect("a complete record has a site length");
    let samples_len = read_u32(bytes, offset + 4).expect("a complete record has a samples length");
    8 + site_len + samples_len
}

/// Cuts complete records into about `count` parts of similar length, at record boundaries.
pub(crate) fn parts(layout: Layout<'_>, bytes: &[u8], count: usize) -> Vec<Range<usize>> {
    let target = bytes.len().div_ceil(count.max(1)).max(1);
    let mut parts = Vec::with_capacity(count);
    let mut start = 0usize;
    while start < bytes.len() {
        let end = match layout {
            Layout::Vcf => {
                let wanted = start + target;
                if wanted >= bytes.len() {
                    bytes.len()
                } else {
                    memchr(b'\n', &bytes[wanted - 1..]).map_or(bytes.len(), |offset| wanted + offset)
                }
            }
            Layout::Bcf(_) => {
                let mut end = start;
                while end < bytes.len() && end - start < target {
                    end += bcf_record_len(bytes, end);
                }
                end
            }
        };
        parts.push(start..end);
        start = end;
    }
    parts
}

/// Visits every line of `bytes`, with its newline when it has one, and whether
/// the line holds only ASCII bytes, until `visit` returns `false`. One pass over
/// sixty-four bytes at a time finds both the newlines and the bytes above 0x7f.
pub(crate) fn for_each_line(bytes: &[u8], mut visit: impl FnMut(&[u8], bool) -> bool) {
    let (chunks, rest) = bytes.as_chunks::<64>();
    let mut line_start = 0usize;
    // Whether the bytes of the open line scanned so far are ASCII.
    let mut ascii = true;
    for (index, chunk) in chunks.iter().enumerate() {
        let base = index * 64;
        let simd = u8x64::from_array(*chunk);
        let high = simd.simd_ge(u8x64::splat(0x80)).to_bitmask();
        let mut newlines = simd.simd_eq(u8x64::splat(b'\n')).to_bitmask();
        while newlines != 0 {
            let offset = newlines.trailing_zeros() as usize;
            let from = line_start.saturating_sub(base);
            let line_bits = (u64::MAX << from) & (u64::MAX >> (63 - offset));
            let end = base + offset + 1;
            if !visit(&bytes[line_start..end], ascii && (high & line_bits) == 0) {
                return;
            }
            line_start = end;
            ascii = true;
            newlines &= newlines - 1;
        }
        let from = line_start.saturating_sub(base);
        if from < 64 {
            ascii &= (high >> from) == 0;
        }
    }
    let base = chunks.len() * 64;
    for (offset, &byte) in rest.iter().enumerate() {
        ascii &= byte.is_ascii();
        if byte == b'\n' {
            let end = base + offset + 1;
            if !visit(&bytes[line_start..end], ascii) {
                return;
            }
            line_start = end;
            ascii = true;
        }
    }
    if line_start < bytes.len() {
        visit(&bytes[line_start..], ascii);
    }
}

/// Where the VCF header in `bytes` ends: after the leading lines that start with
/// '#', where noodles stops reading a header. `None` while more input could
/// still extend it.
pub(crate) fn vcf_header_len(bytes: &[u8], at_end: bool) -> Option<usize> {
    let mut start = 0usize;
    while start < bytes.len() {
        if bytes[start] != b'#' {
            return Some(start);
        }
        match memchr(b'\n', &bytes[start..]) {
            Some(offset) => start += offset + 1,
            None => break,
        }
    }
    at_end.then_some(bytes.len())
}

/// Where the BCF header in `bytes` ends: after the magic number, the version and
/// the length-prefixed text. `None` while more input could still complete it.
pub(crate) fn bcf_header_len(bytes: &[u8], at_end: bool) -> Option<usize> {
    read_u32(bytes, 5)
        .map(|text_len| 9 + text_len)
        .filter(|&len| len <= bytes.len())
        .or(at_end.then_some(bytes.len()))
}

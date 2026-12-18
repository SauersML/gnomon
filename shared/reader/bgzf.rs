//! BGZF blocks: finding them, inflating them and checking them.

use super::crc::crc32;
use libdeflater::Decompressor;
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// Bytes of a canonical BGZF block ahead of its deflate data.
pub(crate) const HEADER_LEN: usize = 18;
/// The CRC-32 and the length that end a block.
pub(crate) const TRAILER_LEN: usize = 8;
/// Largest uncompressed payload a block may carry, and largest block.
pub(crate) const MAX_DATA_LEN: usize = 1 << 16;

/// The empty block that ends a whole BGZF file, as bgzip and htslib write it.
pub(crate) const EOF_BLOCK: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 0x06, 0, b'B', b'C', 0x02, 0, 0x1b, 0, 0x03, 0, 0, 0, 0, 0, 0,
    0, 0, 0,
];

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// The error of a BGZF file that stops ahead of its end-of-file block.
pub(crate) fn missing_end_marker() -> io::Error {
    io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "the file is truncated: its last BGZF block is not the empty block that ends a whole BGZF file. Copy it again from its source",
    )
}

/// Refuses a BGZF file that was cut off between two blocks, or inside the header of one, which a
/// decoder may take for the end. What is left of it inflates without an error, so the records past
/// the cut would only seem absent. A cut further inside a block, and a file that goes on as plain
/// gzip, are left to the decoder. Leaves `file` at no particular place.
pub(crate) fn refuse_cut_bgzf(file: &mut File, path: &Path) -> io::Result<()> {
    let len = file.metadata()?.len();
    let mut tail = [0u8; EOF_BLOCK.len()];
    if len >= tail.len() as u64 {
        file.seek(SeekFrom::Start(len - tail.len() as u64))?;
        file.read_exact(&mut tail)?;
    }
    if tail == EOF_BLOCK {
        return Ok(());
    }
    let mut header = [0u8; HEADER_LEN];
    let mut offset = 0;
    while len - offset >= header.len() as u64 {
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut header)?;
        let Some(block) = block_len(&header) else {
            return Ok(());
        };
        offset += block as u64;
        if offset > len {
            return Ok(());
        }
    }
    if offset == 0 {
        return Ok(());
    }
    Err(invalid(format!("'{}' is truncated: the empty block that ends every BGZF file is missing", path.display())))
}

pub(crate) fn is_header(header: &[u8]) -> bool {
    header.len() >= HEADER_LEN
        && header[..4] == [0x1f, 0x8b, 0x08, 0x04]
        && header[10..12] == [0x06, 0x00]
        && header[12..14] == *b"BC"
        && header[14..16] == [0x02, 0x00]
}

/// The length of the block whose first [`HEADER_LEN`] bytes are `header`, or `None` when they do
/// not start a canonical block.
pub(crate) fn block_len(header: &[u8]) -> Option<usize> {
    if !is_header(header) {
        return None;
    }
    let len = usize::from(u16::from_le_bytes([header[16], header[17]])) + 1;
    (len >= HEADER_LEN + TRAILER_LEN).then_some(len)
}

/// The bytes a whole `block` says it inflates to, or `None` for more than a block may hold.
pub(crate) fn data_len(block: &[u8]) -> Option<usize> {
    let field: [u8; 4] = block.last_chunk().copied()?;
    usize::try_from(u32::from_le_bytes(field))
        .ok()
        .filter(|&len| len <= MAX_DATA_LEN)
}

/// Inflates one canonical block into `data`, which is as long as the block's recorded length,
/// checking that length and the CRC-32.
pub(crate) fn inflate(block: &[u8], decompressor: &mut Decompressor, data: &mut [u8]) -> io::Result<()> {
    let (header_and_data, trailer) = block.split_at(block.len() - TRAILER_LEN);
    let recorded = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let written = decompressor
        .deflate_decompress(&header_and_data[HEADER_LEN..], data)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    if written != data.len() {
        return Err(invalid("BGZF block is shorter than its recorded length"));
    }
    if crc32(data) != recorded {
        return Err(invalid("BGZF block data checksum mismatch"));
    }
    Ok(())
}

/// Every byte of a whole BGZF file held in memory, such as an index.
pub(crate) fn inflate_all(file: &[u8]) -> io::Result<Vec<u8>> {
    let mut blocks = Vec::new();
    let mut total = 0usize;
    let mut offset = 0usize;
    while offset < file.len() {
        let block = block_len(&file[offset..])
            .and_then(|len| file.get(offset..offset + len))
            .ok_or_else(|| invalid("not a whole BGZF file"))?;
        let len = data_len(block).ok_or_else(|| invalid("BGZF block records an impossible length"))?;
        blocks.push((block, len));
        total += len;
        offset += block.len();
    }
    if blocks.last().is_none_or(|&(_, len)| len != 0) {
        return Err(missing_end_marker());
    }
    let mut data = vec![0u8; total];
    let mut rest = &mut data[..];
    let mut tasks = Vec::with_capacity(blocks.len());
    for (block, len) in blocks {
        let (target, tail) = std::mem::take(&mut rest).split_at_mut(len);
        tasks.push((block, target));
        rest = tail;
    }
    tasks
        .into_par_iter()
        .try_for_each_init(Decompressor::new, |decompressor, (block, target)| {
            inflate(block, decompressor, target)
        })?;
    Ok(data)
}

/// Text as BGZF: blocks of at most `len` bytes each, then the end-of-file block.
#[cfg(test)]
pub(crate) fn compress(text: &[u8], len: usize) -> Vec<u8> {
    use std::io::Write as _;

    let mut file = Vec::new();
    for chunk in text.chunks(len) {
        let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(chunk).expect("deflate");
        let data = encoder.finish().expect("finish deflate");
        file.extend_from_slice(&EOF_BLOCK[..16]);
        let block_len = HEADER_LEN + data.len() + TRAILER_LEN;
        file.extend_from_slice(&u16::try_from(block_len - 1).expect("block length").to_le_bytes());
        file.extend_from_slice(&data);
        file.extend_from_slice(&crc32(chunk).to_le_bytes());
        file.extend_from_slice(&u32::try_from(chunk.len()).expect("data length").to_le_bytes());
    }
    file.extend_from_slice(&EOF_BLOCK);
    file
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_whole_file_inflates_and_a_cut_or_altered_one_is_refused() {
        let text: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let file = compress(&text, 1000);
        assert_eq!(inflate_all(&file).expect("inflate"), text);
        // Cut at a block boundary, only the missing end-of-file block shows it.
        let cut = file.len() - EOF_BLOCK.len();
        let refused = inflate_all(&file[..cut]).expect_err("no end-of-file block");
        assert_eq!(refused.kind(), io::ErrorKind::UnexpectedEof);
        assert!(inflate_all(&file[..cut - 1]).is_err());
        let first = block_len(&file).expect("a block");
        let mut altered = file.clone();
        altered[first - TRAILER_LEN] ^= 1;
        assert!(inflate_all(&altered).expect_err("altered").to_string().contains("checksum"));
        assert_eq!(inflate_all(&EOF_BLOCK).expect("an empty file"), Vec::<u8>::new());
    }
}

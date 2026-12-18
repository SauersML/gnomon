//! The files of a PLINK 2 fileset: the people of a `.psam`, the columns of a `.pvar` and the records of a
//! `.pgen`. `shared/calls` puts them together.
//!
//! - A record with several ALTs is read once for each: its codes count the copies of any other allele,
//!   and its dosages the copies of that ALT.
//! - The hard calls are those of the hard-call track wherever it has a call. The dosage track is
//!   consulted only where that call is missing, and a dosage then becomes the nearest whole allele
//!   count within ±0.10, else missing. A dosage-valued (imputed) fileset therefore reaches a reader of
//!   hard calls as another analysis than the one it looks like. What that costs is counted as the
//!   `.pgen` is read, and a warning on stderr says so once the counts are decisive.
//! - No call depends on the `.psam` SEX column. Stored hard calls pass through as they are,
//!   heterozygous haploid ones included, as plink2 `--make-bed` writes them without
//!   `--set-invalid-haploid-missing`, and a dosage-only entry rounds to a hard call on the diploid
//!   scale for every person. So a sex check or a score never reads a call its label rewrote.

use std::str;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crossbeam_queue::SegQueue;

use crate::files::ByteRangeSource;
use crate::pipeline_error::PipelineError;
use crate::text::TextSource;

////////////////////////////////////////////////////////////////////////////////////////////////////
// The people of a .psam, with the defaults of a .fam
////////////////////////////////////////////////////////////////////////////////////////////////////

pub(crate) struct PsamInfo {
    pub(crate) fam_rows: Vec<FamRow>,
}

#[derive(Clone, Default)]
struct PsamColumns {
    fid_idx: Option<usize>,
    iid_idx: Option<usize>,
    pat_idx: Option<usize>,
    mat_idx: Option<usize>,
    sex_idx: Option<usize>,
    pheno_idx: Option<usize>,
    pheno1_idx: Option<usize>,
    sid_idx: Option<usize>,
}

#[derive(Clone, Default)]
pub(crate) struct FamRow {
    pub(crate) fid: String,
    pub(crate) iid: String,
    pub(crate) pat: String,
    pub(crate) mat: String,
    pub(crate) sex: String,
    pub(crate) phe: String,
}

impl PsamInfo {
    pub(crate) fn from_psam(source: &mut dyn TextSource) -> Result<Self, PipelineError> {
        let mut header_tokens: Option<Vec<String>> = None;
        let mut columns: Option<PsamColumns> = None;
        let mut fam_rows: Vec<FamRow> = Vec::new();

        while let Some(line) = source.next_line()? {
            let s = str::from_utf8(line)
                .map_err(|e| PipelineError::Io(format!("Invalid UTF-8 in .psam: {e}")))?;

            if s.starts_with('#') {
                let cols = s.trim_start_matches('#').trim();
                if !cols.is_empty() && !cols.starts_with('#') {
                    header_tokens = Some(cols.split_whitespace().map(|t| t.to_string()).collect());
                    columns = None; // the last header wins
                }
                continue;
            }

            let trimmed = s.trim();
            if trimmed.is_empty() {
                continue;
            }

            let fields: Vec<&str> = trimmed.split_whitespace().collect();
            if fields.is_empty() {
                continue;
            }

            if columns.is_none() {
                columns = Some(match header_tokens.as_ref() {
                    Some(tokens) => PsamColumns::from_header(tokens),
                    None => PsamColumns::from_headerless(fields.len()),
                }?);
            }

            let cols = columns.as_ref().unwrap();
            let fam_row = FamRow::from_fields(&fields, cols);
            if fam_row.iid == "0" {
                return Err(PipelineError::Io(
                    "IID must not be '0' (PSAM/FAM contract)".into(),
                ));
            }
            fam_rows.push(fam_row);
        }

        if columns.is_none() {
            let tokens = header_tokens
                .ok_or_else(|| PipelineError::Io("Missing .psam header (#FID/#IID…)".into()))?;
            PsamColumns::from_header(&tokens)?;
        }

        Ok(Self { fam_rows })
    }
}

impl PsamColumns {
    fn from_header(cols: &[String]) -> Result<Self, PipelineError> {
        let mut out = PsamColumns::default();
        for (i, c) in cols.iter().enumerate() {
            match c.to_ascii_uppercase().as_str() {
                "FID" => out.fid_idx = Some(i),
                "IID" => out.iid_idx = Some(i),
                "PAT" => out.pat_idx = Some(i),
                "MAT" => out.mat_idx = Some(i),
                "SEX" => out.sex_idx = Some(i),
                "PHENO" | "PHENOTYPE" => out.pheno_idx = Some(i),
                "PHENO1" => out.pheno1_idx = Some(i),
                "SID" => out.sid_idx = Some(i),
                _ => {}
            }
        }
        if out.iid_idx.is_none() && out.fid_idx.is_none() {
            return Err(PipelineError::Io(
                "Invalid .psam header: need #FID or #IID".to_string(),
            ));
        }
        Ok(out)
    }

    fn from_headerless(field_count: usize) -> Result<Self, PipelineError> {
        if field_count >= 6 {
            Ok(PsamColumns {
                fid_idx: Some(0),
                iid_idx: Some(1),
                pat_idx: Some(2),
                mat_idx: Some(3),
                sex_idx: Some(4),
                pheno_idx: None,
                pheno1_idx: Some(5),
                sid_idx: None,
            })
        } else if field_count == 5 {
            Ok(PsamColumns {
                fid_idx: Some(0),
                iid_idx: Some(1),
                pat_idx: Some(2),
                mat_idx: Some(3),
                sex_idx: Some(4),
                pheno_idx: None,
                pheno1_idx: None,
                sid_idx: None,
            })
        } else {
            Err(PipelineError::Io(
                "Headerless .psam requires 5 or 6 columns".to_string(),
            ))
        }
    }
}

fn coerce_pheno_token(tok: &str) -> String {
    let t = tok.trim();
    if t.is_empty() {
        return "-9".to_string();
    }
    if t.eq_ignore_ascii_case("na")
        || t.eq_ignore_ascii_case("nan")
        || t == "."
        || t.eq_ignore_ascii_case("none")
    {
        return "-9".to_string();
    }
    if t == "0" {
        return "-9".to_string();
    }
    if t.parse::<f64>().is_ok() {
        t.to_string()
    } else {
        "-9".to_string()
    }
}

impl FamRow {
    fn from_fields(fields: &[&str], cols: &PsamColumns) -> FamRow {
        let get_clean = |idx: Option<usize>| -> Option<String> {
            idx.and_then(|i| fields.get(i))
                .map(|s| s.trim())
                .filter(|t| !t.is_empty())
                .map(|t| t.to_string())
        };

        let mut iid = get_clean(cols.iid_idx)
            .or_else(|| get_clean(cols.sid_idx))
            .or_else(|| get_clean(cols.fid_idx))
            .unwrap_or_else(|| "0".to_string());
        if iid == "0" {
            iid = get_clean(cols.sid_idx).unwrap_or_else(|| "0".to_string());
        }

        let fid = get_clean(cols.fid_idx).unwrap_or_else(|| iid.clone());
        let pat = get_clean(cols.pat_idx).unwrap_or_else(|| "0".to_string());
        let mat = get_clean(cols.mat_idx).unwrap_or_else(|| "0".to_string());
        let sex = get_clean(cols.sex_idx).unwrap_or_else(|| "0".to_string());
        // PHENO1 takes precedence when both PHENO and PHENO1 are present.
        let phe = cols
            .pheno1_idx
            .and_then(|i| fields.get(i))
            .or_else(|| cols.pheno_idx.and_then(|i| fields.get(i)))
            .map(|s| coerce_pheno_token(s))
            .unwrap_or_else(|| "-9".to_string());
        FamRow {
            fid,
            iid,
            pat,
            mat,
            sex,
            phe,
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// The variants of a .pvar
////////////////////////////////////////////////////////////////////////////////////////////////////

#[derive(Clone, Copy)]
pub(crate) struct PvarCols {
    chrom: usize,
    pos: usize,
    refa: usize,
    alt: usize,
    filter: Option<usize>,
    /// Whether no header line names the columns.
    headerless: bool,
}

impl PvarCols {
    fn from_header_line(line: &str) -> Result<Self, PipelineError> {
        let body = line.trim_start_matches('#').trim();
        let tokens: Vec<&str> = body.split_whitespace().collect();
        if tokens.is_empty() {
            return Err(PipelineError::Io("Empty .pvar header line".to_string()));
        }
        Self::from_tokens(&tokens)
    }

    fn from_tokens(tokens: &[&str]) -> Result<Self, PipelineError> {
        let mut chrom = None;
        let mut pos = None;
        let mut refa = None;
        let mut alt = None;
        let mut filter = None;

        for (i, token) in tokens.iter().enumerate() {
            let upper = token.trim().trim_start_matches('#').to_ascii_uppercase();
            match upper.as_str() {
                "CHROM" => chrom = Some(i),
                "POS" | "BP" => pos = Some(i),
                "REF" => refa = Some(i),
                "ALT" => alt = Some(i),
                "FILTER" => filter = Some(i),
                _ => {}
            }
        }

        let chrom = chrom.ok_or_else(|| PipelineError::Io(".pvar header missing CHROM".into()))?;
        let pos = pos.ok_or_else(|| PipelineError::Io(".pvar header missing POS".into()))?;
        let refa = refa.ok_or_else(|| PipelineError::Io(".pvar header missing REF".into()))?;
        let alt = alt.ok_or_else(|| PipelineError::Io(".pvar header missing ALT".into()))?;

        Ok(PvarCols {
            chrom,
            pos,
            refa,
            alt,
            filter,
            headerless: false,
        })
    }

    /// The columns of a `.pvar` without a header line, which PLINK 2 reads as those of a `.bim`: the
    /// ALT stands before the REF. The third of six is the position in centimorgans.
    fn from_headerless(field_count: usize) -> Result<Self, PipelineError> {
        if field_count >= 6 {
            Ok(PvarCols {
                chrom: 0,
                pos: 3,
                alt: 4,
                refa: 5,
                filter: None,
                headerless: true,
            })
        } else if field_count == 5 {
            Ok(PvarCols {
                chrom: 0,
                pos: 2,
                alt: 3,
                refa: 4,
                filter: None,
                headerless: true,
            })
        } else {
            Err(PipelineError::Io(
                "Headerless .pvar requires ≥5 columns".to_string(),
            ))
        }
    }

    /// Refuses a line that lists several ALTs under no header, as PLINK 2 does: its columns may be
    /// in another order than a `.bim`'s.
    fn check(self, line: &str, ascii: bool) -> Result<(), PipelineError> {
        if self.headerless {
            let fields = PvarFields::split(line, self, ascii);
            if [fields.refa, fields.alt].into_iter().flatten().any(|allele| allele.contains(',')) {
                return Err(ioerr(
                    ".pvar lists several ALTs but has no header line; add the #CHROM line that names its columns",
                ));
            }
        }
        Ok(())
    }
}

fn ioerr(msg: &str) -> PipelineError {
    PipelineError::Io(msg.to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenomeBuild {
    Grch37,
    Grch38,
}

impl GenomeBuild {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "37" | "grch37" | "hg19" => Ok(Self::Grch37),
            "38" | "grch38" | "hg38" => Ok(Self::Grch38),
            _ => Err(format!("unsupported genome build '{value}'; expected 37 or 38")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Grch37 => "GRCh37",
            Self::Grch38 => "GRCh38",
        }
    }
}

impl std::fmt::Display for GenomeBuild {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Whether `byte` is whitespace to `str::trim` and `str::split_whitespace`, for
/// an ASCII byte: space, tab, line feed, vertical tab, form feed and carriage
/// return, and no other.
#[inline]
fn is_ascii_text_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// `text.trim()`, by bytes when `text` is ASCII, and whether it is.
fn trim_text(text: &str) -> (&str, bool) {
    if !text.is_ascii() {
        return (text.trim(), false);
    }
    let bytes = text.as_bytes();
    let start = bytes
        .iter()
        .position(|&byte| !is_ascii_text_whitespace(byte))
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|&byte| !is_ascii_text_whitespace(byte))
        .map_or(start, |last| last + 1);
    (&text[start..end], true)
}

/// The ALT alleles of a `.pvar` ALT field, in order: its comma-separated parts but
/// the empty ones and `.`. A field holds no whitespace, so no part needs trimming.
pub(crate) fn alt_alleles(alt: &str) -> impl Iterator<Item = &str> + Clone {
    alt.split(',').filter(|a| !a.is_empty() && *a != ".")
}

/// The second allele of each row a `.pvar` record makes: its ALT alleles, or one `.` when it
/// names none, so that the calls of people who all carry the REF still make a row.
pub(crate) fn row_alleles(alt: &str) -> impl Iterator<Item = &str> {
    let named = alt_alleles(alt);
    let unnamed = named.clone().next().is_none().then_some(".");
    named.chain(unnamed)
}

/// The columns of one `.pvar` data line that say where its variant lies, what its alleles are and which
/// filters it failed, split without collecting every field.
pub(crate) struct PvarFields<'a> {
    pub(crate) chrom: Option<&'a str>,
    pub(crate) pos: Option<&'a str>,
    pub(crate) refa: Option<&'a str>,
    pub(crate) alt: Option<&'a str>,
    pub(crate) filter: Option<&'a str>,
}

impl<'a> PvarFields<'a> {
    /// `line`'s fields, split as `split_whitespace` splits it; `ascii` says `line` is
    /// known to be ASCII, which lets it be split on bytes.
    pub(crate) fn split(line: &'a str, cols: PvarCols, ascii: bool) -> Self {
        let mut fields = Self {
            chrom: None,
            pos: None,
            refa: None,
            alt: None,
            filter: None,
        };
        let last = cols
            .chrom
            .max(cols.pos)
            .max(cols.refa)
            .max(cols.alt)
            .max(cols.filter.unwrap_or(0));
        let mut keep = |column: usize, field: &'a str| {
            if column == cols.chrom {
                fields.chrom = Some(field);
            }
            if column == cols.pos {
                fields.pos = Some(field);
            }
            if column == cols.refa {
                fields.refa = Some(field);
            }
            if column == cols.alt {
                fields.alt = Some(field);
            }
            if Some(column) == cols.filter {
                fields.filter = Some(field);
            }
        };
        if ascii {
            // The fields `split_whitespace` gives, split on the same bytes.
            let bytes = line.as_bytes();
            let mut at = 0;
            for column in 0..=last {
                while at < bytes.len() && is_ascii_text_whitespace(bytes[at]) {
                    at += 1;
                }
                if at == bytes.len() {
                    break;
                }
                let start = at;
                while at < bytes.len() && !is_ascii_text_whitespace(bytes[at]) {
                    at += 1;
                }
                keep(column, &line[start..at]);
            }
        } else {
            for (column, field) in line.split_whitespace().take(last + 1).enumerate() {
                keep(column, field);
            }
        }
        fields
    }
}

/// The column layout of a `.pvar` read line by line in file order: the last header
/// line's, or while no header line has set one, the first data line's field count.
#[derive(Clone, Copy, Default)]
pub(crate) struct PvarLayout {
    cols: Option<PvarCols>,
}

/// A `.pvar` line as every reader of the file reads it.
pub(crate) enum PvarLine<'l> {
    /// A data line, trimmed, with the columns that read it and whether it is known to
    /// be ASCII.
    Data(&'l str, PvarCols, bool),
    /// A header line, which sets the layout of the lines after it.
    Header,
    /// A comment or blank line.
    Other,
}

impl PvarLayout {
    /// Reads one line, without its line ending, in this layout, which a header line
    /// replaces and a first data line sets.
    pub(crate) fn read<'l>(&mut self, line: &'l [u8]) -> Result<PvarLine<'l>, PipelineError> {
        let s = str::from_utf8(line)
            .map_err(|e| PipelineError::Io(format!("Invalid UTF-8 in .pvar: {e}")))?;
        let (trimmed, ascii) = trim_text(s);
        if trimmed.is_empty() || trimmed.starts_with("##") {
            return Ok(PvarLine::Other);
        }
        if trimmed.starts_with('#') {
            self.cols = Some(PvarCols::from_header_line(trimmed)?);
            return Ok(PvarLine::Header);
        }
        let cols = match self.cols {
            Some(cols) => cols,
            None => {
                let derived = PvarCols::from_headerless(trimmed.split_whitespace().count())?;
                self.cols = Some(derived);
                derived
            }
        };
        cols.check(trimmed, ascii)?;
        Ok(PvarLine::Data(trimmed, cols, ascii))
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Rows decoded from a .pgen
////////////////////////////////////////////////////////////////////////////////////////////////////

/// A decoder and the hard-call scratch it decodes into.
pub(crate) struct Decoding {
    decoder: PgenDecoder,
    hard_buf: Vec<u8>,
}

impl Decoding {
    /// Writes the calls of `record`'s ALT number `alt`, from 1, into `row` as a `.bed` holds them: each
    /// code counts what a person carries of any other allele.
    pub(crate) fn bed_codes(&mut self, record: u32, alt: u16, row: &mut [u8]) -> Result<(), PipelineError> {
        let one_alt = self.decoder.alt_counts.get(record as usize) == Some(&1);
        if !(one_alt && self.decoder.try_decode_packed_block(record, row)) {
            self.hard_buf.clear();
            self.hard_buf.resize(self.decoder.n, 255);
            self.decoder
                .decode_variant_hardcalls(record, alt, &mut self.hard_buf, None)?;
            pack_hard_calls(row, &self.hard_buf);
        }
        Ok(())
    }

    /// Writes each person's copies of `record`'s ALT number `alt`, from 1, into `row`, in 16,384ths
    /// of a copy, and `i32::MIN` for a missing call. A stored dosage stands before the hard call
    /// beside it, as in plink2.
    pub(crate) fn dosages(&mut self, record: u32, alt: u16, row: &mut [i32]) -> Result<(), PipelineError> {
        self.hard_buf.clear();
        self.hard_buf.resize(self.decoder.n, 255);
        self.decoder
            .decode_variant(record, alt, &mut self.hard_buf, None, Some(row))
    }
}

/// Makes 2-bit codes that count one of two alleles count the other: 0 and 3 trade places.
pub(crate) fn count_other_allele(row: &mut [u8]) {
    for codes in row {
        let homozygous = !(*codes ^ (*codes >> 1)) & 0x55;
        *codes ^= homozygous | (homozygous << 1);
    }
}

/// The decoders no read holds, in a lock-free queue. A read takes one for the blocks it
/// decodes in order and gives it back once they are decoded, so no two reads share a
/// decoder and none waits on another; a read that finds none idle forks one, so there are
/// never more than reads ever ran at once. A decoder keeps the LD anchor it decoded last,
/// which serves the records after it in its variant block. Which decoder serves a block
/// decides nothing about its bytes.
pub(crate) struct DecoderPool {
    template: PgenDecoder,
    idle: SegQueue<Decoding>,
}

/// A decoder taken from a [`DecoderPool`], given back when this is dropped.
pub(crate) struct TakenDecoding<'a> {
    pool: &'a DecoderPool,
    decoding: Option<Decoding>,
}

impl DecoderPool {
    pub(crate) fn new(template: PgenDecoder) -> Self {
        Self {
            template,
            idle: SegQueue::new(),
        }
    }

    pub(crate) fn take(&self) -> TakenDecoding<'_> {
        let decoding = self.idle.pop().unwrap_or_else(|| Decoding {
            decoder: self.template.fork(),
            hard_buf: Vec::new(),
        });
        TakenDecoding {
            pool: self,
            decoding: Some(decoding),
        }
    }

    /// Where `record` lies in the file, and where the record does that it is written against, or
    /// an empty range.
    pub(crate) fn record_ranges(&self, record: u32) -> Result<[std::ops::Range<u64>; 2], PipelineError> {
        self.template.record_ranges(record as usize)
    }
}

impl TakenDecoding<'_> {
    pub(crate) fn decoding(&mut self) -> &mut Decoding {
        self.decoding
            .as_mut()
            .expect("a taken decoder is held until it is given back")
    }
}

impl Drop for TakenDecoding<'_> {
    fn drop(&mut self) {
        if let Some(decoding) = self.decoding.take() {
            self.pool.idle.push(decoding);
        }
    }
}

/// Packs 0, 1 and 2 copies of an allele, or 255 for a missing call, into the 2-bit codes of a `.bed`, the
/// first person in the lowest bits: 11, 10 and 00, and 01 where the call is missing.
fn pack_hard_calls(row: &mut [u8], hard_calls: &[u8]) {
    debug_assert_eq!(row.len(), hard_calls.len().div_ceil(4));
    for (byte, calls) in row.iter_mut().zip(hard_calls.chunks(4)) {
        // What is past the last person is missing too.
        *byte = 0b01_01_01_01;
        for (lane, copies) in calls.iter().enumerate() {
            let code = match copies {
                2 => 0b00,
                1 => 0b10,
                0 => 0b11,
                _ => 0b01,
            };
            *byte = *byte & !(0b11 << (2 * lane)) | code << (2 * lane);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// PGEN decoder (spec-aligned subset)
////////////////////////////////////////////////////////////////////////////////////////////////////

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PgenMode {
    Bed = 0x01,
    FixHard = 0x02,
    FixDosage = 0x03,
    FixPhDosage = 0x04,
    Var = 0x10,
    VarIgnorable = 0x11,
}

fn read_le_u32(src: &dyn ByteRangeSource, off: u64) -> Result<u32, PipelineError> {
    let mut buf = [0u8; 4];
    src.read_at(off, &mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_le_u64(src: &dyn ByteRangeSource, off: u64) -> Result<u64, PipelineError> {
    let mut buf = [0u8; 8];
    src.read_at(off, &mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_varint_from_source(
    src: &dyn ByteRangeSource,
    offset: &mut u64,
) -> Result<u64, PipelineError> {
    let mut out: u64 = 0;
    let mut shift = 0;
    loop {
        if *offset >= src.len() {
            return Err(ioerr("Unexpected EOF in header varint"));
        }
        let mut byte = [0u8; 1];
        src.read_at(*offset, &mut byte)?;
        *offset += 1;
        out |= ((byte[0] & 0x7f) as u64) << shift;
        if (byte[0] & 0x80) == 0 {
            break;
        }
        shift += 7;
        if shift > 63 {
            return Err(ioerr("Header varint too large"));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub(crate) struct PgenHeader {
    mode: PgenMode,
    m_variants: u32,
    n_samples: u32,
    fmt_byte: u8,
    block_offsets: Vec<u64>,
    rec_types: Vec<u8>,
    rec_lens: Vec<u32>,
}

impl PgenHeader {
    /// Whether the file is a `.bed` under another name.
    pub(crate) fn is_bed(&self) -> bool {
        self.mode == PgenMode::Bed
    }

    /// Whether `record` stores dosages beside its hard calls.
    pub(crate) fn holds_dosages(&self, record: u32) -> bool {
        self.rec_types
            .get(record as usize)
            .is_some_and(|kind| kind & 0b0110_0000 != 0)
    }

    /// How many bytes `record` takes, or `None` in a file whose records all take as many as their
    /// hard calls.
    pub(crate) fn record_len(&self, record: u32) -> Option<u32> {
        self.rec_lens.get(record as usize).copied()
    }

    /// Whether any record stores dosages.
    pub(crate) fn holds_any_dosages(&self) -> bool {
        self.rec_types.iter().any(|kind| kind & 0b0110_0000 != 0)
    }

    pub(crate) fn parse(src: &dyn ByteRangeSource) -> Result<Self, PipelineError> {
        if src.len() < 3 {
            return Err(ioerr("PGEN file too small"));
        }
        let mut magic = [0u8; 3];
        src.read_at(0, &mut magic)?;
        if magic[0] != 0x6c || magic[1] != 0x1b {
            return Err(ioerr("Not a PGEN (bad magic)"));
        }

        let mode = match magic[2] {
            0x01 => PgenMode::Bed,
            0x02 => PgenMode::FixHard,
            0x03 => PgenMode::FixDosage,
            0x04 => PgenMode::FixPhDosage,
            0x10 => PgenMode::Var,
            0x11 => PgenMode::VarIgnorable,
            0x20 | 0x21 => {
                return Err(ioerr(
                    "External index modes (0x20/0x21) unsupported; re-encode with `plink2 --pgen ... --make-pgen`",
                ));
            }
            other => {
                return Err(PipelineError::Io(format!(
                    "Unsupported PGEN mode 0x{other:02x}"
                )));
            }
        };

        if mode == PgenMode::Bed {
            return Ok(Self {
                mode,
                m_variants: 0,
                n_samples: 0,
                fmt_byte: 0,
                block_offsets: vec![],
                rec_types: vec![],
                rec_lens: vec![],
            });
        }

        let m_variants = read_le_u32(src, 3)?;
        let n_samples = read_le_u32(src, 7)?;

        if matches!(
            mode,
            PgenMode::FixHard | PgenMode::FixDosage | PgenMode::FixPhDosage
        ) {
            let mut b = [0u8; 1];
            src.read_at(11, &mut b)?;
            let fmt = b[0];
            return Ok(Self {
                mode,
                m_variants,
                n_samples,
                fmt_byte: fmt,
                block_offsets: vec![],
                rec_types: vec![],
                rec_lens: vec![],
            });
        }

        let fmt = {
            let mut b = [0u8; 1];
            src.read_at(11, &mut b)?;
            b[0]
        };
        if fmt & 0x08 != 0 {
            return Err(ioerr(
                "It joins record types and lengths in one field, which gnomon does not read; re-encode it with `plink2 --pgen ... --make-pgen`",
            ));
        }
        let type_bits = if (fmt & 0x0f) <= 3 { 4 } else { 8 };
        let len_bytes = (fmt & 0x03) + 1;
        let ac_bytes = (fmt >> 4) & 0x03;
        let ref_flag_mode = (fmt >> 6) & 0x03;

        let blocks = ((m_variants as u64) + ((1u64 << 16) - 1)) >> 16;
        let mut block_offsets = Vec::with_capacity(blocks as usize);
        let mut off = 12u64;
        for _ in 0..blocks {
            block_offsets.push(read_le_u64(src, off)?);
            off += 8;
        }

        let mut rec_types = vec![0u8; m_variants as usize];
        let mut rec_lens = vec![0u32; m_variants as usize];

        let mut idx = 0usize;
        for _ in 0..blocks {
            let remain = (m_variants as usize) - idx;
            let cnt = remain.min(1 << 16);

            // types per block
            if type_bits == 4 {
                let nbytes = cnt.div_ceil(2);
                let mut buf = vec![0u8; nbytes];
                src.read_at(off, &mut buf)?;
                off += nbytes as u64;
                for (i, byte) in buf.into_iter().enumerate() {
                    let base = idx + 2 * i;
                    if base < idx + cnt {
                        rec_types[base] = byte & 0x0f;
                    }
                    if base + 1 < idx + cnt {
                        rec_types[base + 1] = (byte >> 4) & 0x0f;
                    }
                }
            } else {
                let nbytes = cnt;
                src.read_at(off, &mut rec_types[idx..idx + cnt])?;
                off += nbytes as u64;
            }

            if len_bytes > 0 {
                let nbytes = cnt * (len_bytes as usize);
                let mut buf = vec![0u8; nbytes];
                if nbytes > 0 {
                    src.read_at(off, &mut buf)?;
                }
                off += nbytes as u64;
                for i in 0..cnt {
                    let start = i * (len_bytes as usize);
                    let len = match len_bytes {
                        1 => u32::from(buf[start]),
                        2 => u32::from_le_bytes([buf[start], buf[start + 1], 0, 0]),
                        3 => u32::from_le_bytes([buf[start], buf[start + 1], buf[start + 2], 0]),
                        4 => u32::from_le_bytes([
                            buf[start],
                            buf[start + 1],
                            buf[start + 2],
                            buf[start + 3],
                        ]),
                        _ => unreachable!(),
                    };
                    rec_lens[idx + i] = len;
                }
            }

            if ac_bytes > 0 {
                let nbytes = cnt * (ac_bytes as usize);
                off += nbytes as u64;
            }
            if ref_flag_mode == 3 {
                let nbytes = cnt.div_ceil(8);
                off += nbytes as u64;
            }

            idx += cnt;
        }

        if mode == PgenMode::VarIgnorable {
            let mut ext_off = off;
            let header_flags = read_varint_from_source(src, &mut ext_off)?;
            let footer_flags = read_varint_from_source(src, &mut ext_off)?;

            if footer_flags != 0 {
                if ext_off
                    .checked_add(8)
                    .ok_or_else(|| ioerr("Footer offset overflow"))?
                    > src.len()
                {
                    return Err(ioerr("EOF reading footer offset"));
                }
                ext_off += 8;
            }

            let mut lengths = Vec::new();
            let mut mask = header_flags;
            while mask != 0 {
                if (mask & 1) != 0 {
                    lengths.push(read_varint_from_source(src, &mut ext_off)?);
                }
                mask >>= 1;
            }
            let sum: u64 = lengths.into_iter().try_fold(0u64, |acc, x| {
                acc.checked_add(x)
                    .ok_or_else(|| ioerr("Header extension length overflow"))
            })?;
            if ext_off
                .checked_add(sum)
                .ok_or_else(|| ioerr("Header extension overflow"))?
                > src.len()
            {
                return Err(ioerr("Header extensions overrun file"));
            }
        }

        Ok(Self {
            mode,
            m_variants,
            n_samples,
            fmt_byte: fmt,
            block_offsets,
            rec_types,
            rec_lens,
        })
    }
}

#[inline]
fn read_base128_varint(buf: &[u8], cursor: &mut usize) -> Result<u64, PipelineError> {
    let mut out: u64 = 0;
    let mut shift = 0;
    loop {
        if *cursor >= buf.len() {
            return Err(ioerr("Unexpected EOF in varint"));
        }
        let b = buf[*cursor];
        *cursor += 1;
        out |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            break;
        }
        shift += 7;
        if shift > 63 {
            return Err(ioerr("Varint too large"));
        }
    }
    Ok(out)
}

#[inline]
fn read_u24_le(buf: &[u8], cursor: &mut usize) -> Result<u32, PipelineError> {
    if *cursor + 3 > buf.len() {
        return Err(ioerr("EOF in u24"));
    }
    let v = u32::from_le_bytes([buf[*cursor], buf[*cursor + 1], buf[*cursor + 2], 0]);
    *cursor += 3;
    Ok(v)
}

#[inline]
fn read_bitarray_indices(
    buf: &[u8],
    cursor: &mut usize,
    nbits: usize,
) -> Result<Vec<usize>, PipelineError> {
    let nbytes = nbits.div_ceil(8);
    if *cursor + nbytes > buf.len() {
        return Err(ioerr("EOF in bitarray"));
    }
    let mut out = Vec::with_capacity(nbits.min(1024));
    for (j, &byte) in buf[*cursor..*cursor + nbytes].iter().enumerate() {
        for b in 0..8 {
            let bit = j * 8 + b;
            if bit >= nbits {
                break;
            }
            if (byte >> b) & 1 == 1 {
                out.push(bit);
            }
        }
    }
    *cursor += nbytes;
    Ok(out)
}

#[inline]
fn read_packed_fixed_width(
    buf: &[u8],
    cursor: &mut usize,
    width_bits: usize,
    count: usize,
) -> Result<Vec<u32>, PipelineError> {
    if width_bits == 0 {
        return Ok(vec![0; count]);
    }
    let total_bits = width_bits * count;
    let nbytes = total_bits.div_ceil(8);
    if *cursor + nbytes > buf.len() {
        return Err(ioerr("EOF in packed values"));
    }
    let slice = &buf[*cursor..*cursor + nbytes];
    let mut out = Vec::with_capacity(count);
    let mut bitpos = 0usize;
    for _ in 0..count {
        let mut acc = 0u32;
        for k in 0..width_bits {
            let bp = bitpos + k;
            let byte = slice[bp >> 3];
            let bit = (byte >> (bp & 7)) & 1;
            acc |= (bit as u32) << k;
        }
        out.push(acc);
        bitpos += width_bits;
    }
    *cursor += nbytes;
    Ok(out)
}

/// The bytes a difference list writes a sample number in: as many as the sample count takes, so
/// two for 256 people, although the last of them is number 255.
#[inline]
fn sample_id_bytes(n_samples: usize) -> usize {
    match n_samples {
        0..=0xff => 1,
        0x100..=0xffff => 2,
        0x1_0000..=0xff_ffff => 3,
        _ => 4,
    }
}

fn difflist_ids(
    buf: &[u8],
    cursor: &mut usize,
    n_samples: usize,
) -> Result<Vec<u32>, PipelineError> {
    let l = read_base128_varint(buf, cursor)? as usize;
    if l == 0 {
        return Ok(vec![]);
    }
    if l > n_samples {
        return Err(ioerr("Difflist names more people than the file holds"));
    }
    let g = l.div_ceil(64);
    let sid_bytes = sample_id_bytes(n_samples);

    let mut first_ids = Vec::with_capacity(g);
    for _ in 0..g {
        let v = match sid_bytes {
            1 => {
                if *cursor >= buf.len() {
                    return Err(ioerr("EOF in u8 first-ID"));
                }
                let v = buf[*cursor] as u32;
                *cursor += 1;
                v
            }
            2 => {
                if *cursor + 2 > buf.len() {
                    return Err(ioerr("EOF in u16 first-ID"));
                }
                let v = u16::from_le_bytes([buf[*cursor], buf[*cursor + 1]]) as u32;
                *cursor += 2;
                v
            }
            3 => read_u24_le(buf, cursor)?,
            _ => {
                if *cursor + 4 > buf.len() {
                    return Err(ioerr("EOF in u32 first-ID"));
                }
                let v = u32::from_le_bytes([
                    buf[*cursor],
                    buf[*cursor + 1],
                    buf[*cursor + 2],
                    buf[*cursor + 3],
                ]);
                *cursor += 4;
                v
            }
        };
        first_ids.push(v);
    }

    let mut group_delta_bytes = Vec::with_capacity(g.saturating_sub(1));
    if g > 1 {
        if *cursor + (g - 1) > buf.len() {
            return Err(ioerr("EOF in difflist group byte-lengths"));
        }
        for raw in &buf[*cursor..*cursor + g - 1] {
            group_delta_bytes.push((*raw as usize) + 63);
        }
        *cursor += g - 1;
    }

    let mut ids = Vec::with_capacity(l);
    let mut delta_cur = *cursor;

    for gi in 0..g {
        let group_elems = if gi < g - 1 { 64 } else { l - 64 * (g - 1) };
        if group_elems == 0 {
            return Err(ioerr("Empty difflist group"));
        }

        ids.push(first_ids[gi]);

        let start = delta_cur;
        for _ in 1..group_elems {
            let d = read_base128_varint(buf, &mut delta_cur)? as u32;
            let last = *ids.last().unwrap();
            ids.push(
                last.checked_add(d)
                    .ok_or_else(|| ioerr("Difflist delta overflow"))?,
            );
        }
        if gi < g - 1 {
            let used = delta_cur - start;
            let expected = group_delta_bytes[gi];
            if used != expected {
                return Err(ioerr("Difflist group byte-length mismatch"));
            }
        }
    }

    *cursor = delta_cur;
    if ids.len() != l {
        return Err(ioerr("Difflist decode count mismatch"));
    }
    if ids.iter().any(|&id| id as usize >= n_samples) {
        return Err(ioerr("Difflist names a person past the last"));
    }
    Ok(ids)
}

fn difflist_pairs(
    buf: &[u8],
    cursor: &mut usize,
    n_samples: usize,
) -> Result<Vec<(u32, u8)>, PipelineError> {
    let l = read_base128_varint(buf, cursor)? as usize;
    if l == 0 {
        return Ok(vec![]);
    }
    if l > n_samples {
        return Err(ioerr("Difflist names more people than the file holds"));
    }
    let g = l.div_ceil(64);
    let sid_bytes = sample_id_bytes(n_samples);

    let mut first_ids = Vec::with_capacity(g);
    for _ in 0..g {
        let v = match sid_bytes {
            1 => {
                if *cursor >= buf.len() {
                    return Err(ioerr("EOF in u8 first-ID"));
                }
                let v = buf[*cursor] as u32;
                *cursor += 1;
                v
            }
            2 => {
                if *cursor + 2 > buf.len() {
                    return Err(ioerr("EOF in u16 first-ID"));
                }
                let v = u16::from_le_bytes([buf[*cursor], buf[*cursor + 1]]) as u32;
                *cursor += 2;
                v
            }
            3 => read_u24_le(buf, cursor)?,
            _ => {
                if *cursor + 4 > buf.len() {
                    return Err(ioerr("EOF in u32 first-ID"));
                }
                let v = u32::from_le_bytes([
                    buf[*cursor],
                    buf[*cursor + 1],
                    buf[*cursor + 2],
                    buf[*cursor + 3],
                ]);
                *cursor += 4;
                v
            }
        };
        first_ids.push(v);
    }

    let mut group_delta_bytes = Vec::with_capacity(g.saturating_sub(1));
    if g > 1 {
        if *cursor + (g - 1) > buf.len() {
            return Err(ioerr("EOF in difflist group byte-lengths"));
        }
        for raw in &buf[*cursor..*cursor + g - 1] {
            group_delta_bytes.push((*raw as usize) + 63);
        }
        *cursor += g - 1;
    }

    let vals_packed = l.div_ceil(4);
    if *cursor + vals_packed > buf.len() {
        return Err(ioerr("EOF in difflist values"));
    }
    let mut vals = Vec::with_capacity(l);
    for i in 0..vals_packed {
        let b = buf[*cursor + i];
        vals.push(b & 0b11);
        if vals.len() == l {
            break;
        }
        vals.push((b >> 2) & 0b11);
        if vals.len() == l {
            break;
        }
        vals.push((b >> 4) & 0b11);
        if vals.len() == l {
            break;
        }
        vals.push((b >> 6) & 0b11);
    }
    *cursor += vals_packed;

    let mut ids = Vec::with_capacity(l);
    let mut delta_cur = *cursor;

    for gi in 0..g {
        let group_elems = if gi < g - 1 { 64 } else { l - 64 * (g - 1) };
        if group_elems == 0 {
            return Err(ioerr("Empty difflist group"));
        }

        ids.push(first_ids[gi]);

        let start = delta_cur;
        for _ in 1..group_elems {
            let d = read_base128_varint(buf, &mut delta_cur)? as u32;
            let last = *ids.last().unwrap();
            ids.push(
                last.checked_add(d)
                    .ok_or_else(|| ioerr("Difflist delta overflow"))?,
            );
        }
        if gi < g - 1 {
            let used = delta_cur - start;
            let expected = group_delta_bytes[gi];
            if used != expected {
                return Err(ioerr("Difflist group byte-length mismatch"));
            }
        }
    }

    *cursor = delta_cur;
    if ids.len() != l || vals.len() != l {
        return Err(ioerr("Difflist decode count mismatch"));
    }
    if ids.iter().any(|&id| id as usize >= n_samples) {
        return Err(ioerr("Difflist names a person past the last"));
    }
    Ok(ids.into_iter().zip(vals.into_iter()).collect())
}

/// Record spacing of the sparse offset index. A lookup sums at most
/// `OFFSET_STRIDE - 1` record lengths instead of walking to the start of the
/// 2^16-record variant block, which would be up to 65535 additions per variant.
/// The table itself costs `8 * m_variants / OFFSET_STRIDE` bytes — about 1 MB
/// for a WGS chr1 with 8.45M variants.
const OFFSET_STRIDE: usize = 64;

/// Where the records of a fixed-width file start: past the header and, where its control byte
/// asks for them, a bit for each variant.
fn fixhard_body_offset(hdr: &PgenHeader) -> u64 {
    let bits = if hdr.fmt_byte >> 6 == 3 {
        u64::from(hdr.m_variants).div_ceil(8)
    } else {
        0
    };
    12 + bits
}

/// Precomputes the absolute file offset of every `OFFSET_STRIDE`-th record.
///
/// Record offsets are only recoverable by summing record lengths from the start
/// of the enclosing 2^16-record variant block. Doing that per lookup makes
/// sparse access quadratic in the block size; doing it once here makes every
/// later lookup bounded by `OFFSET_STRIDE`.
fn build_stride_offsets(hdr: &PgenHeader, n_samples: usize) -> Result<Vec<u64>, PipelineError> {
    let m = hdr.m_variants as usize;
    if m == 0 {
        return Ok(Vec::new());
    }
    let entries = m.div_ceil(OFFSET_STRIDE);

    match hdr.mode {
        PgenMode::FixHard => {
            let base = fixhard_body_offset(hdr);
            let rec_len = n_samples.div_ceil(4) as u64;
            Ok((0..entries)
                .map(|k| base + (k * OFFSET_STRIDE) as u64 * rec_len)
                .collect())
        }
        PgenMode::Var | PgenMode::VarIgnorable => {
            if hdr.rec_lens.len() < m {
                return Err(ioerr("Header record-length table is short"));
            }
            let mut out = Vec::with_capacity(entries);
            let mut off = 0u64;
            for idx in 0..m {
                // Every 2^16 records the file gives an authoritative offset;
                // restarting from it keeps this exact rather than cumulative.
                if idx % 65536 == 0 {
                    off = *hdr
                        .block_offsets
                        .get(idx >> 16)
                        .ok_or_else(|| ioerr("Missing block offset"))?;
                }
                if idx % OFFSET_STRIDE == 0 {
                    out.push(off);
                }
                off = off
                    .checked_add(hdr.rec_lens[idx] as u64)
                    .ok_or_else(|| ioerr("Record offset overflow"))?;
            }
            Ok(out)
        }
        _ => Ok(Vec::new()),
    }
}

pub(crate) struct PgenDecoder {
    src: Arc<dyn ByteRangeSource>,
    hdr: Arc<PgenHeader>,
    n: usize,
    scratch: Vec<u8>,
    /// Absolute file offset of record `k * OFFSET_STRIDE`.
    stride_offsets: Arc<[u64]>,
    /// Raw (pre-projection) genotype categories of the LD anchor identified by
    /// `anchor_idx`. An LD-compressed record diffs against the most recent
    /// *non*-LD-compressed record in its block, so decoding record `i` out of
    /// order requires locating and decoding that anchor rather than trusting
    /// whatever was decoded last.
    anchor_idx: Option<usize>,
    anchor_cats: Vec<u8>,
    /// Reused per-decode scratch so a scoring run doing millions of variant
    /// reads does not allocate two sample-sized buffers per variant.
    cats_buf: Vec<u8>,
    /// Scratch and LD anchor of `try_decode_packed_block`.
    packed: PackedScratch,
    alt_counts: Arc<[u16]>,
    /// Tallies what the hard-call projection discards, and says so out loud
    /// once it has seen enough records to mean it. The decoders of one `.pgen`
    /// share it.
    dosage_meter: Arc<DosageCoercionMeter>,
}

impl PgenDecoder {
    pub(crate) fn new(
        src: Arc<dyn ByteRangeSource>,
        hdr: PgenHeader,
        n_samples_from_psam: usize,
        in_variants: usize,
        alt_counts: Vec<u16>,
    ) -> Result<Self, PipelineError> {
        match hdr.mode {
            PgenMode::Bed => return Err(ioerr("a .bed has no records to decode")),
            PgenMode::FixDosage | PgenMode::FixPhDosage => {
                return Err(ioerr(
                    "The .pgen stores dosages in fixed-width records, which gnomon does not read; re-encode it with `plink2 --pgen ... --make-pgen`",
                ));
            }
            _ => {}
        }

        if hdr.m_variants as usize != in_variants {
            return Err(PipelineError::Io(format!(
                "Variant count mismatch: .pgen header {0} vs .pvar {1}",
                hdr.m_variants, in_variants
            )));
        }

        if hdr.n_samples as usize != n_samples_from_psam && hdr.n_samples != 0 {
            return Err(PipelineError::Io(format!(
                "Sample count mismatch: .pgen {0} vs .psam {1}",
                hdr.n_samples, n_samples_from_psam
            )));
        }

        if hdr.mode == PgenMode::FixHard {
            let record = n_samples_from_psam.div_ceil(4) as u64;
            let expected = fixhard_body_offset(&hdr) + in_variants as u64 * record;
            if src.len() != expected {
                return Err(PipelineError::Io(format!(
                    "The .pgen holds {} bytes, not the {expected} of {in_variants} variants and {n_samples_from_psam} people: it is truncated or damaged",
                    src.len()
                )));
            }
        }

        let stride_offsets = build_stride_offsets(&hdr, n_samples_from_psam)?;

        Ok(Self {
            src,
            hdr: Arc::new(hdr),
            n: n_samples_from_psam,
            scratch: Vec::new(),
            stride_offsets: Arc::from(stride_offsets),
            anchor_idx: None,
            anchor_cats: Vec::new(),
            cats_buf: Vec::new(),
            packed: PackedScratch::default(),
            alt_counts: Arc::from(alt_counts),
            dosage_meter: Arc::new(DosageCoercionMeter::new(n_samples_from_psam, in_variants)),
        })
    }

    /// A decoder over the same file, index and coercion meter with its own
    /// scratch buffers and LD anchor, so separate threads can decode at once.
    fn fork(&self) -> Self {
        Self {
            src: Arc::clone(&self.src),
            hdr: Arc::clone(&self.hdr),
            n: self.n,
            scratch: Vec::new(),
            stride_offsets: Arc::clone(&self.stride_offsets),
            anchor_idx: None,
            anchor_cats: Vec::new(),
            cats_buf: Vec::new(),
            packed: PackedScratch::default(),
            alt_counts: Arc::clone(&self.alt_counts),
            dosage_meter: Arc::clone(&self.dosage_meter),
        }
    }

    fn record_offset_len(&self, idx: usize) -> Result<(u64, usize, u8), PipelineError> {
        match self.hdr.mode {
            PgenMode::FixHard => {
                let rec_len = self.n.div_ceil(4);
                let base = fixhard_body_offset(&self.hdr);
                Ok((base + (idx as u64) * (rec_len as u64), rec_len, 0))
            }
            PgenMode::Var | PgenMode::VarIgnorable => {
                // Start from the nearest indexed record rather than the start of
                // the 2^16 variant block, so a lookup costs at most
                // `OFFSET_STRIDE - 1` additions regardless of where in the block
                // `idx` falls.
                let anchor = idx / OFFSET_STRIDE;
                let mut off = *self
                    .stride_offsets
                    .get(anchor)
                    .ok_or_else(|| ioerr("Missing stride offset"))?;
                let mut cursor = anchor * OFFSET_STRIDE;
                while cursor < idx {
                    off += *self
                        .hdr
                        .rec_lens
                        .get(cursor)
                        .ok_or_else(|| ioerr("Missing rec_len"))? as u64;
                    cursor += 1;
                }
                let rec_len = *self
                    .hdr
                    .rec_lens
                    .get(idx)
                    .ok_or_else(|| ioerr("Missing rec_len"))?
                    as usize;
                let rec_ty = *self
                    .hdr
                    .rec_types
                    .get(idx)
                    .ok_or_else(|| ioerr("Missing rec_type"))?;
                Ok((off, rec_len, rec_ty))
            }
            _ => Err(ioerr("Unsupported PGEN mode")),
        }
    }

    /// As [`DecoderPool::record_ranges`].
    fn record_ranges(&self, idx: usize) -> Result<[std::ops::Range<u64>; 2], PipelineError> {
        let range = |idx| {
            self.record_offset_len(idx)
                .map(|(offset, len, _)| offset..offset + len as u64)
        };
        let (_, _, kind) = self.record_offset_len(idx)?;
        let anchor = if matches!(kind & 0x07, 2 | 3) {
            range(self.ld_anchor_index(idx)?)?
        } else {
            0..0
        };
        Ok([range(idx)?, anchor])
    }

    /// Reads record `idx` into `self.scratch`, returning its byte length and
    /// record type.
    fn load_record(&mut self, idx: usize) -> Result<(usize, u8), PipelineError> {
        let (off, len, rec_ty) = self.record_offset_len(idx)?;
        if self.scratch.len() < len {
            self.scratch.resize(len, 0);
        }
        self.src.read_at(off, &mut self.scratch[..len])?;
        Ok((len, rec_ty))
    }

    /// Locates the record an LD-compressed record at `idx` diffs against: the
    /// most recent record in the same 2^16 variant block whose main track is not
    /// itself LD-compressed.
    fn ld_anchor_index(&self, idx: usize) -> Result<usize, PipelineError> {
        let block_start = idx & !0xffff;
        let mut j = idx;
        while j > block_start {
            j -= 1;
            let ty = *self
                .hdr
                .rec_types
                .get(j)
                .ok_or_else(|| ioerr("Missing rec_type while resolving LD anchor"))?;
            if !matches!(ty & 0x07, 2 | 3) {
                return Ok(j);
            }
        }
        Err(ioerr(
            "LD-compressed record has no anchor in its variant block",
        ))
    }

    /// Ensures `self.anchor_cats` holds the raw categories of the LD anchor for
    /// `target`, decoding that anchor record if it is not already cached.
    ///
    /// Sparse scoring runs touch variants in arbitrary order, so the anchor can
    /// never be assumed to be whatever was decoded most recently.
    fn ensure_anchor(&mut self, target: usize) -> Result<(), PipelineError> {
        let anchor_idx = self.ld_anchor_index(target)?;
        if self.anchor_idx == Some(anchor_idx) && self.anchor_cats.len() == self.n {
            return Ok(());
        }

        // Invalidate first: if decoding fails midway we must not leave a stale
        // index pointing at partially-written categories.
        self.anchor_idx = None;

        let (len, rec_ty) = self.load_record(anchor_idx)?;
        let main_kind = rec_ty & 0x07;
        if matches!(main_kind, 2 | 3) {
            return Err(ioerr("LD anchor is itself LD-compressed"));
        }
        let n = self.n;
        let mut cursor = 0usize;
        let Self {
            scratch,
            anchor_cats,
            ..
        } = self;
        decode_main_track_into(
            &scratch[..len],
            &mut cursor,
            n,
            main_kind,
            None,
            anchor_cats,
        )?;

        self.anchor_idx = Some(anchor_idx);
        Ok(())
    }

    fn decode_variant_hardcalls(
        &mut self,
        in_idx: u32,
        alt_ord_1b: u16,
        dst: &mut [u8],
        sample_ploidy: Option<&[u8]>,
    ) -> Result<(), PipelineError> {
        self.decode_variant(in_idx, alt_ord_1b, dst, sample_ploidy, None)
    }

    /// Decodes a record's hard calls into `dst`. A stored dosage is rounded into a missing one, or,
    /// with `kept`, every person's copies of the ALT are written there, dosages first.
    fn decode_variant(
        &mut self,
        in_idx: u32,
        alt_ord_1b: u16,
        dst: &mut [u8],
        sample_ploidy: Option<&[u8]>,
        mut kept: Option<&mut [i32]>,
    ) -> Result<(), PipelineError> {
        if dst.len() != self.n {
            return Err(ioerr("Hardcall buffer length must equal sample count"));
        }
        if let Some(ploidy) = sample_ploidy
            && ploidy.len() != self.n
        {
            return Err(ioerr("Sample ploidy length mismatch"));
        }
        let idx = in_idx as usize;
        if idx >= self.hdr.m_variants as usize {
            return Err(ioerr("Variant index out of bounds"));
        }

        let n = self.n;
        let alt_count = self.alt_counts.get(idx).copied().unwrap_or(0);

        // Peek at the record type first: an LD-compressed record needs its
        // anchor decoded before we overwrite the scratch buffer with the target
        // record.
        let (_, _, rec_ty) = self.record_offset_len(idx)?;
        let main_kind = rec_ty & 0x07;
        if matches!(main_kind, 2 | 3) {
            if (idx & 0xffff) == 0 {
                return Err(ioerr("LD-compressed record at block start"));
            }
            self.ensure_anchor(idx)?;
        }

        let (len, rec_ty) = self.load_record(idx)?;
        let mut cursor = 0usize;

        // Disjoint field borrows: the record bytes, the anchor categories, the
        // category output buffer and the coercion meter are all owned by
        // `self`.
        let Self {
            scratch,
            anchor_cats,
            cats_buf,
            dosage_meter,
            ..
        } = self;
        let buf = &scratch[..len];
        let anchor = if matches!(main_kind, 2 | 3) {
            Some(anchor_cats.as_slice())
        } else {
            None
        };
        decode_main_track_into(buf, &mut cursor, n, main_kind, anchor, cats_buf)?;
        let cats = cats_buf.as_mut_slice();

        let has_multiallelic = (rec_ty & 0b0000_1000) != 0;
        let mut a1dosage = vec![255u8; n];
        // The phase track covers every heterozygous call, those of two ALTs among them.
        let mut hets_of_alts = 0usize;
        if has_multiallelic {
            hets_of_alts = apply_multiallelic_and_project(
                buf,
                &mut cursor,
                n,
                cats,
                alt_count,
                alt_ord_1b,
                &mut a1dosage,
            )?;
        } else if alt_count > 1 && alt_ord_1b > 1 {
            // No patch track means no sample carries any ALT past the first, so
            // a later ALT's row is zero copies wherever the sample is called and
            // missing where it is not.
            for (dosage, &cat) in a1dosage.iter_mut().zip(cats.iter()) {
                *dosage = if cat == 3 { 255 } else { 0 };
            }
        } else {
            cats_to_a1dosage(&mut a1dosage, cats);
        }

        if (rec_ty & 0b0001_0000) != 0 {
            if cursor >= len {
                return Err(PipelineError::Io(format!(
                    "EOF in phase header (variant #{idx})"
                )));
            }
            let start = cursor;
            let mut bit_cursor = 0usize;
            let phasepresent = (buf[start] & 1) == 1;
            bit_cursor += 1;
            let h = cats.iter().filter(|&&c| c == 1).count() + hets_of_alts;
            let mut phased_count = h;
            if phasepresent {
                let mut present_count = 0usize;
                for _ in 0..h {
                    let bit_idx = bit_cursor;
                    let byte_idx = start + (bit_idx >> 3);
                    if byte_idx >= len {
                        return Err(PipelineError::Io(format!(
                            "EOF in phase presence (variant #{idx})"
                        )));
                    }
                    let byte = buf[byte_idx];
                    if (byte >> (bit_idx & 7)) & 1 == 1 {
                        present_count += 1;
                    }
                    bit_cursor += 1;
                }
                phased_count = present_count;
                if bit_cursor & 7 != 0 {
                    bit_cursor += 8 - (bit_cursor & 7);
                }
            }
            for _ in 0..phased_count {
                let bit_idx = bit_cursor;
                let byte_idx = start + (bit_idx >> 3);
                if byte_idx >= len {
                    return Err(PipelineError::Io(format!(
                        "EOF in phase info (variant #{idx})"
                    )));
                }
                bit_cursor += 1;
            }
            let bytes_needed = bit_cursor.div_ceil(8);
            if start + bytes_needed > len {
                return Err(PipelineError::Io(format!(
                    "EOF in phase track (variant #{idx})"
                )));
            }
            cursor = start + bytes_needed;
        }

        let has_dosage = (rec_ty & 0b0110_0000) != 0;
        if let Some(kept) = kept.as_deref_mut() {
            if kept.len() != n {
                return Err(ioerr("Dosage buffer length must equal sample count"));
            }
            if has_dosage && alt_count > 1 {
                return Err(ioerr(
                    "it stores dosages of several ALT alleles, which plink2 does not read either; split it by allele",
                ));
            }
            for (copies, &call) in kept.iter_mut().zip(&a1dosage) {
                *copies = if call == 255 { i32::MIN } else { i32::from(call) << 14 };
            }
        }

        // Multiallelic dosage tracks (#5-#10) are intentionally ignored for
        // alternate alleles beyond the first; keep hard-call derived values
        // (which may remain missing).
        let decode_dosage = alt_count <= 1 || alt_ord_1b == 1;

        // Account for this input variant at most once for the life of the
        // process, and only on a visit that actually reads its dosage track.
        // Both halves matter: a multiallelic record is re-decoded once per ALT,
        // and a multi-pass consumer (block Lanczos re-streams the matrix every
        // iteration) re-decodes every record once per pass. A visit that skips
        // the dosage track leaves the variant unclaimed, so a later
        // representative visit can still count it.
        let meter: &DosageCoercionMeter = &**dosage_meter;
        let accounting = kept.is_none() && (!has_dosage || decode_dosage) && meter.claim(idx);
        if accounting {
            meter.note_variant(has_dosage);
        }
        let entry_meter = accounting.then_some(meter);

        let mut dosage_entries = 0usize;
        if has_dosage {
            let b5 = (rec_ty & 0b0010_0000) != 0;
            let b6 = (rec_ty & 0b0100_0000) != 0;

            if b5 && !b6 {
                let ids = difflist_ids(buf, &mut cursor, n)?;
                let cnt = ids.len();
                let need = cnt * 2;
                if cursor + need > len {
                    return Err(PipelineError::Io(format!(
                        "EOF in dosage values (variant #{idx})"
                    )));
                }
                if decode_dosage {
                    for (i, &sid) in ids.iter().enumerate() {
                        let v = u16::from_le_bytes([buf[cursor + 2 * i], buf[cursor + 2 * i + 1]]);
                        let s = sid as usize;
                        match kept.as_deref_mut() {
                            Some(kept) => keep_dosage(kept, s, v)?,
                            None => absorb_dosage_entry(&mut a1dosage, s, v, sample_ploidy, entry_meter),
                        }
                    }
                }
                cursor += need;
                dosage_entries = cnt;
            } else if !b5 && b6 {
                let need = n * 2;
                if cursor + need > len {
                    return Err(PipelineError::Io(format!(
                        "EOF in dense dosage values (variant #{idx})"
                    )));
                }
                if decode_dosage {
                    for s in 0..n {
                        let v = u16::from_le_bytes([buf[cursor + 2 * s], buf[cursor + 2 * s + 1]]);
                        match kept.as_deref_mut() {
                            Some(kept) => keep_dosage(kept, s, v)?,
                            None => absorb_dosage_entry(&mut a1dosage, s, v, sample_ploidy, entry_meter),
                        }
                    }
                }
                cursor += need;
                dosage_entries = n;
            } else {
                let present = read_bitarray_indices(buf, &mut cursor, n)?;
                let cnt = present.len();
                let need = cnt * 2;
                if cursor + need > len {
                    return Err(PipelineError::Io(format!(
                        "EOF in sparse dosage values (variant #{idx})"
                    )));
                }
                if decode_dosage {
                    for (i, &s) in present.iter().enumerate() {
                        let v = u16::from_le_bytes([buf[cursor + 2 * i], buf[cursor + 2 * i + 1]]);
                        match kept.as_deref_mut() {
                            Some(kept) => keep_dosage(kept, s, v)?,
                            None => absorb_dosage_entry(&mut a1dosage, s, v, sample_ploidy, entry_meter),
                        }
                    }
                }
                cursor += need;
                dosage_entries = cnt;
            }
        }

        if (rec_ty & 0b1000_0000) != 0 {
            if !has_dosage {
                return Err(PipelineError::Io(format!(
                    "Phased dosage track present without dosage (variant #{idx})"
                )));
            }
            let b5 = (rec_ty & 0b0010_0000) != 0;
            let b6 = (rec_ty & 0b0100_0000) != 0;
            if !b5 && b6 {
                let need = n * 2;
                if cursor + need > len {
                    return Err(PipelineError::Io(format!(
                        "EOF in phased dense dosage values (variant #{idx})"
                    )));
                }
                cursor += need;
            } else {
                let d = dosage_entries;
                let nbytes = d.div_ceil(8);
                if cursor + nbytes > len {
                    return Err(PipelineError::Io(format!(
                        "EOF in phased dosage presence (variant #{idx})"
                    )));
                }
                let mut present_count = 0usize;
                for bit in 0..d {
                    let byte = buf[cursor + (bit >> 3)];
                    if (byte >> (bit & 7)) & 1 == 1 {
                        present_count += 1;
                    }
                }
                cursor += nbytes;
                let need = present_count * 2;
                if cursor + need > len {
                    return Err(PipelineError::Io(format!(
                        "EOF in phased dosage values (variant #{idx})"
                    )));
                }
                cursor += need;
            }
        }

        match len.checked_sub(cursor) {
            Some(0) => {}
            Some(remaining) => {
                return Err(PipelineError::Io(format!(
                    "Trailing data ({remaining} bytes) after variant #{idx}"
                )));
            }
            None => {
                return Err(PipelineError::Io(format!(
                    "Cursor advanced beyond end of record for variant #{idx}"
                )));
            }
        }

        // Only on a visit that changed the counts: the verdict cannot move
        // otherwise, and a scoring run re-reads records far more often than it
        // discovers them.
        if accounting {
            meter.maybe_report();
        }

        dst.copy_from_slice(&a1dosage);
        Ok(())
    }

    /// Decodes record `in_idx` straight into packed PLINK 1.9 `block` when its
    /// hard calls need no per-sample projection: no multiallelic patch track and
    /// no dosage track.
    ///
    /// Returns false, leaving `block` unspecified, for any other record and for
    /// a record this path cannot validate. `decode_variant_hardcalls` then
    /// decodes it and raises its errors, so the two paths agree on every block,
    /// every error and every coercion-meter count.
    fn try_decode_packed_block(&mut self, in_idx: u32, block: &mut [u8]) -> bool {
        let idx = in_idx as usize;
        let n = self.n;
        if idx >= self.hdr.m_variants as usize || block.len() != n.div_ceil(4) {
            return false;
        }
        let Ok((_, _, rec_ty)) = self.record_offset_len(idx) else {
            return false;
        };
        if rec_ty & 0b1110_1000 != 0 {
            return false;
        }
        let main_kind = rec_ty & 0x07;
        let ld_compressed = matches!(main_kind, 2 | 3);
        if ld_compressed && ((idx & 0xffff) == 0 || self.ensure_packed_anchor(idx).is_err()) {
            return false;
        }
        let Ok((len, _)) = self.load_record(idx) else {
            return false;
        };

        let Self {
            scratch,
            packed,
            dosage_meter,
            ..
        } = self;
        let buf = &scratch[..len];
        let mut cursor = 0usize;
        let anchor = ld_compressed.then_some(packed.anchor.as_slice());
        if decode_main_track_packed(buf, &mut cursor, n, main_kind, anchor, &mut packed.cats)
            .is_err()
        {
            return false;
        }
        if (rec_ty & 0b0001_0000) != 0
            && skip_phase_track(buf, &mut cursor, packed_het_count(&packed.cats, n)).is_err()
        {
            return false;
        }
        if cursor != len {
            return false;
        }

        let meter: &DosageCoercionMeter = dosage_meter;
        if meter.claim(idx) {
            meter.note_variant(false);
            meter.maybe_report();
        }

        write_packed_calls(&packed.cats, n, block);
        if !ld_compressed {
            // Later LD-compressed records in this variant block diff against it.
            std::mem::swap(&mut packed.cats, &mut packed.anchor);
            packed.anchor_idx = Some(idx);
        }
        true
    }

    /// `ensure_anchor` for the packed path: leaves the raw categories of the LD
    /// anchor for `target` in `self.packed.anchor`.
    fn ensure_packed_anchor(&mut self, target: usize) -> Result<(), PipelineError> {
        let anchor_idx = self.ld_anchor_index(target)?;
        if self.packed.anchor_idx == Some(anchor_idx) {
            return Ok(());
        }
        self.packed.anchor_idx = None;

        let (len, rec_ty) = self.load_record(anchor_idx)?;
        let main_kind = rec_ty & 0x07;
        if matches!(main_kind, 2 | 3) {
            return Err(ioerr("LD anchor is itself LD-compressed"));
        }
        let n = self.n;
        let Self {
            scratch, packed, ..
        } = self;
        let mut cursor = 0usize;
        decode_main_track_packed(
            &scratch[..len],
            &mut cursor,
            n,
            main_kind,
            None,
            &mut packed.anchor,
        )?;
        packed.anchor_idx = Some(anchor_idx);
        Ok(())
    }
}

/// Scratch for decoding records straight into packed PLINK blocks. Categories
/// are packed two bits per sample, sample `i` at bits `2 * (i % 32)` of word
/// `i / 32`, the layout of a type-0 main track read as little-endian words.
#[derive(Default)]
struct PackedScratch {
    /// Raw categories of the record being decoded.
    cats: Vec<u64>,
    /// Raw categories of the LD anchor `anchor_idx`.
    anchor: Vec<u64>,
    anchor_idx: Option<usize>,
}

/// The low bit of every two-bit field.
const LOW_BITS: u64 = 0x5555_5555_5555_5555;

/// `decode_main_track_into` into packed categories. Fields past the last
/// sample are left unspecified.
fn decode_main_track_packed(
    buf: &[u8],
    cursor: &mut usize,
    n: usize,
    main_kind: u8,
    anchor: Option<&[u64]>,
    cats: &mut Vec<u64>,
) -> Result<(), PipelineError> {
    let len = buf.len();
    let words = n.div_ceil(32);
    cats.clear();
    cats.resize(words, 0);

    match main_kind {
        0 => {
            let need = n.div_ceil(4);
            if *cursor + need > len {
                return Err(ioerr("Truncated type-0 main track"));
            }
            // Whole words are loaded as words; only the last, short one is copied
            // into a zeroed word.
            let (whole, rest) = buf[*cursor..*cursor + need].as_chunks::<8>();
            for (word, bytes) in cats.iter_mut().zip(whole) {
                *word = u64::from_le_bytes(*bytes);
            }
            if !rest.is_empty() {
                let mut chunk = [0u8; 8];
                chunk[..rest.len()].copy_from_slice(rest);
                cats[whole.len()] = u64::from_le_bytes(chunk);
            }
            *cursor += need;
        }
        1 => {
            if *cursor >= len {
                return Err(ioerr("Truncated type-1 header byte"));
            }
            let pair = buf[*cursor];
            *cursor += 1;
            let (low, high) = match pair {
                1 => (0u8, 1),
                2 => (0, 2),
                3 => (0, 3),
                5 => (1, 2),
                6 => (1, 3),
                9 => (2, 3),
                _ => return Err(ioerr("Invalid 1-bit pair code")),
            };
            let nbytes = n.div_ceil(8);
            if *cursor + nbytes > len {
                return Err(ioerr("EOF in bitarray"));
            }
            let low_fields = repeated_category(low);
            let high_fields = repeated_category(high);
            let categories = |bits: u32| {
                let set = spread_to_low_bits(bits);
                let fields = set | (set << 1);
                (low_fields & !fields) | (high_fields & fields)
            };
            let (whole, rest) = buf[*cursor..*cursor + nbytes].as_chunks::<4>();
            for (word, bytes) in cats.iter_mut().zip(whole) {
                *word = categories(u32::from_le_bytes(*bytes));
            }
            if !rest.is_empty() {
                let mut chunk = [0u8; 4];
                chunk[..rest.len()].copy_from_slice(rest);
                cats[whole.len()] = categories(u32::from_le_bytes(chunk));
            }
            *cursor += nbytes;
            patch_packed_categories(buf, cursor, n, cats)?;
        }
        2 | 3 => {
            let anchor = anchor.ok_or_else(|| ioerr("Missing LD anchor"))?;
            if anchor.len() != words {
                return Err(ioerr("LD anchor sample-count mismatch"));
            }
            cats.copy_from_slice(anchor);
            patch_packed_categories(buf, cursor, n, cats)?;
            if main_kind == 3 {
                // Swap REF and ALT homozygotes: flip the high bit where the low
                // bit is clear.
                for word in cats.iter_mut() {
                    let low = *word & LOW_BITS;
                    let high = (*word >> 1) & LOW_BITS;
                    *word = low | ((high ^ (!low & LOW_BITS)) << 1);
                }
            }
        }
        4 | 6 | 7 => {
            let category = match main_kind {
                4 => 0u8,
                6 => 2,
                _ => 3,
            };
            cats.fill(repeated_category(category));
            patch_packed_categories(buf, cursor, n, cats)?;
        }
        // Everyone is called and carries the REF twice: the track is empty.
        5 => cats.fill(repeated_category(0)),
        _ => {
            return Err(PipelineError::Io(format!(
                "Unsupported main-track type {main_kind}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn repeated_category(category: u8) -> u64 {
    u64::from(category) * LOW_BITS
}

/// Moves bit `i` of `bits` to bit `2 * i`.
#[inline]
fn spread_to_low_bits(bits: u32) -> u64 {
    let mut x = u64::from(bits);
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & LOW_BITS
}

fn patch_packed_categories(
    buf: &[u8],
    cursor: &mut usize,
    n: usize,
    cats: &mut [u64],
) -> Result<(), PipelineError> {
    for (sid, val) in difflist_pairs(buf, cursor, n)? {
        let sample = sid as usize;
        if sample < n {
            let shift = 2 * (sample % 32);
            let word = &mut cats[sample / 32];
            *word = (*word & !(0b11 << shift)) | (u64::from(val) << shift);
        }
    }
    Ok(())
}

/// Samples in category 1 (heterozygous).
fn packed_het_count(cats: &[u64], n: usize) -> usize {
    let mut count = 0usize;
    for (w, &word) in cats.iter().enumerate() {
        let mut het = word & !(word >> 1) & LOW_BITS;
        let samples_in_word = (n - w * 32).min(32);
        if samples_in_word < 32 {
            het &= (1u64 << (2 * samples_in_word)) - 1;
        }
        count += het.count_ones() as usize;
    }
    count
}

/// Steps `cursor` over a phase track for `het` heterozygous samples, with the
/// bounds checks `decode_variant_hardcalls` applies.
fn skip_phase_track(buf: &[u8], cursor: &mut usize, het: usize) -> Result<(), PipelineError> {
    let len = buf.len();
    let start = *cursor;
    if start >= len {
        return Err(ioerr("EOF in phase header"));
    }
    let mut bit_cursor = 1usize;
    let mut phased = het;
    if (buf[start] & 1) == 1 {
        if het > 0 && start + (het >> 3) >= len {
            return Err(ioerr("EOF in phase presence"));
        }
        phased = count_set_bits(&buf[start..], 1, het);
        bit_cursor = (1 + het).next_multiple_of(8);
    }
    if phased > 0 && start + ((bit_cursor + phased - 1) >> 3) >= len {
        return Err(ioerr("EOF in phase info"));
    }
    bit_cursor += phased;
    let bytes_needed = bit_cursor.div_ceil(8);
    if start + bytes_needed > len {
        return Err(ioerr("EOF in phase track"));
    }
    *cursor = start + bytes_needed;
    Ok(())
}

/// Set bits among bits `start..start + count` of `bytes`, least significant
/// bit of each byte first.
fn count_set_bits(bytes: &[u8], start: usize, count: usize) -> usize {
    let end = start + count;
    let mut bit = start;
    let mut set = 0usize;
    while bit < end && (bit & 7) != 0 {
        set += usize::from((bytes[bit >> 3] >> (bit & 7)) & 1);
        bit += 1;
    }
    while bit + 8 <= end {
        set += bytes[bit >> 3].count_ones() as usize;
        bit += 8;
    }
    while bit < end {
        set += usize::from((bytes[bit >> 3] >> (bit & 7)) & 1);
        bit += 1;
    }
    set
}

/// Writes packed categories as PLINK 1.9 codes for A1 = ALT, the codes
/// `cats_to_a1dosage` and `pack_hard_calls` give together: hom REF 11,
/// het 10, hom ALT 00, missing and padding 01.
fn write_packed_calls(cats: &[u64], n: usize, block: &mut [u8]) {
    let codes = |word: u64| {
        let low = word & LOW_BITS;
        let high = (word >> 1) & LOW_BITS;
        let out_low = !(low ^ high) & LOW_BITS;
        let out_high = !high & LOW_BITS;
        (out_low | (out_high << 1)).to_le_bytes()
    };
    // Whole words are stored as words; only the last, short one is copied.
    let (whole, rest) = block.as_chunks_mut::<8>();
    for (chunk, &word) in whole.iter_mut().zip(cats) {
        *chunk = codes(word);
    }
    if let Some(&word) = cats.get(whole.len())
        && !rest.is_empty()
    {
        rest.copy_from_slice(&codes(word)[..rest.len()]);
    }
    let tail = n % 4;
    if tail != 0
        && let Some(last) = block.last_mut()
    {
        let kept = (1u8 << (2 * tail)) - 1;
        *last = (*last & kept) | (0x55 & !kept);
    }
}

/// Fills `cats` with the raw 2-bit genotype categories encoded by the main data
/// track at `cursor`, advancing `cursor` past it.
///
/// "Raw" means pre-projection: no multiallelic patching, ploidy coercion, or
/// dosage overlay is applied. That is exactly the form an LD-compressed record
/// diffs against, so the same output can be cached and reused as an anchor.
fn decode_main_track_into(
    buf: &[u8],
    cursor: &mut usize,
    n: usize,
    main_kind: u8,
    anchor: Option<&[u8]>,
    cats: &mut Vec<u8>,
) -> Result<(), PipelineError> {
    let len = buf.len();
    cats.clear();
    cats.resize(n, 3);

    match main_kind {
        0 => {
            let need = n.div_ceil(4);
            if *cursor + need > len {
                return Err(ioerr("Truncated type-0 main track"));
            }
            unpack_pgen2bit_to_categories(&buf[*cursor..*cursor + need], cats, n);
            *cursor += need;
        }
        1 => {
            if *cursor >= len {
                return Err(ioerr("Truncated type-1 header byte"));
            }
            let pair = buf[*cursor];
            *cursor += 1;
            let (low, high) = match pair {
                1 => (0u8, 1),
                2 => (0, 2),
                3 => (0, 3),
                5 => (1, 2),
                6 => (1, 3),
                9 => (2, 3),
                _ => return Err(ioerr("Invalid 1-bit pair code")),
            };
            let idxs = read_bitarray_indices(buf, cursor, n)?;
            cats.fill(low);
            for bit in idxs {
                if bit < n {
                    cats[bit] = high;
                }
            }
            for (sid, val) in difflist_pairs(buf, cursor, n)? {
                if (sid as usize) < n {
                    cats[sid as usize] = val;
                }
            }
        }
        2 | 3 => {
            let anchor = anchor.ok_or_else(|| ioerr("Missing LD anchor"))?;
            if anchor.len() != n {
                return Err(ioerr("LD anchor sample-count mismatch"));
            }
            cats.copy_from_slice(anchor);
            for (sid, val) in difflist_pairs(buf, cursor, n)? {
                if (sid as usize) < n {
                    cats[sid as usize] = val;
                }
            }
            if main_kind == 3 {
                // Type 3 is "LD-compressed, inverted": the diff is patched in
                // first, then REF/ALT homozygotes swap.
                for c in cats.iter_mut() {
                    if *c == 0 {
                        *c = 2;
                    } else if *c == 2 {
                        *c = 0;
                    }
                }
            }
        }
        4 | 6 | 7 => {
            let x = match main_kind {
                4 => 0u8,
                6 => 2,
                _ => 3,
            };
            cats.fill(x);
            for (sid, val) in difflist_pairs(buf, cursor, n)? {
                if (sid as usize) < n {
                    cats[sid as usize] = val;
                }
            }
        }
        5 => cats.fill(0),
        _ => {
            return Err(PipelineError::Io(format!(
                "Unsupported main-track type {main_kind}"
            )));
        }
    }
    Ok(())
}

fn unpack_pgen2bit_to_categories(block: &[u8], dst: &mut [u8], n: usize) {
    let mut i = 0usize;
    for &byte in block {
        for shift in 0..4 {
            if i >= n {
                return;
            }
            dst[i] = (byte >> (2 * shift)) & 0b11;
            i += 1;
        }
    }
}

#[inline]
fn cats_to_a1dosage(dst: &mut [u8], cats: &[u8]) {
    for (d, c) in dst.iter_mut().zip(cats) {
        *d = match *c {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 255,
        };
    }
}

#[inline]
fn collect_cat_ids(cats: &[u8], cat: u8) -> Vec<u32> {
    let mut out = Vec::new();
    for (i, &c) in cats.iter().enumerate() {
        if c == cat {
            out.push(i as u32);
        }
    }
    out
}

/// Counts each person's copies of ALT `alt_ord_1b` into `out`, and returns how many people
/// carry two ALTs that differ.
fn apply_multiallelic_and_project(
    record: &[u8],
    cursor: &mut usize,
    n: usize,
    cats: &mut [u8],
    alt_count: u16,
    alt_ord_1b: u16,
    out: &mut [u8],
) -> Result<usize, PipelineError> {
    if alt_count <= 1 {
        cats_to_a1dosage(out, cats);
        return Ok(0);
    }

    if *cursor >= record.len() {
        return Err(ioerr("EOF before multiallelic patch header"));
    }
    let fmt_byte = record[*cursor];
    *cursor += 1;
    let cat1_fmt = fmt_byte & 0x0f;
    let cat2_fmt = (fmt_byte >> 4) & 0x0f;

    let cat1_ids = collect_cat_ids(cats, 1);
    let cat2_ids = collect_cat_ids(cats, 2);

    let mut cat1_override: Vec<(u32, u16)> = Vec::new();
    if cat1_fmt != 15 {
        match cat1_fmt {
            0 => {
                let set_indices = read_bitarray_indices(record, cursor, cat1_ids.len())?;
                let k = set_indices.len();
                let width = match alt_count {
                    2 => 0,
                    3 => 1,
                    4..=5 => 2,
                    6..=17 => 4,
                    18..=257 => 8,
                    258..=65535 => 16,
                    _ => 24,
                } as usize;
                let vals = read_packed_fixed_width(record, cursor, width, k)?;
                for (idx_in_list, v) in set_indices.into_iter().zip(vals.into_iter()) {
                    let sid = cat1_ids[idx_in_list];
                    let altj = if width == 0 { 2 } else { (v as u16) + 2 };
                    cat1_override.push((sid, altj));
                }
            }
            1 => {
                let sids = difflist_ids(record, cursor, n)?;
                let k = sids.len();
                let width = match alt_count {
                    2 => 0,
                    3 => 1,
                    4..=5 => 2,
                    6..=17 => 4,
                    18..=257 => 8,
                    258..=65535 => 16,
                    _ => 24,
                } as usize;
                let vals = read_packed_fixed_width(record, cursor, width, k)?;
                for (sid, v) in sids.into_iter().zip(vals.into_iter()) {
                    let altj = if width == 0 { 2 } else { (v as u16) + 2 };
                    cat1_override.push((sid, altj));
                }
            }
            _ => return Err(ioerr("Unsupported multiallelic cat1 patch format")),
        }
    }

    let mut cat2_override: Vec<(u32, (u16, u16))> = Vec::new();
    if cat2_fmt != 15 {
        match cat2_fmt {
            0 => {
                let set_indices = read_bitarray_indices(record, cursor, cat2_ids.len())?;
                let k = set_indices.len();
                if alt_count == 2 {
                    let hom2_flags = read_bitarray_indices(record, cursor, k)?;
                    let mut is_hom2 = vec![false; k];
                    for pos in hom2_flags {
                        if pos < k {
                            is_hom2[pos] = true;
                        }
                    }
                    for (flag, idx_in_list) in is_hom2.into_iter().zip(set_indices.into_iter()) {
                        let sid = cat2_ids[idx_in_list];
                        let pair = if flag { (2, 2) } else { (1, 2) };
                        cat2_override.push((sid, pair));
                    }
                } else {
                    let width = match alt_count {
                        3..=4 => 2,
                        5..=16 => 4,
                        17..=256 => 8,
                        257..=65535 => 16,
                        _ => 24,
                    } as usize;
                    let vals = read_packed_fixed_width(record, cursor, width, 2 * k)?;
                    for i in 0..k {
                        let sid = cat2_ids[set_indices[i]];
                        let lo = (vals[2 * i] as u16) + 1;
                        let hi = (vals[2 * i + 1] as u16) + 1;
                        let pair = if lo <= hi { (lo, hi) } else { (hi, lo) };
                        cat2_override.push((sid, pair));
                    }
                }
            }
            1 => {
                let sids = difflist_ids(record, cursor, n)?;
                let k = sids.len();
                if alt_count == 2 {
                    let hom2_flags = read_bitarray_indices(record, cursor, k)?;
                    let mut is_hom2 = vec![false; k];
                    for pos in hom2_flags {
                        if pos < k {
                            is_hom2[pos] = true;
                        }
                    }
                    for (flag, sid) in is_hom2.into_iter().zip(sids.into_iter()) {
                        let pair = if flag { (2, 2) } else { (1, 2) };
                        cat2_override.push((sid, pair));
                    }
                } else {
                    let width = match alt_count {
                        3..=4 => 2,
                        5..=16 => 4,
                        17..=256 => 8,
                        257..=65535 => 16,
                        _ => 24,
                    } as usize;
                    let vals = read_packed_fixed_width(record, cursor, width, 2 * k)?;
                    for i in 0..k {
                        let sid = sids[i];
                        let lo = (vals[2 * i] as u16) + 1;
                        let hi = (vals[2 * i + 1] as u16) + 1;
                        let pair = if lo <= hi { (lo, hi) } else { (hi, lo) };
                        cat2_override.push((sid, pair));
                    }
                }
            }
            _ => return Err(ioerr("Unsupported multiallelic cat2 patch format")),
        }
    }

    cat1_override.sort_unstable_by_key(|x| x.0);
    cat2_override.sort_unstable_by_key(|x| x.0);

    for i in 0..n {
        let c = cats[i];
        out[i] = match c {
            0 => 0,
            3 => 255,
            1 => {
                let mut altj = 1u16;
                if let Ok(pos) = cat1_override.binary_search_by_key(&(i as u32), |(sid, _)| *sid) {
                    altj = cat1_override[pos].1;
                }
                if altj == alt_ord_1b { 1 } else { 0 }
            }
            2 => {
                let mut pair = (1u16, 1u16);
                if let Ok(pos) = cat2_override.binary_search_by_key(&(i as u32), |(sid, _)| *sid) {
                    pair = cat2_override[pos].1;
                }
                let mut dose = 0u8;
                if pair.0 == alt_ord_1b {
                    dose += 1;
                }
                if pair.1 == alt_ord_1b {
                    dose += 1;
                }
                dose
            }
            _ => 255,
        };
    }

    Ok(cat2_override.iter().filter(|(_, (a, b))| a != b).count())
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Dosage → hard-call coercion, and the cost of it
////////////////////////////////////////////////////////////////////////////////////////////////////

/// How far a dosage may sit from a whole allele count and still be read as that
/// count. Past it the genotype is dropped rather than guessed at.
const DOSAGE_HARDCALL_TOLERANCE: f32 = 0.10;

/// Input variants that must be seen before the coercion counts are allowed to
/// say anything. Carrying a dosage track is a property of each record, so a few
/// hundred records already separate an imputed fileset from an array one; a
/// fileset smaller than this is judged on the whole of it instead.
const DOSAGE_VERDICT_AFTER_VARIANTS: u64 = 256;

/// The share of seen variants that must carry a dosage track before this stops
/// being a footnote and becomes a wrong-analysis warning. Compared as integer
/// percent so no float rounding decides whether a user is told.
const DOSAGE_ALARM_PERCENT: u64 = 50;

/// What reading the hard calls of a `.pgen` has discarded.
///
/// Counted over *input* variants, each one accounted exactly once however many
/// times a consumer re-reads it, so these numbers describe the dataset and not
/// the reads. Fields are cumulative over the life of its decoders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DosageCoercionReport {
    /// Input variants whose record has been decoded at least once.
    pub variants_examined: u64,
    /// How many of those carried a dosage track at all.
    pub variants_with_dosage: u64,
    /// Dosage entries read. Missing dosages and samples with no alleles at the
    /// site are excluded: neither loses anything to a hard call.
    pub dosage_values: u64,
    /// Entries that are not whole allele counts, and so cannot survive the
    /// hard-call representation however they were resolved. This is the
    /// headline "the input really is dosage-valued" number.
    pub fractional_values: u64,
    /// Fractional entries snapped to the nearest whole count, because the
    /// record's hard-call track had no call for that sample.
    pub rounded_to_hardcall: u64,
    /// Entries turned into missing genotypes because no whole count was within
    /// `DOSAGE_HARDCALL_TOLERANCE`.
    pub dropped_off_tolerance: u64,
    /// Fractional entries never consulted at all, because the record's own
    /// hard-call track already had a call for that sample and it wins. On a
    /// fileset PLINK 2 wrote with both tracks this is where nearly all of the
    /// loss lives, and the tolerance above never enters into it.
    pub discarded_for_existing_hardcall: u64,
}

/// Accumulates a `DosageCoercionReport` as the `.pgen` is decoded, and raises
/// the alarm once the counts are decisive.
///
/// The decoders of one `.pgen` count into it together, so the counters are
/// atomics rather than a mutex on the decode path.
struct DosageCoercionMeter {
    n_samples: usize,
    in_variants: usize,
    /// One bit per input variant, set the first time that variant is counted.
    /// Without it a multi-pass fit would multiply every total below by the
    /// number of passes and report a fiction.
    accounted: Vec<AtomicU64>,
    variants_examined: AtomicU64,
    variants_with_dosage: AtomicU64,
    dosage_values: AtomicU64,
    fractional_values: AtomicU64,
    rounded_to_hardcall: AtomicU64,
    dropped_off_tolerance: AtomicU64,
    discarded_for_existing_hardcall: AtomicU64,
    /// Latches, so a message cannot be printed once per variant. The note and
    /// the warning latch separately: a fileset whose dosage records only begin
    /// part-way through is upgraded from one to the other rather than being
    /// stuck with whatever the first few hundred records suggested.
    noted: AtomicBool,
    alarmed: AtomicBool,
}

impl DosageCoercionMeter {
    fn new(n_samples: usize, in_variants: usize) -> Self {
        Self {
            n_samples,
            in_variants,
            accounted: (0..in_variants.div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
            variants_examined: AtomicU64::new(0),
            variants_with_dosage: AtomicU64::new(0),
            dosage_values: AtomicU64::new(0),
            fractional_values: AtomicU64::new(0),
            rounded_to_hardcall: AtomicU64::new(0),
            dropped_off_tolerance: AtomicU64::new(0),
            discarded_for_existing_hardcall: AtomicU64::new(0),
            noted: AtomicBool::new(false),
            alarmed: AtomicBool::new(false),
        }
    }

    /// Claims input variant `idx` for counting, returning `false` if some
    /// earlier decode of the same record already counted it.
    ///
    /// The bitset is allocated in 64-bit words, so the length check is against
    /// the variant count rather than the word count: past the end of the
    /// fileset there is no variant to account for, even where a spare bit
    /// exists to record one.
    fn claim(&self, idx: usize) -> bool {
        if idx >= self.in_variants {
            return false;
        }
        let Some(word) = self.accounted.get(idx >> 6) else {
            return false;
        };
        let bit = 1u64 << (idx & 63);
        (word.fetch_or(bit, Ordering::Relaxed) & bit) == 0
    }

    fn note_variant(&self, has_dosage: bool) {
        self.variants_examined.fetch_add(1, Ordering::Relaxed);
        if has_dosage {
            self.variants_with_dosage.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records one dosage entry and what the hard-call projection did to it.
    ///
    /// The tolerance verdict comes from `u16_to_hardcall_biallelic` itself
    /// rather than being re-derived here, so the counts cannot drift away from
    /// the conversion they claim to describe.
    fn record_entry(&self, v: u16, ploidy: u8, had_hardcall: bool) {
        // A missing dosage, or a sample with no alleles at this site, loses
        // nothing to the hard-call form: it was already absent.
        if v == 65535 || ploidy == 0 {
            return;
        }
        self.dosage_values.fetch_add(1, Ordering::Relaxed);

        // Decided on the stored integer rather than the float: the scale is a
        // power of two, so a whole allele count is exactly a multiple of one
        // copy's worth and no epsilon is involved.
        let per_copy: u32 = if ploidy <= 1 { 32768 } else { 16384 };
        let fractional = (v as u32) % per_copy != 0;
        if fractional {
            self.fractional_values.fetch_add(1, Ordering::Relaxed);
        }

        if had_hardcall {
            if fractional {
                self.discarded_for_existing_hardcall
                    .fetch_add(1, Ordering::Relaxed);
            }
        } else if u16_to_hardcall_biallelic(v, ploidy) == 255 {
            self.dropped_off_tolerance.fetch_add(1, Ordering::Relaxed);
        } else if fractional {
            self.rounded_to_hardcall.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn report(&self) -> DosageCoercionReport {
        DosageCoercionReport {
            variants_examined: self.variants_examined.load(Ordering::Relaxed),
            variants_with_dosage: self.variants_with_dosage.load(Ordering::Relaxed),
            dosage_values: self.dosage_values.load(Ordering::Relaxed),
            fractional_values: self.fractional_values.load(Ordering::Relaxed),
            rounded_to_hardcall: self.rounded_to_hardcall.load(Ordering::Relaxed),
            dropped_off_tolerance: self.dropped_off_tolerance.load(Ordering::Relaxed),
            discarded_for_existing_hardcall: self
                .discarded_for_existing_hardcall
                .load(Ordering::Relaxed),
        }
    }

    /// Tells the user, at most one note and at most one warning for the life of
    /// the handle. The fileset's own size bounds the evidence threshold, so a
    /// fileset of three variants is still judged — on all three of them.
    ///
    /// Written to stderr rather than through `log`, because nothing in this
    /// crate installs a logger: a `warn!` here would be discarded, which for
    /// this particular message is the same as not writing it at all.
    fn maybe_report(&self) {
        let report = self.report();
        if report.variants_with_dosage == 0 {
            return;
        }
        let decisive = DOSAGE_VERDICT_AFTER_VARIANTS
            .min(self.in_variants as u64)
            .max(1);
        if report.variants_examined < decisive {
            return;
        }

        // Short-circuit order matters: below the alarm share, `alarmed` must
        // stay unlatched so a later, more dosage-heavy stretch can still raise
        // it. Above the share but already latched, the note is suppressed too,
        // because the warning subsumes it.
        if report.variants_with_dosage * 100 >= report.variants_examined * DOSAGE_ALARM_PERCENT
            && !self.alarmed.swap(true, Ordering::Relaxed)
        {
            self.noted.store(true, Ordering::Relaxed);
            eprint!("{}", format_dosage_alarm(&report, self.n_samples));
        } else if !self.noted.swap(true, Ordering::Relaxed) {
            eprint!("{}", format_dosage_note(&report));
        }
    }
}

/// The quiet form, for a fileset where dosage records are the minority: worth
/// saying once, not worth a banner.
fn format_dosage_note(report: &DosageCoercionReport) -> String {
    let tolerance = DOSAGE_HARDCALL_TOLERANCE;
    format!(
        "> Note: {}/{} .pgen variants read so far carry a dosage track. Those dosages are \
         read as hard calls (nearest whole allele count within ±{tolerance}, otherwise \
         missing); {} values so far were not whole allele counts.\n",
        report.variants_with_dosage, report.variants_examined, report.fractional_values,
    )
}

/// The loud form, for a fileset that is substantially dosage-valued. This is
/// the case where the analysis the user believes they asked for and the
/// analysis they are getting are two different analyses.
fn format_dosage_alarm(report: &DosageCoercionReport, n_samples: usize) -> String {
    use std::fmt::Write;

    let percent = |num: u64, den: u64| -> f64 {
        if den == 0 {
            0.0
        } else {
            (num as f64) * 100.0 / (den as f64)
        }
    };
    let rule = "=".repeat(81);
    let tolerance = DOSAGE_HARDCALL_TOLERANCE;

    let mut out = String::with_capacity(1024);
    // Built whole and written in one call: several decode threads may share
    // this meter, and a half-interleaved banner would be worse than none.
    let _ = writeln!(out, "\n{rule}");
    let _ = writeln!(
        out,
        " WARNING: this .pgen holds dosages, and gnomon is reading it as hard calls."
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        " {} of {} variants read so far ({:.1}%) carry a dosage track, over {} samples.",
        report.variants_with_dosage,
        report.variants_examined,
        percent(report.variants_with_dosage, report.variants_examined),
        n_samples,
    );
    let _ = writeln!(
        out,
        " Of {} dosage values read, {} ({:.1}%) are not whole allele counts, and a hard",
        report.dosage_values,
        report.fractional_values,
        percent(report.fractional_values, report.dosage_values),
    );
    let _ = writeln!(out, " call cannot carry them:");
    let _ = writeln!(
        out,
        "   {} were never consulted: the record's own hard-call track already had a",
        report.discarded_for_existing_hardcall,
    );
    let _ = writeln!(out, "     call for that sample, and that call wins.");
    let _ = writeln!(
        out,
        "   {} were snapped to the nearest whole count (within ±{tolerance}).",
        report.rounded_to_hardcall,
    );
    let _ = writeln!(
        out,
        "   {} became MISSING: no whole count was within ±{tolerance}.",
        report.dropped_off_tolerance,
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        " Everything computed downstream (allele frequencies, the MAF screen, LD pruning,"
    );
    let _ = writeln!(
        out,
        " the PCA fit itself) is computed from those hard calls. If this fileset is"
    );
    let _ = writeln!(
        out,
        " imputed, the result is a hard-call fit and not the dosage fit it resembles."
    );
    let _ = writeln!(out, "{rule}\n");
    out
}

/// Writes the stored dosage `v` of person `s`, in 16,384ths of a copy, unless it is missing.
fn keep_dosage(kept: &mut [i32], s: usize, v: u16) -> Result<(), PipelineError> {
    match (kept.get_mut(s), v) {
        (Some(_), 65535) => Ok(()),
        (Some(copies), 0..=32768) => {
            *copies = i32::from(v);
            Ok(())
        }
        _ => Err(ioerr("it holds a dosage above two copies, or of a person past the last")),
    }
}

/// Applies one PGEN dosage entry to the hard-call vector, and records what that
/// cost.
///
/// The hard-call track wins wherever it has a call. PLINK 2 normally writes
/// both tracks, so on an imputed fileset that branch is the common one and the
/// dosage is dropped without the tolerance ever being consulted — the reason
/// `meter` counts it separately. Pass `None` for `meter` on a repeat visit to a
/// record already accounted for, so re-reads cannot inflate the totals.
fn absorb_dosage_entry(
    a1dosage: &mut [u8],
    s: usize,
    v: u16,
    sample_ploidy: Option<&[u8]>,
    meter: Option<&DosageCoercionMeter>,
) {
    let Some(slot) = a1dosage.get_mut(s) else {
        // A sample ID past the end of the cohort: not this variant's genotype,
        // and not this variant's loss either.
        return;
    };
    let had_hardcall = *slot != 255;
    if had_hardcall && meter.is_none() {
        // The hard call stands and nobody is counting what that cost; skip the
        // ploidy lookup entirely, since this is the common case on a re-read.
        return;
    }
    let ploidy = sample_ploidy.and_then(|p| p.get(s)).copied().unwrap_or(2);
    if !had_hardcall && v != 65535 {
        let hc = u16_to_hardcall_biallelic(v, ploidy);
        if hc != 255 {
            *slot = hc;
        }
    }
    if let Some(meter) = meter {
        meter.record_entry(v, ploidy, had_hardcall);
    }
}

fn u16_to_hardcall_biallelic(v: u16, ploidy: u8) -> u8 {
    if v == 65535 || ploidy == 0 {
        return 255;
    }
    if ploidy <= 1 {
        let ds = (v as f32) * (1.0 / 32768.0) * 1.0;
        let candidates = [0.0f32, 1.0];
        let mut best = 255u8;
        let mut best_d = f32::INFINITY;
        for (i, &c) in candidates.iter().enumerate() {
            let d = (ds - c).abs();
            if d < best_d {
                best_d = d;
                best = i as u8;
            }
        }
        if best_d <= DOSAGE_HARDCALL_TOLERANCE {
            match best {
                0 => 0,
                1 => 2,
                _ => 255,
            }
        } else {
            255
        }
    } else {
        let ds = (v as f32) * (1.0 / 32768.0) * 2.0;
        let candidates = [0.0f32, 1.0, 2.0];
        let mut best = 255u8;
        let mut best_d = f32::INFINITY;
        for (i, &c) in candidates.iter().enumerate() {
            let d = (ds - c).abs();
            if d < best_d {
                best_d = d;
                best = i as u8;
            }
        }
        if best_d <= DOSAGE_HARDCALL_TOLERANCE {
            best
        } else {
            255
        }
    }
}

#[cfg(test)]
fn unpack_plink1_block(block: &[u8], dst: &mut [u8], n: usize) {
    let mut i = 0usize;
    for &byte in block {
        for shift in 0..4 {
            if i >= n {
                return;
            }
            let code = (byte >> (2 * shift)) & 0b11;
            dst[i] = match code {
                0b00 => 2,
                0b10 => 1,
                0b11 => 0,
                _ => 255,
            };
            i += 1;
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Tests (subset) – validates packing and basic decode scaffolding behavior
////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::TryFrom;
    use std::sync::Arc;

    /// A line known to be ASCII is split on its bytes into the fields `split_whitespace`
    /// gives. The lines are random ASCII of up to 47 bytes, with whitespace bytes common
    /// and with control bytes that are not whitespace, which belong to a field.
    #[test]
    fn ascii_fields_split_as_split_whitespace_splits_them() {
        let cols = PvarCols::from_header_line("#CHROM\tPOS\tID\tREF\tALT\tQUAL").unwrap();
        let pool: Vec<u8> = b" \t\n\x0b\x0c\r \t"
            .iter()
            .copied()
            .chain([0x00, 0x01, 0x08, 0x0e, 0x1f, b'!', b'~', 0x7f])
            .chain(b'A'..=b'Z')
            .collect();
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        fn fields<'a>(f: &PvarFields<'a>) -> [Option<&'a str>; 4] {
            [f.chrom, f.pos, f.refa, f.alt]
        }
        for _ in 0..50_000 {
            let len = (next() % 48) as usize;
            let line: Vec<u8> = (0..len)
                .map(|_| pool[(next() % pool.len() as u64) as usize])
                .collect();
            let line = str::from_utf8(&line).unwrap();
            let by_bytes = PvarFields::split(line, cols, true);
            let by_text = PvarFields::split(line, cols, false);
            assert_eq!(fields(&by_bytes), fields(&by_text), "{line:?}");
        }
    }

    struct VecSource {
        data: Vec<u8>,
    }

    impl VecSource {
        fn new(data: Vec<u8>) -> Self {
            Self { data }
        }
    }

    impl ByteRangeSource for VecSource {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
            let off = usize::try_from(offset).map_err(|_| ioerr("Offset too large"))?;
            let end = off + dst.len();
            if end > self.data.len() {
                return Err(ioerr("Read past end"));
            }
            dst.copy_from_slice(&self.data[off..end]);
            Ok(())
        }
    }

    fn encode_varint(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut byte = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if v == 0 {
                break;
            }
        }
        out
    }

    fn pack_twobit_values(values: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in values.chunks(4) {
            let mut byte = 0u8;
            for (i, &val) in chunk.iter().enumerate() {
                byte |= (val & 0b11) << (2 * i);
            }
            out.push(byte);
        }
        out
    }

    fn push_sid(buf: &mut Vec<u8>, sid: u32, bytes: usize) {
        let le = sid.to_le_bytes();
        buf.extend_from_slice(&le[..bytes]);
    }

    #[test]
    fn hard_calls_pack_as_a_bed_holds_them() {
        let hard = [0u8, 1, 2, 255, 0, 0, 1, 2, 255, 255];
        let mut block = vec![0u8; hard.len().div_ceil(4)];
        pack_hard_calls(&mut block, &hard);
        assert_eq!(block[0], 0x4B);
        assert_eq!(block[1], 0x2F);
        assert_eq!(block[2], 0x55);

        let mut round = vec![0u8; hard.len()];
        unpack_plink1_block(&block, &mut round, hard.len());
        assert_eq!(&hard, &round[..]);
    }

    #[test]
    fn dosage_u16_rounding() {
        let vals = [
            (((0.05 / 2.0) * 32768.0) as u16, 0u8),
            (((1.00 / 2.0) * 32768.0) as u16, 1u8),
            (((1.09 / 2.0) * 32768.0) as u16, 1u8),
            (((2.00 / 2.0) * 32768.0) as u16, 2u8),
        ];
        for (v, expect) in vals {
            assert_eq!(u16_to_hardcall_biallelic(v, 2), expect);
        }

        let hap_vals = [
            (((0.02 / 1.0) * 32768.0) as u16, 0u8),
            (((0.50 / 1.0) * 32768.0) as u16, 255u8),
            (((0.95 / 1.0) * 32768.0) as u16, 2u8),
        ];
        for (v, expect) in hap_vals {
            assert_eq!(u16_to_hardcall_biallelic(v, 1), expect);
        }
    }

    /// The tolerance is a contract with the user, not an implementation
    /// detail: a genuine hard call survives untouched, a value just inside the
    /// tolerance becomes a genotype, and a value just outside it becomes
    /// missing rather than being guessed at. Values are written as raw `u16`
    /// so the assertion is about the boundary and not about how some decimal
    /// literal happened to round on the way in.
    #[test]
    fn dosage_hardcall_tolerance_boundary() {
        // Diploid: one allele copy is 16384 units, so 1638/16384 = 0.0999 sits
        // inside the ±0.10 tolerance and 1639/16384 = 0.1000366 sits outside.
        assert_eq!(u16_to_hardcall_biallelic(0, 2), 0);
        assert_eq!(u16_to_hardcall_biallelic(16384, 2), 1);
        assert_eq!(u16_to_hardcall_biallelic(32768, 2), 2);
        assert_eq!(u16_to_hardcall_biallelic(16384 + 1638, 2), 1);
        assert_eq!(u16_to_hardcall_biallelic(16384 + 1639, 2), 255);
        assert_eq!(u16_to_hardcall_biallelic(16384 - 1638, 2), 1);
        assert_eq!(u16_to_hardcall_biallelic(16384 - 1639, 2), 255);
        // Dosage 1.5: the case a hard call has no honest answer for.
        assert_eq!(u16_to_hardcall_biallelic(24576, 2), 255);
        assert_eq!(u16_to_hardcall_biallelic(65535, 2), 255);

        // Haploid: one copy is the whole 32768, so the same absolute tolerance
        // covers half as much of the scale.
        assert_eq!(u16_to_hardcall_biallelic(0, 1), 0);
        assert_eq!(u16_to_hardcall_biallelic(32768, 1), 2);
        assert_eq!(u16_to_hardcall_biallelic(3276, 1), 0);
        assert_eq!(u16_to_hardcall_biallelic(3277, 1), 255);
        assert_eq!(u16_to_hardcall_biallelic(16384, 1), 255);

        // Ploidy 0 (a female sample on chrY) has no genotype to round to.
        assert_eq!(u16_to_hardcall_biallelic(0, 0), 255);
    }

    /// The counters must describe exactly the conversion above, including the
    /// outcome that never reaches the tolerance at all: where the record's own
    /// hard-call track has a call, the dosage is discarded without being
    /// rounded, and that is the bulk of the loss on a PLINK 2-written imputed
    /// fileset.
    #[test]
    fn dosage_meter_classifies_each_outcome() {
        let meter = DosageCoercionMeter::new(4, 1);
        meter.record_entry(16384, 2, false); // exactly 1.0: nothing is lost
        meter.record_entry(16384 + 1638, 2, false); // inside tolerance: rounded
        meter.record_entry(16384 + 1639, 2, false); // outside tolerance: missing
        meter.record_entry(16384 + 1638, 2, true); // hard call wins: discarded
        meter.record_entry(65535, 2, false); // dosage already missing
        meter.record_entry(16384 + 1638, 0, false); // no alleles at this site

        let report = meter.report();
        assert_eq!(report.dosage_values, 4);
        assert_eq!(report.fractional_values, 3);
        assert_eq!(report.rounded_to_hardcall, 1);
        assert_eq!(report.dropped_off_tolerance, 1);
        assert_eq!(report.discarded_for_existing_hardcall, 1);
    }

    /// A record is decoded once per ALT of a multiallelic and once per pass of
    /// a multi-pass fit. The report has to describe the dataset, not the reads,
    /// or a warning about "millions of discarded dosages" would be a statement
    /// about the number of Lanczos iterations.
    #[test]
    fn dosage_meter_counts_each_variant_once() {
        let meter = DosageCoercionMeter::new(2, 100);
        assert!(meter.claim(1));
        assert!(!meter.claim(1));
        assert!(meter.claim(0));
        // Bits are independent across the 64-variant words the set is built
        // from: claiming one variant must not claim its neighbours.
        assert!(meter.claim(64));
        assert!(!meter.claim(64));
        assert!(meter.claim(65));
        // Past the end of the fileset, even though a spare bit exists in the
        // final word: there is no variant there to account for.
        assert!(!meter.claim(100));
        assert!(!meter.claim(127));
    }

    /// End to end through a real dense-dosage record: the hard-call track wins
    /// where it has a call, the dosage fills the gaps it can and drops the ones
    /// it cannot, and every one of those outcomes is counted exactly once no
    /// matter how often the record is re-read.
    #[test]
    fn dense_dosage_record_is_hardcalled_and_counted() {
        let n = 4usize;
        // Categories 0 and 1 are calls; 3 is missing, and only there does the
        // dosage track get a say.
        let mut rec = pack_twobit_values(&[0u8, 1, 3, 3]);
        // 18022 is dosage 1.09997 (inside tolerance), 18023 is 1.10004 (outside).
        for v in [0u16, 18022, 18022, 18023] {
            rec.extend_from_slice(&v.to_le_bytes());
        }

        let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(rec.clone()));
        let hdr = PgenHeader {
            mode: PgenMode::Var,
            m_variants: 1,
            n_samples: n as u32,
            fmt_byte: 0,
            // Bit 6 alone: a dense dosage track, unphased, biallelic.
            rec_types: vec![0b0100_0000],
            rec_lens: vec![rec.len() as u32],
            block_offsets: vec![0],
        };
        let mut decoder = PgenDecoder::new(src, hdr, n, 1, vec![1]).unwrap();
        let meter = Arc::clone(&decoder.dosage_meter);

        let mut out = vec![0u8; n];
        decoder
            .decode_variant_hardcalls(0, 1, &mut out, None)
            .unwrap();
        // Sample 1 keeps its hard call of 1 even though its dosage is 1.09997;
        // sample 2 is rounded into one; sample 3 is dropped.
        assert_eq!(out, vec![0, 1, 1, 255]);

        let first = meter.report();
        assert_eq!(first.variants_examined, 1);
        assert_eq!(first.variants_with_dosage, 1);
        assert_eq!(first.dosage_values, 4);
        assert_eq!(first.fractional_values, 3);
        assert_eq!(first.discarded_for_existing_hardcall, 1);
        assert_eq!(first.rounded_to_hardcall, 1);
        assert_eq!(first.dropped_off_tolerance, 1);

        decoder
            .decode_variant_hardcalls(0, 1, &mut out, None)
            .unwrap();
        assert_eq!(out, vec![0, 1, 1, 255]);
        assert_eq!(
            meter.report(),
            first,
            "a re-read must not inflate the counts"
        );
    }

    /// A hard-call fileset must stay silent: the whole point of the counters is
    /// that a microarray `.pgen` is served exactly as before, with nothing to
    /// report and no warning to ignore.
    #[test]
    fn hardcall_only_record_reports_no_dosage_loss() {
        let n = 8usize;
        let rec = pack_twobit_values(&[0u8, 1, 2, 0, 2, 1, 3, 2]);
        let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(rec.clone()));
        let hdr = PgenHeader {
            mode: PgenMode::Var,
            m_variants: 1,
            n_samples: n as u32,
            fmt_byte: 0,
            rec_types: vec![0],
            rec_lens: vec![rec.len() as u32],
            block_offsets: vec![0],
        };
        let mut decoder = PgenDecoder::new(src, hdr, n, 1, vec![1]).unwrap();
        let meter = Arc::clone(&decoder.dosage_meter);

        let mut out = vec![0u8; n];
        decoder
            .decode_variant_hardcalls(0, 1, &mut out, None)
            .unwrap();
        assert_eq!(out, vec![0, 1, 2, 0, 2, 1, 255, 2]);

        // The variant is seen; nothing about it is dosage-valued, so every
        // other counter stays at zero and nothing is ever printed.
        let expected = DosageCoercionReport {
            variants_examined: 1,
            ..DosageCoercionReport::default()
        };
        assert_eq!(meter.report(), expected);
    }

    /// Seven people carry REF and ALT1, the eighth ALT1 and ALT2: eight phase bits and the flag
    /// before them take two bytes, not the one that seven would.
    #[test]
    fn a_phase_track_covers_calls_of_two_alts() {
        let n = 9usize;
        let mut record = pack_twobit_values(&[1, 1, 1, 1, 1, 1, 1, 2, 0]);
        // No REF/ALT2 calls, and the one call of two ALTs is not ALT2 twice.
        record.extend([0x0f, 0b1, 0b0]);
        record.extend([0b1010_1010, 0b1]);
        let hdr = PgenHeader {
            mode: PgenMode::Var,
            m_variants: 1,
            n_samples: n as u32,
            fmt_byte: 0,
            block_offsets: vec![0],
            rec_types: vec![0x18],
            rec_lens: vec![record.len() as u32],
        };
        let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(record));
        let mut decoder = PgenDecoder::new(src, hdr, n, 1, vec![2]).unwrap();
        for (alt, expected) in [(1, [1, 1, 1, 1, 1, 1, 1, 1, 0]), (2, [0, 0, 0, 0, 0, 0, 0, 1, 0])] {
            let mut calls = vec![0u8; n];
            decoder
                .decode_variant_hardcalls(0, alt, &mut calls, None)
                .unwrap();
            assert_eq!(calls, expected, "ALT{alt}");
        }
    }

    /// Records of nine people: all REF without a byte of track, one written against it in which
    /// person 4 carries a copy, and lists that name a person or a number of people past the last.
    #[test]
    fn an_empty_track_is_all_reference_and_lists_stay_within_the_people() {
        let n = 9usize;
        let records = [
            (5u8, vec![]),
            (2, vec![1u8, 4, 1]),
            (4, vec![1, 9, 1]),
            (4, vec![10, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        ];
        let hdr = PgenHeader {
            mode: PgenMode::Var,
            m_variants: records.len() as u32,
            n_samples: n as u32,
            fmt_byte: 4,
            block_offsets: vec![0],
            rec_types: records.iter().map(|(kind, _)| *kind).collect(),
            rec_lens: records.iter().map(|(_, record)| record.len() as u32).collect(),
        };
        let bytes: Vec<u8> = records.iter().flat_map(|(_, record)| record.clone()).collect();
        let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(bytes));
        let mut decoder = PgenDecoder::new(src, hdr, n, records.len(), vec![1; records.len()]).unwrap();
        let mut calls = vec![0u8; n];
        let mut block = vec![0u8; n.div_ceil(4)];
        for (record, expected) in [(0, [0; 9]), (1, [0, 0, 0, 0, 1, 0, 0, 0, 0])] {
            decoder
                .decode_variant_hardcalls(record, 1, &mut calls, None)
                .unwrap();
            assert_eq!(calls, expected, "record {record}");
            assert!(decoder.try_decode_packed_block(record, &mut block));
            let mut unpacked = vec![0u8; n];
            unpack_plink1_block(&block, &mut unpacked, n);
            assert_eq!(unpacked, expected, "packed record {record}");
        }
        for record in [2, 3] {
            let error = decoder
                .decode_variant_hardcalls(record, 1, &mut calls, None)
                .expect_err("a list past the last person");
            assert!(error.to_string().contains("Difflist names"), "{error}");
        }
    }

    /// Control bytes 8 and above join a record's type and length in one field.
    #[test]
    fn a_header_of_joined_types_and_lengths_is_refused() {
        let mut file = vec![0x6c, 0x1b, 0x10, 1, 0, 0, 0, 1, 0, 0, 0, 8];
        file.extend(21u64.to_le_bytes());
        file.extend([1, 0]);
        let error = PgenHeader::parse(&VecSource::new(file)).expect_err("a joined field");
        assert!(error.to_string().contains("re-encode it"), "{error}");
    }

    #[test]
    fn difflist_ids_are_as_wide_as_the_sample_count() {
        for (people, width) in [
            (255, 1),
            (256, 2),
            (65_535, 2),
            (65_536, 3),
            ((1 << 24) - 1, 3),
            (1 << 24, 4),
        ] {
            assert_eq!(sample_id_bytes(people), width, "{people} people");
        }

        // A variant that people 10, 15, 115 and 235 of 256 carry once and nobody else does.
        let n = 256usize;
        let record = vec![4u8, 10, 0, 0b01_01_01_01, 5, 100, 120];
        let hdr = PgenHeader {
            mode: PgenMode::Var,
            m_variants: 1,
            n_samples: n as u32,
            fmt_byte: 0,
            block_offsets: vec![0],
            rec_types: vec![4],
            rec_lens: vec![record.len() as u32],
        };
        let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(record));
        let mut decoder = PgenDecoder::new(src, hdr, n, 1, vec![1]).unwrap();
        let mut calls = vec![0u8; n];
        decoder
            .decode_variant_hardcalls(0, 1, &mut calls, None)
            .unwrap();
        let carriers: Vec<usize> = (0..n).filter(|&person| calls[person] != 0).collect();
        assert_eq!(carriers, [10, 15, 115, 235]);
        assert!(carriers.iter().all(|&person| calls[person] == 1));
    }

    #[test]
    fn difflist_two_group_round_trip() {
        let n_samples = 2_000_000usize;
        let sid_bytes = sample_id_bytes(n_samples);
        assert_eq!(sid_bytes, 3);

        let mut group0_ids = Vec::with_capacity(64);
        let mut group0_deltas = Vec::with_capacity(63);
        let mut cur = 1_000u32;
        group0_ids.push(cur);
        let pattern0 = [1u32, 200, 20_000, 2, 3, 150, 4_000];
        for i in 0..63 {
            let delta = pattern0[i % pattern0.len()];
            cur += delta;
            group0_ids.push(cur);
            group0_deltas.push(delta);
        }

        let mut group1_ids = Vec::with_capacity(15);
        let mut group1_deltas = Vec::with_capacity(14);
        cur = 1_200_000u32;
        group1_ids.push(cur);
        let pattern1 = [
            2u32, 5_000, 180_000, 1, 2, 7_000, 3, 1, 400, 80_000, 2, 1, 1, 2,
        ];
        for &delta in &pattern1 {
            cur += delta;
            group1_ids.push(cur);
            group1_deltas.push(delta);
        }

        assert_eq!(group0_ids.len(), 64);
        assert_eq!(group1_ids.len(), 15);
        assert!(group0_ids.last().unwrap() < group1_ids.first().unwrap());
        assert!(*group1_ids.last().unwrap() < n_samples as u32);

        let expected_ids: Vec<u32> = group0_ids
            .iter()
            .chain(group1_ids.iter())
            .copied()
            .collect();

        let delta_bytes_g0: Vec<u8> = group0_deltas
            .iter()
            .flat_map(|&d| encode_varint(d as u64))
            .collect();
        let delta_bytes_g1: Vec<u8> = group1_deltas
            .iter()
            .flat_map(|&d| encode_varint(d as u64))
            .collect();
        assert!(delta_bytes_g0.len() > 63);
        let sentinel = u8::try_from(delta_bytes_g0.len() - 63).unwrap();

        let mut buf_ids = Vec::new();
        buf_ids.extend_from_slice(&encode_varint(expected_ids.len() as u64));
        push_sid(&mut buf_ids, group0_ids[0], sid_bytes);
        push_sid(&mut buf_ids, group1_ids[0], sid_bytes);
        buf_ids.push(sentinel);
        buf_ids.extend_from_slice(&delta_bytes_g0);
        buf_ids.extend_from_slice(&delta_bytes_g1);

        let mut cursor = 0usize;
        let decoded_ids = difflist_ids(&buf_ids, &mut cursor, n_samples).unwrap();
        assert_eq!(decoded_ids, expected_ids);
        assert_eq!(cursor, buf_ids.len());

        let expected_vals: Vec<u8> = (0..expected_ids.len()).map(|i| (i as u8) & 0b11).collect();
        let mut buf_pairs = Vec::new();
        buf_pairs.extend_from_slice(&encode_varint(expected_ids.len() as u64));
        push_sid(&mut buf_pairs, group0_ids[0], sid_bytes);
        push_sid(&mut buf_pairs, group1_ids[0], sid_bytes);
        buf_pairs.push(sentinel);
        buf_pairs.extend_from_slice(&pack_twobit_values(&expected_vals));
        buf_pairs.extend_from_slice(&delta_bytes_g0);
        buf_pairs.extend_from_slice(&delta_bytes_g1);

        let mut cursor_pairs = 0usize;
        let decoded_pairs = difflist_pairs(&buf_pairs, &mut cursor_pairs, n_samples).unwrap();
        let (ids_again, vals_again): (Vec<_>, Vec<_>) = decoded_pairs.into_iter().unzip();
        assert_eq!(ids_again, expected_ids);
        assert_eq!(vals_again, expected_vals);
        assert_eq!(cursor_pairs, buf_pairs.len());
    }

    #[test]
    fn type3_ld_record_inverts_after_patch() {
        let n = 8usize;
        let anchor_cats = [0u8, 1, 2, 0, 2, 1, 3, 2];
        let rec0 = pack_twobit_values(&anchor_cats);
        assert_eq!(rec0.len(), 2);

        let mut rec1 = Vec::new();
        let difflist_vals = [2u8, 0, 2];
        rec1.extend_from_slice(&encode_varint(difflist_vals.len() as u64));
        rec1.push(0); // first sample ID
        rec1.extend_from_slice(&pack_twobit_values(&difflist_vals));
        rec1.extend_from_slice(&encode_varint(2));
        rec1.extend_from_slice(&encode_varint(3));
        assert_eq!(rec1.len(), 5);

        let mut data = Vec::new();
        data.extend_from_slice(&rec0);
        data.extend_from_slice(&rec1);

        let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(data));
        let hdr = PgenHeader {
            mode: PgenMode::Var,
            m_variants: 2,
            n_samples: n as u32,
            fmt_byte: 0,
            block_offsets: vec![0],
            rec_types: vec![0, 3],
            rec_lens: vec![rec0.len() as u32, rec1.len() as u32],
        };
        let mut decoder = PgenDecoder::new(src, hdr, n, 2, vec![1, 1]).unwrap();

        let mut out0 = vec![0u8; n];
        decoder
            .decode_variant_hardcalls(0, 1, &mut out0, None)
            .unwrap();
        assert_eq!(out0, vec![0, 1, 2, 0, 2, 1, 255, 2]);

        let mut out1 = vec![0u8; n];
        decoder
            .decode_variant_hardcalls(1, 1, &mut out1, None)
            .unwrap();
        assert_eq!(out1, vec![0, 1, 2, 2, 0, 0, 255, 0]);

        // The type-3 record's anchor is record 0, decoded and cached on demand.
        assert_eq!(decoder.anchor_idx, Some(0));
        assert_eq!(decoder.anchor_cats, anchor_cats.to_vec());

        // Re-reading in the opposite order must give the same answers: the
        // anchor is resolved from the record table, not from decode history.
        let mut again1 = vec![0u8; n];
        decoder
            .decode_variant_hardcalls(1, 1, &mut again1, None)
            .unwrap();
        assert_eq!(again1, out1);
        let mut again0 = vec![0u8; n];
        decoder
            .decode_variant_hardcalls(0, 1, &mut again0, None)
            .unwrap();
        assert_eq!(again0, out0);
    }

    /// The sparse offset index must agree with a naive walk from the start of
    /// the variant block, including at and around the stride boundaries.
    #[test]
    fn stride_offsets_match_naive_record_walk() {
        let m = OFFSET_STRIDE * 3 + 7;
        let rec_lens: Vec<u32> = (0..m).map(|i| 5 + (i as u32 * 7) % 23).collect();
        let hdr = PgenHeader {
            mode: PgenMode::Var,
            m_variants: m as u32,
            n_samples: 4,
            fmt_byte: 0,
            block_offsets: vec![1000],
            rec_types: vec![0; m],
            rec_lens: rec_lens.clone(),
        };
        let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(vec![]));
        let decoder = PgenDecoder::new(src, hdr, 4, m, vec![1; m]).unwrap();

        let mut expected = 1000u64;
        for (idx, len) in rec_lens.iter().enumerate() {
            let (got, got_len, _) = decoder.record_offset_len(idx).unwrap();
            assert_eq!(got, expected, "offset mismatch at record {idx}");
            assert_eq!(got_len, *len as usize);
            expected += *len as u64;
        }
    }

    /// An LD anchor is the nearest preceding non-LD record, regardless of how
    /// many LD records sit between it and the target.
    #[test]
    fn ld_anchor_is_nearest_preceding_non_ld_record() {
        let rec_types = vec![0u8, 2, 3, 2, 1, 2, 2, 4, 2];
        let m = rec_types.len();
        let hdr = PgenHeader {
            mode: PgenMode::Var,
            m_variants: m as u32,
            n_samples: 4,
            fmt_byte: 0,
            block_offsets: vec![0],
            rec_types,
            rec_lens: vec![2; m],
        };
        let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(vec![]));
        let decoder = PgenDecoder::new(src, hdr, 4, m, vec![1; m]).unwrap();

        for (target, want) in [(1, 0), (2, 0), (3, 0), (5, 4), (6, 4), (8, 7)] {
            assert_eq!(
                decoder.ld_anchor_index(target).unwrap(),
                want,
                "anchor for record {target}"
            );
        }
        // Record 0 begins the block, so it has nothing to diff against.
        assert!(decoder.ld_anchor_index(0).is_err());
    }

    /// The packed path must give the byte path's block for every main-track
    /// type, with and without a phase track, under every haploid rule and in
    /// either read order, and must hand the records it does not cover (a
    /// dosage track, a malformed record) back to the byte path.
    #[test]
    fn packed_block_decode_matches_byte_path() {
        fn rand(state: &mut u64) -> u64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        }
        fn random_cats(n: usize, state: &mut u64) -> Vec<u8> {
            (0..n).map(|_| (rand(state) & 3) as u8).collect()
        }
        /// A difflist over up to 10 samples, also applied to `cats`.
        fn difflist(n: usize, state: &mut u64, cats: &mut [u8]) -> Vec<u8> {
            let mut sids = Vec::new();
            let mut sid = (rand(state) % 3) as usize;
            while sid < n && sids.len() < 10 {
                sids.push(sid);
                sid += 1 + (rand(state) % 7) as usize;
            }
            let vals: Vec<u8> = sids.iter().map(|_| (rand(state) & 3) as u8).collect();
            let mut out = encode_varint(sids.len() as u64);
            if sids.is_empty() {
                return out;
            }
            push_sid(&mut out, sids[0] as u32, sample_id_bytes(n));
            out.extend_from_slice(&pack_twobit_values(&vals));
            for pair in sids.windows(2) {
                out.extend_from_slice(&encode_varint((pair[1] - pair[0]) as u64));
            }
            for (&sample, &val) in sids.iter().zip(&vals) {
                cats[sample] = val;
            }
            out
        }
        fn phase_track(het: usize, present: bool, state: &mut u64) -> Vec<u8> {
            let mut bits = vec![present];
            let mut phased = het;
            if present {
                phased = 0;
                for _ in 0..het {
                    let bit = rand(state) & 1 == 1;
                    phased += usize::from(bit);
                    bits.push(bit);
                }
                while bits.len() % 8 != 0 {
                    bits.push(false);
                }
            }
            for _ in 0..phased {
                bits.push(rand(state) & 1 == 1);
            }
            let mut out = vec![0u8; bits.len().div_ceil(8)];
            for (i, &bit) in bits.iter().enumerate() {
                if bit {
                    out[i >> 3] |= 1 << (i & 7);
                }
            }
            out
        }
        let het = |cats: &[u8]| cats.iter().filter(|&&c| c == 1).count();

        for n in [1usize, 2, 3, 4, 5, 31, 32, 33, 63, 64, 65, 127, 200, 255] {
            let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ n as u64;
            let mut records: Vec<(u8, Vec<u8>)> = Vec::new();

            let cats0 = random_cats(n, &mut state);
            records.push((0, pack_twobit_values(&cats0)));
            for ld_type in [2u8, 3] {
                let mut cats = cats0.clone();
                records.push((ld_type, difflist(n, &mut state, &mut cats)));
            }

            // Type 1: het everywhere, hom ALT where the bit is set, then patched.
            let mut cats3 = vec![1u8; n];
            let mut rec = vec![5u8];
            let mut bits = vec![0u8; n.div_ceil(8)];
            for sample in 0..n {
                if rand(&mut state) & 1 == 1 {
                    bits[sample >> 3] |= 1 << (sample & 7);
                    cats3[sample] = 2;
                }
            }
            rec.extend_from_slice(&bits);
            rec.extend_from_slice(&difflist(n, &mut state, &mut cats3));
            records.push((1, rec));
            let mut cats = cats3.clone();
            records.push((2, difflist(n, &mut state, &mut cats)));

            for (main_type, fill) in [(4u8, 0u8), (6, 2), (7, 3)] {
                let mut cats = vec![fill; n];
                records.push((main_type, difflist(n, &mut state, &mut cats)));
            }

            let cats8 = random_cats(n, &mut state);
            let mut rec = pack_twobit_values(&cats8);
            rec.extend_from_slice(&phase_track(het(&cats8), false, &mut state));
            records.push((0x10, rec));
            let cats9 = random_cats(n, &mut state);
            let mut rec = pack_twobit_values(&cats9);
            rec.extend_from_slice(&phase_track(het(&cats9), true, &mut state));
            records.push((0x10, rec));
            let mut cats10 = cats9.clone();
            let mut rec = difflist(n, &mut state, &mut cats10);
            rec.extend_from_slice(&phase_track(het(&cats10), true, &mut state));
            records.push((0x12, rec));

            // 11: a trailing byte; 12: a dense dosage track.
            let mut rec = pack_twobit_values(&cats0);
            rec.push(0);
            records.push((0, rec));
            let mut rec = pack_twobit_values(&cats0);
            for sample in 0..n {
                rec.extend_from_slice(&(sample as u16).wrapping_mul(977).to_le_bytes());
            }
            records.push((0x40, rec));

            let m = records.len();
            let rec_types: Vec<u8> = records.iter().map(|(ty, _)| *ty).collect();
            let rec_lens: Vec<u32> = records.iter().map(|(_, rec)| rec.len() as u32).collect();
            let data: Vec<u8> = records.iter().flat_map(|(_, rec)| rec.clone()).collect();
            let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(data));
            let decoder = || {
                let hdr = PgenHeader {
                    mode: PgenMode::Var,
                    m_variants: m as u32,
                    n_samples: n as u32,
                    fmt_byte: 0,
                    block_offsets: vec![0],
                    rec_types: rec_types.clone(),
                    rec_lens: rec_lens.clone(),
                };
                PgenDecoder::new(Arc::clone(&src), hdr, n, m, vec![1; m]).unwrap()
            };

            let forward: Vec<usize> = (0..m).collect();
            let backward: Vec<usize> = (0..m).rev().collect();
            for order in [&forward, &backward] {
                let mut fast = decoder();
                let mut slow = decoder();
                for &idx in order {
                    let mut block = vec![0u8; n.div_ceil(4)];
                    let handled = fast.try_decode_packed_block(idx as u32, &mut block);
                    let mut hard = vec![255u8; n];
                    let decoded = slow.decode_variant_hardcalls(idx as u32, 1, &mut hard, None);
                    match idx {
                        11 => {
                            assert!(!handled, "n={n}: trailing data taken by the packed path");
                            assert!(decoded.is_err());
                        }
                        12 => {
                            assert!(!handled, "n={n}: dosage track taken by the packed path");
                            decoded.unwrap();
                        }
                        _ => {
                            assert!(handled, "n={n} record {idx}: not handled");
                            decoded.unwrap();
                            let mut want = vec![0u8; n.div_ceil(4)];
                            pack_hard_calls(&mut want, &hard);
                            assert_eq!(block, want, "n={n} record {idx}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn multiallelic_alt1_patches_apply() {
        let record = vec![0u8, 0x01, 0x01, 0x01, 0x0A];
        let mut cats = vec![1u8, 2, 2];
        let mut out = vec![255u8; 3];
        let mut cursor = 0usize;
        apply_multiallelic_and_project(&record, &mut cursor, 3, &mut cats, 3, 1, &mut out).unwrap();
        assert_eq!(out, vec![0, 0, 2]);
        assert_eq!(cursor, record.len());
    }

    /// The records of a fixed-width file follow its 12-byte header, or the bit for each variant
    /// that the control byte may put between them.
    #[test]
    fn fixed_width_records_follow_the_header() {
        let open = |file: Vec<u8>| -> Result<PgenDecoder, PipelineError> {
            let src: Arc<dyn ByteRangeSource> = Arc::new(VecSource::new(file));
            let hdr = PgenHeader::parse(&*src)?;
            PgenDecoder::new(src, hdr, 8, 3, vec![1; 3])
        };
        let records = [0xaau8, 0x00, 0x00, 0x00, 0x00, 0x01];
        for (control, bits) in [(0x40u8, vec![]), (0xc0, vec![0b101u8])] {
            let header = [0x6c, 0x1b, 0x02, 3, 0, 0, 0, 8, 0, 0, 0, control];
            let file = [&header[..], &bits[..], &records[..]].concat();
            let mut decoder = open(file.clone()).unwrap();
            for (record, expected) in [
                (0, [2, 2, 2, 2, 0, 0, 0, 0]),
                (1, [0; 8]),
                (2, [0, 0, 0, 0, 1, 0, 0, 0]),
            ] {
                let mut calls = [0u8; 8];
                decoder
                    .decode_variant_hardcalls(record, 1, &mut calls, None)
                    .unwrap();
                assert_eq!(calls, expected, "control byte {control:#x}, record {record}");
            }
            for damaged in [file[..file.len() - 1].to_vec(), [&file[..], &[0]].concat()] {
                let error = open(damaged).err().expect("a file of another length");
                assert!(error.to_string().contains("bytes, not the"), "{error}");
            }
        }
    }

    #[test]
    fn parse_fixhard_reads_fmt_byte() {
        let m_variants = 3u32;
        let n_samples = 8u32;
        let fmt = 0b1100_0000u8;
        let mut data = vec![0u8; 12];
        data[0] = 0x6c;
        data[1] = 0x1b;
        data[2] = 0x02;
        data[3..7].copy_from_slice(&m_variants.to_le_bytes());
        data[7..11].copy_from_slice(&n_samples.to_le_bytes());
        data[11] = fmt;
        let src = VecSource::new(data);
        let header = PgenHeader::parse(&src).unwrap();
        assert_eq!(header.mode, PgenMode::FixHard);
        assert_eq!(header.m_variants, m_variants);
        assert_eq!(header.n_samples, n_samples);
        assert_eq!(header.fmt_byte, fmt);
    }

    #[test]
    fn fam_row_uses_sid_when_iid_missing() {
        let fields = ["", "unused", "sid123", "1"];
        let cols = PsamColumns {
            fid_idx: Some(0),
            iid_idx: None,
            pat_idx: None,
            mat_idx: None,
            sex_idx: Some(3),
            pheno_idx: None,
            pheno1_idx: None,
            sid_idx: Some(2),
        };
        let fam = FamRow::from_fields(&fields, &cols);
        assert_eq!(fam.iid, "sid123");
        assert_eq!(fam.fid, "sid123");
        assert_eq!(fam.sex, "1");
    }

    #[test]
    fn fam_row_defaults_fid_to_resolved_iid() {
        let fields = ["iid789", ""];
        let cols = PsamColumns {
            fid_idx: Some(1),
            iid_idx: Some(0),
            ..PsamColumns::default()
        };
        let fam = FamRow::from_fields(&fields, &cols);
        assert_eq!(fam.iid, "iid789");
        assert_eq!(fam.fid, "iid789");
    }

    #[test]
    fn coerce_pheno_token_handles_missing_values() {
        assert_eq!(coerce_pheno_token("   "), "-9");
        assert_eq!(coerce_pheno_token("NaN"), "-9");
        assert_eq!(coerce_pheno_token("1.5"), "1.5");
        assert_eq!(coerce_pheno_token("nonsense"), "-9");
    }
}

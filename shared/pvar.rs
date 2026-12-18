//! The lines of a `.pvar`.

/// Which column holds what.
#[derive(Clone, Copy)]
struct Columns {
    chrom: usize,
    pos: usize,
    reference: usize,
    alts: usize,
    filter: Option<usize>,
    /// Whether a header line names them.
    named: bool,
}

/// What a `.pvar` line says of where its variant lies, what its alleles are and which filters it failed.
pub(crate) struct Record<'l> {
    pub(crate) chrom: &'l str,
    pub(crate) pos: &'l str,
    pub(crate) reference: &'l str,
    pub(crate) alts: &'l str,
    pub(crate) filter: Option<&'l str>,
}

impl Columns {
    fn named(names: &str) -> Result<Self, String> {
        let column = |name: &str| names.split_ascii_whitespace().position(|held| held.eq_ignore_ascii_case(name));
        let needed = |name: &str| column(name).ok_or_else(|| format!("the .pvar header has no {name} column"));
        Ok(Self {
            chrom: needed("CHROM")?,
            pos: needed("POS").or_else(|missing| column("BP").ok_or(missing))?,
            reference: needed("REF")?,
            alts: needed("ALT")?,
            filter: column("FILTER"),
            named: true,
        })
    }

    /// The columns of a `.pvar` without a header line, which PLINK 2 reads as those of a `.bim`: the
    /// ALT stands before the REF. The third of six is the position in centimorgans.
    fn of_bim(count: usize) -> Result<Self, String> {
        let pos = match count {
            0..5 => return Err(format!(
                "a .pvar without a header line needs at least five columns, and it has {count}; add the #CHROM line that names them"
            )),
            5 => 2,
            _ => 3,
        };
        Ok(Self {
            chrom: 0,
            pos,
            alts: pos + 1,
            reference: pos + 2,
            filter: None,
            named: false,
        })
    }

    fn record(self, line: &str) -> Result<Record<'_>, String> {
        let (mut chrom, mut pos, mut reference, mut alts, mut filter) = (None, None, None, None, None);
        let last = self.chrom.max(self.pos).max(self.reference).max(self.alts).max(self.filter.unwrap_or(0));
        for (column, field) in line.split_ascii_whitespace().take(last + 1).enumerate() {
            if column == self.chrom {
                chrom = Some(field);
            } else if column == self.pos {
                pos = Some(field);
            } else if column == self.reference {
                reference = Some(field);
            } else if column == self.alts {
                alts = Some(field);
            } else if Some(column) == self.filter {
                filter = Some(field);
            }
        }
        let (Some(chrom), Some(pos), Some(reference), Some(alts)) = (chrom, pos, reference, alts) else {
            return Err("it lacks a column that the lines before it have".to_string());
        };
        // PLINK 2 refuses it too: the columns may be in another order than a .bim's.
        if !self.named && [reference, alts].iter().any(|alleles| alleles.contains(',')) {
            return Err("it lists several ALTs, but no header line names the columns; add the #CHROM line that does".to_string());
        }
        Ok(Record {
            chrom,
            pos,
            reference,
            alts,
            filter,
        })
    }
}

/// The columns of a `.pvar` that is read line by line: those of the last header line or, where there is
/// none, those that the first record has.
#[derive(Clone, Copy, Default)]
pub(crate) struct Layout(Option<Columns>);

impl Layout {
    /// The record on `line`, or `None` for a blank line, a comment or a header line.
    pub(crate) fn read<'l>(&mut self, line: &'l [u8]) -> Result<Option<Record<'l>>, String> {
        let line = str::from_utf8(line).map_err(|err| err.to_string())?.trim_ascii();
        if line.is_empty() || line.starts_with("##") {
            return Ok(None);
        }
        if let Some(names) = line.strip_prefix('#') {
            self.0 = Some(Columns::named(names)?);
            return Ok(None);
        }
        let columns = match self.0 {
            Some(columns) => columns,
            None => Columns::of_bim(line.split_ascii_whitespace().count())?,
        };
        self.0 = Some(columns);
        columns.record(line).map(Some)
    }
}

/// The ALT alleles that an ALT field names, in its order.
pub(crate) fn alt_alleles(alts: &str) -> impl Iterator<Item = &str> + Clone {
    alts.split(',').filter(|alt| !alt.is_empty() && *alt != ".")
}

/// The second allele of each row that a record makes: its ALTs, or one `.` when it names none, so that
/// the calls of people who all carry the REF still make a row.
pub(crate) fn row_alleles(alts: &str) -> impl Iterator<Item = &str> {
    let named = alt_alleles(alts);
    let unnamed = named.clone().next().is_none().then_some(".");
    named.chain(unnamed)
}

//! Which allele of a genomic position a score row scores: one rule for every genotype format.
//!
//! A site is every variant row at one position: one ALT of a VCF, BCF or `.pvar` record, or a
//! `.bim` row. Splitting multiallelic records into biallelic ones (bcftools norm -m-, the `.pgen`
//! reader's per-ALT rows) and joining them back keep exactly two things for every person: the
//! copies of each ALT, which only that ALT's own row records, and the ploidy. A row's REF side also
//! counts every other ALT at the site once the site is split. A score row's dose is the copies of
//! its effect allele, as plink2 --score counts them, so it is the ALT's own copies when the effect
//! allele is an ALT, and the ploidy less the copies of every ALT at the site when it is the REF.
//! That is the one dose every representation of the same genotypes agrees on.
//!
//! Variants. A row's two alleles are compared with the trailing characters they share removed while
//! each keeps one, since joining pads alleles with the reference bases a REF lacks: CA>CAA is C>CA.
//! Rows with the same trimmed REF and ALT measure one variant: an array's duplicate probe, or a
//! repeated record. A person's copies of the variant's ALT are the one value its rows with a call
//! agree on; a missing call is no measurement, and rows that disagree leave the copies unknown.
//!
//! REF. A VCF, BCF or `.pvar` record declares its REF, and a site whose rows all declare theirs has
//! that one reading, or none when the REFs disagree. A `.bim` row declares none: PLINK 1 orders its
//! alleles by frequency, and plink2 reads allele 2 only as a provisional REF. So such a site is read
//! from its alleles: a reading picks each variant's REF, as one of its two alleles, so that every
//! row's REF as written is a prefix of the longest, as REFs read from one reference sequence are. A
//! split site always has the reading whose REF every variant carries.
//! - One reading: its REF is the site's.
//! - Several readings: a score row is scored only when every reading gives it the same dose, and
//!   left out otherwise. A lone variant's doses are its own rows' under every reading; variants read
//!   more than one way need an allele that is a prefix of another (an insertion's C and CA). A row
//!   naming a variant that several undeclared rows of such alleles measure is left out too: they
//!   could be an insertion and a deletion. Rows that write the two alleles alike, and in one order,
//!   are one variant. PLINK 1 writes a deletion in an insertion's order only when it is commoner
//!   than what it deletes from, and then the two rows disagree on everyone with a copy of the REF.
//! - No reading, as for a probe and its strand complement: the rows are separate measurements, no
//!   REF is the site's, and a score row counts its effect allele on its own variant's rows.
//!
//! One allele alone. Where nobody carries a second allele, a row may leave it unnamed: `0` in a
//! `.bim`, an ALT of `.` in a VCF, BCF or `.pvar`. Such a row stands for one row for each allele the
//! score rows at its position put beside the one it holds ([`unseen_alleles`]), so a person's calls
//! count as they do on a row that names both. Where another row names a variant's two alleles, its
//! call goes first: an array may have a probe for C>G, which nobody here carries, beside one for
//! C>T, and only the second sees the T. Alleles are taken as written here as everywhere.
//!
//! Score rows. A row naming its other allele names the variant whose trimmed alleles are its own
//! two, trimmed, on the side its effect allele is on; two variants carrying them (C>CA and CA>C)
//! are two variants the row cannot tell apart, and it is left out. A row naming none (".") or
//! candidates ("A/G") names the allele of the site its effect allele is, compared as written with
//! each variant's trimmed alleles, beside a listed other allele: an ALT of one variant, or the REF,
//! which a site read one way has once however many variants carry it. Naming more than one allele
//! drops the row's weights and counts them.
//!
//! Doses. A (variant, score) is one matched variant of the score, counted once however many of the
//! score's rows name it. It scores the variant's own rows, unless one of its rows names the REF of a
//! site read one way with more than one variant: then every one of its rows waits on the whole site,
//! whose REF copies are the ploidy the records agree on less every variant's ALT copies. A pair
//! whose copies are unknown, or whose site's ALTs pass the ploidy, adds nothing and is missing once.

/// `reference` and `alternate` without the trailing characters they share, while each keeps one.
pub(crate) fn trimmed<'a>(reference: &'a str, alternate: &'a str) -> (&'a str, &'a str) {
    let (mut reference, mut alternate) = (reference, alternate);
    loop {
        let (mut shorter_reference, mut shorter_alternate) = (reference.chars(), alternate.chars());
        match (shorter_reference.next_back(), shorter_alternate.next_back()) {
            (Some(last), Some(other_last))
                if last == other_last
                    && !shorter_reference.as_str().is_empty()
                    && !shorter_alternate.as_str().is_empty() =>
            {
                reference = shorter_reference.as_str();
                alternate = shorter_alternate.as_str();
            }
            _ => return (reference, alternate),
        }
    }
}

/// The text of an allele that nobody carries and a row leaves unnamed.
pub(crate) const UNSEEN: &str = ".";

/// Whether an ALT field names no allele: it is missing, or holds alone what a gVCF writes for
/// whatever other allele there may be.
pub(crate) fn names_no_alternate(alts: &str) -> bool {
    matches!(alts, "" | "." | "<NON_REF>" | "<*>")
}

/// The FORMAT fields of which a 0 says that the file has no data for a person's call. Someone without
/// reads can be written as 0/0 with 0 in these, and such a call is missing. Where a record names an
/// ALT that holds for the DP alone. RGQ stands in for GQ where nobody has a variant.
pub(crate) const DATA_FIELDS: [&str; 4] = ["DP", "MIN_DP", "GQ", "RGQ"];

/// The alleles a row holding `known` alone stands for beside it: each allele that `rows`, the
/// (effect, other) alleles of the score rows at its position, put there, once, or [`UNSEEN`] when
/// they put none. The alleles its record names itself, `own`, have rows already and are not among them.
pub(crate) fn unseen_alleles<'r>(
    known: &'r str,
    own: impl Iterator<Item = &'r str> + Clone,
    rows: impl Iterator<Item = (&'r str, &'r str)> + Clone,
) -> impl Iterator<Item = &'r str> {
    let named = rows
        .filter_map(move |(effect, other)| unseen_allele(known, effect, other))
        .filter(move |&allele| own.clone().all(|other| other != allele));
    let earlier = named.clone();
    let mut distinct = named
        .enumerate()
        .filter(move |&(index, allele)| earlier.clone().take(index).all(|other| other != allele))
        .map(|(_, allele)| allele)
        .peekable();
    let unnamed = distinct.peek().is_none().then_some(UNSEEN);
    distinct.chain(unnamed)
}

/// The allele a score row puts beside `known`: the other of its two when one is `known`, or, when
/// it names no single other allele, a candidate beside its effect allele. `None` when neither is
/// `known`, and when the other goes on from it: two copies of C at a position say nothing about an
/// insertion C>CA there.
pub(crate) fn unseen_allele<'r>(known: &str, effect_allele: &'r str, other_allele: &'r str) -> Option<&'r str> {
    let differs = |allele: &&str| !allele.starts_with(known);
    if names_no_single_other_allele(other_allele) {
        let mut candidates = other_allele.split(BETWEEN_CANDIDATES).filter(|&allele| allele != UNSEEN);
        return if effect_allele == known {
            candidates.find(differs)
        } else {
            candidates.any(|allele| allele == known).then_some(effect_allele).filter(differs)
        };
    }
    let (effect, other) = trimmed(effect_allele, other_allele);
    let unseen = if effect == known {
        other
    } else if other == known {
        effect
    } else {
        return None;
    };
    Some(unseen).filter(differs)
}

/// Adds to `written` the row of `record` with these `alleles`, or, where it holds one allele alone, the
/// rows it stands for beside the score rows `named` at its position, other than those of the alleles in
/// the record's `own` rows. Says whether it holds one alone.
pub(crate) fn add_row<'r>(
    written: &mut Vec<(usize, &'r str, &'r str)>,
    record: usize,
    alleles: (&'r str, &'r str),
    own: impl Iterator<Item = &'r str> + Clone,
    named: impl Iterator<Item = (&'r str, &'r str)> + Clone,
) -> bool {
    match alleles {
        (UNSEEN, known) if known != UNSEEN => {
            written.extend(unseen_alleles(known, own, named).map(|allele| (record, allele, known)));
            true
        }
        (known, UNSEEN) if known != UNSEEN => {
            written.extend(unseen_alleles(known, own, named).map(|allele| (record, known, allele)));
            true
        }
        (first, second) => {
            written.push((record, first, second));
            false
        }
    }
}

/// Which side of the variant with the trimmed `reference` and `alternate` a score row names:
/// `Some(true)` the REF, `Some(false)` the ALT, and `None` neither. A row naming its other allele names the side of
/// its effect allele when its trimmed alleles are the variant's; a row naming none, or several
/// candidates, names the side its effect allele is, beside a listed other allele.
#[inline]
fn row_side(
    effect_allele: &str,
    other_allele: &str,
    reference: &str,
    alternate: &str,
) -> Option<bool> {
    let (effect, other_is_reference, other_is_alternate) = if names_no_single_other_allele(other_allele) {
        let listed = |allele: &str| other_allele == "." || other_allele.split(BETWEEN_CANDIDATES).any(|c| c == allele);
        (effect_allele, listed(reference), listed(alternate))
    } else {
        let (effect, other) = trimmed(effect_allele, other_allele);
        (effect, other == reference, other == alternate)
    };
    if effect == alternate && other_is_reference {
        Some(false)
    } else if effect == reference && other_is_alternate {
        Some(true)
    } else {
        None
    }
}

/// How a score row meets a site of one row that holds both of its alleles, `first` and `second`. This is
/// [`Site::match_row`] there: a lone variant's rows give the doses of both under every reading.
pub(crate) fn match_lone_row(effect_allele: &str, other_allele: &str, (first, second): (&str, &str)) -> RowMatch {
    let (reference, alternate) = trimmed(first, second);
    match row_side(effect_allele, other_allele, reference, alternate) {
        Some(false) => RowMatch::Scores(SiteAllele::Alternate(0)),
        Some(true) => RowMatch::Scores(SiteAllele::Reference(0)),
        None => RowMatch::NoVariant,
    }
}

/// Which strand a score's rows are on, seen from the genotypes, where they do not show it themselves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Strand {
    #[default]
    Written,
    Other,
    /// Its rows show both.
    Unknown,
    /// None of its rows shows one.
    Unshown,
}

/// The base across from one, for a single base.
fn across(allele: &str) -> Option<&'static str> {
    match allele {
        "A" => Some("T"),
        "C" => Some("G"),
        "G" => Some("C"),
        "T" => Some("A"),
        _ => None,
    }
}

/// The alleles of a score row on the other strand, or `None` for a row of more than single bases.
///
/// The PGS Catalog looks up the alleles known at the place beside the effect allele as written, so an other allele
/// that was `looked_up` is on the strand of the genotypes and stays. If it is the effect allele once that is
/// turned, no other allele is told, or the other candidates are.
pub(crate) fn on_other_strand(effect_allele: &str, other_allele: &str, looked_up: bool) -> Option<(Box<str>, Box<str>)> {
    let effect = across(effect_allele)?;
    let mut others = Vec::new();
    for allele in other_allele.split(BETWEEN_CANDIDATES).filter(|&allele| allele != ".") {
        let turned = across(allele)?;
        match looked_up {
            false => others.push(turned),
            true if allele != effect => others.push(allele),
            true => {}
        }
    }
    let others = others.join("/");
    let other = if others.is_empty() { "." } else { others.as_str() };
    Some((effect.into(), other.into()))
}

/// How a score row meets a site as its file has it, and on the other strand.
///
/// A row that names its other allele is on the strand on which its alleles fit. One that fits on both, as an
/// A/T row does an A/T site, is on the strand of its score. So is a row that names no other allele, on
/// whichever it fits: the genotypes need not name an allele that nobody has, so where a row's G is not at a
/// site with a C, it can be the C on the other strand or the unseen G of a C>G. A row with candidates for its
/// other allele can be that unseen G too if the site's REF is one of them, and shows its strand if it is not.
///
/// Where the PGS Catalog looked up the other alleles, an effect allele that has one is known at the place as
/// written. If it fits on the other strand alone, it is that or an allele that the genotypes do not have, and is
/// turned unless the score is as written. One without is not known there, which shows that it is on the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BothWays {
    pub(crate) written: RowMatch,
    /// `None` for a row that names more than single bases, which is not turned.
    turned: Option<RowMatch>,
    /// Whether a fit as written alone shows that the row is as written.
    shows_written: bool,
    /// Whether a fit on the other strand alone shows that the row is on it.
    shows_other: bool,
    /// Whether the PGS Catalog looked up the other allele, or found none.
    looked_up: bool,
}

impl BothWays {
    /// How a row with these alleles `meets` a site, and with those it has on the other strand. `looked_up` says
    /// that its other allele, or that it has none, is from the PGS Catalog.
    pub(crate) fn new(
        (effect, other): (&str, &str),
        turned: Option<(&str, &str)>,
        looked_up: bool,
        meets: impl Fn(&str, &str) -> RowMatch,
    ) -> Self {
        // Whether a row can be at the site with an effect allele that the genotypes do not name.
        let unseen = |other: &str| {
            let is_reference = |allele| matches!(meets(allele, "."), RowMatch::Scores(SiteAllele::Reference(_)));
            other == "." || other.split(BETWEEN_CANDIDATES).any(is_reference)
        };
        Self {
            written: meets(effect, other),
            turned: turned.map(|(effect, other)| meets(effect, other)),
            shows_written: looked_up || turned.is_none_or(|(_, other)| !unseen(other)),
            shows_other: if looked_up { other == "." } else { !unseen(other) },
            looked_up,
        }
    }

    pub(crate) fn fits_nowhere(&self) -> bool {
        self.written == RowMatch::NoVariant && self.turned.is_none_or(|turned| turned == RowMatch::NoVariant)
    }

    /// The one strand on which the row fits, if it speaks for the strand of its score. At a site whose
    /// record names both alleles, as `whole` says, a row without an other allele does too.
    pub(crate) fn speaks_for(&self, whole: bool) -> Option<Strand> {
        match (self.written, self.turned?) {
            (RowMatch::Scores(_), RowMatch::NoVariant) if whole || self.shows_written => Some(Strand::Written),
            (RowMatch::NoVariant, RowMatch::Scores(_)) if self.shows_other || (whole && !self.looked_up) => {
                Some(Strand::Other)
            }
            _ => None,
        }
    }

    /// Whether the row counts by the strand of its score.
    pub(crate) fn follows(&self) -> bool {
        self.turned.is_some_and(|turned| match (self.written, turned) {
            (RowMatch::NoVariant, RowMatch::NoVariant) => false,
            (RowMatch::NoVariant, _) => !self.shows_other,
            (_, RowMatch::NoVariant) => !self.shows_written,
            _ => true,
        })
    }

    /// How the row meets the site on the strand that counts, where its score is on this `strand`.
    pub(crate) fn on(&self, strand: Strand) -> RowMatch {
        let Some(turned) = self.turned else {
            return self.written;
        };
        match (self.written, turned, strand) {
            (RowMatch::NoVariant, turned, _) if self.shows_other => turned,
            (RowMatch::NoVariant, turned, Strand::Unknown) if self.looked_up => turned,
            (written, RowMatch::NoVariant, _) if self.shows_written => written,
            (written, RowMatch::NoVariant, Strand::Unknown | Strand::Unshown) => written,
            (_, _, Strand::Unknown) | (RowMatch::NoVariant, _, Strand::Unshown) => RowMatch::EitherStrand,
            (written, _, Strand::Written | Strand::Unshown) => written,
            (_, turned, Strand::Other) => turned,
        }
    }
}

/// What separates the candidates for an other allele that harmonized PGS Catalog files infer: "G/T",
/// or in some files "GTT,AT".
const BETWEEN_CANDIDATES: [char; 2] = ['/', ','];

/// Other-allele text that names no single allele: "." where the score file gave none, or several
/// candidates.
pub(crate) fn names_no_single_other_allele(other_allele: &str) -> bool {
    other_allele == "." || other_allele.contains(BETWEEN_CANDIDATES)
}

/// One variant at a site: a distinct trimmed (REF, ALT), in the site's reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Variant<'a> {
    pub(crate) reference: &'a str,
    pub(crate) alternate: &'a str,
    /// The first row measuring it as written, REF first, for messages.
    pub(crate) written: (&'a str, &'a str),
}

/// The allele of a site a score row scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SiteAllele {
    /// The ALT of variant `k`.
    Alternate(usize),
    /// The REF of variant `k`: the site's REF, when the site has one.
    Reference(usize),
}

impl SiteAllele {
    /// The variant whose alleles the row names.
    pub(crate) fn variant(self) -> usize {
        match self {
            Self::Alternate(variant) | Self::Reference(variant) => variant,
        }
    }
}

/// How a score row's alleles meet a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowMatch {
    /// The row scores this allele.
    Scores(SiteAllele),
    /// No variant at the site carries the row's alleles.
    NoVariant,
    /// They are more than one allele of the site, or not the same one in every reading of it, so
    /// which the row scores is unknown.
    Several,
    /// They fit on the other strand, do not show that they are on it, and the score's strand is unknown.
    EitherStrand,
}

/// What the site's rows say about its REF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SiteReference {
    /// One reading holds every REF on one reference sequence: its REF is the site's.
    Known,
    /// Several readings do, so the REF of some variant depends on which.
    Unread,
    /// No reading does: the rows are separate measurements, not one site.
    Separate,
}

/// The variants at one position, the rows that measure each and how the site is read.
#[derive(Debug)]
pub(crate) struct Site<'a> {
    variants: Vec<Variant<'a>>,
    /// The variant each row measures, in row order.
    row_variants: Vec<usize>,
    /// Per row, whether its first written allele is its REF in the site's reading.
    first_is_reference: Vec<bool>,
    reference: SiteReference,
    /// Per variant, whether every reading gives it the same REF.
    settled: Vec<bool>,
    /// Per variant, whether its rows could be two different variants: undeclared rows that write an
    /// insertion's alleles differently, which read as an insertion and a deletion as well.
    indistinct: Vec<bool>,
    /// A variant one record lists as two of its ALTs.
    listed_twice: Option<usize>,
}

impl<'a> Site<'a> {
    /// The site of `rows`, each a record's index and its two alleles as written. When `declared`,
    /// the first is the REF, as a VCF, BCF or `.pvar` record writes it; otherwise either may be, as
    /// on a `.bim` row, and the first is read as the REF where the alleles leave the choice free.
    pub(crate) fn new(rows: &[(usize, &'a str, &'a str)], declared: bool) -> Self {
        // Variants: rows with the same trimmed alleles, in order when the REF is written.
        let mut variant_rows: Vec<Vec<usize>> = Vec::new();
        let mut pairs: Vec<(&'a str, &'a str)> = Vec::new();
        let mut row_variants = Vec::with_capacity(rows.len());
        let mut listed_twice = None;
        for (row, &(record, first, second)) in rows.iter().enumerate() {
            let pair = trimmed(first, second);
            let found = pairs.iter().position(|&(x, y)| {
                (x, y) == pair || (!declared && (y, x) == pair)
            });
            let variant = match found {
                Some(variant) => {
                    if declared && variant_rows[variant].iter().any(|&earlier| rows[earlier].0 == record) {
                        listed_twice.get_or_insert(variant);
                    }
                    variant_rows[variant].push(row);
                    variant
                }
                None => {
                    pairs.push(pair);
                    variant_rows.push(vec![row]);
                    pairs.len() - 1
                }
            };
            row_variants.push(variant);
        }
        let indistinct = pairs
            .iter()
            .zip(&variant_rows)
            .map(|(&(x, y), measured)| {
                let written = |row: usize| (rows[row].1, rows[row].2);
                !declared
                    && x != y
                    && (x.starts_with(y) || y.starts_with(x))
                    && measured.iter().any(|&row| written(row) != written(measured[0]))
            })
            .collect();

        let (reference, chosen, settled) = match read_site(rows, &pairs, &row_variants, declared) {
            None => (SiteReference::Separate, vec![true; pairs.len()], vec![true; pairs.len()]),
            Some((first, settled)) if settled.iter().all(|&settled| settled) => (SiteReference::Known, first, settled),
            Some((first, settled)) => (SiteReference::Unread, first, settled),
        };
        let variants = pairs
            .iter()
            .zip(&variant_rows)
            .zip(&chosen)
            .map(|((&(x, y), rows_of), &first_is_reference)| {
                let (_, written_first, written_second) = rows[rows_of[0]];
                // The written row's REF, in the orientation of its variant's pair.
                let row_first_is_reference = (x, y) == trimmed(written_first, written_second);
                let written = if row_first_is_reference == first_is_reference {
                    (written_first, written_second)
                } else {
                    (written_second, written_first)
                };
                let (reference, alternate) = if first_is_reference { (x, y) } else { (y, x) };
                Variant {
                    reference,
                    alternate,
                    written,
                }
            })
            .collect();
        let first_is_reference = rows
            .iter()
            .zip(&row_variants)
            .map(|(&(_, first, second), &variant)| {
                let pair_first = pairs[variant].0 == trimmed(first, second).0;
                pair_first == chosen[variant]
            })
            .collect();
        Site {
            variants,
            row_variants,
            first_is_reference,
            reference,
            settled,
            indistinct,
            listed_twice,
        }
    }

    pub(crate) fn variants(&self) -> &[Variant<'a>] {
        &self.variants
    }

    /// The variant each row measures, in row order.
    pub(crate) fn row_variants(&self) -> &[usize] {
        &self.row_variants
    }

    /// Per row, whether its first written allele is its REF.
    pub(crate) fn first_is_reference(&self) -> &[bool] {
        &self.first_is_reference
    }

    /// Whether a REF named through `allele` is the site's, so that its dose is the ploidy less every
    /// ALT's copies: the site is read one way and has more than one variant. Otherwise the variant's
    /// own rows give it, as they give an ALT.
    pub(crate) fn reads_whole_site(&self, allele: SiteAllele) -> bool {
        matches!(allele, SiteAllele::Reference(_))
            && self.reference == SiteReference::Known
            && self.variants.len() > 1
    }

    /// A variant one record lists as two of its ALTs, which makes its copies unknowable.
    pub(crate) fn listed_twice(&self) -> Option<usize> {
        self.listed_twice
    }

    /// How a score row with `effect_allele` and `other_allele` meets the site. A row naming its
    /// other allele scores the variant whose trimmed alleles are the row's two, on the side its
    /// effect allele is on. A row naming none, or several candidates, scores the one allele of the
    /// site that is its effect allele beside a listed other allele: an ALT of one variant, or the
    /// site's REF, which every variant carries.
    pub(crate) fn match_row(&self, effect_allele: &str, other_allele: &str) -> RowMatch {
        let effect_only = names_no_single_other_allele(other_allele);
        let one_reference = self.reference == SiteReference::Known;
        let mut found: Option<SiteAllele> = None;
        for (index, variant) in self.variants.iter().enumerate() {
            let allele = match row_side(effect_allele, other_allele, variant.reference, variant.alternate) {
                Some(false) => SiteAllele::Alternate(index),
                Some(true) => SiteAllele::Reference(index),
                None => continue,
            };
            match found {
                None => found = Some(allele),
                // An effect-only row names the one REF of a site read one way through every
                // variant. Two variants carrying a named pair are two variants however they name it.
                Some(SiteAllele::Reference(_))
                    if effect_only && one_reference && matches!(allele, SiteAllele::Reference(_)) => {}
                Some(_) => return RowMatch::Several,
            }
        }
        let Some(allele) = found else {
            return RowMatch::NoVariant;
        };
        let variant = allele.variant();
        // A variant whose rows may be two variants, or whose REF depends on the reading, gives the
        // row a dose that depends on which. So does the site's REF of a site read several ways. A
        // single variant's dose of either allele is its own rows' whatever its reading.
        let unread = self.indistinct[variant]
            || (self.reference == SiteReference::Unread
                && self.variants.len() > 1
                && (!self.settled[variant] || matches!(allele, SiteAllele::Reference(_))));
        if unread { RowMatch::Several } else { RowMatch::Scores(allele) }
    }

    /// [`Self::match_row`] for a row that is to be scored. A record that lists an ALT twice leaves its
    /// copies unknown, and so the REF's.
    pub(crate) fn scored(&self, effect_allele: &str, other_allele: &str) -> RowMatch {
        match (self.match_row(effect_allele, other_allele), self.listed_twice) {
            (RowMatch::Scores(SiteAllele::Reference(_)), Some(_)) => RowMatch::Several,
            (RowMatch::Scores(allele), Some(twice)) if allele.variant() == twice => RowMatch::Several,
            (decision, _) => decision,
        }
    }
}

/// The first reading of a site, as whether each variant's REF is the first allele of its trimmed
/// pair, and whether every reading gives each variant that REF; `None` when the site has none. A
/// reading makes every row's REF as written a prefix of the longest. A declared row's REF is its
/// first written allele; an undeclared variant's first allele is tried as the REF first.
///
/// Once the longest REF is fixed, each variant's choice is free of the others', so trying every
/// written allele as the longest finds every reading without listing them: k insertions into one
/// repeat have 2^k.
fn read_site(
    rows: &[(usize, &str, &str)],
    pairs: &[(&str, &str)],
    row_variants: &[usize],
    declared: bool,
) -> Option<(Vec<bool>, Vec<bool>)> {
    // Each row's variant, and its REF when the variant's is its pair's first allele and its second.
    let sides: Vec<(usize, [&str; 2])> = rows
        .iter()
        .zip(row_variants)
        .map(|(&(_, first, second), &variant)| {
            let as_paired = trimmed(first, second).0 == pairs[variant].0;
            (variant, if as_paired { [first, second] } else { [second, first] })
        })
        .collect();
    let mut longest: Vec<&str> = sides
        .iter()
        .flat_map(|(_, references)| &references[..if declared { 1 } else { 2 }])
        .copied()
        .collect();
    longest.sort_unstable();
    longest.dedup();

    let mut first: Option<Vec<bool>> = None;
    let mut possible = vec![[false; 2]; pairs.len()];
    for longest in longest {
        let mut options = vec![[true, !declared]; pairs.len()];
        for &(variant, references) in &sides {
            for (option, reference) in options[variant].iter_mut().zip(references) {
                *option &= longest.starts_with(reference);
            }
        }
        if options.contains(&[false; 2]) {
            continue;
        }
        for (possible, option) in possible.iter_mut().zip(&options) {
            possible[0] |= option[0];
            possible[1] |= option[1];
        }
        first = first.max(Some(options.iter().map(|option| option[0]).collect()));
    }
    first.map(|first| (first, possible.iter().map(|possible| *possible != [true; 2]).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The site of records, each written (REF, ALT) and numbered by record.
    fn records<'a>(rows: &[(usize, &'a str, &'a str)]) -> Site<'a> {
        Site::new(rows, true)
    }

    /// The site of `.bim` rows, each written (allele 2, allele 1).
    fn bim<'a>(rows: &[(&'a str, &'a str)]) -> Site<'a> {
        let rows: Vec<(usize, &str, &str)> = rows
            .iter()
            .enumerate()
            .map(|(row, &(allele2, allele1))| (row, allele2, allele1))
            .collect();
        Site::new(&rows, false)
    }

    fn alleles(site: &Site<'_>) -> Vec<(String, String)> {
        site.variants()
            .iter()
            .map(|variant| (variant.reference.to_string(), variant.alternate.to_string()))
            .collect()
    }

    /// The first ten rows of PGS000041 without an inferred other allele, and what Ensembl has at their places
    /// on GRCh38: the REF and its ALTs.
    #[test]
    fn a_row_without_an_other_allele_is_turned_with_its_score_or_where_none_was_found_for_it() {
        for (id, effect, reference, alternates, allele) in [
            ("rs7765379", "C", "T", &["G"][..], SiteAllele::Alternate(0)),
            ("rs9357152", "C", "A", &["G"], SiteAllele::Alternate(0)),
            ("rs9368699", "G", "T", &["C"], SiteAllele::Alternate(0)),
            ("rs6906662", "T", "G", &["A"], SiteAllele::Alternate(0)),
            ("rs6910071", "C", "A", &["G"], SiteAllele::Alternate(0)),
            ("rs2854050", "T", "G", &["A"], SiteAllele::Alternate(0)),
            ("rs7775228", "G", "T", &["A", "C"], SiteAllele::Alternate(1)),
            ("rs13132933", "G", "T", &["C"], SiteAllele::Alternate(0)),
            ("rs2395175", "T", "G", &["A"], SiteAllele::Alternate(0)),
            ("rs11581805", "C", "A", &["G"], SiteAllele::Alternate(0)),
        ] {
            let rows: Vec<(usize, &str, &str)> = alternates.iter().map(|&alternate| (0, reference, alternate)).collect();
            let site = Site::new(&rows, true);
            let met = |looked_up| both(&site, (effect, "."), looked_up);
            for (strand, alone) in [
                (Strand::Written, RowMatch::NoVariant),
                (Strand::Other, RowMatch::Scores(allele)),
                (Strand::Unknown, RowMatch::EitherStrand),
                (Strand::Unshown, RowMatch::EitherStrand),
            ] {
                assert_eq!(met(false).on(strand), alone, "{id}");
                assert_eq!(met(true).on(strand), RowMatch::Scores(allele), "{id}");
            }
            assert_eq!((met(false).speaks_for(true), met(false).speaks_for(false)), (Some(Strand::Other), None), "{id}");
            assert_eq!(met(true).speaks_for(false), Some(Strand::Other), "{id}");
        }
        for (effect, other, looked_up, turned) in [
            ("A", "G/C", false, ("T", "C/G")),
            ("A", ".", false, ("T", ".")),
            ("A", ".", true, ("T", ".")),
            ("A", "C,G", true, ("T", "C/G")),
            ("A", "C/T", true, ("T", "C")),
            ("A", "T", true, ("T", ".")),
        ] {
            let turned = Some((turned.0.into(), turned.1.into()));
            assert_eq!(on_other_strand(effect, other, looked_up), turned, "{effect} {other} {looked_up}");
        }
        for (effect, other) in [("AC", "."), ("A", "AC"), ("A", "N")] {
            assert!([false, true].iter().all(|&looked_up| on_other_strand(effect, other, looked_up).is_none()));
        }
    }

    /// Rows of PGS000041 on the other strand whose effect allele as written is known at the place as a rare one:
    /// the Catalog's other allele is the REF there, on the strand of the genotypes. The site has the two common
    /// alleles that Ensembl gives. In a score as written, the same row is the rare allele, which nobody here has.
    #[test]
    fn an_other_allele_that_was_looked_up_stays_on_the_strand_of_the_genotypes() {
        for (id, effect, looked_up, alternate, allele) in [
            ("rs2856705", "A", "C", "T", SiteAllele::Alternate(0)),
            ("rs2395349", "T", "G", "A", SiteAllele::Alternate(0)),
            ("rs2523769", "G", "A", "C", SiteAllele::Alternate(0)),
            ("rs12299821", "G", "C", "A", SiteAllele::Reference(0)),
            ("rs1536036", "T", "A", "G", SiteAllele::Reference(0)),
        ] {
            let site = Site::new(&[(0, looked_up, alternate)], true);
            let met = both(&site, (effect, looked_up), true);
            for (strand, counted) in [
                (Strand::Written, RowMatch::NoVariant),
                (Strand::Other, RowMatch::Scores(allele)),
                (Strand::Unknown, RowMatch::Scores(allele)),
                (Strand::Unshown, RowMatch::EitherStrand),
            ] {
                assert_eq!(met.on(strand), counted, "{id}");
            }
            assert_eq!((met.speaks_for(true), met.follows()), (None, true), "{id}");
        }
    }

    /// How a row with these alleles meets a site.
    fn both(site: &Site<'_>, (effect, other): (&str, &str), looked_up: bool) -> BothWays {
        let turned = on_other_strand(effect, other, looked_up);
        let turned = turned.as_ref().map(|(effect, other)| (&**effect, &**other));
        BothWays::new((effect, other), turned, looked_up, |effect, other| site.scored(effect, other))
    }

    #[test]
    fn trimming_removes_shared_trailing_bases_but_keeps_one_of_each() {
        assert_eq!(trimmed("CA", "CAA"), ("C", "CA"));
        assert_eq!(trimmed("CAA", "CA"), ("CA", "C"));
        assert_eq!(trimmed("AT", "GT"), ("A", "G"));
        assert_eq!(trimmed("A", "G"), ("A", "G"));
        assert_eq!(trimmed("AT", "AT"), ("A", "A"));
        assert_eq!(trimmed("CA", "C"), ("CA", "C"));
        assert_eq!(trimmed("é", "aé"), ("é", "aé"));
    }

    #[test]
    fn a_row_holding_one_allele_stands_for_each_allele_score_rows_put_beside_it() {
        let beside = |known: &'static str, rows: &[(&'static str, &'static str)]| {
            unseen_alleles(known, std::iter::empty(), rows.iter().copied()).collect::<Vec<_>>()
        };
        // Whichever side the score counts, and once however many rows name it.
        assert_eq!(beside("A", &[("A", "G"), ("G", "A"), ("T", "A"), ("AT", "GT")]), ["G", "T"]);
        // Neither allele is the known one, or the other goes on from it.
        assert_eq!(beside("A", &[("C", "T"), ("A", "AT"), ("AT", "A")]), [UNSEEN]);
        // Two copies of CA rule out the deletion CA>C but not the insertion CA>CAT.
        assert_eq!(beside("CA", &[("C", "CA"), ("CA", "CAT")]), ["C"]);
        // A row naming no single other allele: its effect allele is the known one, or a candidate is.
        assert_eq!(beside("A", &[("A", "C/G")]), ["C"]);
        assert_eq!(beside("A", &[("G", "A/C")]), ["G"]);
        assert_eq!(beside("A", &[("A", ".")]), [UNSEEN]);
        assert_eq!(beside("A", &[("G", "."), ("G", "C/T")]), [UNSEEN]);
        assert_eq!(row_side("A", ".", "A", UNSEEN), Some(true));
        assert_eq!(row_side("G", ".", "A", UNSEEN), None);
        assert_eq!(beside(UNSEEN, &[("A", "G"), ("A", ".")]), [UNSEEN]);
    }

    #[test]
    fn an_open_row_does_not_stand_for_an_allele_its_record_names() {
        let rows = [("A", "G"), ("T", "A")];
        for (own, expected) in [(["G", UNSEEN], "T"), (["T", UNSEEN], "G")] {
            let mut written = vec![(0, "A", own[0])];
            assert!(add_row(&mut written, 0, ("A", UNSEEN), own.into_iter(), rows.into_iter()));
            assert_eq!(written, [(0, "A", own[0]), (0, "A", expected)]);
        }
    }

    #[test]
    fn a_joined_record_and_its_split_records_give_one_site() {
        // bcftools norm -m+ of C>CA and CA>C pads the insertion to CA>CAA.
        let joined = records(&[(0, "CA", "CAA"), (0, "CA", "C")]);
        let split = records(&[(0, "C", "CA"), (1, "CA", "C")]);
        assert_eq!(alleles(&joined), alleles(&split));
        for site in [&joined, &split] {
            assert_eq!(site.match_row("CA", "C"), RowMatch::Several);
            assert_eq!(site.match_row("CAA", "CA"), RowMatch::Several);
        }
    }

    #[test]
    fn a_ref_effect_row_names_the_site_ref_through_its_pair() {
        for site in [records(&[(0, "A", "G"), (1, "A", "T")]), bim(&[("A", "G"), ("A", "T")])] {
            assert_eq!(site.match_row("A", "G"), RowMatch::Scores(SiteAllele::Reference(0)));
            assert!(site.reads_whole_site(SiteAllele::Reference(0)));
            assert_eq!(site.match_row("G", "A"), RowMatch::Scores(SiteAllele::Alternate(0)));
            assert_eq!(site.match_row("T", "A"), RowMatch::Scores(SiteAllele::Alternate(1)));
            assert_eq!(site.match_row("G", "T"), RowMatch::NoVariant);
            // An effect-only REF row names the one REF however many variants carry it.
            assert_eq!(site.match_row("A", "."), RowMatch::Scores(SiteAllele::Reference(0)));
            assert_eq!(site.match_row("A", "G/C"), RowMatch::Scores(SiteAllele::Reference(0)));
            assert_eq!(site.match_row("G", "."), RowMatch::Scores(SiteAllele::Alternate(0)));
            assert_eq!(site.match_row("C", "."), RowMatch::NoVariant);
        }
    }

    #[test]
    fn a_bim_site_is_read_whatever_order_its_rows_write_their_alleles_in() {
        // PLINK 1 writes the minor allele first: here the shared REF A is allele 1 of both rows,
        // allele 2 of neither, and still the one allele both variants carry.
        let site = bim(&[("C", "A"), ("G", "A")]);
        assert_eq!(alleles(&site), [("A".to_string(), "C".to_string()), ("A".to_string(), "G".to_string())]);
        assert_eq!(site.first_is_reference(), [false, false]);
        assert_eq!(site.match_row("C", "A"), RowMatch::Scores(SiteAllele::Alternate(0)));
        assert_eq!(site.match_row("A", "G"), RowMatch::Scores(SiteAllele::Reference(1)));
        assert!(site.reads_whole_site(SiteAllele::Reference(1)));
    }

    #[test]
    fn an_effect_allele_on_two_sides_of_a_site_is_two_alleles() {
        // A deletion CA>C and a SNP C>T at one position: C is the deletion's ALT and the SNP's REF.
        let site = records(&[(0, "CA", "C"), (1, "C", "T")]);
        assert_eq!(site.match_row("C", "."), RowMatch::Several);
        assert_eq!(site.match_row("C", "T"), RowMatch::Scores(SiteAllele::Reference(1)));
        assert_eq!(site.match_row("C", "CA"), RowMatch::Scores(SiteAllele::Alternate(0)));
        // A `.bim` writes no REF: the same rows read as an insertion C>CA and the SNP as well, under
        // which C is the REF of both, so a row naming the REF there is left out.
        let site = bim(&[("CA", "C"), ("C", "T")]);
        assert_eq!(site.match_row("C", "T"), RowMatch::Several);
        assert_eq!(site.match_row("T", "C"), RowMatch::Scores(SiteAllele::Alternate(1)));
        assert_eq!(site.match_row("CA", "C"), RowMatch::Several);
    }

    #[test]
    fn repeated_rows_measure_one_variant() {
        let site = records(&[(0, "A", "G"), (1, "A", "G"), (2, "AT", "GT")]);
        assert_eq!(site.variants().len(), 1);
        assert_eq!(site.row_variants(), [0, 0, 0]);
        assert_eq!(site.listed_twice(), None);
        assert_eq!(site.match_row("G", "A"), RowMatch::Scores(SiteAllele::Alternate(0)));
        assert!(!site.reads_whole_site(SiteAllele::Reference(0)));
        let listed_twice = records(&[(0, "C", "CA"), (0, "C", "CA")]);
        assert_eq!(listed_twice.listed_twice(), Some(0));
        // Two `.bim` rows of a SNP measure one variant whichever allele is the REF. So do two that
        // write an insertion's alleles alike; two that differ may be an insertion and a deletion.
        let probes = bim(&[("A", "G"), ("G", "A")]);
        assert_eq!(probes.variants().len(), 1);
        assert_eq!(probes.match_row("G", "A"), RowMatch::Scores(SiteAllele::Alternate(0)));
        assert_eq!(probes.match_row("A", "G"), RowMatch::Scores(SiteAllele::Reference(0)));
        for alike in [bim(&[("C", "CA")]), bim(&[("C", "CA"), ("C", "CA")])] {
            assert_eq!(alike.match_row("CA", "C"), RowMatch::Scores(SiteAllele::Alternate(0)));
            assert_eq!(alike.match_row("C", "CA"), RowMatch::Scores(SiteAllele::Reference(0)));
        }
        for differing in [bim(&[("C", "CA"), ("CA", "C")]), bim(&[("C", "CA"), ("CA", "CAA")])] {
            assert_eq!(differing.match_row("CA", "C"), RowMatch::Several);
        }
    }

    #[test]
    fn rows_no_one_reference_holds_are_separate_measurements() {
        // A probe and its strand complement: no allele is common to both, so neither REF is the
        // site's, and each row's REF is its own.
        let site = bim(&[("A", "G"), ("C", "T")]);
        assert_eq!(site.match_row("A", "G"), RowMatch::Scores(SiteAllele::Reference(0)));
        assert!(!site.reads_whole_site(SiteAllele::Reference(0)));
        // Records whose written REFs no one reference holds are too.
        let site = records(&[(0, "A", "G"), (1, "C", "T")]);
        assert!(!site.reads_whole_site(SiteAllele::Reference(0)));
        let site = records(&[(0, "CAG", "C"), (1, "C", "T"), (2, "CA", "C")]);
        assert!(site.reads_whole_site(SiteAllele::Reference(1)));
    }

    #[test]
    fn reading_a_site_finds_what_listing_every_reading_finds() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut draw = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let pool = ["C", "CA", "CAA", "CAAA", "CT", "A", "G", "AC"];
        let mut seen = [0usize; 3];
        for _ in 0..20_000 {
            let declared = draw(2) == 0;
            let rows: Vec<(usize, &str, &str)> = (0..1 + draw(6))
                .map(|row| {
                    let first = draw(pool.len());
                    (row, pool[first], pool[(first + 1 + draw(pool.len() - 1)) % pool.len()])
                })
                .collect();
            let site = Site::new(&rows, declared);
            // Every choice of a REF per row on which one variant's rows agree and one longest
            // REF holds them all, as each row's choice of its first allele.
            let readings: Vec<Vec<bool>> = (0..if declared { 1 } else { 1usize << rows.len() })
                .map(|choice| (0..rows.len()).map(|row| choice >> row & 1 == 0).collect::<Vec<bool>>())
                .filter(|reading| {
                    let chosen: Vec<(&str, &str)> = rows
                        .iter()
                        .zip(reading)
                        .map(|(&(_, first, second), &is_first)| {
                            let (reference, alternate) = if is_first { (first, second) } else { (second, first) };
                            (reference, trimmed(reference, alternate).0)
                        })
                        .collect();
                    let longest = chosen.iter().map(|&(reference, _)| reference).max_by_key(|r| r.len()).unwrap();
                    let variants = site.row_variants();
                    (0..rows.len()).all(|row| {
                        let measured_first = variants.iter().position(|&v| v == variants[row]).unwrap();
                        longest.starts_with(chosen[row].0) && chosen[row].1 == chosen[measured_first].1
                    })
                })
                .collect();
            let expected = match readings.len() {
                0 => SiteReference::Separate,
                1 => SiteReference::Known,
                _ => SiteReference::Unread,
            };
            assert_eq!(site.reference, expected, "{rows:?}, declared {declared}");
            seen[readings.len().min(2)] += 1;
            for (variant, &settled) in site.settled.iter().enumerate() {
                let row = site.row_variants().iter().position(|&v| v == variant).unwrap();
                let agree = readings.iter().all(|reading| reading[row] == readings[0][row]);
                assert_eq!(settled, agree, "{rows:?}, declared {declared}, variant {variant}");
            }
            // The first reading takes each variant's first written allele as its REF where it can.
            let measured_first = |reading: &Vec<bool>| -> Vec<bool> {
                (0..site.variants().len())
                    .map(|variant| reading[site.row_variants().iter().position(|&v| v == variant).unwrap()])
                    .collect()
            };
            if let Some(first) = readings.iter().max_by_key(|reading| measured_first(reading)) {
                assert_eq!(site.first_is_reference(), first, "{rows:?}, declared {declared}");
            }
        }
        assert!(seen.iter().all(|&count| count > 500), "{seen:?}");
    }

    #[test]
    fn a_long_repeat_with_many_insertions_is_read_at_once() {
        // Any split into insertions and deletions has one longest REF, so there are 2^40 readings.
        let repeats: Vec<String> = (0..=40).map(|length| format!("C{}", "A".repeat(length))).collect();
        let rows: Vec<(&str, &str)> = repeats[1..].iter().map(|allele| ("C", allele.as_str())).collect();
        let site = bim(&rows);
        assert_eq!(site.reference, SiteReference::Unread);
        assert_eq!(site.match_row("CA", "C"), RowMatch::Several);
        assert_eq!(site.match_row("G", "C"), RowMatch::NoVariant);
    }
}

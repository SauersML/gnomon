//! The sex call, from counts of valid and heterozygous genotype calls.
//!
//! Two questions are answered separately, each by a rate that must be on one side
//! of a gap and be unlikely, given the number of loci, to come from the other side:
//!
//! * How many X chromosomes? The heterozygosity of the non-PAR X, relative to the
//!   sample's own autosomes. One X is never heterozygous.
//! * Is there a Y chromosome? The call rate of the non-PAR Y, relative to the
//!   sample's own autosomes. Without a Y those probes have nothing to read.
//!
//! One X with a Y is male, and two X without a Y is female. When only one question
//! has an answer, that answer decides, except that a missing Y alone is no call: some
//! men have lost it in the sampled tissue. When the two contradict each other (one X
//! and no Y, or two X and a Y) the sample is not called either: it may have an unusual
//! karyotype such as X0 or XXY, have lost its Y, be a mixture of two people, or have
//! one long homozygous X.

use clap::ValueEnum;

use crate::adapt_plink2::GenomeBuild;

/// A sample's sex as its genotypes show it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Sex {
    Male,
    Female,
    /// The genotypes cannot tell.
    Unknown,
}

impl Sex {
    /// `male`, `female` or `unknown`, as every gnomon table and option spells it.
    pub fn label(self) -> &'static str {
        match self {
            Self::Male => "male",
            Self::Female => "female",
            Self::Unknown => "unknown",
        }
    }
}

/// The counter a locus feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LocusClass {
    Autosome,
    XPar,
    XNonPar,
    YPar,
    YNonPar,
}

impl LocusClass {
    pub(super) const ALL: [LocusClass; 5] = [
        LocusClass::Autosome,
        LocusClass::XPar,
        LocusClass::XNonPar,
        LocusClass::YPar,
        LocusClass::YNonPar,
    ];

    /// The class of an X position, or `None` before PAR1 and after PAR2.
    pub(super) fn of_x(build: GenomeBuild, position: u64) -> Option<Self> {
        let edges = match build {
            GenomeBuild::Grch37 => [60_001, 2_699_521, 154_931_044, 155_260_561],
            GenomeBuild::Grch38 => [10_001, 2_781_480, 155_701_383, 156_030_896],
        };
        Self::between(edges, position, Self::XPar, Self::XNonPar)
    }

    /// The class of a Y position, or `None` before PAR1 and after PAR2.
    pub(super) fn of_y(build: GenomeBuild, position: u64) -> Option<Self> {
        let edges = match build {
            GenomeBuild::Grch37 => [10_001, 2_649_521, 59_034_050, 59_363_567],
            GenomeBuild::Grch38 => [10_001, 2_781_480, 56_887_903, 57_217_416],
        };
        Self::between(edges, position, Self::YPar, Self::YNonPar)
    }

    /// `edges` are the first positions of PAR1, the non-PAR body, PAR2, and the
    /// telomere past it.
    fn between(edges: [u64; 4], position: u64, par: Self, non_par: Self) -> Option<Self> {
        match edges.partition_point(|&edge| edge <= position) {
            1 | 3 => Some(par),
            2 => Some(non_par),
            _ => None,
        }
    }
}

/// One sample's calls, by the class of the locus.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EvidenceCounts {
    pub(super) auto_valid: u64,
    pub(super) auto_het: u64,
    pub(super) x_par_valid: u64,
    pub(super) x_par_het: u64,
    pub(super) x_non_par_valid: u64,
    pub(super) x_non_par_het: u64,
    pub(super) y_par_valid: u64,
    pub(super) y_non_par_valid: u64,
}

impl EvidenceCounts {
    /// Adds `valid` calls at loci of `class`, `het` of them heterozygous.
    pub(super) fn add(&mut self, class: LocusClass, valid: u64, het: u64) {
        let (valid_count, het_count) = match class {
            LocusClass::Autosome => (&mut self.auto_valid, Some(&mut self.auto_het)),
            LocusClass::XPar => (&mut self.x_par_valid, Some(&mut self.x_par_het)),
            LocusClass::XNonPar => (&mut self.x_non_par_valid, Some(&mut self.x_non_par_het)),
            // A heterozygous Y call says nothing about sex, so it is not kept.
            LocusClass::YPar => (&mut self.y_par_valid, None),
            LocusClass::YNonPar => (&mut self.y_non_par_valid, None),
        };
        *valid_count += valid;
        if let Some(count) = het_count {
            *count += het;
        }
    }

    pub(super) fn add_counts(&mut self, other: &Self) {
        self.add(LocusClass::Autosome, other.auto_valid, other.auto_het);
        self.add(LocusClass::XPar, other.x_par_valid, other.x_par_het);
        self.add(
            LocusClass::XNonPar,
            other.x_non_par_valid,
            other.x_non_par_het,
        );
        self.add(LocusClass::YPar, other.y_par_valid, 0);
        self.add(LocusClass::YNonPar, other.y_non_par_valid, 0);
    }
}

/// The loci every sample was genotyped at.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Panel {
    pub(super) autosomes: u64,
    pub(super) y_non_par: u64,
    /// Distinct [`X_WINDOW`]s that hold non-PAR X loci.
    pub(super) x_windows: u64,
}

/// Neighbouring X variants are inherited together, so a woman is often heterozygous
/// at all of them at once, or at none. A window of this many base pairs counts as one
/// heterozygous call at most. With 200 neighbouring X loci of an array and no Y, windows
/// of 50 kb called 67 of 1,735 women male, and these none.
pub(super) const X_WINDOW: u64 = 250_000;

/// X heterozygosity relative to the autosomes: below the first with one X, above
/// the second with two. On the 1000 Genomes Omni 2.5 and Affymetrix 6.0 arrays,
/// 99.7% of men are below 0.09 and 99% of women above 0.5.
const X_HET_RATIO_GAP: (f64, f64) = (0.2, 0.35);

/// Y call rate relative to the autosomes: below the first without a Y, above the
/// second with one. Women reach 0.28 on the Omni array and 0.01 on the Affymetrix one,
/// and 99% of men are above 0.68 on both. A gap set on the second array alone can end
/// below the first one's women.
const Y_DENSITY_GAP: (f64, f64) = (0.3, 0.6);

/// How unlikely, as a natural log, the other answer has to make an observed rate:
/// one in a thousand.
const LOG_ODDS_NEEDED: f64 = 6.907_755_278_982_137;

/// Fewer heterozygous autosomal calls than this do not measure heterozygosity.
const MIN_AUTOSOMAL_HETS: u64 = 10;

/// Samples of one kind needed before they can show that the panel's Y calls do not
/// follow the Y chromosome.
const MIN_CONTRADICTIONS: usize = 10;

/// One sample's evidence and call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SexCall {
    pub sex: Sex,
    /// 1 or 2, or `None` when the X calls do not tell.
    pub x_copies: Option<u8>,
    /// Whether a Y chromosome was read, or `None` when the Y calls do not tell.
    pub has_y: Option<bool>,
    /// Non-PAR Y call rate over the autosomal call rate.
    pub y_density: Option<f64>,
    /// Non-PAR X heterozygosity over autosomal heterozygosity.
    pub x_autosome_het_ratio: Option<f64>,
}

fn rate(count: u64, total: u64) -> Option<f64> {
    (total > 0).then(|| count as f64 / total as f64)
}

/// Whether observing `observed` in `trials` independent trials is unlikely when the
/// true rate is `other` or beyond: the Chernoff bound on the binomial tail, which
/// holds for any number of trials.
fn excludes(observed: f64, trials: f64, other: f64) -> bool {
    let term = |p: f64, q: f64| if p > 0.0 { p * (p / q).ln() } else { 0.0 };
    let divergence = term(observed, other) + term(1.0 - observed, 1.0 - other);
    trials * divergence >= LOG_ODDS_NEEDED
}

/// Which side of `gap` the rate is on, with `scale` turning the gap's relative
/// rates into absolute ones: `Some(false)` below it, `Some(true)` above it, and
/// `None` inside it or when there are too few trials to exclude the far side.
/// `trials` is how many independent trials a true rate would have had.
fn side_of_gap(
    observed: f64,
    trials: impl Fn(f64) -> f64,
    gap: (f64, f64),
    scale: f64,
) -> Option<bool> {
    let (low, high) = (gap.0 * scale, (gap.1 * scale).min(1.0 - 1e-9));
    if observed < low && excludes(observed, trials(high), high) {
        Some(false)
    } else if observed > high && excludes(observed, trials(low), low) {
        Some(true)
    } else {
        None
    }
}

fn combine(x_copies: Option<u8>, has_y: Option<bool>) -> Sex {
    match (x_copies, has_y) {
        (Some(1) | None, Some(true)) | (Some(1), None) => Sex::Male,
        (Some(2), Some(false) | None) => Sex::Female,
        _ => Sex::Unknown,
    }
}

fn call_alone(panel: &Panel, counts: &EvidenceCounts, y_informs: bool) -> SexCall {
    let auto_call_rate = rate(counts.auto_valid, panel.autosomes).filter(|&rate| rate > 0.0);
    let auto_het_rate = rate(counts.auto_het, counts.auto_valid).filter(|&rate| rate > 0.0);
    let x_het_rate = rate(counts.x_non_par_het, counts.x_non_par_valid);
    let y_call_rate = rate(counts.y_non_par_valid, panel.y_non_par);

    let x_copies = match (x_het_rate, auto_het_rate) {
        (Some(observed), Some(scale)) if counts.auto_het >= MIN_AUTOSOMAL_HETS => {
            // A rate that gives more heterozygous calls than there are windows, whether
            // it was seen or would have been, gives one per window. Rare variants stay
            // below that, so each counts.
            let trials = |rate: f64| {
                (counts.x_non_par_valid as f64).min(panel.x_windows as f64 / rate.max(observed))
            };
            side_of_gap(observed, trials, X_HET_RATIO_GAP, scale).map(|two| 1 + u8::from(two))
        }
        _ => None,
    };
    let has_y = match (y_call_rate, auto_call_rate) {
        (Some(observed), Some(scale)) if y_informs => {
            side_of_gap(observed, |_| panel.y_non_par as f64, Y_DENSITY_GAP, scale)
        }
        _ => None,
    };
    SexCall {
        sex: combine(x_copies, has_y),
        x_copies,
        has_y,
        y_density: y_call_rate.zip(auto_call_rate).map(|(y, auto)| y / auto),
        x_autosome_het_ratio: x_het_rate.zip(auto_het_rate).map(|(x, auto)| x / auto),
    }
}

/// Calls every sample of a panel.
///
/// The Y calls of some files do not follow the Y chromosome: sites that failed were
/// removed, no-calls were filled in as reference, or the Y was blanked for everyone.
/// That shows in the panel, not in a sample, so the Y is left out for all of them
/// when no sample misses a Y locus, or when most samples with one X lack a Y or most
/// with two have one.
pub(super) fn call_panel(panel: &Panel, evidence: &[EvidenceCounts]) -> Vec<SexCall> {
    let call = |y_informs| -> Vec<SexCall> {
        evidence
            .iter()
            .map(|counts| call_alone(panel, counts, y_informs))
            .collect()
    };
    if evidence
        .iter()
        .all(|counts| counts.y_non_par_valid == panel.y_non_par)
    {
        return call(false);
    }
    let calls = call(true);
    let mostly_contradicted = |x_copies: u8, contradiction: bool| {
        let y_of_kind: Vec<bool> = calls
            .iter()
            .filter(|call| call.x_copies == Some(x_copies))
            .filter_map(|call| call.has_y)
            .collect();
        let contradicted = y_of_kind
            .iter()
            .filter(|&&has_y| has_y == contradiction)
            .count();
        contradicted >= MIN_CONTRADICTIONS && 2 * contradicted > y_of_kind.len()
    };
    if mostly_contradicted(1, false) || mostly_contradicted(2, true) {
        return call(false);
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An array of 2,000 autosomal, 1,000 X and 100 Y loci.
    const ARRAY: Panel = Panel {
        autosomes: 2_000,
        y_non_par: 100,
        x_windows: 800,
    };

    /// A sample with 30% autosomal heterozygosity.
    fn sample(x_valid: u64, x_het: u64, y_valid: u64) -> EvidenceCounts {
        EvidenceCounts {
            auto_valid: 2_000,
            auto_het: 600,
            x_non_par_valid: x_valid,
            x_non_par_het: x_het,
            y_non_par_valid: y_valid,
            ..Default::default()
        }
    }

    const XY: (u64, u64) = (3, 98);
    const XX: (u64, u64) = (280, 4);

    fn array_sample((x_het, y_valid): (u64, u64)) -> EvidenceCounts {
        sample(1_000, x_het, y_valid)
    }

    fn sexes(panel: &Panel, evidence: &[EvidenceCounts]) -> Vec<Sex> {
        call_panel(panel, evidence)
            .iter()
            .map(|call| call.sex)
            .collect()
    }

    #[test]
    fn an_array_with_x_and_y_calls_both_sexes() {
        let calls = call_panel(&ARRAY, &[array_sample(XY), array_sample(XX)]);
        assert_eq!((calls[0].x_copies, calls[0].has_y), (Some(1), Some(true)));
        assert_eq!((calls[1].x_copies, calls[1].has_y), (Some(2), Some(false)));
        assert_eq!((calls[0].sex, calls[1].sex), (Sex::Male, Sex::Female));
    }

    #[test]
    fn a_handful_of_loci_is_not_a_call() {
        let few = Panel {
            autosomes: 2_000,
            y_non_par: 1,
            x_windows: 1,
        };
        for (x_het, y_valid) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let evidence = [sample(1, x_het, y_valid), sample(1, 0, 0), sample(1, 0, 1)];
            assert_eq!(
                sexes(&few, &evidence),
                [Sex::Unknown; 3],
                "{x_het} {y_valid}"
            );
        }
        let nothing = Panel {
            autosomes: 2_000,
            ..Default::default()
        };
        assert_eq!(sexes(&nothing, &[sample(0, 0, 0)]), [Sex::Unknown]);
        assert_eq!(
            sexes(&ARRAY, &[EvidenceCounts::default(), array_sample(XY)])[0],
            Sex::Unknown
        );
    }

    #[test]
    fn an_array_without_y_is_called_on_x() {
        let no_y = Panel {
            y_non_par: 0,
            ..ARRAY
        };
        let evidence = [sample(1_000, 3, 0), sample(1_000, 280, 0)];
        let calls = call_panel(&no_y, &evidence);
        assert!(
            calls
                .iter()
                .all(|call| call.has_y.is_none() && call.y_density.is_none())
        );
        assert_eq!((calls[0].sex, calls[1].sex), (Sex::Male, Sex::Female));
    }

    #[test]
    fn a_panel_without_x_shows_only_men() {
        let no_x = Panel {
            x_windows: 0,
            ..ARRAY
        };
        assert_eq!(
            sexes(&no_x, &[sample(0, 0, 98), sample(0, 0, 4)]),
            [Sex::Male, Sex::Unknown]
        );
    }

    /// Five of 1,715 men on the Affymetrix array have no Y. With too few X loci to tell,
    /// they were called female.
    #[test]
    fn a_missing_y_alone_is_not_a_woman() {
        let few_x = Panel {
            x_windows: 5,
            ..ARRAY
        };
        let evidence = [sample(5, 0, 4), sample(5, 2, 4), sample(5, 0, 98)];
        let calls = call_panel(&few_x, &evidence);
        assert!(calls.iter().all(|call| call.x_copies.is_none()));
        assert_eq!((calls[0].has_y, calls[2].has_y), (Some(false), Some(true)));
        assert_eq!(
            sexes(&few_x, &evidence),
            [Sex::Unknown, Sex::Unknown, Sex::Male]
        );
    }

    /// X0 and XXY, a mixture of two people, and an X between the two rates.
    #[test]
    fn karyotypes_that_contradict_themselves_are_unknown() {
        let evidence = [
            array_sample((3, 4)),
            array_sample((280, 98)),
            array_sample((80, 98)),
            array_sample((80, 45)),
        ];
        let calls = call_panel(&ARRAY, &evidence);
        assert_eq!((calls[0].x_copies, calls[0].has_y), (Some(1), Some(false)));
        assert_eq!((calls[1].x_copies, calls[1].has_y), (Some(2), Some(true)));
        assert_eq!((calls[2].x_copies, calls[2].has_y), (None, Some(true)));
        assert_eq!((calls[3].x_copies, calls[3].has_y), (None, None));
        let sexes: Vec<Sex> = calls.iter().map(|call| call.sex).collect();
        assert_eq!(sexes, [Sex::Unknown, Sex::Unknown, Sex::Male, Sex::Unknown]);
    }

    /// A panel whose Y no-calls were filled in reads a Y in everyone, and one more
    /// or one fewer missing call does not change that.
    #[test]
    fn filled_in_y_calls_do_not_make_women_men() {
        for missing in [0, 1] {
            let mut evidence = vec![array_sample((280, 100)); 20];
            evidence.extend(vec![array_sample((3, 100)); 20]);
            evidence[5].y_non_par_valid -= missing;
            let calls = sexes(&ARRAY, &evidence);
            assert_eq!(calls[..20], [Sex::Female; 20], "{missing} missing");
            assert_eq!(calls[20..], [Sex::Male; 20], "{missing} missing");
        }
    }

    #[test]
    fn a_blanked_y_does_not_make_men_women() {
        let mut evidence = vec![array_sample((3, 0)); 20];
        evidence.extend(vec![array_sample((280, 0)); 20]);
        let calls = sexes(&ARRAY, &evidence);
        assert_eq!(calls[..20], [Sex::Male; 20]);
        assert_eq!(calls[20..], [Sex::Female; 20]);
        assert_eq!(
            sexes(&ARRAY, &evidence[..1]),
            [Sex::Unknown],
            "one sample cannot show it"
        );
    }

    /// A few X0 or XXY samples in a good panel do not switch its Y off.
    #[test]
    fn unusual_karyotypes_do_not_discredit_a_panel() {
        let mut evidence = vec![array_sample((3, 4)); 12];
        evidence.extend(vec![array_sample(XY); 30]);
        let calls = sexes(&ARRAY, &evidence);
        assert_eq!(calls[..12], [Sex::Unknown; 12]);
        assert_eq!(calls[12..], [Sex::Male; 30]);
    }

    /// Five hundred homozygous loci in one linkage block are one missing heterozygote,
    /// and any number of heterozygous ones there are one.
    #[test]
    fn one_linkage_block_is_one_observation() {
        let block = Panel {
            autosomes: 2_000,
            y_non_par: 0,
            x_windows: 1,
        };
        for (loci, het) in [(500, 0), (20, 8), (500, 200), (500, 500)] {
            assert_eq!(
                sexes(&block, &[sample(loci, het, 0)]),
                [Sex::Unknown],
                "{het} of {loci}"
            );
        }
        let spread = Panel {
            x_windows: 400,
            ..block
        };
        assert_eq!(
            sexes(&spread, &[sample(500, 0, 0), sample(500, 200, 0)]),
            [Sex::Male, Sex::Female]
        );
    }

    /// In a sequenced cohort most variants are rare, so each person is heterozygous at
    /// few of them, and a window holds hundreds of loci.
    #[test]
    fn rare_variants_without_y_are_called_on_x() {
        let exomes = Panel { autosomes: 20_000, y_non_par: 0, x_windows: 3_000 };
        let person = |x_het| EvidenceCounts {
            auto_valid: 20_000,
            auto_het: 16,
            x_non_par_valid: 650_000,
            x_non_par_het: x_het,
            ..Default::default()
        };
        assert_eq!(sexes(&exomes, &[person(10), person(390)]), [Sex::Male, Sex::Female]);
    }

    #[test]
    fn a_sample_without_autosomal_heterozygotes_has_no_x_ratio() {
        let inbred = EvidenceCounts {
            auto_het: 0,
            ..array_sample((0, 98))
        };
        let calls = call_panel(&ARRAY, &[inbred, array_sample(XX)]);
        assert_eq!(
            (calls[0].x_copies, calls[0].x_autosome_het_ratio),
            (None, None)
        );
        assert_eq!(calls[0].sex, Sex::Male, "the Y still tells");
    }

    #[test]
    fn the_pseudoautosomal_edges_are_inclusive() {
        use LocusClass::{XNonPar, XPar, YNonPar, YPar};
        let x = |build, position| LocusClass::of_x(build, position);
        let y = |build, position| LocusClass::of_y(build, position);
        for (build, par1, body, par2, end) in [
            (
                GenomeBuild::Grch37,
                60_001,
                2_699_521,
                154_931_044,
                155_260_560,
            ),
            (
                GenomeBuild::Grch38,
                10_001,
                2_781_480,
                155_701_383,
                156_030_895,
            ),
        ] {
            assert_eq!([x(build, par1 - 1), x(build, par1)], [None, Some(XPar)]);
            assert_eq!(
                [x(build, body - 1), x(build, body)],
                [Some(XPar), Some(XNonPar)]
            );
            assert_eq!(
                [x(build, par2 - 1), x(build, par2)],
                [Some(XNonPar), Some(XPar)]
            );
            assert_eq!([x(build, end), x(build, end + 1)], [Some(XPar), None]);
        }
        for (build, body, par2, end) in [
            (GenomeBuild::Grch37, 2_649_521, 59_034_050, 59_363_566),
            (GenomeBuild::Grch38, 2_781_480, 56_887_903, 57_217_415),
        ] {
            assert_eq!([y(build, 10_000), y(build, 10_001)], [None, Some(YPar)]);
            assert_eq!(
                [y(build, body - 1), y(build, body)],
                [Some(YPar), Some(YNonPar)]
            );
            assert_eq!(
                [y(build, par2 - 1), y(build, par2)],
                [Some(YNonPar), Some(YPar)]
            );
            assert_eq!([y(build, end), y(build, end + 1)], [Some(YPar), None]);
        }
    }
}

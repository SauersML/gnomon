//! The rows sex inference counts, of genotypes in any format.
//!
//! A first pass over the files finds where every row lies. The second reads the calls of the X
//! and Y rows and of an even sample of the autosomal ones, and counts them batch by batch.

use super::sex::SexInferenceError;
use super::sex_call::{EvidenceCounts, LocusClass, Panel, X_WINDOW};
use super::sex_counts::EvidenceCounter;
use crate::adapt_plink2::GenomeBuild;
use crate::calls::{CallSource, Calls, Chrom, Locus, Positions};
use std::collections::{HashMap, HashSet};

/// Autosomal rows sampled as the baseline: as many as the X has, between these two.
/// Panels with more X rows have rarer variants, and need more rows to hold enough
/// heterozygous calls.
const AUTOSOME_SAMPLE: (usize, usize) = (2_000, 20_000);
/// Bytes of calls held at a time.
const BATCH_LEN: usize = 64 << 20;

/// How sex inference reads the rows of a chromosome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Region {
    Autosome,
    X,
    Y,
    /// The X pseudoautosomal regions under a code of their own: PLINK's `25` or
    /// `XY`, or plink2's `PAR1` and `PAR2` contigs. Positions are X coordinates.
    XPar,
}

impl Region {
    pub(super) fn of(chrom: &Chrom) -> Option<Self> {
        match chrom {
            Chrom::Number(1..=22) => Some(Self::Autosome),
            Chrom::Number(23) => Some(Self::X),
            Chrom::Number(24) => Some(Self::Y),
            Chrom::Number(25) => Some(Self::XPar),
            Chrom::Number(_) | Chrom::Named(_) => None,
        }
    }

    /// The counter a row at `position` feeds, or `None` for an X or Y row outside both the PAR
    /// and the non-PAR. Where the build is not known, that is one the row feeds in both.
    fn class(self, build: Option<GenomeBuild>, position: u32) -> Option<LocusClass> {
        let Some(build) = build else {
            return self.class(Some(GenomeBuild::Grch37), position).filter(|_| !self.differs(position));
        };
        let position = u64::from(position);
        match self {
            Self::Autosome => Some(LocusClass::Autosome),
            Self::X => LocusClass::of_x(build, position),
            Self::Y => LocusClass::of_y(build, position),
            // Outside the build's PAR the label and the position disagree, and counting the row
            // as non-PAR X would read a male's diploid calls as heterozygous X evidence.
            Self::XPar => LocusClass::of_x(build, position).filter(|&class| class == LocusClass::XPar),
        }
    }

    /// Whether a row at `position` feeds one counter in GRCh37 and another, or none, in GRCh38.
    fn differs(self, position: u32) -> bool {
        self.class(Some(GenomeBuild::Grch37), position) != self.class(Some(GenomeBuild::Grch38), position)
    }
}

/// The rows to count.
pub(super) struct Selection {
    build: Option<GenomeBuild>,
    wanted: Positions,
    /// The sampled autosomal rows, each by its chromosome, its position and how many rows come
    /// ahead of it there.
    autosomes: HashSet<(Chrom, u32, u32)>,
    rows: usize,
    left_out: usize,
    panel: Panel,
}

impl Selection {
    /// Selects of the rows at `loci`, which are in the order of the files.
    pub(super) fn from_loci(loci: &[Locus], build: Option<GenomeBuild>) -> Result<Self, SexInferenceError> {
        let mut wanted = Vec::new();
        let mut panel = Panel::default();
        let mut x_windows = HashSet::new();
        let mut x_non_par = 0;
        let x = Chrom::Number(23);
        // The rows of a batch do not tell which of them were on 25, so where one is left out, so are
        // the others.
        let par = loci.iter().filter(|run| Region::of(&run.0) == Some(Region::XPar)).flat_map(|run| &run.1);
        let odd: HashSet<u32> = par.copied().filter(|&position| Region::XPar.class(build, position).is_none()).collect();
        for (chrom, positions) in loci {
            let Some(region) = Region::of(chrom).filter(|&region| region != Region::Autosome) else {
                continue;
            };
            let chrom = if region == Region::XPar { &x } else { chrom };
            for &position in positions.iter().filter(|&position| region != Region::X || !odd.contains(position)) {
                let Some(class) = region.class(build, position) else {
                    continue;
                };
                wanted.push((chrom.clone(), position));
                match class {
                    LocusClass::XNonPar => {
                        x_non_par += 1;
                        x_windows.insert(u64::from(position) / X_WINDOW);
                    }
                    LocusClass::YNonPar => panel.y_non_par += 1,
                    LocusClass::Autosome | LocusClass::XPar | LocusClass::YPar => {}
                }
            }
        }
        panel.x_windows = x_windows.len() as u64;
        let differ = |(chrom, positions): &Locus| {
            Region::of(chrom).map_or(0, |region| positions.iter().filter(|&&position| region.differs(position)).count())
        };
        let left_out: usize = if build.is_none() { loci.iter().map(differ).sum() } else { 0 };

        let autosomal: Vec<&Locus> = loci.iter().filter(|run| Region::of(&run.0) == Some(Region::Autosome)).collect();
        let total: usize = autosomal.iter().map(|run| run.1.len()).sum();
        if total == 0 {
            return Err(SexInferenceError::NoAutosomes);
        }
        let sampled = x_non_par.clamp(AUTOSOME_SAMPLE.0, AUTOSOME_SAMPLE.1).min(total);
        panel.autosomes = sampled as u64;
        let picks: Vec<usize> = (0..sampled).map(|pick| pick * total / sampled).collect();
        let mut sample = Vec::with_capacity(sampled);
        let (mut before, mut rest) = (0, &picks[..]);
        for (chrom, positions) in &autosomal {
            let (here, after) = rest.split_at(rest.partition_point(|&row| row < before + positions.len()));
            sample.extend(here.iter().map(|&row| (chrom.clone(), positions[row - before])));
            before += positions.len();
            rest = after;
        }
        let rows = wanted.len() + sampled;
        let autosomes = number_rows(&autosomal, &picks, &sample.iter().cloned().collect());
        Ok(Self {
            build,
            wanted: wanted.into_iter().chain(sample).collect(),
            autosomes,
            rows,
            left_out,
            panel,
        })
    }

    /// How many rows are counted.
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// How many X and Y rows are left out because the build is not known, and they count otherwise in
    /// the one than in the other.
    pub(super) fn left_out(&self) -> usize {
        self.left_out
    }

    pub(super) fn panel(&self) -> &Panel {
        &self.panel
    }

    /// Counts the calls of these rows of `source`. `progress` receives how many are counted.
    pub(super) fn count(
        &self,
        source: &mut dyn CallSource,
        mut progress: impl FnMut(usize),
    ) -> Result<Vec<EvidenceCounts>, SexInferenceError> {
        let mut counter = EvidenceCounter::new(source.samples().len());
        let mut counted = 0;
        source.for_each_batch(Some(&self.wanted), BATCH_LEN, &mut |batch| {
            let (Calls::Hard { bytes, stride }, Some(region)) = (&batch.calls, Region::of(&batch.chrom)) else {
                return Ok(());
            };
            let mut rows: [Vec<&[u8]>; LocusClass::ALL.len()] = Default::default();
            // A batch holds every row of its positions, in the order of the files, so this counts as
            // `number_rows` did over all rows.
            let mut ahead = 0;
            for (row, calls) in bytes.chunks_exact(*stride).enumerate() {
                let position = batch.pos[row];
                if row == 0 || batch.pos[row - 1] != position {
                    ahead = 0;
                }
                // A record without an ALT is no variant, and has no locus.
                if batch.declared[row] && batch.alleles.get(row).1 == "." {
                    continue;
                }
                let class = region.class(self.build, position).filter(|_| {
                    region != Region::Autosome || self.autosomes.contains(&(batch.chrom.clone(), position, ahead))
                });
                ahead += 1;
                if let Some(class) = class {
                    rows[class as usize].push(calls);
                    counted += 1;
                }
            }
            for (class, rows) in LocusClass::ALL.into_iter().zip(&rows) {
                counter.add_rows(class, rows);
            }
            progress(counted);
            Ok(())
        })?;
        if counted != self.rows {
            return Err(SexInferenceError::Changed {
                expected: self.rows,
                observed: counted,
            });
        }
        Ok(counter.finish())
    }
}

/// The rows of `runs` numbered `picks`, all at `wanted` positions, each by how many rows come ahead
/// of it at its position.
fn number_rows(runs: &[&Locus], picks: &[usize], wanted: &Positions) -> HashSet<(Chrom, u32, u32)> {
    let mut met: HashMap<(&Chrom, u32), u32> = HashMap::new();
    let mut numbered = HashSet::new();
    let mut before = 0;
    for (chrom, positions) in runs {
        let wanted = wanted.on(chrom);
        let rows: Vec<usize> = if positions.is_sorted() {
            let at = |&position: &u32| {
                let start = positions.partition_point(|&other| other < position);
                start..start + positions[start..].partition_point(|&other| other == position)
            };
            wanted.iter().flat_map(at).collect()
        } else {
            (0..positions.len()).filter(|&row| wanted.binary_search(&positions[row]).is_ok()).collect()
        };
        for row in rows {
            let ahead = met.entry((chrom, positions[row])).or_default();
            if picks.binary_search(&(before + row)).is_ok() {
                numbered.insert((chrom.clone(), positions[row], *ahead));
            }
            *ahead += 1;
        }
        before += positions.len();
    }
    numbered
}

//! What genotypes say at the variants of a model that they do not list.
//!
//! A file that lists only variant sites leaves out the variants at which nobody in it differs
//! from the reference genome. Those are calls too, of the reference allele in everyone, and
//! without them everyone lands in the wrong place.

use super::matching::{Match, Strand};
use super::model_calls::Overlap;
use super::projection_model::ProjectionModel;

/// Counts variants at which everyone is homozygous for the same allele. Genotypes
/// that leave out sites where nobody differs from the reference have next to none
/// for the reference allele, whatever the model's frequencies lead one to expect.
#[derive(Default)]
pub(crate) struct Census {
    /// Whether the first allele of every record is the reference, as in a VCF. In a
    /// `.bim` the order may follow the calls, so the model's order is used instead.
    pub first_is_reference: bool,
    pub variants: usize,
    swapped: usize,
    /// For the first and the second allele.
    alleles: [Homozygous; 2],
}

#[derive(Clone, Copy, Default)]
struct Homozygous {
    observed: usize,
    expected: f64,
    /// Variance of the standardized calls expected at those variants.
    signal: f64,
}

impl Census {
    /// Takes in a variant at which so many people have no, one and two copies of the allele
    /// that the genotypes count.
    pub fn add(&mut self, model: &ProjectionModel, found: &Match, [none, one, two]: [usize; 3]) {
        self.variants += 1;
        self.swapped += usize::from(found.swapped);
        let called = none + one + two;
        let second = model.variant(found.row).mean / 2.0;
        let second = if found.swapped { 1.0 - second } else { second };
        let sides = [(none, 1.0 - second), (two, second)];
        for (side, (homozygous, frequency)) in sides.into_iter().enumerate() {
            let turned = !self.first_is_reference && found.swapped;
            let allele = &mut self.alleles[if turned { 1 - side } else { side }];
            let chance = frequency.powi(2 * called as i32);
            if called == 0 || frequency <= 0.0 {
                continue;
            }
            allele.observed += usize::from(homozygous == called);
            allele.expected += chance;
            allele.signal += chance * 2.0 * (1.0 - frequency) / frequency;
        }
    }

    /// The allele, 0 or 1, for which the genotypes leave out the variants at which
    /// everyone is homozygous, if that costs a hundredth of the signal or more. All of
    /// those are then among the `absent` model variants, so there must be enough.
    fn unlisted_allele(&self, absent: usize) -> Option<usize> {
        let candidates = if self.first_is_reference { 1 } else { 2 };
        self.alleles[..candidates].iter().position(|allele| {
            allele.expected >= 50.0
                && allele.observed as f64 * 100.0 <= allele.expected
                && absent as f64 * 2.0 >= allele.expected
                && allele.signal * 100.0 >= self.variants as f64
        })
    }
}

impl Overlap<'_> {
    /// Reports the match, and decides what the model variants missing from the
    /// genotypes say. Returns the dosage everyone has at those that say something.
    pub fn settle(self, absent_is_reference: bool) -> Result<Vec<(usize, f64)>, String> {
        let Self { matcher, census } = self;
        let total = matcher.visited.len();
        if census.variants == 0 {
            return Err(format!(
                "none of the model's {total} variants is in the genotypes; check that both are on the same genome build"
            ));
        }
        eprintln!(
            "Model-key overlap: {} of {total} variants, {} with the alleles listed the other way round",
            census.variants, census.swapped
        );
        let conventions = matcher.evidence.conventions();
        match conventions.strand {
            Strand::Same => {}
            Strand::Other => eprintln!(
                "The genotypes read the other strand than the model, and are read accordingly"
            ),
            Strand::Mixed => eprintln!(
                "The genotypes read some SNPs on the other strand than the model, so A/T and C/G SNPs, which do not show their strand, are left out"
            ),
        }
        if matcher.evidence.covered > 0 && conventions.always_swapped.is_none() {
            return Err("the genotypes give reference calls in blocks, and the model lists the reference allele first at some variants and second at others, so those calls cannot be read; call genotypes at the model's positions, which `gnomon model-keys` lists".to_string());
        }
        let absent: Vec<usize> = (0..total).filter(|&row| !matcher.visited[row]).collect();
        if absent.is_empty() {
            return Ok(Vec::new());
        }
        let unlisted = census.unlisted_allele(absent.len());
        if !absent_is_reference {
            return match unlisted {
                None => Ok(Vec::new()),
                Some(_) => Err("the genotypes leave out the variants at which nobody differs from the reference genome, as files that list only variant sites do. Those are the variants at which these people carry the common allele, so projecting the rest would misplace everyone. If every other model variant was genotyped and found to be reference, run `gnomon project --absent-is-reference`; otherwise call genotypes at the model's positions, which `gnomon model-keys` lists".to_string()),
            };
        }
        // The dosage of the model's second allele in someone with two references. One
        // listed variant that contradicts it speaks for others among the absent ones.
        let dosage = if census.first_is_reference {
            conventions.always_swapped.map(|swapped| if swapped { 2.0 } else { 0.0 })
        } else {
            unlisted
                .filter(|&allele| census.alleles[allele].observed == 0)
                .map(|allele| 2.0 * allele as f64)
        }
        .ok_or("--absent-is-reference: the genotypes do not show that the model lists the reference allele on the same side at every variant, so the absent ones cannot be read; call genotypes at the model's positions, which `gnomon model-keys` lists")?;
        eprintln!(
            "Taken as reference in everyone: {} variants the genotypes do not list",
            absent.len()
        );
        Ok(absent.into_iter().map(|row| (row, dosage)).collect())
    }
}

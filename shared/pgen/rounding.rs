//! What a reader of hard calls makes of stored dosages, and what that costs.
//!
//! The record's own hard call stands wherever it has one. Where it is missing, a dosage becomes the whole
//! count of copies within a tenth of it, and else the call stays missing. So a file of imputed dosages
//! reaches such a reader as another analysis than the one it looks like, and stderr says so.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// A dosage of one copy, as a `.pgen` stores it.
pub(super) const COPY: u16 = 1 << 14;
/// A dosage that is missing.
pub(super) const NONE: u16 = u16::MAX;
/// How far a dosage may lie from a whole count and still be read as it: a tenth of a copy.
const TOLERANCE: u16 = COPY / 10;
/// Variants to have read before anything is said, unless the file has fewer. Whether a record has dosages
/// is its own affair, so a few hundred of them tell an imputed file from one of an array.
const ENOUGH: usize = 256;

/// The whole count of copies that `dosage` is read as, or `None` when none is near enough.
pub(super) fn whole_copies(dosage: u16) -> Option<u64> {
    let copies = (u32::from(dosage) + u32::from(COPY / 2)) / u32::from(COPY);
    let distance = u32::from(dosage).abs_diff(copies * u32::from(COPY));
    (copies <= 2 && distance <= u32::from(TOLERANCE)).then_some(u64::from(copies))
}

/// What reading the hard calls has cost: of one record, or of every variant of a file read so far, each
/// counted once however often it is read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Losses {
    variants: usize,
    /// Those that store dosages.
    dosed: usize,
    /// Dosages that are not missing.
    dosages: usize,
    /// Those that are no whole count of copies, which a hard call cannot say.
    fractional: usize,
    /// Of the fractional ones, those not looked at, since the record has a hard call beside them.
    overruled: usize,
    /// Of the fractional ones, those that became the whole count next to them.
    rounded: usize,
    /// Those that no whole count is near enough to, and that have no hard call beside them.
    dropped: usize,
}

impl Losses {
    /// Those of one variant, `dosed` when it stores dosages, before any of them is counted.
    pub(super) fn of_variant(dosed: bool) -> Self {
        Self {
            variants: 1,
            dosed: usize::from(dosed),
            ..Self::default()
        }
    }

    /// Counts one stored `dosage`, `called` when a hard call stands beside it.
    pub(super) fn count(&mut self, dosage: u16, called: bool) {
        if dosage == NONE {
            return;
        }
        let fractional = usize::from(dosage % COPY != 0);
        self.dosages += 1;
        self.fractional += fractional;
        if called {
            self.overruled += fractional;
        } else if whole_copies(dosage).is_none() {
            self.dropped += 1;
        } else {
            self.rounded += fractional;
        }
    }

    fn add(&mut self, other: Self) {
        self.variants += other.variants;
        self.dosed += other.dosed;
        self.dosages += other.dosages;
        self.fractional += other.fractional;
        self.overruled += other.overruled;
        self.rounded += other.rounded;
        self.dropped += other.dropped;
    }
}

/// The losses of one file, which is read by several threads and, in a fit, many times.
pub(super) struct Meter {
    people: usize,
    variants: usize,
    /// A bit for each variant that is counted.
    counted: Vec<AtomicU64>,
    told: Mutex<Told>,
}

/// The losses so far, and which of the two messages has been written.
#[derive(Default)]
struct Told {
    losses: Losses,
    noted: bool,
    warned: bool,
}

impl Meter {
    pub(super) fn new(people: usize, variants: usize) -> Self {
        Self {
            people,
            variants,
            counted: (0..variants.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            told: Mutex::default(),
        }
    }

    /// Whether `variant` is still to be counted, which it no longer is after this.
    pub(super) fn claim(&self, variant: usize) -> bool {
        let bit = 1 << (variant % 64);
        self.counted[variant / 64].fetch_or(bit, Ordering::Relaxed) & bit == 0
    }

    /// Adds the losses of one variant, and writes the message that they give reason for to stderr: this
    /// crate's log has no reader in every program that uses it.
    pub(super) fn add(&self, losses: Losses) {
        let mut told = self.told.lock().unwrap_or_else(PoisonError::into_inner);
        told.losses.add(losses);
        if let Some(message) = told.message(self.people, self.variants) {
            eprint!("{message}");
        }
    }
}

impl Told {
    /// What is to be said now of a file of `variants`: once a note, and once a warning when half of what
    /// was read or more has dosages, which may be after the note but makes it needless.
    fn message(&mut self, people: usize, variants: usize) -> Option<String> {
        let losses = &self.losses;
        if losses.dosed == 0 || losses.variants < ENOUGH.min(variants) {
            return None;
        }
        if 2 * losses.dosed >= losses.variants && !self.warned {
            (self.noted, self.warned) = (true, true);
            return Some(warning(losses, people));
        }
        if self.noted {
            return None;
        }
        self.noted = true;
        let Losses {
            variants,
            dosed,
            fractional,
            ..
        } = losses;
        Some(format!(
            "> Note: {dosed}/{variants} .pgen variants read so far carry a dosage track. Those dosages are read as hard \
             calls (nearest whole allele count within ±0.1, otherwise missing); {fractional} values so far were not \
             whole allele counts.\n"
        ))
    }
}

fn warning(losses: &Losses, people: usize) -> String {
    let Losses {
        variants,
        dosed,
        dosages,
        fractional,
        overruled,
        rounded,
        dropped,
    } = losses;
    let percent = |part: usize, all: usize| part as f64 * 100.0 / all.max(1) as f64;
    let (of_variants, of_dosages) = (percent(*dosed, *variants), percent(*fractional, *dosages));
    let rule = "=".repeat(81);
    format!(
        "\n{rule}
 WARNING: this .pgen holds dosages, and gnomon is reading it as hard calls.

 {dosed} of {variants} variants read so far ({of_variants:.1}%) carry a dosage track, over {people} samples.
 Of {dosages} dosage values read, {fractional} ({of_dosages:.1}%) are not whole allele counts, and a hard
 call cannot carry them:
   {overruled} were never consulted: the record's own hard-call track already had a
     call for that sample, and that call wins.
   {rounded} were snapped to the nearest whole count (within ±0.1).
   {dropped} became MISSING: no whole count was within ±0.1.

 Everything computed downstream (allele frequencies, the MAF screen, LD pruning,
 the PCA fit itself) is computed from those hard calls. If this fileset is
 imputed, the result is a hard-call fit and not the dosage fit it resembles.
{rule}\n
"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1,638 of a copy's 16,384 parts are a little less than a tenth of it, and 1,639 a little more.
    #[test]
    fn a_dosage_is_a_whole_count_within_a_tenth_of_a_copy() {
        for (dosage, copies) in [
            (0, Some(0)),
            (1_638, Some(0)),
            (1_639, None),
            (COPY - 1_639, None),
            (COPY - 1_638, Some(1)),
            (COPY + 1_638, Some(1)),
            (COPY + 1_639, None),
            (COPY + COPY / 2, None),
            (2 * COPY - 1_638, Some(2)),
            (2 * COPY, Some(2)),
            (2 * COPY + 1_639, None),
            (3 * COPY, None),
            (NONE - 1, None),
            (NONE, None),
        ] {
            assert_eq!(whole_copies(dosage), copies, "{dosage}");
        }
    }

    #[test]
    fn each_dosage_is_counted_by_what_became_of_it() {
        let mut losses = Losses::default();
        for (dosage, called) in [
            (COPY, false),
            (COPY + 1_638, false),
            (COPY + 1_639, false),
            (COPY + 1_638, true),
            (NONE, false),
        ] {
            losses.count(dosage, called);
        }
        let expected = Losses {
            dosages: 4,
            fractional: 3,
            overruled: 1,
            rounded: 1,
            dropped: 1,
            ..Losses::default()
        };
        assert_eq!(losses, expected);
    }

    #[test]
    fn a_variant_is_counted_once() {
        let meter = Meter::new(2, 100);
        for (variant, first) in [(1, true), (1, false), (0, true), (64, true), (64, false), (65, true)] {
            assert_eq!(meter.claim(variant), first, "{variant}");
        }
    }

    /// The first 256 variants say nothing. A few with dosages among them give a note, and from the variant
    /// on that makes them half of all, a warning. Neither comes twice.
    #[test]
    fn a_file_gets_one_note_and_one_warning() {
        let mut told = Told::default();
        let mut messages = Vec::new();
        for variant in 1..=1_200usize {
            told.losses.add(Losses::of_variant(variant <= 10 || variant > 500));
            if let Some(message) = told.message(3, 1_200) {
                messages.push((variant, message.contains("WARNING")));
            }
        }
        assert_eq!(messages, [(256, false), (980, true)]);

        let mut told = Told::default();
        told.losses.add(Losses::of_variant(true));
        let message = told.message(3, 1).expect("a file of one variant is judged by it");
        assert!(message.contains("1 of 1 variants read so far (100.0%)") && message.contains("over 3 samples"), "{message}");
        assert_eq!(told.message(3, 1), None);
    }
}

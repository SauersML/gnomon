#![feature(portable_simd, stmt_expr_attributes)]
#![deny(unused_variables)]
#![deny(dead_code)]
#![deny(unused_imports)]
#![deny(clippy::no_effect_underscore_binding)]

// The score orchestrator (`score/main.rs`) refers to this crate by name
// (`gnomon::score::...`), as the command-line programs do. This self-alias
// makes those paths resolve to the current crate when the file is compiled
// here, so one copy serves the binaries and the Python extension alike.
extern crate self as gnomon;

/// Centralized, idempotent Rayon global thread-pool initialization. Used by
/// every Rayon-using phase (`score`, `project`, `terms`) so that the
/// multi-phase `gnomon all` driver cannot abort on a racing `build_global()`.
pub mod parallel;

pub mod pipeline_error;

/// The stderr logger the command-line programs install, so library warnings print.
pub mod logging;

/// Which genome build the positions of a file are on.
pub mod assembly;
pub(crate) mod genotype_table;

pub mod files;
/// Text files and remote text objects, line by line.
pub mod text;
pub(crate) mod filters;
pub(crate) mod keep;
pub mod bcf_genotypes;
pub mod variant_header;

/// Atomic publication of results and caches, so a concurrent
/// reader never observes a partially written file.
pub mod output;

pub mod memory;

/// CPUs this process can run on: affinity, cgroup quota and NUMA nodes.
pub mod cpu;

mod range_fetch;

/// VCF and BCF files, local or remote, as batches of whole records.
pub(crate) mod reader;

/// Genotypes of every format as one stream of batches of whole sites.
pub mod calls;

pub mod shared {
    pub use super::files;
}

/// The records of a `.pgen`.
pub(crate) mod pgen;
pub(crate) mod psam;
pub(crate) mod pvar;

#[path = "../score/mod.rs"]
pub mod score;

#[path = "../terms/mod.rs"]
pub mod terms;

pub use score::{download, types};

#[path = "../map/mod.rs"]
pub mod map;

#[path = "../calibrate/mod.rs"]
pub mod calibrate;

/// The `gnomon score` orchestrator, compiled here once: the command-line
/// programs and the in-process Python bindings both call its `run`.
#[path = "../score/main.rs"]
pub mod score_main;

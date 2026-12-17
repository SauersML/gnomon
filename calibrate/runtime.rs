//! The worker pool every gam fit and prediction in calibrate runs on.
//!
//! gam keeps one Rayon pool per process, with 64 MiB worker stacks. Its survival
//! marginal-slope row kernel evaluates each row's likelihood on fourth-order jet
//! towers held by value (341 f64 each) inside a parallel map, and Rayon inlines
//! that closure into every nested split frame, which overflows Rayon's default
//! 2 MiB stack. gam's fit entry points install themselves on that pool; calibrate
//! also puts its own work around them there, so nothing runs on the global pool.

/// Runs `work` on gam's worker pool. `gam::init_parallelism` first registers gam's
/// higher-order LAML corrector and rho-posterior escalator: without them gam
/// declines both corrections, and a fit would not match gam's own CLI.
pub(crate) fn on_gam_pool<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    gam::init_parallelism();
    gam::parallel::install(work)
}

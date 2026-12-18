//! What a fit shows while it runs: a bar in a terminal, and elsewhere, where a log or a
//! notebook keeps it, a line for every tenth of a stage or half a minute, one a second at most.

use indicatif::{FormattedDuration, HumanBytes, ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::io::IsTerminal;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const LINE_EVERY: Duration = Duration::from_secs(30);
const LINES_APART: Duration = Duration::from_secs(1);
const LINE_PERCENT: u64 = 10;

/// The stages of a fit.
#[derive(Clone, Copy, Debug)]
pub enum Stage {
    Genotypes,
    SampleQc,
    VariantQc,
    AlleleStatistics,
    LdWeights,
    Components,
    Loadings,
}

impl Stage {
    fn running(self) -> &'static str {
        match self {
            Self::Genotypes => "Reading genotypes",
            Self::SampleQc => "Screening sample missingness",
            Self::VariantQc => "Screening variant QC",
            Self::AlleleStatistics => "Estimating allele statistics",
            Self::LdWeights => "Computing LD weights",
            Self::Components => "Solving principal components",
            Self::Loadings => "Computing variant loadings",
        }
    }

    fn done(self) -> &'static str {
        match self {
            Self::Genotypes => "Genotypes read",
            Self::SampleQc => "Sample missingness QC complete",
            Self::VariantQc => "Variant QC complete",
            Self::AlleleStatistics => "Allele statistics complete",
            Self::LdWeights => "LD weights computed",
            Self::Components => "Principal components solved",
            Self::Loadings => "Variant loadings complete",
        }
    }
}

/// Where the stages of a fit are shown.
#[derive(Clone, Copy, Debug, Default)]
pub enum Progress {
    #[default]
    Silent,
    Lines,
    Bars,
}

impl Progress {
    pub fn detect() -> Self {
        if std::io::stdout().is_terminal() {
            Self::Bars
        } else {
            Self::Lines
        }
    }

    /// Starts `stage` over `variants`, which is 0 where nobody knows how many there are.
    pub fn start(self, stage: Stage, variants: usize) -> StageProgress {
        let now = Instant::now();
        let bar = match self {
            Self::Silent => return StageProgress { stage, state: None },
            Self::Lines => {
                eprintln!("[PCA] {}...", stage.running());
                None
            }
            Self::Bars => {
                let bar = ProgressBar::with_draw_target(None, ProgressDrawTarget::stdout());
                bar.enable_steady_tick(Duration::from_millis(100));
                Some(bar)
            }
        };
        let mut state = State {
            bar,
            amount: 0,
            total: 0,
            // Not what is measured next, so that a bar gets its style.
            bytes: true,
            pass: None,
            started: now,
            pass_started: now,
            line_at: now,
            line_percent: 0,
        };
        state.measure(variants as u64, false);
        state.show(stage);
        StageProgress {
            stage,
            state: Some(Mutex::new(state)),
        }
    }
}

/// One stage under way. A bar that is dropped before [`Self::finish`] disappears.
pub struct StageProgress {
    stage: Stage,
    state: Option<Mutex<State>>,
}

impl StageProgress {
    pub fn advance(&self, variants: usize) {
        self.update(|state| state.amount = variants as u64);
    }

    pub fn increment(&self, variants: usize) {
        self.update(|state| state.amount += variants as u64);
    }

    pub fn set_total(&self, variants: usize) {
        self.update(|state| state.measure(variants as u64, false));
    }

    /// Tells the stage in bytes of the file, where the number of variants is not known.
    pub fn advance_bytes(&self, read: u64, total: Option<u64>) {
        self.update(|state| {
            state.measure(total.unwrap_or(0), true);
            state.amount = read;
        });
    }

    pub fn begin_pass(&self, pass: usize, most: usize) {
        self.update(|state| {
            state.pass = Some((pass, most));
            state.pass_started = Instant::now();
            state.amount = 0;
            state.line_percent = 0;
            if let Some(bar) = &state.bar {
                bar.reset_elapsed();
            }
        });
    }

    pub fn finish(&self, variants: usize) {
        let Some(state) = &self.state else {
            return;
        };
        let state = state.lock().expect("no display panics");
        let passes = state
            .pass
            .map_or_else(String::new, |(pass, _)| format!(", {pass} passes"));
        let text = format!(
            "{} ({variants} variants{passes}, {})",
            self.stage.done(),
            FormattedDuration(state.started.elapsed())
        );
        match &state.bar {
            Some(bar) => bar.finish_with_message(text),
            None => eprintln!("[PCA] {text}"),
        }
    }

    fn update(&self, change: impl FnOnce(&mut State)) {
        if let Some(state) = &self.state {
            let mut state = state.lock().expect("no display panics");
            change(&mut state);
            state.show(self.stage);
        }
    }
}

struct State {
    /// `None` writes lines.
    bar: Option<ProgressBar>,
    /// Variants or bytes, of `total`, which is 0 where it is not known.
    amount: u64,
    total: u64,
    bytes: bool,
    pass: Option<(usize, usize)>,
    started: Instant,
    pass_started: Instant,
    line_at: Instant,
    line_percent: u64,
}

impl State {
    fn measure(&mut self, total: u64, bytes: bool) {
        if (self.total, self.bytes) == (total, bytes) {
            return;
        }
        (self.total, self.bytes) = (total, bytes);
        if let Some(bar) = &self.bar {
            let template = if total > 0 {
                bar.set_length(total);
                "{spinner:.green} {msg:<38} {percent:>3}% |{bar:28.cyan/blue}| [{elapsed_precise} • ETA {eta_precise}]"
            } else {
                "{spinner:.green} {msg:<60} [{elapsed_precise}]"
            };
            let style = ProgressStyle::with_template(template).expect("a valid template");
            bar.set_style(style.progress_chars("=>-"));
        }
    }

    fn show(&mut self, stage: Stage) {
        let (amount, total, unit) = if self.bytes {
            let [amount, total] =
                [self.amount, self.total].map(|bytes| HumanBytes(bytes).to_string());
            (amount, total, "read")
        } else {
            (self.amount.to_string(), self.total.to_string(), "variants")
        };
        let of = if self.total > 0 {
            format!(" of {total}")
        } else {
            String::new()
        };
        let pass = self
            .pass
            .map_or_else(String::new, |(pass, most)| format!(" • pass {pass}/{most}"));
        let text = format!("{}{pass} ({amount}{of} {unit})", stage.running());
        if let Some(bar) = &self.bar {
            bar.set_position(self.amount);
            bar.set_message(text);
            return;
        }

        let percent = (100 * self.amount.min(self.total)).checked_div(self.total);
        let since = self.line_at.elapsed();
        let far = percent.is_some_and(|percent| percent >= self.line_percent + LINE_PERCENT);
        if since < LINES_APART || (since < LINE_EVERY && !far) {
            return;
        }
        let elapsed = self.pass_started.elapsed();
        let left = percent
            .filter(|_| self.amount > 0)
            .map_or_else(String::new, |percent| {
                let share = self.total as f64 / self.amount as f64 - 1.0;
                let left = elapsed.mul_f64(share.max(0.0));
                format!(" • {percent}% • ETA {}", FormattedDuration(left))
            });
        eprintln!("[PCA] {text} • {}{left}", FormattedDuration(elapsed));
        self.line_at = Instant::now();
        self.line_percent = percent.unwrap_or(0);
    }
}

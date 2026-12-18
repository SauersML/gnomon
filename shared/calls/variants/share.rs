//! One reading of VCF or BCF files for several passes over them.
//!
//! Inflating a file takes a large part of any pass that reads all of it. Of several such passes at the same
//! time, one therefore reads the file, and makes of every run of its records what each of the others would have
//! made of it. A pass gets the same parts in the same order as alone, and the same error from a damaged file.

use super::{Part, PartReader, Pass};
use crate::pipeline_error::PipelineError;
use crate::reader::VariantFile;
use crossbeam_channel::{Receiver, Sender, bounded};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

/// Parts that may wait for a pass that is slower than the others.
const AHEAD: usize = 4;

/// The share of one source in a reading of the files that other sources are open on too. Each of them runs on
/// a thread of its own. The first pass over each waits, at every file that it reads all of, until the
/// others have come to that file or have dropped their shares. A clone is the same share.
#[derive(Clone)]
pub struct Share(Arc<Member>);

struct Member {
    number: usize,
    meeting: Arc<Meeting>,
}

/// Where the passes find each other.
struct Meeting {
    state: Mutex<State>,
    changed: Condvar,
}

struct State {
    /// How many files each share has come to, all there could be once it is dropped.
    come_to: Vec<usize>,
    /// The files that a pass is going to read, by number, and who gets parts from it.
    led: HashMap<usize, Vec<Follower>>,
}

/// Another pass over a file, and where its parts go.
type Follower = (Pass<'static>, Sender<Told>);

/// What a pass is told by the one that reads for it.
pub(super) enum Told {
    Part(Result<Part, String>),
    /// How the reading ended.
    End(Result<(), PipelineError>),
}

/// What a pass does at a file.
pub(super) enum Role {
    /// It reads the file, for these others too.
    Reads(Vec<Follower>),
    /// It gets its parts from another that reads the file.
    Follows(Receiver<Told>),
}

impl Share {
    /// Shares in one reading, each for another source of the same path.
    pub fn among<const N: usize>() -> [Self; N] {
        let meeting = Arc::new(Meeting {
            state: Mutex::new(State { come_to: vec![0; N], led: HashMap::new() }),
            changed: Condvar::new(),
        });
        std::array::from_fn(|number| Self(Arc::new(Member { number, meeting: Arc::clone(&meeting) })))
    }

    /// Tells the others that this one comes to file number `file`, all of which `pass` reads if it is given.
    /// The first to come so reads it, once no other may still want to follow.
    pub(super) fn come_to(&self, file: usize, pass: Option<&Pass<'_>>) -> Role {
        let Meeting { state, changed } = &*self.0.meeting;
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        state.come_to[self.0.number] = file + 1;
        changed.notify_all();
        let Some(pass) = pass else {
            return Role::Reads(Vec::new());
        };
        if let Some(followers) = state.led.get_mut(&file) {
            let (tell, told) = bounded(AHEAD);
            followers.push((pass.kept(), tell));
            return Role::Follows(told);
        }
        state.led.insert(file, Vec::new());
        let awaited = |state: &mut State| state.come_to.iter().any(|&files| files <= file);
        let mut state = changed.wait_while(state, awaited).unwrap_or_else(PoisonError::into_inner);
        Role::Reads(state.led.remove(&file).unwrap_or_default())
    }
}

impl fmt::Debug for Share {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Share({})", self.0.number)
    }
}

impl Drop for Member {
    fn drop(&mut self) {
        self.meeting.state.lock().unwrap_or_else(PoisonError::into_inner).come_to[self.number] = usize::MAX;
        self.meeting.changed.notify_all();
    }
}

/// Reads what is left of `file`, giving `take` what `pass` makes of each run of its records and every
/// follower what its own pass does. An error of one of them ends only its own pass.
pub(super) fn read_for_all(
    file: Result<VariantFile, PipelineError>,
    pass: &Pass<'_>,
    followers: Vec<Follower>,
    without_gp: bool,
    mut take: impl FnMut(Result<Part, String>) -> Result<(), PipelineError>,
) -> Result<(), PipelineError> {
    let (passes, tell): (Vec<Pass<'static>>, Vec<Sender<Told>>) = followers.into_iter().unzip();
    let mut tell: Vec<Option<Sender<Told>>> = tell.into_iter().map(Some).collect();
    let mut own = Ok(());
    let read = file.and_then(|mut file| {
        file.for_each_run(
            |layout, text, place| {
                let part = |pass| PartReader::read(layout, text, pass, without_gp, place);
                (part(pass), passes.iter().map(|pass| part(pass)).collect::<Vec<_>>())
            },
            |(part, parts)| {
                for (tell, part) in tell.iter_mut().zip(parts) {
                    // One that has ended its pass takes no more.
                    if tell.as_ref().is_some_and(|tell| tell.send(Told::Part(part)).is_err()) {
                        *tell = None;
                    }
                }
                if own.is_ok() {
                    own = take(part);
                }
                // The followers may want the rest all the same.
                if tell.iter().all(Option::is_none) { std::mem::replace(&mut own, Ok(())) } else { Ok(()) }
            },
        )
    });
    for tell in tell.into_iter().flatten() {
        let _ = tell.send(Told::End(read.clone()));
    }
    own.and(read)
}

/// Gives `take` the parts that another pass reads for this one.
pub(super) fn follow(
    told: Receiver<Told>,
    mut take: impl FnMut(Result<Part, String>) -> Result<(), PipelineError>,
) -> Result<(), PipelineError> {
    for told in told {
        match told {
            Told::Part(part) => take(part)?,
            Told::End(read) => return read,
        }
    }
    Err(PipelineError::Compute("the pass that read the file for this one broke off".to_string()))
}

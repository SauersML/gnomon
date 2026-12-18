use std::error::Error;

/// Error propagated across genotype I/O and scoring pipeline stages.
#[derive(Debug, Clone)]
pub enum PipelineError {
    Compute(String),
    Io(String),
    /// A server says that it has no such object, which no other failure of a request does.
    NotFound(String),
    Producer(String),
}

impl PipelineError {
    /// The same kind of failure, with its message as `say` words it.
    pub(crate) fn reworded(self, say: impl FnOnce(String) -> String) -> Self {
        match self {
            Self::Compute(message) => Self::Compute(say(message)),
            Self::Io(message) => Self::Io(say(message)),
            Self::NotFound(message) => Self::NotFound(say(message)),
            Self::Producer(message) => Self::Producer(say(message)),
        }
    }
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compute(error) => write!(f, "{error}"),
            Self::Io(error) | Self::NotFound(error) => write!(f, "I/O error during pipeline execution: {error}"),
            Self::Producer(error) => write!(f, "The data producer thread failed: {error}"),
        }
    }
}

impl Error for PipelineError {}

impl From<Box<dyn Error + Send + Sync>> for PipelineError {
    fn from(error: Box<dyn Error + Send + Sync>) -> Self {
        Self::Compute(error.to_string())
    }
}

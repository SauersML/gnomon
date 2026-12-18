use std::error::Error;

/// Why genotypes cannot be read or scored, in words for the person who runs gnomon: which file, where in it, and
/// what to do.
#[derive(Debug, Clone)]
pub enum PipelineError {
    Compute(String),
    Io(String),
    /// A server says that it has no such object, which no other failure of a request does.
    NotFound(String),
}

impl PipelineError {
    /// The same kind of failure, with its message as `say` words it.
    pub(crate) fn reworded(self, say: impl FnOnce(String) -> String) -> Self {
        match self {
            Self::Compute(message) => Self::Compute(say(message)),
            Self::Io(message) => Self::Io(say(message)),
            Self::NotFound(message) => Self::NotFound(say(message)),
        }
    }
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Compute(message) | Self::Io(message) | Self::NotFound(message)) = self;
        f.write_str(message)
    }
}

impl Error for PipelineError {}

impl From<Box<dyn Error + Send + Sync>> for PipelineError {
    fn from(error: Box<dyn Error + Send + Sync>) -> Self {
        Self::Compute(error.to_string())
    }
}

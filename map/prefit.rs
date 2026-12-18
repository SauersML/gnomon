//! The pre-trained PCA models that `gnomon project --model` names, downloaded from
//! GitHub on first use.

use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

use super::model::HwePcaModel;
use super::output::DatasetOutputError;
use super::projection_model::{ProjectionModel, SourceIdentity};
use crate::shared::files::ensure_rustls_provider;
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Information about a built-in pre-trained model.
#[derive(Clone, Debug)]
pub struct BuiltinModel {
    /// Human-readable name (e.g., "hwe_1kg_hgdp_gsa_v3")
    pub name: &'static str,
    /// URL to download the compressed model (.json.zst)
    pub url: &'static str,
    /// Expected SHA256 hash of the compressed file (hex-encoded)
    pub sha256: &'static str,
    /// Genome build used for training (e.g., "GRCh38")
    pub build: &'static str,
}

/// Registry of all built-in models.
pub static BUILTIN_MODELS: &[BuiltinModel] = &[
    BuiltinModel {
        name: "hwe_1kg_hgdp_gsa_v2",
        url: "https://github.com/SauersML/gnomon/releases/download/models-v2/hwe_1kg_hgdp_gsa_v2.json.zst",
        sha256: "0eea94658eeee0f7636ca6649a53f4cf1eb9eb654b91ed5f5968547aed748eb0",
        build: "GRCh38",
    },
    BuiltinModel {
        name: "hwe_1kg_hgdp_gsa_v3",
        url: "https://github.com/SauersML/gnomon/releases/download/models-v2/hwe_1kg_hgdp_gsa_v3.json.zst",
        sha256: "0cd910f034a4cff806243cb3414b9691303141cdbe764a32e96e498b569d165d",
        build: "GRCh38",
    },
    BuiltinModel {
        name: "hwe_1kg_hgdp_gda_v1",
        url: "https://github.com/SauersML/gnomon/releases/download/models-v2/hwe_1kg_hgdp_gda_v1.json.zst",
        sha256: "17cf0b12b44e63b25d4ce0d626a33c5975937ee3457b4975aab54b5cf873315d",
        build: "GRCh38",
    },
    BuiltinModel {
        name: "hwe_1kg_hgdp_intersection",
        url: "https://github.com/SauersML/gnomon/releases/download/models-v2/hwe_1kg_hgdp_intersection.json.zst",
        sha256: "5728c2b342fe381e95c36b755cf99aba0803790f981b4667b062d380f44951a5",
        build: "GRCh38",
    },
];

/// Why a built-in model cannot be used.
#[derive(Debug, Error)]
pub enum BuiltinModelError {
    #[error("unknown model: {0}")]
    Unknown(String),
    #[error("failed to download model: {0}")]
    Download(String),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("the download is damaged: its SHA-256 is {actual}, not {expected}")]
    HashMismatch { expected: String, actual: String },
    #[error("model deserialization failed: {0}")]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Layout(#[from] DatasetOutputError),
}

/// Look up a model by name.
pub fn lookup_model(name: &str) -> Option<&'static BuiltinModel> {
    BUILTIN_MODELS.iter().find(|m| m.name == name)
}

/// Where a built-in model is kept once downloaded, laid out for projection.
pub fn cached_model_path(model: &BuiltinModel) -> io::Result<PathBuf> {
    let home = dirs::home_dir().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "could not determine home directory",
        )
    })?;
    let directory = home.join(".gnomon").join("models");
    fs::create_dir_all(&directory)?;
    Ok(directory.join(format!("{}.projection-model", model.name)))
}

/// The built-in model called `name`, downloaded on first use.
///
/// The download is checked against the digest above before it is parsed, and the
/// file kept records that digest, so a model whose release asset moves is
/// downloaded again.
pub fn load_model(name: &str) -> Result<ProjectionModel, BuiltinModelError> {
    let model = lookup_model(name).ok_or_else(|| {
        let names: Vec<&str> = BUILTIN_MODELS.iter().map(|model| model.name).collect();
        BuiltinModelError::Unknown(format!("'{name}'. Available models: {}", names.join(", ")))
    })?;
    let mut digest = [0; 32];
    hex::decode_to_slice(model.sha256, &mut digest)
        .map_err(|error| BuiltinModelError::Download(error.to_string()))?;
    let identity = SourceIdentity::of_digest(digest);
    let path = cached_model_path(model)?;
    if let Some(cached) = ProjectionModel::open(&path, identity) {
        return Ok(cached);
    }

    eprintln!("Downloading {}", model.url);
    ensure_rustls_provider();
    let response = ureq::get(model.url)
        .call()
        .map_err(|error| BuiltinModelError::Download(error.to_string()))?;
    let json = decompress_checked(response.into_reader(), model.sha256)?;
    eprintln!("Preparing it for projection, once");
    let mut fitted = parse(json)?;
    fitted.set_genome_build(Some(model.build.to_string()));
    Ok(ProjectionModel::create(&path, &fitted, identity)?)
}

/// Parses a model and frees its text, which is larger than the model.
fn parse(json: Vec<u8>) -> Result<HwePcaModel, serde_json::Error> {
    serde_json::from_slice(&json)
}

/// Decompresses a zstd stream, and refuses it unless its compressed bytes have the
/// SHA-256 given.
fn decompress_checked(input: impl Read, sha256: &str) -> Result<Vec<u8>, BuiltinModelError> {
    struct Hashed<R> {
        inner: R,
        hasher: Sha256,
    }
    impl<R: Read> Read for Hashed<R> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let count = self.inner.read(buffer)?;
            self.hasher.update(&buffer[..count]);
            Ok(count)
        }
    }
    let mut input = Hashed {
        inner: input,
        hasher: Sha256::new(),
    };
    let mut json = Vec::new();
    let decoded = zstd::stream::Decoder::new(&mut input)
        .and_then(|mut decoder| decoder.read_to_end(&mut json));
    // A damaged download usually fails to decompress; what is wrong with it is that
    // its digest differs.
    io::copy(&mut input, &mut io::sink())?;
    let actual = hex::encode(input.hasher.finalize());
    if actual != sha256 {
        return Err(BuiltinModelError::HashMismatch {
            expected: sha256.to_string(),
            actual,
        });
    }
    decoded?;
    Ok(json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_models_name_a_release_asset_and_its_digest() {
        for model in BUILTIN_MODELS {
            assert!(model.url.contains("/releases/download/models-v2/"));
            assert_eq!(hex::decode(model.sha256).expect("hexadecimal").len(), 32);
            assert!(std::ptr::eq(
                lookup_model(model.name).expect("by name"),
                model
            ));
        }
        assert!(matches!(
            load_model("no_such_model"),
            Err(BuiltinModelError::Unknown(_))
        ));
    }

    #[test]
    fn a_download_is_used_only_when_its_digest_matches() {
        let text = br#"{"model":1}"#.repeat(1000);
        let packed = zstd::encode_all(text.as_slice(), 3).unwrap();
        let sha256 = hex::encode(Sha256::digest(&packed));
        assert_eq!(
            decompress_checked(packed.as_slice(), &sha256).unwrap(),
            text
        );

        let mut damaged = packed.clone();
        damaged[packed.len() / 2] ^= 1;
        for bytes in [damaged.as_slice(), &packed[..packed.len() - 1], b"<html>"] {
            assert!(matches!(
                decompress_checked(bytes, &sha256),
                Err(BuiltinModelError::HashMismatch { .. })
            ));
        }
    }
}

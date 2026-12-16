//! `--keep`: a file that lists the people to use.

use ahash::AHashMap;
use std::path::Path;

/// The places among `iids` of the people whom the file `keep` lists, ascending, or everybody's without
/// one. A line is an IID, or `FID IID` as plink2 writes them, under an optional `#FID` or `#IID` header.
/// A list that half matches is almost always the wrong list, and a run on part of it looks healthy, so
/// one that cannot be read whole, or names somebody who is not there, is refused.
pub(crate) fn kept_people<'p>(
    keep: Option<&Path>,
    iids: impl Iterator<Item = &'p str>,
) -> Result<Vec<usize>, String> {
    let Some(path) = keep else {
        return Ok((0..iids.count()).collect());
    };
    let refused = |problem: String| format!("Keep file '{}' {problem}", path.display());
    let bytes = std::fs::read(path).map_err(|error| refused(format!("could not be read: {error}")))?;
    let text = std::str::from_utf8(&bytes).map_err(|error| {
        let line = 1 + memchr::memchr_iter(b'\n', &bytes[..error.valid_up_to()]).count();
        refused(format!("is not UTF-8 text on line {line}"))
    })?;
    // Each IID's place, and whether another person has it too.
    let mut places: AHashMap<&str, (usize, bool)> = AHashMap::new();
    for (place, iid) in iids.enumerate() {
        places.entry(iid).and_modify(|(_, shared)| *shared = true).or_insert((place, false));
    }
    let (mut kept, mut shared, mut unknown) = (Vec::new(), Vec::new(), Vec::new());
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with("#FID") || line.starts_with("#IID") {
            continue;
        }
        // An IID may hold spaces, so a whole line that is one comes first.
        match places.get(line).or_else(|| places.get(line.split_whitespace().nth(1)?)) {
            Some(&(place, false)) => kept.push(place),
            Some((_, true)) => shared.push(line),
            None => unknown.push(line),
        }
    }
    for (lines, problem) in [(shared, "whose IID several people have"), (unknown, "that name nobody in the genotypes")] {
        if !lines.is_empty() {
            let shown = lines[..lines.len().min(5)].join(", ");
            return Err(refused(format!("has {} line(s) {problem}: {shown}", lines.len())));
        }
    }
    if kept.is_empty() {
        return Err(refused("lists nobody".to_string()));
    }
    kept.sort_unstable();
    kept.dedup();
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_keep_file_is_read_whole_or_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("keep.txt");
        let keep = |bytes: &[u8]| {
            std::fs::write(&path, bytes).expect("write");
            kept_people(Some(&path), ["I0", "I1", "I2", "I 3", "twice", "twice"].into_iter())
        };
        assert_eq!(keep(b"I2\n\n  I0 \r\nI2\n"), Ok(vec![0, 2]));
        assert_eq!(keep(b"#FID\tIID\nF2\tI2\nF0 I0\nI 3\nI2\n"), Ok(vec![0, 2, 3]));
        let refused: [(&[u8], &str); 4] = [
            (b"I0\nI9\nF8\tI8\n", "has 2 line(s) that name nobody in the genotypes: I9, F8\tI8"),
            (b"I0\ntwice\n", "whose IID several people have: twice"),
            (b"\n  \n#IID\n", "lists nobody"),
            // A name in Latin-1.
            (b"I0\nP\xe9ter\nI2\n", "is not UTF-8 text on line 2"),
        ];
        for (bytes, problem) in refused {
            let error = keep(bytes).expect_err(problem);
            assert!(error.contains(problem) && error.contains("keep.txt"), "{error}");
        }
        // A folder opens as a file does, and then every read of it fails.
        assert!(kept_people(Some(dir.path()), ["I0"].into_iter()).expect_err("a folder").contains("could not be read"));
        assert_eq!(kept_people(None, ["I0", "I1"].into_iter()), Ok(vec![0, 1]));
    }
}

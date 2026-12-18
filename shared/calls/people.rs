//! The people of a `.fam` or a `.psam`.

use super::Sample;
use super::rows::failed;
use crate::pipeline_error::PipelineError;
use crate::text::open_text_source;
use std::path::Path;

/// Which column holds what.
#[derive(Clone, Copy, Default)]
struct Columns {
    fid: Option<usize>,
    iid: Option<usize>,
    sid: Option<usize>,
    sex: Option<usize>,
    /// How many a line has to have.
    count: usize,
}

impl Columns {
    /// The columns that the header line `names`.
    fn named(names: &str) -> Result<Self, String> {
        let mut columns = Self::default();
        for (at, name) in names.split_ascii_whitespace().enumerate() {
            columns.count = at + 1;
            let column = match name.to_ascii_uppercase().as_str() {
                "FID" => &mut columns.fid,
                "IID" => &mut columns.iid,
                "SID" => &mut columns.sid,
                "SEX" => &mut columns.sex,
                _ => continue,
            };
            *column = Some(at);
        }
        if columns.fid.or(columns.iid).is_none() {
            return Err("the header line before it names neither an FID nor an IID column".to_string());
        }
        Ok(columns)
    }

    /// The columns of a `.fam`, which a `.psam` without a header line has too. A line may leave out the
    /// phenotype after them.
    fn of_fam(count: usize) -> Result<Self, String> {
        if count < 5 {
            return Err(format!(
                "it has {count} columns, not the five of a .fam (FID, IID, father, mother, sex), and no header line before it names others"
            ));
        }
        Ok(Self { fid: Some(0), iid: Some(1), sid: None, sex: Some(4), count: 5 })
    }

    fn person(&self, fields: &[&str]) -> Result<Sample, String> {
        if fields.len() < self.count {
            return Err(format!("it has {} columns, not the {} that the lines before it call for", fields.len(), self.count));
        }
        let field = |column: Option<usize>| column.map(|at| fields[at]);
        let iid = field(self.iid.or(self.sid).or(self.fid))
            .filter(|&iid| iid != "0")
            .or(field(self.sid))
            .filter(|&iid| iid != "0")
            .ok_or("its IID is 0, which stands for an unknown person; give it another")?;
        Ok(Sample {
            fid: field(self.fid).unwrap_or(iid).to_string(),
            iid: iid.to_string(),
            sex: match field(self.sex) {
                Some("1" | "M" | "m") => 1,
                Some("2" | "F" | "f") => 2,
                _ => 0,
            },
        })
    }
}

/// The people that the `.fam` or `.psam` at `path` lists, in its order. An error names the file and the
/// line.
pub(super) fn read(path: &Path) -> Result<Vec<Sample>, PipelineError> {
    let mut lines = open_text_source(path)?;
    let mut header: Option<String> = None;
    let mut columns: Option<Columns> = None;
    let mut people = Vec::new();
    let mut number = 0usize;
    while let Some(line) = lines.next_line()? {
        number += 1;
        let refused = |problem: String| failed(path, format!("line {number}: {problem}"));
        let line = str::from_utf8(line).map_err(|err| refused(err.to_string()))?.trim();
        if let Some(names) = line.strip_prefix('#') {
            // Any line before the people may be a comment: the last of them names the columns.
            if !names.starts_with('#') {
                header = Some(names.to_string());
                columns = None;
            }
            continue;
        }
        let fields: Vec<&str> = line.split_ascii_whitespace().collect();
        if fields.is_empty() {
            continue;
        }
        let settled = match (columns, &header) {
            (Some(columns), _) => Ok(columns),
            (None, Some(names)) => Columns::named(names),
            (None, None) => Columns::of_fam(fields.len()),
        };
        let settled = settled.map_err(refused)?;
        columns = Some(settled);
        people.push(settled.person(&fields).map_err(refused)?);
    }
    Ok(people)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each person's FID, IID and sex, separated by spaces.
    fn people(text: &str) -> Result<Vec<String>, String> {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cohort.psam");
        std::fs::write(&path, text).expect("write");
        let people = read(&path).map_err(|err| err.to_string())?;
        Ok(people.iter().map(|Sample { fid, iid, sex }| format!("{fid} {iid} {sex}")).collect())
    }

    #[test]
    fn columns_are_read_by_name_or_as_in_a_fam() {
        for (text, expected) in [
            ("##source=x\n# a comment\n#IID SEX\na 1\n\nb NA", &["a a 1", "b b 0"][..]),
            ("#FID\tIID\tPAT\tMAT\tSEX\tPHENO1\nf\ta\tp\tm\t2\t1.5", &["f a 2"]),
            ("#FID SID SEX\nf s M\nf t F", &["f s 1", "f t 2"]),
            ("#FID SEX\nf 1", &["f f 1"]),
            ("#IID SID\n0 s", &["s s 0"]),
            ("f a p m 2 1\n  g b 0 0 1\n", &["f a 2", "g b 1"]),
        ] {
            assert_eq!(people(text).expect(text), expected, "{text}");
        }
    }

    #[test]
    fn a_line_that_names_nobody_is_refused_by_file_and_number() {
        for (text, expected) in [
            ("#IID SEX\na 1\n0 1", "line 3: its IID is 0"),
            ("#IID SEX\na 1\nb", "line 3: it has 1 columns, not the 2"),
            ("a 1", "line 1: it has 2 columns, not the five of a .fam"),
            ("#NAME SEX\na 1", "line 2: the header line before it names neither"),
        ] {
            let refused = people(text).expect_err(text);
            assert!(refused.contains("cohort.psam'") && refused.contains(expected), "{expected}: {refused}");
        }
    }
}

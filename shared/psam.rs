//! The people of a `.psam`.

use crate::pipeline_error::PipelineError;
use crate::text::open_text_source;
use std::path::Path;

/// One person, with what a `.fam` would say where the `.psam` has no such column.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Person {
    pub(crate) fid: String,
    pub(crate) iid: String,
    pub(crate) pat: String,
    pub(crate) mat: String,
    pub(crate) sex: String,
    pub(crate) phenotype: String,
}

/// Which column holds what.
#[derive(Clone, Copy, Default)]
struct Columns {
    fid: Option<usize>,
    iid: Option<usize>,
    sid: Option<usize>,
    pat: Option<usize>,
    mat: Option<usize>,
    sex: Option<usize>,
    phenotype: Option<usize>,
    count: usize,
}

impl Columns {
    /// The columns that the header line `names`.
    fn named(names: &str) -> Result<Self, String> {
        let mut columns = Self::default();
        let mut first_phenotype = None;
        for (at, name) in names.split_whitespace().enumerate() {
            columns.count = at + 1;
            let column = match name.to_ascii_uppercase().as_str() {
                "FID" => &mut columns.fid,
                "IID" => &mut columns.iid,
                "SID" => &mut columns.sid,
                "PAT" => &mut columns.pat,
                "MAT" => &mut columns.mat,
                "SEX" => &mut columns.sex,
                "PHENO" | "PHENOTYPE" => &mut columns.phenotype,
                "PHENO1" => &mut first_phenotype,
                _ => continue,
            };
            *column = Some(at);
        }
        columns.phenotype = first_phenotype.or(columns.phenotype);
        if columns.fid.or(columns.iid).is_none() {
            return Err("the header line before it names neither an FID nor an IID column".to_string());
        }
        Ok(columns)
    }

    /// The columns of a `.fam`, which a `.psam` without a header line has. It may leave out the last.
    fn of_fam(count: usize) -> Result<Self, String> {
        if count < 5 {
            return Err(format!(
                "it has {count} columns and no header line before it; add the #FID or #IID line that names them"
            ));
        }
        Ok(Self {
            fid: Some(0),
            iid: Some(1),
            sid: None,
            pat: Some(2),
            mat: Some(3),
            sex: Some(4),
            phenotype: (count > 5).then_some(5),
            count: count.min(6),
        })
    }

    fn person(&self, fields: &[&str]) -> Result<Person, String> {
        if fields.len() < self.count {
            return Err(format!("it has {} columns, not the {} of the lines before it", fields.len(), self.count));
        }
        let field = |column: Option<usize>| column.map(|at| fields[at]);
        let iid = field(self.iid.or(self.sid).or(self.fid))
            .filter(|&iid| iid != "0")
            .or(field(self.sid))
            .filter(|&iid| iid != "0")
            .ok_or("its IID is 0, which stands for an unknown person; give it another")?;
        let or_zero = |column| field(column).unwrap_or("0").to_string();
        Ok(Person {
            fid: field(self.fid).unwrap_or(iid).to_string(),
            iid: iid.to_string(),
            pat: or_zero(self.pat),
            mat: or_zero(self.mat),
            sex: or_zero(self.sex),
            phenotype: field(self.phenotype).filter(|value| is_phenotype(value)).unwrap_or("-9").to_string(),
        })
    }
}

/// Whether `value` is a number that does not stand for a missing phenotype.
fn is_phenotype(value: &str) -> bool {
    value != "0" && !value.eq_ignore_ascii_case("nan") && value.parse::<f64>().is_ok()
}

/// The people that the `.psam` at `path` lists, in its order. An error names the file and the line.
pub(crate) fn read(path: &Path) -> Result<Vec<Person>, PipelineError> {
    let mut lines = open_text_source(path)?;
    let mut header: Option<String> = None;
    let mut columns: Option<Columns> = None;
    let mut people = Vec::new();
    let mut number = 0usize;
    while let Some(line) = lines.next_line()? {
        number += 1;
        let refused = |problem: String| PipelineError::Io(format!("'{}': line {number}: {problem}", path.display()));
        let line = str::from_utf8(line).map_err(|err| refused(err.to_string()))?.trim();
        if let Some(names) = line.strip_prefix('#') {
            // Any line before the people may be a comment: the last of them names the columns.
            if !names.starts_with('#') {
                header = Some(names.to_string());
                columns = None;
            }
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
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

    /// Each person's FID, IID, parents, sex and phenotype, separated by spaces.
    fn people(text: &str) -> Result<Vec<String>, String> {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cohort.psam");
        std::fs::write(&path, text).expect("write");
        let people = read(&path).map_err(|err| err.to_string())?;
        let told = |person: &Person| {
            let Person { fid, iid, pat, mat, sex, phenotype } = person;
            format!("{fid} {iid} {pat} {mat} {sex} {phenotype}")
        };
        Ok(people.iter().map(told).collect())
    }

    #[test]
    fn columns_are_read_by_name_and_filled_in_as_in_a_fam() {
        for (text, expected) in [
            ("##source=x\n# a comment\n#IID SEX\na 1\n\nb NA", &["a a 0 0 1 -9", "b b 0 0 NA -9"][..]),
            ("#FID\tIID\tPAT\tMAT\tSEX\tPHENO1\nf\ta\tp\tm\t2\t1.5", &["f a p m 2 1.5"]),
            ("#FID SID SEX\nf s 1\nf t 2", &["f s 0 0 1 -9", "f t 0 0 2 -9"]),
            ("#FID SEX\nf 1", &["f f 0 0 1 -9"]),
            ("#IID SID\n0 s", &["s s 0 0 0 -9"]),
            ("#IID PHENO PHENO1\na 3 4", &["a a 0 0 0 4"]),
            ("f a p m 2 1\ng b 0 0 1 0", &["f a p m 2 1", "g b 0 0 1 -9"]),
            ("f a p m 2", &["f a p m 2 -9"]),
        ] {
            assert_eq!(people(text).expect(text), expected, "{text}");
        }
        for (value, is) in [("1.5", true), ("-9", true), ("0", false), ("NaN", false), ("NA", false), (".", false), ("case", false)] {
            assert_eq!(is_phenotype(value), is, "{value}");
        }
    }

    #[test]
    fn a_line_that_names_nobody_is_refused_by_file_and_number() {
        for (text, expected) in [
            ("#IID SEX\na 1\n0 1", "line 3: its IID is 0"),
            ("#IID SEX\na 1\nb", "line 3: it has 1 columns, not the 2"),
            ("a 1", "line 1: it has 2 columns and no header line"),
            ("#NAME SEX\na 1", "line 2: the header line before it names neither"),
        ] {
            let refused = people(text).expect_err(text);
            assert!(refused.contains("cohort.psam'") && refused.contains(expected), "{expected}: {refused}");
        }
    }
}

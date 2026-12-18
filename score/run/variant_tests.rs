//! Scores of VCF and BCF files.

use super::{Options, Scored, score};
use crate::calls::VariantCalls;
use crate::calls::written::{bcf_bytes, cohort_files, write_vcf_and_bcf};
use crate::filters::FailedFilters;
use crate::reader::bgzf::{EOF_BLOCK, TRAILER_LEN, compress};
use crate::score::types::ScoreFiles;
use crate::score::blocks::BlockPartition;
use crate::score::unmatched::{Coverage, Lost, Rows, Strands, Unusable};
use std::path::{Path, PathBuf};

/// The VCF of `records`, each written `chromosome position REF ALT FORMAT` and the calls of P1, P2 and
/// so on. A position may go on with `-` and the END of a block, and then with `!` and the FILTER.
fn vcf(records: &[&str]) -> String {
    let records: Vec<Vec<&str>> = records.iter().map(|record| record.split(' ').collect()).collect();
    let mut text = String::from("##fileformat=VCFv4.2\n");
    for contig in ["1", "2", "X", "Y", "MT"] {
        text += &format!("##contig=<ID={contig}>\n");
    }
    text += "##INFO=<ID=END,Number=1,Type=Integer,Description=\"End of the block\">\n";
    text += "##FILTER=<ID=q10,Description=\"Quality\">\n##FILTER=<ID=s50,Description=\"Samples\">\n";
    for (key, number, kind) in [
        ("GT", "1", "String"),
        ("DS", "A", "Float"),
        ("GP", "G", "Float"),
        ("AD", "R", "Integer"),
        ("PL", "G", "Integer"),
        ("DP", "1", "Integer"),
        ("GQ", "1", "Integer"),
        ("RGQ", "1", "Integer"),
        ("MIN_DP", "1", "Integer"),
    ] {
        if records.iter().any(|fields| fields[4].split(':').any(|listed| listed == key)) {
            text += &format!("##FORMAT=<ID={key},Number={number},Type={kind},Description=\"{key}\">\n");
        }
    }
    text += "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT";
    (1..=records[0].len() - 5).for_each(|person| text += &format!("\tP{person}"));
    for fields in &records {
        let (place, filter) = fields[1].split_once('!').unwrap_or((fields[1], "PASS"));
        let (start, info) = match place.split_once('-') {
            Some((start, end)) => (start, format!("END={end}")),
            None => (place, ".".to_string()),
        };
        let calls = fields[4..].join("\t");
        text += &format!("\n{}\t{start}\t.\t{}\t{}\t.\t{filter}\t{info}\t{calls}", fields[0], fields[2], fields[3]);
    }
    text + "\n"
}

/// Scores `source` with `table`: the names of the scores, and after each `; ` a variant, its effect
/// allele, its other allele and its weights.
fn scores(mut source: VariantCalls, table: &str, options: &Options<'_>) -> Result<Scored, String> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scores.tsv");
    let table = format!("variant_id effect_allele other_allele {}\n", table.replace("; ", "\n"));
    std::fs::write(&path, table.replace(' ', "\t")).unwrap();
    score(&mut source, &ScoreFiles::new(&[path]), options).map_err(|error| error.to_string())
}

fn scores_of(path: &Path, table: &str) -> Result<Scored, String> {
    scores(VariantCalls::open(path).map_err(|error| error.to_string())?, table, &Options::default())
}

/// The variants of each column, and person by person each column's missing variants and its sum.
fn numbers(scored: &Scored) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let columns = scored.columns.len();
    let sums = (0..scored.people.len() * columns).map(|cell| scored.sum(cell / columns, cell % columns));
    (scored.variants.clone(), scored.missing.clone(), sums.collect())
}

/// The scores, and the lines of the report of unmatched rows with spaces between their columns.
fn reported(source: VariantCalls, table: &str) -> (Scored, String) {
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("report.tsv");
    let scored = scores(source, table, &Options { unmatched_report: Some(&report), ..Options::default() }).unwrap();
    let text = std::fs::read_to_string(&report).unwrap();
    let columns = "#score\tvariant_id\teffect_allele\tother_allele\treason\talleles_seen\n";
    (scored, text.strip_prefix(columns).expect("the column names").replace('\t', " "))
}

/// A FASTA file of chromosome 1 and one of chromosome 2 of 700 T, but for the `bases` on 1.
fn genome(dir: &Path, bases: &[(usize, u8)]) -> PathBuf {
    let mut first = vec![b'T'; 700];
    bases.iter().for_each(|&(position, base)| first[position - 1] = base);
    let path = dir.join("genome.fa");
    std::fs::write(&path, format!(">chr1\n{}\n>chr2\n{}\n", String::from_utf8(first).unwrap(), "T".repeat(700))).unwrap();
    path
}

/// Each case is the records of a file, a score table, the variants of a score, and person by person
/// the missing variants and the sums, all from a plain VCF, a BGZF VCF and a BCF. An empty table is a
/// score of the ALT G and one of the REF A at the first record.
#[test]
fn people_score_the_copies_that_their_records_give() {
    // Two people with a split locus and one of two ALTs.
    let loci = [
        "1 100 A G GT 0/1 1/1",
        "1 200 C T GT 1/1 0/0",
        "1 300 A C GT 0/1 0/0",
        "1 300 A T GT 0/0 0/1",
        "1 400 C G,T GT 0/2 1/2",
        "1 500 A G GT 0/0 0/1",
    ];
    let nobody = "S; 1:100 A G 1; 1:200 C T 10; 1:300 G . 100; 1:400 C T 1000; 1:500 G A 0.5; 1:500 A C 10000";
    // Three ALTs whose dosages pass two copies in all, by rounding or by more.
    let (g, t, c) = (
        "1 100 A G GT:DS 0/1:1.51 0/1:1.52 0/1:1.2 0/1:2 0/1:2.01",
        "1 100 A T GT:DS 0/1:0.50 0/1:0.50 0/1:0.5 0/1:1 0/1:0",
        "1 100 A C GT:DS 0/1:0 0/1:0 0/1:0 0/1:0 0/1:0",
    );
    let g_t = "1 100 A G,T GT:DS 0/1:1.51,0.50 0/1:1.52,0.50 0/1:1.2,0.5 0/1:2,1 0/1:2.01,0";
    let g_t_c = "1 100 A G,T,C GT:DS 0/1:1.51,0.50,0 0/1:1.52,0.50,0 0/1:1.2,0.5,0 0/1:2,1,0 0/1:2.01,0,0";
    let (passed, rest) = ([0, 1, 0, 1, 1], [0.0, 0.0, 0.3, 0.0, 0.0]);
    // One variant measured twice.
    let measured = "1 100 A G GT:DS 0|1:0.9 0|0:0.1";
    let agreeing = "1 100 A G GT:DS 0|1:0.90 .|.:.";
    let disagreeing = "1 100 A G GT:DS 1|1:1.8 0|0:0.1";
    let other = "1 200 C T GT:DS 0|1:1 1|1:2";

    let cases: &[(&[&str], &str, u32, &[u32], &[f64])] = &[
        // Every ALT leaves the REF, in each way to write a call.
        (&["1 100 A G,T GT 0/1 0/2 1/2"], "", 1, &[0; 6], &[1.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
        (&["1 100 A G,T GT:DS 0/1:0.9,0.2 0/2:0.1,1.1 1/2:0.8,1.2"], "", 1, &[0; 6], &[0.9, 0.9, 0.1, 0.8, 0.8, 0.0]),
        (&["1 100 A G,T GT:GP 0/1:0,1,0,0,0,0 0/2:0,0,0,1,0,0 1/2:0,0,0,0,1,0"], "", 1, &[0; 6], &[1.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
        (&["1 100 A G,T GP 0,1,0,0,0,0 0,0,0,1,0,0 0,0,0,0,1,0"], "", 1, &[0; 6], &[1.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
        // A call of one allele is two copies of it.
        (&["1 100 A G,T GT 0 1 2"], "", 1, &[0; 6], &[0.0, 2.0, 2.0, 0.0, 0.0, 0.0]),
        (&["1 100 A G,T GT:GP 0:1,0,0 1:0,1,0 2:0,0,1"], "", 1, &[0; 6], &[0.0, 2.0, 2.0, 0.0, 0.0, 0.0]),
        (&["1 100 A G,T GP 1,0,0 0,1,0 0,0,1"], "", 1, &[0; 6], &[0.0, 2.0, 2.0, 0.0, 0.0, 0.0]),
        // A record of several ALTs is those it splits into.
        (&["1 100 A G,T GT 0/1 0/2 1/2"], "S; 1:100 G A 1; 1:100 T A 10", 2, &[0; 3], &[1.0, 10.0, 11.0]),
        (&["1 100 A G GT 0/1 0/0 1/0", "1 100 A T GT 0/0 0/1 0/1"], "S; 1:100 G A 1; 1:100 T A 10", 2, &[0; 3], &[1.0, 10.0, 11.0]),
        (&["1 100 A G,T GT:DS 0/1:1,0 1/2:0.9,1.1 2/2:0,2 ./.:.,."], "", 1, &[0, 0, 0, 0, 0, 0, 1, 1], &[1.0, 1.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0]),
        (
            &["1 100 A G GT:DS 0/1:1 1/0:0.9 0/0:0 ./.:.", "1 100 A T GT:DS 0/0:0 0/1:1.1 1/1:2 ./.:."],
            "",
            1,
            &[0, 0, 0, 0, 0, 0, 1, 1],
            &[1.0, 1.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (&[g_t_c], "S; 1:100 A G 1", 1, &passed, &rest),
        (&[g, t, c], "S; 1:100 A G 1", 1, &passed, &rest),
        (&[g_t, c], "S; 1:100 A G 1", 1, &passed, &rest),
        (&[c, g_t], "S; 1:100 A G 1", 1, &passed, &rest),
        // More than two copies are none of either allele, unless rounding made them.
        (&["1 100 A G GT 0/1 0/1/1 1 0/0/."], "", 1, &[0, 0, 1, 1, 0, 0, 1, 1], &[1.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]),
        (&["1 100 A G GT:DS 0/1:0.9 0/1/1:0.9 0/1:2.5 0/1:2.000001"], "", 1, &[0, 0, 1, 1, 1, 1, 0, 0], &[0.9, 1.1, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]),
        (&["1 100 A G DS 1 2.01 50 2.000001"], "", 1, &[0, 0, 1, 1, 1, 1, 0, 0], &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]),
        // A GT of "." is a missing call of two copies here, and of one on a man's X, as plink2 writes
        // his dosage there when it is near no call. Beside a GP the number of values tells them apart.
        (&["1 100 A G GT:DS .:1.4 .:2.4 1:0.7 ./.:1.4"], "", 1, &[0, 0, 1, 1, 0, 0, 0, 0], &[1.4, 0.6, 0.0, 0.0, 1.4, 0.6, 1.4, 0.6]),
        (&["X 5000100 A G GT 1 0 0/1"], "", 1, &[0; 6], &[2.0, 0.0, 0.0, 2.0, 1.0, 1.0]),
        (&["X 5000100 A G GT:DS .:0.8 1:1 ./.:0.8"], "", 1, &[0; 6], &[1.6, 0.4, 2.0, 0.0, 0.8, 1.2]),
        (&["X 1000100 A G GT:DS .:0.8 0/1:1 ./.:0.8"], "", 1, &[0; 6], &[0.8, 1.2, 1.0, 1.0, 0.8, 1.2]),
        (&["X 5000100 A G GT:GP .:0.2,0.8 1:0,1 .:0.25,0.5,0.25"], "", 1, &[0; 6], &[1.6, 0.4, 2.0, 0.0, 1.0, 1.0]),
        // Two copies of Y or MT count as one.
        (&["Y 15000000 A G GT 1 0 1/1"], "", 1, &[0; 6], &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0]),
        (&["Y 15000000 A G GT:DS 1:0.9 0:0 1/1:1.5"], "", 1, &[0; 6], &[0.9, 0.1, 0.0, 1.0, 0.75, 0.25]),
        (&["MT 100 A G GT 1 0/1 0"], "", 1, &[0; 6], &[1.0, 0.0, 0.5, 0.5, 0.0, 1.0]),
        // Without a GT, a DS may count a man's copies on X or Y to one or to two.
        (
            &["1 100 A G DS 1.5 0.5", "X 1000100 A G DS 1.5 0.5", "X 5000100 A G DS 1.5 0.5", "X 5000200 A G DS 1.5 0.5", "Y 15000000 A G DS 1.5 0.5"],
            "S; 1:100 G A 1; X:1000100 G A 10; X:5000100 G A 100; X:5000200 A G 100; Y:15000000 G A 100",
            5,
            &[3, 3],
            &[16.5, 5.5],
        ),
        // Records that repeat a variant give the dose they agree on.
        (&[measured, agreeing, other], "S; 1:100 G A 0.5; 1:200 T C 1", 2, &[0, 0], &[1.45, 2.05]),
        (&[measured, agreeing, other], "S; 1:100 A G 0.5; 1:200 T C 1", 2, &[0, 0], &[1.55, 2.95]),
        (&[measured, disagreeing, other], "S; 1:100 G A 0.5; 1:100 A G 1; 1:200 T C 1", 2, &[1, 0], &[1.0, 3.95]),
        // An other allele that is unknown or one of several is the one there, and a row that fits no
        // allele, or no pair, is left out.
        (&loci, "S; 1:100 A G 0.5; 1:200 T C -0.25; 1:300 A C 9; 1:400 T C 2; 1:500 A G 0.125", 5, &[0, 0], &[11.25, 11.125]),
        (&loci, "S; 1:100 A . 0.5; 1:200 T . -0.25; 1:300 A . 9; 1:400 T C/G 2; 1:500 A G,T 0.125; 1:600 A . 7", 5, &[0, 0], &[11.25, 11.125]),
        (&loci, "S; 1:100 CC . 1; 1:300 A . 1; 1:400 T A/G 1; 1:500 A G 1", 2, &[0, 0], &[3.0, 2.0]),
        // A record without an ALT is one of an ALT that nobody carries.
        (
            &["1 100 A G GT 0/0 0|0 ./.", "1 200 C T GT:DS 0/0:0 0/0:. ./.:.", "1 300 G A GT:GP 0/0:1,0,0 0/0:. ./.:.", "1 400 T C DS 0 0 .", "1 500 A G,C GT 0/0 0/0 ./."],
            nobody,
            6,
            &[0, 0, 6],
            &[20_222.0, 20_222.0, 0.0],
        ),
        (
            &["1 100 A . GT 0/0 0|0 ./.", "1 200 C . GT:DS 0/0:0 0/0:. ./.:.", "1 300 G . GT:GP 0/0:1 0/0:. ./.:.", "1 400 T . DS 0 0 .", "1 500 A . GT 0/0 0/0 ./."],
            nobody,
            6,
            &[0, 0, 6],
            &[20_222.0, 20_222.0, 0.0],
        ),
        // Weights that cancel leave their variant in the count.
        (&["1 100 A G GT 0/1 ./."], "S; 1:100 G A 1; 1:100 G A -1", 1, &[0, 1], &[0.0, 0.0]),
    ];
    let dir = tempfile::tempdir().unwrap();
    for &(records, table, variants, missing, sums) in cases {
        let mut table = table.to_string();
        if table.is_empty() {
            let site: Vec<&str> = records[0].split(' ').take(2).collect();
            let site = site.join(":");
            table = format!("OfG OfREF; {site} G A 1 ; {site} A G  1");
        }
        for path in cohort_files(dir.path(), &vcf(records)) {
            let scored = scores_of(&path, &table).unwrap_or_else(|error| panic!("{records:?}, {path:?}: {error}"));
            let expected = (vec![variants; scored.columns.len()], missing.to_vec(), sums.to_vec());
            assert_eq!(numbers(&scored), expected, "{records:?}, {table}, {path:?}");
        }
    }
}

/// Values that tell another scale than copies or probabilities stop the run at their record.
#[test]
fn a_file_on_another_scale_is_refused_with_its_first_record() {
    let dir = tempfile::tempdir().unwrap();
    let of_one = "X:5000100: a genotype of one allele has a DS of more than one copy";
    for (record, reason) in [
        ("X 5000100 A G GT:DS 0/1:1 1:1.9", of_one),
        ("X 5000100 A G GT:DS 0/1:1 .:1.4", of_one),
        ("X 5000100 A G GT:GP 0/1:0,1,0 0/1:30,0,40", "X:5000100: a GP value is more than 1"),
    ] {
        for path in cohort_files(dir.path(), &vcf(&[record])) {
            let error = scores_of(&path, "S; X:5000100 G A 1").err().expect("a file on another scale");
            assert!(error.contains(reason), "{record}, {path:?}: {error}");
        }
    }
}

/// The people of a keep file score alone, by rows that name either allele of a variant.
#[test]
fn a_keep_file_picks_the_people() {
    let dir = tempfile::tempdir().unwrap();
    let keep = dir.path().join("keep.txt");
    std::fs::write(&keep, "P4\nP2\n").unwrap();
    for path in cohort_files(dir.path(), &vcf(&["1 100 A G GT 0/0 0/1 1/1 ./.", "1 200 C T GT 1/1 0/1 0/0 0/0"])) {
        let options = Options { keep: Some(&keep), ..Options::default() };
        let table = "S; 1:100 G A 0.5; 1:100 A G 1; 1:200 C T 1";
        let scored = scores(VariantCalls::open(&path).unwrap(), table, &options).unwrap();
        assert_eq!(scored.people, ["P2", "P4"]);
        assert_eq!(numbers(&scored), (vec![2], vec![0, 1], vec![2.5, 2.0]), "{path:?}");
    }
}

/// The rows inside a gVCF's blocks are scored with the genome it was called on, and reported without
/// it. A position with a record of its own is scored by that.
#[test]
fn rows_inside_a_block_are_scored_with_the_genome_and_reported_without_it() {
    let dir = tempfile::tempdir().unwrap();
    let text = vcf(&[
        "1 100-199 A <NON_REF> GT 0/0",
        "1 150 C T,<NON_REF> GT 0/1",
        "1 200 G A,<NON_REF> GT 1/1",
        "1 201-300 T <*> GT 0/0",
        "2 100 A . GT 0/0",
        // Nobody has reads here.
        "2 200-210 T <NON_REF> GT:DP 0/0:0",
    ]);
    let table = "S; 1:100 A G 1; 1:120 C T 2; 1:150 T C 4; 1:199 G A 8; 1:200 G A 16; 1:300 G A 32; 1:301 G A 64; \
                 2:100 A C 128; 2:120 A C 256; 2:205 T A 512";
    let bases = [(100, b'A'), (120, b'C'), (150, b'C'), (199, b'G'), (200, b'G'), (300, b'G'), (301, b'G')];
    let genome = genome(dir.path(), &bases);
    for path in cohort_files(dir.path(), &text) {
        let open = || VariantCalls::open(&path).unwrap();
        let (scored, report) = reported(open(), table);
        assert_eq!(numbers(&scored), (vec![4], vec![0], vec![262.0]), "{path:?}");
        assert_eq!(
            report,
            "S 1:120 C T in_reference_block .\nS 1:199 G A in_reference_block .\nS 1:300 G A in_reference_block .\n\
             S 1:301 G A no_variant_at_position .\nS 2:120 A C no_variant_at_position .\nS 2:205 T A in_reference_block .\n",
            "{path:?}"
        );
        let (scored, report) = reported(open().with_reference(&genome).unwrap(), table);
        assert_eq!(numbers(&scored), (vec![8], vec![1], vec![346.0]), "{path:?}");
        let absent = "S 1:301 G A no_variant_at_position .\nS 2:120 A C no_variant_at_position .\n";
        assert_eq!(report, absent, "{path:?}");
    }
}

/// Three people whose calls differ inside the same blocks: with reads, without any, and not called.
/// Each scores alike alone and among the others, at any number of threads, and wherever the
/// compressed file is cut. A block says nothing of an insertion or a deletion inside it.
#[test]
fn people_with_different_calls_in_a_block_score_as_they_do_alone() {
    let dir = tempfile::tempdir().unwrap();
    let text = vcf(&[
        "1 90-199 T <NON_REF> GT:DP:GQ:MIN_DP 0/0:30:81:27 0/0:0:0:0 ./.:.:.:.",
        "1 200 T C,<NON_REF> GT 0/1 0/0 1/1",
        "1 201-400 T <NON_REF> GT:DP 0/0:9 0/0:9 0/0:0",
    ]);
    let mut paths = cohort_files(dir.path(), &text).to_vec();
    let binary = bcf_bytes(&text);
    for block_len in [1, 7, 100] {
        for (kind, bytes) in [("vcf.gz", text.as_bytes()), ("bcf", &binary[..])] {
            paths.push(dir.path().join(format!("cut{block_len}.{kind}")));
            std::fs::write(paths.last().unwrap(), compress(bytes, block_len)).unwrap();
        }
    }
    let table = "S; 1:100 C CAT 1; 1:100 CA C 2; 1:101 A G 4; 1:150 C T 8; 1:199 T G 16; 1:200 C T 32; 1:201 T A 64; 1:300 G T 128";
    let genome = genome(dir.path(), &[(100, b'C'), (101, b'A'), (102, b'G'), (150, b'C')]);
    let open = |path: &Path| VariantCalls::open(path).unwrap().with_reference(&genome).unwrap();
    // P1 has every reference call, P2 none in the first block, P3 none in either.
    let (missing, sums) = ([0, 3, 5], [216.0, 128.0, 64.0]);
    for path in &paths {
        for threads in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let (scored, report) = pool.install(|| reported(open(path), table));
            assert_eq!(numbers(&scored), (vec![6], missing.to_vec(), sums.to_vec()), "{path:?}, {threads} threads");
            assert_eq!(report, "S 1:100 C CAT no_allele_pair ./C\nS 1:100 CA C no_allele_pair ./C\n", "{path:?}");
            for person in 0..3 {
                let keep = dir.path().join("keep.txt");
                std::fs::write(&keep, format!("P{}\n", person + 1)).unwrap();
                let options = Options { keep: Some(&keep), ..Options::default() };
                let scored = pool.install(|| scores(open(path), table, &options)).unwrap();
                assert_eq!(numbers(&scored), (vec![6], vec![missing[person]], vec![sums[person]]), "{path:?}, {person}");
            }
        }
    }
}

/// A reference call says nothing where the file gives no data for it: 0 for the depth or, in a record
/// that names no ALT, for the fewest reads or the genotype quality. A field that is not there decides
/// nothing.
#[test]
fn reference_calls_without_data_are_missing() {
    let dir = tempfile::tempdir().unwrap();
    let text = vcf(&[
        "1 100-199 A <NON_REF> GT:DP:GQ:MIN_DP:PL 0/0:0:0:0:0,0,0 0/0:30:81:27:0,81,1215 0/0:7:0:5:0,0,200",
        "1 200 C . GT:AD:DP:RGQ 0/0:0:0:0 0/0:9:9:27 0/0:7:7:0",
        "1 300 G <*> GT:DP ./.:5 0/0:4 0/0:.",
        "1 400 T C,<NON_REF> GT:DP:GQ 0/0:0:0 0/0:12:30 0/0:5:0",
        "1 500 A <NON_REF> GT:GQ:MIN_DP 0/0:12:0 0/0:.:. 0/0:12:3",
        "1 600-650 A <NON_REF> GT 0/0 0/0 0/0",
        "X 5000000-5000100 C <NON_REF> GT:DP:GQ 0:0:0 0/0:9:30 0:9:0",
        "X 6000000-6000100 C <NON_REF> GT:DP:GQ 0:9:40 0/0:9:40 0:8:30",
    ]);
    let table = "S; 1:100 A G 1; 1:200 C T 10; 1:300 G A 100; 1:400 T C 1000; 1:500 A G 10000; 1:600 A G 100000; \
                 X:5000000 C T 1000000; X:6000000 C T 10000000";
    for path in cohort_files(dir.path(), &text) {
        let scored = scores_of(&path, table).unwrap();
        let expected = (vec![8], vec![6, 0, 3], vec![20_200_000.0, 22_222_222.0, 20_222_200.0]);
        assert_eq!(numbers(&scored), expected, "{path:?}");
    }
}

/// The calls of a record that failed a filter count like any others, or are missing when the source is
/// asked for that: its GT, its DS and its GP, and in all of a block. The run tells how many sites that
/// were scored failed which.
#[test]
fn calls_that_failed_a_filter_count_or_are_missing() {
    let dir = tempfile::tempdir().unwrap();
    let text = vcf(&[
        "1 100 A G GT 0/1 1/1",
        "1 200!. A G GT 0/1 1/1",
        "1 300!q10 A G GT:DS:GP 0/1:0.5:0.5,0.5,0 1/1:2:0,0,1",
        "1 400!q10;s50 A G GT 0/1 1/1",
        "1 450!q10 A G GT 0/1 1/1",
        "1 500-520!s50 A <NON_REF> GT 0/0 0/0",
    ]);
    let table = "S; 1:100 G A 1; 1:200 G A 10; 1:300 G A 100; 1:400 G A 1000; 1:500 A G 10000; 1:510 T G 100000";
    let genome = genome(dir.path(), &[(500, b'A')]);
    let mut failed = FailedFilters::default();
    ["q10", "q10;s50", "s50", "s50"].iter().for_each(|filters| failed.add(filters));
    for path in cohort_files(dir.path(), &text) {
        let open = || VariantCalls::open(&path).unwrap().with_reference(&genome).unwrap();
        for (source, missing, sums) in [
            (open(), [0, 0], [221_061.0, 222_222.0]),
            (open().failed_calls_missing(true), [4, 4], [11.0, 22.0]),
        ] {
            let scored = scores(source, table, &Options::default()).unwrap();
            assert_eq!(numbers(&scored), (vec![6], missing.to_vec(), sums.to_vec()), "{path:?}");
            assert_eq!(scored.failed_filters, failed, "{path:?}");
        }
    }
}

/// A score row whose alleles are those of two variants, a pair written with REF and ALT swapped between
/// records or an ALT that one record lists twice, is left out and reported, and the rest counts.
#[test]
fn a_row_naming_alleles_that_records_swap_is_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let first = "1 100 A G GT:DS 0|1:0.9 0|0:0.1";
    let swapped = "1 100 G A GT:DS 1|1:1.8 0|1:1.2";
    let other = "1 200 C T GT:DS 0|1:1 1|1:2";
    for (records, effect_only, seen) in [
        (&[first, swapped, other][..], "", "A/G,A/G"),
        (&[first, "1 100 G A,T GT:DS 1|2:1,1 0|1:1,0", other][..], "", "A/G,A/G,G/T"),
        (&[first, swapped, other][..], "1:100 TT . 2; ", "A/G,A/G"),
        (&["1 100 A G,G GT:DS 0|1:0.9,0 0|0:0.1,0", other][..], "", "A/G,A/G"),
    ] {
        let absent = if effect_only.is_empty() { "" } else { "S 1:100 TT . no_allele_pair A/G,A/G\n" };
        for path in cohort_files(dir.path(), &vcf(records)) {
            let table = format!("S; 1:100 G A 0.5; {effect_only}1:200 T C 1");
            let (scored, report) = reported(VariantCalls::open(&path).unwrap(), &table);
            assert_eq!(numbers(&scored), (vec![1], vec![0, 0], vec![1.0, 2.0]), "{records:?}, {path:?}");
            assert_eq!(report, format!("S 1:100 G A several_alleles {seen}\n{absent}"), "{records:?}, {path:?}");
        }
    }
}

/// 3,000 records on each of two chromosomes, with a deletion that spans several index windows ahead of
/// every scored position, and a score of ten of them.
fn sorted_cohort() -> (String, String) {
    let (mut records, mut table) = (Vec::new(), String::from("S"));
    for chromosome in ["2", "X"] {
        for record in 0..3_000 {
            let position = 1_000 + 700 * record;
            let reference = if record % 600 == 299 { "A".repeat(40_000) } else { "A".to_string() };
            let calls = [0, 3, 6].map(|person| ["0/0", "0/1", "1/1", "./.", "1|0"][(record * 7 + person) % 5]);
            records.push(format!("{chromosome} {position} {reference} G GT {}", calls.join(" ")));
            if record % 600 == 300 {
                table += &format!("; {chromosome}:{position} G A 0.{}", record + 1);
            }
        }
    }
    (vcf(&records.iter().map(String::as_str).collect::<Vec<_>>()), table)
}

/// A file scores alike in any packing: plain, in BGZF blocks of any size, as gzip, and as blocks that a
/// gzip member follows. Damaged and cut ones are refused.
#[test]
fn a_file_scores_alike_in_any_packing_and_never_when_damaged() {
    let dir = tempfile::tempdir().unwrap();
    let (text, table) = sorted_cohort();
    let gzip = |bytes: &[u8]| {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, bytes).unwrap();
        encoder.finish().unwrap()
    };
    // Blocks that no end-of-file block closes.
    let blocks = |bytes: &[u8], len: usize| {
        let mut blocks = compress(bytes, len);
        blocks.truncate(blocks.len() - EOF_BLOCK.len());
        blocks
    };
    let plain = dir.path().join("plain.vcf");
    std::fs::write(&plain, &text).unwrap();
    let expected = numbers(&scores_of(&plain, &table).unwrap());
    assert_eq!(expected.0, [10]);
    let binary = bcf_bytes(&text);
    for (kind, bytes) in [("vcf.gz", text.as_bytes()), ("bcf", &binary[..])] {
        let path = dir.path().join(format!("packed.{kind}"));
        let (start, end) = bytes.split_at(bytes.len() / 2);
        let mixed = [blocks(start, 977), gzip(end)].concat();
        for (how, packed) in [("plain", bytes.to_vec()), ("small", compress(bytes, 977)), ("large", compress(bytes, 65_000)), ("gzip", gzip(bytes)), ("mixed", mixed)] {
            std::fs::write(&path, packed).unwrap();
            assert_eq!(numbers(&scores_of(&path, &table).unwrap()), expected, "{kind}, {how}");
        }
        let mut altered = blocks(start, 977);
        let crc = altered.len() - TRAILER_LEN;
        altered[crc] ^= 1;
        altered.extend(compress(end, 977));
        let whole = compress(bytes, 977);
        for (how, damaged) in [("altered", &altered[..]), ("cut", &whole[..whole.len() - 100])] {
            std::fs::write(&path, damaged).unwrap();
            assert!(scores_of(&path, &table).is_err(), "{kind}, {how}");
        }
    }
    // Text that ends inside a line, whose record no score names.
    std::fs::write(&plain, format!("{text}X\t9999999\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\t0")).unwrap();
    let refused = scores_of(&plain, &table).err().expect("a cut line");
    assert!(refused.contains("truncated"), "{refused}");
}

/// `text` as BGZF VCF and BCF files with their indexes: the name, the end of the index's name, the file
/// and the index.
fn indexed(text: &str) -> [(&'static str, &'static str, Vec<u8>, Vec<u8>); 3] {
    use crate::reader::index::tests::{index_bcf, index_vcf};

    const BLOCK: usize = 2_000;
    let binary = bcf_bytes(text);
    let (vcf, bcf) = (compress(text.as_bytes(), BLOCK), compress(&binary, BLOCK));
    let (tbi, csi) = (index_vcf(text, &vcf, BLOCK, None), index_vcf(text, &vcf, BLOCK, Some((14, 5))));
    let of_bcf = index_bcf(&binary, &bcf, BLOCK);
    [("a.vcf.gz", "tbi", vcf.clone(), tbi), ("b.vcf.gz", "csi", vcf, csi), ("c.bcf", "csi", bcf, of_bcf)]
}

/// `file` with its last block of data damaged.
fn damaged(mut file: Vec<u8>) -> Vec<u8> {
    let crc = file.len() - EOF_BLOCK.len() - TRAILER_LEN;
    file[crc] ^= 1;
    file
}

/// A file with an index scores as the same file without one does, from the blocks its index gives
/// alone: a damaged block elsewhere is not read. An index of other data is not used, and a file cut
/// between two blocks is refused with its index as without it.
#[test]
fn an_index_leaves_scores_as_they_are_and_unscored_blocks_unread() {
    let dir = tempfile::tempdir().unwrap();
    let (text, table) = sorted_cohort();
    let plain = dir.path().join("plain.vcf");
    std::fs::write(&plain, &text).unwrap();
    let expected = numbers(&scores_of(&plain, &table).unwrap());
    let short = "##fileformat=VCFv4.2\n2\t5\t.\tA\tC\n";
    let of_other = crate::reader::index::tests::index_vcf(short, &compress(short.as_bytes(), 100), 100, Some((14, 5)));
    for (name, extension, file, index) in indexed(&text) {
        let path = dir.path().join(name);
        let index_path = dir.path().join(format!("{name}.{extension}"));
        // The last block of data holds no scored record.
        std::fs::write(&path, damaged(file.clone())).unwrap();
        assert!(scores_of(&path, &table).is_err(), "{name}: read whole, the damage is met");
        std::fs::write(&index_path, &index).unwrap();
        assert_eq!(numbers(&scores_of(&path, &table).unwrap()), expected, "{name}");

        // Cut between two blocks, the file no longer ends where its index says.
        std::fs::write(&path, &file[..file.len() - EOF_BLOCK.len()]).unwrap();
        let refused = scores_of(&path, &table).err().expect("a cut file");
        assert!(refused.contains("truncated") && refused.contains(name), "{refused}");

        // An index of a shorter file says nothing of what follows it.
        std::fs::write(&path, &file).unwrap();
        std::fs::write(&index_path, &of_other).unwrap();
        assert_eq!(numbers(&scores_of(&path, &table).unwrap()), expected, "{name}");
    }
}

/// A gVCF's block that starts index windows ahead of a scored position inside it is found through the
/// index, also when a shorter one starts and ends inside it, in a file whose last block, damaged here,
/// is then not read.
#[test]
fn an_index_leads_to_the_blocks_around_scored_positions() {
    let dir = tempfile::tempdir().unwrap();
    let (mut records, mut table, mut hidden) = (Vec::new(), String::from("S; 1:1 A C 1"), String::new());
    let mut start = 1;
    for block in 0..3_000 {
        let end = start + [20, 900, 40_000, 3, 200_000][block % 5];
        records.push(format!("1 {start}-{end} A <NON_REF> GT 0/0"));
        if end - start >= 40_000 {
            records.push(format!("1 {}-{} A <NON_REF> GT 0/0", start + 100, start + 200));
        }
        if matches!(block % 700, 2 | 304) {
            table += &format!("; 1:{end} G A 1");
            hidden += &format!("S 1:{end} G A in_reference_block .\n");
        }
        start = end + 1;
    }
    let text = vcf(&records.iter().map(String::as_str).collect::<Vec<_>>());
    for (name, extension, file, index) in indexed(&text) {
        let path = dir.path().join(name);
        std::fs::write(&path, damaged(file)).unwrap();
        std::fs::write(dir.path().join(format!("{name}.{extension}")), index).unwrap();
        let (scored, report) = reported(VariantCalls::open(&path).unwrap(), &table);
        assert_eq!(numbers(&scored), (vec![1], vec![0], vec![2.0]), "{name}");
        assert_eq!(report, hidden, "{name}");
    }
}

/// The files of a directory score as one file of their records does, and those that do not list the
/// same people are refused.
#[test]
fn a_directory_of_parts_scores_as_one_file() {
    let dir = tempfile::tempdir().unwrap();
    let (text, table) = sorted_cohort();
    let (whole, _) = write_vcf_and_bcf(dir.path(), "whole", &text);
    let second = text.find("\nX\t").expect("the second chromosome") + 1;
    let header = &text[..text.find("\n2\t").expect("a record") + 1];
    let parts = dir.path().join("parts");
    std::fs::create_dir(&parts).unwrap();
    std::fs::write(parts.join("cohort.chr2.vcf.gz"), compress(text[..second].as_bytes(), 3_000)).unwrap();
    let last = parts.join("cohort.chrX.vcf");
    std::fs::write(&last, format!("{header}{}", &text[second..])).unwrap();
    assert_eq!(numbers(&scores_of(&parts, &table).unwrap()), numbers(&scores_of(&whole, &table).unwrap()));

    let renamed = header.replace("\tP1\tP2", "\tP2\tP1");
    std::fs::write(&last, format!("{renamed}{}", &text[second..])).unwrap();
    let refused = scores_of(&parts, &table).err().expect("other people");
    assert!(refused.contains("does not list the samples"), "{refused}");
}

/// The account of matched rows takes a row's weight as its file gives it, though a dominant one is
/// held as two halves. On MT a recessive row counts the one copy there is.
#[test]
fn a_row_has_its_whole_weight_in_the_account() {
    let dir = tempfile::tempdir().unwrap();
    let (cohort, table) = (dir.path().join("cohort.vcf"), dir.path().join("scores.txt"));
    std::fs::write(&cohort, vcf(&["1 100 C T GT 0/1", "MT 100 C T GT 1"])).unwrap();
    let columns = "effect_allele\tother_allele\teffect_weight\tchr_name\tchr_position\tis_dominant\tis_recessive";
    let rows = "T\tC\t2\t1\t100\tTRUE\tFALSE\nT\tC\t4\tMT\t100\tFALSE\tTRUE\n\
                T\tC\t3\t1\t200\tFALSE\tFALSE\nT\tC\t8\tY\t100\tFALSE\tTRUE\n";
    std::fs::write(&table, format!("#pgs_id=P\n{columns}\n{rows}")).unwrap();
    let mut source = VariantCalls::open(&cohort).unwrap();
    let scored = score(&mut source, &ScoreFiles::new(&[table]), &Options::default()).unwrap();
    assert_eq!(numbers(&scored), (vec![2], vec![0], vec![6.0]));
    let rows = |count, weight| vec![Rows { count, weight }];
    let strands = vec![Strands { written: 2, ..Strands::default() }];
    let (lost, unusable) = (vec![Lost::default()], vec![Unusable::default()]);
    let whole = Coverage { variants: vec![2], all: rows(4, 17.0), matched: rows(2, 6.0), strands, lost, unusable, lost_before: vec![None] };
    assert_eq!(scored.coverage, whole);
}

/// A row counts alike on either strand. An A/T row fits on both, and is read as most of its score's other
/// rows are: as written, turned, or not at all where they are divided. A row that names no other allele is
/// left out there too if it does not fit as written. A score beside it keeps its sums.
#[test]
fn rows_count_on_either_strand_and_tell_that_of_an_a_t_row() {
    let dir = tempfile::tempdir().unwrap();
    let records = [
        "1 100 A G GT 0/1 1/1",
        "1 200 C T GT 1/1 0/0",
        "1 300 G T GT 0/1 ./.",
        "1 400 C A GT 0/0 0/1",
        "1 500 A T GT 0/1 1/1",
    ];
    let rows = [
        ["1:100 G A 1", "1:100 C T 1"],
        ["1:200 T . 10", "1:200 A . 10"],
        ["1:300 T G 100", "1:300 A C 100"],
        ["1:400 A C/T 1000", "1:400 T G/A 1000"],
    ];
    let write = |name: &str, turned: usize| {
        let rows = rows.iter().enumerate().map(|(index, row)| row[usize::from(index < turned)]);
        let text = format!("variant_id effect_allele other_allele {name}\n{}\n1:500 T A 10000\n", rows.collect::<Vec<_>>().join("\n"));
        let path = dir.path().join(format!("{name}.tsv"));
        std::fs::write(&path, text.replace(' ', "\t")).unwrap();
        path
    };
    let beside = write("BESIDE", 0);
    let blocks = BlockPartition::chromosomes();
    for path in cohort_files(dir.path(), &vcf(&records)) {
        for (turned, sums, open, of_turned) in [
            (0, [10_121.0, 21_002.0], 0, 0),
            (1, [10_121.0, 21_002.0], 0, 1),
            (2, [101.0, 1_002.0], 2, 1),
            (3, [101.0, 1_002.0], 2, 2),
            (4, [10_121.0, 1_002.0], 0, 5),
        ] {
            let tables = [beside.clone(), write("S", turned)];
            let files = ScoreFiles::new(&tables);
            let report = dir.path().join("report.tsv");
            for (blocks, unmatched_report) in [(None, None), (None, Some(&*report)), (Some(&blocks), None)] {
                let options = Options { blocks, unmatched_report, ..Options::default() };
                let scored = score(&mut VariantCalls::open(&path).unwrap(), &files, &options).unwrap();
                let per_score = scored.columns.len() / 2;
                let of = |score: usize| [0, 1].map(|person| scored.sum(person, score * per_score));
                assert_eq!(of(0), [10_121.0, 21_002.0], "{turned} {path:?}");
                assert_eq!(of(1), sums, "{turned} {path:?}");
                assert_eq!([0, 1].map(|score| scored.variants[score * per_score]), [5, 5 - open], "{turned}");
                let missing = |person: usize| [0, 1].map(|score| scored.missing[person * scored.columns.len() + score * per_score]);
                assert_eq!([missing(0), missing(1)], [[0, 0], [1, 1]], "{turned}");
                let (written, other) = (4 - turned as u64, turned as u64);
                let of_open = Rows { count: open.into(), weight: if open > 0 { 10_010.0 } else { 0.0 } };
                assert_eq!(scored.coverage.strands[1], Strands { written, other, either: 2, turned: of_turned, open: of_open });
                assert_eq!(scored.coverage.matched[1].count, 5 - u64::from(open), "{turned}");
            }
            let lines = std::fs::read_to_string(&report).unwrap();
            let both = "S\t1:200\tA\t.\tstrand_unknown\tC/T\nS\t1:500\tT\tA\tstrand_unknown\tA/T\n";
            let left_out = if open > 0 { both } else { "" };
            assert_eq!(lines.split_once('\n').unwrap().1, left_out, "{turned} {path:?}");
        }
    }
}

/// A row that names no other allele may name one that nobody here has, so it is turned only with its whole
/// score. Where the PGS Catalog looked up the other alleles and found none for it, it is turned by itself. Those
/// it found are on the strand of the genotypes: of a turned row, the effect allele alone is on the other. Such a
/// row is turned only where others show that the score has rows there: its effect allele as written is known at
/// the place, and the genotypes may be without it.
#[test]
fn a_row_without_an_other_allele_is_on_the_strand_of_its_score() {
    let dir = tempfile::tempdir().unwrap();
    let (cohort, table) = (dir.path().join("cohort.vcf"), dir.path().join("scores.txt"));
    // Nobody has a second allele at 100, and the file does not name one.
    let records = ["1 100 C . GT 0/0", "1 200 C T GT 0/1", "1 300 A G GT 0/1", "1 400 A C GT 1/1", "1 500 C T GT 1/1", "1 600 T C GT 0/1"];
    std::fs::write(&cohort, vcf(&records)).unwrap();
    let as_table = |rows: [&str; 2]| {
        let rows = [rows[0], rows[1], "1:100 G . 1000", "1:200 G . 10000"].join("\n");
        format!("variant_id effect_allele other_allele S\n{rows}\n").replace(' ', "\t")
    };
    let looked_up = "#pgs_id=S\nhm_chr\thm_pos\teffect_allele\teffect_weight\thm_inferOtherAllele\thm_source\n\
                     1\t300\tG\t10\tA/C\tENSEMBL\n1\t400\tC\t100\tA\tENSEMBL\n\
                     1\t100\tG\t1000\t\tENSEMBL\n1\t200\tG\t10000\t\tENSEMBL\n";
    let with_rare = format!("{looked_up}1\t500\tA\t0.5\tC\tENSEMBL\n1\t600\tA\t0.25\tT\tENSEMBL\n");
    let blank = "1\t100\tG\t1000\t\tENSEMBL\n1\t200\tG\t10000\t\tENSEMBL\n";
    for (text, sum, turned) in [
        (as_table(["1:300 G A 10", "1:400 C A 100"]), 210.0, 0),
        (as_table(["1:300 C T 10", "1:400 G T 100"]), 12_210.0, 4),
        (looked_up.to_string(), 12_210.0, 2),
        (looked_up.replace("\t\tENSEMBL", "\t\tAuthor-reported"), 210.0, 0),
        (with_rare.clone(), 12_211.25, 4),
        (with_rare.replace(blank, ""), 210.0, 0),
    ] {
        std::fs::write(&table, &text).unwrap();
        let mut source = VariantCalls::open(&cohort).unwrap();
        let scored = score(&mut source, &ScoreFiles::new(&[table.clone()]), &Options::default()).unwrap();
        assert_eq!(scored.sum(0, 0), sum, "{text}");
        assert_eq!((scored.coverage.strands[0].turned, scored.coverage.strands[0].open.count), (turned, 0), "{text}");
    }
}

/// Everybody is C/C at a C>G variant whose G the file does not name, or names another allele for. Nobody has a
/// copy of the G that a row without an other allele scores, and none is counted for it: not in a score that is
/// as written, nor in one whose other rows show both strands or none, where it is left out.
#[test]
fn nobody_gets_copies_of_an_allele_that_the_genotypes_do_not_name() {
    let dir = tempfile::tempdir().unwrap();
    let (cohort, table) = (dir.path().join("cohort.vcf"), dir.path().join("scores.txt"));
    let (as_written, turned) = ("1:300 G A 10\n1:400 C A 10\n", "1:300 G A 10\n1:400 G T 10\n");
    for site in ["1 100 C . GT 0/0 0/0", "1 100 C T GT 0/0 0/1", "1 100 C CA GT 0/0 0/0"] {
        std::fs::write(&cohort, vcf(&[site, "1 300 A G GT 0/0 0/1", "1 400 A C GT 0/1 0/0"])).unwrap();
        for (beside, sums, open, of_turned) in
            [(as_written, [10.0, 10.0], Rows::default(), 0), (turned, [10.0, 10.0], Rows { count: 1, weight: 5.0 }, 1)]
        {
            let text = format!("variant_id effect_allele other_allele S\n{beside}1:100 G . 5\n").replace(' ', "\t");
            std::fs::write(&table, text).unwrap();
            let mut source = VariantCalls::open(&cohort).unwrap();
            let scored = score(&mut source, &ScoreFiles::new(&[table.clone()]), &Options::default()).unwrap();
            assert_eq!([0, 1].map(|person| scored.sum(person, 0)), sums, "{site} {beside}");
            let strands = &scored.coverage.strands[0];
            assert_eq!((strands.turned, strands.open), (of_turned, open), "{site} {beside}");
        }
    }
    std::fs::write(&cohort, vcf(&["1 100 C . GT 0/0 0/0", "1 500 A T GT 0/1 1/1"])).unwrap();
    std::fs::write(&table, "variant_id\teffect_allele\tother_allele\tS\n1:500\tT\tA\t10\n1:100\tG\t.\t5\n").unwrap();
    let mut source = VariantCalls::open(&cohort).unwrap();
    let scored = score(&mut source, &ScoreFiles::new(&[table.clone()]), &Options::default()).unwrap();
    assert_eq!([0, 1].map(|person| scored.sum(person, 0)), [10.0, 20.0]);
    assert_eq!(scored.coverage.strands[0].open, Rows { count: 1, weight: 5.0 });
    // Two rows for the two ALTs of a C>A,T where the file has the T alone: the A is not taken for it.
    std::fs::write(&cohort, vcf(&["1 100 C T GT 0/1 1/1", "1 300 A G GT 0/0 0/1", "1 400 A C GT 0/1 0/0"])).unwrap();
    let text = format!("variant_id effect_allele other_allele S\n{as_written}1:100 T . 100\n1:100 A . 1000\n").replace(' ', "\t");
    std::fs::write(&table, text).unwrap();
    let mut source = VariantCalls::open(&cohort).unwrap();
    let scored = score(&mut source, &ScoreFiles::new(&[table.clone()]), &Options::default()).unwrap();
    assert_eq!([0, 1].map(|person| scored.sum(person, 0)), [110.0, 210.0]);
}

/// Every row of single bases at every kind of site with the REF C, in scores whose eight other rows are as
/// written, half and half, or on the other strand. A person gets the copies that they have of the allele that
/// the row names on the strand that counts, and none where that is open. In a file of their own, which leaves
/// an ALT that they lack unnamed, they get the same. The copies are worked out here from the alleles.
#[test]
fn every_row_counts_the_copies_of_its_allele_on_the_strand_of_its_score() {
    // The sites of two alleles come first.
    const OF_TWO: usize = 4;
    const SITES: [&[&str]; 7] =
        [&["C", "T"], &["C", "G"], &["C", "A"], &["C", "CA"], &["C", "T", "G"], &["C", "T", "A"], &["C", "G", "A"]];
    const PEOPLE: [[usize; 2]; 6] = [[0, 0], [0, 1], [1, 1], [0, 2], [1, 2], [2, 2]];
    fn across(alleles: &str) -> String {
        let base = |base| match base {
            'A' => 'T',
            'C' => 'G',
            'G' => 'C',
            'T' => 'A',
            mark => mark,
        };
        alleles.chars().map(base).collect()
    }
    let alleles_of = |site: usize, person: usize| PEOPLE[person].map(|allele| allele.min(SITES[site].len() - 1));
    let call = |site: usize, person: usize| alleles_of(site, person).map(|allele| allele.to_string()).join("/");
    let place = |site: usize| 100 * (site + 1);
    let beside = |people: usize| (0..8).map(move |row| format!("1 {} A G GT{}", 2000 + row, " 0/0".repeat(people)));
    let dir = tempfile::tempdir().unwrap();
    let write = |name: String, records: Vec<String>| {
        let path = dir.path().join(name);
        let records: Vec<&str> = records.iter().map(String::as_str).collect();
        std::fs::write(&path, vcf(&records)).unwrap();
        path
    };
    let records = (0..SITES.len()).map(|site| {
        let calls: Vec<String> = (0..PEOPLE.len()).map(|person| call(site, person)).collect();
        format!("1 {} C {} GT {}", place(site), SITES[site][1..].join(","), calls.join(" "))
    });
    let together = write("together.vcf".to_string(), records.chain(beside(PEOPLE.len())).collect());
    let alone: Vec<PathBuf> = (0..PEOPLE.len())
        .map(|person| {
            let records = (0..OF_TWO).map(|site| {
                let genotype = call(site, person);
                let alternate = if genotype == "0/0" { "." } else { SITES[site][1] };
                format!("1 {} C {alternate} GT {genotype}", place(site))
            });
            write(format!("{person}.vcf"), records.chain(beside(1)).collect())
        })
        .collect();

    // No other allele, one, or candidates for it.
    const OTHERS: [&str; 15] =
        [".", "A", "C", "G", "T", "A/C", "A/G", "A/T", "C/G", "C/T", "G/T", "A/C/G", "A/C/T", "A/G/T", "C/G/T"];
    let mut rows: Vec<(usize, &str, &str)> = Vec::new();
    for site in 0..SITES.len() {
        for effect in ["A", "C", "G", "T"] {
            rows.extend(OTHERS.into_iter().filter(|other| !other.contains(effect)).map(|other| (site, effect, other)));
        }
    }
    let names: Vec<String> = (0..rows.len()).map(|row| format!("S{row}")).collect();
    let column = |scored: &Scored, row: usize| scored.scores.iter().position(|name| *name == names[row]).unwrap();
    for turned in [0, 4, 8] {
        // Each row is a score of its own, beside the eight.
        let mut table = vec![names.join(" ")];
        for (row, &(site, effect, other)) in rows.iter().enumerate() {
            let (before, after) = (" ".repeat(row), " ".repeat(rows.len() - 1 - row));
            table.push(format!("1:{} {effect} {other} {before}1{after}", place(site)));
        }
        for row in 0..8 {
            let alleles = if row < turned { "C T" } else { "G A" };
            table.push(format!("1:{} {alleles}{}", 2000 + row, " 1".repeat(rows.len())));
        }
        let table = table.join("; ");
        let all = scores_of(&together, &table).unwrap();
        let own: Vec<Scored> = alone.iter().map(|path| scores_of(path, &table).unwrap()).collect();
        for (row, &(site, effect, other)) in rows.iter().enumerate() {
            let fits = |effect: &str, other: &str| {
                let alternate = |allele: &str| SITES[site][1..].contains(&allele);
                match other {
                    "." => effect == "C" || alternate(effect),
                    _ => other.split('/').any(|other| {
                        (effect == "C" && alternate(other)) || (other == "C" && alternate(effect))
                    }),
                }
            };
            let (effect_across, other_across) = (across(effect), across(other));
            let met = (fits(effect, other), fits(&effect_across, &other_across));
            // Fitting on one strand alone shows a row's strand, unless its effect allele can be one that the
            // record does not name on the other: without an other allele, or with the REF among candidates.
            let unseen = |other: &str| other == "." || (other.contains('/') && other.contains('C'));
            let counted = match (met, turned) {
                ((true, _), 0) | ((true, false), 4) => Some(effect),
                ((_, true), 8) => Some(effect_across.as_str()),
                ((true, false), _) if !unseen(&other_across) => Some(effect),
                ((false, true), _) if !unseen(other) => Some(effect_across.as_str()),
                _ => None,
            };
            // In a score on both strands, a row that can be read on both is left out. That depends on whether
            // the record names the ALT: of a C>G for the C alone, of any for a C with candidates.
            let open = turned == 4 && met.0 && unseen(&other_across) && (met.1 || other != ".");
            for (person, own) in own.iter().enumerate() {
                let copies = alleles_of(site, person).iter().filter(|&&allele| Some(SITES[site][allele]) == counted).count() as f64;
                let what = format!("C>{}, {effect} {other}, {turned} of 8 turned, person {person}", SITES[site][1..].join(","));
                assert_eq!(all.sum(person, column(&all, row)), copies, "{what}");
                if site < OF_TWO && met != (false, false) && !open {
                    assert_eq!(own.sum(0, column(own, row)), copies, "{what}, alone");
                }
            }
        }
    }
}

/// Of `d` copies, `min(d, 1)` and `max(d - 1, 0)`, as plink2 counts them with `dominant` and
/// `recessive`: of calls and of dosages, whichever allele the score counts.
#[test]
fn dominant_and_recessive_rows_count_as_in_plink2() {
    let dir = tempfile::tempdir().unwrap();
    let (cohort, table) = (dir.path().join("cohort.vcf"), dir.path().join("scores.txt"));
    // Each person's tenths of a copy of T.
    for (record, tenths) in [("1 100 C T GT 0/0 0/1 1/1 ./.", [0, 10, 20]), ("1 100 C T DS 0.2 1 1.7 .", [2, 10, 17])] {
        std::fs::write(&cohort, vcf(&[record])).unwrap();
        for (effect, other) in [("T", "C"), ("C", "T")] {
            for (marks, dominant) in [("TRUE\tFALSE", true), ("FALSE\tTRUE", false)] {
                let columns = "effect_allele\tother_allele\teffect_weight\tchr_name\tchr_position\tis_dominant\tis_recessive";
                let row = format!("{effect}\t{other}\t0.5\t1\t100\t{marks}");
                std::fs::write(&table, format!("#pgs_id=P\n{columns}\n{row}\n")).unwrap();
                let mut source = VariantCalls::open(&cohort).unwrap();
                let scored = score(&mut source, &ScoreFiles::new(&[table.clone()]), &Options::default()).unwrap();
                let counted = tenths.map(|of_t: i32| {
                    let copies = if effect == "T" { of_t } else { 20 - of_t };
                    f64::from(if dominant { copies.min(10) } else { (copies - 10).max(0) }) / 20.0
                });
                let expected = [&counted[..], &[0.0]].concat();
                assert_eq!(numbers(&scored), (vec![1], vec![0, 0, 0, 1], expected), "{record}, {row}");
            }
        }
    }
}

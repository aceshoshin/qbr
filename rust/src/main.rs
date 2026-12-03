mod bench;
mod bfs;
mod cat;
mod clock;
mod fnv;
mod json;
mod movegen;
mod nnue;
#[cfg(feature = "profile-timers")]
mod profile;
mod race;
mod search;
mod sha256;
mod state;

use std::collections::{HashMap, HashSet};
use std::env;
use std::fmt::{self, Write as _};
use std::fs;
use std::io::{self, BufRead, Write as IoWrite};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use bench::bench_positions;
use bfs::{distance_to_row, Topology};
use fnv::fnv1a64;
use movegen::{legal_actions, MoveList};
use search::{
    exact_action_labels, exact_label, interdiction_stm_values, race2w_soundness_probe, Features,
    SearchContext, SearchResult, TimeControl, EFFECTIVE_FEATURE_MAP_SCHEMA, MATE, MATE_THRESHOLD,
};
use state::{action_name, parse_action, parse_state, start_state, winner, State};

fn main() {
    let args: Vec<String> = env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("applyseq") => command_applyseq(&args),
        Some("perft") => command_perft(&args),
        Some("evaluate") => command_evaluate(&args),
        Some("batch") => command_batch(&args),
        Some("evalbatch") => command_evalbatch(&args),
        Some("searchbatch") => command_searchbatch(&args),
        Some("effective-feature-map") => command_effective_feature_map(&args),
        Some("qbp") => command_qbp(&args),
        Some("q11-parity") => command_q11_parity(&args),
        Some("race2w-soundness") => command_race2w_soundness(&args),
        Some("lmr-evgap-root") => command_lmr_evgap_root(&args),
        Some("bench") => command_bench(&args),
        Some("v4f-features") => command_v4f_features(&args),
        Some("nnue-check") => command_nnue_check(&args),
        Some("nnue-bench") => command_nnue_bench(&args),
        Some("nnue-seal-write-fixtures") => command_nnue_seal_write_fixtures(&args),
        Some("nnue-seal-parity") => command_nnue_seal_parity(&args),
        Some("nnue3-check") => command_nnue3_check(&args),
        Some("nnue3-features") => command_nnue3_features(&args),
        Some("nnue3-seal-write-fixtures") => command_nnue3_seal_write_fixtures(&args),
        Some("nnue3-seal-parity") => command_nnue3_seal_parity(&args),
        Some("nnue4-check") => command_nnue4_check(&args),
        Some("nnue4-bench") => command_nnue4_bench(&args),
        Some("nnue4-cert") => command_nnue4_cert(&args),
        _ => Err(
            "usage: qbr <applyseq|perft|evaluate|batch|evalbatch|searchbatch|effective-feature-map|qbp|q11-parity|race2w-soundness|lmr-evgap-root|bench|v4f-features|nnue-check|nnue-bench|nnue-seal-write-fixtures|nnue-seal-parity|nnue3-check|nnue3-features|nnue3-seal-write-fixtures|nnue3-seal-parity|nnue4-check|nnue4-bench|nnue4-cert> ..."
                .to_owned(),
        ),
    };
    if let Err(error) = result {
        eprintln!("qbr: {error}");
        process::exit(1);
    }
}

/// Load a QBRNNQ04 blob and report the shape read FROM ITS HEADER.
fn command_nnue4_check(args: &[String]) -> Result<(), String> {
    if args.len() != 3 {
        return Err("usage: qbr nnue4-check <blob.qnn>".to_owned());
    }
    let network = nnue::NetworkV4::load(&args[2])?;
    println!(
        "{{\"abi\":\"QBRNNQ04\",\"version\":4,\"sparse_inputs\":{},\"dense_inputs\":{},\"l1\":{},\"l2\":{},\"param_count\":{},\"blob_bytes\":{},\"blob_sha256\":\"{}\",\"manifest_sha256\":\"{}\",\"feature_schema_sha256\":\"{}\",\"feature_map_unchanged_from_q03\":true}}",
        nnue::Q4_SPARSE_INPUTS,
        nnue::Q4_DENSE_INPUTS,
        network.l1(),
        network.l2(),
        network.param_count(),
        nnue::q4_blob_bytes(network.l1(), network.l2()),
        network.digest(),
        network.manifest_digest(),
        nnue::q3_feature_schema_sha256(),
    );
    Ok(())
}

/// Speed only.  No strength claim is derivable from this command.
fn command_nnue4_bench(args: &[String]) -> Result<(), String> {
    if !(3..=4).contains(&args.len()) {
        return Err("usage: qbr nnue4-bench <blob.qnn> [iterations]".to_owned());
    }
    let iterations = args.get(3).map_or(Ok(100_000u64), |value| {
        value
            .parse::<u64>()
            .ok()
            .filter(|value| *value > 0)
            .ok_or_else(|| "nnue4-bench iterations must be a positive integer".to_owned())
    })?;
    let network = nnue::NetworkV4::load(&args[2])?;
    let report = network.benchmark_reference(iterations)?;
    println!(
        "{{\"iterations\":{},\"l1\":{},\"l2\":{},\"position\":\"{}\",\"forward_only_ns\":{:.3},\"sparse_update_ns\":{:.3},\"incremental_total_ns\":{:.3},\"full_refresh_total_ns\":{:.3},\"checksum\":{},\"blob_sha256\":\"{}\"}}",
        report.iterations,
        network.l1(),
        network.l2(),
        report.position,
        report.forward_only_ns,
        report.sparse_update_ns,
        report.incremental_total_ns,
        report.full_refresh_total_ns,
        report.checksum,
        network.digest(),
    );
    Ok(())
}

/// THE ABI-v4 CERTIFICATE.  Re-runs every reported property (amendment G-14)
/// and prints the certificate JSON to stdout.
fn command_nnue4_cert(args: &[String]) -> Result<(), String> {
    if !(2..=4).contains(&args.len()) {
        return Err("usage: qbr nnue4-cert [bench_iterations] [bench_repeats]".to_owned());
    }
    let iterations = args.get(2).map_or(Ok(200_000u64), |value| {
        value
            .parse::<u64>()
            .ok()
            .filter(|value| *value > 0)
            .ok_or_else(|| "nnue4-cert iterations must be a positive integer".to_owned())
    })?;
    let repeats = args.get(3).map_or(Ok(5usize), |value| {
        value
            .parse::<usize>()
            .ok()
            .filter(|value| *value > 0)
            .ok_or_else(|| "nnue4-cert repeats must be a positive integer".to_owned())
    })?;
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    print!(
        "{}",
        nnue::q4_certification_report(&repo_root, iterations, repeats)?
    );
    Ok(())
}

fn command_nnue3_check(args: &[String]) -> Result<(), String> {
    if args.len() != 4 {
        return Err("usage: qbr nnue3-check <blob.qnn> <expected.json>".to_owned());
    }
    let network = nnue::NetworkV3i::load(&args[2])?;
    let report = network.check_expectations(&args[3])?;
    println!(
        "{{\"abi\":\"QBRNNQ03\",\"count\":{},\"input_q_mismatches\":{},\"output_raw_q_mismatches\":{},\"rounded_mismatches\":{},\"max_abs_centistep_deviation\":{:.9},\"blob_sha256\":\"{}\"}}",
        report.count,
        report.input_mismatches,
        report.raw_mismatches,
        report.rounded_mismatches,
        report.max_abs_centistep_deviation,
        network.digest(),
    );
    Ok(())
}

/// Dump the sealed v3i active-index sets and dense integer row for each
/// canonical state in a file (one state per line).  Used by the encoder
/// bridge to prove Rust-vs-census active-set agreement; no network weights
/// are involved.
fn command_nnue3_features(args: &[String]) -> Result<(), String> {
    if args.len() != 3 {
        return Err("usage: qbr nnue3-features <states.txt>".to_owned());
    }
    let text = std::fs::read_to_string(&args[2])
        .map_err(|error| format!("{}: cannot read states: {error}", args[2]))?;
    println!("# qbr-nnue3-features-v1");
    println!("# feature_schema_sha256={}", nnue::q3_feature_schema_sha256());
    println!("# columns=active_sparse_csv|dense8_csv");
    for (line_number, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let state = parse_state(line).ok_or_else(|| {
            format!("{} line {}: invalid state", args[2], line_number + 1)
        })?;
        if state.to_canonical_string() != line {
            return Err(format!(
                "{} line {}: state is not canonical",
                args[2],
                line_number + 1
            ));
        }
        let row = nnue::v3i_feature_row(&state)?;
        println!("{row}");
    }
    Ok(())
}

fn command_nnue3_seal_write_fixtures(args: &[String]) -> Result<(), String> {
    if args.len() != 5 {
        return Err(
            "usage: qbr nnue3-seal-write-fixtures <blob.qnn> <parity_states.tsv> <fixtures.json>"
                .to_owned(),
        );
    }
    let network = nnue::NetworkV3i::load(&args[2])?;
    let count = network.write_seal_fixtures(&args[3], &args[4])?;
    println!(
        "nnue3-seal-fixtures count={count} blob_sha256={} manifest_sha256={} output={}",
        network.digest(),
        network.manifest_digest(),
        args[4],
    );
    Ok(())
}

fn command_nnue3_seal_parity(args: &[String]) -> Result<(), String> {
    if args.len() != 5 {
        return Err(
            "usage: qbr nnue3-seal-parity <blob.qnn> <fixtures.json> <parity_states.tsv>"
                .to_owned(),
        );
    }
    let network = nnue::NetworkV3i::load(&args[2])?;
    let fixtures = network.check_expectations(&args[3])?;
    let report = network.check_seal_incremental_parity(&args[4])?;
    println!(
        "nnue3-seal-parity mismatches=0 root_states={} fixtures={} transitions={} make_checks={} unmake_checks={} blob_sha256={} manifest_sha256={}",
        report.root_states,
        fixtures.count,
        report.transitions,
        report.make_checks,
        report.unmake_checks,
        network.digest(),
        network.manifest_digest(),
    );
    Ok(())
}

fn command_nnue_check(args: &[String]) -> Result<(), String> {
    if args.len() != 4 {
        return Err("usage: qbr nnue-check <blob.qnn> <expected.json>".to_owned());
    }
    let network = nnue::Network::load(&args[2])?;
    let report = network.check_expectations(&args[3])?;
    println!(
        "{{\"count\":{},\"input_q_mismatches\":{},\"output_raw_q_mismatches\":{},\"rounded_mismatches\":{},\"max_abs_centistep_deviation\":{:.9},\"blob_sha256\":\"{}\"}}",
        report.count,
        report.input_mismatches,
        report.raw_mismatches,
        report.rounded_mismatches,
        report.max_abs_centistep_deviation,
        network.digest(),
    );
    Ok(())
}

fn command_nnue_bench(args: &[String]) -> Result<(), String> {
    if !(3..=4).contains(&args.len()) {
        return Err("usage: qbr nnue-bench <blob.qnn> [iterations]".to_owned());
    }
    let iterations = args
        .get(3)
        .map_or(Ok(100_000u64), |value| {
            value
                .parse::<u64>()
                .ok()
                .filter(|value| *value > 0)
                .ok_or_else(|| "nnue-bench iterations must be a positive integer".to_owned())
        })?;
    let network = nnue::Network::load(&args[2])?;
    let report = network.benchmark_reference(iterations)?;
    println!(
        "{{\"iterations\":{},\"width\":256,\"hidden\":32,\"position\":\"{}\",\"active_board_features\":{},\"forward_only_evals_per_second\":{:.3},\"dense_refreshes_per_second\":{:.3},\"sparse_updates_per_second\":{:.3},\"incremental_evals_per_second\":{:.3},\"full_refresh_evals_per_second\":{:.3},\"forward_only_ns\":{:.3},\"dense_refresh_ns\":{:.3},\"sparse_update_ns\":{:.3},\"incremental_total_ns\":{:.3},\"full_refresh_total_ns\":{:.3},\"checksum\":{},\"blob_sha256\":\"{}\"}}",
        report.iterations,
        report.position,
        report.active_board_features,
        report.forward_only_evals_per_second,
        report.dense_refreshes_per_second,
        report.sparse_updates_per_second,
        report.incremental_evals_per_second,
        report.full_refresh_evals_per_second,
        report.forward_only_ns,
        report.dense_refresh_ns,
        report.sparse_update_ns,
        report.incremental_total_ns,
        report.full_refresh_total_ns,
        report.checksum,
        network.digest(),
    );
    Ok(())
}

fn command_nnue_seal_write_fixtures(args: &[String]) -> Result<(), String> {
    if args.len() != 5 {
        return Err(
            "usage: qbr nnue-seal-write-fixtures <blob.qnn> <parity_states.tsv> <fixtures.json>"
                .to_owned(),
        );
    }
    let network = nnue::Network::load(&args[2])?;
    let count = network.write_seal_fixtures(&args[3], &args[4])?;
    println!(
        "nnue-seal-fixtures count={count} blob_sha256={} manifest_sha256={} output={}",
        network.digest(),
        network.manifest_digest(),
        args[4],
    );
    Ok(())
}

fn command_nnue_seal_parity(args: &[String]) -> Result<(), String> {
    if args.len() != 5 {
        return Err(
            "usage: qbr nnue-seal-parity <blob.qnn> <fixtures.json> <parity_states.tsv>"
                .to_owned(),
        );
    }
    let network = nnue::Network::load(&args[2])?;
    let fixtures = network.check_expectations(&args[3])?;
    let report = network.check_seal_incremental_parity(&args[4])?;
    println!(
        "nnue-seal-parity count={} mismatches=0 root_states={} fixture_rechecks={} fixtures={} v2={} v3={} transitions={} make_checks={} unmake_checks={} blob_sha256={} manifest_sha256={}",
        report.count,
        report.root_states,
        report.fixture_rechecks,
        fixtures.count,
        report.v2_count,
        report.v3_count,
        report.transitions,
        report.make_checks,
        report.unmake_checks,
        network.digest(),
        network.manifest_digest(),
    );
    Ok(())
}

fn command_applyseq(args: &[String]) -> Result<(), String> {
    if args.len() != 3 && args.len() != 4 {
        return Err("usage: qbr applyseq \"<moves>\" [\"<base state>\"]".to_owned());
    }
    // Optional 4th argument (2026-09-05, OPEN-DATA-2b roots): apply the moves from a given
    // state instead of the standard start, so banks can be rolled out from real positions.
    let mut state = if args.len() == 4 {
        parse_state(&args[3]).ok_or_else(|| format!("unparseable base state: {}", args[3]))?
    } else {
        start_state()
    };
    for token in args[2].split_whitespace() {
        let action = parse_action(token).ok_or_else(|| format!("unparseable action: {token}"))?;
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        if !legal.contains(action) {
            return Err(format!("illegal action: {token}"));
        }
        state = state.apply(action);
    }

    let mut legal = MoveList::new();
    legal_actions(&state, &mut legal);
    let topology = Topology::from_walls(state.h, state.v);
    let state_text = state.to_canonical_string();
    let mut out = String::with_capacity(160);
    out.push_str("{\"state\":");
    json::push_string(&mut out, &state_text);
    let _ = write!(
        out,
        ",\"side\":{},\"legal\":{},\"pawn_moves\":{},\"dist0\":{},\"dist1\":{}}}",
        state.turn,
        legal.len(),
        legal.pawn_count(),
        distance_to_row(&topology, state.p0, 8),
        distance_to_row(&topology, state.p1, 0),
    );
    println!("{out}");
    Ok(())
}

fn command_perft(args: &[String]) -> Result<(), String> {
    if args.len() != 4 {
        return Err("usage: qbr perft \"<state>\" <depth>".to_owned());
    }
    let state = parse_state(&args[2]).ok_or_else(|| "invalid state".to_owned())?;
    let depth = args[3]
        .parse::<u32>()
        .map_err(|_| "invalid depth".to_owned())?;
    let started = Instant::now();
    let nodes = perft(state, depth);
    let elapsed_ms = started.elapsed().as_millis();
    println!("{{\"depth\":{depth},\"nodes\":{nodes},\"ms\":{elapsed_ms}}}");
    Ok(())
}

fn command_evaluate(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err(
            "usage: qbr evaluate \"<state>\" [--feature nnue=<blob.qnn>|nnue3=<blob.qnn>|nnue4=<blob.qnn>]"
                .to_owned(),
        );
    }
    let state = parse_state(&args[2]).ok_or_else(|| "invalid state".to_owned())?;
    if args.len() == 3 {
        // Frozen differential-protocol response.
        println!("{{\"ok\":true}}");
        return Ok(());
    }
    let mut features = Features::parse(&args[3..])?;
    if features.nnue_path.is_none() && features.nnue3_path.is_none() && features.nnue4_path.is_none() {
        return Err(
            "evaluate options require --feature nnue=<blob.qnn> or nnue3=<blob.qnn>".to_owned(),
        );
    }
    features.threads = 1;
    let mut context = SearchContext::new_with_tt_mb(features, 1)?;
    let value = context.configured_evaluation(&state)?;
    println!("{{\"ok\":true,\"value\":{value}}}");
    Ok(())
}

/// Bulk fixed-node search values: `qbr searchbatch <nodes> [--feature ..]`;
/// one state per stdin line, one "score depth nodes" triple per stdout line
/// (side to move, engine score after a deterministic fixed-node search).
fn command_searchbatch(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("usage: qbr searchbatch <nodes> [--feature k=v ...]".to_owned());
    }
    let node_budget: u64 = args[2]
        .parse()
        .map_err(|_| "searchbatch: <nodes> must be a positive integer".to_owned())?;
    let mut features = Features::parse(&args[3..])?;
    features.threads = 1;
    let mut context = SearchContext::new_with_tt_mb(features, 64)?;
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.map_err(|error| format!("stdin read failed: {error}"))?;
        if line.trim().is_empty() {
            continue;
        }
        match parse_state(&line) {
            Some(state) => {
                context.begin_new_game();
                context.clear_tt_for_allotted_budget(None);
                if context.validate_nnue_state(&state).is_err() {
                    writeln!(stdout, "ERR")
                } else {
                    context.set_root_node_limit(Some(node_budget));
                    let tc = TimeControl {
                        max_depth: 64,
                        allotted_budget_ms: None,
                        soft_deadline: None,
                        hard_deadline: None,
                    };
                    let result = context.search(&state, &tc);
                    writeln!(
                        stdout,
                        "{} {} {}",
                        result.score, result.depth, result.nodes
                    )
                }
            }
            None => writeln!(stdout, "ERR"),
        }
        .map_err(|error| format!("stdout write failed: {error}"))?;
    }
    stdout.flush().map_err(|error| format!("stdout flush failed: {error}"))?;
    Ok(())
}

/// Bulk static evaluation: one canonical state per stdin line, one
/// integer centistep score (side to move) per stdout line. Requires
/// --feature nnue3=...; parse failures emit "ERR".
fn command_evalbatch(args: &[String]) -> Result<(), String> {
    let mut features = Features::parse(&args[2..])?;
    features.threads = 1;
    let mut context = SearchContext::new_with_tt_mb(features, 1)?;
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.map_err(|error| format!("stdin read failed: {error}"))?;
        if line.trim().is_empty() {
            continue;
        }
        match parse_state(&line) {
            Some(state) => match context.configured_evaluation(&state) {
                Ok(value) => writeln!(stdout, "{value}"),
                Err(_) => writeln!(stdout, "ERR"),
            },
            None => writeln!(stdout, "ERR"),
        }
        .map_err(|error| format!("stdout write failed: {error}"))?;
    }
    stdout.flush().map_err(|error| format!("stdout flush failed: {error}"))?;
    Ok(())
}

fn command_batch(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err("usage: qbr batch".to_owned());
    }
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.map_err(|error| format!("stdin read failed: {error}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let mut out = String::with_capacity(4096);
        if let Some(state) = parse_state(&line) {
            write_batch_record(&mut out, state);
        } else {
            out.push_str("{\"error\":\"parse\"}");
        }
        writeln!(stdout, "{out}").map_err(|error| format!("stdout write failed: {error}"))?;
    }
    stdout
        .flush()
        .map_err(|error| format!("stdout flush failed: {error}"))?;
    Ok(())
}

const Q11_ROOTS_SHA256: &str = "515088f4cfd9b5257809f2a5333a9d0c10ad584725c14d352049181ef46ba24c";
const Q11_FEATURES_SHA256: &str =
    "789f549661b303240a28e8bb1cd997e8b284b19a608f1f97c16bb4aea47773c4";
const Q11_PARITY_RECORDS: usize = 5_000;

/// Compare the production exact interdiction helper with the pinned Q11
/// corpus.  The two JSONL files deliberately have different row orders, so
/// records are joined only by their immutable `root_id`.
fn command_q11_parity(args: &[String]) -> Result<(), String> {
    let (roots_path, features_path) = match args.len() {
        2 => {
            let results = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("results");
            (
                results.join("errmap_v2").join("roots.jsonl"),
                results.join("q11_features.jsonl"),
            )
        }
        4 => (PathBuf::from(&args[2]), PathBuf::from(&args[3])),
        _ => {
            return Err(
                "usage: qbr q11-parity [roots.jsonl q11_features.jsonl]".to_owned(),
            )
        }
    };

    let roots_bytes = fs::read(&roots_path)
        .map_err(|error| format!("q11-parity cannot read {}: {error}", roots_path.display()))?;
    let roots_sha256 = sha256::hex_digest(&roots_bytes);
    if roots_sha256 != Q11_ROOTS_SHA256 {
        return Err(format!(
            "q11-parity roots sha256 mismatch: expected {Q11_ROOTS_SHA256}, got {roots_sha256}"
        ));
    }
    let features_bytes = fs::read(&features_path).map_err(|error| {
        format!(
            "q11-parity cannot read {}: {error}",
            features_path.display()
        )
    })?;
    let features_sha256 = sha256::hex_digest(&features_bytes);
    if features_sha256 != Q11_FEATURES_SHA256 {
        return Err(format!(
            "q11-parity features sha256 mismatch: expected {Q11_FEATURES_SHA256}, got {features_sha256}"
        ));
    }

    let features_text = String::from_utf8(features_bytes)
        .map_err(|error| format!("q11-parity features are not UTF-8: {error}"))?;
    let mut expected = HashMap::with_capacity(Q11_PARITY_RECORDS);
    for (line_number, line) in features_text.lines().enumerate() {
        let root_id = json_line_string(line, "root_id")
            .ok_or_else(|| format!("q11-parity features line {} missing root_id", line_number + 1))?;
        let i_me = json_line_i32(line, "I_me")
            .ok_or_else(|| format!("q11-parity features line {} missing I_me", line_number + 1))?;
        let i_opp = json_line_i32(line, "I_opp")
            .ok_or_else(|| format!("q11-parity features line {} missing I_opp", line_number + 1))?;
        if expected.insert(root_id.to_owned(), (i_me, i_opp)).is_some() {
            return Err(format!(
                "q11-parity features line {} duplicates root_id {root_id}",
                line_number + 1
            ));
        }
    }
    if expected.len() != Q11_PARITY_RECORDS {
        return Err(format!(
            "q11-parity expected {Q11_PARITY_RECORDS} feature records, found {}",
            expected.len()
        ));
    }

    let roots_text = String::from_utf8(roots_bytes)
        .map_err(|error| format!("q11-parity roots are not UTF-8: {error}"))?;
    let mut matched = 0usize;
    let mut i_me_matches = 0usize;
    let mut i_opp_matches = 0usize;
    for (line_number, line) in roots_text.lines().enumerate() {
        let root_id = json_line_string(line, "root_id")
            .ok_or_else(|| format!("q11-parity roots line {} missing root_id", line_number + 1))?;
        let state_text = json_line_string(line, "state")
            .ok_or_else(|| format!("q11-parity roots line {} missing state", line_number + 1))?;
        let state = parse_state(state_text).ok_or_else(|| {
            format!(
                "q11-parity roots line {} has an invalid state for root_id {root_id}",
                line_number + 1
            )
        })?;
        if state.to_canonical_string() != state_text {
            return Err(format!(
                "q11-parity roots line {} has a non-canonical state for root_id {root_id}",
                line_number + 1
            ));
        }
        let (expected_me, expected_opp) = expected.remove(root_id).ok_or_else(|| {
            format!(
                "q11-parity roots line {} has unpaired root_id {root_id}",
                line_number + 1
            )
        })?;
        let (actual_me, actual_opp) = interdiction_stm_values(&state);
        if actual_me != expected_me || actual_opp != expected_opp {
            return Err(format!(
                "q11-parity mismatch root_id={root_id} I_me expected={expected_me} actual={actual_me} I_opp expected={expected_opp} actual={actual_opp}"
            ));
        }
        matched += 1;
        i_me_matches += 1;
        i_opp_matches += 1;
    }
    if matched != Q11_PARITY_RECORDS {
        return Err(format!(
            "q11-parity expected {Q11_PARITY_RECORDS} root records, matched {matched}"
        ));
    }
    if !expected.is_empty() {
        return Err(format!(
            "q11-parity {} feature records have no root record",
            expected.len()
        ));
    }

    println!(
        "q11-parity roots={matched} features={matched} matched={matched} I_me={i_me_matches}/{matched} I_opp={i_opp_matches}/{matched} roots_sha256={roots_sha256} features_sha256={features_sha256}"
    );
    Ok(())
}

const RACE2W_REGISTERED_ROOTS_SHA256: &str =
    "685d7e4590abe4343b2bbb96d61232d2379af4f84aa96553139ce86b9f2ad21f";

/// Execute the registered RACE2W-MONO-1 10,000-state soundness leg from the
/// exact pre-existing ERR-MAP v3 seal. This diagnostic never changes normal
/// search, evaluation, batch, or protocol behavior.
fn command_race2w_soundness(args: &[String]) -> Result<(), String> {
    if args.len() != 6 || args[2] != "--input" || args[4] != "--probe-nonce" {
        return Err(
            "usage: qbr race2w-soundness --input <errmap-v3-roots.jsonl> --probe-nonce <32-lower-hex>"
                .to_owned(),
        );
    }
    let process_nonce = args[5].as_str();
    if !valid_process_nonce(process_nonce) {
        return Err("race2w-soundness probe nonce must be 32 lowercase hex characters".to_owned());
    }
    let bytes = fs::read(&args[3])
        .map_err(|error| format!("cannot read RACE2W registered roots: {error}"))?;
    let input_sha256 = sha256::hex_digest(&bytes);
    if input_sha256 != RACE2W_REGISTERED_ROOTS_SHA256 {
        return Err(format!(
            "RACE2W registered-root SHA mismatch: expected {RACE2W_REGISTERED_ROOTS_SHA256}, got {input_sha256}"
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|error| format!("RACE2W registered roots are not UTF-8: {error}"))?;
    let mut roots = Vec::with_capacity(3_000);
    let mut root_ids = HashSet::with_capacity(3_000);
    for (line_number, line) in text.lines().enumerate() {
        let root_id = json_line_string(line, "root_id")
            .ok_or_else(|| format!("RACE2W roots line {} lacks root_id", line_number + 1))?;
        if !root_ids.insert(root_id.to_owned()) {
            return Err(format!("RACE2W roots duplicate root_id {root_id}"));
        }
        let state_text = json_line_string(line, "state")
            .ok_or_else(|| format!("RACE2W roots line {} lacks state", line_number + 1))?;
        let state = parse_state(state_text)
            .ok_or_else(|| format!("RACE2W roots line {} has invalid state", line_number + 1))?;
        if state.to_canonical_string() != state_text {
            return Err(format!(
                "RACE2W roots line {} has non-canonical state",
                line_number + 1
            ));
        }
        roots.push(state);
    }
    if roots.len() != 3_000 {
        return Err(format!(
            "RACE2W registered-root census mismatch: expected 3000, got {}",
            roots.len()
        ));
    }
    let report = race2w_soundness_probe(&roots)?;
    println!(
        concat!(
            "{{\"schema\":\"qbr-race2w-soundness-report-v1\",",
            "\"status\":\"pass\",\"engine_sha\":\"{}\",",
            "\"process_nonce\":\"{}\",",
            "\"input_sha256\":\"{}\",\"input_roots\":{},",
            "\"construction_schema\":\"{}\",\"constructed_sha256\":\"{}\",",
            "\"comparator_schema\":\"{}\",",
            "\"plain_context_schema\":\"{}\",\"plain_cold_context_resets\":{},",
            "\"plain_requested_depth\":{},\"plain_min_completed_depth\":{},",
            "\"plain_max_completed_depth\":{},\"plain_completed_depth_2\":{},",
            "\"plain_completed_depth_3\":{},\"plain_completed_depth_4\":{},",
            "\"plain_completed_depth_5\":{},\"plain_completed_depth_6\":{},",
            "\"plain_completed_depth_7\":{},\"immediate_win_states\":{},",
            "\"plain_feature_map_sha256\":\"{}\",",
            "\"plain_race_exact\":{},\"plain_race1w\":{},\"plain_race2w\":{},",
            "\"checked\":{},\"zero_wall\":{},\"two_wall_optional\":{},",
            "\"two_wall_forced\":{},\"source_zero_wall\":{},",
            "\"source_two_wall\":{},\"unresolved\":{},",
            "\"ordinary_non_mate\":{},\"mismatches\":{}}}"
        ),
        env!("QBR_ENGINE_SHA"),
        process_nonce,
        input_sha256,
        roots.len(),
        report.construction_schema,
        report.constructed_sha256,
        report.comparator_schema,
        report.plain_context_schema,
        report.plain_cold_context_resets,
        report.plain_requested_depth,
        report.plain_min_completed_depth,
        report.plain_max_completed_depth,
        report.plain_completed_depth_2,
        report.plain_completed_depth_3,
        report.plain_completed_depth_4,
        report.plain_completed_depth_5,
        report.plain_completed_depth_6,
        report.plain_completed_depth_7,
        report.immediate_win_states,
        report.plain_feature_map_sha256,
        report.plain_race_exact,
        report.plain_race1w,
        report.plain_race2w,
        report.checked,
        report.zero_wall,
        report.two_wall_optional,
        report.two_wall_forced,
        report.source_zero_wall,
        report.source_two_wall,
        report.unresolved,
        report.ordinary_non_mate,
        report.mismatches,
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LmrEvgapRootArm {
    B0,
    S,
    B1,
    T,
}

impl LmrEvgapRootArm {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "B0" => Some(Self::B0),
            "S" => Some(Self::S),
            "B1" => Some(Self::B1),
            "T" => Some(Self::T),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::B0 => "B0",
            Self::S => "S",
            Self::B1 => "B1",
            Self::T => "T",
        }
    }

    fn treatment_active(self) -> bool {
        self == Self::T
    }

    fn observation_active(self) -> bool {
        self == Self::S
    }

    fn telemetry_available(self) -> bool {
        matches!(self, Self::S | Self::T)
    }

    fn soundness_labels(self) -> bool {
        self == Self::S
    }
}

#[derive(Debug)]
struct LmrEvgapRootInvocation {
    state: State,
    root_id: String,
    budget_ms: u64,
    arm: LmrEvgapRootArm,
    process_nonce: String,
}

fn parse_lmr_evgap_root_invocation(args: &[String]) -> Result<LmrEvgapRootInvocation, String> {
    const USAGE: &str = "usage: qbr lmr-evgap-root --state <STATE> --root-id <64-lower-hex> --ms <50|100> --arm <B0|S|B1|T> --accepted-process-attempt 0 --probe-nonce <32-lower-hex> --threads 4 --tt-mb 64";
    if args.len() != 18 {
        return Err(USAGE.to_owned());
    }
    let mut values = HashMap::<&str, &str>::new();
    let mut index = 2usize;
    while index < args.len() {
        let key = args[index].as_str();
        if !matches!(
            key,
            "--state"
                | "--root-id"
                | "--ms"
                | "--arm"
                | "--accepted-process-attempt"
                | "--probe-nonce"
                | "--threads"
                | "--tt-mb"
        ) || values.insert(key, args[index + 1].as_str()).is_some()
        {
            return Err(USAGE.to_owned());
        }
        index += 2;
    }
    let required = |key: &'static str| {
        values
            .get(key)
            .copied()
            .ok_or_else(|| USAGE.to_owned())
    };
    let state_text = required("--state")?;
    let state = parse_state(state_text).ok_or_else(|| "invalid LMR-EVGAP state".to_owned())?;
    if state.to_canonical_string() != state_text {
        return Err("LMR-EVGAP state must use the canonical encoding".to_owned());
    }
    let root_id = required("--root-id")?;
    if root_id.len() != 64
        || !root_id
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        || sha256::hex_digest(state_text.as_bytes()) != root_id
    {
        return Err("LMR-EVGAP root-id must equal lowercase SHA-256(state)".to_owned());
    }
    let budget_ms = required("--ms")?
        .parse::<u64>()
        .ok()
        .filter(|budget| matches!(*budget, 50 | 100))
        .ok_or_else(|| "LMR-EVGAP --ms must be exactly 50 or 100".to_owned())?;
    let arm = LmrEvgapRootArm::parse(required("--arm")?)
        .ok_or_else(|| "LMR-EVGAP --arm must be B0, S, B1, or T".to_owned())?;
    if required("--accepted-process-attempt")? != "0" {
        return Err("LMR-EVGAP accepted process attempt must be exactly zero".to_owned());
    }
    let process_nonce = required("--probe-nonce")?;
    if !valid_process_nonce(process_nonce) {
        return Err("LMR-EVGAP probe nonce must be 32 lowercase hex characters".to_owned());
    }
    if required("--threads")? != "4" || required("--tt-mb")? != "64" {
        return Err("LMR-EVGAP root calls require --threads 4 --tt-mb 64".to_owned());
    }
    Ok(LmrEvgapRootInvocation {
        state,
        root_id: root_id.to_owned(),
        budget_ms,
        arm,
        process_nonce: process_nonce.to_owned(),
    })
}

fn lmr_evgap_node_event_id(
    root_id: &str,
    budget_ms: u64,
    lane_id: u8,
    root_iteration_depth: u32,
    lane_node_seq: u64,
) -> String {
    let root = root_id.as_bytes();
    let mut payload = Vec::with_capacity(31 + 4 + root.len() + 8 + 8 + 1 + 4 + 8);
    payload.extend_from_slice(b"LMREVGAP-V2:NODE-EVENT-ID\0");
    payload.extend_from_slice(&(root.len() as u32).to_be_bytes());
    payload.extend_from_slice(root);
    payload.extend_from_slice(&budget_ms.to_be_bytes());
    payload.extend_from_slice(&0u64.to_be_bytes());
    payload.push(lane_id);
    payload.extend_from_slice(&root_iteration_depth.to_be_bytes());
    payload.extend_from_slice(&lane_node_seq.to_be_bytes());
    sha256::hex_digest(&payload)
}

fn lmr_evgap_root_json(
    invocation: &LmrEvgapRootInvocation,
    features: &Features,
    result: &SearchResult,
    binary_sha256: &str,
    engine_elapsed_ns: u128,
    policy_overhead_ns: u128,
) -> String {
    let telemetry = &result
        .revived3_probe
        .as_deref()
        .expect("LMR-EVGAP root must return REVIVED3 telemetry")
        .lmr_evgap;
    let feature_map_sha256 = features.effective_feature_map_hash();
    let startup_provenance = wallq_tc_provenance_line(features);
    let process_call_proof = qbp_genmove_proof(
        &invocation.process_nonce,
        0,
        &invocation.budget_ms.to_string(),
    );
    let mut out = String::with_capacity(
        2048usize
            .saturating_add(telemetry.candidate_events.len().saturating_mul(480))
            .saturating_add(telemetry.population_rows.len().saturating_mul(260)),
    );
    out.push_str("{\"schema\":\"qbr-lmr-evgap-root-v1\",\"status\":\"ok\",\"engine_sha\":");
    json::push_string(&mut out, env!("QBR_ENGINE_SHA"));
    out.push_str(",\"binary_sha256\":");
    json::push_string(&mut out, binary_sha256);
    out.push_str(",\"startup_provenance\":");
    json::push_string(&mut out, &startup_provenance);
    out.push_str(",\"feature_map_sha256\":");
    json::push_string(&mut out, &feature_map_sha256);
    out.push_str(",\"process_nonce\":");
    json::push_string(&mut out, &invocation.process_nonce);
    out.push_str(",\"process_call_proof\":");
    json::push_string(&mut out, &process_call_proof);
    out.push_str(",\"root_id\":");
    json::push_string(&mut out, &invocation.root_id);
    out.push_str(",\"state_sha256\":");
    json::push_string(&mut out, &invocation.root_id);
    let _ = write!(
        out,
        ",\"budget_ms\":{},\"accepted_process_attempt\":0,\"arm\":\"{}\",\"threads\":4,\"tt_mb\":64,\"fresh_process\":true,\"fixed_depth\":false,\"forced_depth\":false,\"wallq_tc\":{},\"active_rfp_depth\":4,\"treatment_active\":{},\"observation_active\":{},\"telemetry_available\":{},\"soundness_labels_collected\":{}",
        invocation.budget_ms,
        invocation.arm.as_str(),
        features.wallq_tc,
        invocation.arm.treatment_active(),
        invocation.arm.observation_active(),
        invocation.arm.telemetry_available(),
        invocation.arm.soundness_labels(),
    );
    out.push_str(",\"move\":");
    json::push_string(&mut out, &action_name(result.best_action));
    let _ = write!(
        out,
        ",\"score_cp\":{},\"completed_depth\":{},\"engine_elapsed_ns\":{},\"policy_overhead_ns\":{},\"all_lmr_reduction_events\":{},\"evgap_lmr_events\":{},\"distinct_candidate_nodes\":{},\"candidate_nodes_started_before_unwind\":{},\"candidate_nodes_completed\":{},\"candidate_nodes_unknown\":{},\"root_has_candidate\":{}",
        result.score,
        result.depth,
        engine_elapsed_ns,
        policy_overhead_ns,
        telemetry.all_lmr_reduction_events,
        telemetry.evgap_lmr_events,
        telemetry.distinct_candidate_nodes,
        telemetry.candidate_nodes_started_before_unwind,
        telemetry.candidate_nodes_completed,
        telemetry.candidate_nodes_unknown,
        telemetry.distinct_candidate_nodes != 0,
    );
    out.push_str(",\"population_rows\":[");
    for (index, row) in telemetry.population_rows.iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        let bucket = if row.opponent_walls_bucket == 0 {
            "0"
        } else {
            ">=1"
        };
        let _ = write!(
            out,
            "{{\"root_iteration_depth\":{},\"opponent_walls_bucket\":\"{}\",\"all_lmr_reduction_events\":{},\"evgap_lmr_events\":{},\"distinct_candidate_nodes\":{},\"candidate_nodes_started_before_unwind\":{},\"candidate_nodes_completed\":{},\"candidate_nodes_unknown\":{}}}",
            row.root_iteration_depth,
            bucket,
            row.all_lmr_reduction_events,
            row.evgap_lmr_events,
            row.distinct_candidate_nodes,
            row.candidate_nodes_started_before_unwind,
            row.candidate_nodes_completed,
            row.candidate_nodes_unknown,
        );
    }
    out.push_str("],\"lanes\":[");
    for lane_id in 0u8..4 {
        if lane_id != 0 {
            out.push(',');
        }
        let lane = telemetry
            .lanes
            .iter()
            .find(|lane| lane.lane_id == lane_id)
            .expect("validated LMR-EVGAP root telemetry has all four lanes");
        let _ = write!(
            out,
            "{{\"lane_id\":{},\"node_sequence_active\":{},\"node_sequence_contiguous\":{},\"node_entries\":{},\"snapshots\":[",
            lane_id,
            lane.node_sequence_active,
            lane.node_sequence_contiguous,
            lane.node_entries,
        );
        for (index, snapshot) in lane.snapshots.iter().enumerate() {
            if index != 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"depth\":{},\"cumulative_nodes\":{}}}",
                snapshot.depth, snapshot.cumulative_nodes,
            );
        }
        out.push_str("]}");
    }
    out.push_str("],\"candidate_events\":[");
    let mut events: Vec<_> = telemetry.candidate_events.iter().collect();
    events.sort_by_key(|event| (event.lane_id, event.lane_node_seq));
    for (index, event) in events.into_iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        let event_id = lmr_evgap_node_event_id(
            &invocation.root_id,
            invocation.budget_ms,
            event.lane_id,
            event.root_iteration_depth,
            event.lane_node_seq,
        );
        let bucket = if event.opponent_walls_bucket == 0 {
            "0"
        } else {
            ">=1"
        };
        let label = match event.completed_score_cp {
            Some(score) if score <= event.alpha0 => "true_fail_low",
            Some(_) => "false_fail_low",
            None => "unknown",
        };
        out.push_str("{\"schema\":\"qbr-lmr-evgap-candidate-event-v1\",\"node_event_id\":");
        json::push_string(&mut out, &event_id);
        let _ = write!(
            out,
            ",\"lane_id\":{},\"root_iteration_depth\":{},\"lane_node_seq\":{},\"alpha0\":{},\"beta0\":{},\"static_eval_cp\":{},\"low_gap_threshold_cp\":{},\"production_rfp_did_cut\":false,\"qualifying_late_wall_events\":{},\"opponent_walls_bucket\":\"{}\",\"started_before_deadline_unwind\":{},\"label\":\"{}\",\"completed_score_cp\":",
            event.lane_id,
            event.root_iteration_depth,
            event.lane_node_seq,
            event.alpha0,
            event.beta0,
            event.static_eval_cp,
            event.low_gap_threshold_cp,
            event.qualifying_late_wall_events,
            bucket,
            event.started_before_deadline_unwind,
            label,
        );
        match event.completed_score_cp {
            Some(score) => {
                let _ = write!(out, "{score}");
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn command_lmr_evgap_root(args: &[String]) -> Result<(), String> {
    let invocation = parse_lmr_evgap_root_invocation(args)?;
    let mut features = Features::default();
    features.threads = 4;
    features.set_lmr_evgap(invocation.arm.treatment_active());
    features.set_probe_lmr_evgap(invocation.arm.observation_active());
    let binary_path = env::current_exe()
        .map_err(|error| format!("cannot resolve LMR-EVGAP executable: {error}"))?;
    let binary_sha256 = sha256::hex_digest(
        &fs::read(&binary_path)
            .map_err(|error| format!("cannot hash LMR-EVGAP executable: {error}"))?,
    );
    let mut ctx = SearchContext::new_with_tt_mb(features.clone(), 64)?;
    ctx.warm_up_for_qbp(&invocation.state)?;
    ctx.configure_lmr_evgap_root_probe(invocation.arm.soundness_labels())?;

    {
        let mut stderr = io::stderr().lock();
        writeln!(
            stderr,
            "ready nonce {} root_id={} arm={} budget_ms={}",
            invocation.process_nonce,
            invocation.root_id,
            invocation.arm.as_str(),
            invocation.budget_ms,
        )
        .map_err(|error| format!("LMR-EVGAP ready write failed: {error}"))?;
        stderr
            .flush()
            .map_err(|error| format!("LMR-EVGAP ready flush failed: {error}"))?;
    }
    let mut run_line = String::new();
    let bytes = io::stdin()
        .lock()
        .read_line(&mut run_line)
        .map_err(|error| format!("LMR-EVGAP run read failed: {error}"))?;
    if bytes == 0 || !matches!(run_line.as_str(), "run\n" | "run\r\n") {
        return Err("LMR-EVGAP expected literal stdin line 'run'".to_owned());
    }

    let search_started = Instant::now();
    let tc = ctx.time_control_for_root(search_started, &invocation.state, invocation.budget_ms);
    let result = ctx.search(&invocation.state, &tc);
    let engine_elapsed_ns = search_started.elapsed().as_nanos();
    if !result.has_legal_move {
        return Err("LMR-EVGAP root search returned no legal move".to_owned());
    }
    if ctx.active_rfp_depth() != 4 {
        return Err("LMR-EVGAP live root did not resolve active_rfp_depth=4".to_owned());
    }
    let telemetry = &result
        .revived3_probe
        .as_deref()
        .ok_or_else(|| "LMR-EVGAP root search returned no telemetry".to_owned())?
        .lmr_evgap;
    if !telemetry.integrity_valid {
        return Err("LMR-EVGAP telemetry counter/sequence overflow".to_owned());
    }
    let mut seen_lanes = [false; 4];
    for lane in &telemetry.lanes {
        let index = usize::from(lane.lane_id);
        if index >= seen_lanes.len() || seen_lanes[index] {
            return Err("LMR-EVGAP lane telemetry is duplicate or out of range".to_owned());
        }
        seen_lanes[index] = true;
    }
    if !seen_lanes.into_iter().all(|present| present) {
        return Err("LMR-EVGAP root search did not return all four production lanes".to_owned());
    }
    let owner_depth = telemetry
        .lanes
        .iter()
        .find(|lane| lane.lane_id == 0)
        .and_then(|lane| lane.snapshots.last())
        .map_or(0, |snapshot| snapshot.depth);
    if owner_depth != result.depth {
        return Err("LMR-EVGAP owner depth differs from its lane snapshots".to_owned());
    }
    let base_overhead = if invocation.arm.telemetry_available() {
        telemetry.policy_overhead_nanos
    } else {
        0
    };
    let policy_overhead_ns = if invocation.arm.telemetry_available() {
        let formatting_started = Instant::now();
        let _ = lmr_evgap_root_json(
            &invocation,
            &features,
            &result,
            &binary_sha256,
            engine_elapsed_ns,
            base_overhead,
        );
        base_overhead
            .checked_add(formatting_started.elapsed().as_nanos())
            .ok_or_else(|| "LMR-EVGAP policy-overhead counter overflow".to_owned())?
    } else {
        0
    };
    let document = lmr_evgap_root_json(
        &invocation,
        &features,
        &result,
        &binary_sha256,
        engine_elapsed_ns,
        policy_overhead_ns,
    );
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{document}")
        .map_err(|error| format!("LMR-EVGAP stdout write failed: {error}"))?;
    stdout
        .flush()
        .map_err(|error| format!("LMR-EVGAP stdout flush failed: {error}"))?;
    Ok(())
}
/// Read a simple JSON string field from the flat, pinned JSONL schemas used
/// by Q11.  Their identifiers and canonical state strings are ASCII and never
/// contain escapes; reject an escape rather than silently parse a different
/// value if the artifact schema ever changes.
fn json_line_string<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let (_, rest) = line.split_once(&needle)?;
    let rest = rest.trim_start().strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    let value = &rest[..end];
    (!value.contains('\\')).then_some(value)
}

/// Read a simple signed JSON integer from the pinned Q11 feature schema.
fn json_line_i32(line: &str, key: &str) -> Option<i32> {
    let needle = format!("\"{key}\"");
    let (_, rest) = line.split_once(&needle)?;
    let rest = rest.trim_start().strip_prefix(':')?.trim_start();
    let end = rest
        .find(|character: char| !matches!(character, '-' | '0'..='9'))
        .unwrap_or(rest.len());
    (end > 0).then(|| rest[..end].parse().ok()).flatten()
}

fn write_batch_record(out: &mut String, state: State) {
    let canonical = state.to_canonical_string();
    let topology = Topology::from_walls(state.h, state.v);
    let mut legal = MoveList::new();
    legal_actions(&state, &mut legal);

    out.push_str("{\"echo\":");
    json::push_string(out, &canonical);
    let _ = write!(
        out,
        ",\"winner\":{},\"dist0\":{},\"dist1\":{},\"legal\":[",
        winner(&state),
        distance_to_row(&topology, state.p0, 8),
        distance_to_row(&topology, state.p1, 0),
    );
    for index in 0..legal.len() {
        if index != 0 {
            out.push(',');
        }
        json::push_string(out, &action_name(legal.get(index)));
    }
    out.push_str("],\"childHash\":[");
    for index in 0..legal.len() {
        if index != 0 {
            out.push(',');
        }
        let child = state.apply(legal.get(index));
        let child_text = child.to_canonical_string();
        let _ = write!(out, "{}", fnv1a64(&child_text));
    }
    out.push_str("]}");
}

fn search_context_with_features(
    args: &[String],
    features: Features,
) -> Result<SearchContext, String> {
    match parse_tt_mb(args)? {
        Some(tt_mb) => SearchContext::new_with_tt_mb(features, tt_mb),
        None => SearchContext::try_new(features),
    }
}

/// Parse an optional positive `--tt-mb N`; repeated options use the last value.
fn parse_tt_mb(args: &[String]) -> Result<Option<usize>, String> {
    let mut tt_mb = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--tt-mb" => {
                let raw = args
                    .get(index + 1)
                    .ok_or_else(|| "--tt-mb requires a positive integer".to_owned())?;
                let value = raw
                    .parse::<usize>()
                    .map_err(|_| "--tt-mb requires a positive integer".to_owned())?;
                if value == 0 {
                    return Err("--tt-mb must be greater than zero".to_owned());
                }
                tt_mb = Some(value);
                index += 2;
            }
            // Do not reinterpret feature/seed values as top-level options.
            "--feature" | "--seed" => index += 2,
            _ => index += 1,
        }
    }
    Ok(tt_mb)
}

/// Persistent QBP play/probe protocol: qbr qbp [--tt-mb N], then id,
/// nonce <32-lower-hex>, genmove <ms> <state>, gendepth <depth> <state>,
/// exactmoves <state>, newgame, or quit on stdin. The nonce command is an
/// evidence-only challenge/echo and does not enter search state.
fn command_qbp(args: &[String]) -> Result<(), String> {
    let features = Features::parse(&args[2..])?;
    let probe_race2w_requires_nonce = features.probe_race2w();
    let probe_ztail_requires_nonce = features.probe_ztail_ord();
    let probe_lmr_evgap_requires_nonce =
        features.probe_lmr_evgap() || features.lmr_evgap();
    let wallq_tc_provenance = (features.wallq_tc
        || probe_race2w_requires_nonce
        || probe_ztail_requires_nonce
        || probe_lmr_evgap_requires_nonce)
        .then(|| wallq_tc_provenance_line(&features));
    // §4.2 emission: root-window/aspiration facts survive the move of
    // `features` into the context.
    let gendepth_aspiration = features.aspiration;
    let mut ctx = search_context_with_features(&args[2..], features)?;
    ctx.warm_up_for_qbp(&start_state())?;
    if let Some(provenance) = wallq_tc_provenance {
        // stderr is protocol-safe. This one startup line binds the source and
        // resolved feature map for every following WALLQ-TC telemetry row.
        eprintln!("{provenance}");
    }

    let stdin = io::stdin();
    let mut out = io::stdout();
    let mut process_nonce: Option<String> = None;
    let mut genmove_sequence = 0_u64;
    for line in stdin.lock().lines() {
        let line = line.map_err(|error| format!("stdin read failed: {error}"))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "quit" {
            break;
        }
        if line == "id" {
            writeln!(out, "id qbr").map_err(|e| format!("stdout write failed: {e}"))?;
            out.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
            continue;
        }
        if line == "newgame" {
            // Probe streams use this only at a true source-game boundary.
            // A fresh harness process starts with both learning and TT empty,
            // so reproduce both halves of that production boundary here.
            ctx.clear_tt();
            ctx.begin_new_game();
            writeln!(out, "ready newgame")
                .map_err(|e| format!("stdout write failed: {e}"))?;
            out.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
            continue;
        }

        let parts: Vec<&str> = line.split_whitespace().collect();
        let reply = match parts.as_slice() {
            ["nonce", nonce] if process_nonce.is_none() && valid_process_nonce(nonce) => {
                process_nonce = Some((*nonce).to_owned());
                eprintln!("info process_nonce={nonce}");
                format!("ready nonce {nonce}")
            }
            ["nonce", _] => "error malformed or repeated nonce request".to_owned(),
            ["genmove", budget_ms, state_text] => {
                if let Some(error) = qbp_probe_nonce_error(
                    probe_race2w_requires_nonce,
                    probe_ztail_requires_nonce,
                    probe_lmr_evgap_requires_nonce,
                    process_nonce.is_some(),
                    "genmove",
                ) {
                    error
                } else {
                    if let Some(nonce) = process_nonce.as_deref() {
                        eprintln!("{}", qbp_genmove_proof(nonce, genmove_sequence, budget_ms));
                        genmove_sequence = genmove_sequence.saturating_add(1);
                    }
                    if let Some(node_text) = budget_ms.strip_prefix("nodes=") {
                        // NODEGEN-1 (AMENDMENT G-1): node-limited invocation.
                        // The budget token is `nodes=<N>`; every plain
                        // integer token keeps the frozen movetime path
                        // byte-for-byte.
                        match (node_text.parse::<u64>(), parse_state(state_text)) {
                            (Ok(node_budget), Some(state)) if node_budget > 0 => {
                                match ctx.validate_nnue_state(&state) {
                                    Ok(()) => qbp_move_reply(&genmove_nodes(
                                        &mut ctx,
                                        &state,
                                        node_budget,
                                    )),
                                    Err(error) => {
                                        format!("error invalid nnue state: {error}")
                                    }
                                }
                            }
                            _ => "error malformed genmove request".to_owned(),
                        }
                    } else {
                        match (budget_ms.parse::<u64>(), parse_state(state_text)) {
                            (Ok(ms), Some(state)) => match ctx.validate_nnue_state(&state) {
                                Ok(()) => qbp_move_reply(&genmove(&mut ctx, &state, ms)),
                                Err(error) => format!("error invalid nnue state: {error}"),
                            },
                            _ => "error malformed genmove request".to_owned(),
                        }
                    }
                }
            }
            ["gendepth", depth, state_text] => {
                if let Some(error) = qbp_probe_nonce_error(
                    probe_race2w_requires_nonce,
                    probe_ztail_requires_nonce,
                    probe_lmr_evgap_requires_nonce,
                    process_nonce.is_some(),
                    "gendepth",
                ) {
                    error
                } else {
                    match (depth.parse::<u32>(), parse_state(state_text)) {
                        (Ok(depth), Some(state)) if depth > 0 => {
                            match ctx.validate_nnue_state(&state) {
                                Ok(()) => {
                                    let result = ctx.search(
                                        &state,
                                        &TimeControl {
                                            max_depth: depth,
                                            allotted_budget_ms: None,
                                            soft_deadline: None,
                                            hard_deadline: None,
                                        },
                                    );
                                    // v2 target-law §4.2 metadata, emitted from the
                                    // ENGINE'S OWN score representation (the MATE
                                    // band is the engine's proof encoding — this is
                                    // reporting, not consumer-side inference). New
                                    // stdout line; existing info/reply unchanged.
                                    // §4.2 full field set. tree_signature is a
                                    // deterministic digest of the semantic search
                                    // outputs; clean_context echoes the process
                                    // nonce so every record binds its isolated
                                    // process identity.
                                    let gd_complete = result.depth >= depth;
                                    let gd_term = if gd_complete { "depth_complete" } else { "iteration_partial" };
                                    let gd_window = if gendepth_aspiration { "aspiration" } else { "full" };
                                    let gd_ctxid = process_nonce.as_deref().unwrap_or("none");
                                    let gd_sig = fnv1a64(&format!(
                                        "gd1|{}|{}|{}|{}|{}",
                                        result.score, result.nodes, result.depth,
                                        result.seldepth, result.evals,
                                    ));
                                    // Race-proof band (magnitude = 20_000 - ply
                                    // - 2*distance, search.rs race layers): typed
                                    // as PROOF_EXACT with distance in race units.
                                    // 15_000 sits far above any ordinary eval and
                                    // safely below the band floor.
                                    let race_proof = result.score.abs() >= 15_000
                                        && result.score.abs() < MATE_THRESHOLD;
                                    if race_proof {
                                        println!(
                                            "info score_type=PROOF_EXACT proof_kind={} proof_distance_plies={} completed_depth={} requested_depth={depth} iteration_complete={} score_cs={} nodes={} seldepth={} evaluations={} root_window={gd_window} aspiration_used={gendepth_aspiration} termination_reason=proof_stop score_frame=stm_centisteps tree_signature={gd_sig} clean_context={gd_ctxid}",
                                            if result.score > 0 { "win" } else { "loss" },
                                            20_000 - result.score.abs(),
                                            result.depth,
                                            gd_complete,
                                            result.score,
                                            result.nodes,
                                            result.seldepth,
                                            result.evals,
                                        );
                                    } else if result.score.abs() >= MATE_THRESHOLD {
                                        println!(
                                            "info score_type=PROOF_EXACT proof_kind={} proof_distance_plies={} completed_depth={} requested_depth={depth} iteration_complete={} score_cs={} nodes={} seldepth={} evaluations={} root_window={gd_window} aspiration_used={gendepth_aspiration} termination_reason={gd_term} score_frame=stm_centisteps tree_signature={gd_sig} clean_context={gd_ctxid}",
                                            if result.score > 0 { "win" } else { "loss" },
                                            MATE - result.score.abs(),
                                            result.depth,
                                            gd_complete,
                                            result.score,
                                            result.nodes,
                                            result.seldepth,
                                            result.evals,
                                        );
                                    } else {
                                        println!(
                                            "info score_type=DEPTH_POINT completed_depth={} requested_depth={depth} iteration_complete={} score_cs={} nodes={} seldepth={} evaluations={} root_window={gd_window} aspiration_used={gendepth_aspiration} termination_reason={gd_term} score_frame=stm_centisteps tree_signature={gd_sig} clean_context={gd_ctxid}",
                                            result.depth,
                                            gd_complete,
                                            result.score,
                                            result.nodes,
                                            result.seldepth,
                                            result.evals,
                                        );
                                    }
                                    emit_qbp_info(&result);
                                    qbp_move_reply(&result)
                                }
                                Err(error) => format!("error invalid nnue state: {error}"),
                            }
                        }
                        _ => "error malformed gendepth request".to_owned(),
                    }
                }
            }
            // CAT-ROOT design-pass probe (zero-game instrumentation): dump
            // the ordinary fresh root ordering, per-move CAT bias, and the
            // post-CAT index for one position. Never consulted by search or
            // match play; deterministic after `newgame`.
            ["catprobe", state_text] => match parse_state(state_text) {
                Some(state) => match ctx.cat_design_root_probe(&state) {
                    Ok(json) => json,
                    Err(error) => format!("error catprobe: {error}"),
                },
                None => "error malformed catprobe request".to_owned(),
            },
            // SOL-1 KERNEL-COST-CARD probe (measurement-only, this branch):
            // classify one root against the exact-label kernel and time it.
            // Cold cost clears the fixed-topology LRU first, so the reply
            // prices full retrograde construction; warm repeats price cache
            // hits. Never consulted by search or match play.
            ["exactlabel", iters_text, state_text] => {
                match (iters_text.parse::<u32>(), parse_state(state_text)) {
                    (Ok(iters), Some(state)) if iters <= 1000 => {
                        race::clear_exact_table_cache();
                        let cold_start = Instant::now();
                        let cold = exact_label(&state);
                        let cold_nanos = cold_start.elapsed().as_nanos();
                        match cold {
                            Some(label) => {
                                let mut warm_nanos: Vec<u128> =
                                    Vec::with_capacity(iters as usize);
                                let mut warm_consistent = true;
                                for _ in 0..iters {
                                    let warm_start = Instant::now();
                                    let warm = exact_label(&state);
                                    warm_nanos.push(warm_start.elapsed().as_nanos());
                                    warm_consistent &= warm == Some(label);
                                }
                                let mut json = format!(
                                    "{{\"available\":true,\"kind\":\"{}\",\"value\":{},\"class\":{},\"cold_nanos\":{cold_nanos},\"warm_consistent\":{warm_consistent},\"warm_nanos\":[",
                                    label.kind,
                                    label.value,
                                    label.value.signum(),
                                );
                                for (index, nanos) in warm_nanos.iter().enumerate() {
                                    if index != 0 {
                                        json.push(',');
                                    }
                                    let _ = write!(json, "{nanos}");
                                }
                                json.push_str("]}");
                                json
                            }
                            None => format!(
                                "{{\"available\":false,\"cold_nanos\":{cold_nanos}}}"
                            ),
                        }
                    }
                    _ => "error malformed exactlabel request".to_owned(),
                }
            }
            ["exactmoves", state_text] => match parse_state(state_text) {
                Some(state) => match exact_action_labels(&state) {
                    Some((root, best_score, labels)) => {
                        let mut json = format!(
                            "{{\"available\":true,\"kind\":\"{}\",\"root_score\":{},\"best_action_score\":{},\"actions\":[",
                            root.kind, root.value, best_score
                        );
                        for (index, label) in labels.iter().enumerate() {
                            if index != 0 {
                                json.push(',');
                            }
                            let _ = write!(
                                json,
                                "{{\"move\":\"{}\",\"score\":{},\"optimal\":{}}}",
                                action_name(label.action),
                                label.value,
                                label.value == best_score,
                            );
                        }
                        json.push_str("]}");
                        json
                    }
                    None => "{\"available\":false}".to_owned(),
                },
                None => "error malformed exactmoves request".to_owned(),
            },
            _ => format!("error unknown command: {line}"),
        };
        writeln!(out, "{reply}").map_err(|e| format!("stdout write failed: {e}"))?;
        out.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
    }
    Ok(())
}

fn genmove(ctx: &mut SearchContext, state: &State, budget_ms: u64) -> SearchResult {
    let start = Instant::now();
    let tc = ctx.time_control_for_root(start, state, budget_ms);
    let result = ctx.search(state, &tc);
    // Debug telemetry is stderr-only; stdout carries protocol lines exclusively.
    emit_qbp_info(&result);
    result
}

/// NODEGEN-1 (AMENDMENT G-1): one node-limited root search with NO clock
/// input. The time control is the deadline-free, budgetless fixed-depth
/// envelope (`gendepth`/bench shape), so every movetime-gated resolver —
/// WALLQ-TC's TC resolution, LMP50-N16, PRED-CAL-50, RFP-TC-ADAPTIVE,
/// TM2, predictive start — receives an absent budget and stays provably
/// inert. The search stops when the owner lane's node counter (the same
/// counter the bench signature sums) reaches the budget, aborting the
/// in-flight iteration exactly as the hard deadline would.
fn genmove_nodes(ctx: &mut SearchContext, state: &State, node_budget: u64) -> SearchResult {
    ctx.set_root_node_limit(Some(node_budget));
    let tc = TimeControl {
        max_depth: 64,
        allotted_budget_ms: None,
        soft_deadline: None,
        hard_deadline: None,
    };
    let result = ctx.search(state, &tc);
    emit_qbp_info(&result);
    // Evidence line for the G-1 inertness certification: the literal inputs
    // every movetime gate resolved from, plus the fired/inert outcomes.
    let format_option_ms = |value: Option<u64>| match value {
        Some(ms) => ms.to_string(),
        None => "none".to_owned(),
    };
    eprintln!(
        "info nodegen_active=1 nodegen_budget_nodes={} nodegen_main_nodes={} nodegen_total_nodes={} nodegen_gate_allotted_budget_ms=none nodegen_gate_soft_deadline=none nodegen_gate_hard_deadline=none nodegen_wallq_tc_budget_ms={} nodegen_lmp_tc_n16_budget_ms={} nodegen_pred_cal_budget_ms={} nodegen_wallq_tc_active_lanes={} nodegen_wallq_tc_fires={} nodegen_lmp_tc_n16_active={} nodegen_pred_cal_active={} nodegen_prime_cmh_root_reset_active={}",
        node_budget,
        result.main_nodes,
        result.nodes,
        format_option_ms(result.wallq_tc_budget_ms),
        format_option_ms(result.lmp_tc_n16_budget_ms),
        format_option_ms(result.pred_cal.requested_budget_ms),
        result.wallq_tc_active_lanes,
        result.wallq_tc_fires,
        u8::from(result.lmp_tc_n16_active),
        u8::from(result.pred_cal.active),
        u8::from(result.prime_cmh_root_reset.active),
    );
    result
}


/// Parse an optional evidence-only challenge for standalone probe commands.
/// It is deliberately excluded from search state and the feature map.
fn parse_probe_nonce(args: &[String]) -> Result<Option<String>, String> {
    let mut nonce = None;
    let mut index = 0usize;
    while index < args.len() {
        if args[index] == "--probe-nonce" {
            if nonce.is_some() {
                return Err("--probe-nonce may appear only once".to_owned());
            }
            let value = args
                .get(index + 1)
                .ok_or_else(|| "--probe-nonce requires 32 lowercase hex characters".to_owned())?;
            if !valid_process_nonce(value) {
                return Err("--probe-nonce requires 32 lowercase hex characters".to_owned());
            }
            nonce = Some(value.clone());
            index += 2;
        } else if matches!(args[index].as_str(), "--feature" | "--seed" | "--tt-mb") {
            index += 2;
        } else {
            index += 1;
        }
    }
    Ok(nonce)
}
fn valid_process_nonce(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn qbp_probe_nonce_error(
    probe_race2w: bool,
    probe_ztail: bool,
    probe_lmr_evgap: bool,
    nonce_present: bool,
    request: &str,
) -> Option<String> {
    if nonce_present {
        None
    } else if probe_race2w {
        Some(format!("error RACE2W probe requires nonce before {request}"))
    } else if probe_ztail {
        Some(format!("error ZTAIL probe requires nonce before {request}"))
    } else if probe_lmr_evgap {
        Some(format!(
            "error LMR-EVGAP probe requires nonce before {request}"
        ))
    } else {
        None
    }
}

/// Evidence-only echo of the literal budget token received for this genmove.
/// Keeping the proof formatter separate makes its search-state inertness
/// explicit and lets protocol consumers bind each reply to the engine-seen
/// budget rather than trusting the caller's own record.
fn qbp_genmove_proof(nonce: &str, sequence: u64, budget_ms: &str) -> String {
    format!("info process_nonce={nonce} genmove_sequence={sequence} genmove_budget_ms={budget_ms}")
}

fn qbp_move_reply(result: &SearchResult) -> String {
    if result.has_legal_move {
        format!("move {}", action_name(result.best_action))
    } else {
        "nomove".to_owned()
    }
}

#[inline]
fn revived3_info_active(result: &SearchResult) -> bool {
    result.revived3_probe.as_deref().is_some_and(|telemetry| {
        telemetry.race2w.active
            || telemetry.ztail.active
            || telemetry.lmr_evgap.observation_active
    })
}

fn emit_qbp_info(result: &SearchResult) {
    if result.cat_root.active
        || result.partial_root.active
        || result.lmp_tc_n16_enabled
        || result.pred_cal.enabled
        || result.smp_depth.active
        || result.root_prevbound.active
        || result.tt_gen.active
        || result.prime_cmh_root_reset.active
        || revived3_info_active(result)
    {
        eprintln!("{}", qbp_info_with_policy_overhead(result));
    } else {
        eprintln!("{}", QbpInfo(result));
    }
}

/// Parse feature argv without constructing a search context and emit the exact
/// versioned record bytes (hex encoded) together with their Rust SHA-256.
fn command_effective_feature_map(args: &[String]) -> Result<(), String> {
    let features = Features::parse(&args[2..])?;
    println!("{}", effective_feature_map_report(&features));
    Ok(())
}

fn effective_feature_map_report(features: &Features) -> String {
    let bytes = features.effective_feature_map_bytes();
    format!(
        "{{\"schema\":\"{}\",\"bytes_hex\":\"{}\",\"sha256\":\"{}\"}}",
        EFFECTIVE_FEATURE_MAP_SCHEMA,
        lower_hex(&bytes),
        sha256::hex_digest(&bytes),
    )
}

fn lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut result = String::with_capacity(bytes.len().saturating_mul(2));
    for &byte in bytes {
        result.push(HEX[(byte >> 4) as usize] as char);
        result.push(HEX[(byte & 0x0f) as usize] as char);
    }
    result
}

/// Build the active-arm stderr record once and charge that actual formatting
/// work to the policy overhead.  Serializing the terminal counter itself and
/// stderr I/O are excluded; neither can be timed without recursively changing
/// the value being serialized, and stderr I/O occurs outside the search arm.
fn qbp_info_with_policy_overhead(result: &SearchResult) -> String {
    debug_assert!(
        result.cat_root.active
            || result.partial_root.active
            || result.lmp_tc_n16_enabled
            || result.pred_cal.enabled
            || result.smp_depth.active
            || result.root_prevbound.active
            || result.tt_gen.active
            || result.prime_cmh_root_reset.active
            || revived3_info_active(result)
    );
    let started = Instant::now();
    let info = QbpInfo(result).to_string();
    let formatting_nanos = started.elapsed().as_nanos();
    let policy_nanos = result
        .cat_root
        .self_nanos()
        .saturating_add(result.partial_root.overhead_nanos)
        .saturating_add(result.lmp_tc_n16_overhead_nanos)
        .saturating_add(result.pred_cal.overhead_nanos)
        .saturating_add(result.smp_depth.overhead_nanos)
        .saturating_add(result.root_prevbound.overhead_nanos)
        .saturating_add(result.tt_gen.overhead_nanos)
        .saturating_add(result.prime_cmh_root_reset.reset_nanos)
        .saturating_add(
            result
                .revived3_probe
                .as_deref()
                .map_or(0, |telemetry| telemetry.race2w.solver_nanos),
        )
        .saturating_add(
            result
                .revived3_probe
                .as_deref()
                .map_or(0, |telemetry| telemetry.lmr_evgap.policy_overhead_nanos),
        )
        .saturating_add(formatting_nanos);
    format!("{info} policy_overhead_ns={policy_nanos}")
}

/// Provenance line required for WALLQ-TC's output-only mode-isolation probe.
/// The feature map has already passed the parser and any command-local
/// normalization (bench's forced single thread, for example) before callers
/// invoke this helper.
fn wallq_tc_provenance_line(features: &Features) -> String {
    format!(
        "info engine_sha={} effective_feature_map_sha256={}",
        env!("QBR_ENGINE_SHA"),
        features.effective_feature_map_hash(),
    )
}

/// QBP telemetry for one completed root search.
///
/// `score` passes through the root search score unchanged, including mate-band
/// values. It is measured in centisteps from the position's side-to-move (`stm`)
/// frame.
struct QbpInfo<'a>(&'a SearchResult);

impl fmt::Display for QbpInfo<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let result = self.0;
        let revived3 = result.revived3_probe.as_deref();
        write!(
            out,
            "info depth={} nodes={} main_nodes={} helper_nodes={} threads={} score={} score_frame=stm d4_fires={} wallq_tc_budget_ms=",
            result.depth,
            result.nodes,
            result.main_nodes,
            result.nodes.saturating_sub(result.main_nodes),
            result.threads,
            result.score,
            result.d4_fires,
        )?;
        match result.wallq_tc_budget_ms {
            Some(budget_ms) => write!(out, "{budget_ms}")?,
            None => out.write_str("none")?,
        }
        write!(
            out,
            " wallq_tc_active_lanes={} wallq_tc_fires={}",
            result.wallq_tc_active_lanes,
            result.wallq_tc_fires,
        )?;
        if result.cat_root.active {
            write!(
                out,
                " cat_root_active=1 cat_root_decompositions={} cat_root_corridors={} cat_root_corridor_cells={} cat_root_watched_entrances={} cat_root_biased_moves={} cat_root_squeeze_events={} cat_root_seizure_events={} cat_root_handoff_events={} cat_root_max_abs_bias_cp={} cat_root_ordering_applications={} cat_root_ordering_reorders={} cat_root_decomposition_ns={} cat_root_derivation_ns={} cat_root_preparation_ns={} cat_root_ordering_ns={} cat_root_plumbing_ns={} cat_root_self_ns={}",
                result.cat_root.decompositions,
                result.cat_root.corridors,
                result.cat_root.corridor_cells,
                result.cat_root.watched_entrances,
                result.cat_root.biased_moves,
                result.cat_root.squeeze_events,
                result.cat_root.seizure_events,
                result.cat_root.handoff_events,
                result.cat_root.max_abs_bias_cp,
                result.cat_root.ordering_applications,
                result.cat_root.ordering_reorders,
                result.cat_root.decomposition_nanos,
                result.cat_root.derivation_nanos,
                result.cat_root.preparation_nanos,
                result.cat_root.ordering_nanos,
                result.cat_root.plumbing_nanos,
                result.cat_root.self_nanos(),
            )?;
        }
        if result.prime_cmh_root_reset.active {
            write!(
                out,
                " prime_cmh_root_reset_active=1 prime_cmh_root_reset_lanes={} prime_cmh_root_reset_entries_cleared={} prime_cmh_root_reset_full_clear_lanes={} prime_cmh_root_reset_ns={}",
                result.prime_cmh_root_reset.lanes,
                result.prime_cmh_root_reset.entries_cleared,
                result.prime_cmh_root_reset.full_clear_lanes,
                result.prime_cmh_root_reset.reset_nanos,
            )?;
        }
        if let Some(race2w) = revived3.map(|telemetry| &telemetry.race2w) {
            if race2w.active {
                write!(
                    out,
                    " race2w_probe_active=1 race2w_calls={} race2w_layer0_fires={} race2w_layer2_fires={} race2w_marginal_fires={} race2w_solver_ns={}",
                    race2w.calls,
                    race2w.layer0_fires,
                    race2w.layer2_fires,
                    race2w.layer0_fires.saturating_add(race2w.layer2_fires),
                    race2w.solver_nanos,
                )?;
            }
        }
        if let Some(ztail) = revived3.map(|telemetry| &telemetry.ztail) {
            if ztail.active {
                write!(
                    out,
                    " ztail_probe_active=1 ztail_lmp_pruned_moves={} ztail_lmp_pruned_zero_nontight_walls={} ztail_interior_gt6_nodes={} ztail_zero_group_boundary_straddle_nodes={} ztail_order_calls={} ztail_order_self_ns={}",
                    ztail.lmp_pruned_moves,
                    ztail.lmp_pruned_zero_nontight_walls,
                    ztail.interior_gt6_nodes,
                    ztail.zero_group_boundary_straddle_nodes,
                    ztail.order_calls,
                    ztail.order_self_nanos,
                )?;
            }
        }
        if result.lmp_tc_n16_enabled {
            out.write_str(" lmp_tc_n16_enabled=1 lmp_tc_requested_ms=")?;
            match result.lmp_tc_n16_budget_ms {
                Some(budget_ms) => write!(out, "{budget_ms}")?,
                None => out.write_str("none")?,
            }
            write!(
                out,
                " lmp_tc_n16_active={} lmp_n={} lmp_tc_n16_lanes={} lmp_tc_n16_pruned={} lmp_tc_n16_overhead_ns={}",
                u8::from(result.lmp_tc_n16_active),
                result.lmp_n,
                result.lmp_tc_n16_fires,
                u8::from(result.lmp_tc_n16_fires > 0),
                result.lmp_tc_n16_overhead_nanos,
            )?;
        }
        let pred_cal = &result.pred_cal;
        if pred_cal.enabled {
            write!(
                out,
                " pred_cal_enabled=1 pred_cal_arm={} pred_cal_active={} pred_cal_requested_ms=",
                pred_cal.arm,
                u8::from(pred_cal.active),
            )?;
            match pred_cal.requested_budget_ms {
                Some(budget_ms) => write!(out, "{budget_ms}")?,
                None => out.write_str("none")?,
            }
            write!(
                out,
                " pred_cal_c_num={} pred_cal_c_den={} pred_cal_decision={} pred_cal_incumbent_blocked={} pred_cal_arm_admitted={} pred_cal_arm_blocked={} pred_cal_arm_only_blocked={} pred_cal_decision_depth={} pred_cal_incumbent_move={} pred_cal_incumbent_score={} pred_cal_incumbent_depth={} pred_cal_baseline_estimate_ns={} pred_cal_arm_estimate_ns={} pred_cal_remaining_ns={} pred_cal_ratios_observed={} pred_cal_median_ratio_num={} pred_cal_median_ratio_den={} pred_cal_iteration_started={} pred_cal_iteration_completed={} pred_cal_iteration_completed_within_hard={} pred_cal_iteration_aborted={} pred_cal_actual_iteration_ns={} pred_cal_final_changed={} pred_cal_authoritative_override={} pred_cal_overhead_ns={}",
                pred_cal.calibration_num,
                pred_cal.calibration_den,
                u8::from(pred_cal.decision_recorded),
                u8::from(pred_cal.incumbent_blocked),
                u8::from(pred_cal.arm_admitted),
                u8::from(pred_cal.arm_blocked),
                u8::from(pred_cal.arm_only_blocked),
                pred_cal.decision_depth,
                if result.has_legal_move {
                    action_name(pred_cal.incumbent_move)
                } else {
                    "none".to_owned()
                },
                pred_cal.incumbent_score,
                pred_cal.incumbent_depth,
                pred_cal.baseline_estimate_nanos,
                pred_cal.arm_estimate_nanos,
                pred_cal.remaining_nanos,
                pred_cal.ratios_observed,
                pred_cal.median_ratio_num,
                pred_cal.median_ratio_den,
                u8::from(pred_cal.iteration_started),
                u8::from(pred_cal.iteration_completed),
                u8::from(pred_cal.iteration_completed_within_hard),
                u8::from(pred_cal.iteration_aborted),
                pred_cal.actual_iteration_nanos,
                u8::from(pred_cal.final_changed),
                u8::from(pred_cal.authoritative_override),
                pred_cal.overhead_nanos,
            )?;
        }
        let partial = &result.partial_root;
        if partial.active {
            write!(
                out,
                " partial_root_active=1 guard_bypassed={} guard={} incumbent_move={} incumbent_score={} incumbent_depth={} extra_completed={} extra_aborted={} verified_full_window_nonincumbents={} qualifying_full_window={} candidate_move=",
                u8::from(partial.guard_bypassed),
                partial.guard,
                if result.has_legal_move {
                    action_name(partial.incumbent_move)
                } else {
                    "none".to_owned()
                },
                partial.incumbent_score,
                partial.incumbent_depth,
                u8::from(partial.extra_completed),
                u8::from(partial.extra_aborted),
                partial.verified_full_window_nonincumbents,
                partial.qualifying_full_window,
            )?;
            match partial.candidate_move {
                Some(action) => out.write_str(&action_name(action))?,
                None => out.write_str("none")?,
            }
            out.write_str(" candidate_score=")?;
            match partial.candidate_score {
                Some(score) => write!(out, "{score}")?,
                None => out.write_str("none")?,
            }
            write!(
                out,
                " bound_above_incumbent={} adopted={} adoption_bound_only={} final_changed={} authoritative_override={} helper_lanes={} helper_overhead_ns={} overhead_ns={}",
                partial.bound_above_incumbent,
                u8::from(partial.adopted),
                u8::from(partial.adoption_bound_only),
                u8::from(partial.final_changed),
                u8::from(partial.authoritative_override),
                partial.helper_lanes,
                partial.helper_overhead_nanos,
                partial.overhead_nanos,
            )?;
        }
        let smp = &result.smp_depth;
        if smp.active {
            let immediate = smp.productive[0];
            let tt_move_cutoff = smp.productive[1];
            let root_first = smp.productive[2];
            let productive_uses = immediate
                .total
                .saturating_add(tt_move_cutoff.total)
                .saturating_add(root_first.total);
            let productive_attributed = immediate
                .attributed
                .saturating_add(tt_move_cutoff.attributed)
                .saturating_add(root_first.attributed);
            let productive_helper = immediate
                .helper
                .saturating_add(tt_move_cutoff.helper)
                .saturating_add(root_first.helper);
            write!(
                out,
                " smp_ladder_arm={} smp_sample_bits={} smp_lane_incidences={} smp_unique_keys={} smp_duplicate_surplus={} smp_productive_uses={} smp_productive_attributed={} smp_productive_helper={} smp_productive_immediate={} smp_productive_immediate_attributed={} smp_productive_immediate_helper={} smp_productive_tt_move_cutoff={} smp_productive_tt_move_cutoff_attributed={} smp_productive_tt_move_cutoff_helper={} smp_productive_root_first={} smp_productive_root_first_attributed={} smp_productive_root_first_helper={} smp_writer_events={} smp_writer_unknown={} smp_writer_ambiguous={} smp_overhead_ns={}",
                smp.arm,
                smp.sample_bits,
                smp.lane_incidences,
                smp.unique_keys,
                smp.duplicate_surplus,
                productive_uses,
                productive_attributed,
                productive_helper,
                immediate.total,
                immediate.attributed,
                immediate.helper,
                tt_move_cutoff.total,
                tt_move_cutoff.attributed,
                tt_move_cutoff.helper,
                root_first.total,
                root_first.attributed,
                root_first.helper,
                smp.writer_events,
                smp.writer_unknown,
                smp.writer_ambiguous,
                smp.overhead_nanos,
            )?;
        }
        let prevbound = &result.root_prevbound;
        if prevbound.active {
            write!(
                out,
                " root_prevbound_active=1 attempt_depth={} attempt_completed={} attempt_aborted={} attempts={} verified_full_window_nonincumbents={} bound_above_incumbent={} qualifying_full_window={} all_iterations_verified_full_window_nonincumbents={} all_iterations_bound_above_incumbent={} all_iterations_qualifying_full_window={} overhead_ns={}",
                prevbound.attempt_depth,
                u8::from(prevbound.attempt_completed),
                u8::from(prevbound.attempt_aborted),
                prevbound.attempts,
                prevbound.verified_full_window_nonincumbents,
                prevbound.bound_above_incumbent,
                prevbound.qualifying_full_window,
                prevbound.all_iterations_verified_full_window_nonincumbents,
                prevbound.all_iterations_bound_above_incumbent,
                prevbound.all_iterations_qualifying_full_window,
                prevbound.overhead_nanos,
            )?;
        }
        let rep0 = &result.rep0;
        if rep0.active {
            write!(
                out,
                " rep0_nodes={} rep0_fires={} rep0_roots_touched={} rep0_tt_stores={} rep0_tt_stores_suppressed={}",
                rep0.nodes,
                rep0.fires,
                rep0.roots_touched,
                rep0.tt_stores,
                rep0.tt_stores_suppressed,
            )?;
        }
        let tt_gen = &result.tt_gen;
        if tt_gen.active {
            write!(
                out,
                " tt_gen_generation={} tt_gen_stores_attempted={} tt_gen_stores_blocked_deeper={} tt_gen_stores_blocked_deeper_stale_true={} tt_gen_stores_blocked_deeper_stale_mod4={} tt_gen_stores_blocked_deeper_stale_alien_true={} tt_gen_stores_blocked_deeper_stale_alien_mod4={} tt_gen_probes={} tt_gen_hits={} tt_gen_hits_stale_true={} tt_gen_hits_stale_mod4={} tt_gen_bound_cutoffs={} tt_gen_stale_hits_causing_bound_cutoff_true={} tt_gen_stale_hits_causing_bound_cutoff_mod4={} tt_gen_stale_hits_supplying_adopted_tt_move_true={} tt_gen_stale_hits_supplying_adopted_tt_move_mod4={} tt_gen_exact_evicted_by_deeper_nonexact={} tt_gen_occupancy_sample_slots={} tt_gen_occupancy_occupied={} tt_gen_occupancy_stale_true={} tt_gen_occupancy_stale_mod4={} tt_gen_alien_sample_eligible={} tt_gen_alien_checks={} tt_gen_alien_accepts_30={} tt_gen_alien_unknown={} tt_gen_overhead_ns={}",
                tt_gen.generation,
                tt_gen.stores_attempted,
                tt_gen.stores_blocked_deeper,
                tt_gen.stores_blocked_deeper_stale_true,
                tt_gen.stores_blocked_deeper_stale_mod4,
                tt_gen.stores_blocked_deeper_stale_alien_true,
                tt_gen.stores_blocked_deeper_stale_alien_mod4,
                tt_gen.probes,
                tt_gen.hits,
                tt_gen.hits_stale_true,
                tt_gen.hits_stale_mod4,
                tt_gen.bound_cutoffs,
                tt_gen.stale_hits_causing_bound_cutoff_true,
                tt_gen.stale_hits_causing_bound_cutoff_mod4,
                tt_gen.stale_hits_supplying_adopted_tt_move_true,
                tt_gen.stale_hits_supplying_adopted_tt_move_mod4,
                tt_gen.exact_evicted_by_deeper_nonexact,
                tt_gen.occupancy_sample_slots,
                tt_gen.occupancy_occupied,
                tt_gen.occupancy_stale_true,
                tt_gen.occupancy_stale_mod4,
                tt_gen.alien_sample_eligible,
                tt_gen.alien_checks,
                tt_gen.alien_accepts_30,
                tt_gen.alien_unknown,
                tt_gen.overhead_nanos,
            )?;
        }
        if let Some(lmr_evgap) = revived3.map(|telemetry| &telemetry.lmr_evgap) {
            if lmr_evgap.observation_active {
                write!(
                    out,
                    " lmr_evgap_probe_active=1 all_lmr_reduction_events={} evgap_lmr_events={} distinct_candidate_nodes={}",
                    lmr_evgap.all_lmr_reduction_events,
                    lmr_evgap.evgap_lmr_events,
                    lmr_evgap.distinct_candidate_nodes,
                )?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Revived3BenchTotals {
    race2w_calls: u64,
    race2w_layer0_fires: u64,
    race2w_layer2_fires: u64,
    race2w_solver_nanos: u128,
    ztail_lmp_pruned_moves: u64,
    ztail_lmp_pruned_zero_nontight_walls: u64,
    ztail_interior_gt6_nodes: u64,
    ztail_zero_group_boundary_straddle_nodes: u64,
    ztail_order_calls: u64,
    ztail_order_self_nanos: u128,
}

struct BenchLoopResult {
    total_nodes: u64,
    total_wallq_tc_leaves: u64,
    total_wallq_tc_in_window: u64,
    total_wallq_tc_active_lanes: u64,
    total_wallq_tc_fires: u64,
    revived3: Option<Box<Revived3BenchTotals>>,
    signature_input: String,
    elapsed_duration: std::time::Duration,
}

fn run_bench_loop<const REVIVED3_PROBES: bool>(
    ctx: &mut SearchContext,
    positions: &[State],
    bench_start: usize,
    bench_end: usize,
    bench_ms: Option<u64>,
    bench_depth: u32,
    probe_race2w: bool,
    probe_ztail: bool,
) -> Result<BenchLoopResult, String> {
    let mut total_nodes = 0u64;
    let mut total_wallq_tc_leaves = 0u64;
    let mut total_wallq_tc_in_window = 0u64;
    let mut total_wallq_tc_active_lanes = 0u64;
    let mut total_wallq_tc_fires = 0u64;
    let mut revived3 = REVIVED3_PROBES.then(|| Box::<Revived3BenchTotals>::default());
    let mut signature_input = String::new();

    let started = Instant::now();
    for (index, state) in positions
        .iter()
        .enumerate()
        .skip(bench_start)
        .take(bench_end - bench_start)
    {
        #[cfg(feature = "profile-timers")]
        profile::measure(profile::Bucket::BenchBeginNewGame, || {
            ctx.begin_new_game()
        });
        #[cfg(not(feature = "profile-timers"))]
        ctx.begin_new_game(); // Bench positions are independent games.
        #[cfg(feature = "profile-timers")]
        profile::measure(profile::Bucket::BenchClearTt, || {
            ctx.clear_tt_for_allotted_budget(bench_ms)
        });
        #[cfg(not(feature = "profile-timers"))]
        {
            // TT cleared between positions for a stable signature.
            ctx.clear_tt_for_allotted_budget(bench_ms);
        }
        ctx.validate_nnue_state(state)?;
        let tc = if let Some(budget_ms) = bench_ms {
            ctx.time_control_for_budget(Instant::now(), budget_ms)
        } else {
            TimeControl {
                max_depth: bench_depth,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            }
        };
        #[cfg(feature = "profile-timers")]
        let result = profile::measure(profile::Bucket::BenchSearch, || ctx.search(state, &tc));
        #[cfg(not(feature = "profile-timers"))]
        let result = ctx.search(state, &tc);
        let best = action_name(result.best_action);
        println!(
            "pos{index} depth={bench_depth} nodes={} bestmove={best} score={}",
            result.nodes, result.score,
        );
        total_nodes += result.nodes;
        total_wallq_tc_leaves = total_wallq_tc_leaves.saturating_add(result.wallq_tc_leaves);
        total_wallq_tc_in_window = total_wallq_tc_in_window.saturating_add(result.wallq_tc_in_window);
        total_wallq_tc_active_lanes =
            total_wallq_tc_active_lanes.saturating_add(result.wallq_tc_active_lanes);
        total_wallq_tc_fires = total_wallq_tc_fires.saturating_add(result.wallq_tc_fires);
        if REVIVED3_PROBES {
            let totals = revived3
                .as_mut()
                .expect("active REVIVED3 bench specialization must allocate totals");
            if probe_race2w {
                let race2w = &result
                    .revived3_probe
                    .as_deref()
                    .expect("active RACE2W bench must return telemetry")
                    .race2w;
                totals.race2w_calls = totals.race2w_calls.saturating_add(race2w.calls);
                totals.race2w_layer0_fires = totals
                    .race2w_layer0_fires
                    .saturating_add(race2w.layer0_fires);
                totals.race2w_layer2_fires = totals
                    .race2w_layer2_fires
                    .saturating_add(race2w.layer2_fires);
                totals.race2w_solver_nanos = totals
                    .race2w_solver_nanos
                    .saturating_add(race2w.solver_nanos);
            }
            if probe_ztail {
                let ztail = &result
                    .revived3_probe
                    .as_deref()
                    .expect("active ZTAIL bench must return telemetry")
                    .ztail;
                totals.ztail_lmp_pruned_moves = totals
                    .ztail_lmp_pruned_moves
                    .saturating_add(ztail.lmp_pruned_moves);
                totals.ztail_lmp_pruned_zero_nontight_walls = totals
                    .ztail_lmp_pruned_zero_nontight_walls
                    .saturating_add(ztail.lmp_pruned_zero_nontight_walls);
                totals.ztail_interior_gt6_nodes = totals
                    .ztail_interior_gt6_nodes
                    .saturating_add(ztail.interior_gt6_nodes);
                totals.ztail_zero_group_boundary_straddle_nodes = totals
                    .ztail_zero_group_boundary_straddle_nodes
                    .saturating_add(ztail.zero_group_boundary_straddle_nodes);
                totals.ztail_order_calls = totals
                    .ztail_order_calls
                    .saturating_add(ztail.order_calls);
                totals.ztail_order_self_nanos = totals
                    .ztail_order_self_nanos
                    .saturating_add(ztail.order_self_nanos);
            }
        }
        let _ = write!(signature_input, "{index}:{}:{best};", result.nodes);
    }
    let elapsed_duration = started.elapsed();
    #[cfg(feature = "profile-timers")]
    profile::record(profile::Bucket::BenchTotal, elapsed_duration);
    Ok(BenchLoopResult {
        total_nodes,
        total_wallq_tc_leaves,
        total_wallq_tc_in_window,
        total_wallq_tc_active_lanes,
        total_wallq_tc_fires,
        revived3,
        signature_input,
        elapsed_duration,
    })
}

/// Eight-position node suite. Depth defaults to the frozen signature depth 6;
/// experiments may request another fixed depth explicitly.
fn command_bench(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: qbr bench [--depth N] [--ms N] [--bench-start N] [--bench-count N] [--tt-mb N] [--probe-nonce 32hex] [--feature k=v ...]".to_owned(),
        );
    }
    let probe_nonce = parse_probe_nonce(&args[2..])?;
    let positions = bench_positions()?;
    let bench_depth = parse_bench_depth(&args[2..])?;
    let bench_ms = parse_bench_ms(&args[2..])?;
    let (bench_start, bench_end) = parse_bench_window(&args[2..], positions.len())?;
    let mut features = Features::parse(&args[2..])?;
    features.threads = 1; // Bench is the stable single-thread semantic signature.
    let probe_cutoffs = features.probe_cutoffs;
    let probe_evalswing = features.probe_evalswing;
    let probe_rfp_precision = features.probe_rfp_precision;
    let probe_rfp_depth = features.probe_rfp_depth;
    let probe_q9r_arm_a = features.probe_q9r_arm_a;
    let probe_q9r_arm_c = features.probe_q9r_arm_c;
    let probe_rfp_wallq = features.probe_rfp_wallq;
    let probe_race2w = features.probe_race2w();
    let probe_ztail = features.probe_ztail_ord();
    if probe_race2w && probe_nonce.is_none() {
        return Err("RACE2W probe bench requires --probe-nonce <32-lower-hex>".to_owned());
    }
    if probe_ztail && probe_nonce.is_none() {
        return Err("ZTAIL probe bench requires --probe-nonce <32-lower-hex>".to_owned());
    }
    let q9r_floor = features.q9r_floor;
    let q9r_production_margin = features.rfp_margin;
    let wall_hist = features.wall_hist;
    let probe_wall_hist = features.probe_wall_hist || wall_hist;
    features.probe_wall_hist = probe_wall_hist;
    let wallq_tc = features.wallq_tc;
    let wallq_tc_provenance = (wallq_tc || probe_race2w || probe_ztail)
        .then(|| wallq_tc_provenance_line(&features));
    let mut ctx = search_context_with_features(&args[2..], features)?;
    // Keep active TT allocation/page commitment out of the measured timed
    // bench window, matching QBP's startup warmup discipline.
    ctx.prewarm_wallq_tc_namespaces();

    if let Some(provenance) = wallq_tc_provenance {
        println!("{provenance}");
    }
    if let Some(nonce) = probe_nonce.as_deref() {
        println!("info process_nonce={nonce}");
    }
    if let Some(budget_ms) = bench_ms {
        println!("bench mode=timed budget_ms={budget_ms}");
    }

    #[cfg(feature = "profile-timers")]
    profile::reset();
    let revived3_probes = probe_race2w || probe_ztail;
    let bench_result = if revived3_probes {
        run_bench_loop::<true>(
            &mut ctx,
            &positions,
            bench_start,
            bench_end,
            bench_ms,
            bench_depth,
            probe_race2w,
            probe_ztail,
        )
    } else {
        run_bench_loop::<false>(
            &mut ctx,
            &positions,
            bench_start,
            bench_end,
            bench_ms,
            bench_depth,
            false,
            false,
        )
    }?;
    let BenchLoopResult {
        total_nodes,
        total_wallq_tc_leaves,
        total_wallq_tc_in_window,
        total_wallq_tc_active_lanes,
        total_wallq_tc_fires,
        revived3,
        signature_input,
        elapsed_duration,
    } = bench_result;
    let revived3_default = Revived3BenchTotals::default();
    let revived3 = revived3.as_deref().unwrap_or(&revived3_default);
    let total_race2w_calls = revived3.race2w_calls;
    let total_race2w_layer0_fires = revived3.race2w_layer0_fires;
    let total_race2w_layer2_fires = revived3.race2w_layer2_fires;
    let total_race2w_solver_nanos = revived3.race2w_solver_nanos;
    let total_ztail_lmp_pruned_moves = revived3.ztail_lmp_pruned_moves;
    let total_ztail_lmp_pruned_zero_nontight_walls =
        revived3.ztail_lmp_pruned_zero_nontight_walls;
    let total_ztail_interior_gt6_nodes = revived3.ztail_interior_gt6_nodes;
    let total_ztail_zero_group_boundary_straddle_nodes =
        revived3.ztail_zero_group_boundary_straddle_nodes;
    let total_ztail_order_calls = revived3.ztail_order_calls;
    let total_ztail_order_self_nanos = revived3.ztail_order_self_nanos;
    let elapsed = elapsed_duration.as_secs_f64();
    let elapsed_nanos = elapsed_duration.as_nanos();
    let nps = if elapsed > 0.0 {
        (total_nodes as f64 / elapsed).round() as u64
    } else {
        0
    };
    let signature = fnv1a64(&signature_input);
    {
        use std::sync::atomic::Ordering;
        let e = crate::search::V4COST_EVALS.load(Ordering::Relaxed);
        let f = crate::search::V4COST_RFP_PRUNES.load(Ordering::Relaxed);
        if e != 0 {
            println!("v4cost evals={e} rfp_prunes={f}");
        }
    }
    println!("bench nodes={total_nodes} signature={signature} nps={nps}");
    if probe_race2w {
        let nonce = probe_nonce
            .as_deref()
            .expect("active RACE2W bench checked its nonce");
        println!(
            "race2w_probe_active=1 race2w_calls={total_race2w_calls} race2w_layer0_fires={total_race2w_layer0_fires} race2w_layer2_fires={total_race2w_layer2_fires} race2w_marginal_fires={} race2w_solver_ns={total_race2w_solver_nanos} bench_elapsed_ns={elapsed_nanos} process_nonce={nonce}",
            total_race2w_layer0_fires.saturating_add(total_race2w_layer2_fires),
        );
    }
    if probe_ztail {
        let nonce = probe_nonce
            .as_deref()
            .expect("active ZTAIL bench checked its nonce");
        println!(
            "ztail_probe_active=1 ztail_lmp_pruned_moves={total_ztail_lmp_pruned_moves} ztail_lmp_pruned_zero_nontight_walls={total_ztail_lmp_pruned_zero_nontight_walls} ztail_interior_gt6_nodes={total_ztail_interior_gt6_nodes} ztail_zero_group_boundary_straddle_nodes={total_ztail_zero_group_boundary_straddle_nodes} ztail_order_calls={total_ztail_order_calls} ztail_order_self_ns={total_ztail_order_self_nanos} bench_elapsed_ns={elapsed_nanos} process_nonce={nonce}"
        );
    }
    if wallq_tc {
        let budget = bench_ms.map_or_else(|| "none".to_owned(), |ms| ms.to_string());
        println!(
            "wallq_tc_budget_ms={budget} wallq_tc_active_lanes={total_wallq_tc_active_lanes} wallq_tc_fires={total_wallq_tc_fires} leaves_evaluated={total_wallq_tc_leaves} leaves_in_window={total_wallq_tc_in_window} in_window_fraction={:.6}",
            ratio(total_wallq_tc_in_window, total_wallq_tc_leaves),
        );
    }
    if bench_start != 0 || bench_end != positions.len() {
        println!("bench shard start={bench_start} end={bench_end}");
    }
    if probe_cutoffs {
        let report = ctx
            .cutoff_probe_report()
            .expect("enabled cutoff probe must produce a report");
        let cut_nodes: u64 = report.cutoff_ranks.iter().sum();
        let first_move_cutoff_rate = if cut_nodes == 0 {
            0.0
        } else {
            report.cutoff_ranks[0] as f64 / cut_nodes as f64
        };
        let rank_gt_5_count = report.cutoff_ranks[3] + report.cutoff_ranks[4];
        let rank_gt_5_fraction = if cut_nodes == 0 {
            0.0
        } else {
            rank_gt_5_count as f64 / cut_nodes as f64
        };
        let tt_only_cutoff_fraction = if report.interior_nodes == 0 {
            0.0
        } else {
            report.validated_tt_first_cutoffs as f64 / report.interior_nodes as f64
        };
        let ordering_generation_runtime_share = if report.search_nanos == 0 {
            0.0
        } else {
            report.ordering_generation_nanos as f64 / report.search_nanos as f64
        };
        let cutoff_weighted_ordering_share =
            tt_only_cutoff_fraction * ordering_generation_runtime_share;
        let projected_speedup = if cutoff_weighted_ordering_share < 1.0 {
            1.0 / (1.0 - cutoff_weighted_ordering_share)
        } else {
            f64::INFINITY
        };
        let policy_head_trigger = if rank_gt_5_fraction > 0.20 {
            "FIRED"
        } else {
            "NOT_FIRED"
        };
        let n2_verdict = if projected_speedup >= 1.20 {
            "GO"
        } else {
            "PARK"
        };

        println!(
            "probe_cutoffs interior_nodes={} cut_nodes={} validated_tt_first_cutoffs={}",
            report.interior_nodes, cut_nodes, report.validated_tt_first_cutoffs
        );
        println!(
            "probe_cutoffs histogram rank_0={} rank_1={} rank_2_5={} rank_6_10={} rank_gt_10={}",
            report.cutoff_ranks[0],
            report.cutoff_ranks[1],
            report.cutoff_ranks[2],
            report.cutoff_ranks[3],
            report.cutoff_ranks[4]
        );
        println!(
            "probe_cutoffs first_move_cutoff_rate={first_move_cutoff_rate:.6} rank_gt_5_fraction={rank_gt_5_fraction:.6} tt_only_cutoff_fraction={tt_only_cutoff_fraction:.6}"
        );
        println!(
            "probe_cutoffs ordering_generation_nanos={} search_nanos={} ordering_generation_runtime_share={ordering_generation_runtime_share:.6}",
            report.ordering_generation_nanos, report.search_nanos
        );
        println!(
            "probe_cutoffs cutoff_weighted_ordering_share={cutoff_weighted_ordering_share:.6} projected_speedup={projected_speedup:.6}x"
        );
        println!(
            "probe_cutoffs policy_head_trigger={policy_head_trigger} n2_verdict={n2_verdict}"
        );
    }
    if probe_evalswing {
        for bucket in ctx
            .eval_swing_probe_report()
            .expect("enabled eval-swing probe must produce a report")
        {
            let action = if bucket.wall_move { "wall" } else { "pawn" };
            let opponent_walls = if bucket.opponent_has_walls { "ge1" } else { "0" };
            println!(
                "probe_evalswing action={action} opponent_walls={opponent_walls} count={} p50={} p90={} p95={} p99={} max={}",
                bucket.count,
                bucket.p50,
                bucket.p90,
                bucket.p95,
                bucket.p99,
                bucket.max,
            );
        }
    }
    if probe_rfp_precision {
        println!(
            "probe_rfp_precision probe_rfp_depth={probe_rfp_depth} quadratic_formula=100*depth^2 coefficient_source=batch3_frozen_inference"
        );
        for arm in ctx
            .rfp_precision_probe_report()
            .expect("enabled RFP precision probe must produce a report")
        {
            let arm_kind = if arm.quadratic { "quadratic" } else { "linear" };
            let formula = if arm.quadratic {
                format!("{}*depth^2", arm.coefficient)
            } else {
                format!("{}*depth", arm.coefficient)
            };
            let mut total_eligible = 0u64;
            let mut total_fires = 0u64;
            let mut total_true_fail_highs = 0u64;
            for bucket in arm.buckets {
                let opponent_walls = if bucket.opponent_has_walls { "ge1" } else { "0" };
                let precision = ratio(bucket.true_fail_highs, bucket.fires);
                let fire_rate = ratio(bucket.fires, bucket.eligible_nodes);
                println!(
                    "probe_rfp_precision arm={arm_kind} coefficient={} formula={formula} opponent_walls={opponent_walls} eligible_nodes={} fires={} true_fail_highs={} false_fail_highs={} precision={precision:.6} fire_rate={fire_rate:.6}",
                    arm.coefficient,
                    bucket.eligible_nodes,
                    bucket.fires,
                    bucket.true_fail_highs,
                    bucket.fires.saturating_sub(bucket.true_fail_highs),
                );
                total_eligible = total_eligible.saturating_add(bucket.eligible_nodes);
                total_fires = total_fires.saturating_add(bucket.fires);
                total_true_fail_highs =
                    total_true_fail_highs.saturating_add(bucket.true_fail_highs);
            }
            let precision = ratio(total_true_fail_highs, total_fires);
            let fire_rate = ratio(total_fires, total_eligible);
            let projected_node_reduction = ratio(arm.projected_saved_nodes, total_nodes);
            let projected_time_reduction =
                ratio_u128(arm.projected_saved_nanos, elapsed_nanos);
            println!(
                "probe_rfp_precision arm={arm_kind} coefficient={} formula={formula} opponent_walls=all eligible_nodes={total_eligible} fires={total_fires} true_fail_highs={total_true_fail_highs} false_fail_highs={} precision={precision:.6} fire_rate={fire_rate:.6} projected_saved_nodes={} projected_node_reduction={projected_node_reduction:.6} projected_saved_nanos={} projected_time_reduction={projected_time_reduction:.6}",
                arm.coefficient,
                total_fires.saturating_sub(total_true_fail_highs),
                arm.projected_saved_nodes,
                arm.projected_saved_nanos,
            );
        }
    }
    if probe_q9r_arm_a || probe_q9r_arm_c {
        let arm = if probe_q9r_arm_a { "A" } else { "C" };
        let floor = if probe_q9r_arm_a {
            q9r_floor.to_string()
        } else {
            "na".to_owned()
        };
        let report = ctx
            .q9r_probe_report()
            .expect("an enabled Q9R arm must produce a report");
        if probe_q9r_arm_a
            && (report.i_opp_tgt_calls != 0 || report.i_opp_tgt_nanos != 0)
        {
            return Err("Q9R A' violated its zero-I invariant".to_owned());
        }

        println!(
            "probe_q9r schema=1 record=meta arm={arm} floor={floor} baseline=production_margin_times_depth production_margin={q9r_production_margin} buckets=opp_walls_0,opp_walls_ge1 precision_basis=marginal_added_only precision_min_samples=300 fire_delta_basis=added_minus_removed fire_bar_pp=2 projected_time_bar=0.03 projection_sign=positive_is_saved c_overhead_bar=0.01"
        );

        let mut applicable_eligible = 0u64;
        let mut applicable_production_fires = 0u64;
        let mut applicable_arm_fires = 0u64;
        let mut applicable_added = 0u64;
        let mut applicable_added_true = 0u64;
        let mut applicable_removed = 0u64;
        let mut applicable_removed_true = 0u64;
        let mut all_modified_bucket_capacity = true;
        for (bucket_index, bucket) in report.buckets.into_iter().enumerate() {
            let opponent_walls = if bucket.opponent_has_walls { "ge1" } else { "0" };
            let modified = probe_q9r_arm_c || !bucket.opponent_has_walls;
            let added_false = bucket
                .marginal_added_fires
                .saturating_sub(bucket.marginal_added_true_fail_highs);
            let removed_false = bucket
                .marginal_removed_fires
                .saturating_sub(bucket.marginal_removed_true_fail_highs);
            let production_false = bucket
                .production_fires
                .saturating_sub(bucket.production_true_fail_highs);
            let arm_false = bucket.arm_fires.saturating_sub(bucket.arm_true_fail_highs);
            let changed_fires = bucket
                .marginal_added_fires
                .saturating_add(bucket.marginal_removed_fires);
            let net_marginal_fires = bucket.marginal_added_fires as i128
                - bucket.marginal_removed_fires as i128;
            let marginal_precision = ratio(
                bucket.marginal_added_true_fail_highs,
                bucket.marginal_added_fires,
            );
            let marginal_fire_rate_delta =
                ratio_i128(net_marginal_fires, bucket.eligible_nodes as u128);
            let production_nonfires = bucket
                .eligible_nodes
                .saturating_sub(bucket.production_fires);
            let minimum_added_for_2pp = bucket
                .eligible_nodes
                .saturating_mul(2)
                .saturating_add(99)
                / 100;
            let minimum_added_for_bars = minimum_added_for_2pp.max(300);
            let capacity_can_meet_bars = production_nonfires >= minimum_added_for_bars;
            let sufficient_precision_data = bucket.marginal_added_fires >= 300;

            if modified {
                applicable_eligible = applicable_eligible.saturating_add(bucket.eligible_nodes);
                applicable_production_fires = applicable_production_fires
                    .saturating_add(bucket.production_fires);
                applicable_arm_fires = applicable_arm_fires.saturating_add(bucket.arm_fires);
                applicable_added =
                    applicable_added.saturating_add(bucket.marginal_added_fires);
                applicable_added_true = applicable_added_true
                    .saturating_add(bucket.marginal_added_true_fail_highs);
                applicable_removed =
                    applicable_removed.saturating_add(bucket.marginal_removed_fires);
                applicable_removed_true = applicable_removed_true
                    .saturating_add(bucket.marginal_removed_true_fail_highs);
                all_modified_bucket_capacity &= capacity_can_meet_bars;
            }

            println!(
                "probe_q9r schema=1 record=bucket arm={arm} floor={floor} opponent_walls={opponent_walls} modified={} eligible_nodes={} production_fires={} production_true_fail_highs={} production_false_fail_highs={production_false} arm_fires={} arm_true_fail_highs={} arm_false_fail_highs={arm_false} marginal_added_fires={} marginal_added_true_fail_highs={} marginal_added_false_fail_highs={added_false} marginal_removed_fires={} marginal_removed_true_fail_highs={} marginal_removed_false_fail_highs={removed_false} marginal_changed_fires={changed_fires} net_marginal_fires={net_marginal_fires} marginal_precision={marginal_precision:.6} marginal_fire_rate_delta={marginal_fire_rate_delta:.6} marginal_fire_pp={:.6} precision_sufficient_data={} production_nonfires={production_nonfires} minimum_added_for_2pp={minimum_added_for_2pp} minimum_added_for_bars={minimum_added_for_bars} capacity_can_meet_bars={}",
                u8::from(modified),
                bucket.eligible_nodes,
                bucket.production_fires,
                bucket.production_true_fail_highs,
                bucket.arm_fires,
                bucket.arm_true_fail_highs,
                bucket.marginal_added_fires,
                bucket.marginal_added_true_fail_highs,
                bucket.marginal_removed_fires,
                bucket.marginal_removed_true_fail_highs,
                marginal_fire_rate_delta * 100.0,
                u8::from(sufficient_precision_data),
                u8::from(capacity_can_meet_bars),
            );

            let production_saved_nodes =
                report.projected_saved_nodes[0][bucket_index];
            let arm_saved_nodes = report.projected_saved_nodes[1][bucket_index];
            let marginal_saved_nodes =
                arm_saved_nodes as i128 - production_saved_nodes as i128;
            let production_saved_nanos =
                report.projected_saved_nanos[0][bucket_index];
            let arm_saved_nanos = report.projected_saved_nanos[1][bucket_index];
            let gross_marginal_saved_nanos =
                arm_saved_nanos as i128 - production_saved_nanos as i128;
            let production_reachable_i_nanos = if probe_q9r_arm_c {
                report.probe_i_retained_nanos[0][bucket_index]
            } else {
                0
            };
            let net_marginal_saved_nanos = gross_marginal_saved_nanos
                - production_reachable_i_nanos as i128;
            println!(
                "probe_q9r schema=1 record=bucket_projection arm={arm} floor={floor} opponent_walls={opponent_walls} modified={} production_saved_nodes={production_saved_nodes} arm_saved_nodes={arm_saved_nodes} marginal_saved_nodes={marginal_saved_nodes} production_saved_nanos={production_saved_nanos} arm_saved_nanos={arm_saved_nanos} gross_marginal_saved_nanos={gross_marginal_saved_nanos} production_reachable_i_nanos={production_reachable_i_nanos} net_marginal_saved_nanos={net_marginal_saved_nanos}",
                u8::from(modified),
            );
        }

        let production_saved_nodes = report.projected_saved_nodes[0]
            .into_iter()
            .fold(0u64, u64::saturating_add);
        let arm_saved_nodes = report.projected_saved_nodes[1]
            .into_iter()
            .fold(0u64, u64::saturating_add);
        let production_saved_nanos = report.projected_saved_nanos[0]
            .into_iter()
            .fold(0u128, u128::saturating_add);
        let arm_saved_nanos = report.projected_saved_nanos[1]
            .into_iter()
            .fold(0u128, u128::saturating_add);
        let production_reachable_i_nanos = if probe_q9r_arm_c {
            report.probe_i_retained_nanos[0]
                .into_iter()
                .fold(0u128, u128::saturating_add)
        } else {
            0
        };
        let production_projected_search_nanos = elapsed_nanos
            .saturating_sub(production_saved_nanos)
            .saturating_sub(production_reachable_i_nanos);
        let arm_projected_search_nanos = elapsed_nanos.saturating_sub(arm_saved_nanos);
        let net_marginal_saved_nanos = production_projected_search_nanos as i128
            - arm_projected_search_nanos as i128;
        let projected_marginal_time_reduction = ratio_i128(
            net_marginal_saved_nanos,
            production_projected_search_nanos,
        );
        let net_marginal_fires =
            applicable_added as i128 - applicable_removed as i128;
        let marginal_precision = ratio(applicable_added_true, applicable_added);
        let marginal_fire_rate_delta =
            ratio_i128(net_marginal_fires, applicable_eligible as u128);
        let production_nonfires =
            applicable_eligible.saturating_sub(applicable_production_fires);
        let minimum_added_for_2pp = applicable_eligible
            .saturating_mul(2)
            .saturating_add(99)
            / 100;
        let minimum_added_for_bars = minimum_added_for_2pp.max(300);
        let aggregate_capacity_can_meet = production_nonfires >= minimum_added_for_bars;
        println!(
            "probe_q9r schema=1 record=summary arm={arm} floor={floor} opponent_walls=modified_union eligible_nodes={applicable_eligible} production_fires={applicable_production_fires} arm_fires={applicable_arm_fires} marginal_added_fires={applicable_added} marginal_added_true_fail_highs={applicable_added_true} marginal_added_false_fail_highs={} marginal_removed_fires={applicable_removed} marginal_removed_true_fail_highs={applicable_removed_true} marginal_removed_false_fail_highs={} net_marginal_fires={net_marginal_fires} marginal_precision={marginal_precision:.6} marginal_fire_rate_delta={marginal_fire_rate_delta:.6} marginal_fire_pp={:.6} precision_sufficient_data={} production_nonfires={production_nonfires} minimum_added_for_2pp={minimum_added_for_2pp} minimum_added_for_bars={minimum_added_for_bars} aggregate_capacity_can_meet_bars={} every_modified_bucket_capacity_can_meet_bars={}",
            applicable_added.saturating_sub(applicable_added_true),
            applicable_removed.saturating_sub(applicable_removed_true),
            marginal_fire_rate_delta * 100.0,
            u8::from(applicable_added >= 300),
            u8::from(aggregate_capacity_can_meet),
            u8::from(all_modified_bucket_capacity),
        );
        println!(
            "probe_q9r schema=1 record=projection arm={arm} floor={floor} opponent_walls=all production_saved_nodes={production_saved_nodes} arm_saved_nodes={arm_saved_nodes} marginal_saved_nodes={} production_saved_nanos={production_saved_nanos} arm_saved_nanos={arm_saved_nanos} gross_marginal_saved_nanos={} production_reachable_i_nanos={production_reachable_i_nanos} production_projected_search_nanos={production_projected_search_nanos} arm_projected_search_nanos={arm_projected_search_nanos} net_marginal_saved_nanos={net_marginal_saved_nanos} projected_marginal_time_reduction={projected_marginal_time_reduction:.6}",
            arm_saved_nodes as i128 - production_saved_nodes as i128,
            arm_saved_nanos as i128 - production_saved_nanos as i128,
        );
        println!(
            "probe_q9r schema=1 record=overhead arm={arm} floor={floor} overhead_bar_applicable={} i_scope=adaptive_band_and_opp_walls_ge1 adaptive_band_nodes={} outside_adaptive_band_nodes={} zero_wall_band_nodes={} i_opp_tgt_calls={} i_opp_tgt_nanos={} eligible_node_nanos={} i_fraction_of_eligible_node_time={:.6} bench_elapsed_nanos={elapsed_nanos} i_fraction_of_bench={:.6}",
            u8::from(probe_q9r_arm_c),
            report.adaptive_band_nodes,
            applicable_eligible.saturating_sub(report.adaptive_band_nodes),
            report.zero_wall_band_nodes,
            report.i_opp_tgt_calls,
            report.i_opp_tgt_nanos,
            report.eligible_search_nanos,
            ratio_u128(report.i_opp_tgt_nanos, report.eligible_search_nanos),
            ratio_u128(report.i_opp_tgt_nanos, elapsed_nanos),
        );
    }
    if probe_rfp_wallq {
        if total_wallq_tc_active_lanes == 0 {
            return Err(
                "RFP-WALLQ-1 requires WALLQ-TC to be active; use an allotted budget or the documented wallq_tc_probe_force=fast probe frame"
                    .to_owned(),
            );
        }
        let report = ctx
            .rfp_wallq_probe_report()
            .expect("enabled RFP-WALLQ-1 must produce a report");
        let budget = bench_ms.map_or_else(|| "none".to_owned(), |ms| ms.to_string());
        let active_rfp_depth = ctx.active_rfp_depth();
        let started_eligible_nodes = report
            .started_eligible_nodes_by_depth
            .into_iter()
            .fold(0u64, u64::saturating_add);
        let started_band_nodes = report
            .started_band_nodes_by_depth
            .into_iter()
            .fold(0u64, u64::saturating_add);
        if report.i_calls != started_band_nodes {
            return Err(format!(
                "RFP-WALLQ-1 fire-condition-first invariant failed: full_i_calls={} started_band_nodes={started_band_nodes}",
                report.i_calls,
            ));
        }

        println!(
            "probe_rfp_wallq schema=1 record=meta arm=RFP-WALLQ-1 baseline=production_margin_times_depth production_margin=100 target_symbol=T target_formula=beta_plus_100_times_depth band_center=T band_cp=150 residual=69*min(I_me,10)-62*min(I_opp,10) buckets=opp_walls_0,opp_walls_ge1 precision_basis=marginal_added_only precision_min_samples=300 new_fire_precision_bar=0.995 reprobe_precision_bar=0.90 fire_delta_basis=added_minus_removed fire_bar_pp=2 delta_safe_formula=added_true_minus_removed_true delta_safe_bucket_bar=ge0 delta_safe_sum_bar=gt0 projected_time_bar=0.03 projection_sign=positive_is_saved projection_scope=completed_cut_samples full_i_overhead_bar=0.01 budget_ms={budget} active_rfp_depth={active_rfp_depth} wallq_tc_active_lanes={total_wallq_tc_active_lanes}"
        );

        let mut total_eligible = 0u64;
        let mut total_band_eligible = 0u64;
        let mut total_band_production_nonfires = 0u64;
        let mut total_production_fires = 0u64;
        let mut total_production_true = 0u64;
        let mut total_arm_fires = 0u64;
        let mut total_arm_true = 0u64;
        let mut total_added = 0u64;
        let mut total_added_true = 0u64;
        let mut total_removed = 0u64;
        let mut total_removed_true = 0u64;
        let mut affected_buckets = 0u8;
        let mut every_affected_bucket_capacity_can_meet = true;
        let mut every_affected_bucket_delta_safe_nonnegative = true;

        for (bucket_index, bucket) in report.buckets.into_iter().enumerate() {
            let opponent_walls = if bucket.opponent_has_walls { "ge1" } else { "0" };
            let production_false = bucket
                .production_fires
                .saturating_sub(bucket.production_true_fail_highs);
            let arm_false = bucket.arm_fires.saturating_sub(bucket.arm_true_fail_highs);
            let added_false = bucket
                .marginal_added_fires
                .saturating_sub(bucket.marginal_added_true_fail_highs);
            let removed_false = bucket
                .marginal_removed_fires
                .saturating_sub(bucket.marginal_removed_true_fail_highs);
            let changed_fires = bucket
                .marginal_added_fires
                .saturating_add(bucket.marginal_removed_fires);
            let affected = changed_fires != 0;
            let net_marginal_fires = bucket.marginal_added_fires as i128
                - bucket.marginal_removed_fires as i128;
            let delta_safe = bucket.marginal_added_true_fail_highs as i128
                - bucket.marginal_removed_true_fail_highs as i128;
            let production_precision = ratio(
                bucket.production_true_fail_highs,
                bucket.production_fires,
            );
            let arm_precision = ratio(bucket.arm_true_fail_highs, bucket.arm_fires);
            let marginal_precision = ratio(
                bucket.marginal_added_true_fail_highs,
                bucket.marginal_added_fires,
            );
            let marginal_fire_rate_delta =
                ratio_i128(net_marginal_fires, bucket.eligible_nodes as u128);
            let production_nonfires = bucket
                .eligible_nodes
                .saturating_sub(bucket.production_fires);
            let band_production_nonfires = bucket
                .intervention_band_nodes
                .saturating_sub(bucket.intervention_band_production_fires);
            let minimum_added_for_2pp = bucket
                .eligible_nodes
                .saturating_mul(2)
                .saturating_add(99)
                / 100;
            let minimum_added_for_bars = minimum_added_for_2pp.max(300);
            // Only production nonfires inside the T band can become additions.
            let maximum_possible_added_fires = band_production_nonfires;
            let capacity_can_meet_bars =
                maximum_possible_added_fires >= minimum_added_for_bars;
            if affected {
                affected_buckets = affected_buckets.saturating_add(1);
                every_affected_bucket_capacity_can_meet &= capacity_can_meet_bars;
                every_affected_bucket_delta_safe_nonnegative &= delta_safe >= 0;
            }

            total_eligible = total_eligible.saturating_add(bucket.eligible_nodes);
            total_band_eligible =
                total_band_eligible.saturating_add(bucket.intervention_band_nodes);
            total_band_production_nonfires = total_band_production_nonfires
                .saturating_add(band_production_nonfires);
            total_production_fires =
                total_production_fires.saturating_add(bucket.production_fires);
            total_production_true = total_production_true
                .saturating_add(bucket.production_true_fail_highs);
            total_arm_fires = total_arm_fires.saturating_add(bucket.arm_fires);
            total_arm_true = total_arm_true.saturating_add(bucket.arm_true_fail_highs);
            total_added = total_added.saturating_add(bucket.marginal_added_fires);
            total_added_true = total_added_true
                .saturating_add(bucket.marginal_added_true_fail_highs);
            total_removed = total_removed.saturating_add(bucket.marginal_removed_fires);
            total_removed_true = total_removed_true
                .saturating_add(bucket.marginal_removed_true_fail_highs);

            println!(
                "probe_rfp_wallq schema=1 record=bucket arm=RFP-WALLQ-1 opponent_walls={opponent_walls} modified=1 affected={} eligible_nodes={} band_eligible_nodes={} band_production_fires={} band_production_nonfires={band_production_nonfires} depth4_eligible_nodes={} depth4_band_eligible_nodes={} production_fires={} production_true_fail_highs={} production_false_fail_highs={production_false} production_precision={production_precision:.6} arm_fires={} arm_true_fail_highs={} arm_false_fail_highs={arm_false} arm_precision={arm_precision:.6} marginal_added_fires={} marginal_added_true_fail_highs={} marginal_added_false_fail_highs={added_false} marginal_removed_fires={} marginal_removed_true_fail_highs={} marginal_removed_false_fail_highs={removed_false} marginal_changed_fires={changed_fires} net_marginal_fires={net_marginal_fires} delta_safe={delta_safe} delta_safe_nonnegative={} marginal_precision={marginal_precision:.6} marginal_fire_rate_delta={marginal_fire_rate_delta:.6} marginal_fire_pp={:.6} precision_sufficient_data={} production_nonfires={production_nonfires} minimum_added_for_2pp={minimum_added_for_2pp} minimum_added_for_bars={minimum_added_for_bars} maximum_possible_added_fires={maximum_possible_added_fires} capacity_can_meet_bars={}",
                u8::from(affected),
                bucket.eligible_nodes,
                bucket.intervention_band_nodes,
                bucket.intervention_band_production_fires,
                bucket.depth4_eligible_nodes,
                bucket.depth4_intervention_band_nodes,
                bucket.production_fires,
                bucket.production_true_fail_highs,
                bucket.arm_fires,
                bucket.arm_true_fail_highs,
                bucket.marginal_added_fires,
                bucket.marginal_added_true_fail_highs,
                bucket.marginal_removed_fires,
                bucket.marginal_removed_true_fail_highs,
                u8::from(delta_safe >= 0),
                marginal_fire_rate_delta * 100.0,
                u8::from(bucket.marginal_added_fires >= 300),
                u8::from(capacity_can_meet_bars),
            );

            let production_saved_nodes = report.projected_saved_nodes[0][bucket_index];
            let arm_saved_nodes = report.projected_saved_nodes[1][bucket_index];
            let production_saved_nanos = report.projected_saved_nanos[0][bucket_index];
            let arm_saved_nanos = report.projected_saved_nanos[1][bucket_index];
            let gross_marginal_saved_nanos =
                arm_saved_nanos as i128 - production_saved_nanos as i128;
            let production_reachable_full_i_nanos =
                report.probe_i_retained_nanos[0][bucket_index];
            let net_marginal_saved_nanos = gross_marginal_saved_nanos
                - production_reachable_full_i_nanos as i128;
            println!(
                "probe_rfp_wallq schema=1 record=bucket_projection arm=RFP-WALLQ-1 opponent_walls={opponent_walls} modified=1 production_saved_nodes={production_saved_nodes} arm_saved_nodes={arm_saved_nodes} marginal_saved_nodes={} production_saved_nanos={production_saved_nanos} arm_saved_nanos={arm_saved_nanos} gross_marginal_saved_nanos={gross_marginal_saved_nanos} production_reachable_full_i_nanos={production_reachable_full_i_nanos} net_marginal_saved_nanos={net_marginal_saved_nanos}",
                arm_saved_nodes as i128 - production_saved_nodes as i128,
            );
        }

        let net_marginal_fires = total_added as i128 - total_removed as i128;
        let delta_safe_sum = total_added_true as i128 - total_removed_true as i128;
        let marginal_precision = ratio(total_added_true, total_added);
        let marginal_fire_rate_delta = ratio_i128(net_marginal_fires, total_eligible as u128);
        let production_nonfires = total_eligible.saturating_sub(total_production_fires);
        let minimum_added_for_2pp = total_eligible
            .saturating_mul(2)
            .saturating_add(99)
            / 100;
        let minimum_added_for_bars = minimum_added_for_2pp.max(300);
        let aggregate_capacity_can_meet =
            total_band_production_nonfires >= minimum_added_for_bars;
        println!(
            "probe_rfp_wallq schema=1 record=summary arm=RFP-WALLQ-1 opponent_walls=modified_union affected_buckets={affected_buckets} eligible_nodes={total_eligible} band_eligible_nodes={total_band_eligible} production_fires={total_production_fires} production_true_fail_highs={total_production_true} production_precision={:.6} arm_fires={total_arm_fires} arm_true_fail_highs={total_arm_true} arm_precision={:.6} marginal_added_fires={total_added} marginal_added_true_fail_highs={total_added_true} marginal_added_false_fail_highs={} marginal_removed_fires={total_removed} marginal_removed_true_fail_highs={total_removed_true} marginal_removed_false_fail_highs={} net_marginal_fires={net_marginal_fires} delta_safe_sum={delta_safe_sum} delta_safe_sum_positive={} every_affected_bucket_delta_safe_nonnegative={} marginal_precision={marginal_precision:.6} marginal_fire_rate_delta={marginal_fire_rate_delta:.6} marginal_fire_pp={:.6} precision_sufficient_data={} production_nonfires={production_nonfires} band_production_nonfires={total_band_production_nonfires} minimum_added_for_2pp={minimum_added_for_2pp} minimum_added_for_bars={minimum_added_for_bars} maximum_possible_added_fires={total_band_production_nonfires} aggregate_capacity_can_meet_bars={} every_affected_bucket_capacity_can_meet_bars={}",
            ratio(total_production_true, total_production_fires),
            ratio(total_arm_true, total_arm_fires),
            total_added.saturating_sub(total_added_true),
            total_removed.saturating_sub(total_removed_true),
            u8::from(delta_safe_sum > 0),
            u8::from(every_affected_bucket_delta_safe_nonnegative),
            marginal_fire_rate_delta * 100.0,
            u8::from(total_added >= 300),
            u8::from(aggregate_capacity_can_meet),
            u8::from(every_affected_bucket_capacity_can_meet),
        );

        let production_saved_nodes = report.projected_saved_nodes[0]
            .into_iter()
            .fold(0u64, u64::saturating_add);
        let arm_saved_nodes = report.projected_saved_nodes[1]
            .into_iter()
            .fold(0u64, u64::saturating_add);
        let production_saved_nanos = report.projected_saved_nanos[0]
            .into_iter()
            .fold(0u128, u128::saturating_add);
        let arm_saved_nanos = report.projected_saved_nanos[1]
            .into_iter()
            .fold(0u128, u128::saturating_add);
        let production_reachable_full_i_nanos = report.probe_i_retained_nanos[0]
            .into_iter()
            .fold(0u128, u128::saturating_add);
        let production_projected_search_nanos = elapsed_nanos
            .saturating_sub(production_saved_nanos)
            .saturating_sub(production_reachable_full_i_nanos);
        let arm_projected_search_nanos = elapsed_nanos.saturating_sub(arm_saved_nanos);
        let net_marginal_saved_nanos = production_projected_search_nanos as i128
            - arm_projected_search_nanos as i128;
        let projected_marginal_time_reduction = ratio_i128(
            net_marginal_saved_nanos,
            production_projected_search_nanos,
        );
        println!(
            "probe_rfp_wallq schema=1 record=projection arm=RFP-WALLQ-1 opponent_walls=all production_saved_nodes={production_saved_nodes} arm_saved_nodes={arm_saved_nodes} marginal_saved_nodes={} production_saved_nanos={production_saved_nanos} arm_saved_nanos={arm_saved_nanos} gross_marginal_saved_nanos={} production_reachable_full_i_nanos={production_reachable_full_i_nanos} production_projected_search_nanos={production_projected_search_nanos} arm_projected_search_nanos={arm_projected_search_nanos} net_marginal_saved_nanos={net_marginal_saved_nanos} projected_marginal_time_reduction={projected_marginal_time_reduction:.6}",
            arm_saved_nodes as i128 - production_saved_nodes as i128,
            arm_saved_nanos as i128 - production_saved_nanos as i128,
        );

        for depth in 1..=4usize {
            println!(
                "probe_rfp_wallq schema=1 record=depth arm=RFP-WALLQ-1 depth={depth} started_eligible_nodes={} started_band_nodes={} full_i_calls_expected={}",
                report.started_eligible_nodes_by_depth[depth],
                report.started_band_nodes_by_depth[depth],
                report.started_band_nodes_by_depth[depth],
            );
        }
        println!(
            "probe_rfp_wallq schema=1 record=overhead arm=RFP-WALLQ-1 i_scope=T_band_only started_eligible_nodes={started_eligible_nodes} started_band_nodes={started_band_nodes} outside_band_nodes={} full_i_calls={} full_i_nanos={} fire_condition_first_ok={} eligible_node_nanos={} i_fraction_of_eligible_node_time={:.6} bench_elapsed_nanos={elapsed_nanos} i_fraction_of_bench={:.6}",
            started_eligible_nodes.saturating_sub(started_band_nodes),
            report.i_calls,
            report.i_nanos,
            u8::from(report.i_calls == started_band_nodes),
            report.eligible_search_nanos,
            ratio_u128(report.i_nanos, report.eligible_search_nanos),
            ratio_u128(report.i_nanos, elapsed_nanos),
        );
    }
    if probe_wall_hist {
        let report = ctx
            .wall_history_probe_report()
            .expect("enabled wall history must produce a report");
        println!(
            "wall_hist_probe reads={} pooled_warm_reads={} bucketed_warm_reads={} pooled_warm_rate={:.6} bucketed_warm_rate={:.6} bucketed_vs_pooled={:.6} lmr_reductions={} lmr_researches={} lmr_research_rate={:.6}",
            report.reads,
            report.pooled_warm_reads,
            report.bucketed_warm_reads,
            ratio(report.pooled_warm_reads, report.reads),
            ratio(report.bucketed_warm_reads, report.reads),
            ratio(report.bucketed_warm_reads, report.pooled_warm_reads),
            report.lmr_reductions,
            report.lmr_researches,
            ratio(report.lmr_researches, report.lmr_reductions),
        );
    }
    if let Some(shadow) = ctx.shadow_rfp_report() {
        println!(
            "shadow_rfp fired={} sampled={} false_cuts={} false_cut_rate={:.4} regret_sum_cs={} regret_max_cs={}",
            shadow.fired,
            shadow.sampled,
            shadow.false_cuts,
            ratio(shadow.false_cuts, shadow.sampled),
            shadow.regret_sum_cs,
            shadow.regret_max_cs,
        );
    }
    if let Some(census) = ctx.hist_census_report() {
        println!(
            "hist_census nodes={} lag1={} lag2={} lag4={} lag6={} lag2_rate={:.4} lag4_rate={:.4} lag6_rate={:.4} cont_writes={}/{}/{} malus={} malus_discounted={} counter_pushes={} lmr_lighten={} lmr_deepen={} lmr_neutral={}",
            census.nodes,
            census.lag1_nodes,
            census.cont_nodes[0],
            census.cont_nodes[1],
            census.cont_nodes[2],
            ratio(census.cont_nodes[0], census.nodes),
            ratio(census.cont_nodes[1], census.nodes),
            ratio(census.cont_nodes[2], census.nodes),
            census.cont_writes[0],
            census.cont_writes[1],
            census.cont_writes[2],
            census.malus_applied,
            census.malus_discounted,
            census.counter_response_pushes,
            census.hist_lmr_lighten,
            census.hist_lmr_deepen,
            census.hist_lmr_neutral,
        );
    }
    if let Some(census) = ctx.wallgen_census_report() {
        let validated = census.bfs_legal + census.bfs_rejected;
        let never_searched = validated.saturating_sub(census.walls_searched_validated);
        println!(
            "wallgen_census nodes={} slots_geometric={} slots_touching={} slots_free_legal={} bfs_legal={} bfs_rejected={} bfs_ms={:.1} walls_searched={} walls_searched_validated={} validated_never_searched={} avoidable_bfs_rate={:.4}",
            census.nodes,
            census.slots_geometric,
            census.slots_touching,
            census.slots_free_legal,
            census.bfs_legal,
            census.bfs_rejected,
            census.bfs_nanos as f64 / 1.0e6,
            census.walls_searched,
            census.walls_searched_validated,
            never_searched,
            ratio(never_searched, validated),
        );
    }

    #[cfg(feature = "profile-timers")]
    profile::print_report();
    Ok(())
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn ratio_u128(numerator: u128, denominator: u128) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn ratio_i128(numerator: i128, denominator: u128) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

/// Parse an optional positive bench depth; repeated options use the last value.
fn parse_bench_depth(args: &[String]) -> Result<u32, String> {
    let mut depth = 6;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--depth" => {
                let raw = args
                    .get(index + 1)
                    .ok_or_else(|| "--depth requires a positive integer".to_owned())?;
                depth = raw
                    .parse::<u32>()
                    .ok()
                    .filter(|value| *value > 0)
                    .ok_or_else(|| "--depth requires a positive integer".to_owned())?;
                index += 2;
            }
            "--feature" | "--seed" | "--tt-mb" | "--bench-start" | "--bench-count" | "--ms" => {
                index += 2
            }
            _ => index += 1,
        }
    }
    Ok(depth)
}

/// Parse an optional per-position timed bench budget. Its absence preserves
/// the fixed-depth, budget-`None` signature path exactly.
fn parse_bench_ms(args: &[String]) -> Result<Option<u64>, String> {
    let mut budget_ms = None;
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "--ms" => {
                let raw = args
                    .get(index + 1)
                    .ok_or_else(|| "--ms requires a positive integer".to_owned())?;
                let value = raw
                    .parse::<u64>()
                    .ok()
                    .filter(|value| *value > 0)
                    .ok_or_else(|| "--ms requires a positive integer".to_owned())?;
                budget_ms = Some(value);
                index += 2;
            }
            "--depth" | "--feature" | "--seed" | "--tt-mb" | "--bench-start"
            | "--bench-count" => index += 2,
            _ => index += 1,
        }
    }
    Ok(budget_ms)
}

/// Parse an optional contiguous subset of the fixed bench. The default keeps
/// the frozen eight-position suite byte-for-byte unchanged; diagnostic probes
/// can shard a long fixed-depth suite under an external command deadline.
fn parse_bench_window(args: &[String], position_count: usize) -> Result<(usize, usize), String> {
    let mut start = 0usize;
    let mut count = None;
    let mut index = 0;
    while index < args.len() {
        let option = args[index].as_str();
        if option == "--bench-start" || option == "--bench-count" {
            let raw = args
                .get(index + 1)
                .ok_or_else(|| format!("{option} requires a non-negative integer"))?;
            let value = raw
                .parse::<usize>()
                .map_err(|_| format!("{option} requires a non-negative integer"))?;
            if option == "--bench-start" {
                start = value;
            } else if value == 0 {
                return Err("--bench-count requires a positive integer".to_owned());
            } else {
                count = Some(value);
            }
            index += 2;
        } else if matches!(option, "--depth" | "--ms" | "--feature" | "--seed" | "--tt-mb") {
            index += 2;
        } else {
            index += 1;
        }
    }

    if start >= position_count {
        return Err(format!("--bench-start must be below {position_count}"));
    }
    let end = count
        .map(|count| start.saturating_add(count))
        .unwrap_or(position_count);
    if end > position_count {
        return Err(format!("bench window [{start},{end}) exceeds {position_count} positions"));
    }
    Ok((start, end))
}

fn perft(state: State, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut legal = MoveList::new();
    legal_actions(&state, &mut legal);
    if depth == 1 {
        return legal.len() as u64;
    }
    let mut nodes = 0u64;
    for index in 0..legal.len() {
        nodes += perft(state.apply(legal.get(index)), depth - 1);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{
        command_bench, effective_feature_map_report, genmove, parse_bench_ms,
        lmr_evgap_node_event_id, parse_bench_window, parse_lmr_evgap_root_invocation,
        parse_probe_nonce, parse_tt_mb, perft, qbp_genmove_proof,
        qbp_info_with_policy_overhead, qbp_move_reply, qbp_probe_nonce_error,
        valid_process_nonce, wallq_tc_provenance_line, LmrEvgapRootArm, QbpInfo,
    };
    use crate::bench::bench_positions;
    use crate::fnv::fnv1a64;
    use crate::movegen::{legal_actions, MoveList};
    use crate::search::{
        Features, SearchContext, TimeControl, EFFECTIVE_FEATURE_MAP_SCHEMA,
    };
    use crate::state::{action_name, parse_action, parse_state, start_state};

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn start_perft_one_and_two() {
        assert_eq!(perft(start_state(), 0), 1);
        assert_eq!(perft(start_state(), 1), 131);
        assert_eq!(perft(start_state(), 2), 16_677);
    }

    #[test]
    fn tiny_budget_genmove_returns_a_legal_move_quickly() {
        let state = start_state();
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        let mut features = Features::default();
        features.wallq_tc = false;
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();

        let started = Instant::now();
        let result = genmove(&mut ctx, &state, 1);
        let elapsed = started.elapsed();
        assert!(result.has_legal_move);
        let action = result.best_action;

        assert!(
            legal.contains(action),
            "tiny-budget genmove returned illegal action {}",
            action_name(action)
        );
        assert!(
            elapsed < Duration::from_millis(75),
            "tiny-budget genmove took {elapsed:?}"
        );
    }

    #[test]
    fn predictive_start_returns_a_legal_move_under_a_tiny_budget() {
        let state = start_state();
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        let features = Features::parse(&args(&[
            "--feature",
            "predictive_start=1",
            "--feature",
            "wallq_tc=off",
        ]))
        .unwrap();
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();

        let started = Instant::now();
        let result = genmove(&mut ctx, &state, 1);
        let elapsed = started.elapsed();
        assert!(result.has_legal_move);
        let action = result.best_action;

        assert!(
            legal.contains(action),
            "predictive tiny-budget genmove returned illegal action {}",
            action_name(action)
        );
        assert!(
            elapsed < Duration::from_millis(75),
            "predictive tiny-budget genmove took {elapsed:?}"
        );
    }

    #[test]
    fn qbp_info_score_matches_fixed_depth_root_search() {
        let state = parse_state("p0=e8;p1=a9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let mut ctx = SearchContext::new_with_tt_mb(Features::default(), 1).unwrap();
        let result = ctx.search(
            &state,
            &TimeControl {
                max_depth: 1,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            },
        );

        let info = QbpInfo(&result).to_string();
        let parsed_score = info
            .split_ascii_whitespace()
            .find_map(|field| field.strip_prefix("score="))
            .expect("qbp info must contain score")
            .parse::<i32>()
            .expect("qbp score must parse as an integer");
        let parsed_d4_fires = info
            .split_ascii_whitespace()
            .find_map(|field| field.strip_prefix("d4_fires="))
            .expect("qbp info must contain d4_fires")
            .parse::<u64>()
            .expect("qbp d4_fires must parse as an unsigned integer");

        assert_eq!(parsed_score, result.score);
        assert_eq!(parsed_d4_fires, result.d4_fires);
        assert_eq!(
            parsed_d4_fires, 0,
            "fixed-depth search cannot enable adaptive d4",
        );
        assert_eq!(parsed_score, 29_999, "mate-band score must not be clamped");
        assert!(info
            .split_ascii_whitespace()
            .any(|field| field == "score_frame=stm"));
        assert!(info
            .split_ascii_whitespace()
            .any(|field| field == "wallq_tc_budget_ms=none"));
        assert!(info
            .split_ascii_whitespace()
            .any(|field| field == "wallq_tc_active_lanes=0"));
        assert!(info
            .split_ascii_whitespace()
            .any(|field| field == "wallq_tc_fires=0"));
    }

    #[test]
    fn qbp_info_d4_fires_matches_adaptive_search_result() {
        let state = parse_state("p0=e5;p1=e6;w0=10;w1=10;h=-;v=-;t=1").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.rfp_tc_adaptive = true;
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let result = ctx.search(
            &state,
            &TimeControl {
                max_depth: 5,
                allotted_budget_ms: Some(100),
                soft_deadline: None,
                hard_deadline: None,
            },
        );

        let info = QbpInfo(&result).to_string();
        let parsed_d4_fires = info
            .split_ascii_whitespace()
            .find_map(|field| field.strip_prefix("d4_fires="))
            .expect("qbp info must contain d4_fires")
            .parse::<u64>()
            .expect("qbp d4_fires must parse as an unsigned integer");

        assert_eq!(parsed_d4_fires, result.d4_fires);
        assert!(parsed_d4_fires > 0, "known adaptive fixture must fire");
    }

    #[test]
    fn qbp_info_reports_wallq_tc_mode_counters_and_provenance() {
        let state = parse_state("p0=g2;p1=g7;w0=8;w1=9;h=e7;v=a2,b3;t=0").unwrap();
        let features = Features::parse(&args(&[
            "--feature",
            "threads=1",
            "--feature",
            "race1w=off",
            "--feature",
            "wallq_tc=on",
        ]))
        .unwrap();
        let provenance = wallq_tc_provenance_line(&features);
        assert!(provenance.starts_with("info engine_sha="));
        let map_hash = provenance
            .split_ascii_whitespace()
            .find_map(|field| field.strip_prefix("effective_feature_map_sha256="))
            .expect("WALLQ-TC provenance must include the effective feature-map hash");
        assert_eq!(map_hash.len(), 64);
        assert!(map_hash.bytes().all(|byte| byte.is_ascii_hexdigit()));

        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let result = ctx.search(
            &state,
            &TimeControl {
                max_depth: 2,
                allotted_budget_ms: Some(50),
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        let info = QbpInfo(&result).to_string();
        assert!(info
            .split_ascii_whitespace()
            .any(|field| field == "wallq_tc_budget_ms=50"));
        assert!(info
            .split_ascii_whitespace()
            .any(|field| field == "wallq_tc_active_lanes=1"));
        let fires = info
            .split_ascii_whitespace()
            .find_map(|field| field.strip_prefix("wallq_tc_fires="))
            .expect("QBP info must contain WALLQ-TC fires")
            .parse::<u64>()
            .expect("WALLQ-TC fires must parse as an unsigned integer");
        assert_eq!(fires, result.wallq_tc_fires);
        assert!(fires > 0, "known WALLQ-TC fixture must be a positive control");
    }


    #[test]
    fn qbp_info_reports_race2w_marginal_layers_only_for_active_probe() {
        let state = parse_state("p0=a7;p1=i4;w0=2;w1=0;h=-;v=-;t=0").unwrap();
        let mut plain_features = Features::default();
        plain_features.threads = 1;
        plain_features.race2w = true;
        let mut probe_features = plain_features.clone();
        probe_features.set_probe_race2w(true);
        let tc = TimeControl {
            max_depth: 3,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let plain = SearchContext::new_with_tt_mb(plain_features, 1)
            .unwrap()
            .search(&state, &tc);
        let probe = SearchContext::new_with_tt_mb(probe_features, 1)
            .unwrap()
            .search(&state, &tc);
        let plain_info = QbpInfo(&plain).to_string();
        let probe_info = qbp_info_with_policy_overhead(&probe);
        assert!(!plain_info.contains("race2w_"));
        assert!(probe_info.contains("race2w_probe_active=1"));
        assert!(probe_info.contains("race2w_calls="));
        assert!(probe_info.contains("race2w_layer0_fires=0"));
        assert!(probe_info.contains("race2w_layer2_fires="));
        assert!(probe_info.contains("race2w_marginal_fires="));
        assert!(probe_info.contains("race2w_solver_ns="));
        assert!(probe_info.contains("policy_overhead_ns="));
    }

    #[test]
    fn qbp_info_reports_prime_cmh_reset_measurement_only_when_active() {
        let mut inactive_features = Features::default();
        inactive_features.threads = 1;
        let active_features = Features::parse(&args(&[
            "--feature",
            "threads=1",
            "--feature",
            "prime_cmh_root_reset=on",
        ]))
        .unwrap();
        let state = start_state();
        let tc = TimeControl {
            max_depth: 2,
            allotted_budget_ms: Some(50),
            soft_deadline: None,
            hard_deadline: None,
        };
        let inactive = SearchContext::new_with_tt_mb(inactive_features, 1)
            .unwrap()
            .search(&state, &tc);
        let active = SearchContext::new_with_tt_mb(active_features, 1)
            .unwrap()
            .search(&state, &tc);
        assert!(!QbpInfo(&inactive)
            .to_string()
            .contains("prime_cmh_root_reset_"));

        let info = qbp_info_with_policy_overhead(&active);
        for name in [
            "prime_cmh_root_reset_active",
            "prime_cmh_root_reset_lanes",
            "prime_cmh_root_reset_entries_cleared",
            "prime_cmh_root_reset_full_clear_lanes",
            "prime_cmh_root_reset_ns",
            "policy_overhead_ns",
        ] {
            assert_eq!(
                info.split_ascii_whitespace()
                    .filter(|field| field.starts_with(&format!("{name}=")))
                    .count(),
                1,
                "missing or duplicate {name} in {info}",
            );
        }
        assert!(info.contains("prime_cmh_root_reset_active=1"));
        assert!(info.contains("prime_cmh_root_reset_lanes=1"));
        let field = |name: &str| {
            info.split_ascii_whitespace()
                .find_map(|field| field.strip_prefix(&format!("{name}=")))
                .unwrap()
                .parse::<u128>()
                .unwrap()
        };
        assert!(field("policy_overhead_ns") >= field("prime_cmh_root_reset_ns"));
    }

    #[test]
    fn qbp_info_reports_exact_ztail_schema_only_for_active_probe() {
        let state = bench_positions().unwrap()[0];
        let mut plain_features = Features::default();
        plain_features.threads = 1;
        let mut probe_features = plain_features.clone();
        probe_features.set_probe_ztail_ord(true);
        let tc = TimeControl {
            max_depth: 4,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let plain = SearchContext::new_with_tt_mb(plain_features, 1)
            .unwrap()
            .search(&state, &tc);
        let probe = SearchContext::new_with_tt_mb(probe_features, 1)
            .unwrap()
            .search(&state, &tc);
        let plain_info = QbpInfo(&plain).to_string();
        let probe_info = qbp_info_with_policy_overhead(&probe);
        assert!(!plain_info.contains("ztail_"));
        for name in [
            "ztail_probe_active",
            "ztail_lmp_pruned_moves",
            "ztail_lmp_pruned_zero_nontight_walls",
            "ztail_interior_gt6_nodes",
            "ztail_zero_group_boundary_straddle_nodes",
            "ztail_order_calls",
            "ztail_order_self_ns",
        ] {
            assert_eq!(
                probe_info
                    .split_ascii_whitespace()
                    .filter(|field| field.starts_with(&format!("{name}=")))
                    .count(),
                1,
                "missing or duplicate {name} in {probe_info}",
            );
        }
        assert!(probe_info.contains("ztail_probe_active=1"));
        assert!(probe_info.contains("policy_overhead_ns="));
        assert!(probe
            .revived3_probe
            .as_deref()
            .is_some_and(|telemetry| telemetry.ztail.order_calls > 0));
    }

    #[test]
    fn ztail_nonce_requirements_fail_closed_for_qbp_and_standalone_bench() {
        assert_eq!(
            qbp_probe_nonce_error(false, true, false, false, "genmove").as_deref(),
            Some("error ZTAIL probe requires nonce before genmove"),
        );
        assert_eq!(
            qbp_probe_nonce_error(false, true, false, false, "gendepth").as_deref(),
            Some("error ZTAIL probe requires nonce before gendepth"),
        );
        assert!(qbp_probe_nonce_error(false, true, false, true, "genmove").is_none());
        assert!(qbp_probe_nonce_error(false, false, false, false, "genmove").is_none());

        let error = command_bench(&args(&[
            "qbr",
            "bench",
            "--depth",
            "1",
            "--feature",
            "probe_ztail_ord=on",
        ]))
        .unwrap_err();
        assert!(error.contains("ZTAIL probe bench requires --probe-nonce"));
    }

    #[test]
    fn lmr_evgap_root_parser_event_id_and_arm_states_are_exact() {
        let state = start_state().to_canonical_string();
        let root_id = crate::sha256::hex_digest(state.as_bytes());
        let invocation = parse_lmr_evgap_root_invocation(&args(&[
            "qbr",
            "lmr-evgap-root",
            "--state",
            &state,
            "--root-id",
            &root_id,
            "--ms",
            "50",
            "--arm",
            "T",
            "--accepted-process-attempt",
            "0",
            "--probe-nonce",
            "0123456789abcdef0123456789abcdef",
            "--threads",
            "4",
            "--tt-mb",
            "64",
        ]))
        .unwrap();
        assert_eq!(invocation.arm, LmrEvgapRootArm::T);
        assert!(invocation.arm.treatment_active());
        assert!(!invocation.arm.observation_active());
        assert!(invocation.arm.telemetry_available());
        assert!(!invocation.arm.soundness_labels());
        assert_eq!(invocation.budget_ms, 50);

        assert_eq!(
            lmr_evgap_node_event_id(
                &("0123456789abcdef".repeat(4)),
                50,
                3,
                4,
                5,
            ),
            "0fb4dd4b4791bb467b6c98d3158f849fbc36af701a87ff43e5029d3703d39956",
        );

        let mut invalid = args(&[
            "qbr",
            "lmr-evgap-root",
            "--state",
            &state,
            "--root-id",
            &root_id,
            "--ms",
            "50",
            "--arm",
            "S",
            "--accepted-process-attempt",
            "1",
            "--probe-nonce",
            "0123456789abcdef0123456789abcdef",
            "--threads",
            "4",
            "--tt-mb",
            "64",
        ]);
        assert!(parse_lmr_evgap_root_invocation(&invalid)
            .unwrap_err()
            .contains("exactly zero"));
        *invalid.iter_mut().find(|value| value.as_str() == "1").unwrap() = "0".to_owned();
        let nonce_index = invalid
            .iter()
            .position(|value| value == "--probe-nonce")
            .unwrap()
            + 1;
        invalid[nonce_index] = "ABCDEF0123456789ABCDEF0123456789".to_owned();
        assert!(parse_lmr_evgap_root_invocation(&invalid)
            .unwrap_err()
            .contains("lowercase"));
    }

    #[test]
    fn lmr_evgap_qbp_treatment_is_nonce_bound_and_emits_active_marker() {
        assert_eq!(
            qbp_probe_nonce_error(false, false, true, false, "genmove").as_deref(),
            Some("error LMR-EVGAP probe requires nonce before genmove"),
        );
        assert_eq!(
            qbp_probe_nonce_error(false, false, true, false, "gendepth").as_deref(),
            Some("error LMR-EVGAP probe requires nonce before gendepth"),
        );
        assert!(qbp_probe_nonce_error(false, false, true, true, "genmove").is_none());

        let mut features = Features::default();
        features.threads = 1;
        features.set_lmr_evgap(true);
        let result = SearchContext::new_with_tt_mb(features, 1)
            .unwrap()
            .search(
                &bench_positions().unwrap()[0],
                &TimeControl {
                    max_depth: 3,
                    allotted_budget_ms: None,
                    soft_deadline: None,
                    hard_deadline: None,
                },
            );
        let info = qbp_info_with_policy_overhead(&result);
        assert!(info.contains("lmr_evgap_probe_active=1"));
        assert!(info.contains("all_lmr_reduction_events="));
        assert!(info.contains("evgap_lmr_events=0"));
        assert!(info.contains("policy_overhead_ns="));
    }

    #[test]
    fn qbp_empty_root_is_explicit_nomove_without_renaming_legal_a1() {
        let terminal = parse_state("p0=e9;p1=e8;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.partial_root_admit = true;
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let result = ctx.search(
            &terminal,
            &TimeControl {
                max_depth: 1,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            },
        );

        assert!(!result.has_legal_move);
        assert_eq!(qbp_move_reply(&result), "nomove");
        let info = QbpInfo(&result).to_string();
        assert!(info
            .split_ascii_whitespace()
            .any(|field| field == "incumbent_move=none"));
        assert!(!info
            .split_ascii_whitespace()
            .any(|field| field == "incumbent_move=a1"));
        assert_eq!(action_name(parse_action("a1").unwrap()), "a1");
    }

    #[test]
    fn qbp_process_nonce_accepts_only_canonical_128_bit_hex() {
        assert!(valid_process_nonce("0123456789abcdef0123456789abcdef"));
        assert!(!valid_process_nonce("0123456789ABCDEF0123456789ABCDEF"));
        assert!(!valid_process_nonce("0123456789abcdef"));
        assert!(!valid_process_nonce("g123456789abcdef0123456789abcdef"));
    }

    #[test]
    fn standalone_probe_nonce_is_unique_and_canonical() {
        let nonce = "0123456789abcdef0123456789abcdef";
        assert_eq!(
            parse_probe_nonce(&args(&["--depth", "8", "--probe-nonce", nonce])).unwrap(),
            Some(nonce.to_owned())
        );
        assert!(parse_probe_nonce(&args(&[
            "--probe-nonce",
            nonce,
            "--probe-nonce",
            nonce,
        ]))
        .is_err());
        assert!(parse_probe_nonce(&args(&["--probe-nonce", "ABC"])).is_err());
    }

    #[test]
    fn qbp_genmove_proof_attests_the_engine_received_budget_without_search_state() {
        let nonce = "0123456789abcdef0123456789abcdef";
        assert_eq!(
            qbp_genmove_proof(nonce, 7, "50"),
            concat!(
                "info process_nonce=0123456789abcdef0123456789abcdef ",
                "genmove_sequence=7 genmove_budget_ms=50"
            )
        );
        assert_eq!(
            qbp_genmove_proof(nonce, 8, "00100"),
            concat!(
                "info process_nonce=0123456789abcdef0123456789abcdef ",
                "genmove_sequence=8 genmove_budget_ms=00100"
            ),
            "the attestation must echo the received token, not a rewritten value"
        );
    }

    #[test]
    fn effective_feature_map_report_is_parse_only_and_binds_off_epoch() {
        let features = Features::parse(&args(&[
            "--feature",
            "threads=1",
            "--feature",
            "wallq_tc=off",
        ]))
        .unwrap();
        let report = effective_feature_map_report(&features);
        assert!(report.starts_with(&format!(
            "{{\"schema\":\"{EFFECTIVE_FEATURE_MAP_SCHEMA}\",\"bytes_hex\":\""
        )));
        assert!(report.contains(&format!(
            "\",\"sha256\":\"{}\"}}",
            features.effective_feature_map_hash()
        )));
        assert!(report
            .bytes()
            .all(|byte| !byte.is_ascii_uppercase()));
    }

    #[test]
    fn qbp_info_reports_partial_root_admission_primitives() {
        let mut features = Features::default();
        features.threads = 1;
        features.partial_root_admit = true;
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let result = ctx.search(
            &start_state(),
            &TimeControl {
                max_depth: 4,
                allotted_budget_ms: Some(50),
                soft_deadline: Some(Instant::now() - Duration::from_millis(1)),
                hard_deadline: None,
            },
        );
        let info = QbpInfo(&result).to_string();
        for field in [
            "partial_root_active=1",
            "guard_bypassed=1",
            "guard=soft",
            "incumbent_depth=1",
            "extra_completed=1",
            "extra_aborted=0",
            "adoption_bound_only=0",
        ] {
            assert!(
                info.split_ascii_whitespace().any(|actual| actual == field),
                "missing {field} in {info}",
            );
        }
        assert!(info
            .split_ascii_whitespace()
            .any(|field| field.starts_with("overhead_ns=")));
        let production_info = qbp_info_with_policy_overhead(&result);
        assert!(production_info
            .split_ascii_whitespace()
            .any(|field| field.starts_with("policy_overhead_ns=")));
    }

    #[test]
    fn qbp_info_reports_root_prevbound_primary_and_all_iteration_counts() {
        let mut features = Features::default();
        features.threads = 1;
        features.set_probe_root_prevbound(true);
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let result = ctx.search(
            &start_state(),
            &TimeControl {
                max_depth: 3,
                allotted_budget_ms: Some(50),
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        let info = qbp_info_with_policy_overhead(&result);
        for field in [
            "root_prevbound_active=1",
            "attempt_depth=3",
            "attempt_completed=1",
            "attempt_aborted=0",
            "attempts=2",
        ] {
            assert!(
                info.split_ascii_whitespace().any(|actual| actual == field),
                "missing {field} in {info}",
            );
        }
        for name in [
            "verified_full_window_nonincumbents",
            "bound_above_incumbent",
            "qualifying_full_window",
            "all_iterations_verified_full_window_nonincumbents",
            "all_iterations_bound_above_incumbent",
            "all_iterations_qualifying_full_window",
            "overhead_ns",
            "policy_overhead_ns",
        ] {
            assert!(
                info.split_ascii_whitespace()
                    .any(|field| field.starts_with(&format!("{name}="))),
                "missing {name} in {info}",
            );
        }
    }

    #[test]
    fn qbp_info_reports_rep0_audit_schema_only_when_active() {
        let mut inactive_features = Features::default();
        inactive_features.threads = 1;
        let mut inactive = SearchContext::new_with_tt_mb(inactive_features, 1).unwrap();
        let tc = TimeControl {
            max_depth: 2,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let inactive_result = inactive.search(&start_state(), &tc);
        let inactive_info = QbpInfo(&inactive_result).to_string();
        assert!(!inactive_info.contains("rep0_"));

        let mut active_features = Features::default();
        active_features.threads = 1;
        active_features.rep0_path = true;
        let mut active = SearchContext::new_with_tt_mb(active_features, 1).unwrap();
        let result = active.search(&start_state(), &tc);
        let info = QbpInfo(&result).to_string();
        for (name, expected) in [
            ("rep0_nodes", result.rep0.nodes),
            ("rep0_fires", result.rep0.fires),
            ("rep0_roots_touched", result.rep0.roots_touched),
            ("rep0_tt_stores", result.rep0.tt_stores),
            (
                "rep0_tt_stores_suppressed",
                result.rep0.tt_stores_suppressed,
            ),
        ] {
            assert_eq!(
                info.split_ascii_whitespace()
                    .filter(|field| *field == format!("{name}={expected}"))
                    .count(),
                1,
                "missing or duplicate {name} in {info}",
            );
        }
    }

    #[test]
    fn qbp_info_reports_complete_tt_gen_telemetry_schema() {
        let mut features = Features::default();
        features.threads = 1;
        features.tt_gen_telem = true;
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let result = ctx.search(
            &start_state(),
            &TimeControl {
                max_depth: 2,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        let info = qbp_info_with_policy_overhead(&result);
        for name in [
            "tt_gen_generation",
            "tt_gen_stores_attempted",
            "tt_gen_stores_blocked_deeper",
            "tt_gen_stores_blocked_deeper_stale_true",
            "tt_gen_stores_blocked_deeper_stale_mod4",
            "tt_gen_stores_blocked_deeper_stale_alien_true",
            "tt_gen_stores_blocked_deeper_stale_alien_mod4",
            "tt_gen_probes",
            "tt_gen_hits",
            "tt_gen_hits_stale_true",
            "tt_gen_hits_stale_mod4",
            "tt_gen_bound_cutoffs",
            "tt_gen_stale_hits_causing_bound_cutoff_true",
            "tt_gen_stale_hits_causing_bound_cutoff_mod4",
            "tt_gen_stale_hits_supplying_adopted_tt_move_true",
            "tt_gen_stale_hits_supplying_adopted_tt_move_mod4",
            "tt_gen_exact_evicted_by_deeper_nonexact",
            "tt_gen_occupancy_sample_slots",
            "tt_gen_occupancy_occupied",
            "tt_gen_occupancy_stale_true",
            "tt_gen_occupancy_stale_mod4",
            "tt_gen_alien_sample_eligible",
            "tt_gen_alien_checks",
            "tt_gen_alien_accepts_30",
            "tt_gen_alien_unknown",
            "tt_gen_overhead_ns",
            "policy_overhead_ns",
        ] {
            assert_eq!(
                info.split_ascii_whitespace()
                    .filter(|field| field.starts_with(&format!("{name}=")))
                    .count(),
                1,
                "missing or duplicate {name} in {info}",
            );
        }
        assert_eq!(result.tt_gen.generation, 1);
        assert!(result.tt_gen.probes > 0);
        assert!(result.tt_gen.stores_attempted > 0);
    }

    #[test]
    fn qbp_info_reports_lmp_tc_n16_prunes_requested_budget_and_total_overhead() {
        let mut features = Features::parse(&args(&[
            "--feature",
            "threads=1",
            "--feature",
            "wallq_tc=off",
            "--feature",
            "lmp_tc_n16=on",
        ]))
        .unwrap();
        features.threads = 1;
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let result = ctx.search(
            &bench_positions().unwrap()[0],
            &TimeControl {
                max_depth: 6,
                allotted_budget_ms: Some(50),
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        assert!(result.lmp_tc_n16_enabled);
        assert!(result.lmp_tc_n16_active);
        assert_eq!(result.lmp_n, 16);
        assert!(result.lmp_tc_n16_fires > 0);

        let info = qbp_info_with_policy_overhead(&result);
        for field in [
            "lmp_tc_n16_enabled=1",
            "lmp_tc_requested_ms=50",
            "lmp_tc_n16_active=1",
            "lmp_n=16",
            "lmp_tc_n16_pruned=1",
        ] {
            assert!(
                info.split_ascii_whitespace().any(|actual| actual == field),
                "missing {field} in {info}",
            );
        }
        let integer = |name: &str| {
            info.split_ascii_whitespace()
                .find_map(|field| field.strip_prefix(&format!("{name}=")))
                .unwrap_or_else(|| panic!("missing {name} in {info}"))
                .parse::<u128>()
                .unwrap()
        };
        assert_eq!(integer("lmp_tc_n16_lanes"), u128::from(result.lmp_tc_n16_fires));
        assert_eq!(
            integer("lmp_tc_n16_overhead_ns"),
            result.lmp_tc_n16_overhead_nanos,
        );
        assert!(integer("policy_overhead_ns") >= result.lmp_tc_n16_overhead_nanos);
    }

    #[test]
    fn qbp_info_reports_pred_cal_policy_and_inert_fixed_depth_frame() {
        let mut features = Features::parse(&args(&[
            "--feature",
            "threads=1",
            "--feature",
            "wallq_tc=off",
            "--feature",
            "pred_cal_50=a",
        ]))
        .unwrap();
        features.threads = 1;
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let result = ctx.search(
            &bench_positions().unwrap()[0],
            &TimeControl {
                max_depth: 2,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        let info = qbp_info_with_policy_overhead(&result);
        for field in [
            "pred_cal_enabled=1",
            "pred_cal_arm=a",
            "pred_cal_active=0",
            "pred_cal_requested_ms=none",
            "pred_cal_decision=0",
            "pred_cal_iteration_started=0",
        ] {
            assert!(
                info.split_ascii_whitespace().any(|actual| actual == field),
                "missing {field} in {info}",
            );
        }
        assert!(info
            .split_ascii_whitespace()
            .any(|field| field.starts_with("policy_overhead_ns=")));
    }

    #[test]
    fn tt_mb_parser_handles_absence_interleaving_and_repetition() {
        assert_eq!(parse_tt_mb(&[]).unwrap(), None);
        let values = args(&[
            "--feature",
            "killers=on",
            "--tt-mb",
            "8",
            "--seed",
            "7",
            "--tt-mb",
            "16",
        ]);
        assert_eq!(parse_tt_mb(&values).unwrap(), Some(16));
    }

    #[test]
    fn tt_mb_parser_rejects_missing_zero_and_malformed_values() {
        for values in [
            args(&["--tt-mb"]),
            args(&["--tt-mb", "0"]),
            args(&["--tt-mb", "many"]),
        ] {
            assert!(parse_tt_mb(&values).is_err());
        }
    }

    #[test]
    fn bench_window_defaults_and_validates_diagnostic_shards() {
        assert_eq!(parse_bench_window(&[], 8).unwrap(), (0, 8));
        assert_eq!(
            parse_bench_window(&args(&["--bench-start", "4", "--bench-count", "2"]), 8)
                .unwrap(),
            (4, 6)
        );
        assert!(parse_bench_window(&args(&["--bench-start", "8"]), 8).is_err());
        assert!(parse_bench_window(&args(&["--bench-count", "0"]), 8).is_err());
        assert!(
            parse_bench_window(&args(&["--bench-start", "7", "--bench-count", "2"]), 8)
                .is_err()
        );
    }

    #[test]
    fn wallq_tc_probe_force_off_preserves_the_exact_fixed_depth_bench_signature() {
        let mut features = Features::parse(&args(&[
            "--feature",
            "wallq_tc_probe_force=off",
        ]))
        .unwrap();
        features.threads = 1;
        let mut ctx = SearchContext::new(features);
        let tc = TimeControl {
            max_depth: 6,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let mut total_nodes = 0u64;
        let mut signature_input = String::new();

        for (index, state) in bench_positions().unwrap().iter().enumerate() {
            ctx.begin_new_game();
            ctx.clear_tt_for_allotted_budget(None);
            let result = ctx.search(state, &tc);
            let best = action_name(result.best_action);
            total_nodes = total_nodes.saturating_add(result.nodes);
            signature_input.push_str(&format!("{index}:{}:{best};", result.nodes));
            assert_eq!(result.wallq_tc_active_lanes, 0);
            assert_eq!(result.wallq_tc_fires, 0);
        }

        assert_eq!(total_nodes, 281_832);
        assert_eq!(fnv1a64(&signature_input), 17_389_156_364_253_996_563);
    }

    #[test]
    fn lmp_tc_n16_off_and_on_preserve_the_exact_fixed_depth_bench_signature() {
        for enabled in [false, true] {
            let mut features = Features::parse(&args(&[
                "--feature",
                if enabled {
                    "lmp_tc_n16=on"
                } else {
                    "lmp_tc_n16=off"
                },
            ]))
            .unwrap();
            features.threads = 1;
            let mut ctx = SearchContext::new(features);
            let tc = TimeControl {
                max_depth: 6,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            };
            let mut total_nodes = 0u64;
            let mut signature_input = String::new();

            for (index, state) in bench_positions().unwrap().iter().enumerate() {
                ctx.begin_new_game();
                ctx.clear_tt_for_allotted_budget(None);
                let result = ctx.search(state, &tc);
                let best = action_name(result.best_action);
                total_nodes = total_nodes.saturating_add(result.nodes);
                signature_input.push_str(&format!("{index}:{}:{best};", result.nodes));
                assert!(!result.lmp_tc_n16_active, "enabled={enabled}");
                assert_eq!(result.lmp_n, 24, "enabled={enabled}");
                assert_eq!(result.lmp_tc_n16_fires, 0, "enabled={enabled}");
            }

            assert_eq!(total_nodes, 281_832, "enabled={enabled}");
            assert_eq!(
                fnv1a64(&signature_input),
                17_389_156_364_253_996_563,
                "enabled={enabled}",
            );
        }
    }

    #[test]
    fn pred_cal_arms_and_replay_preserve_the_exact_fixed_depth_bench_signature() {
        let configurations = [
            vec!["--feature", "pred_cal_50=off"],
            vec!["--feature", "pred_cal_50=a"],
            vec![
                "--feature",
                "pred_cal_50=b",
            ],
            vec![
                "--feature",
                "partial_root_admit=on",
                "--feature",
                "probe_pred_cal_replay=on",
            ],
        ];
        for configuration in configurations {
            let mut features = Features::parse(&args(&configuration)).unwrap();
            features.threads = 1;
            let mut ctx = SearchContext::new(features);
            let tc = TimeControl {
                max_depth: 6,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            };
            let mut total_nodes = 0u64;
            let mut signature_input = String::new();

            for (index, state) in bench_positions().unwrap().iter().enumerate() {
                ctx.begin_new_game();
                ctx.clear_tt_for_allotted_budget(None);
                let result = ctx.search(state, &tc);
                let best = action_name(result.best_action);
                total_nodes = total_nodes.saturating_add(result.nodes);
                signature_input.push_str(&format!("{index}:{}:{best};", result.nodes));
                assert!(!result.pred_cal.active, "configuration={configuration:?}");
                assert!(!result.pred_cal.decision_recorded);
            }

            assert_eq!(total_nodes, 281_832, "configuration={configuration:?}");
            assert_eq!(
                fnv1a64(&signature_input),
                17_389_156_364_253_996_563,
                "configuration={configuration:?}",
            );
        }
    }

    #[test]
    fn partial_root_off_and_on_preserve_the_exact_fixed_depth_bench_signature() {
        let mut identities = Vec::new();
        for enabled in [false, true] {
            let mut features = Features::parse(&args(&[
                "--feature",
                if enabled {
                    "partial_root_admit=on"
                } else {
                    "partial_root_admit=off"
                },
            ]))
            .unwrap();
            features.threads = 1;
            let mut ctx = SearchContext::new(features);
            let tc = TimeControl {
                max_depth: 6,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            };
            let mut total_nodes = 0u64;
            let mut signature_input = String::new();
            let mut identity = Vec::new();

            for (index, state) in bench_positions().unwrap().iter().enumerate() {
                ctx.begin_new_game();
                ctx.clear_tt_for_allotted_budget(None);
                let result = ctx.search(state, &tc);
                let best = action_name(result.best_action);
                total_nodes = total_nodes.saturating_add(result.nodes);
                signature_input.push_str(&format!("{index}:{}:{best};", result.nodes));
                identity.push((
                    result.best_action,
                    result.score,
                    result.depth,
                    result.nodes,
                    result.main_nodes,
                ));
                assert_eq!(result.partial_root.active, enabled);
                assert!(!result.partial_root.guard_bypassed);
                assert!(!result.partial_root.final_changed);
                assert!(!result.partial_root.authoritative_override);
            }

            assert_eq!(total_nodes, 281_832, "enabled={enabled}");
            assert_eq!(
                fnv1a64(&signature_input),
                17_389_156_364_253_996_563,
                "enabled={enabled}",
            );
            identities.push(identity);
        }
        assert_eq!(identities[0], identities[1], "off/on fixed-depth identity");
    }

    #[test]
    fn timed_bench_budget_parser_is_optional_positive_and_last_wins() {
        assert_eq!(parse_bench_ms(&[]).unwrap(), None);
        assert_eq!(
            parse_bench_ms(&args(&["--ms", "50", "--feature", "wallq_tc=on"])).unwrap(),
            Some(50)
        );
        assert_eq!(parse_bench_ms(&args(&["--ms", "50", "--ms", "100"])).unwrap(), Some(100));
        for values in [args(&["--ms"]), args(&["--ms", "0"]), args(&["--ms", "bad"])] {
            assert!(parse_bench_ms(&values).is_err());
        }
    }

}


/// Dump the v4f active-index sets and 12-wide dense row for each canonical
/// state in a file (one per line). The battery compares these bytes against
/// the independent Python mirror; the trainer consumes them as the single
/// extraction source (train/deploy parity is structural).
fn command_v4f_features(args: &[String]) -> Result<(), String> {
    if args.len() != 3 {
        return Err("usage: qbr v4f-features <states.txt>".to_owned());
    }
    let text = std::fs::read_to_string(&args[2])
        .map_err(|error| format!("{}: cannot read states: {error}", args[2]))?;
    println!("# qbr-v4f-features-v1");
    println!("# feature_schema_sha256={}", nnue::V4F_FEATURE_SCHEMA_SHA256);
    println!("# columns=active_sparse_csv|dense12_csv");
    for (line_number, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let state = parse_state(line).ok_or_else(|| {
            format!("{} line {}: invalid state", args[2], line_number + 1)
        })?;
        if state.to_canonical_string() != line {
            return Err(format!(
                "{} line {}: state is not canonical",
                args[2],
                line_number + 1
            ));
        }
        let row = nnue::v4f_feature_row(&state)?;
        println!("{row}");
    }
    Ok(())
}

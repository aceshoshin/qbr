//! Quantized NNUE v2 loader, feature transformer, and integer inference.
//!
//! The sparse board accumulator contains the two pawn planes and both wall
//! anchor planes.  It is updated on moves without touching topology.  The STM
//! sparse feature is applied transiently during inference; the six dense
//! wall-count/BFS/tight-edge inputs are refreshed from the state at every
//! evaluation because four of them depend on the complete topology.

use std::collections::{BTreeMap, HashSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::bench::bench_positions;
use crate::bfs::{
    distance_to_row_for_wall, distances_to_row, shortest_route_edge_count,
    shortest_route_set_to_row_with_distances, DistanceQuery, Topology,
};
use crate::fnv::fnv1a64;
use crate::movegen::{geometrically_available_wall_slots, legal_actions, MoveList};
use crate::sha256;
use crate::state::{parse_state, winner, Action, ActionKind, State};
#[cfg(test)]
use crate::state::start_state;

const MAGIC: &[u8; 8] = b"QBRNNQ02";
const VERSION: u32 = 2;
const HEADER_BYTES: usize = 48;
const BLOB_BYTES: usize = 84_116;
pub const SPARSE_INPUTS: usize = 291;
pub const DENSE_INPUTS: usize = 6;
pub const FT_SIZE: usize = 256;
pub const HIDDEN_SIZE: usize = 32;
const OUTPUT_SIZE: usize = 1;
const DIMS: [u32; 5] = [291, 6, 256, 32, 1];
const WEIGHT_SCALE: i32 = 64;
const ACTIVATION_SCALE: i32 = 64;
const OUTPUT_SCALE: i32 = 4096;
const MAX_ACTIVE_SPARSE: i64 = 23;
const FEATURE_CONVENTION: &str = "qbr-nnue-sparse-l2-scalars-v2";
const MANIFEST_SCHEMA: &str = "qbr-nnue-manifest-v2";
const EXPECTATION_SCHEMA: &str = "qbr-quantized-parity-v2";
const SEAL_STATE_SCHEMA: &str = "qbr-nnue-v2-seal-parity-states-v1";
const SEAL_V2_ROOTS_SHA256: &str =
    "515088f4cfd9b5257809f2a5333a9d0c10ad584725c14d352049181ef46ba24c";
const SEAL_V3_ROOTS_SHA256: &str =
    "685d7e4590abe4343b2bbb96d61232d2379af4f84aa96553139ce86b9f2ad21f";
const SEAL_V2_ROOTS: usize = 5_000;
const SEAL_V3_ROOTS: usize = 3_000;
const SEAL_FIXTURES: usize = 100;
const MAX_ORDINARY_SCORE: i32 = 28_999;

const P0_PAWN: usize = 0;
const P1_PAWN: usize = 81;
const H_WALLS: usize = 162;
const V_WALLS: usize = 226;
const STM: usize = 290;

#[derive(Clone, Debug)]
pub struct Network {
    ft_weights: Box<[i8]>,
    ft_bias: Box<[i32]>,
    hidden_weights: Box<[i8]>,
    hidden_bias: Box<[i32]>,
    output_weights: Box<[i8]>,
    output_bias: i32,
    centisteps_per_logit: f32,
    digest: String,
    manifest_digest: String,
    checkpoint_digest: Option<String>,
    path: PathBuf,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Accumulator {
    /// Bias plus active board columns. STM is deliberately transient.
    values: [i16; FT_SIZE],
}

#[derive(Clone, Copy, Debug)]
struct OverflowReport {
    ft: i64,
    hidden: i64,
    output: i64,
}

#[derive(Clone, Debug)]
pub struct ParityReport {
    pub count: usize,
    pub input_mismatches: usize,
    pub raw_mismatches: usize,
    pub rounded_mismatches: usize,
    pub max_abs_centistep_deviation: f64,
}

/// Result of the ABI-SEAL-0 all-action accumulator certification. A mismatch
/// aborts the run, so a returned report always represents an exact pass.
#[derive(Clone, Debug)]
pub struct SealParityReport {
    pub count: usize,
    pub root_states: usize,
    pub fixture_rechecks: usize,
    pub v2_count: usize,
    pub v3_count: usize,
    pub transitions: usize,
    pub make_checks: usize,
    pub unmake_checks: usize,
}

#[derive(Clone, Debug)]
struct SealStateRecord {
    source: SealSource,
    root_id: String,
    fnv1a64: String,
    state_text: String,
    state: State,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum SealSource {
    V2,
    V3,
}

impl SealSource {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "v2" => Some(Self::V2),
            "v3" => Some(Self::V3),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::V2 => "v2",
            Self::V3 => "v3",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BenchmarkReport {
    pub iterations: u64,
    pub position: String,
    pub active_board_features: u32,
    pub forward_only_evals_per_second: f64,
    pub dense_refreshes_per_second: f64,
    pub sparse_updates_per_second: f64,
    pub incremental_evals_per_second: f64,
    pub full_refresh_evals_per_second: f64,
    pub forward_only_ns: f64,
    pub dense_refresh_ns: f64,
    pub sparse_update_ns: f64,
    pub incremental_total_ns: f64,
    pub full_refresh_total_ns: f64,
    pub checksum: i64,
}

impl Network {
    #[cfg(test)]
    pub(crate) fn constant_for_test(output_bias: i32) -> Self {
        Self {
            ft_weights: vec![0; FT_SIZE * SPARSE_INPUTS].into_boxed_slice(),
            ft_bias: vec![0; FT_SIZE].into_boxed_slice(),
            hidden_weights: vec![0; HIDDEN_SIZE * (FT_SIZE + DENSE_INPUTS)]
                .into_boxed_slice(),
            hidden_bias: vec![0; HIDDEN_SIZE].into_boxed_slice(),
            output_weights: vec![0; HIDDEN_SIZE].into_boxed_slice(),
            output_bias,
            centisteps_per_logit: 300.0,
            digest: "test-constant".to_owned(),
            manifest_digest: "test-constant-manifest".to_owned(),
            checkpoint_digest: None,
            path: PathBuf::from("test-constant.qnn"),
        }
    }

    /// Load and fully validate a Python-exported ABI-v2 blob and its mandatory
    /// adjacent manifest. Nothing is logged until all validation has passed.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let blob_bytes = fs::metadata(path)
            .map_err(|error| format!("{}: cannot stat NNUE blob: {error}", path.display()))?
            .len();
        if blob_bytes != BLOB_BYTES as u64 {
            return Err(format!(
                "{}: NNUE payload length {blob_bytes} != expected {BLOB_BYTES}",
                path.display()
            ));
        }
        let raw = fs::read(path)
            .map_err(|error| format!("{}: cannot read NNUE blob: {error}", path.display()))?;
        let digest = sha256::hex_digest(&raw);
        let mut manifest_name = OsString::from(path.as_os_str());
        manifest_name.push(".manifest.json");
        let manifest_path = PathBuf::from(manifest_name);
        let manifest_raw = fs::read(&manifest_path).map_err(|error| {
            format!(
                "{}: cannot read required JSON: {error}",
                manifest_path.display()
            )
        })?;
        let manifest_digest = sha256::hex_digest(&manifest_raw);
        let manifest = JsonParser::parse(&manifest_raw)
            .map_err(|error| format!("{}: invalid JSON: {error}", manifest_path.display()))?;

        validate_manifest_header(&manifest, &digest)?;
        if raw.len() < HEADER_BYTES {
            return Err(format!("{}: truncated NNUE header", path.display()));
        }
        if &raw[..8] != MAGIC {
            return Err(format!("{}: bad NNUE magic", path.display()));
        }
        let version = read_u32(&raw, 8)?;
        if version != VERSION {
            return Err(format!("{}: unsupported NNUE version {version}", path.display()));
        }
        let mut dims = [0u32; 5];
        for (index, value) in dims.iter_mut().enumerate() {
            *value = read_u32(&raw, 12 + 4 * index)?;
        }
        if dims != DIMS {
            return Err(format!(
                "{}: unsupported NNUE dimensions {dims:?}, expected {DIMS:?}",
                path.display()
            ));
        }
        let scales = [
            read_f32(&raw, 32)?,
            read_f32(&raw, 36)?,
            read_f32(&raw, 40)?,
            read_f32(&raw, 44)?,
        ];
        if scales[0].to_bits() != 64.0f32.to_bits()
            || scales[1].to_bits() != 64.0f32.to_bits()
            || scales[2].to_bits() != 4096.0f32.to_bits()
            || !scales[3].is_finite()
            || scales[3] <= 0.0
        {
            return Err(format!("{}: unsupported NNUE scales {scales:?}", path.display()));
        }
        validate_manifest_body(&manifest, &dims, &scales)?;
        let checkpoint_digest = manifest_checkpoint_digest(&manifest)?;

        let expected_bytes = HEADER_BYTES
            + FT_SIZE * SPARSE_INPUTS
            + 4 * FT_SIZE
            + HIDDEN_SIZE * (FT_SIZE + DENSE_INPUTS)
            + 4 * HIDDEN_SIZE
            + OUTPUT_SIZE * HIDDEN_SIZE
            + 4 * OUTPUT_SIZE;
        debug_assert_eq!(expected_bytes, BLOB_BYTES);
        if raw.len() != expected_bytes {
            return Err(format!(
                "{}: NNUE payload length {} != expected {expected_bytes}",
                path.display(),
                raw.len()
            ));
        }

        let mut offset = HEADER_BYTES;
        let ft_weights = read_i8_array(&raw, &mut offset, FT_SIZE * SPARSE_INPUTS)?;
        let ft_bias = read_i32_array(&raw, &mut offset, FT_SIZE)?;
        let hidden_weights =
            read_i8_array(&raw, &mut offset, HIDDEN_SIZE * (FT_SIZE + DENSE_INPUTS))?;
        let hidden_bias = read_i32_array(&raw, &mut offset, HIDDEN_SIZE)?;
        let output_weights = read_i8_array(&raw, &mut offset, HIDDEN_SIZE)?;
        let output_bias = read_i32_array(&raw, &mut offset, 1)?[0];
        debug_assert_eq!(offset, raw.len());

        for (layer, weights) in [
            ("feature-transform", ft_weights.as_ref()),
            ("hidden", hidden_weights.as_ref()),
            ("output", output_weights.as_ref()),
        ] {
            if weights.contains(&i8::MIN) {
                return Err(format!(
                    "{}: {layer} weights contain forbidden -128 (Q7.6 range is -127..127)",
                    path.display()
                ));
            }
        }

        let network = Self {
            ft_weights,
            ft_bias,
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
            centisteps_per_logit: scales[3],
            digest,
            manifest_digest,
            checkpoint_digest,
            path: path.to_owned(),
        };
        let overflow = network.overflow_report()?;
        validate_manifest_overflow(&manifest, overflow)?;
        eprintln!(
            "info nnue_loaded path={} sha256={} dims=291,6,256,32,1",
            network.path.display(),
            network.digest
        );
        Ok(network)
    }

    pub fn digest(&self) -> &str {
        &self.digest
    }

    pub fn manifest_digest(&self) -> &str {
        &self.manifest_digest
    }

    pub fn try_accumulator(&self, state: &State) -> Result<Accumulator, String> {
        Accumulator::try_from_state(self, state)
    }

    /// Validate the whole NNUE input domain before entering a search.
    pub fn validate_state(&self, state: &State) -> Result<(), String> {
        let placed = state.h.count_ones() + state.v.count_ones();
        let accounted_walls = placed + u32::from(state.w0) + u32::from(state.w1);
        if accounted_walls > 20 {
            return Err(format!(
                "NNUE state accounts for {accounted_walls} walls; maximum is 20"
            ));
        }
        let accumulator = self.try_accumulator(state)?;
        let _ = self.try_forward_raw(state, &accumulator)?;
        Ok(())
    }

    pub fn try_forward_raw(&self, state: &State, accumulator: &Accumulator) -> Result<i32, String> {
        let dense = dense_inputs(state)?;
        Ok(self.forward_raw_with_dense(state.turn, accumulator, dense))
    }

    /// Diagnostic-only pre-round hidden accumulators. The production forward
    /// path intentionally remains untouched; ABI fixtures record these signed
    /// i32 values alongside the final raw output.
    fn try_hidden_accumulators_raw(
        &self,
        state: &State,
        accumulator: &Accumulator,
    ) -> Result<[i32; HIDDEN_SIZE], String> {
        let dense = dense_inputs(state)?;
        let mut hidden = [0i32; HIDDEN_SIZE];
        for (row, output) in hidden.iter_mut().enumerate() {
            let weights = &self.hidden_weights
                [row * (FT_SIZE + DENSE_INPUTS)..(row + 1) * (FT_SIZE + DENSE_INPUTS)];
            let mut sum = self.hidden_bias[row];
            for index in 0..FT_SIZE {
                let stm = if state.turn == 1 {
                    i32::from(self.ft_weights[index * SPARSE_INPUTS + STM])
                } else {
                    0
                };
                let ft = (i32::from(accumulator.values[index]) + stm)
                    .clamp(0, ACTIVATION_SCALE);
                sum += ft * i32::from(weights[index]);
            }
            for index in 0..DENSE_INPUTS {
                sum += dense[index] * i32::from(weights[FT_SIZE + index]);
            }
            *output = sum;
        }
        Ok(hidden)
    }

    #[inline]
    fn forward_raw_with_dense(
        &self,
        turn: u8,
        accumulator: &Accumulator,
        dense: [i32; DENSE_INPUTS],
    ) -> i32 {
        let mut hidden = [0i32; HIDDEN_SIZE];
        for (row, output) in hidden.iter_mut().enumerate() {
            let weights = &self.hidden_weights
                [row * (FT_SIZE + DENSE_INPUTS)..(row + 1) * (FT_SIZE + DENSE_INPUTS)];
            let mut sum = self.hidden_bias[row];
            for index in 0..FT_SIZE {
                let stm = if turn == 1 {
                    i32::from(self.ft_weights[index * SPARSE_INPUTS + STM])
                } else {
                    0
                };
                let ft = (i32::from(accumulator.values[index]) + stm)
                    .clamp(0, ACTIVATION_SCALE);
                sum += ft * i32::from(weights[index]);
            }
            for index in 0..DENSE_INPUTS {
                sum += dense[index] * i32::from(weights[FT_SIZE + index]);
            }
            *output = round_divide_away(sum, WEIGHT_SCALE).clamp(0, ACTIVATION_SCALE);
        }
        let mut raw = self.output_bias;
        for index in 0..HIDDEN_SIZE {
            raw += hidden[index] * i32::from(self.output_weights[index]);
        }
        raw
    }

    #[inline]
    pub fn output_centisteps(&self, raw: i32) -> f32 {
        (f64::from(raw) * f64::from(self.centisteps_per_logit) / f64::from(OUTPUT_SCALE)) as f32
    }

    /// Convert the exactly-parity-checked raw integer to the search score and
    /// keep learned values outside the mate/proven-score band.
    #[inline]
    pub fn evaluate(&self, state: &State, accumulator: &Accumulator) -> i32 {
        let raw = self
            .try_forward_raw(state, accumulator)
            .expect("search reached a state outside the validated NNUE feature domain");
        round_f32_away(self.output_centisteps(raw)).clamp(-MAX_ORDINARY_SCORE, MAX_ORDINARY_SCORE)
    }

    pub fn quantized_input(&self, state: &State) -> Result<Vec<i32>, String> {
        let mut input = vec![0i32; SPARSE_INPUTS + DENSE_INPUTS];
        input[P0_PAWN + state.p0 as usize] = 1;
        input[P1_PAWN + state.p1 as usize] = 1;
        let mut walls = state.h;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            input[H_WALLS + slot] = 1;
        }
        walls = state.v;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            input[V_WALLS + slot] = 1;
        }
        input[STM] = i32::from(state.turn);
        input[SPARSE_INPUTS..].copy_from_slice(&dense_inputs(state)?);
        Ok(input)
    }

    fn overflow_report(&self) -> Result<OverflowReport, String> {
        let mut ft_max = 0i64;
        for row in 0..FT_SIZE {
            let weights = &self.ft_weights[row * SPARSE_INPUTS..(row + 1) * SPARSE_INPUTS];
            let row_max = weights
                .iter()
                .map(|value| i64::from(*value).abs())
                .max()
                .unwrap_or(0);
            let bound = i64::from(self.ft_bias[row]).abs() + MAX_ACTIVE_SPARSE * row_max;
            ft_max = ft_max.max(bound);
        }
        let mut hidden_max = 0i64;
        for row in 0..HIDDEN_SIZE {
            let weights = &self.hidden_weights
                [row * (FT_SIZE + DENSE_INPUTS)..(row + 1) * (FT_SIZE + DENSE_INPUTS)];
            let l1: i64 = weights.iter().map(|value| i64::from(*value).abs()).sum();
            hidden_max = hidden_max.max(
                i64::from(self.hidden_bias[row]).abs() + i64::from(ACTIVATION_SCALE) * l1,
            );
        }
        let output_l1: i64 = self
            .output_weights
            .iter()
            .map(|value| i64::from(*value).abs())
            .sum();
        let output_max = i64::from(self.output_bias).abs()
            + i64::from(ACTIVATION_SCALE) * output_l1;
        if ft_max > i64::from(i16::MAX)
            || hidden_max > i64::from(i32::MAX)
            || output_max > i64::from(i32::MAX)
        {
            return Err(format!(
                "NNUE static overflow proof failed: ft={ft_max}, hidden={hidden_max}, output={output_max}"
            ));
        }
        Ok(OverflowReport {
            ft: ft_max,
            hidden: hidden_max,
            output: output_max,
        })
    }

    pub fn check_expectations(&self, path: impl AsRef<Path>) -> Result<ParityReport, String> {
        let path = path.as_ref();
        let document = parse_json_file(path)?;
        expect_string(member(&document, "schema")?, "schema")?.eq(EXPECTATION_SCHEMA)
            .then_some(())
            .ok_or_else(|| format!("{}: unsupported parity schema", path.display()))?;
        if expect_string(member(&document, "blob_sha256")?, "blob_sha256")? != self.digest {
            return Err(format!("{}: parity blob SHA-256 mismatch", path.display()));
        }
        if expect_string(
            member(&document, "manifest_sha256")?,
            "manifest_sha256",
        )? != self.manifest_digest
        {
            return Err(format!("{}: parity manifest SHA-256 mismatch", path.display()));
        }
        let fixture_checkpoint = optional_string_member(&document, "checkpoint", "checkpoint")?;
        let fixture_checkpoint_digest =
            optional_string_member(&document, "checkpoint_sha256", "checkpoint_sha256")?;
        match (
            fixture_checkpoint,
            fixture_checkpoint_digest,
            self.checkpoint_digest.as_deref(),
        ) {
            (None, None, None) => {}
            (Some(checkpoint), Some(expected_digest), Some(manifest_digest)) => {
                validate_sha256(expected_digest, "checkpoint_sha256")?;
                if manifest_digest != expected_digest {
                    return Err(format!(
                        "{}: parity checkpoint digest does not match manifest",
                        path.display()
                    ));
                }
                let checkpoint_path = PathBuf::from(checkpoint);
                let checkpoint_raw = fs::read(&checkpoint_path).map_err(|error| {
                    format!(
                        "{}: cannot read bound checkpoint {}: {error}",
                        path.display(),
                        checkpoint_path.display()
                    )
                })?;
                if sha256::hex_digest(&checkpoint_raw) != expected_digest {
                    return Err(format!("{}: bound checkpoint SHA-256 mismatch", path.display()));
                }
            }
            _ => {
                return Err(format!(
                    "{}: checkpoint binding must be present on both fixture and manifest, or absent from both",
                    path.display()
                ));
            }
        }
        if expect_string(
            member(&document, "feature_convention")?,
            "feature_convention",
        )? != FEATURE_CONVENTION
        {
            return Err(format!("{}: parity feature convention mismatch", path.display()));
        }
        expect_integer_array(member(&document, "dims")?, &DIMS.map(i64::from), "dims")?;
        let scales = expect_array(member(&document, "scales")?, "scales")?;
        if scales.len() != 4
            || expect_number(&scales[0], "scales[0]")? != 64.0
            || expect_number(&scales[1], "scales[1]")? != 64.0
            || expect_number(&scales[2], "scales[2]")? != 4096.0
            || expect_number(&scales[3], "scales[3]")?
                != f64::from(self.centisteps_per_logit)
        {
            return Err(format!("{}: parity scale table mismatch", path.display()));
        }

        let records = expect_array(member(&document, "positions")?, "positions")?;
        let declared_count = expect_usize(member(&document, "count")?, "count")?;
        if declared_count != records.len() {
            return Err(format!(
                "{}: declared parity count {declared_count} != {} records",
                path.display(),
                records.len()
            ));
        }
        if records.len() < 100 {
            return Err(format!(
                "{}: parity fixture has {} positions; at least 100 are required",
                path.display(),
                records.len()
            ));
        }
        let mut max_abs_centistep_deviation = 0.0f64;
        for (index, record) in records.iter().enumerate() {
            let label = format!("positions[{index}]");
            let state_text = expect_string(member(record, "state")?, &format!("{label}.state"))?;
            let state = parse_state(state_text)
                .ok_or_else(|| format!("{}: {label} has invalid state", path.display()))?;
            if state.to_canonical_string() != state_text {
                return Err(format!("{}: {label} state is not canonical", path.display()));
            }
            match (
                optional_string_member(record, "root_id", "root_id")?,
                optional_string_member(record, "fnv1a64_root_id", "fnv1a64_root_id")?,
            ) {
                (None, None) => {}
                (Some(root_id), Some(expected_fnv)) => {
                    validate_sha256(root_id, "root_id")?;
                    if sha256::hex_digest(state_text.as_bytes()) != root_id {
                        return Err(format!(
                            "{}: {label} root_id does not bind state",
                            path.display()
                        ));
                    }
                    let actual_fnv = format!("{:016x}", fnv1a64(root_id));
                    if expected_fnv != actual_fnv {
                        return Err(format!(
                            "{}: {label} fnv1a64_root_id mismatch",
                            path.display()
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "{}: {label} root_id and fnv1a64_root_id must be both present or both absent",
                        path.display()
                    ));
                }
            }
            let expected_input = expect_array(member(record, "input_q")?, "input_q")?;
            let actual_input = self.quantized_input(&state)?;
            if expected_input.len() != actual_input.len() {
                return Err(format!("{}: {label} input length mismatch", path.display()));
            }
            for (feature, (expected, actual)) in
                expected_input.iter().zip(actual_input.iter()).enumerate()
            {
                if expect_i64(expected, "input_q element")? != i64::from(*actual) {
                    return Err(format!(
                        "{}: {label} input_q mismatch at feature {feature}",
                        path.display()
                    ));
                }
            }

            let accumulator = self.try_accumulator(&state)?;
            if let Some(expected_accumulator) = optional_member(record, "ft_accumulator_raw_i32")? {
                let expected_accumulator = expect_array(
                    expected_accumulator,
                    "ft_accumulator_raw_i32",
                )?;
                if expected_accumulator.len() != FT_SIZE {
                    return Err(format!(
                        "{}: {label} ft_accumulator_raw_i32 length mismatch",
                        path.display()
                    ));
                }
                for (lane, expected) in expected_accumulator.iter().enumerate() {
                    if expect_i64(expected, "ft_accumulator_raw_i32 element")?
                        != i64::from(accumulator.values[lane])
                    {
                        return Err(format!(
                            "{}: {label} ft_accumulator_raw_i32 mismatch at lane {lane}",
                            path.display()
                        ));
                    }
                }
            }
            if let Some(expected_hidden) = optional_member(record, "hidden_accumulator_raw_i32")? {
                let expected_hidden =
                    expect_array(expected_hidden, "hidden_accumulator_raw_i32")?;
                if expected_hidden.len() != HIDDEN_SIZE {
                    return Err(format!(
                        "{}: {label} hidden_accumulator_raw_i32 length mismatch",
                        path.display()
                    ));
                }
                let actual_hidden = self.try_hidden_accumulators_raw(&state, &accumulator)?;
                for (lane, expected) in expected_hidden.iter().enumerate() {
                    if expect_i64(expected, "hidden_accumulator_raw_i32 element")?
                        != i64::from(actual_hidden[lane])
                    {
                        return Err(format!(
                            "{}: {label} hidden_accumulator_raw_i32 mismatch at lane {lane}",
                            path.display()
                        ));
                    }
                }
            }
            let raw = self.try_forward_raw(&state, &accumulator)?;
            let expected_raw = expect_i64(member(record, "output_raw_q")?, "output_raw_q")?;
            if i64::from(raw) != expected_raw {
                return Err(format!(
                    "{}: {label} output_raw_q {raw} != expected {expected_raw}",
                    path.display()
                ));
            }
            match (
                optional_member(record, "output_centisteps")?,
                optional_member(record, "output_centisteps_rounded")?,
            ) {
                (None, None) => {}
                (Some(expected_cp), Some(expected_rounded)) => {
                    let cp = f64::from(self.output_centisteps(raw));
                    let expected_cp = expect_number(expected_cp, "output_centisteps")?;
                    max_abs_centistep_deviation =
                        max_abs_centistep_deviation.max((cp - expected_cp).abs());
                    let rounded = round_f32_away(cp as f32);
                    let expected_rounded =
                        expect_i64(expected_rounded, "output_centisteps_rounded")?;
                    if i64::from(rounded) != expected_rounded {
                        return Err(format!(
                            "{}: {label} rounded centistep mismatch",
                            path.display()
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "{}: {label} centistep fields must be both present or both absent",
                        path.display()
                    ));
                }
            }
        }
        if max_abs_centistep_deviation >= 1e-4 {
            return Err(format!(
                "{}: max centistep deviation {max_abs_centistep_deviation} is not < 1e-4",
                path.display()
            ));
        }
        Ok(ParityReport {
            count: records.len(),
            input_mismatches: 0,
            raw_mismatches: 0,
            rounded_mismatches: 0,
            max_abs_centistep_deviation,
        })
    }

    /// Write the ABI-SEAL-0 integer-only fixture from the first 100 errmap-v2
    /// rows in the sealed FNV order. It deliberately serializes no float
    /// values: the persistent FT lanes, pre-round hidden sums, input vector,
    /// and final output are all exact signed integers.
    pub fn write_seal_fixtures(
        &self,
        states_path: impl AsRef<Path>,
        output_path: impl AsRef<Path>,
    ) -> Result<usize, String> {
        let records = load_seal_state_records(states_path.as_ref())?;
        let fixtures: Vec<&SealStateRecord> = records
            .iter()
            .filter(|record| record.source == SealSource::V2)
            .take(SEAL_FIXTURES)
            .collect();
        if fixtures.len() != SEAL_FIXTURES {
            return Err(format!(
                "NNUE seal fixture requires {SEAL_FIXTURES} v2 states, found {}",
                fixtures.len()
            ));
        }

        let output_path = output_path.as_ref();
        if output_path.exists() {
            return Err(format!(
                "NNUE seal fixture refuses to overwrite {}",
                output_path.display()
            ));
        }
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "NNUE seal fixture cannot create {}: {error}",
                    parent.display()
                )
            })?;
        }

        let mut document = String::with_capacity(1_300_000);
        document.push_str("{\n");
        document.push_str("  \"artifact_kind\": \"result-blind-random-nnue-v2-seal\",\n");
        write!(document, "  \"blob_sha256\": \"{}\",\n", self.digest)
            .expect("writing to String");
        write!(document, "  \"count\": {SEAL_FIXTURES},\n").expect("writing to String");
        document.push_str("  \"dims\": [291, 6, 256, 32, 1],\n");
        write!(document, "  \"feature_convention\": \"{FEATURE_CONVENTION}\",\n")
            .expect("writing to String");
        document.push_str("  \"fixture_selection\": {\n");
        write!(
            document,
            "    \"errmap_v2_roots_sha256\": \"{SEAL_V2_ROOTS_SHA256}\",\n"
        )
        .expect("writing to String");
        document.push_str("    \"ordering\": \"fnv1a64(root_id),root_id\",\n");
        document.push_str("    \"source\": \"errmap_v2/roots.jsonl\",\n");
        write!(document, "    \"take\": {SEAL_FIXTURES}\n").expect("writing to String");
        document.push_str("  },\n");
        write!(
            document,
            "  \"manifest_sha256\": \"{}\",\n",
            self.manifest_digest
        )
        .expect("writing to String");
        document.push_str("  \"positions\": [\n");
        for (index, record) in fixtures.iter().enumerate() {
            let accumulator = self.try_accumulator(&record.state)?;
            let hidden = self.try_hidden_accumulators_raw(&record.state, &accumulator)?;
            let input = self.quantized_input(&record.state)?;
            let raw = self.try_forward_raw(&record.state, &accumulator)?;
            document.push_str("    {\n");
            document.push_str("      \"fnv1a64_root_id\": ");
            push_json_string(&mut document, &record.fnv1a64);
            document.push_str(",\n      \"ft_accumulator_raw_i32\": ");
            push_i16_as_i32_json_array(&mut document, &accumulator.values);
            document.push_str(",\n      \"hidden_accumulator_raw_i32\": ");
            push_i32_json_array(&mut document, &hidden);
            document.push_str(",\n      \"input_q\": ");
            push_i32_json_array(&mut document, &input);
            write!(document, ",\n      \"output_raw_q\": {raw},\n")
                .expect("writing to String");
            document.push_str("      \"root_id\": ");
            push_json_string(&mut document, &record.root_id);
            document.push_str(",\n      \"state\": ");
            push_json_string(&mut document, &record.state_text);
            document.push_str("\n    }");
            if index + 1 != fixtures.len() {
                document.push(',');
            }
            document.push('\n');
        }
        document.push_str("  ],\n");
        document.push_str("  \"provenance\": {\n");
        document.push_str("    \"result_blind\": true,\n");
        document.push_str("    \"weights\": \"random\"\n");
        document.push_str("  },\n");
        document.push_str("  \"scales\": [64.0, 64.0, 4096.0, 300.0],\n");
        write!(document, "  \"schema\": \"{EXPECTATION_SCHEMA}\"\n")
            .expect("writing to String");
        document.push_str("}\n");
        fs::write(output_path, document).map_err(|error| {
            format!(
                "NNUE seal fixture cannot write {}: {error}",
                output_path.display()
            )
        })?;
        Ok(fixtures.len())
    }

    fn check_seal_record_incremental(&self, record: &SealStateRecord) -> Result<usize, String> {
        let parent_full = self.try_accumulator(&record.state)?;
        let parent_raw = self.try_forward_raw(&record.state, &parent_full)?;
        let mut legal = MoveList::new();
        legal_actions(&record.state, &mut legal);
        for move_index in 0..legal.len() {
            let action = legal.get(move_index);
            let child = record.state.apply(action);
            let child_full = self.try_accumulator(&child)?;
            let child_full_raw = self.try_forward_raw(&child, &child_full)?;
            let mut incremental = parent_full.clone();
            incremental.try_make(self, &record.state, action).map_err(|error| {
                format!(
                    "NNUE seal parity make failed source={} root_id={} move_index={move_index} action={action:?}: {error}",
                    record.source.label(),
                    record.root_id,
                )
            })?;
            if incremental != child_full {
                return Err(format!(
                    "NNUE seal parity accumulator mismatch phase=make source={} root_id={} move_index={move_index} action={action:?}",
                    record.source.label(),
                    record.root_id,
                ));
            }
            let incremental_raw = self.try_forward_raw(&child, &incremental)?;
            if incremental_raw != child_full_raw {
                return Err(format!(
                    "NNUE seal parity output mismatch phase=make source={} root_id={} move_index={move_index} action={action:?} incremental={incremental_raw} full={child_full_raw}",
                    record.source.label(),
                    record.root_id,
                ));
            }
            incremental.try_unmake(self, &record.state, action).map_err(|error| {
                format!(
                    "NNUE seal parity unmake failed source={} root_id={} move_index={move_index} action={action:?}: {error}",
                    record.source.label(),
                    record.root_id,
                )
            })?;
            if incremental != parent_full {
                return Err(format!(
                    "NNUE seal parity accumulator mismatch phase=unmake source={} root_id={} move_index={move_index} action={action:?}",
                    record.source.label(),
                    record.root_id,
                ));
            }
            let restored_raw = self.try_forward_raw(&record.state, &incremental)?;
            if restored_raw != parent_raw {
                return Err(format!(
                    "NNUE seal parity output mismatch phase=unmake source={} root_id={} move_index={move_index} action={action:?} incremental={restored_raw} full={parent_raw}",
                    record.source.label(),
                    record.root_id,
                ));
            }
        }
        Ok(legal.len())
    }

    /// For every sealed root and every legal child, compare a full accumulator
    /// refresh with incremental make, then require exact restoration after
    /// unmake. The 100 fixture roots are deliberately replayed a second time:
    /// this makes the reported 8,100 certification records explicit while
    /// still covering every one of the 8,000 corpus roots. Any discrepancy
    /// fails immediately rather than producing a partially-passing summary.
    pub fn check_seal_incremental_parity(
        &self,
        states_path: impl AsRef<Path>,
    ) -> Result<SealParityReport, String> {
        let records = load_seal_state_records(states_path.as_ref())?;
        let mut v2_count = 0usize;
        let mut v3_count = 0usize;
        let mut transitions = 0usize;
        for record in &records {
            match record.source {
                SealSource::V2 => v2_count += 1,
                SealSource::V3 => v3_count += 1,
            }
            transitions += self.check_seal_record_incremental(record)?;
        }
        let fixture_records: Vec<&SealStateRecord> = records
            .iter()
            .filter(|record| record.source == SealSource::V2)
            .take(SEAL_FIXTURES)
            .collect();
        if fixture_records.len() != SEAL_FIXTURES {
            return Err(format!(
                "NNUE seal parity expected {SEAL_FIXTURES} v2 fixture rechecks, found {}",
                fixture_records.len()
            ));
        }
        for record in fixture_records {
            transitions += self.check_seal_record_incremental(record)?;
        }
        if v2_count != SEAL_V2_ROOTS || v3_count != SEAL_V3_ROOTS {
            return Err(format!(
                "NNUE seal parity expected v2={SEAL_V2_ROOTS} v3={SEAL_V3_ROOTS}, found v2={v2_count} v3={v3_count}"
            ));
        }
        Ok(SealParityReport {
            count: records.len() + SEAL_FIXTURES,
            root_states: records.len(),
            fixture_rechecks: SEAL_FIXTURES,
            v2_count,
            v3_count,
            transitions,
            make_checks: transitions,
            unmake_checks: transitions,
        })
    }

    /// Release-mode raw reference-kernel benchmark. The complete rows include
    /// the topology-dependent dense refresh; micro rows expose its cost split.
    pub fn benchmark_reference(&self, iterations: u64) -> Result<BenchmarkReport, String> {
        if iterations == 0 {
            return Err("NNUE benchmark iterations must be positive".to_owned());
        }
        let parent = parse_state(
            "p0=g8;p1=d8;w0=0;w1=1;h=g1,a2,d2,f2,h2,f4,a5,c7,h8;v=f1,b2,g3,h3,c4,b5,a6,e6,f6,e8;t=1",
        )
        .expect("frozen one-wall benchmark state");
        let mut legal = MoveList::new();
        legal_actions(&parent, &mut legal);
        let action = (0..legal.len())
            .map(|index| legal.get(index))
            .find(|action| action.kind == ActionKind::Pawn)
            .expect("benchmark state has a pawn move");
        let child = parent.apply(action);
        let mut accumulator = self.try_accumulator(&parent)?;
        let child_accumulator = self.try_accumulator(&child)?;
        let child_dense = dense_inputs(&child)?;
        let warmups = 1_000u64.min(iterations.max(1));
        let mut checksum = 0i64;
        for _ in 0..warmups {
            checksum = checksum.wrapping_add(i64::from(black_box(
                self.try_forward_raw(black_box(&parent), black_box(&accumulator))?,
            )));
        }

        let started = Instant::now();
        for _ in 0..iterations {
            checksum = checksum.wrapping_add(i64::from(black_box(self.forward_raw_with_dense(
                black_box(child.turn),
                black_box(&child_accumulator),
                black_box(child_dense),
            ))));
        }
        let forward_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        for _ in 0..iterations {
            let dense = black_box(dense_inputs(black_box(&child))?);
            checksum = checksum.wrapping_add(i64::from(dense[2]));
        }
        let dense_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        for _ in 0..iterations {
            accumulator.make(self, &parent, action);
            black_box(&accumulator);
            accumulator.unmake(self, &parent, action);
        }
        let sparse_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        for _ in 0..iterations {
            accumulator.make(self, &parent, action);
            checksum = checksum.wrapping_add(i64::from(black_box(
                self.try_forward_raw(black_box(&child), black_box(&accumulator))?,
            )));
            accumulator.unmake(self, &parent, action);
        }
        let incremental_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        for _ in 0..iterations {
            let rebuilt = self.try_accumulator(black_box(&child))?;
            checksum = checksum.wrapping_add(i64::from(black_box(
                self.try_forward_raw(black_box(&child), black_box(&rebuilt))?,
            )));
        }
        let full_seconds = started.elapsed().as_secs_f64();
        let count = iterations as f64;

        Ok(BenchmarkReport {
            iterations,
            position: parent.to_canonical_string(),
            active_board_features: 2 + parent.h.count_ones() + parent.v.count_ones(),
            forward_only_evals_per_second: count / forward_seconds,
            dense_refreshes_per_second: count / dense_seconds,
            sparse_updates_per_second: (2.0 * count) / sparse_seconds,
            incremental_evals_per_second: count / incremental_seconds,
            full_refresh_evals_per_second: count / full_seconds,
            forward_only_ns: forward_seconds * 1e9 / count,
            dense_refresh_ns: dense_seconds * 1e9 / count,
            sparse_update_ns: sparse_seconds * 1e9 / (2.0 * count),
            incremental_total_ns: incremental_seconds * 1e9 / count,
            full_refresh_total_ns: full_seconds * 1e9 / count,
            checksum,
        })
    }
}

impl Accumulator {
    fn try_from_state(network: &Network, state: &State) -> Result<Self, String> {
        let active_board = 2usize + state.h.count_ones() as usize + state.v.count_ones() as usize;
        if active_board + usize::from(state.turn == 1) > MAX_ACTIVE_SPARSE as usize {
            return Err(format!(
                "NNUE state has {} active sparse inputs, maximum is {MAX_ACTIVE_SPARSE}",
                active_board + usize::from(state.turn == 1)
            ));
        }
        let mut values = [0i16; FT_SIZE];
        for (target, bias) in values.iter_mut().zip(network.ft_bias.iter()) {
            *target = i16::try_from(*bias)
                .map_err(|_| "NNUE FT bias does not fit validated int16 accumulator".to_owned())?;
        }
        let mut result = Self { values };
        result.add_feature(network, P0_PAWN + state.p0 as usize, 1)?;
        result.add_feature(network, P1_PAWN + state.p1 as usize, 1)?;
        let mut walls = state.h;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            result.add_feature(network, H_WALLS + slot, 1)?;
        }
        walls = state.v;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            result.add_feature(network, V_WALLS + slot, 1)?;
        }
        Ok(result)
    }

    #[inline]
    fn add_feature(&mut self, network: &Network, feature: usize, sign: i16) -> Result<(), String> {
        debug_assert!(feature < SPARSE_INPUTS);
        for index in 0..FT_SIZE {
            let delta = sign * i16::from(network.ft_weights[index * SPARSE_INPUTS + feature]);
            if self.values[index].checked_add(delta).is_none() {
                return Err("NNUE FT accumulator overflowed int16".to_owned());
            }
        }
        for index in 0..FT_SIZE {
            let delta = sign * i16::from(network.ft_weights[index * SPARSE_INPUTS + feature]);
            self.values[index] += delta;
        }
        Ok(())
    }

    /// Apply the sparse board delta. A pawn changes exactly two board columns;
    /// STM and all six dense inputs are handled at evaluation time.
    pub fn try_make(
        &mut self,
        network: &Network,
        parent: &State,
        action: Action,
    ) -> Result<(), String> {
        match action.kind {
            ActionKind::Pawn => {
                let base = if parent.turn == 0 { P0_PAWN } else { P1_PAWN };
                let old = if parent.turn == 0 { parent.p0 } else { parent.p1 };
                self.add_feature(network, base + old as usize, -1)?;
                if let Err(error) = self.add_feature(network, base + action.pos as usize, 1) {
                    let _ = self.add_feature(network, base + old as usize, 1);
                    return Err(error);
                }
            }
            ActionKind::Horizontal => {
                self.add_feature(network, H_WALLS + action.pos as usize, 1)?;
            }
            ActionKind::Vertical => {
                self.add_feature(network, V_WALLS + action.pos as usize, 1)?;
            }
        }
        Ok(())
    }

    #[inline]
    pub fn make(&mut self, network: &Network, parent: &State, action: Action) {
        self.try_make(network, parent, action)
            .expect("legal NNUE make must preserve the validated int16 bound");
    }

    pub fn try_unmake(
        &mut self,
        network: &Network,
        parent: &State,
        action: Action,
    ) -> Result<(), String> {
        match action.kind {
            ActionKind::Pawn => {
                let base = if parent.turn == 0 { P0_PAWN } else { P1_PAWN };
                let old = if parent.turn == 0 { parent.p0 } else { parent.p1 };
                self.add_feature(network, base + action.pos as usize, -1)?;
                if let Err(error) = self.add_feature(network, base + old as usize, 1) {
                    let _ = self.add_feature(network, base + action.pos as usize, 1);
                    return Err(error);
                }
            }
            ActionKind::Horizontal => {
                self.add_feature(network, H_WALLS + action.pos as usize, -1)?;
            }
            ActionKind::Vertical => {
                self.add_feature(network, V_WALLS + action.pos as usize, -1)?;
            }
        }
        Ok(())
    }

    #[inline]
    pub fn unmake(&mut self, network: &Network, parent: &State, action: Action) {
        self.try_unmake(network, parent, action)
            .expect("legal NNUE unmake must preserve the validated int16 bound");
    }
}

fn load_seal_state_records(path: &Path) -> Result<Vec<SealStateRecord>, String> {
    let bytes = fs::read(path)
        .map_err(|error| format!("NNUE seal states cannot read {}: {error}", path.display()))?;
    let text = String::from_utf8(bytes)
        .map_err(|error| format!("NNUE seal states {} are not UTF-8: {error}", path.display()))?;
    let expected_headers = [
        format!("# {SEAL_STATE_SCHEMA}"),
        format!("# errmap_v2_roots_sha256={SEAL_V2_ROOTS_SHA256}"),
        format!("# errmap_v3_roots_sha256={SEAL_V3_ROOTS_SHA256}"),
        "# ordering=source,fnv1a64(root_id),root_id".to_owned(),
        "# columns=source\troot_id\tfnv1a64_root_id\tstate".to_owned(),
    ];
    let mut lines = text.lines().enumerate();
    for expected in expected_headers {
        let (line_number, actual) = lines.next().ok_or_else(|| {
            format!(
                "NNUE seal states {} missing required header {expected:?}",
                path.display()
            )
        })?;
        if actual != expected {
            return Err(format!(
                "NNUE seal states {} line {} header mismatch: expected {expected:?}, got {actual:?}",
                path.display(),
                line_number + 1
            ));
        }
    }

    let mut records = Vec::with_capacity(SEAL_V2_ROOTS + SEAL_V3_ROOTS);
    let mut root_ids = HashSet::with_capacity(SEAL_V2_ROOTS + SEAL_V3_ROOTS);
    let mut previous: Option<(SealSource, String, String)> = None;
    let mut v2_count = 0usize;
    let mut v3_count = 0usize;
    for (line_number, line) in lines {
        if line.is_empty() {
            return Err(format!(
                "NNUE seal states {} line {} is unexpectedly blank",
                path.display(),
                line_number + 1
            ));
        }
        let mut fields = line.splitn(4, '\t');
        let source_text = fields.next().unwrap_or_default();
        let root_id = fields.next().ok_or_else(|| {
            format!(
                "NNUE seal states {} line {} missing root_id",
                path.display(),
                line_number + 1
            )
        })?;
        let fnv_text = fields.next().ok_or_else(|| {
            format!(
                "NNUE seal states {} line {} missing fnv1a64_root_id",
                path.display(),
                line_number + 1
            )
        })?;
        let state_text = fields.next().ok_or_else(|| {
            format!(
                "NNUE seal states {} line {} missing state",
                path.display(),
                line_number + 1
            )
        })?;
        if state_text.contains('\t') {
            return Err(format!(
                "NNUE seal states {} line {} has a tab in canonical state",
                path.display(),
                line_number + 1
            ));
        }
        let source = SealSource::parse(source_text).ok_or_else(|| {
            format!(
                "NNUE seal states {} line {} has unsupported source {source_text:?}",
                path.display(),
                line_number + 1
            )
        })?;
        validate_sha256(root_id, "seal root_id").map_err(|error| {
            format!(
                "NNUE seal states {} line {} {error}",
                path.display(),
                line_number + 1
            )
        })?;
        if sha256::hex_digest(state_text.as_bytes()) != root_id {
            return Err(format!(
                "NNUE seal states {} line {} root_id does not bind canonical state",
                path.display(),
                line_number + 1
            ));
        }
        let expected_fnv = format!("{:016x}", fnv1a64(root_id));
        if fnv_text != expected_fnv {
            return Err(format!(
                "NNUE seal states {} line {} fnv1a64_root_id mismatch: expected {expected_fnv}, got {fnv_text}",
                path.display(),
                line_number + 1
            ));
        }
        let state = parse_state(state_text).ok_or_else(|| {
            format!(
                "NNUE seal states {} line {} has invalid state",
                path.display(),
                line_number + 1
            )
        })?;
        if state.to_canonical_string() != state_text {
            return Err(format!(
                "NNUE seal states {} line {} state is not canonical",
                path.display(),
                line_number + 1
            ));
        }
        if winner(&state) >= 0 {
            return Err(format!(
                "NNUE seal states {} line {} is terminal",
                path.display(),
                line_number + 1
            ));
        }
        let order_key = (source, fnv_text.to_owned(), root_id.to_owned());
        if let Some(previous) = &previous {
            if order_key <= *previous {
                return Err(format!(
                    "NNUE seal states {} line {} violates source/FNV/root_id ordering",
                    path.display(),
                    line_number + 1
                ));
            }
        }
        previous = Some(order_key);
        if !root_ids.insert(root_id.to_owned()) {
            return Err(format!(
                "NNUE seal states {} line {} duplicates root_id {root_id}",
                path.display(),
                line_number + 1
            ));
        }
        match source {
            SealSource::V2 => v2_count += 1,
            SealSource::V3 => v3_count += 1,
        }
        records.push(SealStateRecord {
            source,
            root_id: root_id.to_owned(),
            fnv1a64: fnv_text.to_owned(),
            state_text: state_text.to_owned(),
            state,
        });
    }
    if v2_count != SEAL_V2_ROOTS || v3_count != SEAL_V3_ROOTS {
        return Err(format!(
            "NNUE seal states {} expected v2={SEAL_V2_ROOTS} v3={SEAL_V3_ROOTS}, found v2={v2_count} v3={v3_count}",
            path.display()
        ));
    }
    Ok(records)
}

fn push_i32_json_array(output: &mut String, values: &[i32]) {
    output.push('[');
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            output.push_str(", ");
        }
        write!(output, "{value}").expect("writing to String");
    }
    output.push(']');
}

fn push_i16_as_i32_json_array(output: &mut String, values: &[i16]) {
    output.push('[');
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            output.push_str(", ");
        }
        write!(output, "{value}").expect("writing to String");
    }
    output.push(']');
}

fn push_json_string(output: &mut String, value: &str) {
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            character if character <= '\u{1f}' => {
                write!(output, "\\u{:04x}", character as u32).expect("writing to String");
            }
            character => output.push(character),
        }
    }
    output.push('"');
}

#[inline]
fn dense_inputs(state: &State) -> Result<[i32; DENSE_INPUTS], String> {
    let topology = Topology::from_walls(state.h, state.v);
    let p0_distances = distances_to_row(&topology, 8);
    let p1_distances = distances_to_row(&topology, 0);
    dense_inputs_with(state, &topology, &p0_distances, &p1_distances)
}

/// Body of [`dense_inputs`] against a caller-supplied topology and distance
/// fields (R2c shared extraction context). Fields must derive from exactly
/// `state.h`/`state.v`.
fn dense_inputs_with(
    state: &State,
    topology: &Topology,
    p0_distances: &crate::bfs::GoalDistances,
    p1_distances: &crate::bfs::GoalDistances,
) -> Result<[i32; DENSE_INPUTS], String> {
    let d0 = p0_distances.get(state.p0);
    let d1 = p1_distances.get(state.p1);
    if !(0..=80).contains(&d0) || !(0..=80).contains(&d1) {
        return Err(format!("NNUE state has unreachable/out-of-range BFS distances {d0},{d1}"));
    }
    let tight0 = shortest_route_edge_count(topology, p0_distances, state.p0);
    let tight1 = shortest_route_edge_count(topology, p1_distances, state.p1);
    if tight0 > 144 || tight1 > 144 {
        return Err(format!("NNUE state has out-of-range tight-edge counts {tight0},{tight1}"));
    }
    Ok([
        quantize_ratio(u32::from(state.w0), 10),
        quantize_ratio(u32::from(state.w1), 10),
        quantize_ratio(d0 as u32, 80),
        quantize_ratio(d1 as u32, 80),
        quantize_ratio(u32::from(tight0), 144),
        quantize_ratio(u32::from(tight1), 144),
    ])
}

#[inline]
fn quantize_ratio(value: u32, denominator: u32) -> i32 {
    (((value * ACTIVATION_SCALE as u32) + denominator / 2) / denominator)
        .min(ACTIVATION_SCALE as u32) as i32
}

#[inline]
fn round_divide_away(value: i32, divisor: i32) -> i32 {
    let magnitude = (i64::from(value).abs() + i64::from(divisor / 2)) / i64::from(divisor);
    if value < 0 {
        -(magnitude as i32)
    } else {
        magnitude as i32
    }
}

#[inline]
fn round_f32_away(value: f32) -> i32 {
    let magnitude = (f64::from(value).abs() + 0.5).floor() as i32;
    if value.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let raw = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| "truncated NNUE integer".to_owned())?;
    Ok(u32::from_le_bytes(raw.try_into().expect("four bytes")))
}

fn read_f32(bytes: &[u8], offset: usize) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32(bytes, offset)?))
}

fn read_i8_array(bytes: &[u8], offset: &mut usize, count: usize) -> Result<Box<[i8]>, String> {
    let source = bytes
        .get(*offset..*offset + count)
        .ok_or_else(|| "truncated NNUE weight array".to_owned())?;
    *offset += count;
    Ok(source.iter().map(|value| *value as i8).collect())
}

fn read_i32_array(bytes: &[u8], offset: &mut usize, count: usize) -> Result<Box<[i32]>, String> {
    let byte_count = count
        .checked_mul(4)
        .ok_or_else(|| "NNUE array size overflow".to_owned())?;
    let source = bytes
        .get(*offset..*offset + byte_count)
        .ok_or_else(|| "truncated NNUE bias array".to_owned())?;
    *offset += byte_count;
    Ok(source
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes(chunk.try_into().expect("four bytes")))
        .collect())
}

// -------------------------------------------------------------------------
// Strict, dependency-free JSON parsing for manifests and parity fixtures.
// -------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Json, String> {
        let mut parser = Self { bytes, cursor: 0 };
        parser.skip_whitespace();
        let value = parser.value(0)?;
        parser.skip_whitespace();
        if parser.cursor != bytes.len() {
            return Err(format!("trailing JSON bytes at offset {}", parser.cursor));
        }
        Ok(value)
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 128 {
            return Err("JSON nesting exceeds 128 levels".to_owned());
        }
        match self.peek() {
            Some(b'n') => self.literal(b"null", Json::Null),
            Some(b't') => self.literal(b"true", Json::Bool(true)),
            Some(b'f') => self.literal(b"false", Json::Bool(false)),
            Some(b'"') => self.string().map(Json::String),
            Some(b'[') => self.array(depth + 1),
            Some(b'{') => self.object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(byte) => Err(format!("invalid JSON byte 0x{byte:02x} at offset {}", self.cursor)),
            None => Err("unexpected end of JSON".to_owned()),
        }
    }

    fn literal(&mut self, expected: &[u8], value: Json) -> Result<Json, String> {
        if self.bytes.get(self.cursor..self.cursor + expected.len()) == Some(expected) {
            self.cursor += expected.len();
            Ok(value)
        } else {
            Err(format!("invalid JSON literal at offset {}", self.cursor))
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.consume(b'"')?;
        let mut result = String::new();
        let mut segment = self.cursor;
        loop {
            let byte = *self
                .bytes
                .get(self.cursor)
                .ok_or_else(|| "unterminated JSON string".to_owned())?;
            match byte {
                b'"' => {
                    result.push_str(std::str::from_utf8(&self.bytes[segment..self.cursor])
                        .map_err(|_| "JSON string is not UTF-8".to_owned())?);
                    self.cursor += 1;
                    return Ok(result);
                }
                b'\\' => {
                    result.push_str(std::str::from_utf8(&self.bytes[segment..self.cursor])
                        .map_err(|_| "JSON string is not UTF-8".to_owned())?);
                    self.cursor += 1;
                    let escape = *self
                        .bytes
                        .get(self.cursor)
                        .ok_or_else(|| "unterminated JSON escape".to_owned())?;
                    self.cursor += 1;
                    match escape {
                        b'"' => result.push('"'),
                        b'\\' => result.push('\\'),
                        b'/' => result.push('/'),
                        b'b' => result.push('\u{0008}'),
                        b'f' => result.push('\u{000c}'),
                        b'n' => result.push('\n'),
                        b'r' => result.push('\r'),
                        b't' => result.push('\t'),
                        b'u' => {
                            let first = self.hex_quad()?;
                            let scalar = if (0xd800..=0xdbff).contains(&first) {
                                if self.bytes.get(self.cursor..self.cursor + 2) != Some(b"\\u") {
                                    return Err("unpaired high surrogate in JSON string".to_owned());
                                }
                                self.cursor += 2;
                                let second = self.hex_quad()?;
                                if !(0xdc00..=0xdfff).contains(&second) {
                                    return Err("invalid low surrogate in JSON string".to_owned());
                                }
                                0x1_0000 + ((u32::from(first) - 0xd800) << 10)
                                    + (u32::from(second) - 0xdc00)
                            } else if (0xdc00..=0xdfff).contains(&first) {
                                return Err("unpaired low surrogate in JSON string".to_owned());
                            } else {
                                u32::from(first)
                            };
                            result.push(char::from_u32(scalar)
                                .ok_or_else(|| "invalid Unicode scalar in JSON string".to_owned())?);
                        }
                        _ => return Err("invalid JSON string escape".to_owned()),
                    }
                    segment = self.cursor;
                }
                0x00..=0x1f => return Err("control byte in JSON string".to_owned()),
                _ => self.cursor += 1,
            }
        }
    }

    fn hex_quad(&mut self) -> Result<u16, String> {
        let digits = self
            .bytes
            .get(self.cursor..self.cursor + 4)
            .ok_or_else(|| "truncated JSON Unicode escape".to_owned())?;
        self.cursor += 4;
        let mut value = 0u16;
        for digit in digits {
            value = value
                .checked_mul(16)
                .expect("four hexadecimal digits fit u16");
            value += match digit {
                b'0'..=b'9' => u16::from(*digit - b'0'),
                b'a'..=b'f' => u16::from(*digit - b'a' + 10),
                b'A'..=b'F' => u16::from(*digit - b'A' + 10),
                _ => return Err("invalid JSON Unicode escape".to_owned()),
            };
        }
        Ok(value)
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.cursor;
        if self.peek() == Some(b'-') {
            self.cursor += 1;
        }
        match self.peek() {
            Some(b'0') => self.cursor += 1,
            Some(b'1'..=b'9') => {
                self.cursor += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.cursor += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at offset {start}")),
        }
        if self.peek() == Some(b'.') {
            self.cursor += 1;
            let fraction = self.cursor;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.cursor += 1;
            }
            if self.cursor == fraction {
                return Err(format!("invalid JSON fraction at offset {start}"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.cursor += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.cursor += 1;
            }
            let exponent = self.cursor;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.cursor += 1;
            }
            if self.cursor == exponent {
                return Err(format!("invalid JSON exponent at offset {start}"));
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.cursor])
            .map_err(|_| "JSON number is not ASCII".to_owned())?;
        let number = text
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number {text:?}"))?;
        if !number.is_finite() {
            return Err("JSON number is not finite".to_owned());
        }
        Ok(Json::Number(number))
    }

    fn array(&mut self, depth: usize) -> Result<Json, String> {
        self.consume(b'[')?;
        self.skip_whitespace();
        let mut values = Vec::new();
        if self.peek() == Some(b']') {
            self.cursor += 1;
            return Ok(Json::Array(values));
        }
        loop {
            values.push(self.value(depth)?);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.cursor += 1;
                    self.skip_whitespace();
                }
                Some(b']') => {
                    self.cursor += 1;
                    return Ok(Json::Array(values));
                }
                _ => return Err(format!("invalid JSON array at offset {}", self.cursor)),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, String> {
        self.consume(b'{')?;
        self.skip_whitespace();
        let mut values = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.cursor += 1;
            return Ok(Json::Object(values));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(format!("JSON object key expected at offset {}", self.cursor));
            }
            let key = self.string()?;
            self.skip_whitespace();
            self.consume(b':')?;
            self.skip_whitespace();
            let value = self.value(depth)?;
            if values.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate JSON object key {key:?}"));
            }
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.cursor += 1;
                    self.skip_whitespace();
                }
                Some(b'}') => {
                    self.cursor += 1;
                    return Ok(Json::Object(values));
                }
                _ => return Err(format!("invalid JSON object at offset {}", self.cursor)),
            }
        }
    }

    fn consume(&mut self, expected: u8) -> Result<(), String> {
        if self.peek() != Some(expected) {
            return Err(format!(
                "expected JSON byte {:?} at offset {}",
                expected as char, self.cursor
            ));
        }
        self.cursor += 1;
        Ok(())
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.cursor += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.cursor).copied()
    }
}

fn parse_json_file(path: &Path) -> Result<Json, String> {
    let bytes = fs::read(path)
        .map_err(|error| format!("{}: cannot read required JSON: {error}", path.display()))?;
    JsonParser::parse(&bytes).map_err(|error| format!("{}: invalid JSON: {error}", path.display()))
}

fn member<'a>(value: &'a Json, key: &str) -> Result<&'a Json, String> {
    let Json::Object(object) = value else {
        return Err("expected JSON object".to_owned());
    };
    object
        .get(key)
        .ok_or_else(|| format!("required JSON member {key:?} missing"))
}

fn optional_member<'a>(value: &'a Json, key: &str) -> Result<Option<&'a Json>, String> {
    let Json::Object(object) = value else {
        return Err("expected JSON object".to_owned());
    };
    Ok(object.get(key))
}

fn optional_string_member<'a>(
    value: &'a Json,
    key: &str,
    label: &str,
) -> Result<Option<&'a str>, String> {
    match optional_member(value, key)? {
        None | Some(Json::Null) => Ok(None),
        Some(value) => expect_string(value, label).map(Some),
    }
}

fn expect_string<'a>(value: &'a Json, label: &str) -> Result<&'a str, String> {
    match value {
        Json::String(text) => Ok(text),
        _ => Err(format!("{label} must be a JSON string")),
    }
}

fn expect_array<'a>(value: &'a Json, label: &str) -> Result<&'a [Json], String> {
    match value {
        Json::Array(values) => Ok(values),
        _ => Err(format!("{label} must be a JSON array")),
    }
}

fn expect_number(value: &Json, label: &str) -> Result<f64, String> {
    match value {
        Json::Number(number) => Ok(*number),
        _ => Err(format!("{label} must be a JSON number")),
    }
}

fn expect_i64(value: &Json, label: &str) -> Result<i64, String> {
    let number = expect_number(value, label)?;
    if number.fract() != 0.0 || number < i64::MIN as f64 || number > i64::MAX as f64 {
        return Err(format!("{label} must be an in-range JSON integer"));
    }
    Ok(number as i64)
}

fn expect_usize(value: &Json, label: &str) -> Result<usize, String> {
    usize::try_from(expect_i64(value, label)?).map_err(|_| format!("{label} must be non-negative"))
}

fn expect_bool(value: &Json, label: &str) -> Result<bool, String> {
    match value {
        Json::Bool(value) => Ok(*value),
        _ => Err(format!("{label} must be a JSON boolean")),
    }
}

fn validate_sha256(value: &str, label: &str) -> Result<(), String> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(format!("{label} must be a lowercase SHA-256 hex digest"));
    }
    Ok(())
}

fn expect_integer_array(value: &Json, expected: &[i64], label: &str) -> Result<(), String> {
    let values = expect_array(value, label)?;
    if values.len() != expected.len()
        || values
            .iter()
            .zip(expected)
            .any(|(value, expected)| expect_i64(value, label) != Ok(*expected))
    {
        return Err(format!("{label} integer array mismatch"));
    }
    Ok(())
}

fn validate_manifest_header(manifest: &Json, digest: &str) -> Result<(), String> {
    if expect_string(member(manifest, "schema")?, "schema")? != MANIFEST_SCHEMA {
        return Err("unsupported NNUE manifest schema".to_owned());
    }
    if expect_i64(member(manifest, "blob_version")?, "blob_version")? != i64::from(VERSION) {
        return Err("NNUE manifest blob version mismatch".to_owned());
    }
    if expect_string(member(manifest, "blob_sha256")?, "blob_sha256")? != digest {
        return Err("NNUE blob SHA-256 does not match manifest".to_owned());
    }
    validate_sha256(digest, "blob_sha256")?;
    if expect_string(
        member(manifest, "feature_convention")?,
        "feature_convention",
    )? != FEATURE_CONVENTION
    {
        return Err("NNUE manifest feature convention mismatch".to_owned());
    }
    Ok(())
}

fn validate_manifest_body(manifest: &Json, dims: &[u32; 5], scales: &[f32; 4]) -> Result<(), String> {
    let architecture = member(manifest, "architecture")?;
    expect_integer_array(member(architecture, "dims")?, &dims.map(i64::from), "architecture.dims")?;
    if expect_string(
        member(architecture, "feature_transform")?,
        "architecture.feature_transform",
    )? != "sparse-binary only"
        || expect_string(member(architecture, "l2_input")?, "architecture.l2_input")?
            != "concat(clipped_ft, dense_scalars)"
        || expect_string(
            member(architecture, "hidden_activation")?,
            "architecture.hidden_activation",
        )? != "clipped_relu_[0,1]"
        || expect_string(member(architecture, "output")?, "architecture.output")?
            != "linear_centisteps (fixed-point logit * fitted cp scale)"
    {
        return Err("NNUE manifest architecture mismatch".to_owned());
    }
    let target = member(manifest, "target_layout")?;
    if expect_i64(member(target, "version")?, "target_layout.version")? != 3
        || expect_string(member(target, "frame")?, "target_layout.frame")?
            != "side-to-move"
        || expect_string(
            member(target, "stored_target")?,
            "target_layout.stored_target",
        )? != "win_probability"
        || expect_string(
            member(target, "search_score_units")?,
            "target_layout.search_score_units",
        )? != "centisteps"
        || expect_string(
            member(target, "search_score_transform")?,
            "target_layout.search_score_transform",
        )? != "sigmoid(score / logistic_scale)"
        || expect_i64(
            member(target, "mate_threshold")?,
            "target_layout.mate_threshold",
        )? != 29_000
    {
        return Err("NNUE manifest target semantics mismatch".to_owned());
    }
    if let Some(scale) = optional_member(target, "logistic_scale")? {
        if expect_number(scale, "target_layout.logistic_scale")? != f64::from(scales[3]) {
            return Err("NNUE target/output scale mismatch".to_owned());
        }
    }
    let quantization = member(manifest, "quantization")?;
    if expect_string(member(quantization, "weight_dtype")?, "weight_dtype")? != "int8"
        || expect_string(member(quantization, "bias_dtype")?, "bias_dtype")? != "int32"
        || expect_number(member(quantization, "weight_scale")?, "weight_scale")? != 64.0
        || expect_number(member(quantization, "activation_scale")?, "activation_scale")? != 64.0
        || expect_number(member(quantization, "output_scale")?, "output_scale")? != 4096.0
        || expect_number(
            member(quantization, "centisteps_per_logit")?,
            "centisteps_per_logit",
        )? != f64::from(scales[3])
        || expect_string(member(quantization, "rounding")?, "rounding")?
            != "nearest_half_away_from_zero"
    {
        return Err("NNUE manifest quantization mismatch".to_owned());
    }
    let weight_clip = expect_array(member(quantization, "weight_clip")?, "weight_clip")?;
    if weight_clip.len() != 2
        || expect_number(&weight_clip[0], "weight_clip[0]")? != -127.0 / 64.0
        || expect_number(&weight_clip[1], "weight_clip[1]")? != 127.0 / 64.0
    {
        return Err("NNUE manifest weight clip mismatch".to_owned());
    }
    let layout = member(manifest, "feature_layout")?;
    if expect_i64(member(layout, "version")?, "feature_layout.version")? != 2
        || expect_string(
            member(layout, "feature_convention")?,
            "feature_layout.feature_convention",
        )? != FEATURE_CONVENTION
        || expect_i64(member(layout, "input_dim")?, "feature_layout.input_dim")? != 297
        || expect_i64(
            member(layout, "sparse_input_dim")?,
            "feature_layout.sparse_input_dim",
        )? != 291
        || expect_i64(
            member(layout, "scalar_input_dim")?,
            "feature_layout.scalar_input_dim",
        )? != 6
        || expect_i64(member(layout, "stm")?, "feature_layout.stm")? != 290
        || expect_number(
            member(layout, "wall_count_normalizer")?,
            "wall_count_normalizer",
        )? != 10.0
        || expect_number(member(layout, "distance_normalizer")?, "distance_normalizer")? != 80.0
        || expect_number(
            member(layout, "tight_edge_normalizer")?,
            "tight_edge_normalizer",
        )? != 144.0
    {
        return Err("NNUE manifest feature layout mismatch".to_owned());
    }
    for (key, expected) in [
        ("p0_pawn", [0, 81]),
        ("p1_pawn", [81, 162]),
        ("horizontal_walls", [162, 226]),
        ("vertical_walls", [226, 290]),
        ("feature_transform_input", [0, 291]),
        ("l2_scalar_input", [291, 297]),
        ("wall_count", [291, 293]),
        ("bfs_distance", [293, 295]),
        ("tight_edges", [295, 297]),
    ] {
        expect_integer_array(
            member(layout, key)?,
            &expected.map(i64::from),
            &format!("feature_layout.{key}"),
        )?;
    }
    let scalar_order = expect_array(member(layout, "scalar_order")?, "scalar_order")?;
    let expected_order = [
        "p0_walls",
        "p1_walls",
        "p0_bfs_distance",
        "p1_bfs_distance",
        "p0_tight_edges",
        "p1_tight_edges",
    ];
    if scalar_order.len() != expected_order.len()
        || scalar_order
            .iter()
            .zip(expected_order)
            .any(|(value, expected)| expect_string(value, "scalar_order") != Ok(expected))
    {
        return Err("NNUE manifest scalar order mismatch".to_owned());
    }

    let nested_checkpoint = optional_member(manifest, "checkpoint")?;
    let flat_checkpoint = optional_member(manifest, "checkpoint_sha256")?;
    let nested_digest = if let Some(checkpoint) = nested_checkpoint {
        let path = expect_string(member(checkpoint, "path")?, "checkpoint.path")?;
        if path.is_empty() || expect_i64(member(checkpoint, "bytes")?, "checkpoint.bytes")? < 0 {
            return Err("NNUE manifest checkpoint metadata mismatch".to_owned());
        }
        let digest = expect_string(member(checkpoint, "sha256")?, "checkpoint.sha256")?;
        validate_sha256(digest, "checkpoint.sha256")?;
        Some(digest)
    } else {
        None
    };
    let flat_digest = if let Some(value) = flat_checkpoint {
        let digest = expect_string(value, "checkpoint_sha256")?;
        validate_sha256(digest, "checkpoint_sha256")?;
        Some(digest)
    } else {
        None
    };
    if nested_digest.is_some() && flat_digest.is_some() && nested_digest != flat_digest {
        return Err("NNUE manifest checkpoint digest fields disagree".to_owned());
    }
    Ok(())
}

fn validate_manifest_overflow(manifest: &Json, report: OverflowReport) -> Result<(), String> {
    let overflow = member(manifest, "overflow")?;
    if expect_string(member(overflow, "proof")?, "overflow.proof")?
        != "bias + max_active*max_abs_weight (FT); bias + qmax*L1(weight) (later)"
        || expect_i64(member(overflow, "max_active_sparse")?, "max_active_sparse")?
        != MAX_ACTIVE_SPARSE
        || !expect_bool(member(overflow, "safe")?, "overflow.safe")?
    {
        return Err("NNUE manifest overflow summary mismatch".to_owned());
    }
    for (name, width, bound, limit) in [
        ("ft_accumulator", "int16", report.ft, i64::from(i16::MAX)),
        (
            "hidden_accumulator",
            "int32",
            report.hidden,
            i64::from(i32::MAX),
        ),
        (
            "output_accumulator",
            "int32",
            report.output,
            i64::from(i32::MAX),
        ),
    ] {
        let row = member(overflow, name)?;
        if expect_string(member(row, "width")?, "overflow width")? != width
            || expect_i64(member(row, "bound")?, "overflow bound")? != bound
            || expect_i64(member(row, "limit")?, "overflow limit")? != limit
        {
            return Err(format!("NNUE manifest {name} proof mismatch"));
        }
    }
    Ok(())
}

fn manifest_checkpoint_digest(manifest: &Json) -> Result<Option<String>, String> {
    let nested = optional_member(manifest, "checkpoint")?;
    let flat = optional_member(manifest, "checkpoint_sha256")?;
    let nested_digest = nested
        .map(|checkpoint| {
            expect_string(member(checkpoint, "sha256")?, "checkpoint.sha256")
                .map(str::to_owned)
        })
        .transpose()?;
    let flat_digest = flat
        .map(|value| expect_string(value, "checkpoint_sha256").map(str::to_owned))
        .transpose()?;
    Ok(nested_digest.or(flat_digest))
}

// ===========================================================================
// QBRNNQ03 — the sealed v3i ABI (V7_INTERDICT_AMENDMENT.md, SEALED r10).
//
// Implemented ALONGSIDE QBRNNQ02, never replacing it (V7IA:120 "Preserve Q02
// outputs and default-off behavior exactly").  Identity per V7IA:112-114:
// magic QBRNNQ03, numeric version 3, dims [547,8,256,32,1], 48-byte header,
// exact payload length 149,716 bytes.  Sparse ranges per V7IA:51-53 (existing
// 291 unchanged and order-preserved; appended H0 [291,355), V0 [355,419),
// H1 [419,483), V1 [483,547)); dense order per V7IA:53-54 (existing six then
// A0, A1); clipping and integer grid per V7 section 9.1 (the [0,64] grid).
//
// ACCUMULATOR-WIDTH DECISION STATUS (V7IA:117-119): the amendment requires
// freezing EITHER a valid tight-bound i16 proof OR an i32 accumulator/kernel
// BEFORE training, and voids the inherited i16 proof (conservative 279 active
// inputs x 127 = 35,433 > 32,767).  That freeze is an OPEN sealed decision.
// This result-blind parity harness executes int32 FT lanes because int32 is
// unconditionally sound under the conservative bound; running it here does
// NOT constitute the sealed freeze and forecloses neither branch.
// ===========================================================================

const Q3_MAGIC: &[u8; 8] = b"QBRNNQ03";
const Q3_VERSION: u32 = 3;
const Q3_BLOB_BYTES: usize = 149_716;
pub const Q3_SPARSE_INPUTS: usize = 547;
pub const Q3_DENSE_INPUTS: usize = 8;
const Q3_DIMS: [u32; 5] = [547, 8, 256, 32, 1];
/// Sealed conservative active-feature ceiling (V7IA:118: "a conservative 279
/// active inputs"): 23 base-v2 actives plus all 256 appended support bits.
const Q3_MAX_ACTIVE_SPARSE: i64 = 279;
const Q3_FEATURE_CONVENTION: &str = "qbr-nnue-sparse-l2-scalars-v3i";
const Q3_MANIFEST_SCHEMA: &str = "qbr-nnue-manifest-v3i";
const Q3_EXPECTATION_SCHEMA: &str = "qbr-quantized-parity-v3i";
const Q3_SEAL_STATE_SCHEMA: &str = "qbr-nnue-v3i-seal-parity-states-v1";
const Q3_ACCUMULATOR_DECISION: &str = "OPEN per V7_INTERDICT_AMENDMENT.md:117-119: freeze a tight-bound i16 proof or an i32 accumulator/kernel BEFORE training; the inherited i16 proof is void (279*127=35433>32767). This harness executes int32 lanes; that is not the sealed freeze.";
/// Canonical feature-schema descriptor whose SHA-256 is the bound
/// `feature_schema_sha256` (V7IA:114 "Bind byte order, quantization fields,
/// feature-schema digest, and manifest version").
const Q3_FEATURE_SCHEMA_TEXT: &str = "qbr-nnue-sparse-l2-scalars-v3i|cell=9r+c|slot=8r+c|sparse=547|p0_pawn=[0,81)|p1_pawn=[81,162)|h_walls=[162,226)|v_walls=[226,290)|stm=290|B0H=[291,355)|B0V=[355,419)|B1H=[419,483)|B1V=[483,547)|dense=8|dense_order=p0_walls,p1_walls,p0_bfs_distance,p1_bfs_distance,p0_tight_edges,p1_tight_edges,a0_interdiction,a1_interdiction|dense_grid=round_half_away(value*64/normalizer),normalizers=10,10,80,80,144,144,10,10|A_a=min(max_s J_a(s),10)|weights=i8_q7.6_le|biases=i32_le|layer_order=ft_w,ft_b,hidden_w,hidden_b,out_w,out_b";
const Q3_B0H: usize = 291;
const Q3_B0V: usize = 355;
const Q3_B1H: usize = 419;
const Q3_B1V: usize = 483;
const Q3_BANK_BASES: [usize; 4] = [Q3_B0H, Q3_B0V, Q3_B1H, Q3_B1V];
const Q3_SEAL_OPENINGS_SHA256: &str =
    "711edb2446f5e8ef9be00f73315dedb0b9325b90f5661aebe0bfe3c925441d6a";
const Q3_SEAL_THEORY_OPENINGS_SHA256: &str =
    "c39474f1c4016e85d70b27781c0ebc597955935f33ed8a09094e2c9567b8b090";
const Q3_SEAL_ROOTS: usize = 91;
const Q3_SEAL_FIXTURES: usize = 91;

pub fn q3_feature_schema_sha256() -> String {
    sha256::hex_digest(Q3_FEATURE_SCHEMA_TEXT.as_bytes())
}

/// Build the feature-major (transposed) copy of the lane-major FT weight
/// table (R1 kernel speedup).  Every weight VALUE is copied verbatim, so the
/// transposed table is bit-identical to the lane-major table under the index
/// bijection `(lane, feature) -> feature * FT_SIZE + lane`.
fn transpose_ft_weights_v3i(ft_weights: &[i8]) -> Box<[i8]> {
    debug_assert_eq!(ft_weights.len(), FT_SIZE * Q3_SPARSE_INPUTS);
    let mut transposed = vec![0i8; Q3_SPARSE_INPUTS * FT_SIZE].into_boxed_slice();
    for lane in 0..FT_SIZE {
        let row = &ft_weights[lane * Q3_SPARSE_INPUTS..(lane + 1) * Q3_SPARSE_INPUTS];
        for (feature, weight) in row.iter().enumerate() {
            transposed[feature * FT_SIZE + lane] = *weight;
        }
    }
    transposed
}

/// Weight-free sealed v3i feature row for the encoder bridge: sorted active
/// sparse indices, then the eight dense integers on the [0,64] grid.
pub fn v3i_feature_row(state: &State) -> Result<String, String> {
    let interdiction = interdiction_features(state)?;
    let mut active: Vec<usize> = Vec::with_capacity(32);
    active.push(P0_PAWN + state.p0 as usize);
    active.push(P1_PAWN + state.p1 as usize);
    let mut walls = state.h;
    while walls != 0 {
        let slot = walls.trailing_zeros() as usize;
        walls &= walls - 1;
        active.push(H_WALLS + slot);
    }
    walls = state.v;
    while walls != 0 {
        let slot = walls.trailing_zeros() as usize;
        walls &= walls - 1;
        active.push(V_WALLS + slot);
    }
    if state.turn == 1 {
        active.push(STM);
    }
    for (bank, base) in Q3_BANK_BASES.iter().enumerate() {
        let mut mask = interdiction.masks[bank];
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            active.push(base + slot);
        }
    }
    active.sort_unstable();
    let dense = dense_inputs(state)?;
    let mut row = String::with_capacity(512);
    for (index, feature) in active.iter().enumerate() {
        if index != 0 {
            row.push(',');
        }
        write!(row, "{feature}").expect("writing to String");
    }
    row.push('|');
    for value in dense
        .iter()
        .copied()
        .chain([interdiction.a0_q, interdiction.a1_q])
    {
        write!(row, "{value},").expect("writing to String");
    }
    row.pop();
    Ok(row)
}

/// B.5 geometric slot conflicts for the sealed L(s) predicate (V7IA:28-30:
/// "s is unoccupied; no same-orientation wall shares a segment; no
/// opposite-orientation wall crosses at the anchor").  Kept local because
/// `movegen::wall_conflicts` is test-gated; a unit test pins agreement.
#[cfg(test)]
fn q3_slot_conflicts(h: u64, v: u64, horizontal: bool, slot: u8) -> bool {
    let bit = 1u64 << slot;
    let col = slot % 8;
    let row = slot / 8;
    if horizontal {
        v & bit != 0
            || h & bit != 0
            || (col > 0 && h & (bit >> 1) != 0)
            || (col < 7 && h & (bit << 1) != 0)
    } else {
        h & bit != 0
            || v & bit != 0
            || (row > 0 && v & (bit >> 8) != 0)
            || (row < 7 && v & (bit << 8) != 0)
    }
}

/// Raw actor-indexed interdiction fields (V7IA:24-38, computed BEFORE any
/// perspective transform per V7IA:40-43; NNUE emits raw coordinates and the
/// existing STM bit supplies perspective).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InterdictionFeatures {
    /// Active support-bit masks in bank order B0H, B0V, B1H, B1V (slot 8r+c).
    pub masks: [u64; 4],
    /// A0/A1 on the [0,64] integer grid: round_half_away(min(maxJ,10)*64/10).
    pub a0_q: i32,
    pub a1_q: i32,
}

impl InterdictionFeatures {
    const ZERO: Self = Self {
        masks: [0; 4],
        a0_q: 0,
        a1_q: 0,
    };

    pub fn active_bits(&self) -> u32 {
        self.masks.iter().map(|mask| mask.count_ones()).sum()
    }
}

/// Full recomputation of the sealed v3i interdiction fields for one state.
///
/// Sealed law implemented exactly (V7IA:26-38): L(s) requires a valid
/// nonterminal base, geometric legality, and route preservation for BOTH
/// players; Delta_j(s) = d_j(S+s) - d_j(S); with L(s) and actor a holding at
/// least one wall, J_a(s) = max(0, Delta_b(s) - Delta_a(s)) for b = 1-a;
/// B_a(s) = 1 iff J_a(s) > 0; A_a = min(max_s J_a(s), 10)/10.  Terminal
/// states and zero-stock actors emit zero; invalid bases are errors.
pub fn interdiction_features(state: &State) -> Result<InterdictionFeatures, String> {
    if winner(state) >= 0 {
        // V7IA:34-35: terminal states emit zero.
        return Ok(InterdictionFeatures::ZERO);
    }
    let topology = Topology::from_walls(state.h, state.v);
    let p0_distances = distances_to_row(&topology, 8);
    let p1_distances = distances_to_row(&topology, 0);
    interdiction_features_with(state, &topology, &p0_distances, &p1_distances)
}

/// Body of [`interdiction_features`] against a caller-supplied topology and
/// distance-field pair (R2c: one shared extraction context per evaluation).
/// Callers must pass fields derived from exactly `state.h`/`state.v`.
fn interdiction_features_with(
    state: &State,
    topology: &Topology,
    p0_distances: &crate::bfs::GoalDistances,
    p1_distances: &crate::bfs::GoalDistances,
) -> Result<InterdictionFeatures, String> {
    let d0 = p0_distances.get(state.p0);
    let d1 = p1_distances.get(state.p1);
    if d0 < 0 || d1 < 0 {
        return Err(format!(
            "v3i base state has no route for a player (d0={d0}, d1={d1}); invalid base states are INVALID per V7IA:34"
        ));
    }
    if state.w0 == 0 && state.w1 == 0 {
        // V7IA:34-35: zero-stock actors emit zero; with both stocks empty no
        // support bit or dense scalar can fire.
        return Ok(InterdictionFeatures::ZERO);
    }
    // R2 EXTRACTION SPEEDUP (pure speedup; sealed semantics frozen): one
    // concrete shortest witness route per player, exactly as search-only wall
    // generation uses. A candidate wall missing a player's witness route both
    // preserves that player's route and leaves that player's distance exactly
    // unchanged (a wall can never shorten a route), so Delta for that player
    // is 0 without any BFS; a wall missing BOTH witnesses has Delta_0 =
    // Delta_1 = 0, hence J_0 = J_1 = 0, and cannot fire a bit. Only walls
    // touching a witness route pay one exact BFS per touched player. Proven
    // bit-identical to the frozen pre-R2 extractor by the differential test
    // battery (r2_extraction_diff), mirroring the R1 kernel discipline.
    let p0_routes =
        shortest_route_set_to_row_with_distances(topology, p0_distances, state.p0, 8)
            .ok_or_else(|| "v3i witness route missing for p0 despite d0 >= 0".to_owned())?;
    let p1_routes =
        shortest_route_set_to_row_with_distances(topology, p1_distances, state.p1, 0)
            .ok_or_else(|| "v3i witness route missing for p1 despite d1 >= 0".to_owned())?;
    let context = topology.wall_distance_context();
    let p0_query = DistanceQuery::to_row_8(state.p0);
    let p1_query = DistanceQuery::to_row_0(state.p1);
    let mut masks = [0u64; 4];
    let mut best = [0i32; 2];
    let p0_touch = [
        p0_routes.all_horizontal_touch_mask(),
        p0_routes.all_vertical_touch_mask(),
    ];
    let p1_touch = [
        p1_routes.all_horizontal_touch_mask(),
        p1_routes.all_vertical_touch_mask(),
    ];
    let available = geometrically_available_wall_slots(state);
    for (orientation, mut candidates) in [available.0, available.1].into_iter().enumerate() {
        // With only actor 0 stocked, a wall missing P1's witness has
        // delta1=0 and delta0>=0, hence J0=max(delta1-delta0,0)=0. The
        // symmetric argument holds for actor 1. With both actors stocked the
        // union retains every slot that can fire either bank.
        let relevant = (if state.w0 > 0 { p1_touch[orientation] } else { 0 })
            | (if state.w1 > 0 { p0_touch[orientation] } else { 0 });
        candidates &= relevant;
        let horizontal = orientation == 0;
        while candidates != 0 {
            let slot = candidates.trailing_zeros() as u8;
            candidates &= candidates - 1;
            let bit = 1u64 << slot;
            let check_p0 = p0_touch[orientation] & bit != 0;
            let check_p1 = p1_touch[orientation] & bit != 0;
            let candidate = if horizontal {
                context.with_horizontal(slot)
            } else {
                context.with_vertical(slot)
            };
            let delta0 = if check_p0 {
                let nd0 = distance_to_row_for_wall(&candidate, &p0_query);
                if nd0 < 0 {
                    // Adding s does not preserve p0's route: not L(s).
                    continue;
                }
                i32::from(nd0) - i32::from(d0)
            } else {
                0
            };
            let delta1 = if check_p1 {
                let nd1 = distance_to_row_for_wall(&candidate, &p1_query);
                if nd1 < 0 {
                    // Adding s does not preserve p1's route: not L(s).
                    continue;
                }
                i32::from(nd1) - i32::from(d1)
            } else {
                0
            };
            let mut fired0 = false;
            if state.w0 > 0 {
                let j0 = (delta1 - delta0).max(0);
                if j0 > 0 {
                    masks[if horizontal { 0 } else { 1 }] |= bit;
                    best[0] = best[0].max(j0);
                    fired0 = true;
                }
            }
            if state.w1 > 0 {
                let j1 = (delta0 - delta1).max(0);
                if j1 > 0 {
                    // Sealed invariant V7IA:36-38: B_0(s) and B_1(s) are
                    // mutually exclusive (their uncapped arguments are x, -x).
                    debug_assert!(
                        !fired0,
                        "sealed mutual-exclusivity invariant violated at slot {slot} horizontal={horizontal}"
                    );
                    masks[if horizontal { 2 } else { 3 }] |= bit;
                    best[1] = best[1].max(j1);
                }
            }
        }
    }
    Ok(InterdictionFeatures {
        masks,
        a0_q: quantize_ratio(best[0].min(10) as u32, 10),
        a1_q: quantize_ratio(best[1].min(10) as u32, 10),
    })
}

/// FROZEN PRE-R2 EXTRACTOR — differential-proof only, compiled under
/// #[cfg(test)] so no production binary carries it. This is a byte-for-byte
/// copy of the pre-R2 `interdiction_features` body exactly as it stood on
/// net/v3i-search-v1 (the sealed per-slot full recomputation). The
/// r2_extraction_diff tests drive it against the optimized production
/// extractor above and require EXACT equality of every mask and dense field.
/// Do not "improve" this.
#[cfg(test)]
pub(crate) fn interdiction_features_frozen_ref(
    state: &State,
) -> Result<InterdictionFeatures, String> {
    use crate::bfs::distance_to_row;
    if winner(state) >= 0 {
        return Ok(InterdictionFeatures::ZERO);
    }
    let topology = Topology::from_walls(state.h, state.v);
    let d0 = distance_to_row(&topology, state.p0, 8);
    let d1 = distance_to_row(&topology, state.p1, 0);
    if d0 < 0 || d1 < 0 {
        return Err(format!(
            "v3i base state has no route for a player (d0={d0}, d1={d1}); invalid base states are INVALID per V7IA:34"
        ));
    }
    if state.w0 == 0 && state.w1 == 0 {
        return Ok(InterdictionFeatures::ZERO);
    }
    let mut masks = [0u64; 4];
    let mut best = [0i32; 2];
    for horizontal in [true, false] {
        for slot in 0..64u8 {
            if q3_slot_conflicts(state.h, state.v, horizontal, slot) {
                continue;
            }
            let bit = 1u64 << slot;
            let candidate = if horizontal {
                Topology::from_walls(state.h | bit, state.v)
            } else {
                Topology::from_walls(state.h, state.v | bit)
            };
            let nd0 = distance_to_row(&candidate, state.p0, 8);
            let nd1 = distance_to_row(&candidate, state.p1, 0);
            if nd0 < 0 || nd1 < 0 {
                continue;
            }
            let delta0 = i32::from(nd0) - i32::from(d0);
            let delta1 = i32::from(nd1) - i32::from(d1);
            let mut fired0 = false;
            if state.w0 > 0 {
                let j0 = (delta1 - delta0).max(0);
                if j0 > 0 {
                    masks[if horizontal { 0 } else { 1 }] |= bit;
                    best[0] = best[0].max(j0);
                    fired0 = true;
                }
            }
            if state.w1 > 0 {
                let j1 = (delta0 - delta1).max(0);
                if j1 > 0 {
                    debug_assert!(
                        !fired0,
                        "sealed mutual-exclusivity invariant violated at slot {slot} horizontal={horizontal}"
                    );
                    masks[if horizontal { 2 } else { 3 }] |= bit;
                    best[1] = best[1].max(j1);
                }
            }
        }
    }
    Ok(InterdictionFeatures {
        masks,
        a0_q: quantize_ratio(best[0].min(10) as u32, 10),
        a1_q: quantize_ratio(best[1].min(10) as u32, 10),
    })
}

#[derive(Clone, Debug)]
pub struct NetworkV3i {
    ft_weights: Box<[i8]>,
    /// R1 KERNEL SPEEDUP (pure-speedup lane): feature-major (transposed)
    /// in-memory copy of `ft_weights`, built at load time.  Blob format and
    /// digest are untouched (QBRNNQ03 unchanged); this is a loader-side
    /// layout transform only (GEN1_ARCH_STUDY.md §2/§4-R1).  Invariant:
    /// `ft_weights_t[feature * FT_SIZE + lane] ==
    ///  ft_weights[lane * Q3_SPARSE_INPUTS + feature]` for every pair.
    ft_weights_t: Box<[i8]>,
    ft_bias: Box<[i32]>,
    hidden_weights: Box<[i8]>,
    hidden_bias: Box<[i32]>,
    output_weights: Box<[i8]>,
    output_bias: i32,
    centisteps_per_logit: f32,
    digest: String,
    manifest_digest: String,
    /// R3 BANK-INERT FAST PATH: true iff every FT weight column for the four
    /// interdiction banks (features 291..547) AND the two hidden-layer weight
    /// columns for the dense a0_q/a1_q scalars are exactly zero. When true,
    /// interdiction extraction is skipped at evaluation time — output-
    /// identical BY ALGEBRA (zero weights contribute zero whatever the
    /// inputs), proven by the r3_bank_inert differential tests. A net with
    /// any live bank weight can never take the fast path.
    bank_inert: bool,
    /// v4 feature-schema mode: dims (953,12,256,32,1), appended sweep
    /// features per v4_schema.txt digest 074277c6...4b6c072e.
    v4f: bool,
    path: PathBuf,
}

/// Compute the R3 bank-inert property from raw v3i weights (lane-major FT).
fn v3i_bank_weights_inert(ft_weights: &[i8], hidden_weights: &[i8]) -> bool {
    for lane in 0..FT_SIZE {
        let row = &ft_weights[lane * Q3_SPARSE_INPUTS..(lane + 1) * Q3_SPARSE_INPUTS];
        if row[Q3_B0H..].iter().any(|&w| w != 0) {
            return false;
        }
    }
    for row in 0..HIDDEN_SIZE {
        let base = row * (FT_SIZE + Q3_DENSE_INPUTS) + FT_SIZE;
        if hidden_weights[base + 6] != 0 || hidden_weights[base + 7] != 0 {
            return false;
        }
    }
    true
}

/// v3i accumulator: int32 FT lanes (see the accumulator-width decision status
/// above) plus the interdiction fields the lanes currently reflect, so make
/// and unmake can apply exact support-bit deltas.  STM stays transient.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AccumulatorV3i {
    values: [i32; FT_SIZE],
    interdiction: InterdictionFeatures,
}

/// Lane-local FT cache for a bank-inert v3i network.
///
/// `reflected` is the last state whose base-291 board features were folded
/// into `accumulator`.  Search deliberately does not update this object on
/// every make/unmake.  At an actual evaluation, the two board snapshots form
/// a fully coalesced pending-delta journal: cancelled branches cost nothing,
/// and only the net pawn/wall feature changes touch the 256 FT lanes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BankInertAccumulatorV3i {
    accumulator: AccumulatorV3i,
    reflected: State,
}

#[derive(Clone, Debug)]
pub struct V3iSealParityReport {
    pub root_states: usize,
    pub transitions: usize,
    pub make_checks: usize,
    pub unmake_checks: usize,
}

impl NetworkV3i {
    /// Load and fully validate a QBRNNQ03 blob and its mandatory adjacent
    /// manifest.  Mirrors `Network::load` gate-for-gate; wrong magic, version,
    /// dimensions, length, digest, or cross-version artifacts are rejected
    /// (V7IA:115-116).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let blob_bytes = fs::metadata(path)
            .map_err(|error| format!("{}: cannot stat NNUE blob: {error}", path.display()))?
            .len();
        if blob_bytes != Q3_BLOB_BYTES as u64 && blob_bytes != V4F_BLOB_BYTES as u64 {
            return Err(format!(
                "{}: v3i NNUE payload length {blob_bytes} != expected {Q3_BLOB_BYTES}",
                path.display()
            ));
        }
        let raw = fs::read(path)
            .map_err(|error| format!("{}: cannot read NNUE blob: {error}", path.display()))?;
        let mut manifest_name = OsString::from(path.as_os_str());
        manifest_name.push(".manifest.json");
        let manifest_path = PathBuf::from(manifest_name);
        let manifest_raw = fs::read(&manifest_path).map_err(|error| {
            format!(
                "{}: cannot read required JSON: {error}",
                manifest_path.display()
            )
        })?;
        Self::from_parts(raw, manifest_raw, path.to_owned())
    }

    /// Validate and build a v3i network from in-memory blob+manifest bytes.
    /// The fs-free tail of `load`, byte-identical gates and messages; also
    /// the browser build's entry (no filesystem there). `path` labels errors
    /// and the loaded-network identity only.
    pub fn from_parts(
        raw: Vec<u8>,
        manifest_raw: Vec<u8>,
        path: PathBuf,
    ) -> Result<Self, String> {
        let path = path.as_path();
        if v4f_blob_peek(&raw) {
            return Self::from_parts_v4f(raw, manifest_raw, path.to_owned());
        }
        if raw.len() != Q3_BLOB_BYTES {
            return Err(format!(
                "{}: v3i NNUE payload length {} != expected {Q3_BLOB_BYTES}",
                path.display(),
                raw.len()
            ));
        }
        let digest = sha256::hex_digest(&raw);
        let manifest_digest = sha256::hex_digest(&manifest_raw);
        let manifest = JsonParser::parse(&manifest_raw)
            .map_err(|error| format!("{}.manifest.json: invalid JSON: {error}", path.display()))?;

        validate_manifest_header_v3i(&manifest, &digest)?;
        if raw.len() < HEADER_BYTES {
            return Err(format!("{}: truncated NNUE header", path.display()));
        }
        if &raw[..8] != Q3_MAGIC {
            return Err(format!("{}: bad v3i NNUE magic", path.display()));
        }
        let version = read_u32(&raw, 8)?;
        if version != Q3_VERSION {
            return Err(format!(
                "{}: unsupported v3i NNUE version {version}",
                path.display()
            ));
        }
        let mut dims = [0u32; 5];
        for (index, value) in dims.iter_mut().enumerate() {
            *value = read_u32(&raw, 12 + 4 * index)?;
        }
        if dims != Q3_DIMS {
            return Err(format!(
                "{}: unsupported v3i NNUE dimensions {dims:?}, expected {Q3_DIMS:?}",
                path.display()
            ));
        }
        let scales = [
            read_f32(&raw, 32)?,
            read_f32(&raw, 36)?,
            read_f32(&raw, 40)?,
            read_f32(&raw, 44)?,
        ];
        if scales[0].to_bits() != 64.0f32.to_bits()
            || scales[1].to_bits() != 64.0f32.to_bits()
            || scales[2].to_bits() != 4096.0f32.to_bits()
            || !scales[3].is_finite()
            || scales[3] <= 0.0
        {
            return Err(format!(
                "{}: unsupported v3i NNUE scales {scales:?}",
                path.display()
            ));
        }
        validate_manifest_body_v3i(&manifest, &dims, &scales)?;

        let expected_bytes = HEADER_BYTES
            + FT_SIZE * Q3_SPARSE_INPUTS
            + 4 * FT_SIZE
            + HIDDEN_SIZE * (FT_SIZE + Q3_DENSE_INPUTS)
            + 4 * HIDDEN_SIZE
            + OUTPUT_SIZE * HIDDEN_SIZE
            + 4 * OUTPUT_SIZE;
        debug_assert_eq!(expected_bytes, Q3_BLOB_BYTES);
        if raw.len() != expected_bytes {
            return Err(format!(
                "{}: v3i NNUE payload length {} != expected {expected_bytes}",
                path.display(),
                raw.len()
            ));
        }

        let mut offset = HEADER_BYTES;
        let ft_weights = read_i8_array(&raw, &mut offset, FT_SIZE * Q3_SPARSE_INPUTS)?;
        let ft_bias = read_i32_array(&raw, &mut offset, FT_SIZE)?;
        let hidden_weights =
            read_i8_array(&raw, &mut offset, HIDDEN_SIZE * (FT_SIZE + Q3_DENSE_INPUTS))?;
        let hidden_bias = read_i32_array(&raw, &mut offset, HIDDEN_SIZE)?;
        let output_weights = read_i8_array(&raw, &mut offset, HIDDEN_SIZE)?;
        let output_bias = read_i32_array(&raw, &mut offset, 1)?[0];
        debug_assert_eq!(offset, raw.len());

        for (layer, weights) in [
            ("feature-transform", ft_weights.as_ref()),
            ("hidden", hidden_weights.as_ref()),
            ("output", output_weights.as_ref()),
        ] {
            if weights.contains(&i8::MIN) {
                return Err(format!(
                    "{}: v3i {layer} weights contain forbidden -128 (Q7.6 range is -127..127)",
                    path.display()
                ));
            }
        }

        let ft_weights_t = transpose_ft_weights_v3i(&ft_weights);
        let bank_inert = v3i_bank_weights_inert(&ft_weights, &hidden_weights);
        let network = Self {
            bank_inert,
            v4f: false,
            ft_weights,
            ft_weights_t,
            ft_bias,
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
            centisteps_per_logit: scales[3],
            digest,
            manifest_digest,
            path: path.to_owned(),
        };
        let overflow = network.overflow_report()?;
        validate_manifest_overflow_v3i(&manifest, overflow)?;
        // Browser wasm has no stderr; std's eprintln! panics there.
        #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
        eprintln!(
            "info nnue_v3i_loaded path={} sha256={} dims=547,8,256,32,1",
            network.path.display(),
            network.digest
        );
        Ok(network)
    }

    pub fn digest(&self) -> &str {
        &self.digest
    }

    pub fn manifest_digest(&self) -> &str {
        &self.manifest_digest
    }

    /// Static overflow proof extended to the v3i dimensions.  FT lanes are
    /// proved against int32 under the sealed conservative 279-active bound;
    /// the i16-witness bound is also computed so the OPEN width decision can
    /// later be frozen from recorded evidence rather than re-derivation.
    fn overflow_report(&self) -> Result<OverflowReport, String> {
        let mut ft_max = 0i64;
        for row in 0..FT_SIZE {
            let weights = &self.ft_weights[row * Q3_SPARSE_INPUTS..(row + 1) * Q3_SPARSE_INPUTS];
            let row_max = weights
                .iter()
                .map(|value| i64::from(*value).abs())
                .max()
                .unwrap_or(0);
            let bound = i64::from(self.ft_bias[row]).abs() + Q3_MAX_ACTIVE_SPARSE * row_max;
            ft_max = ft_max.max(bound);
        }
        let mut hidden_max = 0i64;
        for row in 0..HIDDEN_SIZE {
            let weights = &self.hidden_weights
                [row * (FT_SIZE + Q3_DENSE_INPUTS)..(row + 1) * (FT_SIZE + Q3_DENSE_INPUTS)];
            let l1: i64 = weights.iter().map(|value| i64::from(*value).abs()).sum();
            hidden_max = hidden_max.max(
                i64::from(self.hidden_bias[row]).abs() + i64::from(ACTIVATION_SCALE) * l1,
            );
        }
        let output_l1: i64 = self
            .output_weights
            .iter()
            .map(|value| i64::from(*value).abs())
            .sum();
        let output_max =
            i64::from(self.output_bias).abs() + i64::from(ACTIVATION_SCALE) * output_l1;
        if ft_max > i64::from(i32::MAX)
            || hidden_max > i64::from(i32::MAX)
            || output_max > i64::from(i32::MAX)
        {
            return Err(format!(
                "v3i NNUE static overflow proof failed: ft={ft_max}, hidden={hidden_max}, output={output_max}"
            ));
        }
        Ok(OverflowReport {
            ft: ft_max,
            hidden: hidden_max,
            output: output_max,
        })
    }

    pub fn try_accumulator(&self, state: &State) -> Result<AccumulatorV3i, String> {
        if self.v4f {
            return Err("v4f network has no v3i accumulator".to_owned());
        }
        AccumulatorV3i::try_from_state(self, state)
    }

    /// Whether the loaded weights make all appended bank inputs algebraically
    /// inert.  This is derived from the blob bytes, never manifest metadata.
    #[inline]
    pub(crate) fn is_bank_inert(&self) -> bool {
        self.bank_inert
    }

    /// Construct the lazy base-291 cache used only by bank-inert search lanes.
    pub(crate) fn try_bank_inert_accumulator(
        &self,
        state: &State,
    ) -> Result<BankInertAccumulatorV3i, String> {
        if !self.bank_inert {
            return Err("v3i lazy base accumulator requires bank-inert weights".to_owned());
        }
        Ok(BankInertAccumulatorV3i {
            accumulator: AccumulatorV3i::try_from_state_with_interdiction(
                self,
                state,
                InterdictionFeatures::ZERO,
            )?,
            reflected: *state,
        })
    }

    /// Public-boundary domain validation without resurrecting bank extraction
    /// for a detector-proven inert blob. Nonterminal route/dense bounds and
    /// the base sparse ceiling remain checked exactly; banked blobs retain the
    /// established full validation path.
    pub(crate) fn validate_state_domain(&self, state: &State) -> Result<(), String> {
        if self.v4f {
            return v4f_active_features(state).map(|_| ());
        }
        if !self.bank_inert {
            return self.try_accumulator(state).map(|_| ());
        }
        let _ = AccumulatorV3i::try_from_state_with_interdiction(
            self,
            state,
            InterdictionFeatures::ZERO,
        )?;
        if winner(state) < 0 {
            let topology = Topology::from_walls(state.h, state.v);
            let p0_distances = distances_to_row(&topology, 8);
            let p1_distances = distances_to_row(&topology, 0);
            let _ = dense_inputs_with(state, &topology, &p0_distances, &p1_distances)?;
        }
        Ok(())
    }

    /// Evaluate through a lane-local lazy base-291 cache.  Sparse synchronization
    /// happens here, and nowhere on the traversed make/unmake path.  Dense inputs
    /// 0..5 retain the established per-evaluation topology/distance extraction;
    /// bank dense inputs 6..7 are zero because this method is detector-gated.
    pub(crate) fn try_evaluate_raw_bank_inert(
        &self,
        state: &State,
        cache: &mut BankInertAccumulatorV3i,
    ) -> Result<i32, String> {
        if !self.bank_inert {
            return Err("v3i lazy base evaluation requires bank-inert weights".to_owned());
        }
        cache.try_sync(self, state)?;
        let topology = Topology::from_walls(state.h, state.v);
        let p0_distances = distances_to_row(&topology, 8);
        let p1_distances = distances_to_row(&topology, 0);
        let base = dense_inputs_with(state, &topology, &p0_distances, &p1_distances)?;
        let dense = [base[0], base[1], base[2], base[3], base[4], base[5], 0, 0];
        Ok(self.forward_raw_with_dense(state.turn, &cache.accumulator, dense))
    }

    /// Read-only weight snapshot in the dims-generic container, so the ABI-v4
    /// certification can build a QBRNNQ04 blob carrying EXACTLY the frozen
    /// QBRNNQ03 weights.  No kernel or blob semantics are touched.
    pub fn weights_snapshot_v4(&self) -> NetworkV4Weights {
        NetworkV4Weights {
            l1: FT_SIZE,
            l2: HIDDEN_SIZE,
            ft_weights: self.ft_weights.to_vec(),
            ft_bias: self.ft_bias.to_vec(),
            hidden_weights: self.hidden_weights.to_vec(),
            hidden_bias: self.hidden_bias.to_vec(),
            output_weights: self.output_weights.to_vec(),
            output_bias: self.output_bias,
            centisteps_per_logit: self.centisteps_per_logit,
        }
    }

    /// The 555-wide bit-defined integer input row (547 sparse + 8 dense).
    pub fn quantized_input(&self, state: &State) -> Result<Vec<i32>, String> {
        if self.v4f {
            return Err("v4f network: v3i quantized_input unsupported".to_owned());
        }
        let mut input = vec![0i32; Q3_SPARSE_INPUTS + Q3_DENSE_INPUTS];
        input[P0_PAWN + state.p0 as usize] = 1;
        input[P1_PAWN + state.p1 as usize] = 1;
        let mut walls = state.h;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            input[H_WALLS + slot] = 1;
        }
        walls = state.v;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            input[V_WALLS + slot] = 1;
        }
        input[STM] = i32::from(state.turn);
        let interdiction = interdiction_features(state)?;
        for (bank, base) in Q3_BANK_BASES.iter().enumerate() {
            let mut mask = interdiction.masks[bank];
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                input[base + slot] = 1;
            }
        }
        let dense = dense_inputs(state)?;
        input[Q3_SPARSE_INPUTS..Q3_SPARSE_INPUTS + DENSE_INPUTS].copy_from_slice(&dense);
        input[Q3_SPARSE_INPUTS + DENSE_INPUTS] = interdiction.a0_q;
        input[Q3_SPARSE_INPUTS + DENSE_INPUTS + 1] = interdiction.a1_q;
        Ok(input)
    }

    pub fn try_forward_raw(
        &self,
        state: &State,
        accumulator: &AccumulatorV3i,
    ) -> Result<i32, String> {
        let dense = self.dense_inputs_v3i(state, accumulator)?;
        Ok(self.forward_raw_with_dense(state.turn, accumulator, dense))
    }

    /// R2c SHARED-CONTEXT EVALUATION (pure speedup; semantics frozen): one
    /// topology and one distance-field pair feed the interdiction bank, the
    /// sparse accumulator, and the dense scalars, replacing the
    /// `try_accumulator` + `try_forward_raw` pair which each recomputed them.
    /// Value-identical to that pair by construction (identical inputs to the
    /// identical kernels); the search bench signature pins it end-to-end.
    pub fn try_evaluate_raw(&self, state: &State) -> Result<i32, String> {
        if self.v4f {
            return self.v4f_evaluate_raw(state);
        }
        let topology = Topology::from_walls(state.h, state.v);
        let p0_distances = distances_to_row(&topology, 8);
        let p1_distances = distances_to_row(&topology, 0);
        let interdiction = if winner(state) >= 0 || self.bank_inert {
            // Terminal states emit zero (V7IA:34-35). R3: a bank-inert net's
            // bank weight columns are all zero, so ZERO here is output-
            // identical to the full computation and the witness/BFS work is
            // skipped entirely (r3_bank_inert differential proof).
            InterdictionFeatures::ZERO
        } else {
            interdiction_features_with(state, &topology, &p0_distances, &p1_distances)?
        };
        let accumulator =
            AccumulatorV3i::try_from_state_with_interdiction(self, state, interdiction)?;
        let base = dense_inputs_with(state, &topology, &p0_distances, &p1_distances)?;
        let dense = [
            base[0],
            base[1],
            base[2],
            base[3],
            base[4],
            base[5],
            accumulator.interdiction.a0_q,
            accumulator.interdiction.a1_q,
        ];
        Ok(self.forward_raw_with_dense(state.turn, &accumulator, dense))
    }

    fn dense_inputs_v3i(
        &self,
        state: &State,
        accumulator: &AccumulatorV3i,
    ) -> Result<[i32; Q3_DENSE_INPUTS], String> {
        let base = dense_inputs(state)?;
        Ok([
            base[0],
            base[1],
            base[2],
            base[3],
            base[4],
            base[5],
            accumulator.interdiction.a0_q,
            accumulator.interdiction.a1_q,
        ])
    }

    /// Diagnostic-only pre-round hidden accumulators (ABI fixture rows).
    fn try_hidden_accumulators_raw(
        &self,
        state: &State,
        accumulator: &AccumulatorV3i,
    ) -> Result<[i32; HIDDEN_SIZE], String> {
        let dense = self.dense_inputs_v3i(state, accumulator)?;
        let mut hidden = [0i32; HIDDEN_SIZE];
        for (row, output) in hidden.iter_mut().enumerate() {
            let weights = &self.hidden_weights
                [row * (FT_SIZE + Q3_DENSE_INPUTS)..(row + 1) * (FT_SIZE + Q3_DENSE_INPUTS)];
            let mut sum = self.hidden_bias[row];
            for index in 0..FT_SIZE {
                let stm = if state.turn == 1 {
                    i32::from(self.ft_weights[index * Q3_SPARSE_INPUTS + STM])
                } else {
                    0
                };
                let ft = (accumulator.values[index] + stm).clamp(0, ACTIVATION_SCALE);
                sum += ft * i32::from(weights[index]);
            }
            for index in 0..Q3_DENSE_INPUTS {
                sum += dense[index] * i32::from(weights[FT_SIZE + index]);
            }
            *output = sum;
        }
        Ok(hidden)
    }

    /// R1 KERNEL SPEEDUP 1 (STM column hoist — GEN1_ARCH_STUDY §1-F1/§4-R1).
    /// The frozen kernel re-gathered the strided STM weight column and
    /// re-clamped the activation per lane PER HIDDEN ROW (turn=1 measured ~6x
    /// the turn=0 cost).  The clipped activations are position-constant, so
    /// they are now computed ONCE per forward.  BIT-EXACT because for every
    /// lane `activation = (values[lane] + stm).clamp(0, ACTIVATION_SCALE)` is
    /// the same expression on the same operands the frozen kernel evaluated
    /// inside each row (turn=0 adds the same literal 0), and each row's i32
    /// sum then accumulates identical operand values in the identical order
    /// (bias, lanes 0..FT_SIZE, dense 0..8) — no sum is even reordered — so
    /// `round_divide_away`, both clamps, and the output dot see bitwise
    /// identical inputs.  The STM column is read from the feature-major table,
    /// bit-identical by the transpose construction.
    #[inline]
    fn forward_raw_with_dense(
        &self,
        turn: u8,
        accumulator: &AccumulatorV3i,
        dense: [i32; Q3_DENSE_INPUTS],
    ) -> i32 {
        let mut activations = [0i32; FT_SIZE];
        if turn == 1 {
            let stm_column = &self.ft_weights_t[STM * FT_SIZE..(STM + 1) * FT_SIZE];
            for index in 0..FT_SIZE {
                activations[index] = (accumulator.values[index] + i32::from(stm_column[index]))
                    .clamp(0, ACTIVATION_SCALE);
            }
        } else {
            for index in 0..FT_SIZE {
                activations[index] = accumulator.values[index].clamp(0, ACTIVATION_SCALE);
            }
        }
        let mut hidden = [0i32; HIDDEN_SIZE];
        for (row, output) in hidden.iter_mut().enumerate() {
            let weights = &self.hidden_weights
                [row * (FT_SIZE + Q3_DENSE_INPUTS)..(row + 1) * (FT_SIZE + Q3_DENSE_INPUTS)];
            let mut sum = self.hidden_bias[row];
            for index in 0..FT_SIZE {
                sum += activations[index] * i32::from(weights[index]);
            }
            for index in 0..Q3_DENSE_INPUTS {
                sum += dense[index] * i32::from(weights[FT_SIZE + index]);
            }
            *output = round_divide_away(sum, WEIGHT_SCALE).clamp(0, ACTIVATION_SCALE);
        }
        let mut raw = self.output_bias;
        for index in 0..HIDDEN_SIZE {
            raw += hidden[index] * i32::from(self.output_weights[index]);
        }
        raw
    }

    /// Verify a v3i parity fixture exactly; mirrors `check_expectations`.
    pub fn check_expectations(&self, path: impl AsRef<Path>) -> Result<ParityReport, String> {
        let path = path.as_ref();
        let document = parse_json_file(path)?;
        expect_string(member(&document, "schema")?, "schema")?
            .eq(Q3_EXPECTATION_SCHEMA)
            .then_some(())
            .ok_or_else(|| format!("{}: unsupported v3i parity schema", path.display()))?;
        if expect_string(member(&document, "blob_sha256")?, "blob_sha256")? != self.digest {
            return Err(format!("{}: parity blob SHA-256 mismatch", path.display()));
        }
        if expect_string(member(&document, "manifest_sha256")?, "manifest_sha256")?
            != self.manifest_digest
        {
            return Err(format!("{}: parity manifest SHA-256 mismatch", path.display()));
        }
        if expect_string(member(&document, "feature_convention")?, "feature_convention")?
            != Q3_FEATURE_CONVENTION
        {
            return Err(format!("{}: parity feature convention mismatch", path.display()));
        }
        if expect_string(
            member(&document, "feature_schema_sha256")?,
            "feature_schema_sha256",
        )? != q3_feature_schema_sha256()
        {
            return Err(format!("{}: parity feature schema digest mismatch", path.display()));
        }
        expect_integer_array(member(&document, "dims")?, &Q3_DIMS.map(i64::from), "dims")?;
        let scales = expect_array(member(&document, "scales")?, "scales")?;
        if scales.len() != 4
            || expect_number(&scales[0], "scales[0]")? != 64.0
            || expect_number(&scales[1], "scales[1]")? != 64.0
            || expect_number(&scales[2], "scales[2]")? != 4096.0
            || expect_number(&scales[3], "scales[3]")? != f64::from(self.centisteps_per_logit)
        {
            return Err(format!("{}: parity scale table mismatch", path.display()));
        }

        let records = expect_array(member(&document, "positions")?, "positions")?;
        let declared_count = expect_usize(member(&document, "count")?, "count")?;
        if declared_count != records.len() {
            return Err(format!(
                "{}: declared parity count {declared_count} != {} records",
                path.display(),
                records.len()
            ));
        }
        if records.len() < Q3_SEAL_FIXTURES {
            return Err(format!(
                "{}: v3i parity fixture has {} positions; at least {Q3_SEAL_FIXTURES} are required",
                path.display(),
                records.len()
            ));
        }
        let mut max_abs_centistep_deviation = 0.0f64;
        for (index, record) in records.iter().enumerate() {
            let label = format!("positions[{index}]");
            let state_text = expect_string(member(record, "state")?, &format!("{label}.state"))?;
            let state = parse_state(state_text)
                .ok_or_else(|| format!("{}: {label} has invalid state", path.display()))?;
            if state.to_canonical_string() != state_text {
                return Err(format!("{}: {label} state is not canonical", path.display()));
            }
            match (
                optional_string_member(record, "root_id", "root_id")?,
                optional_string_member(record, "fnv1a64_root_id", "fnv1a64_root_id")?,
            ) {
                (None, None) => {}
                (Some(root_id), Some(expected_fnv)) => {
                    validate_sha256(root_id, "root_id")?;
                    if sha256::hex_digest(state_text.as_bytes()) != root_id {
                        return Err(format!(
                            "{}: {label} root_id does not bind state",
                            path.display()
                        ));
                    }
                    let actual_fnv = format!("{:016x}", fnv1a64(root_id));
                    if expected_fnv != actual_fnv {
                        return Err(format!(
                            "{}: {label} fnv1a64_root_id mismatch",
                            path.display()
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "{}: {label} root_id and fnv1a64_root_id must be both present or both absent",
                        path.display()
                    ));
                }
            }
            let expected_input = expect_array(member(record, "input_q")?, "input_q")?;
            let actual_input = self.quantized_input(&state)?;
            if expected_input.len() != actual_input.len() {
                return Err(format!("{}: {label} input length mismatch", path.display()));
            }
            for (feature, (expected, actual)) in
                expected_input.iter().zip(actual_input.iter()).enumerate()
            {
                if expect_i64(expected, "input_q element")? != i64::from(*actual) {
                    return Err(format!(
                        "{}: {label} input_q mismatch at feature {feature}",
                        path.display()
                    ));
                }
            }

            let accumulator = self.try_accumulator(&state)?;
            if let Some(expected_accumulator) = optional_member(record, "ft_accumulator_raw_i32")? {
                let expected_accumulator =
                    expect_array(expected_accumulator, "ft_accumulator_raw_i32")?;
                if expected_accumulator.len() != FT_SIZE {
                    return Err(format!(
                        "{}: {label} ft_accumulator_raw_i32 length mismatch",
                        path.display()
                    ));
                }
                for (lane, expected) in expected_accumulator.iter().enumerate() {
                    if expect_i64(expected, "ft_accumulator_raw_i32 element")?
                        != i64::from(accumulator.values[lane])
                    {
                        return Err(format!(
                            "{}: {label} ft_accumulator_raw_i32 mismatch at lane {lane}",
                            path.display()
                        ));
                    }
                }
            }
            if let Some(expected_hidden) = optional_member(record, "hidden_accumulator_raw_i32")? {
                let expected_hidden = expect_array(expected_hidden, "hidden_accumulator_raw_i32")?;
                if expected_hidden.len() != HIDDEN_SIZE {
                    return Err(format!(
                        "{}: {label} hidden_accumulator_raw_i32 length mismatch",
                        path.display()
                    ));
                }
                let actual_hidden = self.try_hidden_accumulators_raw(&state, &accumulator)?;
                for (lane, expected) in expected_hidden.iter().enumerate() {
                    if expect_i64(expected, "hidden_accumulator_raw_i32 element")?
                        != i64::from(actual_hidden[lane])
                    {
                        return Err(format!(
                            "{}: {label} hidden_accumulator_raw_i32 mismatch at lane {lane}",
                            path.display()
                        ));
                    }
                }
            }
            let raw = self.try_forward_raw(&state, &accumulator)?;
            let expected_raw = expect_i64(member(record, "output_raw_q")?, "output_raw_q")?;
            if i64::from(raw) != expected_raw {
                return Err(format!(
                    "{}: {label} output_raw_q {raw} != expected {expected_raw}",
                    path.display()
                ));
            }
            match (
                optional_member(record, "output_centisteps")?,
                optional_member(record, "output_centisteps_rounded")?,
            ) {
                (None, None) => {}
                (Some(expected_cp), Some(expected_rounded)) => {
                    let cp = f64::from(self.output_centisteps(raw));
                    let expected_cp = expect_number(expected_cp, "output_centisteps")?;
                    max_abs_centistep_deviation =
                        max_abs_centistep_deviation.max((cp - expected_cp).abs());
                    let rounded = round_f32_away(cp as f32);
                    let expected_rounded =
                        expect_i64(expected_rounded, "output_centisteps_rounded")?;
                    if i64::from(rounded) != expected_rounded {
                        return Err(format!(
                            "{}: {label} rounded centistep mismatch",
                            path.display()
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "{}: {label} centistep fields must be both present or both absent",
                        path.display()
                    ));
                }
            }
        }
        if max_abs_centistep_deviation >= 1e-4 {
            return Err(format!(
                "{}: max centistep deviation {max_abs_centistep_deviation} is not < 1e-4",
                path.display()
            ));
        }
        Ok(ParityReport {
            count: records.len(),
            input_mismatches: 0,
            raw_mismatches: 0,
            rounded_mismatches: 0,
            max_abs_centistep_deviation,
        })
    }

    #[inline]
    pub fn output_centisteps(&self, raw: i32) -> f32 {
        (f64::from(raw) * f64::from(self.centisteps_per_logit) / f64::from(OUTPUT_SCALE)) as f32
    }

    /// Write the ABI-SEAL-0 integer-only fixture for all 91 committed opening
    /// roots in the sealed FNV order.  Serializes no float values.
    pub fn write_seal_fixtures(
        &self,
        states_path: impl AsRef<Path>,
        output_path: impl AsRef<Path>,
    ) -> Result<usize, String> {
        let records = load_v3i_seal_state_records(states_path.as_ref())?;
        let output_path = output_path.as_ref();
        if output_path.exists() {
            return Err(format!(
                "v3i NNUE seal fixture refuses to overwrite {}",
                output_path.display()
            ));
        }
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "v3i NNUE seal fixture cannot create {}: {error}",
                    parent.display()
                )
            })?;
        }

        let mut document = String::with_capacity(2_000_000);
        document.push_str("{\n");
        document.push_str("  \"artifact_kind\": \"result-blind-random-nnue-v3i-seal\",\n");
        write!(document, "  \"blob_sha256\": \"{}\",\n", self.digest).expect("writing to String");
        write!(document, "  \"count\": {},\n", records.len()).expect("writing to String");
        document.push_str("  \"dims\": [547, 8, 256, 32, 1],\n");
        write!(
            document,
            "  \"feature_convention\": \"{Q3_FEATURE_CONVENTION}\",\n"
        )
        .expect("writing to String");
        write!(
            document,
            "  \"feature_schema_sha256\": \"{}\",\n",
            q3_feature_schema_sha256()
        )
        .expect("writing to String");
        document.push_str("  \"fixture_selection\": {\n");
        write!(
            document,
            "    \"openings_json_sha256\": \"{Q3_SEAL_OPENINGS_SHA256}\",\n"
        )
        .expect("writing to String");
        document.push_str("    \"ordering\": \"fnv1a64(root_id),root_id\",\n");
        document.push_str(
            "    \"source\": \"python/harness/openings.json + python/harness/theory_openings.json (unique canonical roots)\",\n",
        );
        write!(document, "    \"take\": {},\n", records.len()).expect("writing to String");
        write!(
            document,
            "    \"theory_openings_json_sha256\": \"{Q3_SEAL_THEORY_OPENINGS_SHA256}\"\n"
        )
        .expect("writing to String");
        document.push_str("  },\n");
        write!(
            document,
            "  \"manifest_sha256\": \"{}\",\n",
            self.manifest_digest
        )
        .expect("writing to String");
        document.push_str("  \"positions\": [\n");
        for (index, record) in records.iter().enumerate() {
            let accumulator = self.try_accumulator(&record.state)?;
            let hidden = self.try_hidden_accumulators_raw(&record.state, &accumulator)?;
            let input = self.quantized_input(&record.state)?;
            let raw = self.try_forward_raw(&record.state, &accumulator)?;
            document.push_str("    {\n");
            document.push_str("      \"fnv1a64_root_id\": ");
            push_json_string(&mut document, &record.fnv1a64);
            document.push_str(",\n      \"ft_accumulator_raw_i32\": ");
            push_i32_json_array(&mut document, &accumulator.values);
            document.push_str(",\n      \"hidden_accumulator_raw_i32\": ");
            push_i32_json_array(&mut document, &hidden);
            document.push_str(",\n      \"input_q\": ");
            push_i32_json_array(&mut document, &input);
            write!(document, ",\n      \"output_raw_q\": {raw},\n").expect("writing to String");
            document.push_str("      \"root_id\": ");
            push_json_string(&mut document, &record.root_id);
            document.push_str(",\n      \"state\": ");
            push_json_string(&mut document, &record.state_text);
            document.push_str("\n    }");
            if index + 1 != records.len() {
                document.push(',');
            }
            document.push('\n');
        }
        document.push_str("  ],\n");
        document.push_str("  \"provenance\": {\n");
        document.push_str("    \"result_blind\": true,\n");
        document.push_str("    \"weights\": \"random\"\n");
        document.push_str("  },\n");
        document.push_str("  \"scales\": [64.0, 64.0, 4096.0, 300.0],\n");
        write!(document, "  \"schema\": \"{Q3_EXPECTATION_SCHEMA}\"\n").expect("writing to String");
        document.push_str("}\n");
        fs::write(output_path, document).map_err(|error| {
            format!(
                "v3i NNUE seal fixture cannot write {}: {error}",
                output_path.display()
            )
        })?;
        Ok(records.len())
    }

    fn check_seal_record_incremental(&self, record: &V3iSealStateRecord) -> Result<usize, String> {
        let parent_full = self.try_accumulator(&record.state)?;
        let parent_raw = self.try_forward_raw(&record.state, &parent_full)?;
        let mut legal = MoveList::new();
        legal_actions(&record.state, &mut legal);
        for move_index in 0..legal.len() {
            let action = legal.get(move_index);
            let child = record.state.apply(action);
            let child_full = self.try_accumulator(&child)?;
            let child_full_raw = self.try_forward_raw(&child, &child_full)?;
            let mut incremental = parent_full.clone();
            incremental
                .try_make(self, &record.state, action)
                .map_err(|error| {
                    format!(
                        "v3i NNUE seal parity make failed root_id={} move_index={move_index} action={action:?}: {error}",
                        record.root_id,
                    )
                })?;
            if incremental != child_full {
                return Err(format!(
                    "v3i NNUE seal parity accumulator mismatch phase=make root_id={} move_index={move_index} action={action:?}",
                    record.root_id,
                ));
            }
            let incremental_raw = self.try_forward_raw(&child, &incremental)?;
            if incremental_raw != child_full_raw {
                return Err(format!(
                    "v3i NNUE seal parity output mismatch phase=make root_id={} move_index={move_index} action={action:?} incremental={incremental_raw} full={child_full_raw}",
                    record.root_id,
                ));
            }
            incremental
                .try_unmake(self, &record.state, action)
                .map_err(|error| {
                    format!(
                        "v3i NNUE seal parity unmake failed root_id={} move_index={move_index} action={action:?}: {error}",
                        record.root_id,
                    )
                })?;
            if incremental != parent_full {
                return Err(format!(
                    "v3i NNUE seal parity accumulator mismatch phase=unmake root_id={} move_index={move_index} action={action:?}",
                    record.root_id,
                ));
            }
            let restored_raw = self.try_forward_raw(&record.state, &incremental)?;
            if restored_raw != parent_raw {
                return Err(format!(
                    "v3i NNUE seal parity output mismatch phase=unmake root_id={} move_index={move_index} action={action:?} incremental={restored_raw} full={parent_raw}",
                    record.root_id,
                ));
            }
        }
        Ok(legal.len())
    }

    /// For every sealed opening root and every legal child, compare a full
    /// accumulator refresh with incremental make, then require exact
    /// restoration after unmake.  Any discrepancy fails immediately.
    pub fn check_seal_incremental_parity(
        &self,
        states_path: impl AsRef<Path>,
    ) -> Result<V3iSealParityReport, String> {
        let records = load_v3i_seal_state_records(states_path.as_ref())?;
        let mut transitions = 0usize;
        for record in &records {
            transitions += self.check_seal_record_incremental(record)?;
        }
        Ok(V3iSealParityReport {
            root_states: records.len(),
            transitions,
            make_checks: transitions,
            unmake_checks: transitions,
        })
    }
}

impl AccumulatorV3i {
    fn try_from_state(network: &NetworkV3i, state: &State) -> Result<Self, String> {
        let interdiction = interdiction_features(state)?;
        Self::try_from_state_with_interdiction(network, state, interdiction)
    }

    /// [`Self::try_from_state`] with the interdiction fields already computed
    /// (R2c shared extraction context). The caller must have derived
    /// `interdiction` from exactly this `state`.
    fn try_from_state_with_interdiction(
        network: &NetworkV3i,
        state: &State,
        interdiction: InterdictionFeatures,
    ) -> Result<Self, String> {
        let active_board = 2usize
            + state.h.count_ones() as usize
            + state.v.count_ones() as usize
            + interdiction.active_bits() as usize;
        if active_board + usize::from(state.turn == 1) > Q3_MAX_ACTIVE_SPARSE as usize {
            return Err(format!(
                "v3i NNUE state has {} active sparse inputs, maximum is {Q3_MAX_ACTIVE_SPARSE}",
                active_board + usize::from(state.turn == 1)
            ));
        }
        let mut values = [0i32; FT_SIZE];
        values.copy_from_slice(&network.ft_bias);
        let mut result = Self {
            values,
            interdiction: InterdictionFeatures::ZERO,
        };
        result.add_feature_proven(network, P0_PAWN + state.p0 as usize);
        result.add_feature_proven(network, P1_PAWN + state.p1 as usize);
        let mut walls = state.h;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            result.add_feature_proven(network, H_WALLS + slot);
        }
        walls = state.v;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            result.add_feature_proven(network, V_WALLS + slot);
        }
        // From-scratch: current interdiction is ZERO, so the delta is
        // adds-only and the proven path applies bank slot by bank slot.
        for (bank, base) in Q3_BANK_BASES.iter().enumerate() {
            let mut added = interdiction.masks[bank];
            while added != 0 {
                let slot = added.trailing_zeros() as usize;
                added &= added - 1;
                result.add_feature_proven(network, base + slot);
            }
        }
        result.interdiction = interdiction;
        Ok(result)
    }

    /// R1 KERNEL SPEEDUP 2 (feature-major add layout — GEN1_ARCH_STUDY §2).
    /// The column delta now reads the feature-major table (one contiguous
    /// FT_SIZE-byte column) instead of the stride-Q3_SPARSE_INPUTS lane-major
    /// gather (measured ~2.2x faster across the study grid).  BIT-EXACT
    /// because `ft_weights_t[feature * FT_SIZE + index] ==
    /// ft_weights[index * Q3_SPARSE_INPUTS + feature]` by the transpose
    /// construction, so every lane's delta is the identical value, and the
    /// frozen two-pass structure (checked_add validation over ALL lanes, then
    /// apply) is preserved verbatim — failure behavior (no mutation on Err)
    /// and lane update order are unchanged.
    #[inline]
    /// EVAL-SPEED-3: adds-only column add for the FROM-SCRATCH build.
    /// Callers guarantee the running active set is a prefix of a legal
    /// (<= Q3_MAX_ACTIVE_SPARSE) endpoint, so the loader's static int32
    /// proof (overflow_report, load-time, fail-closed) covers every
    /// intermediate and the checked probe pass is provably dead. Same
    /// justification as add_base_feature; delta values and lane order
    /// are identical to add_feature, so outputs are bit-identical.
    #[inline]
    fn add_feature_proven(&mut self, network: &NetworkV3i, feature: usize) {
        debug_assert!(feature < Q3_SPARSE_INPUTS);
        let column = &network.ft_weights_t[feature * FT_SIZE..(feature + 1) * FT_SIZE];
        for (value, weight) in self.values.iter_mut().zip(column) {
            *value += i32::from(*weight);
        }
    }

    fn add_feature(
        &mut self,
        network: &NetworkV3i,
        feature: usize,
        sign: i32,
    ) -> Result<(), String> {
        debug_assert!(feature < Q3_SPARSE_INPUTS);
        let column = &network.ft_weights_t[feature * FT_SIZE..(feature + 1) * FT_SIZE];
        for index in 0..FT_SIZE {
            let delta = sign * i32::from(column[index]);
            if self.values[index].checked_add(delta).is_none() {
                return Err("v3i NNUE FT accumulator overflowed int32".to_owned());
            }
        }
        for index in 0..FT_SIZE {
            let delta = sign * i32::from(column[index]);
            self.values[index] += delta;
        }
        Ok(())
    }

    /// Fast base-column update for the detector-gated lazy cache.  The cache
    /// removes features before adding replacements, so each intermediate is a
    /// subset of a legal endpoint and the loader's int32 proof applies without
    /// repeating 256 checked-add probes for every changed column.
    #[inline]
    fn add_base_feature(&mut self, network: &NetworkV3i, feature: usize, sign: i32) {
        debug_assert!(feature < STM, "STM and appended banks are never resident here");
        debug_assert!(sign == -1 || sign == 1);
        let column = &network.ft_weights_t[feature * FT_SIZE..(feature + 1) * FT_SIZE];
        for (value, weight) in self.values.iter_mut().zip(column) {
            *value += sign * i32::from(*weight);
        }
    }

    /// Apply exact support-bit deltas from the currently reflected
    /// interdiction fields to `next`, then record `next` as current.
    fn apply_interdiction_delta(
        &mut self,
        network: &NetworkV3i,
        next: InterdictionFeatures,
    ) -> Result<(), String> {
        for (bank, base) in Q3_BANK_BASES.iter().enumerate() {
            let changed = self.interdiction.masks[bank] ^ next.masks[bank];
            let mut added = changed & next.masks[bank];
            while added != 0 {
                let slot = added.trailing_zeros() as usize;
                added &= added - 1;
                self.add_feature(network, base + slot, 1)?;
            }
            let mut removed = changed & self.interdiction.masks[bank];
            while removed != 0 {
                let slot = removed.trailing_zeros() as usize;
                removed &= removed - 1;
                self.add_feature(network, base + slot, -1)?;
            }
        }
        self.interdiction = next;
        Ok(())
    }

    /// Incremental make: base pawn/wall column delta exactly as v2, plus the
    /// exact interdiction support-bit delta between parent and child fields.
    /// STM and all eight dense inputs are handled at evaluation time (A0/A1
    /// ride on the tracked interdiction fields).
    pub fn try_make(
        &mut self,
        network: &NetworkV3i,
        parent: &State,
        action: Action,
    ) -> Result<(), String> {
        let child = parent.apply(action);
        let child_interdiction = interdiction_features(&child)?;
        match action.kind {
            ActionKind::Pawn => {
                let base = if parent.turn == 0 { P0_PAWN } else { P1_PAWN };
                let old = if parent.turn == 0 { parent.p0 } else { parent.p1 };
                self.add_feature(network, base + old as usize, -1)?;
                self.add_feature(network, base + action.pos as usize, 1)?;
            }
            ActionKind::Horizontal => {
                self.add_feature(network, H_WALLS + action.pos as usize, 1)?;
            }
            ActionKind::Vertical => {
                self.add_feature(network, V_WALLS + action.pos as usize, 1)?;
            }
        }
        self.apply_interdiction_delta(network, child_interdiction)
    }

    pub fn try_unmake(
        &mut self,
        network: &NetworkV3i,
        parent: &State,
        action: Action,
    ) -> Result<(), String> {
        let parent_interdiction = interdiction_features(parent)?;
        match action.kind {
            ActionKind::Pawn => {
                let base = if parent.turn == 0 { P0_PAWN } else { P1_PAWN };
                let old = if parent.turn == 0 { parent.p0 } else { parent.p1 };
                self.add_feature(network, base + action.pos as usize, -1)?;
                self.add_feature(network, base + old as usize, 1)?;
            }
            ActionKind::Horizontal => {
                self.add_feature(network, H_WALLS + action.pos as usize, -1)?;
            }
            ActionKind::Vertical => {
                self.add_feature(network, V_WALLS + action.pos as usize, -1)?;
            }
        }
        self.apply_interdiction_delta(network, parent_interdiction)
    }
}

impl BankInertAccumulatorV3i {
    /// Synchronize the materialized base features with `state`.  The exact
    /// sealed deltas are:
    ///
    /// - pawn position: remove the old cell column, add the new cell column;
    /// - wall placement/removal: add/remove the corresponding H/V slot column;
    /// - STM (feature 290): never resident (applied transiently by forward);
    /// - wall stocks and topology-derived scalars: dense, refreshed by caller.
    fn try_sync(&mut self, network: &NetworkV3i, state: &State) -> Result<(), String> {
        if self.reflected == *state {
            return Ok(());
        }

        let pawn_columns = usize::from(self.reflected.p0 != state.p0) * 2
            + usize::from(self.reflected.p1 != state.p1) * 2;
        let wall_columns = (self.reflected.h ^ state.h).count_ones() as usize
            + (self.reflected.v ^ state.v).count_ones() as usize;
        let delta_columns = pawn_columns + wall_columns;
        let refresh_columns =
            2 + state.h.count_ones() as usize + state.v.count_ones() as usize;
        let refresh_lane_passes = 1 + 2 * refresh_columns;

        // A cache may survive across unrelated roots.  Preserve the lazy
        // placement while avoiding a pathological larger-than-refresh delta.
        // Refresh copies the bias once and uses a check+apply pair per active
        // column; a lazy delta needs only one proved-safe lane pass per column.
        if delta_columns > refresh_lane_passes {
            self.accumulator = AccumulatorV3i::try_from_state_with_interdiction(
                network,
                state,
                InterdictionFeatures::ZERO,
            )?;
            self.reflected = *state;
            return Ok(());
        }

        self.apply_base_deltas::<false>(network, state);
        Ok(())
    }

    /// Apply a coalesced endpoint delta.  Removals precede additions, keeping
    /// every intermediate accumulator within the same conservative bound as a
    /// legal endpoint, so validated int32 lanes cannot overflow.
    ///
    /// `OMIT_HORIZONTAL_REMOVALS` is the permanent test-only mutation point
    /// used to prove the >=100k differential gate detects a wrong delta rule.
    #[inline]
    fn apply_base_deltas<const OMIT_HORIZONTAL_REMOVALS: bool>(
        &mut self,
        network: &NetworkV3i,
        state: &State,
    ) {
        let old = self.reflected;
        if old.p0 != state.p0 {
            self.accumulator
                .add_base_feature(network, P0_PAWN + old.p0 as usize, -1);
        }
        if old.p1 != state.p1 {
            self.accumulator
                .add_base_feature(network, P1_PAWN + old.p1 as usize, -1);
        }

        let mut removed_h = old.h & !state.h;
        if OMIT_HORIZONTAL_REMOVALS {
            removed_h = 0;
        }
        while removed_h != 0 {
            let slot = removed_h.trailing_zeros() as usize;
            removed_h &= removed_h - 1;
            self.accumulator
                .add_base_feature(network, H_WALLS + slot, -1);
        }
        let mut removed_v = old.v & !state.v;
        while removed_v != 0 {
            let slot = removed_v.trailing_zeros() as usize;
            removed_v &= removed_v - 1;
            self.accumulator
                .add_base_feature(network, V_WALLS + slot, -1);
        }

        if old.p0 != state.p0 {
            self.accumulator
                .add_base_feature(network, P0_PAWN + state.p0 as usize, 1);
        }
        if old.p1 != state.p1 {
            self.accumulator
                .add_base_feature(network, P1_PAWN + state.p1 as usize, 1);
        }

        let mut added_h = state.h & !old.h;
        while added_h != 0 {
            let slot = added_h.trailing_zeros() as usize;
            added_h &= added_h - 1;
            self.accumulator
                .add_base_feature(network, H_WALLS + slot, 1);
        }
        let mut added_v = state.v & !old.v;
        while added_v != 0 {
            let slot = added_v.trailing_zeros() as usize;
            added_v &= added_v - 1;
            self.accumulator
                .add_base_feature(network, V_WALLS + slot, 1);
        }
        self.reflected = *state;
    }
}

// ===========================================================================
// R1 FROZEN REFERENCE KERNELS — differential-proof only, compiled under
// #[cfg(test)] so no production binary carries them.  These are byte-for-byte
// copies of the pre-R1 kernel bodies exactly as sealed at v3i/abi-v0 commit
// 28c5c2ed (numeric kernel semantics frozen by amendment G-2, ledger
// 69feb2ac).  The r1_kernel_diff tests drive them against the optimized
// production kernel above and require BIT-EXACT equality of every
// accumulator lane and every raw output.  Do not "improve" these.
// ===========================================================================
#[cfg(test)]
impl NetworkV3i {
    /// Frozen pre-R1 `forward_raw_with_dense` (28c5c2ed), verbatim.
    fn forward_raw_with_dense_ref(
        &self,
        turn: u8,
        accumulator: &AccumulatorV3i,
        dense: [i32; Q3_DENSE_INPUTS],
    ) -> i32 {
        let mut hidden = [0i32; HIDDEN_SIZE];
        for (row, output) in hidden.iter_mut().enumerate() {
            let weights = &self.hidden_weights
                [row * (FT_SIZE + Q3_DENSE_INPUTS)..(row + 1) * (FT_SIZE + Q3_DENSE_INPUTS)];
            let mut sum = self.hidden_bias[row];
            for index in 0..FT_SIZE {
                let stm = if turn == 1 {
                    i32::from(self.ft_weights[index * Q3_SPARSE_INPUTS + STM])
                } else {
                    0
                };
                let ft = (accumulator.values[index] + stm).clamp(0, ACTIVATION_SCALE);
                sum += ft * i32::from(weights[index]);
            }
            for index in 0..Q3_DENSE_INPUTS {
                sum += dense[index] * i32::from(weights[FT_SIZE + index]);
            }
            *output = round_divide_away(sum, WEIGHT_SCALE).clamp(0, ACTIVATION_SCALE);
        }
        let mut raw = self.output_bias;
        for index in 0..HIDDEN_SIZE {
            raw += hidden[index] * i32::from(self.output_weights[index]);
        }
        raw
    }

    /// Frozen-path equivalent of `try_forward_raw` (dense assembly shared —
    /// it was not touched by R1).
    fn try_forward_raw_ref(
        &self,
        state: &State,
        accumulator: &AccumulatorV3i,
    ) -> Result<i32, String> {
        let dense = self.dense_inputs_v3i(state, accumulator)?;
        Ok(self.forward_raw_with_dense_ref(state.turn, accumulator, dense))
    }

    fn try_accumulator_ref(&self, state: &State) -> Result<AccumulatorV3i, String> {
        AccumulatorV3i::try_from_state_ref(self, state)
    }
}

#[cfg(test)]
impl AccumulatorV3i {
    /// Frozen pre-R1 `add_feature` (28c5c2ed): lane-major stride gather,
    /// verbatim.
    fn add_feature_ref(
        &mut self,
        network: &NetworkV3i,
        feature: usize,
        sign: i32,
    ) -> Result<(), String> {
        debug_assert!(feature < Q3_SPARSE_INPUTS);
        for index in 0..FT_SIZE {
            let delta = sign * i32::from(network.ft_weights[index * Q3_SPARSE_INPUTS + feature]);
            if self.values[index].checked_add(delta).is_none() {
                return Err("v3i NNUE FT accumulator overflowed int32".to_owned());
            }
        }
        for index in 0..FT_SIZE {
            let delta = sign * i32::from(network.ft_weights[index * Q3_SPARSE_INPUTS + feature]);
            self.values[index] += delta;
        }
        Ok(())
    }

    /// Frozen pre-R1 `try_from_state`, verbatim except every add routes
    /// through `add_feature_ref`.
    fn try_from_state_ref(network: &NetworkV3i, state: &State) -> Result<Self, String> {
        let interdiction = interdiction_features(state)?;
        let active_board = 2usize
            + state.h.count_ones() as usize
            + state.v.count_ones() as usize
            + interdiction.active_bits() as usize;
        if active_board + usize::from(state.turn == 1) > Q3_MAX_ACTIVE_SPARSE as usize {
            return Err(format!(
                "v3i NNUE state has {} active sparse inputs, maximum is {Q3_MAX_ACTIVE_SPARSE}",
                active_board + usize::from(state.turn == 1)
            ));
        }
        let mut values = [0i32; FT_SIZE];
        values.copy_from_slice(&network.ft_bias);
        let mut result = Self {
            values,
            interdiction: InterdictionFeatures::ZERO,
        };
        result.add_feature_ref(network, P0_PAWN + state.p0 as usize, 1)?;
        result.add_feature_ref(network, P1_PAWN + state.p1 as usize, 1)?;
        let mut walls = state.h;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            result.add_feature_ref(network, H_WALLS + slot, 1)?;
        }
        walls = state.v;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            result.add_feature_ref(network, V_WALLS + slot, 1)?;
        }
        result.apply_interdiction_delta_ref(network, interdiction)?;
        Ok(result)
    }

    /// Frozen pre-R1 `apply_interdiction_delta`, verbatim except adds route
    /// through `add_feature_ref`.
    fn apply_interdiction_delta_ref(
        &mut self,
        network: &NetworkV3i,
        next: InterdictionFeatures,
    ) -> Result<(), String> {
        for (bank, base) in Q3_BANK_BASES.iter().enumerate() {
            let changed = self.interdiction.masks[bank] ^ next.masks[bank];
            let mut added = changed & next.masks[bank];
            while added != 0 {
                let slot = added.trailing_zeros() as usize;
                added &= added - 1;
                self.add_feature_ref(network, base + slot, 1)?;
            }
            let mut removed = changed & self.interdiction.masks[bank];
            while removed != 0 {
                let slot = removed.trailing_zeros() as usize;
                removed &= removed - 1;
                self.add_feature_ref(network, base + slot, -1)?;
            }
        }
        self.interdiction = next;
        Ok(())
    }

    /// Frozen pre-R1 `try_make`, verbatim except adds route through the
    /// frozen reference kernels.
    fn try_make_ref(
        &mut self,
        network: &NetworkV3i,
        parent: &State,
        action: Action,
    ) -> Result<(), String> {
        let child = parent.apply(action);
        let child_interdiction = interdiction_features(&child)?;
        match action.kind {
            ActionKind::Pawn => {
                let base = if parent.turn == 0 { P0_PAWN } else { P1_PAWN };
                let old = if parent.turn == 0 { parent.p0 } else { parent.p1 };
                self.add_feature_ref(network, base + old as usize, -1)?;
                self.add_feature_ref(network, base + action.pos as usize, 1)?;
            }
            ActionKind::Horizontal => {
                self.add_feature_ref(network, H_WALLS + action.pos as usize, 1)?;
            }
            ActionKind::Vertical => {
                self.add_feature_ref(network, V_WALLS + action.pos as usize, 1)?;
            }
        }
        self.apply_interdiction_delta_ref(network, child_interdiction)
    }

    /// Frozen pre-R1 `try_unmake`, verbatim except adds route through the
    /// frozen reference kernels.
    fn try_unmake_ref(
        &mut self,
        network: &NetworkV3i,
        parent: &State,
        action: Action,
    ) -> Result<(), String> {
        let parent_interdiction = interdiction_features(parent)?;
        match action.kind {
            ActionKind::Pawn => {
                let base = if parent.turn == 0 { P0_PAWN } else { P1_PAWN };
                let old = if parent.turn == 0 { parent.p0 } else { parent.p1 };
                self.add_feature_ref(network, base + action.pos as usize, -1)?;
                self.add_feature_ref(network, base + old as usize, 1)?;
            }
            ActionKind::Horizontal => {
                self.add_feature_ref(network, H_WALLS + action.pos as usize, -1)?;
            }
            ActionKind::Vertical => {
                self.add_feature_ref(network, V_WALLS + action.pos as usize, -1)?;
            }
        }
        self.apply_interdiction_delta_ref(network, parent_interdiction)
    }
}

#[derive(Clone, Debug)]
struct V3iSealStateRecord {
    root_id: String,
    fnv1a64: String,
    state_text: String,
    state: State,
}

fn load_v3i_seal_state_records(path: &Path) -> Result<Vec<V3iSealStateRecord>, String> {
    let bytes = fs::read(path)
        .map_err(|error| format!("v3i seal states cannot read {}: {error}", path.display()))?;
    let text = String::from_utf8(bytes)
        .map_err(|error| format!("v3i seal states {} are not UTF-8: {error}", path.display()))?;
    let expected_headers = [
        format!("# {Q3_SEAL_STATE_SCHEMA}"),
        format!("# openings_json_sha256={Q3_SEAL_OPENINGS_SHA256}"),
        format!("# theory_openings_json_sha256={Q3_SEAL_THEORY_OPENINGS_SHA256}"),
        "# ordering=fnv1a64(root_id),root_id".to_owned(),
        "# columns=root_id\tfnv1a64_root_id\tstate".to_owned(),
    ];
    let mut lines = text.lines().enumerate();
    for expected in expected_headers {
        let (line_number, actual) = lines.next().ok_or_else(|| {
            format!(
                "v3i seal states {} missing required header {expected:?}",
                path.display()
            )
        })?;
        if actual != expected {
            return Err(format!(
                "v3i seal states {} line {} header mismatch: expected {expected:?}, got {actual:?}",
                path.display(),
                line_number + 1
            ));
        }
    }

    let mut records = Vec::with_capacity(Q3_SEAL_ROOTS);
    let mut root_ids = HashSet::with_capacity(Q3_SEAL_ROOTS);
    let mut previous: Option<(String, String)> = None;
    for (line_number, line) in lines {
        if line.is_empty() {
            return Err(format!(
                "v3i seal states {} line {} is unexpectedly blank",
                path.display(),
                line_number + 1
            ));
        }
        let mut fields = line.splitn(3, '\t');
        let root_id = fields.next().unwrap_or_default();
        let fnv_text = fields.next().ok_or_else(|| {
            format!(
                "v3i seal states {} line {} missing fnv1a64_root_id",
                path.display(),
                line_number + 1
            )
        })?;
        let state_text = fields.next().ok_or_else(|| {
            format!(
                "v3i seal states {} line {} missing state",
                path.display(),
                line_number + 1
            )
        })?;
        if state_text.contains('\t') {
            return Err(format!(
                "v3i seal states {} line {} has a tab in canonical state",
                path.display(),
                line_number + 1
            ));
        }
        validate_sha256(root_id, "seal root_id").map_err(|error| {
            format!(
                "v3i seal states {} line {} {error}",
                path.display(),
                line_number + 1
            )
        })?;
        if sha256::hex_digest(state_text.as_bytes()) != root_id {
            return Err(format!(
                "v3i seal states {} line {} root_id does not bind canonical state",
                path.display(),
                line_number + 1
            ));
        }
        let expected_fnv = format!("{:016x}", fnv1a64(root_id));
        if fnv_text != expected_fnv {
            return Err(format!(
                "v3i seal states {} line {} fnv1a64_root_id mismatch: expected {expected_fnv}, got {fnv_text}",
                path.display(),
                line_number + 1
            ));
        }
        let state = parse_state(state_text).ok_or_else(|| {
            format!(
                "v3i seal states {} line {} has invalid state",
                path.display(),
                line_number + 1
            )
        })?;
        if state.to_canonical_string() != state_text {
            return Err(format!(
                "v3i seal states {} line {} state is not canonical",
                path.display(),
                line_number + 1
            ));
        }
        if winner(&state) >= 0 {
            return Err(format!(
                "v3i seal states {} line {} is terminal",
                path.display(),
                line_number + 1
            ));
        }
        let order_key = (fnv_text.to_owned(), root_id.to_owned());
        if let Some(previous) = &previous {
            if order_key <= *previous {
                return Err(format!(
                    "v3i seal states {} line {} violates FNV/root_id ordering",
                    path.display(),
                    line_number + 1
                ));
            }
        }
        previous = Some(order_key);
        if !root_ids.insert(root_id.to_owned()) {
            return Err(format!(
                "v3i seal states {} line {} duplicates root_id {root_id}",
                path.display(),
                line_number + 1
            ));
        }
        records.push(V3iSealStateRecord {
            root_id: root_id.to_owned(),
            fnv1a64: fnv_text.to_owned(),
            state_text: state_text.to_owned(),
            state,
        });
    }
    if records.len() != Q3_SEAL_ROOTS {
        return Err(format!(
            "v3i seal states {} expected {Q3_SEAL_ROOTS} roots, found {}",
            path.display(),
            records.len()
        ));
    }
    Ok(records)
}

fn validate_manifest_header_v3i(manifest: &Json, digest: &str) -> Result<(), String> {
    if expect_string(member(manifest, "schema")?, "schema")? != Q3_MANIFEST_SCHEMA {
        return Err("unsupported v3i NNUE manifest schema".to_owned());
    }
    if expect_i64(member(manifest, "blob_version")?, "blob_version")? != i64::from(Q3_VERSION) {
        return Err("v3i NNUE manifest blob version mismatch".to_owned());
    }
    if expect_string(member(manifest, "blob_sha256")?, "blob_sha256")? != digest {
        return Err("v3i NNUE blob SHA-256 does not match manifest".to_owned());
    }
    validate_sha256(digest, "blob_sha256")?;
    if expect_string(member(manifest, "feature_convention")?, "feature_convention")?
        != Q3_FEATURE_CONVENTION
    {
        return Err("v3i NNUE manifest feature convention mismatch".to_owned());
    }
    if expect_string(
        member(manifest, "feature_schema_sha256")?,
        "feature_schema_sha256",
    )? != q3_feature_schema_sha256()
    {
        return Err("v3i NNUE manifest feature schema digest mismatch".to_owned());
    }
    if expect_string(
        member(manifest, "accumulator_decision")?,
        "accumulator_decision",
    )? != Q3_ACCUMULATOR_DECISION
    {
        return Err("v3i NNUE manifest accumulator decision statement mismatch".to_owned());
    }
    Ok(())
}

fn validate_manifest_body_v3i(
    manifest: &Json,
    dims: &[u32; 5],
    scales: &[f32; 4],
) -> Result<(), String> {
    let architecture = member(manifest, "architecture")?;
    expect_integer_array(
        member(architecture, "dims")?,
        &dims.map(i64::from),
        "architecture.dims",
    )?;
    if expect_string(
        member(architecture, "feature_transform")?,
        "architecture.feature_transform",
    )? != "sparse-binary only"
        || expect_string(member(architecture, "l2_input")?, "architecture.l2_input")?
            != "concat(clipped_ft, dense_scalars)"
        || expect_string(
            member(architecture, "hidden_activation")?,
            "architecture.hidden_activation",
        )? != "clipped_relu_[0,1]"
        || expect_string(member(architecture, "output")?, "architecture.output")?
            != "linear_centisteps (fixed-point logit * fitted cp scale)"
    {
        return Err("v3i NNUE manifest architecture mismatch".to_owned());
    }
    let target = member(manifest, "target_layout")?;
    if expect_i64(member(target, "version")?, "target_layout.version")? != 3
        || expect_string(member(target, "frame")?, "target_layout.frame")? != "side-to-move"
        || expect_string(member(target, "stored_target")?, "target_layout.stored_target")?
            != "win_probability"
        || expect_string(
            member(target, "search_score_units")?,
            "target_layout.search_score_units",
        )? != "centisteps"
        || expect_string(
            member(target, "search_score_transform")?,
            "target_layout.search_score_transform",
        )? != "sigmoid(score / logistic_scale)"
        || expect_i64(member(target, "mate_threshold")?, "target_layout.mate_threshold")? != 29_000
    {
        return Err("v3i NNUE manifest target semantics mismatch".to_owned());
    }
    if let Some(scale) = optional_member(target, "logistic_scale")? {
        if expect_number(scale, "target_layout.logistic_scale")? != f64::from(scales[3]) {
            return Err("v3i NNUE target/output scale mismatch".to_owned());
        }
    }
    let quantization = member(manifest, "quantization")?;
    if expect_string(member(quantization, "weight_dtype")?, "weight_dtype")? != "int8"
        || expect_string(member(quantization, "bias_dtype")?, "bias_dtype")? != "int32"
        || expect_string(member(quantization, "byte_order")?, "byte_order")? != "little-endian"
        || expect_number(member(quantization, "weight_scale")?, "weight_scale")? != 64.0
        || expect_number(member(quantization, "activation_scale")?, "activation_scale")? != 64.0
        || expect_number(member(quantization, "output_scale")?, "output_scale")? != 4096.0
        || expect_number(
            member(quantization, "centisteps_per_logit")?,
            "centisteps_per_logit",
        )? != f64::from(scales[3])
        || expect_string(member(quantization, "rounding")?, "rounding")?
            != "nearest_half_away_from_zero"
    {
        return Err("v3i NNUE manifest quantization mismatch".to_owned());
    }
    let weight_clip = expect_array(member(quantization, "weight_clip")?, "weight_clip")?;
    if weight_clip.len() != 2
        || expect_number(&weight_clip[0], "weight_clip[0]")? != -127.0 / 64.0
        || expect_number(&weight_clip[1], "weight_clip[1]")? != 127.0 / 64.0
    {
        return Err("v3i NNUE manifest weight clip mismatch".to_owned());
    }
    let layout = member(manifest, "feature_layout")?;
    if expect_i64(member(layout, "version")?, "feature_layout.version")? != 3
        || expect_string(
            member(layout, "feature_convention")?,
            "feature_layout.feature_convention",
        )? != Q3_FEATURE_CONVENTION
        || expect_i64(member(layout, "input_dim")?, "feature_layout.input_dim")? != 555
        || expect_i64(
            member(layout, "sparse_input_dim")?,
            "feature_layout.sparse_input_dim",
        )? != 547
        || expect_i64(
            member(layout, "scalar_input_dim")?,
            "feature_layout.scalar_input_dim",
        )? != 8
        || expect_i64(member(layout, "stm")?, "feature_layout.stm")? != 290
        || expect_number(member(layout, "wall_count_normalizer")?, "wall_count_normalizer")?
            != 10.0
        || expect_number(member(layout, "distance_normalizer")?, "distance_normalizer")? != 80.0
        || expect_number(
            member(layout, "tight_edge_normalizer")?,
            "tight_edge_normalizer",
        )? != 144.0
        || expect_number(
            member(layout, "interdiction_normalizer")?,
            "interdiction_normalizer",
        )? != 10.0
    {
        return Err("v3i NNUE manifest feature layout mismatch".to_owned());
    }
    for (key, expected) in [
        ("p0_pawn", [0, 81]),
        ("p1_pawn", [81, 162]),
        ("horizontal_walls", [162, 226]),
        ("vertical_walls", [226, 290]),
        ("B0H", [291, 355]),
        ("B0V", [355, 419]),
        ("B1H", [419, 483]),
        ("B1V", [483, 547]),
        ("feature_transform_input", [0, 547]),
        ("l2_scalar_input", [547, 555]),
        ("wall_count", [547, 549]),
        ("bfs_distance", [549, 551]),
        ("tight_edges", [551, 553]),
        ("interdiction_scalars", [553, 555]),
    ] {
        expect_integer_array(
            member(layout, key)?,
            &expected.map(i64::from),
            &format!("feature_layout.{key}"),
        )?;
    }
    let scalar_order = expect_array(member(layout, "scalar_order")?, "scalar_order")?;
    let expected_order = [
        "p0_walls",
        "p1_walls",
        "p0_bfs_distance",
        "p1_bfs_distance",
        "p0_tight_edges",
        "p1_tight_edges",
        "a0_interdiction",
        "a1_interdiction",
    ];
    if scalar_order.len() != expected_order.len()
        || scalar_order
            .iter()
            .zip(expected_order)
            .any(|(value, expected)| expect_string(value, "scalar_order") != Ok(expected))
    {
        return Err("v3i NNUE manifest scalar order mismatch".to_owned());
    }
    let dead = member(layout, "structurally_dead_indices")?;
    expect_integer_array(
        member(dead, "p0_goal_row_pawn")?,
        &[72, 81],
        "structurally_dead_indices.p0_goal_row_pawn",
    )?;
    expect_integer_array(
        member(dead, "p1_goal_row_pawn")?,
        &[81, 90],
        "structurally_dead_indices.p1_goal_row_pawn",
    )?;
    expect_string(member(dead, "note")?, "structurally_dead_indices.note")?;
    Ok(())
}

fn validate_manifest_overflow_v3i(manifest: &Json, report: OverflowReport) -> Result<(), String> {
    let overflow = member(manifest, "overflow")?;
    if expect_string(member(overflow, "proof")?, "overflow.proof")?
        != "bias + max_active*max_abs_weight (FT); bias + qmax*L1(weight) (later)"
        || expect_i64(member(overflow, "max_active_sparse")?, "max_active_sparse")?
            != Q3_MAX_ACTIVE_SPARSE
        || !expect_bool(member(overflow, "safe")?, "overflow.safe")?
    {
        return Err("v3i NNUE manifest overflow summary mismatch".to_owned());
    }
    for (name, width, bound, limit) in [
        ("ft_accumulator", "int32", report.ft, i64::from(i32::MAX)),
        (
            "hidden_accumulator",
            "int32",
            report.hidden,
            i64::from(i32::MAX),
        ),
        (
            "output_accumulator",
            "int32",
            report.output,
            i64::from(i32::MAX),
        ),
    ] {
        let row = member(overflow, name)?;
        if expect_string(member(row, "width")?, "overflow width")? != width
            || expect_i64(member(row, "bound")?, "overflow bound")? != bound
            || expect_i64(member(row, "limit")?, "overflow limit")? != limit
        {
            return Err(format!("v3i NNUE manifest {name} proof mismatch"));
        }
    }
    Ok(())
}

// ===========================================================================
// QBRNNQ04 — THE DIMS-ONLY CERTIFIED ABI BUMP.
//
// Authority: amendment G-2 (ledger :9345) froze the i32-accumulate/i16-weight
// kernel and named QBRNNQ03 [547,8,256,32,1] the OPERATIVE ABI, adding that
// "any future variant is a NEW certified ABI bump with its own seal — never a
// silent edit".  Amendment G-4 (:9419) adopted the gen-1 slate PRIMARY
// [547,8,128,32,1], FALLBACK-SMALL [547,8,64,32,1], FALLBACK-LARGE
// [547,8,256,32,1] and recorded that "PRIMARY/SMALL take a dims-only certified
// ABI bump when built".  G-14 (:10356) logged the resulting tension: the
// operative ABI was not the gen-1 architecture.  THIS SECTION IS THAT BUMP.
//
// WHAT CHANGES: exactly two header integers become load-time data instead of
// compile-time constants — dims[2] (L1, the feature-transform width) and
// dims[3] (L2, the hidden width).  Supported set: L1 in {64, 128, 256} and
// L2 in {32}.
//
// WHAT DOES NOT CHANGE — and this is the load-bearing claim of the bump:
//   * THE FEATURE MAP.  547 sparse inputs and 8 dense scalars, identical
//     index ranges, identical dense order, identical [0,64] integer grid.
//     v4 binds the SAME `Q3_FEATURE_SCHEMA_TEXT` digest and the SAME
//     `Q3_FEATURE_CONVENTION` string as QBRNNQ03, and its manifest body is
//     validated by the SAME `validate_manifest_body_v3i` function.  The v3i
//     census (164/547 never-fire, 18 impossible) and the v3i encoder bridge
//     (tools/v3i_encoder_bridge.py) therefore remain valid verbatim.
//   * THE NUMERICS.  i8 Q7.6 weights, i32 biases, i32 accumulate, clamp
//     [0,64], round-half-away-from-zero divide by 64, little-endian, the same
//     layer order (ft_w, ft_b, hidden_w, hidden_b, out_w, out_b), the same
//     -128 refusal, the same two-pass checked_add incremental update, the
//     same static overflow proof under the sealed 279-active bound.
//   * QBRNNQ02 and QBRNNQ03.  Both are untouched and still load.  v4 lives
//     ALONGSIDE them exactly as v3i lives alongside v2.
//
// HOW A READER DISTINGUISHES SHAPES: the 48-byte header is unchanged in
// layout — magic[8] | version u32 | dims[5] u32 | scales[4] f32.  A v4 blob
// carries magic `QBRNNQ04` and version 4; the shape is then read from
// dims[2] (L1) and dims[3] (L2), NOT inferred from the file length.  The
// length is a cross-check: it must equal `q4_blob_bytes(L1, L2)` exactly.
// Note that a v4 blob at (256,32) has the SAME byte length as a QBRNNQ03
// blob (149,716); the magic is what separates them, and cross-ABI loads are
// refused in both directions (tested).
//
// ACCUMULATOR WIDTH: the i32 kernel is FROZEN by G-2, so unlike v3i this is
// no longer an open decision; the v4 manifest states the frozen status.
//
// ZERO TRAINING.  No labels, no learned weights, no default-on behaviour.
// Nothing in this section is enabled unless a blob is explicitly loaded.
// ===========================================================================

const Q4_MAGIC: &[u8; 8] = b"QBRNNQ04";
const Q4_VERSION: u32 = 4;
/// UNCHANGED from QBRNNQ03 — this is a dims-only bump.
pub const Q4_SPARSE_INPUTS: usize = Q3_SPARSE_INPUTS;
/// UNCHANGED from QBRNNQ03 — this is a dims-only bump.
pub const Q4_DENSE_INPUTS: usize = Q3_DENSE_INPUTS;
/// Certified feature-transform widths (G-4 slate: SMALL, PRIMARY, LARGE).
pub const Q4_L1_ALLOWED: [usize; 7] = [64, 128, 192, 256, 320, 384, 512];
/// Certified hidden widths.  The G-4 slate fixes L2 = 32 for all three arms.
pub const Q4_L2_ALLOWED: [usize; 1] = [32];
/// Largest certified L1/L2 — bounds the fixed-size scratch buffers so the
/// dims-generic kernel allocates nothing per evaluation.
const Q4_MAX_L1: usize = 256;
const Q4_MAX_L2: usize = 32;
const Q4_MANIFEST_SCHEMA: &str = "qbr-nnue-manifest-v4";
const Q4_ACCUMULATOR_DECISION: &str = "FROZEN per amendment G-2 (ledger 69feb2ac / LEDGER:9345): the i32-accumulate / i8-Q7.6-weight kernel implemented at v3i/abi-v0 28c5c2ed is the frozen kernel. QBRNNQ04 is a DIMS-ONLY bump of that kernel (L1 from dims[2], L2 from dims[3]); numerics, feature map, and byte order are unchanged, and bit-exactness with QBRNNQ03 at (256,32) is a certified property.";
/// The sealed conservative active-feature ceiling is a property of the
/// FEATURE MAP, not of L1/L2, so it is inherited unchanged.
const Q4_MAX_ACTIVE_SPARSE: i64 = Q3_MAX_ACTIVE_SPARSE;

/// Exact payload length of a QBRNNQ04 blob at the given shape.
pub const fn q4_blob_bytes(l1: usize, l2: usize) -> usize {
    HEADER_BYTES
        + l1 * Q4_SPARSE_INPUTS          // ft weights, lane-major, i8
        + 4 * l1                          // ft bias, i32
        + l2 * (l1 + Q4_DENSE_INPUTS)     // hidden weights, i8
        + 4 * l2                          // hidden bias, i32
        + OUTPUT_SIZE * l2                // output weights, i8
        + 4 * OUTPUT_SIZE // output bias, i32
}

/// Learnable-parameter count at the given shape (the number G-4 quotes:
/// PRIMARY [547,8,128,32,1] = 74,561).
pub const fn q4_param_count(l1: usize, l2: usize) -> usize {
    l1 * Q4_SPARSE_INPUTS + l1 + l2 * (l1 + Q4_DENSE_INPUTS) + l2 + OUTPUT_SIZE * l2 + OUTPUT_SIZE
}

pub fn q4_shape_is_certified(l1: usize, l2: usize) -> bool {
    Q4_L1_ALLOWED.contains(&l1) && Q4_L2_ALLOWED.contains(&l2)
}

/// Feature-major (transposed) copy of the lane-major FT table, dims-generic.
/// Every weight VALUE is copied verbatim under the index bijection
/// `(lane, feature) -> feature * l1 + lane`.
fn transpose_ft_weights_v4(ft_weights: &[i8], l1: usize) -> Box<[i8]> {
    debug_assert_eq!(ft_weights.len(), l1 * Q4_SPARSE_INPUTS);
    let mut transposed = vec![0i8; Q4_SPARSE_INPUTS * l1].into_boxed_slice();
    for lane in 0..l1 {
        let row = &ft_weights[lane * Q4_SPARSE_INPUTS..(lane + 1) * Q4_SPARSE_INPUTS];
        for (feature, weight) in row.iter().enumerate() {
            transposed[feature * l1 + lane] = *weight;
        }
    }
    transposed
}

/// A dims-generic QBRNNQ04 network.  `l1` and `l2` come from the blob header.
#[derive(Clone, Debug)]
pub struct NetworkV4 {
    l1: usize,
    l2: usize,
    ft_weights: Box<[i8]>,
    ft_weights_t: Box<[i8]>,
    ft_bias: Box<[i32]>,
    hidden_weights: Box<[i8]>,
    hidden_bias: Box<[i32]>,
    output_weights: Box<[i8]>,
    output_bias: i32,
    centisteps_per_logit: f32,
    digest: String,
    manifest_digest: String,
    path: PathBuf,
}

/// v4 accumulator: `l1` int32 FT lanes plus the interdiction fields the lanes
/// currently reflect.  STM stays transient, exactly as in v3i.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AccumulatorV4 {
    values: Box<[i32]>,
    interdiction: InterdictionFeatures,
}

impl NetworkV4 {
    pub fn l1(&self) -> usize {
        self.l1
    }

    pub fn l2(&self) -> usize {
        self.l2
    }

    pub fn digest(&self) -> &str {
        &self.digest
    }

    pub fn manifest_digest(&self) -> &str {
        &self.manifest_digest
    }

    pub fn param_count(&self) -> usize {
        q4_param_count(self.l1, self.l2)
    }

    /// Load and fully validate a QBRNNQ04 blob and its mandatory adjacent
    /// manifest.  Gate-for-gate identical to `NetworkV3i::load` except that
    /// dims[2]/dims[3] are READ rather than compared to a constant, and are
    /// then checked against the certified shape set.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let raw = fs::read(path)
            .map_err(|error| format!("{}: cannot read NNUE blob: {error}", path.display()))?;
        if raw.len() < HEADER_BYTES {
            return Err(format!("{}: truncated NNUE header", path.display()));
        }
        if &raw[..8] != Q4_MAGIC {
            return Err(format!("{}: bad v4 NNUE magic", path.display()));
        }
        let version = read_u32(&raw, 8)?;
        if version != Q4_VERSION {
            return Err(format!(
                "{}: unsupported v4 NNUE version {version}",
                path.display()
            ));
        }
        let mut dims = [0u32; 5];
        for (index, value) in dims.iter_mut().enumerate() {
            *value = read_u32(&raw, 12 + 4 * index)?;
        }
        if dims[0] as usize != Q4_SPARSE_INPUTS || dims[1] as usize != Q4_DENSE_INPUTS {
            return Err(format!(
                "{}: v4 NNUE feature map {},{} != frozen {},{} — QBRNNQ04 is a DIMS-ONLY bump; a feature-map change needs its own certified ABI",
                path.display(),
                dims[0],
                dims[1],
                Q4_SPARSE_INPUTS,
                Q4_DENSE_INPUTS
            ));
        }
        if dims[4] as usize != OUTPUT_SIZE {
            return Err(format!(
                "{}: v4 NNUE output width {} != {OUTPUT_SIZE}",
                path.display(),
                dims[4]
            ));
        }
        let l1 = dims[2] as usize;
        let l2 = dims[3] as usize;
        if !q4_shape_is_certified(l1, l2) {
            return Err(format!(
                "{}: v4 NNUE shape L1={l1} L2={l2} is not a certified shape (L1 in {:?}, L2 in {:?})",
                path.display(),
                Q4_L1_ALLOWED,
                Q4_L2_ALLOWED
            ));
        }
        let digest = sha256::hex_digest(&raw);
        let mut manifest_name = OsString::from(path.as_os_str());
        manifest_name.push(".manifest.json");
        let manifest_path = PathBuf::from(manifest_name);
        let manifest_raw = fs::read(&manifest_path).map_err(|error| {
            format!(
                "{}: cannot read required JSON: {error}",
                manifest_path.display()
            )
        })?;
        let manifest_digest = sha256::hex_digest(&manifest_raw);
        let manifest = JsonParser::parse(&manifest_raw)
            .map_err(|error| format!("{}: invalid JSON: {error}", manifest_path.display()))?;
        validate_manifest_header_v4(&manifest, &digest)?;

        let scales = [
            read_f32(&raw, 32)?,
            read_f32(&raw, 36)?,
            read_f32(&raw, 40)?,
            read_f32(&raw, 44)?,
        ];
        if scales[0].to_bits() != 64.0f32.to_bits()
            || scales[1].to_bits() != 64.0f32.to_bits()
            || scales[2].to_bits() != 4096.0f32.to_bits()
            || !scales[3].is_finite()
            || scales[3] <= 0.0
        {
            return Err(format!(
                "{}: unsupported v4 NNUE scales {scales:?}",
                path.display()
            ));
        }
        // The feature map, quantization, target semantics and layout are
        // UNCHANGED, so the v3i body validator is reused verbatim.  If this
        // ever needs a v4-specific copy, the bump stopped being dims-only.
        validate_manifest_body_v3i(&manifest, &dims, &scales)?;

        let expected_bytes = q4_blob_bytes(l1, l2);
        if raw.len() != expected_bytes {
            return Err(format!(
                "{}: v4 NNUE payload length {} != expected {expected_bytes} for shape L1={l1} L2={l2}",
                path.display(),
                raw.len()
            ));
        }

        let mut offset = HEADER_BYTES;
        let ft_weights = read_i8_array(&raw, &mut offset, l1 * Q4_SPARSE_INPUTS)?;
        let ft_bias = read_i32_array(&raw, &mut offset, l1)?;
        let hidden_weights = read_i8_array(&raw, &mut offset, l2 * (l1 + Q4_DENSE_INPUTS))?;
        let hidden_bias = read_i32_array(&raw, &mut offset, l2)?;
        let output_weights = read_i8_array(&raw, &mut offset, OUTPUT_SIZE * l2)?;
        let output_bias = read_i32_array(&raw, &mut offset, OUTPUT_SIZE)?[0];
        debug_assert_eq!(offset, raw.len());

        for (layer, weights) in [
            ("feature-transform", ft_weights.as_ref()),
            ("hidden", hidden_weights.as_ref()),
            ("output", output_weights.as_ref()),
        ] {
            if weights.contains(&i8::MIN) {
                return Err(format!(
                    "{}: v4 {layer} weights contain forbidden -128 (Q7.6 range is -127..127)",
                    path.display()
                ));
            }
        }

        let ft_weights_t = transpose_ft_weights_v4(&ft_weights, l1);
        let network = Self {
            l1,
            l2,
            ft_weights,
            ft_weights_t,
            ft_bias,
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
            centisteps_per_logit: scales[3],
            digest,
            manifest_digest,
            path: path.to_owned(),
        };
        let overflow = network.overflow_report()?;
        validate_manifest_overflow_v3i(&manifest, overflow)?;
        eprintln!(
            "info nnue_v4_loaded path={} sha256={} dims={},{},{},{},{}",
            network.path.display(),
            network.digest,
            Q4_SPARSE_INPUTS,
            Q4_DENSE_INPUTS,
            l1,
            l2,
            OUTPUT_SIZE
        );
        Ok(network)
    }

    /// Static overflow proof, dims-generic.  Identical form to v3i: the FT
    /// bound uses the sealed conservative active-input ceiling (a property of
    /// the feature map, not of L1), and the later layers use bias + qmax*L1.
    fn overflow_report(&self) -> Result<OverflowReport, String> {
        let mut ft_max = 0i64;
        for row in 0..self.l1 {
            let weights =
                &self.ft_weights[row * Q4_SPARSE_INPUTS..(row + 1) * Q4_SPARSE_INPUTS];
            let row_max = weights
                .iter()
                .map(|value| i64::from(*value).abs())
                .max()
                .unwrap_or(0);
            let bound = i64::from(self.ft_bias[row]).abs() + Q4_MAX_ACTIVE_SPARSE * row_max;
            ft_max = ft_max.max(bound);
        }
        let stride = self.l1 + Q4_DENSE_INPUTS;
        let mut hidden_max = 0i64;
        for row in 0..self.l2 {
            let weights = &self.hidden_weights[row * stride..(row + 1) * stride];
            let l1_norm: i64 = weights.iter().map(|value| i64::from(*value).abs()).sum();
            hidden_max = hidden_max.max(
                i64::from(self.hidden_bias[row]).abs() + i64::from(ACTIVATION_SCALE) * l1_norm,
            );
        }
        let output_l1: i64 = self
            .output_weights
            .iter()
            .map(|value| i64::from(*value).abs())
            .sum();
        let output_max =
            i64::from(self.output_bias).abs() + i64::from(ACTIVATION_SCALE) * output_l1;
        if ft_max > i64::from(i32::MAX)
            || hidden_max > i64::from(i32::MAX)
            || output_max > i64::from(i32::MAX)
        {
            return Err(format!(
                "v4 NNUE static overflow proof failed: ft={ft_max}, hidden={hidden_max}, output={output_max}"
            ));
        }
        Ok(OverflowReport {
            ft: ft_max,
            hidden: hidden_max,
            output: output_max,
        })
    }

    pub fn try_accumulator(&self, state: &State) -> Result<AccumulatorV4, String> {
        AccumulatorV4::try_from_state(self, state)
    }

    /// The 555-wide integer input row.  Dimension-INDEPENDENT: it is a
    /// function of the feature map alone, so this is `NetworkV3i`'s body
    /// unchanged and is the reason the v3i census stays valid.
    pub fn quantized_input(&self, state: &State) -> Result<Vec<i32>, String> {
        let mut input = vec![0i32; Q4_SPARSE_INPUTS + Q4_DENSE_INPUTS];
        input[P0_PAWN + state.p0 as usize] = 1;
        input[P1_PAWN + state.p1 as usize] = 1;
        let mut walls = state.h;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            input[H_WALLS + slot] = 1;
        }
        walls = state.v;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            input[V_WALLS + slot] = 1;
        }
        input[STM] = i32::from(state.turn);
        let interdiction = interdiction_features(state)?;
        for (bank, base) in Q3_BANK_BASES.iter().enumerate() {
            let mut mask = interdiction.masks[bank];
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                input[base + slot] = 1;
            }
        }
        let dense = dense_inputs(state)?;
        input[Q4_SPARSE_INPUTS..Q4_SPARSE_INPUTS + DENSE_INPUTS].copy_from_slice(&dense);
        input[Q4_SPARSE_INPUTS + DENSE_INPUTS] = interdiction.a0_q;
        input[Q4_SPARSE_INPUTS + DENSE_INPUTS + 1] = interdiction.a1_q;
        Ok(input)
    }

    fn dense_inputs_v4(
        &self,
        state: &State,
        accumulator: &AccumulatorV4,
    ) -> Result<[i32; Q4_DENSE_INPUTS], String> {
        let base = dense_inputs(state)?;
        Ok([
            base[0],
            base[1],
            base[2],
            base[3],
            base[4],
            base[5],
            accumulator.interdiction.a0_q,
            accumulator.interdiction.a1_q,
        ])
    }

    pub fn try_forward_raw(
        &self,
        state: &State,
        accumulator: &AccumulatorV4,
    ) -> Result<i32, String> {
        let dense = self.dense_inputs_v4(state, accumulator)?;
        Ok(self.forward_raw_with_dense(state.turn, accumulator, dense))
    }

    /// THE DIMS-GENERIC KERNEL.
    ///
    /// This is `NetworkV3i::forward_raw_with_dense` with `FT_SIZE` replaced by
    /// `self.l1` and `HIDDEN_SIZE` by `self.l2`.  Nothing else differs:
    ///   * the STM column is hoisted once per forward and read from the
    ///     feature-major table (R1 OPT-1), turn==0 taking the same clamp with
    ///     the literal 0 added;
    ///   * each hidden row accumulates bias, then lanes 0..l1 in order, then
    ///     dense 0..8 in order — no sum is reordered;
    ///   * `round_divide_away(sum, WEIGHT_SCALE).clamp(0, ACTIVATION_SCALE)`;
    ///   * the output dot runs over l2 rows in order.
    /// At l1 = FT_SIZE and l2 = HIDDEN_SIZE every arithmetic step therefore
    /// receives bitwise-identical operands in identical order, which is the
    /// bit-exactness argument the differential harness measures.
    ///
    /// Scratch is a fixed `Q4_MAX_L1`/`Q4_MAX_L2` stack buffer sliced to the
    /// live width, so the dims-generic path allocates nothing per evaluation.
    #[inline]
    fn forward_raw_with_dense(
        &self,
        turn: u8,
        accumulator: &AccumulatorV4,
        dense: [i32; Q4_DENSE_INPUTS],
    ) -> i32 {
        let l1 = self.l1;
        let l2 = self.l2;
        let mut activation_buffer = [0i32; Q4_MAX_L1];
        let activations = &mut activation_buffer[..l1];
        if turn == 1 {
            let stm_column = &self.ft_weights_t[STM * l1..(STM + 1) * l1];
            for index in 0..l1 {
                activations[index] = (accumulator.values[index] + i32::from(stm_column[index]))
                    .clamp(0, ACTIVATION_SCALE);
            }
        } else {
            for index in 0..l1 {
                activations[index] = accumulator.values[index].clamp(0, ACTIVATION_SCALE);
            }
        }
        let stride = l1 + Q4_DENSE_INPUTS;
        let mut hidden_buffer = [0i32; Q4_MAX_L2];
        let hidden = &mut hidden_buffer[..l2];
        for (row, output) in hidden.iter_mut().enumerate() {
            let weights = &self.hidden_weights[row * stride..(row + 1) * stride];
            let mut sum = self.hidden_bias[row];
            for index in 0..l1 {
                sum += activations[index] * i32::from(weights[index]);
            }
            for index in 0..Q4_DENSE_INPUTS {
                sum += dense[index] * i32::from(weights[l1 + index]);
            }
            *output = round_divide_away(sum, WEIGHT_SCALE).clamp(0, ACTIVATION_SCALE);
        }
        let mut raw = self.output_bias;
        for index in 0..l2 {
            raw += hidden[index] * i32::from(self.output_weights[index]);
        }
        raw
    }

    pub fn output_centisteps(&self, raw: i32) -> f32 {
        (raw as f32) / (OUTPUT_SCALE as f32) * self.centisteps_per_logit
    }

    pub fn evaluate(&self, state: &State, accumulator: &AccumulatorV4) -> i32 {
        let raw = self
            .try_forward_raw(state, accumulator)
            .expect("v4 NNUE evaluation on a validated state");
        let centisteps = round_f32_away(self.output_centisteps(raw));
        centisteps.clamp(-MAX_ORDINARY_SCORE, MAX_ORDINARY_SCORE)
    }

    /// INDEPENDENT REFERENCE: a straight i64 dense matrix-multiply over the
    /// 555-wide quantized input row.  It shares NO code with the accumulator,
    /// the transposed table, or the production kernel, so agreement is
    /// evidence and not a tautology.
    pub fn reference_raw(&self, state: &State) -> Result<i32, String> {
        let input = self.quantized_input(state)?;
        let mut ft = vec![0i64; self.l1];
        for row in 0..self.l1 {
            let mut sum = i64::from(self.ft_bias[row]);
            for (column, active) in input[..Q4_SPARSE_INPUTS].iter().enumerate() {
                sum += i64::from(*active)
                    * i64::from(self.ft_weights[row * Q4_SPARSE_INPUTS + column]);
            }
            ft[row] = sum.clamp(0, i64::from(ACTIVATION_SCALE));
        }
        let stride = self.l1 + Q4_DENSE_INPUTS;
        let mut hidden = vec![0i64; self.l2];
        for row in 0..self.l2 {
            let mut sum = i64::from(self.hidden_bias[row]);
            for column in 0..self.l1 {
                sum += ft[column] * i64::from(self.hidden_weights[row * stride + column]);
            }
            for column in 0..Q4_DENSE_INPUTS {
                sum += i64::from(input[Q4_SPARSE_INPUTS + column])
                    * i64::from(self.hidden_weights[row * stride + self.l1 + column]);
            }
            let magnitude = (sum.abs() + i64::from(WEIGHT_SCALE / 2)) / i64::from(WEIGHT_SCALE);
            let rounded = if sum < 0 { -magnitude } else { magnitude };
            hidden[row] = rounded.clamp(0, i64::from(ACTIVATION_SCALE));
        }
        let mut raw = i64::from(self.output_bias);
        for column in 0..self.l2 {
            raw += hidden[column] * i64::from(self.output_weights[column]);
        }
        Ok(raw as i32)
    }

    /// Exact byte-level snapshot of the loaded weights, for round-trip proofs.
    pub fn weights_snapshot(&self) -> NetworkV4Weights {
        NetworkV4Weights {
            l1: self.l1,
            l2: self.l2,
            ft_weights: self.ft_weights.to_vec(),
            ft_bias: self.ft_bias.to_vec(),
            hidden_weights: self.hidden_weights.to_vec(),
            hidden_bias: self.hidden_bias.to_vec(),
            output_weights: self.output_weights.to_vec(),
            output_bias: self.output_bias,
            centisteps_per_logit: self.centisteps_per_logit,
        }
    }

    /// Same benchmark protocol as `Network::benchmark_reference`, on the
    /// dims-generic path.  Speed only — no strength claim is derivable.
    pub fn benchmark_reference(&self, iterations: u64) -> Result<BenchmarkReport, String> {
        if iterations == 0 {
            return Err("NNUE benchmark iterations must be positive".to_owned());
        }
        let parent = parse_state(
            "p0=g8;p1=d8;w0=0;w1=1;h=g1,a2,d2,f2,h2,f4,a5,c7,h8;v=f1,b2,g3,h3,c4,b5,a6,e6,f6,e8;t=1",
        )
        .expect("frozen one-wall benchmark state");
        let mut legal = MoveList::new();
        legal_actions(&parent, &mut legal);
        let action = (0..legal.len())
            .map(|index| legal.get(index))
            .find(|action| action.kind == ActionKind::Pawn)
            .expect("benchmark state has a pawn move");
        let child = parent.apply(action);
        let mut accumulator = self.try_accumulator(&parent)?;
        let child_accumulator = self.try_accumulator(&child)?;
        let child_dense = self.dense_inputs_v4(&child, &child_accumulator)?;
        let warmups = 1_000u64.min(iterations.max(1));
        let mut checksum = 0i64;
        for _ in 0..warmups {
            checksum = checksum.wrapping_add(i64::from(black_box(
                self.try_forward_raw(black_box(&parent), black_box(&accumulator))?,
            )));
        }

        let started = Instant::now();
        for _ in 0..iterations {
            checksum = checksum.wrapping_add(i64::from(black_box(self.forward_raw_with_dense(
                black_box(child.turn),
                black_box(&child_accumulator),
                black_box(child_dense),
            ))));
        }
        let forward_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        for _ in 0..iterations {
            let dense = black_box(dense_inputs(black_box(&child))?);
            checksum = checksum.wrapping_add(i64::from(dense[2]));
        }
        let dense_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        for _ in 0..iterations {
            accumulator.try_make(self, &parent, action)?;
            black_box(&accumulator);
            accumulator.try_unmake(self, &parent, action)?;
        }
        let sparse_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        for _ in 0..iterations {
            accumulator.try_make(self, &parent, action)?;
            checksum = checksum.wrapping_add(i64::from(black_box(
                self.try_forward_raw(black_box(&child), black_box(&accumulator))?,
            )));
            accumulator.try_unmake(self, &parent, action)?;
        }
        let incremental_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        for _ in 0..iterations {
            let rebuilt = self.try_accumulator(black_box(&child))?;
            checksum = checksum.wrapping_add(i64::from(black_box(
                self.try_forward_raw(black_box(&child), black_box(&rebuilt))?,
            )));
        }
        let full_seconds = started.elapsed().as_secs_f64();
        let count = iterations as f64;

        Ok(BenchmarkReport {
            iterations,
            position: parent.to_canonical_string(),
            active_board_features: 2 + parent.h.count_ones() + parent.v.count_ones(),
            forward_only_evals_per_second: count / forward_seconds,
            dense_refreshes_per_second: count / dense_seconds,
            sparse_updates_per_second: (2.0 * count) / sparse_seconds,
            incremental_evals_per_second: count / incremental_seconds,
            full_refresh_evals_per_second: count / full_seconds,
            forward_only_ns: forward_seconds * 1e9 / count,
            dense_refresh_ns: dense_seconds * 1e9 / count,
            sparse_update_ns: sparse_seconds * 1e9 / (2.0 * count),
            incremental_total_ns: incremental_seconds * 1e9 / count,
            full_refresh_total_ns: full_seconds * 1e9 / count,
            checksum,
        })
    }
}

impl AccumulatorV4 {
    fn try_from_state(network: &NetworkV4, state: &State) -> Result<Self, String> {
        let interdiction = interdiction_features(state)?;
        let active_board = 2usize
            + state.h.count_ones() as usize
            + state.v.count_ones() as usize
            + interdiction.active_bits() as usize;
        if active_board + usize::from(state.turn == 1) > Q4_MAX_ACTIVE_SPARSE as usize {
            return Err(format!(
                "v4 NNUE state has {} active sparse inputs, maximum is {Q4_MAX_ACTIVE_SPARSE}",
                active_board + usize::from(state.turn == 1)
            ));
        }
        let mut result = Self {
            values: network.ft_bias.to_vec().into_boxed_slice(),
            interdiction: InterdictionFeatures::ZERO,
        };
        result.add_feature(network, P0_PAWN + state.p0 as usize, 1)?;
        result.add_feature(network, P1_PAWN + state.p1 as usize, 1)?;
        let mut walls = state.h;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            result.add_feature(network, H_WALLS + slot, 1)?;
        }
        walls = state.v;
        while walls != 0 {
            let slot = walls.trailing_zeros() as usize;
            walls &= walls - 1;
            result.add_feature(network, V_WALLS + slot, 1)?;
        }
        result.apply_interdiction_delta(network, interdiction)?;
        Ok(result)
    }

    /// Dims-generic `add_feature`: the frozen two-pass structure verbatim
    /// (checked_add validation over ALL lanes, then apply), reading one
    /// contiguous `l1`-byte column of the feature-major table.
    #[inline]
    fn add_feature(
        &mut self,
        network: &NetworkV4,
        feature: usize,
        sign: i32,
    ) -> Result<(), String> {
        debug_assert!(feature < Q4_SPARSE_INPUTS);
        let l1 = network.l1;
        let column = &network.ft_weights_t[feature * l1..(feature + 1) * l1];
        for index in 0..l1 {
            let delta = sign * i32::from(column[index]);
            if self.values[index].checked_add(delta).is_none() {
                return Err("v4 NNUE FT accumulator overflowed int32".to_owned());
            }
        }
        for index in 0..l1 {
            let delta = sign * i32::from(column[index]);
            self.values[index] += delta;
        }
        Ok(())
    }

    fn apply_interdiction_delta(
        &mut self,
        network: &NetworkV4,
        next: InterdictionFeatures,
    ) -> Result<(), String> {
        for (bank, base) in Q3_BANK_BASES.iter().enumerate() {
            let changed = self.interdiction.masks[bank] ^ next.masks[bank];
            let mut added = changed & next.masks[bank];
            while added != 0 {
                let slot = added.trailing_zeros() as usize;
                added &= added - 1;
                self.add_feature(network, base + slot, 1)?;
            }
            let mut removed = changed & self.interdiction.masks[bank];
            while removed != 0 {
                let slot = removed.trailing_zeros() as usize;
                removed &= removed - 1;
                self.add_feature(network, base + slot, -1)?;
            }
        }
        self.interdiction = next;
        Ok(())
    }

    pub fn try_make(
        &mut self,
        network: &NetworkV4,
        parent: &State,
        action: Action,
    ) -> Result<(), String> {
        let child = parent.apply(action);
        let child_interdiction = interdiction_features(&child)?;
        match action.kind {
            ActionKind::Pawn => {
                let base = if parent.turn == 0 { P0_PAWN } else { P1_PAWN };
                let old = if parent.turn == 0 { parent.p0 } else { parent.p1 };
                self.add_feature(network, base + old as usize, -1)?;
                self.add_feature(network, base + action.pos as usize, 1)?;
            }
            ActionKind::Horizontal => {
                self.add_feature(network, H_WALLS + action.pos as usize, 1)?;
            }
            ActionKind::Vertical => {
                self.add_feature(network, V_WALLS + action.pos as usize, 1)?;
            }
        }
        self.apply_interdiction_delta(network, child_interdiction)
    }

    pub fn try_unmake(
        &mut self,
        network: &NetworkV4,
        parent: &State,
        action: Action,
    ) -> Result<(), String> {
        let parent_interdiction = interdiction_features(parent)?;
        match action.kind {
            ActionKind::Pawn => {
                let base = if parent.turn == 0 { P0_PAWN } else { P1_PAWN };
                let old = if parent.turn == 0 { parent.p0 } else { parent.p1 };
                self.add_feature(network, base + action.pos as usize, -1)?;
                self.add_feature(network, base + old as usize, 1)?;
            }
            ActionKind::Horizontal => {
                self.add_feature(network, H_WALLS + action.pos as usize, -1)?;
            }
            ActionKind::Vertical => {
                self.add_feature(network, V_WALLS + action.pos as usize, -1)?;
            }
        }
        self.apply_interdiction_delta(network, parent_interdiction)
    }

    pub fn lanes(&self) -> &[i32] {
        &self.values
    }
}

fn validate_manifest_header_v4(manifest: &Json, digest: &str) -> Result<(), String> {
    if expect_string(member(manifest, "schema")?, "schema")? != Q4_MANIFEST_SCHEMA {
        return Err("unsupported v4 NNUE manifest schema".to_owned());
    }
    if expect_i64(member(manifest, "blob_version")?, "blob_version")? != i64::from(Q4_VERSION) {
        return Err("v4 NNUE manifest blob version mismatch".to_owned());
    }
    if expect_string(member(manifest, "blob_sha256")?, "blob_sha256")? != digest {
        return Err("v4 NNUE blob SHA-256 does not match manifest".to_owned());
    }
    validate_sha256(digest, "blob_sha256")?;
    // The feature convention and schema digest are the QBRNNQ03 ones,
    // UNCHANGED — a v4 manifest that quotes anything else is refused.
    if expect_string(member(manifest, "feature_convention")?, "feature_convention")?
        != Q3_FEATURE_CONVENTION
    {
        return Err("v4 NNUE manifest feature convention mismatch".to_owned());
    }
    if expect_string(
        member(manifest, "feature_schema_sha256")?,
        "feature_schema_sha256",
    )? != q3_feature_schema_sha256()
    {
        return Err("v4 NNUE manifest feature schema digest mismatch".to_owned());
    }
    if expect_string(
        member(manifest, "accumulator_decision")?,
        "accumulator_decision",
    )? != Q4_ACCUMULATOR_DECISION
    {
        return Err("v4 NNUE manifest accumulator decision statement mismatch".to_owned());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// QBRNNQ04 WRITER — needed for the round-trip integrity certification.
// RESULT-BLIND: weights are produced by a deterministic PRNG from an explicit
// seed.  These are NOT trained weights, carry no labels, and license no
// strength claim; they exist so the loader can be proven to return exactly
// what the writer wrote.
// ---------------------------------------------------------------------------
#[derive(Clone, Debug, PartialEq)]
pub struct NetworkV4Weights {
    pub l1: usize,
    pub l2: usize,
    pub ft_weights: Vec<i8>,
    pub ft_bias: Vec<i32>,
    pub hidden_weights: Vec<i8>,
    pub hidden_bias: Vec<i32>,
    pub output_weights: Vec<i8>,
    pub output_bias: i32,
    pub centisteps_per_logit: f32,
}

/// splitmix64 — deterministic, dependency-free.
fn q4_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl NetworkV4Weights {
    /// Deterministic, result-blind synthetic weights at the given shape.
    /// Magnitudes are held inside the ranges the sealed v3i synthetic fixture
    /// uses (|w| <= 31, |bias| <= 512) so the static overflow proof holds at
    /// every certified shape.
    pub fn deterministic(l1: usize, l2: usize, seed: u64) -> Self {
        let mut rng = seed;
        let weight = |rng: &mut u64| ((q4_splitmix64(rng) % 63) as i32 - 31) as i8;
        let ft_weights: Vec<i8> = (0..l1 * Q4_SPARSE_INPUTS).map(|_| weight(&mut rng)).collect();
        let ft_bias: Vec<i32> = (0..l1)
            .map(|_| (q4_splitmix64(&mut rng) % 1025) as i32 - 512)
            .collect();
        let hidden_weights: Vec<i8> = (0..l2 * (l1 + Q4_DENSE_INPUTS))
            .map(|_| weight(&mut rng))
            .collect();
        let hidden_bias: Vec<i32> = (0..l2)
            .map(|_| (q4_splitmix64(&mut rng) % 1025) as i32 - 512)
            .collect();
        let output_weights: Vec<i8> = (0..OUTPUT_SIZE * l2).map(|_| weight(&mut rng)).collect();
        let output_bias = (q4_splitmix64(&mut rng) % 1025) as i32 - 512;
        Self {
            l1,
            l2,
            ft_weights,
            ft_bias,
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
            centisteps_per_logit: 300.0,
        }
    }

    /// Serialize to the QBRNNQ04 blob byte layout.
    pub fn to_blob(&self) -> Vec<u8> {
        let mut blob = Vec::with_capacity(q4_blob_bytes(self.l1, self.l2));
        blob.extend_from_slice(Q4_MAGIC);
        blob.extend_from_slice(&Q4_VERSION.to_le_bytes());
        for dim in [
            Q4_SPARSE_INPUTS as u32,
            Q4_DENSE_INPUTS as u32,
            self.l1 as u32,
            self.l2 as u32,
            OUTPUT_SIZE as u32,
        ] {
            blob.extend_from_slice(&dim.to_le_bytes());
        }
        for scale in [
            WEIGHT_SCALE as f32,
            ACTIVATION_SCALE as f32,
            OUTPUT_SCALE as f32,
            self.centisteps_per_logit,
        ] {
            blob.extend_from_slice(&scale.to_le_bytes());
        }
        debug_assert_eq!(blob.len(), HEADER_BYTES);
        for value in &self.ft_weights {
            blob.push(*value as u8);
        }
        for value in &self.ft_bias {
            blob.extend_from_slice(&value.to_le_bytes());
        }
        for value in &self.hidden_weights {
            blob.push(*value as u8);
        }
        for value in &self.hidden_bias {
            blob.extend_from_slice(&value.to_le_bytes());
        }
        for value in &self.output_weights {
            blob.push(*value as u8);
        }
        blob.extend_from_slice(&self.output_bias.to_le_bytes());
        debug_assert_eq!(blob.len(), q4_blob_bytes(self.l1, self.l2));
        blob
    }

    fn overflow_bounds(&self) -> (i64, i64, i64) {
        let mut ft_max = 0i64;
        for row in 0..self.l1 {
            let weights =
                &self.ft_weights[row * Q4_SPARSE_INPUTS..(row + 1) * Q4_SPARSE_INPUTS];
            let row_max = weights
                .iter()
                .map(|value| i64::from(*value).abs())
                .max()
                .unwrap_or(0);
            ft_max = ft_max.max(i64::from(self.ft_bias[row]).abs() + Q4_MAX_ACTIVE_SPARSE * row_max);
        }
        let stride = self.l1 + Q4_DENSE_INPUTS;
        let mut hidden_max = 0i64;
        for row in 0..self.l2 {
            let weights = &self.hidden_weights[row * stride..(row + 1) * stride];
            let norm: i64 = weights.iter().map(|value| i64::from(*value).abs()).sum();
            hidden_max = hidden_max
                .max(i64::from(self.hidden_bias[row]).abs() + i64::from(ACTIVATION_SCALE) * norm);
        }
        let output_norm: i64 = self
            .output_weights
            .iter()
            .map(|value| i64::from(*value).abs())
            .sum();
        let output_max =
            i64::from(self.output_bias).abs() + i64::from(ACTIVATION_SCALE) * output_norm;
        (ft_max, hidden_max, output_max)
    }

    /// The adjacent manifest the loader requires.  Every field except
    /// `architecture.dims`, `schema`, `blob_version`, `blob_sha256` and
    /// `accumulator_decision` is byte-identical to the sealed v3i manifest —
    /// the visible proof that the feature map did not move.
    pub fn manifest_json(&self, blob_digest: &str, seed: u64) -> String {
        let (ft, hidden, output) = self.overflow_bounds();
        let logit = f64::from(self.centisteps_per_logit);
        format!(
            r#"{{
  "accumulator_decision": {decision},
  "architecture": {{
    "dims": [547, 8, {l1}, {l2}, 1],
    "feature_transform": "sparse-binary only",
    "hidden_activation": "clipped_relu_[0,1]",
    "l2_input": "concat(clipped_ft, dense_scalars)",
    "output": "linear_centisteps (fixed-point logit * fitted cp scale)"
  }},
  "artifact": {{
    "kind": "result-blind-random-nnue-v4-abi-certification",
    "prng": {{ "algorithm": "splitmix64-v1", "seed_u64_hex": "0x{seed:016x}" }},
    "result_blind": true,
    "trained": false,
    "weights": {{ "bias_i32_range": [-512, 512], "q7_6_i8_range": [-31, 31] }}
  }},
  "blob_sha256": "{blob_digest}",
  "blob_version": 4,
  "feature_convention": "{convention}",
  "feature_layout": {{
    "B0H": [291, 355],
    "B0V": [355, 419],
    "B1H": [419, 483],
    "B1V": [483, 547],
    "bfs_distance": [549, 551],
    "distance_normalizer": 80.0,
    "feature_convention": "{convention}",
    "feature_transform_input": [0, 547],
    "horizontal_walls": [162, 226],
    "input_dim": 555,
    "interdiction_normalizer": 10.0,
    "interdiction_scalars": [553, 555],
    "l2_scalar_input": [547, 555],
    "p0_pawn": [0, 81],
    "p1_pawn": [81, 162],
    "scalar_input_dim": 8,
    "scalar_order": [
      "p0_walls", "p1_walls", "p0_bfs_distance", "p1_bfs_distance",
      "p0_tight_edges", "p1_tight_edges", "a0_interdiction", "a1_interdiction"
    ],
    "sparse_input_dim": 547,
    "stm": 290,
    "structurally_dead_indices": {{
      "note": "goal-row pawn bits are terminal-only; sealed law keeps them IN the layout",
      "p0_goal_row_pawn": [72, 81],
      "p1_goal_row_pawn": [81, 90]
    }},
    "tight_edge_normalizer": 144.0,
    "tight_edges": [551, 553],
    "version": 3,
    "vertical_walls": [226, 290],
    "wall_count": [547, 549],
    "wall_count_normalizer": 10.0
  }},
  "feature_schema_sha256": "{schema_digest}",
  "overflow": {{
    "ft_accumulator": {{ "bound": {ft}, "limit": 2147483647, "width": "int32" }},
    "hidden_accumulator": {{ "bound": {hidden}, "limit": 2147483647, "width": "int32" }},
    "max_active_sparse": 279,
    "output_accumulator": {{ "bound": {output}, "limit": 2147483647, "width": "int32" }},
    "proof": "bias + max_active*max_abs_weight (FT); bias + qmax*L1(weight) (later)",
    "safe": true
  }},
  "quantization": {{
    "activation_scale": 64.0,
    "bias_dtype": "int32",
    "byte_order": "little-endian",
    "centisteps_per_logit": {logit:?},
    "output_scale": 4096.0,
    "rounding": "nearest_half_away_from_zero",
    "weight_clip": [-1.984375, 1.984375],
    "weight_dtype": "int8",
    "weight_scale": 64.0
  }},
  "schema": "{manifest_schema}",
  "target_layout": {{
    "frame": "side-to-move",
    "logistic_scale": {logit:?},
    "mate_threshold": 29000,
    "search_score_transform": "sigmoid(score / logistic_scale)",
    "search_score_units": "centisteps",
    "stored_target": "win_probability",
    "version": 3
  }}
}}
"#,
            decision = {
                let mut escaped = String::new();
                push_json_string(&mut escaped, Q4_ACCUMULATOR_DECISION);
                escaped
            },
            l1 = self.l1,
            l2 = self.l2,
            convention = Q3_FEATURE_CONVENTION,
            schema_digest = q3_feature_schema_sha256(),
            manifest_schema = Q4_MANIFEST_SCHEMA,
        )
    }

    /// Write blob + adjacent manifest.  Returns the blob SHA-256.
    pub fn write(&self, path: &Path, seed: u64) -> Result<String, String> {
        let blob = self.to_blob();
        let digest = sha256::hex_digest(&blob);
        fs::write(path, &blob)
            .map_err(|error| format!("{}: cannot write v4 blob: {error}", path.display()))?;
        let mut manifest_name = OsString::from(path.as_os_str());
        manifest_name.push(".manifest.json");
        let manifest_path = PathBuf::from(manifest_name);
        fs::write(&manifest_path, self.manifest_json(&digest, seed)).map_err(|error| {
            format!(
                "{}: cannot write v4 manifest: {error}",
                manifest_path.display()
            )
        })?;
        Ok(digest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{legal_actions, MoveList};
    use crate::state::winner;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn deterministic_network() -> Network {
        let mut ft_weights = vec![0i8; FT_SIZE * SPARSE_INPUTS];
        for row in 0..FT_SIZE {
            for column in 0..SPARSE_INPUTS {
                ft_weights[row * SPARSE_INPUTS + column] = ((row * 7 + column * 3) % 7) as i8 - 3;
            }
        }
        let mut hidden_weights = vec![0i8; HIDDEN_SIZE * (FT_SIZE + DENSE_INPUTS)];
        for (index, value) in hidden_weights.iter_mut().enumerate() {
            *value = (index % 5) as i8 - 2;
        }
        let output_weights: Vec<i8> = (0..HIDDEN_SIZE).map(|index| (index % 5) as i8 - 2).collect();
        Network {
            ft_weights: ft_weights.into_boxed_slice(),
            ft_bias: vec![0; FT_SIZE].into_boxed_slice(),
            hidden_weights: hidden_weights.into_boxed_slice(),
            hidden_bias: vec![0; HIDDEN_SIZE].into_boxed_slice(),
            output_weights: output_weights.into_boxed_slice(),
            output_bias: 0,
            centisteps_per_logit: 300.0,
            digest: "test".to_owned(),
            manifest_digest: "test-manifest".to_owned(),
            checkpoint_digest: None,
            path: PathBuf::from("test.qnn"),
        }
    }

    fn independent_reference_raw(network: &Network, state: &State) -> i32 {
        let input = network.quantized_input(state).unwrap();
        let mut ft = [0i64; FT_SIZE];
        for row in 0..FT_SIZE {
            let mut sum = i64::from(network.ft_bias[row]);
            for (column, active) in input[..SPARSE_INPUTS].iter().enumerate() {
                sum += i64::from(*active)
                    * i64::from(network.ft_weights[row * SPARSE_INPUTS + column]);
            }
            ft[row] = sum.clamp(0, i64::from(ACTIVATION_SCALE));
        }
        let mut hidden = [0i64; HIDDEN_SIZE];
        for row in 0..HIDDEN_SIZE {
            let mut sum = i64::from(network.hidden_bias[row]);
            for column in 0..FT_SIZE {
                sum += ft[column]
                    * i64::from(
                        network.hidden_weights[row * (FT_SIZE + DENSE_INPUTS) + column],
                    );
            }
            for column in 0..DENSE_INPUTS {
                sum += i64::from(input[SPARSE_INPUTS + column])
                    * i64::from(
                        network.hidden_weights
                            [row * (FT_SIZE + DENSE_INPUTS) + FT_SIZE + column],
                    );
            }
            let magnitude = (sum.abs() + i64::from(WEIGHT_SCALE / 2))
                / i64::from(WEIGHT_SCALE);
            let rounded = if sum < 0 { -magnitude } else { magnitude };
            hidden[row] = rounded.clamp(0, i64::from(ACTIVATION_SCALE));
        }
        let mut raw = i64::from(network.output_bias);
        for column in 0..HIDDEN_SIZE {
            raw += hidden[column] * i64::from(network.output_weights[column]);
        }
        raw as i32
    }

    #[test]
    fn sealed_random_v2_blob_matches_all_100_integer_fixtures() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let seal_dir = repo_root.join("results").join("nnue_v2_seal");
        let blob = seal_dir.join("nnue_v2_seal.qnn");
        let fixtures = seal_dir.join("fixtures.json");
        let raw_fixture = fs::read_to_string(&fixtures).unwrap();
        assert!(!raw_fixture.contains("\"output_centisteps\""));
        assert!(!raw_fixture.contains("\"output_centisteps_rounded\""));
        let network = Network::load(&blob).unwrap();
        let report = network.check_expectations(&fixtures).unwrap();
        assert_eq!(report.count, SEAL_FIXTURES);
        assert_eq!(report.input_mismatches, 0);
        assert_eq!(report.raw_mismatches, 0);
        assert_eq!(report.rounded_mismatches, 0);
        assert_eq!(report.max_abs_centistep_deviation, 0.0);
    }

    #[test]
    fn quantized_forward_parity_is_exact_on_100_positions() {
        let network = deterministic_network();
        let mut state = start_state();
        let mut seed = 0xbb67_ae85_84ca_a73bu64;
        for fixture in 0..100 {
            let accumulator = network.try_accumulator(&state).unwrap();
            assert_eq!(
                network.try_forward_raw(&state, &accumulator).unwrap(),
                independent_reference_raw(&network, &state),
                "raw integer mismatch on fixture {fixture}: {}",
                state.to_canonical_string(),
            );
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            state = state.apply(moves.get(seed as usize % moves.len()));
            if winner(&state) >= 0 || fixture % 25 == 24 {
                state = start_state();
            }
        }
    }

    #[test]
    fn incremental_accumulator_matches_from_scratch_for_1000_make_unmakes() {
        let network = deterministic_network();
        let mut state = start_state();
        let mut accumulator = network.try_accumulator(&state).unwrap();
        let mut seed = 0x6a09_e667_f3bc_c909u64;
        for transition in 0..1_000 {
            if winner(&state) >= 0 {
                state = start_state();
                accumulator = network.try_accumulator(&state).unwrap();
            }
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            assert!(moves.len() > 0);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let action = moves.get(seed as usize % moves.len());
            let parent = state;
            let before = accumulator.clone();
            accumulator.make(&network, &parent, action);
            let child = parent.apply(action);
            assert_eq!(
                accumulator,
                network.try_accumulator(&child).unwrap(),
                "incremental mismatch after transition {transition}"
            );
            accumulator.unmake(&network, &parent, action);
            assert_eq!(
                accumulator, before,
                "unmake mismatch after transition {transition}"
            );
            accumulator.make(&network, &parent, action);
            state = child;
        }
    }

    #[test]
    fn dense_feature_quantization_matches_binding_layout() {
        let network = deterministic_network();
        let input = network.quantized_input(&start_state()).unwrap();
        assert_eq!(input.len(), 297);
        assert_eq!(input.iter().take(291).sum::<i32>(), 2);
        assert_eq!(&input[291..], &[64, 64, 6, 6, 4, 4]);
    }

    #[test]
    fn signed_rounding_is_half_away() {
        assert_eq!(round_divide_away(31, 64), 0);
        assert_eq!(round_divide_away(32, 64), 1);
        assert_eq!(round_divide_away(-31, 64), 0);
        assert_eq!(round_divide_away(-32, 64), -1);
        assert_eq!(round_f32_away(2.5), 3);
        assert_eq!(round_f32_away(-2.5), -3);
    }

    #[test]
    fn integrated_output_stays_outside_the_mate_band() {
        let state = start_state();
        let positive = Network::constant_for_test(i32::MAX);
        let accumulator = positive.try_accumulator(&state).unwrap();
        assert_eq!(positive.evaluate(&state, &accumulator), MAX_ORDINARY_SCORE);

        let negative = Network::constant_for_test(-i32::MAX);
        let accumulator = negative.try_accumulator(&state).unwrap();
        assert_eq!(negative.evaluate(&state, &accumulator), -MAX_ORDINARY_SCORE);
    }

    #[test]
    fn strict_json_parser_rejects_duplicates_and_trailing_data() {
        assert!(JsonParser::parse(br#"{"a":1,"a":2}"#).is_err());
        assert!(JsonParser::parse(br#"[1] x"#).is_err());
        assert_eq!(
            JsonParser::parse(br#""\ud83d\ude00""#).unwrap(),
            Json::String("😀".to_owned())
        );
    }

    fn temporary_stem() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "qbr-nnue-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn write_zero_blob(path: &Path, corrupt_digest: bool) {
        let mut blob = Vec::with_capacity(84_116);
        blob.extend_from_slice(MAGIC);
        blob.extend_from_slice(&VERSION.to_le_bytes());
        for dim in DIMS {
            blob.extend_from_slice(&dim.to_le_bytes());
        }
        for scale in [64.0f32, 64.0, 4096.0, 300.0] {
            blob.extend_from_slice(&scale.to_le_bytes());
        }
        blob.resize(84_116, 0);
        fs::write(path, &blob).unwrap();
        let digest = if corrupt_digest {
            "0".repeat(64)
        } else {
            sha256::hex_digest(&blob)
        };
        let manifest = format!(
            r#"{{
  "schema":"qbr-nnue-manifest-v2","blob_version":2,"blob_sha256":"{digest}",
  "feature_convention":"qbr-nnue-sparse-l2-scalars-v2",
  "feature_layout":{{"version":2,"feature_convention":"qbr-nnue-sparse-l2-scalars-v2","input_dim":297,"sparse_input_dim":291,"scalar_input_dim":6,"p0_pawn":[0,81],"p1_pawn":[81,162],"horizontal_walls":[162,226],"vertical_walls":[226,290],"stm":290,"feature_transform_input":[0,291],"l2_scalar_input":[291,297],"scalar_order":["p0_walls","p1_walls","p0_bfs_distance","p1_bfs_distance","p0_tight_edges","p1_tight_edges"],"wall_count":[291,293],"bfs_distance":[293,295],"tight_edges":[295,297],"wall_count_normalizer":10.0,"distance_normalizer":80.0,"tight_edge_normalizer":144.0}},
  "target_layout":{{"version":3,"frame":"side-to-move","stored_target":"win_probability","search_score_units":"centisteps","search_score_transform":"sigmoid(score / logistic_scale)","mate_threshold":29000,"logistic_scale":300.0}},
  "architecture":{{"dims":[291,6,256,32,1],"feature_transform":"sparse-binary only","l2_input":"concat(clipped_ft, dense_scalars)","hidden_activation":"clipped_relu_[0,1]","output":"linear_centisteps (fixed-point logit * fitted cp scale)"}},
  "quantization":{{"weight_dtype":"int8","bias_dtype":"int32","weight_scale":64.0,"activation_scale":64.0,"output_scale":4096.0,"centisteps_per_logit":300.0,"weight_clip":[-1.984375,1.984375],"rounding":"nearest_half_away_from_zero"}},
  "overflow":{{"proof":"bias + max_active*max_abs_weight (FT); bias + qmax*L1(weight) (later)","max_active_sparse":23,"ft_accumulator":{{"width":"int16","bound":0,"limit":32767}},"hidden_accumulator":{{"width":"int32","bound":0,"limit":2147483647}},"output_accumulator":{{"width":"int32","bound":0,"limit":2147483647}},"safe":true}}
}}"#
        );
        fs::write(format!("{}.manifest.json", path.display()), manifest).unwrap();
    }

    fn rebind_test_manifest(path: &Path) {
        let blob = fs::read(path).unwrap();
        let manifest_path = format!("{}.manifest.json", path.display());
        let mut manifest = fs::read_to_string(&manifest_path).unwrap();
        let marker = "\"blob_sha256\":\"";
        let digest_start = manifest.find(marker).unwrap() + marker.len();
        manifest.replace_range(
            digest_start..digest_start + 64,
            &sha256::hex_digest(&blob),
        );
        fs::write(manifest_path, manifest).unwrap();
    }

    fn mutate_test_blob(path: &Path, mutate: impl FnOnce(&mut Vec<u8>)) {
        write_zero_blob(path, false);
        let mut blob = fs::read(path).unwrap();
        mutate(&mut blob);
        fs::write(path, blob).unwrap();
        rebind_test_manifest(path);
    }

    #[test]
    fn loader_validates_manifest_hash_and_exact_payload() {
        let path = temporary_stem().with_extension("qnn");
        write_zero_blob(&path, false);
        let loaded = Network::load(&path).unwrap();
        assert_eq!(
            loaded
                .try_forward_raw(
                    &start_state(),
                    &loaded.try_accumulator(&start_state()).unwrap(),
                )
                .unwrap(),
            0,
        );

        write_zero_blob(&path, true);
        assert!(Network::load(&path).unwrap_err().contains("SHA-256"));

        mutate_test_blob(&path, |blob| blob.push(0));
        assert!(Network::load(&path).unwrap_err().contains("payload length"));

        mutate_test_blob(&path, |blob| blob[0] ^= 1);
        assert!(Network::load(&path).unwrap_err().contains("bad NNUE magic"));

        mutate_test_blob(&path, |blob| blob[8..12].copy_from_slice(&3u32.to_le_bytes()));
        assert!(Network::load(&path).unwrap_err().contains("unsupported NNUE version"));

        mutate_test_blob(&path, |blob| blob[12..16].copy_from_slice(&290u32.to_le_bytes()));
        assert!(Network::load(&path)
            .unwrap_err()
            .contains("unsupported NNUE dimensions"));

        mutate_test_blob(&path, |blob| blob[32..36].copy_from_slice(&65.0f32.to_le_bytes()));
        assert!(Network::load(&path).unwrap_err().contains("unsupported NNUE scales"));

        mutate_test_blob(&path, |blob| blob[HEADER_BYTES] = 0x80);
        assert!(Network::load(&path).unwrap_err().contains("forbidden -128"));

        mutate_test_blob(&path, |blob| {
            let bias = HEADER_BYTES + FT_SIZE * SPARSE_INPUTS;
            blob[bias..bias + 4].copy_from_slice(&i32::MAX.to_le_bytes());
        });
        assert!(Network::load(&path)
            .unwrap_err()
            .contains("static overflow proof failed"));

        write_zero_blob(&path, false);
        let manifest_path = format!("{}.manifest.json", path.display());
        let manifest = fs::read_to_string(&manifest_path)
            .unwrap()
            .replacen("\"bound\":0", "\"bound\":1", 1);
        fs::write(&manifest_path, manifest).unwrap();
        assert!(Network::load(&path).unwrap_err().contains("ft_accumulator proof"));

        fs::remove_file(manifest_path).unwrap();
        assert!(Network::load(&path).unwrap_err().contains("required JSON"));
        fs::remove_file(&path).unwrap();
    }
}

#[cfg(test)]
mod v3i_tests {
    use super::*;
    use crate::movegen::{legal_actions, wall_conflicts, MoveList};
    use crate::state::{start_state, winner, ActionKind};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// SEAL-GATE kernel parity (bundle plan item 2/3 legs): the LIVE
    /// kernels must reproduce the sealed fixture expectations generated
    /// independently in Python (seal_gate_fixtures_v1). Covers sol's B3
    /// binding counterexample (Q02/Q03 step-6 law, NOT Q04's staged-f32)
    /// and the rda divide-first-then-clamp goldens.
    #[test]
    fn sealed_step6_and_rda_kernels_match_fixture_expectations() {
        // B3 witness: raw -213131417 at centisteps_per_logit bits
        // 0x3E917724 must convert to -14783; Q04's law gives -14784 and
        // that value is the refusal case.
        let mut network = deterministic_network_v3i();
        network.centisteps_per_logit = f32::from_bits(0x3E91_7724);
        let cs = network.output_centisteps(-213_131_417);
        let eng = round_f32_away(cs).clamp(-MAX_ORDINARY_SCORE, MAX_ORDINARY_SCORE);
        assert_eq!(eng, -14_783, "cs={cs:?}");
        assert_ne!(eng, -14_784, "Q04 staged-f32 value must not appear");

        // rda goldens: half-away both signs, divide-round FIRST then clamp.
        assert_eq!(round_divide_away(32, 64), 1);
        assert_eq!(round_divide_away(-32, 64), -1);
        assert_eq!(round_divide_away(31, 64), 0);
        assert_eq!(round_divide_away(33, 64), 1);
        assert_eq!(round_divide_away(-4128, 64), -65);
        assert_eq!(round_divide_away(-4128, 64).clamp(0, 64), 0);
        assert_eq!(round_divide_away(4128, 64).clamp(0, 64), 64);
        // Product-law cross-check on the sealed identity: on [0,64]^2,
        // (a*b + 32) / 64 truncation equals round_divide_away(a*b, 64).
        let mut ties = 0;
        for a in 0..=64i32 {
            for b in 0..=64i32 {
                assert_eq!((a * b + 32) / 64, round_divide_away(a * b, 64));
                if (a * b) % 64 == 32 {
                    ties += 1;
                }
            }
        }
        assert_eq!(ties, 192, "sealed S5.3 tie census");
    }

    /// Addendum-2/-1 bank-staleness proof (owner demand, 2026-08-19):
    /// component-level parity after PAWN moves specifically — FT lanes,
    /// bank support masks (indices), and quantized A-maxima (dense) must
    /// all match a fresh rebuild, not merely the final score. The test
    /// REQUIRES at least one pawn transition where the bank actually
    /// changes, so it cannot pass vacuously on bank-static positions.
    #[test]
    fn pawn_moves_keep_bank_lanes_and_dense_maxima_component_exact() {
        use crate::state::{parse_action, start_state};
        let network = deterministic_network_v3i();
        let mut state = start_state();

        // Central walls between the pawns so pawn steps change BFS
        // distances and therefore J/bank content.
        for token in ["d5h", "f5h", "e3v", "d2h"] {
            let action = parse_action(token).unwrap();
            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            assert!(legal.contains(action), "scripted wall {token} must be legal");
            state = state.apply(action);
        }

        let mut accumulator = AccumulatorV3i::try_from_state(&network, &state).unwrap();
        let mut bank_changing_pawn_moves = 0usize;
        let mut pawn_moves = 0usize;
        for _ply in 0..10 {
            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            let action = (0..legal.len())
                .map(|i| legal.get(i))
                .find(|a| a.kind == ActionKind::Pawn)
                .expect("a pawn move is always available");
            pawn_moves += 1;

            let parent_bank = accumulator.interdiction;
            let child = state.apply(action);
            accumulator.try_make(&network, &state, action).unwrap();
            let fresh_child = AccumulatorV3i::try_from_state(&network, &child).unwrap();
            // Component-level, not score-level:
            assert_eq!(
                accumulator.values[..],
                fresh_child.values[..],
                "FT lanes stale after pawn move at ply {_ply}",
            );
            assert_eq!(
                accumulator.interdiction, fresh_child.interdiction,
                "bank masks / A-maxima stale after pawn move at ply {_ply}",
            );
            if accumulator.interdiction != parent_bank {
                bank_changing_pawn_moves += 1;
            }

            // And the way back must land exactly on a fresh parent build.
            accumulator.try_unmake(&network, &state, action).unwrap();
            let fresh_parent = AccumulatorV3i::try_from_state(&network, &state).unwrap();
            assert_eq!(accumulator.values[..], fresh_parent.values[..]);
            assert_eq!(accumulator.interdiction, fresh_parent.interdiction);

            // Continue down the line.
            accumulator.try_make(&network, &state, action).unwrap();
            state = child;
        }
        assert!(pawn_moves >= 10);
        assert!(
            bank_changing_pawn_moves >= 1,
            "vacuity guard: no pawn move changed the bank — the script no \
             longer exercises the staleness hazard",
        );
    }

    fn deterministic_network_v3i() -> NetworkV3i {
        let mut ft_weights = vec![0i8; FT_SIZE * Q3_SPARSE_INPUTS];
        for row in 0..FT_SIZE {
            for column in 0..Q3_SPARSE_INPUTS {
                ft_weights[row * Q3_SPARSE_INPUTS + column] =
                    ((row * 7 + column * 3) % 7) as i8 - 3;
            }
        }
        let mut hidden_weights = vec![0i8; HIDDEN_SIZE * (FT_SIZE + Q3_DENSE_INPUTS)];
        for (index, value) in hidden_weights.iter_mut().enumerate() {
            *value = (index % 5) as i8 - 2;
        }
        let output_weights: Vec<i8> = (0..HIDDEN_SIZE).map(|index| (index % 5) as i8 - 2).collect();
        let ft_weights_t = transpose_ft_weights_v3i(&ft_weights);
        NetworkV3i {
            ft_weights: ft_weights.into_boxed_slice(),
            ft_weights_t,
            ft_bias: vec![7; FT_SIZE].into_boxed_slice(),
            hidden_weights: hidden_weights.into_boxed_slice(),
            hidden_bias: vec![-9; HIDDEN_SIZE].into_boxed_slice(),
            output_weights: output_weights.into_boxed_slice(),
            output_bias: 3,
            centisteps_per_logit: 300.0,
            digest: "test-v3i".to_owned(),
            manifest_digest: "test-v3i-manifest".to_owned(),
            bank_inert: false,
            v4f: false,
            path: PathBuf::from("test-v3i.qnn"),
        }
    }

    fn independent_reference_raw_v3i(network: &NetworkV3i, state: &State) -> i32 {
        let input = network.quantized_input(state).unwrap();
        let mut ft = [0i64; FT_SIZE];
        for row in 0..FT_SIZE {
            let mut sum = i64::from(network.ft_bias[row]);
            for (column, active) in input[..Q3_SPARSE_INPUTS].iter().enumerate() {
                sum += i64::from(*active)
                    * i64::from(network.ft_weights[row * Q3_SPARSE_INPUTS + column]);
            }
            ft[row] = sum.clamp(0, i64::from(ACTIVATION_SCALE));
        }
        let mut hidden = [0i64; HIDDEN_SIZE];
        for row in 0..HIDDEN_SIZE {
            let mut sum = i64::from(network.hidden_bias[row]);
            for column in 0..FT_SIZE {
                sum += ft[column]
                    * i64::from(
                        network.hidden_weights[row * (FT_SIZE + Q3_DENSE_INPUTS) + column],
                    );
            }
            for column in 0..Q3_DENSE_INPUTS {
                sum += i64::from(input[Q3_SPARSE_INPUTS + column])
                    * i64::from(
                        network.hidden_weights
                            [row * (FT_SIZE + Q3_DENSE_INPUTS) + FT_SIZE + column],
                    );
            }
            let magnitude =
                (sum.abs() + i64::from(WEIGHT_SCALE / 2)) / i64::from(WEIGHT_SCALE);
            let rounded = if sum < 0 { -magnitude } else { magnitude };
            hidden[row] = rounded.clamp(0, i64::from(ACTIVATION_SCALE));
        }
        let mut raw = i64::from(network.output_bias);
        for column in 0..HIDDEN_SIZE {
            raw += hidden[column] * i64::from(network.output_weights[column]);
        }
        raw as i32
    }

    fn walk_states(count: usize, mut seed: u64) -> Vec<State> {
        let mut states = Vec::with_capacity(count);
        let mut state = start_state();
        while states.len() < count {
            if winner(&state) >= 0 {
                state = start_state();
            }
            states.push(state);
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            state = state.apply(moves.get(seed as usize % moves.len()));
        }
        states
    }

    #[test]
    fn q3_sealed_byte_arithmetic_is_exact() {
        // V7IA:112-114: 48-byte header, exact payload length 149,716 bytes.
        assert_eq!(
            HEADER_BYTES
                + FT_SIZE * Q3_SPARSE_INPUTS
                + 4 * FT_SIZE
                + HIDDEN_SIZE * (FT_SIZE + Q3_DENSE_INPUTS)
                + 4 * HIDDEN_SIZE
                + OUTPUT_SIZE * HIDDEN_SIZE
                + 4 * OUTPUT_SIZE,
            149_716,
        );
        assert_eq!(Q3_BLOB_BYTES, 149_716);
        // V7IA:51-53 sealed sparse ranges.
        assert_eq!(Q3_BANK_BASES, [291, 355, 419, 483]);
        assert_eq!(Q3_B1V + 64, Q3_SPARSE_INPUTS);
    }

    #[test]
    fn q3_slot_conflicts_agrees_with_movegen() {
        for state in walk_states(60, 0x243f_6a88_85a3_08d3) {
            for slot in 0..64u8 {
                assert_eq!(
                    q3_slot_conflicts(state.h, state.v, true, slot),
                    wall_conflicts(&state, ActionKind::Horizontal, slot),
                );
                assert_eq!(
                    q3_slot_conflicts(state.h, state.v, false, slot),
                    wall_conflicts(&state, ActionKind::Vertical, slot),
                );
            }
        }
    }

    #[test]
    fn v3i_quantized_forward_parity_is_exact_on_walk_positions() {
        let network = deterministic_network_v3i();
        for (fixture, state) in walk_states(25, 0xbb67_ae85_84ca_a73b).iter().enumerate() {
            let accumulator = network.try_accumulator(state).unwrap();
            assert_eq!(
                network.try_forward_raw(state, &accumulator).unwrap(),
                independent_reference_raw_v3i(&network, state),
                "raw integer mismatch on fixture {fixture}: {}",
                state.to_canonical_string(),
            );
        }
    }

    #[test]
    fn v3i_incremental_accumulator_matches_from_scratch_on_random_walk() {
        // Accumulator drift is the dominant silent-failure mode: every
        // transition must satisfy make == full child refresh and
        // unmake == exact parent restoration, on the FULL struct (int32
        // lanes AND tracked interdiction fields).
        let network = deterministic_network_v3i();
        let mut state = start_state();
        let mut accumulator = network.try_accumulator(&state).unwrap();
        let mut seed = 0x6a09_e667_f3bc_c909u64;
        for transition in 0..80 {
            if winner(&state) >= 0 {
                state = start_state();
                accumulator = network.try_accumulator(&state).unwrap();
            }
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            assert!(moves.len() > 0);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let action = moves.get(seed as usize % moves.len());
            let parent = state;
            let before = accumulator.clone();
            accumulator.try_make(&network, &parent, action).unwrap();
            let child = parent.apply(action);
            assert_eq!(
                accumulator,
                network.try_accumulator(&child).unwrap(),
                "incremental mismatch after transition {transition}"
            );
            accumulator.try_unmake(&network, &parent, action).unwrap();
            assert_eq!(
                accumulator, before,
                "unmake mismatch after transition {transition}"
            );
            accumulator.try_make(&network, &parent, action).unwrap();
            state = child;
        }
    }

    #[test]
    fn v3i_sealed_invariants_hold_on_walk_positions() {
        // Sealed mutual exclusivity (V7IA:36-38): B_0(s) and B_1(s) never
        // both fire, i.e. the actor-0 and actor-1 masks are disjoint per
        // orientation.  Also: the 18 structurally impossible goal-row pawn
        // indices (72..81, 81..90) can never be active on a nonterminal
        // state, and active counts respect the sealed conservative bound.
        let network = deterministic_network_v3i();
        for state in walk_states(40, 0x4528_21e6_38d0_1377) {
            let interdiction = interdiction_features(&state).unwrap();
            assert_eq!(interdiction.masks[0] & interdiction.masks[2], 0);
            assert_eq!(interdiction.masks[1] & interdiction.masks[3], 0);
            let input = network.quantized_input(&state).unwrap();
            assert_eq!(input.len(), 555);
            for index in 72..90 {
                assert_eq!(
                    input[index], 0,
                    "structurally impossible goal-row index {index} fired on {}",
                    state.to_canonical_string(),
                );
            }
            let active: i64 = input[..Q3_SPARSE_INPUTS].iter().map(|v| i64::from(*v)).sum();
            assert!(active <= Q3_MAX_ACTIVE_SPARSE);
        }
    }

    #[test]
    fn v3i_dense_layout_matches_binding_on_start_state() {
        let network = deterministic_network_v3i();
        let input = network.quantized_input(&start_state()).unwrap();
        assert_eq!(input.len(), 555);
        assert_eq!(&input[547..553], &[64, 64, 6, 6, 4, 4]);
        // Raw actor-indexed banks are symmetric at the start position (on an
        // empty board no single wall changes either BFS distance, so all
        // support bits and both A scalars are zero there; the seal corpus
        // exercises nonzero content).
        assert_eq!(input[553], input[554]);
        let h0: i64 = input[Q3_B0H..Q3_B0V].iter().map(|v| i64::from(*v)).sum();
        let h1: i64 = input[Q3_B1H..Q3_B1V].iter().map(|v| i64::from(*v)).sum();
        assert_eq!(h0, h1, "start-state H banks must be symmetric");
        // A committed opening root with walls must carry interdiction content.
        let walled = parse_state("p0=e1;p1=e9;w0=8;w1=8;h=f2,e6;v=c1,b6;t=0").unwrap();
        let interdiction = interdiction_features(&walled).unwrap();
        assert!(
            interdiction.active_bits() > 0 && interdiction.a0_q > 0,
            "opening root must fire interdiction support bits"
        );
    }

    fn temporary_stem() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "qbr-nnue-v3i-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn v3i_manifest_template(digest: &str) -> String {
        format!(
            r#"{{
  "schema":"qbr-nnue-manifest-v3i","blob_version":3,"blob_sha256":"{digest}",
  "feature_convention":"qbr-nnue-sparse-l2-scalars-v3i",
  "feature_schema_sha256":"{schema}",
  "accumulator_decision":{decision},
  "feature_layout":{{"version":3,"feature_convention":"qbr-nnue-sparse-l2-scalars-v3i","input_dim":555,"sparse_input_dim":547,"scalar_input_dim":8,"p0_pawn":[0,81],"p1_pawn":[81,162],"horizontal_walls":[162,226],"vertical_walls":[226,290],"stm":290,"B0H":[291,355],"B0V":[355,419],"B1H":[419,483],"B1V":[483,547],"feature_transform_input":[0,547],"l2_scalar_input":[547,555],"scalar_order":["p0_walls","p1_walls","p0_bfs_distance","p1_bfs_distance","p0_tight_edges","p1_tight_edges","a0_interdiction","a1_interdiction"],"wall_count":[547,549],"bfs_distance":[549,551],"tight_edges":[551,553],"interdiction_scalars":[553,555],"wall_count_normalizer":10.0,"distance_normalizer":80.0,"tight_edge_normalizer":144.0,"interdiction_normalizer":10.0,"structurally_dead_indices":{{"p0_goal_row_pawn":[72,81],"p1_goal_row_pawn":[81,90],"note":"goal-row pawn bits are terminal-only; sealed law keeps them IN the layout"}}}},
  "target_layout":{{"version":3,"frame":"side-to-move","stored_target":"win_probability","search_score_units":"centisteps","search_score_transform":"sigmoid(score / logistic_scale)","mate_threshold":29000,"logistic_scale":300.0}},
  "architecture":{{"dims":[547,8,256,32,1],"feature_transform":"sparse-binary only","l2_input":"concat(clipped_ft, dense_scalars)","hidden_activation":"clipped_relu_[0,1]","output":"linear_centisteps (fixed-point logit * fitted cp scale)"}},
  "quantization":{{"weight_dtype":"int8","bias_dtype":"int32","byte_order":"little-endian","weight_scale":64.0,"activation_scale":64.0,"output_scale":4096.0,"centisteps_per_logit":300.0,"weight_clip":[-1.984375,1.984375],"rounding":"nearest_half_away_from_zero"}},
  "overflow":{{"proof":"bias + max_active*max_abs_weight (FT); bias + qmax*L1(weight) (later)","max_active_sparse":279,"ft_accumulator":{{"width":"int32","bound":0,"limit":2147483647}},"hidden_accumulator":{{"width":"int32","bound":0,"limit":2147483647}},"output_accumulator":{{"width":"int32","bound":0,"limit":2147483647}},"safe":true}}
}}"#,
            schema = q3_feature_schema_sha256(),
            decision = {
                let mut quoted = String::new();
                push_json_string(&mut quoted, Q3_ACCUMULATOR_DECISION);
                quoted
            },
        )
    }

    fn write_zero_blob_v3i(path: &Path, corrupt_digest: bool) {
        let mut blob = Vec::with_capacity(Q3_BLOB_BYTES);
        blob.extend_from_slice(Q3_MAGIC);
        blob.extend_from_slice(&Q3_VERSION.to_le_bytes());
        for dim in Q3_DIMS {
            blob.extend_from_slice(&dim.to_le_bytes());
        }
        for scale in [64.0f32, 64.0, 4096.0, 300.0] {
            blob.extend_from_slice(&scale.to_le_bytes());
        }
        blob.resize(Q3_BLOB_BYTES, 0);
        fs::write(path, &blob).unwrap();
        let digest = if corrupt_digest {
            "0".repeat(64)
        } else {
            sha256::hex_digest(&blob)
        };
        fs::write(
            format!("{}.manifest.json", path.display()),
            v3i_manifest_template(&digest),
        )
        .unwrap();
    }

    fn rebind_test_manifest(path: &Path) {
        let blob = fs::read(path).unwrap();
        let manifest_path = format!("{}.manifest.json", path.display());
        let mut manifest = fs::read_to_string(&manifest_path).unwrap();
        let marker = "\"blob_sha256\":\"";
        let digest_start = manifest.find(marker).unwrap() + marker.len();
        manifest.replace_range(digest_start..digest_start + 64, &sha256::hex_digest(&blob));
        fs::write(manifest_path, manifest).unwrap();
    }

    fn mutate_test_blob(path: &Path, mutate: impl FnOnce(&mut Vec<u8>)) {
        write_zero_blob_v3i(path, false);
        let mut blob = fs::read(path).unwrap();
        mutate(&mut blob);
        fs::write(path, blob).unwrap();
        rebind_test_manifest(path);
    }

    #[test]
    fn v3i_loader_validates_manifest_hash_and_exact_payload() {
        let path = temporary_stem().with_extension("qnn");
        write_zero_blob_v3i(&path, false);
        let loaded = NetworkV3i::load(&path).unwrap();
        assert_eq!(
            loaded
                .try_forward_raw(
                    &start_state(),
                    &loaded.try_accumulator(&start_state()).unwrap(),
                )
                .unwrap(),
            0,
        );

        write_zero_blob_v3i(&path, true);
        assert!(NetworkV3i::load(&path).unwrap_err().contains("SHA-256"));

        mutate_test_blob(&path, |blob| blob.push(0));
        assert!(NetworkV3i::load(&path)
            .unwrap_err()
            .contains("payload length"));

        mutate_test_blob(&path, |blob| blob[0] ^= 1);
        assert!(NetworkV3i::load(&path).unwrap_err().contains("bad v3i NNUE magic"));

        // Cross-version artifact: Q02 magic with a Q03-shaped payload.
        mutate_test_blob(&path, |blob| blob[..8].copy_from_slice(MAGIC));
        assert!(NetworkV3i::load(&path).unwrap_err().contains("bad v3i NNUE magic"));

        mutate_test_blob(&path, |blob| blob[8..12].copy_from_slice(&2u32.to_le_bytes()));
        assert!(NetworkV3i::load(&path)
            .unwrap_err()
            .contains("unsupported v3i NNUE version"));

        mutate_test_blob(&path, |blob| blob[12..16].copy_from_slice(&291u32.to_le_bytes()));
        assert!(NetworkV3i::load(&path)
            .unwrap_err()
            .contains("unsupported v3i NNUE dimensions"));

        mutate_test_blob(&path, |blob| blob[32..36].copy_from_slice(&65.0f32.to_le_bytes()));
        assert!(NetworkV3i::load(&path)
            .unwrap_err()
            .contains("unsupported v3i NNUE scales"));

        mutate_test_blob(&path, |blob| blob[HEADER_BYTES] = 0x80);
        assert!(NetworkV3i::load(&path).unwrap_err().contains("forbidden -128"));

        mutate_test_blob(&path, |blob| {
            let bias = HEADER_BYTES + FT_SIZE * Q3_SPARSE_INPUTS;
            blob[bias..bias + 4].copy_from_slice(&i32::MAX.to_le_bytes());
        });
        assert!(NetworkV3i::load(&path)
            .unwrap_err()
            .contains("ft_accumulator proof"));

        write_zero_blob_v3i(&path, false);
        let manifest_path = format!("{}.manifest.json", path.display());
        let manifest = fs::read_to_string(&manifest_path)
            .unwrap()
            .replacen("\"bound\":0", "\"bound\":1", 1);
        fs::write(&manifest_path, manifest).unwrap();
        assert!(NetworkV3i::load(&path)
            .unwrap_err()
            .contains("ft_accumulator proof"));

        write_zero_blob_v3i(&path, false);
        let manifest = fs::read_to_string(&manifest_path)
            .unwrap()
            .replace("OPEN per V7_INTERDICT_AMENDMENT.md", "FROZEN per V7_INTERDICT_AMENDMENT.md");
        fs::write(&manifest_path, manifest).unwrap();
        assert!(NetworkV3i::load(&path)
            .unwrap_err()
            .contains("accumulator decision"));

        write_zero_blob_v3i(&path, false);
        let manifest = fs::read_to_string(&manifest_path).unwrap().replacen(
            "\"feature_schema_sha256\":\"",
            "\"feature_schema_sha256\":\"0",
            1,
        );
        fs::write(&manifest_path, manifest).unwrap();
        assert!(NetworkV3i::load(&path)
            .unwrap_err()
            .contains("feature schema digest"));

        fs::remove_file(&manifest_path).unwrap();
        assert!(NetworkV3i::load(&path).unwrap_err().contains("required JSON"));
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn cross_abi_artifacts_are_rejected_in_both_directions() {
        // A Q02-sized blob must never load as Q03 and vice versa; the byte
        // length is checked before any parsing, then magic/version/dims.
        let v2_path = temporary_stem().with_extension("qnn");
        let mut v2_blob = Vec::with_capacity(BLOB_BYTES);
        v2_blob.extend_from_slice(MAGIC);
        v2_blob.extend_from_slice(&VERSION.to_le_bytes());
        for dim in DIMS {
            v2_blob.extend_from_slice(&dim.to_le_bytes());
        }
        for scale in [64.0f32, 64.0, 4096.0, 300.0] {
            v2_blob.extend_from_slice(&scale.to_le_bytes());
        }
        v2_blob.resize(BLOB_BYTES, 0);
        fs::write(&v2_path, &v2_blob).unwrap();
        assert!(NetworkV3i::load(&v2_path)
            .unwrap_err()
            .contains("payload length"));

        let v3_path = temporary_stem().with_extension("qnn");
        write_zero_blob_v3i(&v3_path, false);
        assert!(Network::load(&v3_path).unwrap_err().contains("payload length"));
        fs::remove_file(&v2_path).unwrap();
        fs::remove_file(&v3_path).unwrap();
        let _ = fs::remove_file(format!("{}.manifest.json", v3_path.display()));
    }

    #[test]
    fn sealed_random_v3i_blob_matches_all_91_integer_fixtures() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let seal_dir = repo_root.join("results").join("nnue_v3i_seal");
        let blob = seal_dir.join("nnue_v3i_synthetic_fixture.qnn");
        let fixtures = seal_dir.join("fixtures.json");
        if !blob.is_file() {
            panic!("v3i seal artifacts missing: {}", blob.display());
        }
        let raw_fixture = fs::read_to_string(&fixtures).unwrap();
        assert!(!raw_fixture.contains("\"output_centisteps\""));
        assert!(!raw_fixture.contains("\"output_centisteps_rounded\""));
        let network = NetworkV3i::load(&blob).unwrap();
        let report = network.check_expectations(&fixtures).unwrap();
        assert_eq!(report.count, Q3_SEAL_FIXTURES);
        assert_eq!(report.input_mismatches, 0);
        assert_eq!(report.raw_mismatches, 0);
        assert_eq!(report.rounded_mismatches, 0);
        assert_eq!(report.max_abs_centistep_deviation, 0.0);
    }
}

/// R1 KERNEL SPEEDUP differential proof (pure-speedup lane).
///
/// Every test in this module drives the OPTIMIZED production kernel and the
/// FROZEN pre-R1 reference kernel (verbatim copies above, `*_ref`) on
/// identical inputs and requires BIT-EXACT equality of every accumulator
/// lane and every raw output.  Any mismatch is a hard failure — a mismatch
/// means the R1 change is NOT a pure speedup and must not merge.
///
/// Counts are reduced under debug_assertions so plain `cargo test` stays
/// usable; the merge evidence is the `cargo test --release` run, where the
/// random battery executes >= 1,000,000 weight/feature-set/turn combinations
/// (recorded in results/KERNEL_OPT_CARD.md).
#[cfg(test)]
mod r1_kernel_diff {
    use super::*;
    use crate::bench::bench_positions;
    use crate::movegen::{legal_actions, MoveList};
    use crate::state::start_state;

    /// xorshift64* — deterministic, no external crates.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Legal Q7.6 weight (production rejects -128).
        fn weight(&mut self) -> i8 {
            ((self.next() % 255) as i16 - 127) as i8
        }
    }

    #[derive(Clone, Copy)]
    enum WeightPattern {
        Random,
        AllMax,
        AllMin,
        Checkerboard,
    }

    fn build_network(seed: u64, pattern: WeightPattern) -> NetworkV3i {
        let mut rng = Rng(seed | 1);
        let ft_weights: Vec<i8> = (0..FT_SIZE * Q3_SPARSE_INPUTS)
            .map(|index| match pattern {
                WeightPattern::Random => rng.weight(),
                WeightPattern::AllMax => 127,
                WeightPattern::AllMin => -127,
                WeightPattern::Checkerboard => {
                    if index % 2 == 0 {
                        127
                    } else {
                        -127
                    }
                }
            })
            .collect();
        let hidden_weights: Vec<i8> = (0..HIDDEN_SIZE * (FT_SIZE + Q3_DENSE_INPUTS))
            .map(|index| match pattern {
                WeightPattern::Random => rng.weight(),
                WeightPattern::AllMax => 127,
                WeightPattern::AllMin => -127,
                WeightPattern::Checkerboard => {
                    if index % 2 == 0 {
                        127
                    } else {
                        -127
                    }
                }
            })
            .collect();
        let output_weights: Vec<i8> = (0..HIDDEN_SIZE)
            .map(|_| match pattern {
                WeightPattern::Random => rng.weight(),
                WeightPattern::AllMax => 127,
                WeightPattern::AllMin => -127,
                WeightPattern::Checkerboard => rng.weight(),
            })
            .collect();
        let bias_span = match pattern {
            WeightPattern::Random => 2_001,
            _ => 200_001,
        };
        let ft_weights_t = transpose_ft_weights_v3i(&ft_weights);
        NetworkV3i {
            bank_inert: false,
            v4f: false,
            ft_weights: ft_weights.into_boxed_slice(),
            ft_weights_t,
            ft_bias: (0..FT_SIZE)
                .map(|_| (rng.next() % bias_span) as i32 - (bias_span as i32 - 1) / 2)
                .collect(),
            hidden_weights: hidden_weights.into_boxed_slice(),
            hidden_bias: (0..HIDDEN_SIZE)
                .map(|_| (rng.next() % bias_span) as i32 - (bias_span as i32 - 1) / 2)
                .collect(),
            output_weights: output_weights.into_boxed_slice(),
            output_bias: (rng.next() % bias_span) as i32 - (bias_span as i32 - 1) / 2,
            centisteps_per_logit: 300.0,
            digest: "r1-diff".to_owned(),
            manifest_digest: "r1-diff-manifest".to_owned(),
            path: PathBuf::from("r1-diff.qnn"),
        }
    }

    fn diff_networks() -> Vec<NetworkV3i> {
        let mut networks = vec![
            build_network(0xD1F0_0001, WeightPattern::AllMax),
            build_network(0xD1F0_0002, WeightPattern::AllMin),
            build_network(0xD1F0_0003, WeightPattern::Checkerboard),
        ];
        for seed in 0..17u64 {
            networks.push(build_network(0xA5A5_0000 ^ seed, WeightPattern::Random));
        }
        networks
    }

    /// Random accumulator lane value from a magnitude class.  Forward-path
    /// classes stay within +/-2^30 so `value + stm` cannot overflow (the
    /// production accumulator is bounded far tighter by the checked adds and
    /// the static overflow proof); the add path additionally uses the
    /// near-i32-extreme class to exercise the checked_add failure lane.
    fn lane_value(rng: &mut Rng, class: u64, allow_extreme: bool) -> i32 {
        match class % if allow_extreme { 5 } else { 4 } {
            0 => (rng.next() % 65) as i32,                       // realistic [0, 64]
            1 => (rng.next() % 129) as i32 - 64,                 // clamp boundary band
            2 => ((rng.next() % (1 << 17)) as i32) - (1 << 16),  // mid magnitude
            3 => {
                let magnitude = (rng.next() % (1 << 30)) as i32; // large magnitude
                if rng.next() % 2 == 0 { magnitude } else { -magnitude }
            }
            _ => {
                // Near i32 extremes: checked_add refusal fires on some deltas.
                if rng.next() % 2 == 0 {
                    i32::MAX - (rng.next() % 100) as i32
                } else {
                    i32::MIN + (rng.next() % 100) as i32
                }
            }
        }
    }

    fn accumulator_from_lanes(values: [i32; FT_SIZE]) -> AccumulatorV3i {
        AccumulatorV3i {
            values,
            interdiction: InterdictionFeatures::ZERO,
        }
    }

    #[test]
    fn r1_transposed_table_is_exact_on_load_and_test_networks() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let blob = repo_root
            .join("results")
            .join("nnue_v3i_seal")
            .join("nnue_v3i_synthetic_fixture.qnn");
        let loaded = NetworkV3i::load(&blob).unwrap();
        for network in diff_networks().iter().chain([&loaded]) {
            assert_eq!(network.ft_weights_t.len(), Q3_SPARSE_INPUTS * FT_SIZE);
            for lane in 0..FT_SIZE {
                for feature in 0..Q3_SPARSE_INPUTS {
                    assert_eq!(
                        network.ft_weights_t[feature * FT_SIZE + lane],
                        network.ft_weights[lane * Q3_SPARSE_INPUTS + feature],
                        "transpose mismatch at lane {lane} feature {feature}",
                    );
                }
            }
        }
    }

    /// (a) The random battery: >= 1,000,000 random weight/feature-set/turn
    /// combinations in release (500,000 forward + 500,000 add_feature +
    /// 4,040 refresh sequences including empty and full-547 feature sets),
    /// covering +/-127 weight extremes, both turns, features 0/STM/546, both
    /// signs, and near-i32-extreme lanes that trip the checked_add refusal.
    #[test]
    fn r1_kernel_diff_random_battery() {
        let networks = diff_networks();
        let forward_combos: usize = if cfg!(debug_assertions) { 4_000 } else { 500_000 };
        let add_combos: usize = if cfg!(debug_assertions) { 4_000 } else { 500_000 };
        let refresh_combos: usize = if cfg!(debug_assertions) { 40 } else { 4_000 };
        let mut rng = Rng(0x5EED_D1FF);
        let mut forward_checked = 0usize;
        let mut add_checked = 0usize;
        let mut add_refusals = 0usize;
        let mut refresh_checked = 0usize;

        for combo in 0..forward_combos {
            let network = &networks[combo % networks.len()];
            let mut values = [0i32; FT_SIZE];
            for lane in values.iter_mut() {
                let class = rng.next();
                *lane = lane_value(&mut rng, class, false);
            }
            let accumulator = accumulator_from_lanes(values);
            let mut dense = [0i32; Q3_DENSE_INPUTS];
            for value in dense.iter_mut() {
                *value = (rng.next() % 65) as i32;
            }
            let turn = (combo % 2) as u8;
            assert_eq!(
                network.forward_raw_with_dense(turn, &accumulator, dense),
                network.forward_raw_with_dense_ref(turn, &accumulator, dense),
                "forward mismatch at combo {combo} turn {turn}",
            );
            forward_checked += 1;
        }

        for combo in 0..add_combos {
            let network = &networks[combo % networks.len()];
            let mut values = [0i32; FT_SIZE];
            let allow_extreme = combo % 3 == 0;
            for lane in values.iter_mut() {
                let class = rng.next();
                *lane = lane_value(&mut rng, class, allow_extreme);
            }
            let feature = match combo % 8 {
                0 => 0,
                1 => STM,
                2 => Q3_SPARSE_INPUTS - 1,
                _ => (rng.next() % Q3_SPARSE_INPUTS as u64) as usize,
            };
            let sign = if combo % 2 == 0 { 1 } else { -1 };
            let mut new_accumulator = accumulator_from_lanes(values);
            let mut ref_accumulator = accumulator_from_lanes(values);
            let new_result = new_accumulator.add_feature(network, feature, sign);
            let ref_result = ref_accumulator.add_feature_ref(network, feature, sign);
            assert_eq!(
                new_result, ref_result,
                "add_feature Result mismatch at combo {combo} feature {feature} sign {sign}",
            );
            assert_eq!(
                new_accumulator.values, ref_accumulator.values,
                "add_feature lane mismatch at combo {combo} feature {feature} sign {sign}",
            );
            if new_result.is_err() {
                add_refusals += 1;
            }
            add_checked += 1;
        }
        assert!(
            add_refusals > 0,
            "the near-extreme class must exercise the checked_add refusal path"
        );

        // Refresh sequences: bias copy + one add per active feature, empty
        // through full-547 sets, compared lane-exact after every single add.
        for combo in 0..refresh_combos {
            let network = &networks[combo % networks.len()];
            let active_count = match combo % 4 {
                0 => 0,                                            // empty
                1 => Q3_SPARSE_INPUTS,                             // full
                2 => Q3_MAX_ACTIVE_SPARSE as usize,                // sealed bound
                _ => (rng.next() % Q3_SPARSE_INPUTS as u64) as usize,
            };
            let mut order: Vec<usize> = (0..Q3_SPARSE_INPUTS).collect();
            for index in (1..order.len()).rev() {
                order.swap(index, (rng.next() % (index as u64 + 1)) as usize);
            }
            order.truncate(active_count);
            let mut lanes = [0i32; FT_SIZE];
            for (lane, bias) in lanes.iter_mut().zip(network.ft_bias.iter()) {
                *lane = *bias;
            }
            let mut new_accumulator = accumulator_from_lanes(lanes);
            let mut ref_accumulator = accumulator_from_lanes(lanes);
            for &feature in &order {
                new_accumulator.add_feature(network, feature, 1).unwrap();
                ref_accumulator.add_feature_ref(network, feature, 1).unwrap();
                assert_eq!(
                    new_accumulator.values, ref_accumulator.values,
                    "refresh lane mismatch at combo {combo} feature {feature}",
                );
            }
            // And tear the set back down (the remove direction).
            for &feature in order.iter().rev() {
                new_accumulator.add_feature(network, feature, -1).unwrap();
                ref_accumulator.add_feature_ref(network, feature, -1).unwrap();
                assert_eq!(
                    new_accumulator.values, ref_accumulator.values,
                    "removal lane mismatch at combo {combo} feature {feature}",
                );
            }
            refresh_checked += 1;
        }

        let total = forward_checked + add_checked + refresh_checked;
        let required = if cfg!(debug_assertions) { 8_040 } else { 1_004_000 };
        assert!(
            total >= required,
            "differential battery ran {total} combos, required {required}"
        );
        eprintln!(
            "r1 kernel diff random battery: forward={forward_checked} add={add_checked} \
             (checked_add refusals={add_refusals}) refresh={refresh_checked} total={total}"
        );
    }

    fn card_positions() -> Vec<State> {
        // The 54 card positions (CAT_OVERHEAD_CARD.md): the 50 frozen
        // openings + start position + the three fixed bench states.
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let raw = fs::read(repo_root.join("python").join("harness").join("openings.json"))
            .expect("frozen openings.json");
        let document = JsonParser::parse(&raw).expect("openings.json parses");
        let openings = expect_array(member(&document, "openings").unwrap(), "openings").unwrap();
        assert_eq!(openings.len(), 50, "frozen openings set must have 50 entries");
        let mut states = Vec::with_capacity(54);
        for record in openings {
            let text = expect_string(member(record, "state").unwrap(), "state").unwrap();
            states.push(parse_state(text).expect("opening state parses"));
        }
        let bench = bench_positions().expect("bench positions");
        states.push(bench[0]); // start position
        states.extend_from_slice(&bench[5..8]); // the three fixed bench states
        assert_eq!(states.len(), 54);
        states
    }

    fn corridor_probes() -> Vec<State> {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let raw = fs::read(
            repo_root
                .join("results")
                .join("cat_root")
                .join("corridor_probes.json"),
        )
        .expect("corridor_probes.json");
        let document = JsonParser::parse(&raw).expect("corridor_probes.json parses");
        let probes = expect_array(member(&document, "probes").unwrap(), "probes").unwrap();
        assert_eq!(probes.len(), 29, "corridor probe set must have 29 entries");
        probes
            .iter()
            .map(|record| {
                let text = expect_string(member(record, "state").unwrap(), "state").unwrap();
                parse_state(text).expect("probe state parses")
            })
            .collect()
    }

    /// (b) Real-position sweep: the 54 card positions + the 29 corridor
    /// probes through the FULL incremental update path — full refresh, every
    /// legal action's make (add/remove columns + interdiction support-bit
    /// deltas), forward at the child, unmake restoration, forward at the
    /// parent — optimized vs frozen, bit-exact at every step.
    #[test]
    fn r1_kernel_diff_real_position_sweep() {
        let network = deterministic();
        let mut roots = card_positions();
        roots.extend(corridor_probes());
        assert_eq!(roots.len(), 83);
        let mut transitions = 0usize;
        for (root_index, root) in roots.iter().enumerate() {
            let new_parent = network.try_accumulator(root).unwrap();
            let ref_parent = network.try_accumulator_ref(root).unwrap();
            assert_eq!(new_parent, ref_parent, "refresh mismatch at root {root_index}");
            let new_parent_raw = network.try_forward_raw(root, &new_parent).unwrap();
            let ref_parent_raw = network.try_forward_raw_ref(root, &ref_parent).unwrap();
            assert_eq!(
                new_parent_raw, ref_parent_raw,
                "root forward mismatch at root {root_index}"
            );
            let mut legal = MoveList::new();
            legal_actions(root, &mut legal);
            for move_index in 0..legal.len() {
                let action = legal.get(move_index);
                let child = root.apply(action);
                let mut new_incremental = new_parent.clone();
                let mut ref_incremental = ref_parent.clone();
                new_incremental.try_make(&network, root, action).unwrap();
                ref_incremental.try_make_ref(&network, root, action).unwrap();
                assert_eq!(
                    new_incremental, ref_incremental,
                    "make mismatch root {root_index} move {move_index} action {action:?}",
                );
                assert_eq!(
                    network.try_forward_raw(&child, &new_incremental).unwrap(),
                    network.try_forward_raw_ref(&child, &ref_incremental).unwrap(),
                    "child forward mismatch root {root_index} move {move_index}",
                );
                new_incremental.try_unmake(&network, root, action).unwrap();
                ref_incremental.try_unmake_ref(&network, root, action).unwrap();
                assert_eq!(
                    new_incremental, ref_incremental,
                    "unmake mismatch root {root_index} move {move_index}",
                );
                assert_eq!(
                    new_incremental, new_parent,
                    "unmake restoration mismatch root {root_index} move {move_index}",
                );
                assert_eq!(
                    network.try_forward_raw(root, &new_incremental).unwrap(),
                    network.try_forward_raw_ref(root, &ref_incremental).unwrap(),
                    "restored forward mismatch root {root_index} move {move_index}",
                );
                transitions += 1;
            }
        }
        eprintln!(
            "r1 kernel diff real-position sweep: roots=83 transitions={transitions} \
             (make+unmake+3 forwards each, optimized vs frozen, all bit-exact)"
        );
    }

    /// (b continued) Search-shaped drive: from a subset of roots, walk lines
    /// make-by-make (as the search stack would), comparing the two kernels at
    /// every ply, then unmake all the way back and require exact restoration.
    #[test]
    fn r1_kernel_diff_search_shaped_walks() {
        let network = deterministic();
        let mut roots = card_positions();
        roots.extend(corridor_probes());
        let walk_roots: usize = if cfg!(debug_assertions) { 3 } else { 12 };
        let depth = 8usize;
        let mut rng = Rng(0x0B5E_55ED);
        for (walk, root) in roots.iter().step_by(roots.len() / walk_roots).take(walk_roots).enumerate() {
            let mut new_accumulator = network.try_accumulator(root).unwrap();
            let mut ref_accumulator = network.try_accumulator_ref(root).unwrap();
            let root_snapshot = new_accumulator.clone();
            let mut stack: Vec<(State, Action)> = Vec::new();
            let mut state = *root;
            for _ in 0..depth {
                if winner(&state) >= 0 {
                    break;
                }
                let mut legal = MoveList::new();
                legal_actions(&state, &mut legal);
                let action = legal.get((rng.next() % legal.len() as u64) as usize);
                new_accumulator.try_make(&network, &state, action).unwrap();
                ref_accumulator.try_make_ref(&network, &state, action).unwrap();
                let child = state.apply(action);
                assert_eq!(
                    new_accumulator, ref_accumulator,
                    "walk {walk}: make mismatch at ply {}",
                    stack.len()
                );
                assert_eq!(
                    network.try_forward_raw(&child, &new_accumulator).unwrap(),
                    network.try_forward_raw_ref(&child, &ref_accumulator).unwrap(),
                    "walk {walk}: forward mismatch at ply {}",
                    stack.len()
                );
                // Periodic full-refresh cross-check, both kernels.
                if stack.len() % 3 == 0 {
                    let new_fresh = network.try_accumulator(&child).unwrap();
                    let ref_fresh = network.try_accumulator_ref(&child).unwrap();
                    assert_eq!(new_accumulator, new_fresh);
                    assert_eq!(ref_accumulator, ref_fresh);
                }
                stack.push((state, action));
                state = child;
            }
            while let Some((parent, action)) = stack.pop() {
                new_accumulator.try_unmake(&network, &parent, action).unwrap();
                ref_accumulator.try_unmake_ref(&network, &parent, action).unwrap();
                assert_eq!(
                    new_accumulator, ref_accumulator,
                    "walk {walk}: unmake mismatch"
                );
            }
            assert_eq!(
                new_accumulator, root_snapshot,
                "walk {walk}: root restoration mismatch"
            );
        }
    }

    /// The loaded sealed synthetic blob (real loader path, real transposed
    /// table) agrees between kernels on random-walk states, both turns.
    #[test]
    fn r1_kernel_diff_loaded_blob_walk() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let blob = repo_root
            .join("results")
            .join("nnue_v3i_seal")
            .join("nnue_v3i_synthetic_fixture.qnn");
        let network = NetworkV3i::load(&blob).unwrap();
        let mut state = start_state();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for step in 0..20 {
            if winner(&state) >= 0 {
                state = start_state();
            }
            let new_accumulator = network.try_accumulator(&state).unwrap();
            let ref_accumulator = network.try_accumulator_ref(&state).unwrap();
            assert_eq!(new_accumulator, ref_accumulator, "loaded refresh mismatch step {step}");
            let dense = network.dense_inputs_v3i(&state, &new_accumulator).unwrap();
            for turn in [0u8, 1u8] {
                assert_eq!(
                    network.forward_raw_with_dense(turn, &new_accumulator, dense),
                    network.forward_raw_with_dense_ref(turn, &ref_accumulator, dense),
                    "loaded forward mismatch step {step} turn {turn}",
                );
            }
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            state = state.apply(moves.get(seed as usize % moves.len()));
        }
    }

    fn deterministic() -> NetworkV3i {
        let mut ft_weights = vec![0i8; FT_SIZE * Q3_SPARSE_INPUTS];
        for row in 0..FT_SIZE {
            for column in 0..Q3_SPARSE_INPUTS {
                ft_weights[row * Q3_SPARSE_INPUTS + column] =
                    ((row * 7 + column * 3) % 7) as i8 - 3;
            }
        }
        let mut hidden_weights = vec![0i8; HIDDEN_SIZE * (FT_SIZE + Q3_DENSE_INPUTS)];
        for (index, value) in hidden_weights.iter_mut().enumerate() {
            *value = (index % 5) as i8 - 2;
        }
        let output_weights: Vec<i8> =
            (0..HIDDEN_SIZE).map(|index| (index % 5) as i8 - 2).collect();
        let ft_weights_t = transpose_ft_weights_v3i(&ft_weights);
        NetworkV3i {
            ft_weights: ft_weights.into_boxed_slice(),
            ft_weights_t,
            ft_bias: vec![7; FT_SIZE].into_boxed_slice(),
            hidden_weights: hidden_weights.into_boxed_slice(),
            hidden_bias: vec![-9; HIDDEN_SIZE].into_boxed_slice(),
            output_weights: output_weights.into_boxed_slice(),
            output_bias: 3,
            centisteps_per_logit: 300.0,
            digest: "r1-deterministic".to_owned(),
            manifest_digest: "r1-deterministic-manifest".to_owned(),
            bank_inert: false,
            v4f: false,
            path: PathBuf::from("r1-deterministic.qnn"),
        }
    }
}


// ===========================================================================
// QBRNNQ04 CERTIFICATION DRIVER.
//
// AMENDMENT G-14 COMPLIANCE: this certificate RE-RUNS every property it
// reports.  Nothing is recorded-and-trusted.  The one property that is
// legitimately certified-once is the BIT-EXACTNESS DIFFERENTIAL at (256,32)
// over an exhaustive input CLASS (random weight/lane/feature/turn combinations
// including the +/-127 weight extremes and the near-i32-extreme lanes) — G-14
// names exactly that shape of property as the permitted exception because its
// verdict does not depend on any artifact under examination.  Even so, the
// driver re-runs a state-driven differential against the sealed QBRNNQ03
// fixture on every invocation, so the cert never rests solely on the
// certify-once branch.
//
// ZERO TRAINING.  Weights are deterministic PRNG output from a printed seed.
// No labels, no learned parameters, no strength claim.
// ===========================================================================

#[derive(Debug)]
struct Q4GateOutcome {
    name: &'static str,
    expectation: &'static str,
    passed: bool,
    detail: String,
}

fn q4_walk_states(count: usize, mut seed: u64) -> Vec<State> {
    let mut states = Vec::with_capacity(count);
    let mut state = crate::state::start_state();
    while states.len() < count {
        if winner(&state) >= 0 {
            state = crate::state::start_state();
        }
        states.push(state);
        let mut moves = MoveList::new();
        legal_actions(&state, &mut moves);
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        state = state.apply(moves.get(seed as usize % moves.len()));
    }
    states
}

fn q4_manifest_path(path: &Path) -> PathBuf {
    let mut name = OsString::from(path.as_os_str());
    name.push(".manifest.json");
    PathBuf::from(name)
}

fn q4_cleanup(path: &Path) {
    let _ = fs::remove_file(path);
    let _ = fs::remove_file(q4_manifest_path(path));
}

fn q4_rebind_manifest(path: &Path, weights: &NetworkV4Weights, seed: u64) -> Result<(), String> {
    let raw = fs::read(path).map_err(|error| format!("rebind read: {error}"))?;
    let digest = sha256::hex_digest(&raw);
    fs::write(q4_manifest_path(path), weights.manifest_json(&digest, seed))
        .map_err(|error| format!("rebind write: {error}"))
}

/// Run every degenerate fixture for one shape.  EVERY entry must fail-closed;
/// a fixture that loads successfully is a vacuous gate and fails the cert.
fn q4_degenerate_fixtures(
    dir: &Path,
    l1: usize,
    l2: usize,
    seed: u64,
) -> Result<Vec<Q4GateOutcome>, String> {
    let weights = NetworkV4Weights::deterministic(l1, l2, seed);
    let mut outcomes = Vec::new();

    let mutate = |tag: &str,
                      mutation: &dyn Fn(&mut Vec<u8>),
                      rebind: bool|
     -> Result<(String, bool), String> {
        let path = dir.join(format!("q4-{tag}-{l1}.qnn"));
        weights.write(&path, seed)?;
        let mut raw = fs::read(&path).map_err(|error| format!("{tag}: {error}"))?;
        mutation(&mut raw);
        fs::write(&path, &raw).map_err(|error| format!("{tag}: {error}"))?;
        if rebind {
            q4_rebind_manifest(&path, &weights, seed)?;
        }
        let result = NetworkV4::load(&path);
        let refused = result.is_err();
        let detail = match result {
            Ok(_) => "LOADED — gate is vacuous".to_owned(),
            Err(error) => error,
        };
        q4_cleanup(&path);
        Ok((detail, refused))
    };

    for (name, tag, mutation, rebind) in [
        (
            "truncated_blob",
            "trunc",
            &(|raw: &mut Vec<u8>| {
                raw.pop();
            }) as &dyn Fn(&mut Vec<u8>),
            true,
        ),
        (
            "wrong_dims_header",
            "wrongdims",
            &(|raw: &mut Vec<u8>| {
                let other: u32 = if raw.len() == q4_blob_bytes(64, 32) { 128 } else { 64 };
                raw[20..24].copy_from_slice(&other.to_le_bytes());
            }),
            true,
        ),
        (
            "uncertified_shape_header",
            "uncert",
            &(|raw: &mut Vec<u8>| {
                raw[20..24].copy_from_slice(&96u32.to_le_bytes());
            }),
            true,
        ),
        (
            "feature_map_change_header",
            "featmap",
            &(|raw: &mut Vec<u8>| {
                raw[12..16].copy_from_slice(&546u32.to_le_bytes());
            }),
            true,
        ),
        (
            "corrupted_weight_span_digest_gate",
            "corrupt",
            &(|raw: &mut Vec<u8>| {
                raw[HEADER_BYTES + 7] = raw[HEADER_BYTES + 7].wrapping_add(1);
            }),
            false,
        ),
        (
            "wrong_magic",
            "magic",
            &(|raw: &mut Vec<u8>| {
                raw[7] = b'3';
            }),
            true,
        ),
        (
            "wrong_version",
            "version",
            &(|raw: &mut Vec<u8>| {
                raw[8..12].copy_from_slice(&3u32.to_le_bytes());
            }),
            true,
        ),
    ] {
        let (detail, refused) = mutate(tag, mutation, rebind)?;
        outcomes.push(Q4GateOutcome {
            name,
            expectation: "loader REFUSES",
            passed: refused,
            detail,
        });
    }

    // Corrupted weight span WITH the manifest re-bound: the loader accepts by
    // construction, so the ROUND-TRIP COMPARISON is the gate under test.
    let path = dir.join(format!("q4-rtgate-{l1}.qnn"));
    weights.write(&path, seed)?;
    let mut raw = fs::read(&path).map_err(|error| format!("rtgate: {error}"))?;
    raw[HEADER_BYTES + 11] = raw[HEADER_BYTES + 11].wrapping_add(1);
    fs::write(&path, &raw).map_err(|error| format!("rtgate: {error}"))?;
    q4_rebind_manifest(&path, &weights, seed)?;
    let loaded = NetworkV4::load(&path)?;
    let differs = loaded.weights_snapshot() != weights;
    q4_cleanup(&path);
    outcomes.push(Q4GateOutcome {
        name: "corrupted_weight_span_round_trip_gate",
        expectation: "round-trip comparison REPORTS A DIFFERENCE",
        passed: differs,
        detail: if differs {
            "round-trip comparison caught the corrupted span".to_owned()
        } else {
            "round-trip comparison saw no difference — gate is vacuous".to_owned()
        },
    });

    // Forbidden -128 weight.
    let mut poisoned = NetworkV4Weights::deterministic(l1, l2, seed);
    poisoned.ft_weights[3] = -128;
    let path = dir.join(format!("q4-minus128-{l1}.qnn"));
    poisoned.write(&path, seed)?;
    let result = NetworkV4::load(&path);
    let refused = result.is_err();
    let detail = match result {
        Ok(_) => "LOADED — gate is vacuous".to_owned(),
        Err(error) => error,
    };
    q4_cleanup(&path);
    outcomes.push(Q4GateOutcome {
        name: "forbidden_minus_128_weight",
        expectation: "loader REFUSES",
        passed: refused,
        detail,
    });

    Ok(outcomes)
}

/// Certify one shape: round-trip, accumulator-vs-independent-reference,
/// incremental-vs-full-recompute, and the degenerate fixtures.
fn q4_certify_shape(
    dir: &Path,
    l1: usize,
    l2: usize,
    states: &[State],
    roots: &[State],
) -> Result<String, String> {
    let seed = 0x51D3_A9F4_C2E6_B700 ^ (l1 as u64);
    let weights = NetworkV4Weights::deterministic(l1, l2, seed);
    let path = dir.join(format!("q4-cert-{l1}x{l2}.qnn"));
    let digest = weights.write(&path, seed)?;
    let blob_bytes = fs::metadata(&path)
        .map_err(|error| format!("{}: {error}", path.display()))?
        .len() as usize;
    if blob_bytes != q4_blob_bytes(l1, l2) {
        return Err(format!(
            "shape {l1}x{l2}: wrote {blob_bytes} bytes, expected {}",
            q4_blob_bytes(l1, l2)
        ));
    }
    let network = NetworkV4::load(&path)?;
    let round_trip_identical = network.weights_snapshot() == weights;
    let reserialized_identical = network.weights_snapshot().to_blob()
        == fs::read(&path).map_err(|error| format!("{error}"))?;

    let mut accumulator_states = 0usize;
    let mut accumulator_mismatches = 0usize;
    for state in states {
        if winner(state) >= 0 {
            continue;
        }
        let accumulator = network.try_accumulator(state)?;
        if accumulator.lanes().len() != l1 {
            return Err(format!("shape {l1}x{l2}: accumulator width mismatch"));
        }
        if network.try_forward_raw(state, &accumulator)? != network.reference_raw(state)? {
            accumulator_mismatches += 1;
        }
        accumulator_states += 1;
    }

    let mut transitions = 0usize;
    let mut incremental_mismatches = 0usize;
    for root in roots {
        if winner(root) >= 0 {
            continue;
        }
        let baseline = network.try_accumulator(root)?;
        let mut incremental = baseline.clone();
        let mut moves = MoveList::new();
        legal_actions(root, &mut moves);
        for index in 0..moves.len() {
            let action = moves.get(index);
            let child = root.apply(action);
            incremental.try_make(&network, root, action)?;
            let recomputed = network.try_accumulator(&child)?;
            if incremental.lanes() != recomputed.lanes() {
                incremental_mismatches += 1;
            }
            if winner(&child) < 0
                && network.try_forward_raw(&child, &incremental)?
                    != network.reference_raw(&child)?
            {
                incremental_mismatches += 1;
            }
            incremental.try_unmake(&network, root, action)?;
            if incremental.lanes() != baseline.lanes() {
                incremental_mismatches += 1;
            }
            transitions += 1;
        }
    }
    q4_cleanup(&path);

    let fixtures = q4_degenerate_fixtures(dir, l1, l2, seed ^ 0xFFFF)?;
    let fixtures_passed = fixtures.iter().all(|outcome| outcome.passed);
    let mut fixture_json = String::new();
    for (index, outcome) in fixtures.iter().enumerate() {
        if index != 0 {
            fixture_json.push_str(",\n        ");
        }
        fixture_json.push_str("{\"gate\": ");
        push_json_string(&mut fixture_json, outcome.name);
        fixture_json.push_str(", \"expectation\": ");
        push_json_string(&mut fixture_json, outcome.expectation);
        write!(fixture_json, ", \"failed_as_required\": {}, \"detail\": ", outcome.passed)
            .expect("writing to String");
        push_json_string(&mut fixture_json, &outcome.detail);
        fixture_json.push('}');
    }

    let passed = round_trip_identical
        && reserialized_identical
        && accumulator_mismatches == 0
        && incremental_mismatches == 0
        && fixtures_passed
        && accumulator_states > 0
        && transitions > 0;

    Ok(format!(
        r#"{{
      "l1": {l1},
      "l2": {l2},
      "arm": "{arm}",
      "blob_bytes": {blob_bytes},
      "param_count": {params},
      "blob_sha256": "{digest}",
      "prng_seed_u64_hex": "0x{seed:016x}",
      "round_trip_weights_identical": {round_trip_identical},
      "round_trip_reserialized_bytes_identical": {reserialized_identical},
      "accumulator_vs_reference_states": {accumulator_states},
      "accumulator_vs_reference_mismatches": {accumulator_mismatches},
      "incremental_vs_full_transitions": {transitions},
      "incremental_vs_full_mismatches": {incremental_mismatches},
      "degenerate_fixtures": [
        {fixture_json}
      ],
      "shape_certified": {passed}
    }}"#,
        arm = match l1 {
            64 => "FALLBACK-SMALL",
            128 => "PRIMARY",
            256 => "FALLBACK-LARGE (= the QBRNNQ03 shape)",
            _ => "uncertified",
        },
        params = q4_param_count(l1, l2),
    ))
}

/// Re-run the state-driven bit-exactness differential at (256,32) between the
/// FROZEN QBRNNQ03 kernel loaded from the sealed v3i fixture and the new
/// dims-generic QBRNNQ04 kernel carrying the SAME weights.
fn q4_bit_exactness_256(
    dir: &Path,
    q3_blob: &Path,
    states: &[State],
    roots: &[State],
) -> Result<String, String> {
    let frozen = NetworkV3i::load(q3_blob)?;
    let weights = frozen.weights_snapshot_v4();
    let path = dir.join("q4-bitexact-256x32.qnn");
    let digest = weights.write(&path, 0)?;
    let generic = NetworkV4::load(&path)?;

    let mut forward_comparisons = 0usize;
    let mut lane_comparisons = 0usize;
    let mut mismatches = 0usize;
    for state in states {
        if winner(state) >= 0 {
            continue;
        }
        let a = frozen.try_accumulator(state)?;
        let b = generic.try_accumulator(state)?;
        if &a.values[..] != b.lanes() {
            mismatches += 1;
        }
        lane_comparisons += 1;
        if frozen.try_forward_raw(state, &a)? != generic.try_forward_raw(state, &b)? {
            mismatches += 1;
        }
        forward_comparisons += 1;
    }

    let mut transitions = 0usize;
    for root in roots {
        if winner(root) >= 0 {
            continue;
        }
        let mut a = frozen.try_accumulator(root)?;
        let mut b = generic.try_accumulator(root)?;
        let mut moves = MoveList::new();
        legal_actions(root, &mut moves);
        for index in 0..moves.len() {
            let action = moves.get(index);
            let child = root.apply(action);
            a.try_make(&frozen, root, action)?;
            b.try_make(&generic, root, action)?;
            if &a.values[..] != b.lanes() {
                mismatches += 1;
            }
            lane_comparisons += 1;
            if winner(&child) < 0 {
                if frozen.try_forward_raw(&child, &a)? != generic.try_forward_raw(&child, &b)? {
                    mismatches += 1;
                }
                forward_comparisons += 1;
            }
            a.try_unmake(&frozen, root, action)?;
            b.try_unmake(&generic, root, action)?;
            if &a.values[..] != b.lanes() {
                mismatches += 1;
            }
            lane_comparisons += 1;
            transitions += 1;
        }
    }
    q4_cleanup(&path);

    Ok(format!(
        r#"{{
      "source_blob": "{source}",
      "q3_blob_sha256": "{q3_digest}",
      "v4_blob_sha256": "{digest}",
      "weights_identical_by_construction": true,
      "states": {states_len},
      "transitions": {transitions},
      "forward_comparisons": {forward_comparisons},
      "accumulator_lane_comparisons": {lane_comparisons},
      "mismatches": {mismatches},
      "bit_exact": {bit_exact}
    }}"#,
        source = q3_blob.display().to_string().replace('\\', "/"),
        q3_digest = frozen.digest(),
        states_len = states.len(),
        bit_exact = mismatches == 0,
    ))
}

/// Speed table.  Measures the dims-generic path at all three certified shapes
/// and, at (256,32), the compile-time-constant QBRNNQ03 path on the SAME
/// weights, so the dispatch cost of reading L1/L2 from the header is a
/// measured number rather than an assertion.
///
/// PROTOCOL (measured-claims discipline): the four arms are INTERLEAVED
/// within each repeat, so thermal drift and frequency scaling hit all arms
/// alike; min / median / max are all reported, so a claimed difference can be
/// judged against the run-to-run spread instead of being taken on faith.
fn q4_speed_table(
    dir: &Path,
    q3_blob: &Path,
    iterations: u64,
    repeats: usize,
) -> Result<String, String> {
    let frozen = &NetworkV3i::load(q3_blob)?;
    let parent = parse_state(
        "p0=g8;p1=d8;w0=0;w1=1;h=g1,a2,d2,f2,h2,f4,a5,c7,h8;v=f1,b2,g3,h3,c4,b5,a6,e6,f6,e8;t=1",
    )
    .ok_or_else(|| "frozen one-wall benchmark state".to_owned())?;
    let mut legal = MoveList::new();
    legal_actions(&parent, &mut legal);
    let action = (0..legal.len())
        .map(|index| legal.get(index))
        .find(|action| action.kind == ActionKind::Pawn)
        .ok_or_else(|| "benchmark state has a pawn move".to_owned())?;
    let child = parent.apply(action);

    // Build every arm up front so nothing is loaded between measurements.
    let mut generics = Vec::new();
    let mut paths = Vec::new();
    for l1 in Q4_L1_ALLOWED {
        let seed = 0x0BE0_0000 ^ l1 as u64;
        let weights = if l1 == 256 {
            frozen.weights_snapshot_v4()
        } else {
            NetworkV4Weights::deterministic(l1, 32, seed)
        };
        let path = dir.join(format!("q4-speed-{l1}.qnn"));
        weights.write(&path, seed)?;
        generics.push((l1, NetworkV4::load(&path)?));
        paths.push(path);
    }

    let arm_count = generics.len() + 1;
    let frozen_arm = arm_count - 1;
    let generic_256_arm = generics
        .iter()
        .position(|(l1, _)| *l1 == 256)
        .ok_or_else(|| "the 256-wide arm must be measured".to_owned())?;
    let mut forward_samples: Vec<Vec<f64>> = vec![Vec::new(); arm_count];
    let mut incremental_samples: Vec<Vec<f64>> = vec![Vec::new(); arm_count];
    // Sparse update measured on its own: it is the ONLY op whose loop bound
    // becomes runtime data in the dims-generic add_feature, so it isolates
    // the dispatch cost from the interdiction recompute that dominates the
    // incremental op and is byte-identical code on both arms.
    let mut sparse_samples: Vec<Vec<f64>> = vec![Vec::new(); arm_count];
    let mut checksum = 0i64;

    for _ in 0..repeats {
        // --- dims-generic arms ---
        for (arm, (_, network)) in generics.iter().enumerate() {
            let mut accumulator = network.try_accumulator(&parent)?;
            let child_accumulator = network.try_accumulator(&child)?;
            let child_dense = network.dense_inputs_v4(&child, &child_accumulator)?;
            for _ in 0..1_000u64.min(iterations.max(1)) {
                checksum = checksum.wrapping_add(i64::from(black_box(
                    network.try_forward_raw(black_box(&parent), black_box(&accumulator))?,
                )));
            }
            let started = Instant::now();
            for _ in 0..iterations {
                checksum = checksum.wrapping_add(i64::from(black_box(
                    network.forward_raw_with_dense(
                        black_box(child.turn),
                        black_box(&child_accumulator),
                        black_box(child_dense),
                    ),
                )));
            }
            forward_samples[arm].push(started.elapsed().as_secs_f64() * 1e9 / iterations as f64);
            let started = Instant::now();
            for _ in 0..iterations {
                accumulator.try_make(network, &parent, action)?;
                checksum = checksum.wrapping_add(i64::from(black_box(
                    network.try_forward_raw(black_box(&child), black_box(&accumulator))?,
                )));
                accumulator.try_unmake(network, &parent, action)?;
            }
            incremental_samples[arm]
                .push(started.elapsed().as_secs_f64() * 1e9 / iterations as f64);
            let started = Instant::now();
            for _ in 0..iterations {
                accumulator.try_make(network, &parent, action)?;
                black_box(&accumulator);
                accumulator.try_unmake(network, &parent, action)?;
            }
            sparse_samples[arm]
                .push(started.elapsed().as_secs_f64() * 1e9 / (2.0 * iterations as f64));
        }

        // --- compile-time-constant QBRNNQ03 arm, same protocol, open-coded so
        //     the frozen impl is not modified in order to be measured ---
        let mut accumulator = frozen.try_accumulator(&parent)?;
        let child_accumulator = frozen.try_accumulator(&child)?;
        let base_dense = dense_inputs(&child)?;
        let child_dense = [
            base_dense[0],
            base_dense[1],
            base_dense[2],
            base_dense[3],
            base_dense[4],
            base_dense[5],
            child_accumulator.interdiction.a0_q,
            child_accumulator.interdiction.a1_q,
        ];
        for _ in 0..1_000u64.min(iterations.max(1)) {
            checksum = checksum.wrapping_add(i64::from(black_box(
                frozen.try_forward_raw(black_box(&parent), black_box(&accumulator))?,
            )));
        }
        let started = Instant::now();
        for _ in 0..iterations {
            checksum = checksum.wrapping_add(i64::from(black_box(
                frozen.forward_raw_with_dense(
                    black_box(child.turn),
                    black_box(&child_accumulator),
                    black_box(child_dense),
                ),
            )));
        }
        forward_samples[frozen_arm]
            .push(started.elapsed().as_secs_f64() * 1e9 / iterations as f64);
        let started = Instant::now();
        for _ in 0..iterations {
            accumulator.try_make(frozen, &parent, action)?;
            checksum = checksum.wrapping_add(i64::from(black_box(
                frozen.try_forward_raw(black_box(&child), black_box(&accumulator))?,
            )));
            accumulator.try_unmake(frozen, &parent, action)?;
        }
        incremental_samples[frozen_arm]
            .push(started.elapsed().as_secs_f64() * 1e9 / iterations as f64);
        let started = Instant::now();
        for _ in 0..iterations {
            accumulator.try_make(frozen, &parent, action)?;
            black_box(&accumulator);
            accumulator.try_unmake(frozen, &parent, action)?;
        }
        sparse_samples[frozen_arm]
            .push(started.elapsed().as_secs_f64() * 1e9 / (2.0 * iterations as f64));
    }

    for path in &paths {
        q4_cleanup(path);
    }

    fn stats(samples: &[f64]) -> (f64, f64, f64) {
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
        (sorted[0], sorted[sorted.len() / 2], sorted[sorted.len() - 1])
    }

    let mut rows = String::new();
    for (arm, (l1, _)) in generics.iter().enumerate() {
        let (fmin, fmed, fmax) = stats(&forward_samples[arm]);
        let (imin, imed, imax) = stats(&incremental_samples[arm]);
        let (smin, smed, smax) = stats(&sparse_samples[arm]);
        if !rows.is_empty() {
            rows.push_str(",\n        ");
        }
        write!(
            rows,
            r#"{{"path": "dims-generic QBRNNQ04", "arm": "{arm_name}", "l1": {l1}, "l2": 32, "params": {params}, "blob_bytes": {bytes}, "forward_only_ns": {{"min": {fmin:.1}, "median": {fmed:.1}, "max": {fmax:.1}}}, "incremental_total_ns": {{"min": {imin:.1}, "median": {imed:.1}, "max": {imax:.1}}}, "sparse_update_ns": {{"min": {smin:.1}, "median": {smed:.1}, "max": {smax:.1}}}}}"#,
            arm_name = match l1 {
                64 => "FALLBACK-SMALL",
                128 => "PRIMARY",
                _ => "FALLBACK-LARGE",
            },
            params = q4_param_count(*l1, 32),
            bytes = q4_blob_bytes(*l1, 32),
        )
        .expect("writing to String");
    }
    let (fmin_c, fmed_c, fmax_c) = stats(&forward_samples[frozen_arm]);
    let (imin_c, imed_c, imax_c) = stats(&incremental_samples[frozen_arm]);
    let (smin_c, smed_c, smax_c) = stats(&sparse_samples[frozen_arm]);
    write!(
        rows,
        ",\n        {{\"path\": \"compile-time-constant QBRNNQ03\", \"arm\": \"frozen operative ABI\", \"l1\": 256, \"l2\": 32, \"params\": {params}, \"blob_bytes\": {bytes}, \"forward_only_ns\": {{\"min\": {fmin_c:.1}, \"median\": {fmed_c:.1}, \"max\": {fmax_c:.1}}}, \"incremental_total_ns\": {{\"min\": {imin_c:.1}, \"median\": {imed_c:.1}, \"max\": {imax_c:.1}}}, \"sparse_update_ns\": {{\"min\": {smin_c:.1}, \"median\": {smed_c:.1}, \"max\": {smax_c:.1}}}}}",
        params = q4_param_count(256, 32),
        bytes = Q3_BLOB_BYTES,
    )
    .expect("writing to String");
    black_box(checksum);

    let (fmin_g, fmed_g, fmax_g) = stats(&forward_samples[generic_256_arm]);
    let (imin_g, imed_g, imax_g) = stats(&incremental_samples[generic_256_arm]);
    let (smin_g, smed_g, smax_g) = stats(&sparse_samples[generic_256_arm]);
    let forward_overlap = fmin_g <= fmax_c && fmin_c <= fmax_g;
    let incremental_overlap = imin_g <= imax_c && imin_c <= imax_g;
    let sparse_overlap = smin_g <= smax_c && smin_c <= smax_g;

    Ok(format!(
        r#"{{
      "protocol": "{repeats} INTERLEAVED repeats x {iterations} iterations per op; all four arms measured inside each repeat so drift hits them alike; min/median/max reported",
      "rows": [
        {rows}
      ],
      "dispatch_cost_at_256": {{
        "note": "same weights on both arms (the dims-generic blob is built FROM the frozen QBRNNQ03 blob), so any difference is dispatch, not arithmetic",
        "forward_only_median_ns_delta": {fdelta:.1},
        "forward_only_median_ratio": {fratio:.4},
        "forward_only_best_ns_delta": {fbest:.1},
        "forward_only_ranges_overlap": {forward_overlap},
        "incremental_total_median_ns_delta": {idelta:.1},
        "incremental_total_median_ratio": {iratio:.4},
        "incremental_total_best_ns_delta": {ibest:.1},
        "incremental_total_ranges_overlap": {incremental_overlap},
        "sparse_update_median_ns_delta": {sdelta:.1},
        "sparse_update_median_ratio": {sratio:.4},
        "sparse_update_best_ns_delta": {sbest:.1},
        "sparse_update_ranges_overlap": {sparse_overlap},
        "reading": "positive = the dims-generic path is SLOWER. Where ranges_overlap is true the sign is not preserved across the observed spread, so the delta is REPORTED, not claimed as a cost."
      }},
      "venue_note": "laptop venue, not P-core-pinned; ratios transfer, nanoseconds do not (A6/R6). Speed only; no strength claim."
    }}"#,
        fdelta = fmed_g - fmed_c,
        fratio = fmed_g / fmed_c,
        fbest = fmin_g - fmin_c,
        idelta = imed_g - imed_c,
        iratio = imed_g / imed_c,
        ibest = imin_g - imin_c,
        sdelta = smed_g - smed_c,
        sratio = smed_g / smed_c,
        sbest = smin_g - smin_c,
    ))
}

/// THE CERTIFICATE.  Re-runs every reported property (amendment G-14).
pub fn q4_certification_report(
    repo_root: &Path,
    bench_iterations: u64,
    bench_repeats: usize,
) -> Result<String, String> {
    let dir = std::env::temp_dir().join(format!("qbr-abi-v4-cert-{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    let q3_blob = repo_root
        .join("results")
        .join("nnue_v3i_seal")
        .join("nnue_v3i_synthetic_fixture.qnn");

    let mut states = bench_positions()?;
    states.extend(q4_walk_states(120, 0x9E37_79B9_7F4A_7C15));
    let roots: Vec<State> = states.iter().cloned().take(60).collect();

    let mut shapes = String::new();
    for l1 in Q4_L1_ALLOWED {
        if !shapes.is_empty() {
            shapes.push_str(",\n    ");
        }
        shapes.push_str(&q4_certify_shape(&dir, l1, 32, &states, &roots)?);
    }
    let bit_exact = q4_bit_exactness_256(&dir, &q3_blob, &states, &roots)?;
    let speed = q4_speed_table(&dir, &q3_blob, bench_iterations, bench_repeats)?;
    let _ = fs::remove_dir_all(&dir);

    Ok(format!(
        r#"{{
  "schema": "qbr-nnue-abi-v4-certification-v1",
  "rerun_policy": "AMENDMENT G-14: every property in this document is RE-RUN by the command that produced it. The only certify-once property is the exhaustive-class bit-exactness differential in the test suite (nnue::v4_kernel_diff), which G-14 names as the permitted input-invariant exception; a state-driven differential is re-run here regardless.",
  "abi": {{
    "magic": "QBRNNQ04",
    "version": 4,
    "supersedes_nothing": "QBRNNQ02 and QBRNNQ03 remain loadable and untouched",
    "shape_source": "dims[2] = L1 and dims[3] = L2 are READ FROM THE 48-BYTE HEADER; the payload length must equal q4_blob_bytes(L1, L2)",
    "certified_shapes": [[64, 32], [128, 32], [256, 32]],
    "header_layout": "magic[8] | version u32 | dims[5] u32 | scales[4] f32 (unchanged from QBRNNQ03)"
  }},
  "feature_map": {{
    "unchanged": true,
    "sparse_inputs": {sparse},
    "dense_inputs": {dense},
    "feature_convention": "{convention}",
    "feature_schema_sha256": "{schema_digest}",
    "note": "identical to QBRNNQ03; the v4 manifest body is validated by the SAME validate_manifest_body_v3i function, so the v3i census (164/547 never-fire, 18 impossible) and tools/v3i_encoder_bridge.py remain valid without re-derivation"
  }},
  "shapes": [
    {shapes}
  ],
  "bit_exactness_256_rerun": {bit_exact},
  "speed": {speed},
  "training": {{"training": "none", "labels": "none", "learned_weights": "none", "default_on": false, "strength_claim": "none"}}
}}
"#,
        sparse = Q4_SPARSE_INPUTS,
        dense = Q4_DENSE_INPUTS,
        convention = Q3_FEATURE_CONVENTION,
        schema_digest = q3_feature_schema_sha256(),
    ))
}

// ===========================================================================
// QBRNNQ04 test-only constructors and mutants.
//
// `from_parts_for_test` is the ONLY way to build a NetworkV4 without going
// through the loader, and it is compiled out of every shipping binary.  The
// mutants below exist so each certification gate has a DEGENERATE FIXTURE
// that makes it FAIL — a gate that cannot fail is not a gate.
// ===========================================================================
#[cfg(test)]
impl NetworkV4 {
    fn from_weights_for_test(weights: &NetworkV4Weights) -> Self {
        let ft_weights_t = transpose_ft_weights_v4(&weights.ft_weights, weights.l1);
        Self {
            l1: weights.l1,
            l2: weights.l2,
            ft_weights: weights.ft_weights.clone().into_boxed_slice(),
            ft_weights_t,
            ft_bias: weights.ft_bias.clone().into_boxed_slice(),
            hidden_weights: weights.hidden_weights.clone().into_boxed_slice(),
            hidden_bias: weights.hidden_bias.clone().into_boxed_slice(),
            output_weights: weights.output_weights.clone().into_boxed_slice(),
            output_bias: weights.output_bias,
            centisteps_per_logit: weights.centisteps_per_logit,
            digest: "v4-test".to_owned(),
            manifest_digest: "v4-test-manifest".to_owned(),
            path: PathBuf::from("v4-test.qnn"),
        }
    }

    /// DEGENERATE FIXTURE: break the transpose invariant at one entry.  The
    /// accumulator reads `ft_weights_t`; the independent reference reads
    /// `ft_weights`.  A mutant here MUST make the accumulator-vs-reference
    /// gate fail, or that gate is vacuous.
    fn mutant_broken_transpose(&self, feature: usize, lane: usize) -> Self {
        let mut mutant = self.clone();
        let index = feature * self.l1 + lane;
        mutant.ft_weights_t[index] = mutant.ft_weights_t[index].wrapping_add(1).min(127);
        if mutant.ft_weights_t[index] == self.ft_weights_t[index] {
            mutant.ft_weights_t[index] -= 1;
        }
        mutant
    }
}

#[cfg(test)]
impl AccumulatorV4 {
    fn from_lanes_for_test(values: Vec<i32>) -> Self {
        Self {
            values: values.into_boxed_slice(),
            interdiction: InterdictionFeatures::ZERO,
        }
    }

    /// DEGENERATE FIXTURE for the incremental-equals-full gate.
    fn perturb_lane_for_test(&mut self, lane: usize) {
        self.values[lane] = self.values[lane].wrapping_add(1);
    }
}

/// QBRNNQ04 BIT-EXACTNESS DIFFERENTIAL (G-2 / G-5).
///
/// Every test here drives the FROZEN QBRNNQ03 production kernel (`NetworkV3i`,
/// itself proven bit-exact to the sealed 28c5c2ed kernel by `r1_kernel_diff`)
/// and the NEW dims-generic QBRNNQ04 kernel (`NetworkV4`) at L1=256, L2=32 on
/// identical weights and identical inputs, and requires BIT-EXACT equality of
/// every accumulator lane and every raw output.  Any mismatch means the bump
/// is not dims-only and must not merge.
///
/// Counts are reduced under `debug_assertions` so plain `cargo test` stays
/// usable; the certification evidence is the `cargo test --release` run.
#[cfg(test)]
mod v4_kernel_diff {
    use super::*;
    use crate::bench::bench_positions;
    use crate::movegen::{legal_actions, MoveList};
    use crate::state::start_state;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn weight(&mut self) -> i8 {
            ((self.next() % 255) as i16 - 127) as i8
        }
    }

    #[derive(Clone, Copy)]
    enum Pattern {
        Random,
        AllMax,
        AllMin,
        Checkerboard,
    }

    fn pick(rng: &mut Rng, pattern: Pattern, index: usize) -> i8 {
        match pattern {
            Pattern::Random => rng.weight(),
            Pattern::AllMax => 127,
            Pattern::AllMin => -127,
            Pattern::Checkerboard => {
                if index % 2 == 0 {
                    127
                } else {
                    -127
                }
            }
        }
    }

    /// One weight set, materialized as BOTH a frozen QBRNNQ03 network and a
    /// dims-generic QBRNNQ04 network at (256, 32).  Byte-for-byte the same
    /// weights, so any output difference is a kernel difference.
    fn twin(seed: u64, pattern: Pattern) -> (NetworkV3i, NetworkV4) {
        let mut rng = Rng(seed | 1);
        let ft_weights: Vec<i8> = (0..FT_SIZE * Q3_SPARSE_INPUTS)
            .map(|index| pick(&mut rng, pattern, index))
            .collect();
        let hidden_weights: Vec<i8> = (0..HIDDEN_SIZE * (FT_SIZE + Q3_DENSE_INPUTS))
            .map(|index| pick(&mut rng, pattern, index))
            .collect();
        let output_weights: Vec<i8> = (0..HIDDEN_SIZE)
            .map(|index| match pattern {
                Pattern::Checkerboard => rng.weight(),
                other => pick(&mut rng, other, index),
            })
            .collect();
        let bias_span: u64 = match pattern {
            Pattern::Random => 2_001,
            _ => 200_001,
        };
        let ft_bias: Vec<i32> = (0..FT_SIZE)
            .map(|_| (rng.next() % bias_span) as i32 - (bias_span as i32 - 1) / 2)
            .collect();
        let hidden_bias: Vec<i32> = (0..HIDDEN_SIZE)
            .map(|_| (rng.next() % bias_span) as i32 - (bias_span as i32 - 1) / 2)
            .collect();
        let output_bias = (rng.next() % bias_span) as i32 - (bias_span as i32 - 1) / 2;

        let v3i = NetworkV3i {
            ft_weights: ft_weights.clone().into_boxed_slice(),
            ft_weights_t: transpose_ft_weights_v3i(&ft_weights),
            ft_bias: ft_bias.clone().into_boxed_slice(),
            hidden_weights: hidden_weights.clone().into_boxed_slice(),
            hidden_bias: hidden_bias.clone().into_boxed_slice(),
            output_weights: output_weights.clone().into_boxed_slice(),
            output_bias,
            centisteps_per_logit: 300.0,
            digest: "v4-diff".to_owned(),
            manifest_digest: "v4-diff-manifest".to_owned(),
            bank_inert: false,
            v4f: false,
            path: PathBuf::from("v4-diff.qnn"),
        };
        let v4 = NetworkV4::from_weights_for_test(&NetworkV4Weights {
            l1: FT_SIZE,
            l2: HIDDEN_SIZE,
            ft_weights,
            ft_bias,
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
            centisteps_per_logit: 300.0,
        });
        (v3i, v4)
    }

    fn twins() -> Vec<(NetworkV3i, NetworkV4)> {
        let mut networks = vec![
            twin(0xB4B4_0001, Pattern::AllMax),
            twin(0xB4B4_0002, Pattern::AllMin),
            twin(0xB4B4_0003, Pattern::Checkerboard),
        ];
        for seed in 0..17u64 {
            networks.push(twin(0xC0FE_0000 ^ seed, Pattern::Random));
        }
        networks
    }

    fn lane_value(rng: &mut Rng, class: u64, allow_extreme: bool) -> i32 {
        match class % if allow_extreme { 5 } else { 4 } {
            0 => (rng.next() % 65) as i32,
            1 => (rng.next() % 129) as i32 - 64,
            2 => ((rng.next() % (1 << 17)) as i32) - (1 << 16),
            3 => {
                let magnitude = (rng.next() % (1 << 30)) as i32;
                if rng.next() % 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            }
            _ => {
                if rng.next() % 2 == 0 {
                    i32::MAX - (rng.next() % 100) as i32
                } else {
                    i32::MIN + (rng.next() % 100) as i32
                }
            }
        }
    }

    fn v3i_accumulator(values: [i32; FT_SIZE]) -> AccumulatorV3i {
        AccumulatorV3i {
            values,
            interdiction: InterdictionFeatures::ZERO,
        }
    }

    #[test]
    fn v4_transposed_table_matches_the_frozen_one() {
        for (v3i, v4) in twins() {
            assert_eq!(v4.l1, FT_SIZE);
            assert_eq!(v4.l2, HIDDEN_SIZE);
            assert_eq!(v4.ft_weights_t.as_ref(), v3i.ft_weights_t.as_ref());
            assert_eq!(v4.ft_weights.as_ref(), v3i.ft_weights.as_ref());
        }
    }

    /// (a) Random battery: >= 1,000,000 random weight/lane/feature/turn
    /// combinations in release (500,000 forward + 500,000 add_feature +
    /// 4,000 refresh sequences), covering +/-127 weight extremes, both turns,
    /// features 0/STM/546, both signs, and near-i32-extreme lanes that trip
    /// the checked_add refusal in BOTH kernels.
    #[test]
    fn v4_kernel_diff_random_battery() {
        let networks = twins();
        let forward_combos: usize = if cfg!(debug_assertions) { 4_000 } else { 500_000 };
        let add_combos: usize = if cfg!(debug_assertions) { 4_000 } else { 500_000 };
        let refresh_combos: usize = if cfg!(debug_assertions) { 40 } else { 4_000 };
        let mut rng = Rng(0x4B14_D1FF);
        let mut forward_checked = 0usize;
        let mut add_checked = 0usize;
        let mut add_refusals = 0usize;
        let mut refresh_checked = 0usize;

        for combo in 0..forward_combos {
            let (v3i, v4) = &networks[combo % networks.len()];
            let mut values = [0i32; FT_SIZE];
            for lane in values.iter_mut() {
                let class = rng.next();
                *lane = lane_value(&mut rng, class, false);
            }
            let mut dense = [0i32; Q3_DENSE_INPUTS];
            for value in dense.iter_mut() {
                *value = (rng.next() % 65) as i32;
            }
            let turn = (rng.next() % 2) as u8;
            let frozen = v3i.forward_raw_with_dense(turn, &v3i_accumulator(values), dense);
            let generic = v4.forward_raw_with_dense(
                turn,
                &AccumulatorV4::from_lanes_for_test(values.to_vec()),
                dense,
            );
            assert_eq!(
                frozen, generic,
                "v4 dims-generic forward differs from frozen QBRNNQ03 at combo {combo} turn {turn}",
            );
            forward_checked += 1;
        }

        for combo in 0..add_combos {
            let (v3i, v4) = &networks[combo % networks.len()];
            // The near-i32-extreme class is chosen PER COMBO, not per lane:
            // drawn per lane it would refuse on essentially every combo and
            // the successful-add comparison would never run.  This way ~1/3
            // of combos exercise the checked_add refusal lane and ~2/3
            // exercise the applied-delta lane comparison.
            let extreme_combo = rng.next() % 3 == 0;
            let mut values = [0i32; FT_SIZE];
            for lane in values.iter_mut() {
                let class = rng.next();
                *lane = lane_value(&mut rng, class, extreme_combo);
            }
            let feature = match rng.next() % 8 {
                0 => 0,
                1 => STM,
                2 => Q3_SPARSE_INPUTS - 1,
                3 => Q3_B0H,
                4 => Q3_B1V,
                _ => (rng.next() as usize) % Q3_SPARSE_INPUTS,
            };
            let sign: i32 = if rng.next() % 2 == 0 { 1 } else { -1 };
            let mut frozen = v3i_accumulator(values);
            let mut generic = AccumulatorV4::from_lanes_for_test(values.to_vec());
            let frozen_result = frozen.add_feature(v3i, feature, sign);
            let generic_result = generic.add_feature(v4, feature, sign);
            assert_eq!(
                frozen_result.is_ok(),
                generic_result.is_ok(),
                "checked_add refusal disagreement at combo {combo} feature {feature} sign {sign}",
            );
            if frozen_result.is_err() {
                add_refusals += 1;
                // Frozen contract: no mutation on refusal.
                assert_eq!(frozen.values, values);
                assert_eq!(generic.values.as_ref(), &values[..]);
            }
            assert_eq!(
                &frozen.values[..],
                generic.values.as_ref(),
                "accumulator lanes differ at combo {combo} feature {feature} sign {sign}",
            );
            add_checked += 1;
        }

        for combo in 0..refresh_combos {
            let (v3i, v4) = &networks[combo % networks.len()];
            let count = match combo % 4 {
                0 => 0,
                1 => Q3_SPARSE_INPUTS,
                2 => 1,
                _ => (rng.next() as usize) % 40,
            };
            let mut frozen = v3i_accumulator({
                let mut values = [0i32; FT_SIZE];
                values.copy_from_slice(&v3i.ft_bias);
                values
            });
            let mut generic = AccumulatorV4::from_lanes_for_test(v4.ft_bias.to_vec());
            for step in 0..count {
                let feature = if count == Q3_SPARSE_INPUTS {
                    step
                } else {
                    (rng.next() as usize) % Q3_SPARSE_INPUTS
                };
                let frozen_result = frozen.add_feature(v3i, feature, 1);
                let generic_result = generic.add_feature(v4, feature, 1);
                assert_eq!(frozen_result.is_ok(), generic_result.is_ok());
                if frozen_result.is_err() {
                    break;
                }
            }
            assert_eq!(&frozen.values[..], generic.values.as_ref());
            for turn in [0u8, 1u8] {
                let dense = [1i32, 2, 3, 4, 5, 6, 7, 8];
                assert_eq!(
                    v3i.forward_raw_with_dense(turn, &frozen, dense),
                    v4.forward_raw_with_dense(
                        turn,
                        &AccumulatorV4::from_lanes_for_test(generic.values.to_vec()),
                        dense
                    ),
                );
            }
            refresh_checked += 1;
        }

        assert_eq!(forward_checked, forward_combos);
        assert_eq!(add_checked, add_combos);
        assert_eq!(refresh_checked, refresh_combos);
        if !cfg!(debug_assertions) {
            assert!(
                add_refusals > 100_000 && add_refusals < add_combos - 100_000,
                "add battery is one-sided: {add_refusals} refusals out of {add_combos}",
            );
            eprintln!(
                "v4_kernel_diff_random_battery forward={forward_checked} add={add_checked} refusals={add_refusals} refresh={refresh_checked} total={}",
                forward_checked + add_checked + refresh_checked
            );
        }
    }

    fn walk_states(count: usize, mut seed: u64) -> Vec<State> {
        let mut states = Vec::with_capacity(count);
        let mut state = start_state();
        while states.len() < count {
            if winner(&state) >= 0 {
                state = start_state();
            }
            states.push(state);
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            state = state.apply(moves.get(seed as usize % moves.len()));
        }
        states
    }

    /// (b) Real-position sweep THROUGH THE INCREMENTAL UPDATE PATH: every
    /// bench root plus a random walk, and at each root every legal action
    /// make/forward/unmake on both kernels, lane-for-lane and raw-for-raw.
    #[test]
    fn v4_kernel_diff_real_position_incremental_sweep() {
        let (v3i, v4) = twin(0x5EA1_0007, Pattern::Random);
        let mut roots: Vec<State> = bench_positions().expect("bench positions");
        roots.extend(walk_states(if cfg!(debug_assertions) { 20 } else { 120 }, 0x9E37_79B9));
        let mut transitions = 0usize;
        let mut make_checks = 0usize;
        let mut unmake_checks = 0usize;
        for root in &roots {
            if winner(root) >= 0 {
                continue;
            }
            let mut frozen = match v3i.try_accumulator(root) {
                Ok(accumulator) => accumulator,
                Err(_) => continue,
            };
            let mut generic = v4.try_accumulator(root).expect("v4 accumulator");
            assert_eq!(&frozen.values[..], generic.values.as_ref());
            assert_eq!(
                v3i.try_forward_raw(root, &frozen).unwrap(),
                v4.try_forward_raw(root, &generic).unwrap(),
            );
            let mut moves = MoveList::new();
            legal_actions(root, &mut moves);
            for index in 0..moves.len() {
                let action = moves.get(index);
                let child = root.apply(action);
                frozen.try_make(&v3i, root, action).unwrap();
                generic.try_make(&v4, root, action).unwrap();
                assert_eq!(
                    &frozen.values[..],
                    generic.values.as_ref(),
                    "make lanes differ at {root:?} action {index}",
                );
                assert_eq!(frozen.interdiction, generic.interdiction);
                if winner(&child) < 0 {
                    assert_eq!(
                        v3i.try_forward_raw(&child, &frozen).unwrap(),
                        v4.try_forward_raw(&child, &generic).unwrap(),
                        "child raw differs at {root:?} action {index}",
                    );
                }
                make_checks += 1;
                frozen.try_unmake(&v3i, root, action).unwrap();
                generic.try_unmake(&v4, root, action).unwrap();
                assert_eq!(&frozen.values[..], generic.values.as_ref());
                unmake_checks += 1;
                transitions += 1;
            }
        }
        assert!(transitions > 500, "sweep too small: {transitions}");
        eprintln!(
            "v4_kernel_diff_real_position_incremental_sweep roots={} transitions={transitions} make={make_checks} unmake={unmake_checks}",
            roots.len()
        );
    }

    /// The differential is not vacuous: a one-bit weight perturbation in the
    /// v4 network MUST make the comparison fail.
    #[test]
    fn v4_kernel_diff_fails_on_a_perturbed_weight() {
        let (v3i, v4) = twin(0x0BAD_0001, Pattern::Random);
        let mut mutant = v4.clone();
        // A one-unit output-bias shift: the smallest perturbation that is
        // guaranteed to move the raw output, so a PASS here means the
        // comparison really is bit-level and not merely approximate.
        mutant.output_bias = mutant.output_bias.wrapping_add(1);
        let state = start_state();
        let frozen = v3i.try_accumulator(&state).unwrap();
        let generic = v4.try_accumulator(&state).unwrap();
        let mutated = mutant.try_accumulator(&state).unwrap();
        assert_eq!(
            v3i.try_forward_raw(&state, &frozen).unwrap(),
            v4.try_forward_raw(&state, &generic).unwrap(),
        );
        assert_ne!(
            v3i.try_forward_raw(&state, &frozen).unwrap(),
            mutant.try_forward_raw(&state, &mutated).unwrap(),
            "DEGENERATE FIXTURE DID NOT FAIL: the bit-exactness gate is vacuous",
        );
    }
}

/// QBRNNQ04 PER-SHAPE CERTIFICATION.
///
/// For each certified shape: round-trip integrity (write -> read -> identical
/// weights), accumulator correctness against the independent i64 reference,
/// and incremental-update equivalence to full recompute.  Each gate is paired
/// with a DEGENERATE FIXTURE that makes it fail.
#[cfg(test)]
mod v4_shape_cert {
    use super::*;
    use crate::movegen::{legal_actions, MoveList};
    use crate::state::start_state;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temporary_stem(tag: &str) -> PathBuf {
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "qbr-nnue-v4-{tag}-{}-{unique}.qnn",
            std::process::id()
        ))
    }

    fn cleanup(path: &Path) {
        let _ = fs::remove_file(path);
        let mut manifest = OsString::from(path.as_os_str());
        manifest.push(".manifest.json");
        let _ = fs::remove_file(PathBuf::from(manifest));
    }

    fn manifest_path(path: &Path) -> PathBuf {
        let mut name = OsString::from(path.as_os_str());
        name.push(".manifest.json");
        PathBuf::from(name)
    }

    /// Re-digest a mutated blob into its manifest so the SHA-256 gate stops
    /// masking the gate actually under test.
    fn rebind_manifest(path: &Path, weights: &NetworkV4Weights, seed: u64) {
        let raw = fs::read(path).unwrap();
        let digest = sha256::hex_digest(&raw);
        fs::write(manifest_path(path), weights.manifest_json(&digest, seed)).unwrap();
    }

    fn walk_states(count: usize, mut seed: u64) -> Vec<State> {
        let mut states = Vec::with_capacity(count);
        let mut state = start_state();
        while states.len() < count {
            if winner(&state) >= 0 {
                state = start_state();
            }
            states.push(state);
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            state = state.apply(moves.get(seed as usize % moves.len()));
        }
        states
    }

    #[test]
    fn v4_blob_arithmetic_matches_the_sealed_shapes() {
        assert_eq!(q4_blob_bytes(256, 32), Q3_BLOB_BYTES);
        assert_eq!(q4_blob_bytes(128, 32), 75_092);
        assert_eq!(q4_blob_bytes(64, 32), 37_780);
        // G-4 quotes 74,561 parameters for PRIMARY [547,8,128,32,1].
        assert_eq!(q4_param_count(128, 32), 74_561);
        assert_eq!(q4_param_count(64, 32), 37_441);
        assert_eq!(q4_param_count(256, 32), 148_801);
        assert!(q4_shape_is_certified(64, 32));
        assert!(q4_shape_is_certified(128, 32));
        assert!(q4_shape_is_certified(256, 32));
        assert!(!q4_shape_is_certified(96, 32));
        assert!(!q4_shape_is_certified(128, 16));
    }

    /// GATE 1 — round-trip integrity, all three certified shapes.
    #[test]
    fn v4_round_trip_is_byte_exact_for_every_certified_shape() {
        for l1 in Q4_L1_ALLOWED {
            let seed = 0x51D3_A9F4_C2E6_B700 ^ l1 as u64;
            let weights = NetworkV4Weights::deterministic(l1, 32, seed);
            let path = temporary_stem(&format!("rt{l1}"));
            let digest = weights.write(&path, seed).unwrap();
            assert_eq!(
                fs::metadata(&path).unwrap().len() as usize,
                q4_blob_bytes(l1, 32)
            );
            let loaded = NetworkV4::load(&path).unwrap();
            assert_eq!(loaded.l1(), l1);
            assert_eq!(loaded.l2(), 32);
            assert_eq!(loaded.digest(), digest);
            assert_eq!(loaded.param_count(), q4_param_count(l1, 32));
            assert_eq!(
                loaded.weights_snapshot(),
                weights,
                "round trip lost weights at L1={l1}",
            );
            // Re-serializing the loaded network reproduces the blob byte-for-byte.
            assert_eq!(loaded.weights_snapshot().to_blob(), fs::read(&path).unwrap());
            cleanup(&path);
        }
    }

    /// GATE 1 DEGENERATE FIXTURES — each must FAIL.
    #[test]
    fn v4_round_trip_degenerate_fixtures_fail_as_required() {
        let l1 = 128usize;
        let seed = 0xDEAD_BEEF_0000_0001;
        let weights = NetworkV4Weights::deterministic(l1, 32, seed);

        // (a) TRUNCATED BLOB: one byte short of the declared shape.
        let path = temporary_stem("trunc");
        weights.write(&path, seed).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw.pop();
        fs::write(&path, &raw).unwrap();
        rebind_manifest(&path, &weights, seed);
        let error = NetworkV4::load(&path).unwrap_err();
        assert!(
            error.contains("payload length"),
            "truncated blob was not refused for length: {error}",
        );
        cleanup(&path);

        // (b) WRONG-DIMS HEADER: header claims L1=64 while the payload is a
        // 128-wide blob.  The shape is certified, so only the length
        // cross-check can catch it — and it must.
        let path = temporary_stem("wrongdims");
        weights.write(&path, seed).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw[20..24].copy_from_slice(&64u32.to_le_bytes());
        fs::write(&path, &raw).unwrap();
        rebind_manifest(&path, &weights, seed);
        let error = NetworkV4::load(&path).unwrap_err();
        // The manifest binds architecture.dims and the payload length binds
        // the shape; a header that disagrees with either is refused.  Both
        // refusals are acceptable evidence, silence is not.
        assert!(
            error.contains("dims") || error.contains("payload length"),
            "wrong-dims header was not refused: {error}",
        );
        cleanup(&path);

        // (c) UNCERTIFIED SHAPE in the header.
        let path = temporary_stem("uncertified");
        weights.write(&path, seed).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw[20..24].copy_from_slice(&96u32.to_le_bytes());
        fs::write(&path, &raw).unwrap();
        rebind_manifest(&path, &weights, seed);
        let error = NetworkV4::load(&path).unwrap_err();
        assert!(
            error.contains("not a certified shape"),
            "uncertified shape was not refused: {error}",
        );
        cleanup(&path);

        // (d) FEATURE-MAP CHANGE smuggled into a dims-only ABI.
        let path = temporary_stem("featmap");
        weights.write(&path, seed).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw[12..16].copy_from_slice(&546u32.to_le_bytes());
        fs::write(&path, &raw).unwrap();
        rebind_manifest(&path, &weights, seed);
        let error = NetworkV4::load(&path).unwrap_err();
        assert!(
            error.contains("DIMS-ONLY"),
            "feature-map change was not refused: {error}",
        );
        cleanup(&path);

        // (e) CORRUPTED WEIGHT SPAN, digest left alone: the SHA-256 gate fires.
        let path = temporary_stem("corrupt");
        weights.write(&path, seed).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw[HEADER_BYTES + 1_234] = raw[HEADER_BYTES + 1_234].wrapping_add(1);
        fs::write(&path, &raw).unwrap();
        let error = NetworkV4::load(&path).unwrap_err();
        assert!(
            error.contains("SHA-256"),
            "corrupted weight span passed the digest gate: {error}",
        );

        // (f) CORRUPTED WEIGHT SPAN with the manifest re-bound: the loader now
        // accepts, and the ROUND-TRIP COMPARISON is the gate that must fail.
        rebind_manifest(&path, &weights, seed);
        let loaded = NetworkV4::load(&path).unwrap();
        assert_ne!(
            loaded.weights_snapshot(),
            weights,
            "DEGENERATE FIXTURE DID NOT FAIL: the round-trip gate is vacuous",
        );
        cleanup(&path);

        // (g) CROSS-ABI: a QBRNNQ03 blob must not load as v4, and vice versa.
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let q3 = repo_root
            .join("results")
            .join("nnue_v3i_seal")
            .join("nnue_v3i_synthetic_fixture.qnn");
        let error = NetworkV4::load(&q3).unwrap_err();
        assert!(error.contains("bad v4 NNUE magic"), "{error}");
        let path = temporary_stem("crossabi");
        NetworkV4Weights::deterministic(256, 32, seed)
            .write(&path, seed)
            .unwrap();
        let error = NetworkV3i::load(&path).unwrap_err();
        assert!(error.contains("magic") || error.contains("manifest"), "{error}");
        cleanup(&path);
    }

    /// GATE 2 — accumulator correctness against the independent reference,
    /// all three certified shapes, on real positions.
    #[test]
    fn v4_accumulator_matches_the_independent_reference_for_every_shape() {
        let states = walk_states(if cfg!(debug_assertions) { 40 } else { 200 }, 0xA11C_E5EE);
        for l1 in Q4_L1_ALLOWED {
            let weights = NetworkV4Weights::deterministic(l1, 32, 0x1234_5678_9ABC_DEF0 ^ l1 as u64);
            let network = NetworkV4::from_weights_for_test(&weights);
            let mut checked = 0usize;
            for state in &states {
                if winner(state) >= 0 {
                    continue;
                }
                let accumulator = network.try_accumulator(state).unwrap();
                assert_eq!(accumulator.lanes().len(), l1);
                assert_eq!(
                    network.try_forward_raw(state, &accumulator).unwrap(),
                    network.reference_raw(state).unwrap(),
                    "L1={l1} accumulator path differs from the i64 reference at {state:?}",
                );
                checked += 1;
            }
            assert!(checked > 20, "shape L1={l1} checked only {checked} states");
        }
    }

    /// GATE 2 DEGENERATE FIXTURE — breaking the transpose invariant must be
    /// caught by the accumulator-vs-reference comparison.
    #[test]
    fn v4_accumulator_reference_gate_fails_on_a_broken_transpose() {
        let weights = NetworkV4Weights::deterministic(128, 32, 0x0BAD_0BAD_0BAD_0BAD);
        let network = NetworkV4::from_weights_for_test(&weights);
        let state = start_state();
        let mutant = network.mutant_broken_transpose(P0_PAWN + state.p0 as usize, 3);
        let good = network.try_accumulator(&state).unwrap();
        let bad = mutant.try_accumulator(&state).unwrap();
        assert_eq!(
            network.try_forward_raw(&state, &good).unwrap(),
            network.reference_raw(&state).unwrap(),
        );
        assert_ne!(
            bad.lanes(),
            good.lanes(),
            "DEGENERATE FIXTURE DID NOT FAIL: broken transpose left the lanes unchanged",
        );
    }

    /// GATE 3 — incremental update equals full recompute, all three shapes.
    #[test]
    fn v4_incremental_equals_full_recompute_for_every_shape() {
        let roots = walk_states(if cfg!(debug_assertions) { 8 } else { 40 }, 0xFEED_FACE);
        for l1 in Q4_L1_ALLOWED {
            let weights = NetworkV4Weights::deterministic(l1, 32, 0x7777_0000 ^ l1 as u64);
            let network = NetworkV4::from_weights_for_test(&weights);
            let mut transitions = 0usize;
            for root in &roots {
                if winner(root) >= 0 {
                    continue;
                }
                let baseline = network.try_accumulator(root).unwrap();
                let mut incremental = baseline.clone();
                let mut moves = MoveList::new();
                legal_actions(root, &mut moves);
                for index in 0..moves.len() {
                    let action = moves.get(index);
                    let child = root.apply(action);
                    incremental.try_make(&network, root, action).unwrap();
                    let recomputed = network.try_accumulator(&child).unwrap();
                    assert_eq!(
                        incremental.lanes(),
                        recomputed.lanes(),
                        "L1={l1} incremental make diverged from full recompute",
                    );
                    if winner(&child) < 0 {
                        assert_eq!(
                            network.try_forward_raw(&child, &incremental).unwrap(),
                            network.reference_raw(&child).unwrap(),
                        );
                    }
                    incremental.try_unmake(&network, root, action).unwrap();
                    assert_eq!(
                        incremental.lanes(),
                        baseline.lanes(),
                        "L1={l1} unmake did not restore the parent accumulator",
                    );
                    transitions += 1;
                }
            }
            assert!(transitions > 50, "L1={l1} only {transitions} transitions");
        }
    }

    /// GATE 3 DEGENERATE FIXTURE — a one-lane perturbation after make must be
    /// caught by the incremental-vs-recompute comparison.
    #[test]
    fn v4_incremental_gate_fails_on_a_perturbed_lane() {
        let weights = NetworkV4Weights::deterministic(64, 32, 0x4242_4242);
        let network = NetworkV4::from_weights_for_test(&weights);
        let root = start_state();
        let mut moves = MoveList::new();
        legal_actions(&root, &mut moves);
        let action = moves.get(0);
        let child = root.apply(action);
        let mut incremental = network.try_accumulator(&root).unwrap();
        incremental.try_make(&network, &root, action).unwrap();
        let recomputed = network.try_accumulator(&child).unwrap();
        assert_eq!(incremental.lanes(), recomputed.lanes());
        incremental.perturb_lane_for_test(0);
        assert_ne!(
            incremental.lanes(),
            recomputed.lanes(),
            "DEGENERATE FIXTURE DID NOT FAIL: the incremental gate is vacuous",
        );
    }

    /// The dims-generic loader must reject a v4 blob whose weights contain the
    /// forbidden -128, at every shape (feature-map-independent numeric gate).
    #[test]
    fn v4_rejects_forbidden_minus_128_weights() {
        let seed = 0x1111_2222_3333_4444;
        let mut weights = NetworkV4Weights::deterministic(64, 32, seed);
        weights.ft_weights[17] = -128;
        let path = temporary_stem("minus128");
        weights.write(&path, seed).unwrap();
        let error = NetworkV4::load(&path).unwrap_err();
        assert!(error.contains("forbidden -128"), "{error}");
        cleanup(&path);
    }

    /// The v3i feature row and the v4 quantized input describe the SAME
    /// feature map at every shape — the census/encoder-bridge validity claim.
    #[test]
    fn v4_feature_map_is_identical_to_v3i_at_every_shape() {
        let states = walk_states(if cfg!(debug_assertions) { 12 } else { 60 }, 0xC0DE_C0DE);
        let v3i = {
            let mut ft_weights = vec![0i8; FT_SIZE * Q3_SPARSE_INPUTS];
            for row in 0..FT_SIZE {
                for column in 0..Q3_SPARSE_INPUTS {
                    ft_weights[row * Q3_SPARSE_INPUTS + column] =
                        ((row * 7 + column * 3) % 7) as i8 - 3;
                }
            }
            let mut hidden_weights = vec![0i8; HIDDEN_SIZE * (FT_SIZE + Q3_DENSE_INPUTS)];
            for (index, value) in hidden_weights.iter_mut().enumerate() {
                *value = (index % 5) as i8 - 2;
            }
            let output_weights: Vec<i8> =
                (0..HIDDEN_SIZE).map(|index| (index % 5) as i8 - 2).collect();
            let ft_weights_t = transpose_ft_weights_v3i(&ft_weights);
            NetworkV3i {
                ft_weights: ft_weights.into_boxed_slice(),
                ft_weights_t,
                ft_bias: vec![7; FT_SIZE].into_boxed_slice(),
                hidden_weights: hidden_weights.into_boxed_slice(),
                hidden_bias: vec![-9; HIDDEN_SIZE].into_boxed_slice(),
                output_weights: output_weights.into_boxed_slice(),
                output_bias: 3,
                centisteps_per_logit: 300.0,
                digest: "featmap".to_owned(),
                manifest_digest: "featmap-manifest".to_owned(),
                bank_inert: false,
                v4f: false,
                path: PathBuf::from("featmap.qnn"),
            }
        };
        for l1 in Q4_L1_ALLOWED {
            let network =
                NetworkV4::from_weights_for_test(&NetworkV4Weights::deterministic(l1, 32, 9));
            for state in &states {
                if winner(state) >= 0 {
                    continue;
                }
                assert_eq!(
                    network.quantized_input(state).unwrap(),
                    v3i.quantized_input(state).unwrap(),
                    "L1={l1} feature row differs from QBRNNQ03 — the bump is NOT dims-only",
                );
            }
        }
        assert_eq!(Q4_SPARSE_INPUTS, Q3_SPARSE_INPUTS);
        assert_eq!(Q4_DENSE_INPUTS, Q3_DENSE_INPUTS);
    }
}

/// R2 EXTRACTION SPEEDUP differential proof: the witness-route production
/// extractor must be EXACTLY equal to the frozen pre-R2 per-slot full
/// recomputation on every reachable state class — bench roots, long random
/// walks (which reach low-stock and zero-stock late-game states), and the
/// terminal/zero-stock short-circuits. Any single field difference (mask bit,
/// a0_q, a1_q, or error text) is a red build.
#[cfg(test)]
mod r2_extraction_diff {
    use super::*;
    use crate::bench::bench_positions;
    use crate::movegen::{legal_actions, MoveList};
    use crate::state::start_state;

    fn walk_states(count: usize, mut seed: u64) -> Vec<State> {
        let mut states = Vec::with_capacity(count);
        let mut state = start_state();
        while states.len() < count {
            if winner(&state) >= 0 {
                state = start_state();
            }
            states.push(state);
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            state = state.apply(moves.get(seed as usize % moves.len()));
        }
        states
    }

    #[test]
    fn production_matches_frozen_reference() {
        let mut states: Vec<State> = bench_positions().expect("bench positions");
        states.extend(walk_states(
            if cfg!(debug_assertions) { 200 } else { 2000 },
            0xC0FF_EE01,
        ));
        // Terminal branch: play a walk to completion and include the terminal.
        let mut state = start_state();
        let mut seed = 0x00DD_BA11_u64;
        while winner(&state) < 0 {
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            state = state.apply(moves.get(seed as usize % moves.len()));
        }
        states.push(state);

        let mut firing_states = 0usize;
        let mut gated_zero_delta_states = 0usize;
        for state in &states {
            let fast = interdiction_features(state);
            let frozen = interdiction_features_frozen_ref(state);
            match (fast, frozen) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a, b, "R2 extractor diverges from frozen reference at {state:?}");
                    if a.active_bits() > 0 {
                        firing_states += 1;
                    } else if winner(state) < 0 && (state.w0 > 0 || state.w1 > 0) {
                        // Nonterminal, stocked, and still zero bits: the gated
                        // path had to agree with the reference that nothing
                        // fires — the direction a wrong witness gate would err.
                        gated_zero_delta_states += 1;
                    }
                }
                (Err(a), Err(b)) => {
                    assert_eq!(a, b, "error-branch divergence at {state:?}");
                }
                (a, b) => panic!("result-kind divergence at {state:?}: {a:?} vs {b:?}"),
            }
        }
        // Non-vacuity: the corpus must exercise both the firing path and the
        // agreeing-zero path, or this proof proves nothing.
        assert!(
            firing_states >= 25,
            "differential corpus too weak: only {firing_states} firing states"
        );
        assert!(
            gated_zero_delta_states >= 5,
            "differential corpus too weak: only {gated_zero_delta_states} gated-zero states"
        );
    }

    /// The witness gate's one structural risk is a wall that touches a
    /// witness route yet leaves the distance unchanged (an alternate equal
    /// route exists). The reference computes that case by full BFS; assert we
    /// meet it in volume so the equality above genuinely covers it.
    #[test]
    fn corpus_contains_touching_but_neutral_walls() {
        let states = walk_states(if cfg!(debug_assertions) { 150 } else { 800 }, 0x5EED_F00D);
        let mut touching_neutral = 0usize;
        for state in &states {
            if winner(state) >= 0 || (state.w0 == 0 && state.w1 == 0) {
                continue;
            }
            let topology = Topology::from_walls(state.h, state.v);
            let p0_distances = distances_to_row(&topology, 8);
            let p1_distances = distances_to_row(&topology, 0);
            if p0_distances.get(state.p0) < 0 || p1_distances.get(state.p1) < 0 {
                continue;
            }
            let (Some(p0_routes), Some(p1_routes)) = (
                shortest_route_set_to_row_with_distances(&topology, &p0_distances, state.p0, 8),
                shortest_route_set_to_row_with_distances(&topology, &p1_distances, state.p1, 0),
            ) else {
                continue;
            };
            let reference = interdiction_features_frozen_ref(state).expect("reference");
            for horizontal in [true, false] {
                for slot in 0..64u8 {
                    if q3_slot_conflicts(state.h, state.v, horizontal, slot) {
                        continue;
                    }
                    let touched = if horizontal {
                        p0_routes.all_touched_by_horizontal(slot)
                            || p1_routes.all_touched_by_horizontal(slot)
                    } else {
                        p0_routes.all_touched_by_vertical(slot)
                            || p1_routes.all_touched_by_vertical(slot)
                    };
                    let bank_bit = 1u64 << slot;
                    let fired = if horizontal {
                        (reference.masks[0] | reference.masks[2]) & bank_bit != 0
                    } else {
                        (reference.masks[1] | reference.masks[3]) & bank_bit != 0
                    };
                    if touched && !fired {
                        touching_neutral += 1;
                    }
                }
            }
        }
        assert!(
            touching_neutral >= 50,
            "corpus never exercises touching-but-neutral walls ({touching_neutral})"
        );
    }
}

/// R3 BANK-INERT differential proof: on a net whose bank weights are all
/// zero, the fast path (skip interdiction extraction) must be EXACTLY equal
/// to the full path on every state class — and the detector must refuse any
/// net with a single live bank weight.
#[cfg(test)]
pub(crate) mod r3_bank_inert {
    use super::*;
    use crate::bench::bench_positions;
    use crate::movegen::{legal_actions, MoveList};
    use crate::state::start_state;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn weight(&mut self) -> i8 {
            ((self.next() % 255) as i16 - 127) as i8
        }
    }

    pub(crate) fn zeroed_bank_net(seed: u64, force_full_path: bool) -> NetworkV3i {
        let mut rng = Rng(seed | 1);
        let mut ft_weights: Vec<i8> =
            (0..FT_SIZE * Q3_SPARSE_INPUTS).map(|_| rng.weight()).collect();
        for lane in 0..FT_SIZE {
            for feature in Q3_B0H..Q3_SPARSE_INPUTS {
                ft_weights[lane * Q3_SPARSE_INPUTS + feature] = 0;
            }
        }
        let mut hidden_weights: Vec<i8> = (0..HIDDEN_SIZE * (FT_SIZE + Q3_DENSE_INPUTS))
            .map(|_| rng.weight())
            .collect();
        for row in 0..HIDDEN_SIZE {
            let base = row * (FT_SIZE + Q3_DENSE_INPUTS) + FT_SIZE;
            hidden_weights[base + 6] = 0;
            hidden_weights[base + 7] = 0;
        }
        let output_weights: Vec<i8> = (0..HIDDEN_SIZE).map(|_| rng.weight()).collect();
        let ft_weights_t = transpose_ft_weights_v3i(&ft_weights);
        let bank_inert = if force_full_path {
            false
        } else {
            v3i_bank_weights_inert(&ft_weights, &hidden_weights)
        };
        NetworkV3i {
            bank_inert,
            v4f: false,
            ft_weights: ft_weights.into_boxed_slice(),
            ft_weights_t,
            ft_bias: (0..FT_SIZE).map(|_| (rng.next() % 2001) as i32 - 1000).collect(),
            hidden_weights: hidden_weights.into_boxed_slice(),
            hidden_bias: (0..HIDDEN_SIZE).map(|_| (rng.next() % 2001) as i32 - 1000).collect(),
            output_weights: output_weights.into_boxed_slice(),
            output_bias: (rng.next() % 2001) as i32 - 1000,
            centisteps_per_logit: 300.0,
            digest: "r3-test".to_owned(),
            manifest_digest: "r3-test-manifest".to_owned(),
            path: PathBuf::from("r3-test.qnn"),
        }
    }

    fn walk_states(count: usize, mut seed: u64) -> Vec<State> {
        let mut states = Vec::with_capacity(count);
        let mut state = start_state();
        while states.len() < count {
            if winner(&state) >= 0 {
                state = start_state();
            }
            states.push(state);
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            state = state.apply(moves.get(seed as usize % moves.len()));
        }
        states
    }

    #[test]
    fn fast_path_exactly_matches_full_path_on_zeroed_nets() {
        let fast = zeroed_bank_net(0x1234 | 1, false);
        let full = zeroed_bank_net(0x1234 | 1, true);
        assert!(fast.bank_inert, "detector must accept a fully zeroed bank");
        assert!(!full.bank_inert);
        let mut states: Vec<State> = bench_positions().expect("bench positions");
        states.extend(walk_states(
            if cfg!(debug_assertions) { 150 } else { 1200 },
            0xBADC_0FFE,
        ));
        let mut checked = 0usize;
        for state in &states {
            if winner(state) >= 0 {
                continue;
            }
            let a = fast.try_evaluate_raw(state).expect("fast path evaluates");
            let b = full.try_evaluate_raw(state).expect("full path evaluates");
            assert_eq!(a, b, "R3 fast path diverges at {state:?}");
            checked += 1;
        }
        assert!(checked >= 100, "differential corpus too small: {checked}");
    }

    #[test]
    fn detector_refuses_any_live_bank_weight() {
        let net = zeroed_bank_net(0x77 | 1, false);
        assert!(net.bank_inert);
        // One live FT bank weight.
        let mut ft: Vec<i8> = net.ft_weights.to_vec();
        ft[3 * Q3_SPARSE_INPUTS + Q3_B0H + 17] = 1;
        assert!(!v3i_bank_weights_inert(&ft, &net.hidden_weights));
        // One live hidden a0/a1 weight.
        let mut hidden: Vec<i8> = net.hidden_weights.to_vec();
        hidden[5 * (FT_SIZE + Q3_DENSE_INPUTS) + FT_SIZE + 6] = -1;
        assert!(!v3i_bank_weights_inert(&net.ft_weights, &hidden));
    }

    #[derive(Default)]
    struct LazyDiffCoverage {
        sequences: usize,
        operations: usize,
        makes: usize,
        unmakes: usize,
        p0_pawns: usize,
        p1_pawns: usize,
        horizontal: usize,
        vertical: usize,
        cancelled_sequences: usize,
        multi_edge_sequences: usize,
        incremental_syncs: usize,
        full_refreshes: usize,
        no_op_syncs: usize,
        endpoint_p0: usize,
        endpoint_p1: usize,
        endpoint_h_added: usize,
        endpoint_h_removed: usize,
        endpoint_v_added: usize,
        endpoint_v_removed: usize,
    }

    /// L3 differential gate: each sequence performs a randomized stretch of
    /// legal makes/unmakes without touching the FT cache, then flushes once at
    /// the actual evaluation boundary.  The lazy lanes and raw output must be
    /// bit-exact against a from-scratch base accumulator.  Release acceptance
    /// executes the contract minimum of 100,000 independently checked
    /// sequences; debug runs stay short enough for ordinary development.
    #[test]
    fn lazy_base_accumulator_matches_full_refresh_on_random_make_unmake_sequences() {
        let network = zeroed_bank_net(0x1A3_291 | 1, false);
        assert!(network.is_bank_inert());
        let sequence_target = if cfg!(debug_assertions) { 2_000 } else { 100_000 };
        let mut rng = Rng(0x6C33_D37A_5EED_0001);
        let mut stack = vec![start_state()];
        let mut cache = network
            .try_bank_inert_accumulator(stack.last().unwrap())
            .expect("bank-inert cache");
        let mut coverage = LazyDiffCoverage::default();

        for sequence in 0..sequence_target {
            let sequence_start = *stack.last().unwrap();
            let stretch = 1 + (rng.next() % 6) as usize;
            for _ in 0..stretch {
                let current = *stack.last().unwrap();
                let must_unmake = winner(&current) >= 0 || stack.len() > 48;
                let choose_unmake = stack.len() > 1 && (must_unmake || rng.next() & 1 == 0);
                if choose_unmake {
                    stack.pop();
                    coverage.unmakes += 1;
                    coverage.operations += 1;
                    continue;
                }

                let mut moves = MoveList::new();
                legal_actions(&current, &mut moves);
                if moves.len() == 0 {
                    if stack.len() > 1 {
                        stack.pop();
                        coverage.unmakes += 1;
                        coverage.operations += 1;
                    } else {
                        stack[0] = start_state();
                    }
                    continue;
                }
                let action = moves.get(rng.next() as usize % moves.len());
                match action.kind {
                    ActionKind::Pawn => {
                        if current.turn == 0 {
                            coverage.p0_pawns += 1;
                        } else {
                            coverage.p1_pawns += 1;
                        }
                    }
                    ActionKind::Horizontal => coverage.horizontal += 1,
                    ActionKind::Vertical => coverage.vertical += 1,
                }
                stack.push(current.apply(action));
                coverage.makes += 1;
                coverage.operations += 1;
            }

            let state = *stack.last().unwrap();
            if stretch > 1 {
                if state == sequence_start {
                    coverage.cancelled_sequences += 1;
                } else {
                    coverage.multi_edge_sequences += 1;
                }
            }
            let reflected = cache.reflected;
            let p0_changed = reflected.p0 != state.p0;
            let p1_changed = reflected.p1 != state.p1;
            let h_added = state.h & !reflected.h;
            let h_removed = reflected.h & !state.h;
            let v_added = state.v & !reflected.v;
            let v_removed = reflected.v & !state.v;
            coverage.endpoint_p0 += usize::from(p0_changed);
            coverage.endpoint_p1 += usize::from(p1_changed);
            coverage.endpoint_h_added += usize::from(h_added != 0);
            coverage.endpoint_h_removed += usize::from(h_removed != 0);
            coverage.endpoint_v_added += usize::from(v_added != 0);
            coverage.endpoint_v_removed += usize::from(v_removed != 0);
            if reflected == state {
                coverage.no_op_syncs += 1;
            } else {
                let delta_columns = usize::from(p0_changed) * 2
                    + usize::from(p1_changed) * 2
                    + h_added.count_ones() as usize
                    + h_removed.count_ones() as usize
                    + v_added.count_ones() as usize
                    + v_removed.count_ones() as usize;
                let refresh_columns =
                    2 + state.h.count_ones() as usize + state.v.count_ones() as usize;
                if delta_columns > 1 + 2 * refresh_columns {
                    coverage.full_refreshes += 1;
                } else {
                    coverage.incremental_syncs += 1;
                }
            }
            let incremental_raw = network
                .try_evaluate_raw_bank_inert(&state, &mut cache)
                .unwrap_or_else(|error| panic!("incremental sequence {sequence}: {error}"));
            let full = AccumulatorV3i::try_from_state_with_interdiction(
                &network,
                &state,
                InterdictionFeatures::ZERO,
            )
            .unwrap_or_else(|error| panic!("full refresh sequence {sequence}: {error}"));
            assert_eq!(
                cache.accumulator, full,
                "lazy base lanes diverged at sequence {sequence}: {}",
                state.to_canonical_string(),
            );
            let full_raw = network
                .try_forward_raw(&state, &full)
                .unwrap_or_else(|error| panic!("full forward sequence {sequence}: {error}"));
            assert_eq!(
                incremental_raw,
                full_raw,
                "lazy base output diverged at sequence {sequence}: {}",
                state.to_canonical_string(),
            );
            assert_eq!(cache.reflected, state);
            assert_eq!(cache.accumulator.interdiction, InterdictionFeatures::ZERO);
            coverage.sequences += 1;
        }

        eprintln!(
            "l3_lazy_diff sequences={} operations={} makes={} unmakes={} p0_pawns={} p1_pawns={} horizontal={} vertical={} cancelled={} multi_edge={} incremental_syncs={} full_refreshes={} no_op_syncs={} endpoint_p0={} endpoint_p1={} endpoint_h_added={} endpoint_h_removed={} endpoint_v_added={} endpoint_v_removed={} mismatches=0",
            coverage.sequences,
            coverage.operations,
            coverage.makes,
            coverage.unmakes,
            coverage.p0_pawns,
            coverage.p1_pawns,
            coverage.horizontal,
            coverage.vertical,
            coverage.cancelled_sequences,
            coverage.multi_edge_sequences,
            coverage.incremental_syncs,
            coverage.full_refreshes,
            coverage.no_op_syncs,
            coverage.endpoint_p0,
            coverage.endpoint_p1,
            coverage.endpoint_h_added,
            coverage.endpoint_h_removed,
            coverage.endpoint_v_added,
            coverage.endpoint_v_removed,
        );
        assert_eq!(coverage.sequences, sequence_target);
        if !cfg!(debug_assertions) {
            assert!(coverage.sequences >= 100_000);
        }
        assert!(coverage.operations > coverage.sequences * 2);
        assert!(coverage.makes > 100);
        assert!(coverage.unmakes > 100);
        assert!(coverage.p0_pawns > 10);
        assert!(coverage.p1_pawns > 10);
        assert!(coverage.horizontal > 100);
        assert!(coverage.vertical > 100);
        assert!(coverage.cancelled_sequences > 10);
        assert!(coverage.multi_edge_sequences > 100);
        assert!(coverage.incremental_syncs > 100);
        assert!(coverage.no_op_syncs > 10);
        assert!(coverage.endpoint_p0 > 10);
        assert!(coverage.endpoint_p1 > 10);
        assert!(coverage.endpoint_h_added > 10);
        assert!(coverage.endpoint_h_removed > 10);
        assert!(coverage.endpoint_v_added > 10);
        assert!(coverage.endpoint_v_removed > 10);
    }

    #[test]
    fn lazy_base_keeps_stm_and_dense_only_changes_out_of_ft_lanes() {
        let network = zeroed_bank_net(0xD3A5_E001 | 1, false);
        let start = start_state();
        let mut cache = network.try_bank_inert_accumulator(&start).unwrap();
        let start_lanes = cache.accumulator.clone();

        // Search null moves toggle only side-to-move. Feature 290 is applied
        // transiently by forward, so the resident base lanes must not move.
        let mut turn_only = start;
        turn_only.turn ^= 1;
        let incremental_turn = network
            .try_evaluate_raw_bank_inert(&turn_only, &mut cache)
            .unwrap();
        let full_turn = AccumulatorV3i::try_from_state_with_interdiction(
            &network,
            &turn_only,
            InterdictionFeatures::ZERO,
        )
        .unwrap();
        assert_eq!(cache.accumulator, start_lanes);
        assert_eq!(cache.accumulator, full_turn);
        assert_eq!(
            incremental_turn,
            network.try_forward_raw(&turn_only, &full_turn).unwrap()
        );

        // Wall stock is dense input 0/1. A stock-only synthetic transition is
        // intentionally lane-inert while the dense extractor sees the change.
        let mut stock_only = turn_only;
        stock_only.w0 -= 1;
        assert_ne!(dense_inputs(&turn_only).unwrap()[0], dense_inputs(&stock_only).unwrap()[0]);
        let incremental_stock = network
            .try_evaluate_raw_bank_inert(&stock_only, &mut cache)
            .unwrap();
        let full_stock = AccumulatorV3i::try_from_state_with_interdiction(
            &network,
            &stock_only,
            InterdictionFeatures::ZERO,
        )
        .unwrap();
        assert_eq!(cache.accumulator, start_lanes);
        assert_eq!(cache.accumulator, full_stock);
        assert_eq!(
            incremental_stock,
            network.try_forward_raw(&stock_only, &full_stock).unwrap()
        );
    }

    /// Permanent planted mutant: omitting horizontal removals must trip the
    /// same lane-equality oracle used by the 100k differential above.
    #[test]
    #[should_panic(expected = "L3 horizontal-removal mutant escaped differential")]
    fn lazy_base_differential_rejects_horizontal_removal_mutant() {
        let network = zeroed_bank_net(0xBAD5_EED | 1, false);
        let start = start_state();
        let mut moves = MoveList::new();
        legal_actions(&start, &mut moves);
        let wall = (0..moves.len())
            .map(|index| moves.get(index))
            .find(|action| action.kind == ActionKind::Horizontal)
            .expect("start position has a legal horizontal wall");
        let child = start.apply(wall);
        let mut mutant = network.try_bank_inert_accumulator(&child).unwrap();
        mutant.apply_base_deltas::<true>(&network, &start);
        let full = AccumulatorV3i::try_from_state_with_interdiction(
            &network,
            &start,
            InterdictionFeatures::ZERO,
        )
        .unwrap();
        assert_eq!(
            mutant.accumulator, full,
            "L3 horizontal-removal mutant escaped differential"
        );
    }
}


// ===========================================================================
// v4f — THE v4 FEATURE-SCHEMA ABI (draft V7, owner-ruled 2026-08-28).
// Container: QBRNNQ03 header, dims (953,12,256,32,1). Sparse [0,547) and
// dense [0,8) are the v3i map VERBATIM; appended ranges come from the exact
// wall-delta sweep (movegen::v4_feature_sweep). Canonical schema bytes:
// results/nnue_v4_seal/v4_schema.txt; the digest below binds them via the
// mandatory manifest. Cross-refusal: a v4f-dims blob whose manifest carries
// the v3i digest refuses (and vice versa, since the v3i validator pins its
// own digest).
// ===========================================================================

pub const V4F_SPARSE_INPUTS: usize = 953;
pub const V4F_DENSE_INPUTS: usize = 12;
const V4F_DIMS: [u32; 5] = [953, 12, 256, 32, 1];
pub const V4F_FEATURE_SCHEMA_SHA256: &str =
    "074277c6918cab25fb8bf853607c6c045d8e43cdfac2958eacc6f29a4b6c072e";
const V4F_MANIFEST_SCHEMA: &str = "qbr-nnue-manifest-v4f";
/// 279 (sealed v3i resident+STM) + 16 + 16 + 16 + 2.
const V4F_MAX_ACTIVE_SPARSE: i64 = 329;
const V4F_BLOB_BYTES: usize = HEADER_BYTES
    + FT_SIZE * V4F_SPARSE_INPUTS
    + 4 * FT_SIZE
    + HIDDEN_SIZE * (FT_SIZE + V4F_DENSE_INPUTS)
    + 4 * HIDDEN_SIZE
    + OUTPUT_SIZE * HIDDEN_SIZE
    + 4 * OUTPUT_SIZE;

const V4F_OPP_HOT2: usize = 547;
const V4F_OPP_HOT4: usize = 675;
const V4F_OWN_COST2: usize = 803;
const V4F_OWN_STOCK: usize = 931;
const V4F_OPP_STOCK: usize = 942;

fn v4f_blob_peek(raw: &[u8]) -> bool {
    if raw.len() < HEADER_BYTES || &raw[..8] != Q3_MAGIC {
        return false;
    }
    (0..5).all(|index| {
        let offset = 12 + 4 * index;
        let bytes = [
            raw[offset],
            raw[offset + 1],
            raw[offset + 2],
            raw[offset + 3],
        ];
        u32::from_le_bytes(bytes) == V4F_DIMS[index]
    })
}

fn validate_manifest_v4f(manifest: &Json, digest: &str) -> Result<(), String> {
    if expect_string(member(manifest, "schema")?, "schema")? != V4F_MANIFEST_SCHEMA {
        return Err("unsupported v4f NNUE manifest schema".to_owned());
    }
    if expect_i64(member(manifest, "blob_version")?, "blob_version")? != i64::from(Q3_VERSION) {
        return Err("v4f NNUE manifest blob version mismatch".to_owned());
    }
    if expect_string(member(manifest, "blob_sha256")?, "blob_sha256")? != digest {
        return Err("v4f NNUE blob SHA-256 does not match manifest".to_owned());
    }
    validate_sha256(digest, "blob_sha256")?;
    if expect_string(
        member(manifest, "feature_schema_sha256")?,
        "feature_schema_sha256",
    )? != V4F_FEATURE_SCHEMA_SHA256
    {
        return Err("v4f NNUE manifest feature schema digest mismatch".to_owned());
    }
    expect_integer_array(
        member(manifest, "dims")?,
        &V4F_DIMS.map(i64::from),
        "dims",
    )?;
    Ok(())
}

/// Feature-major transpose at v4f stride; same bijection law as v3i.
fn transpose_ft_weights_v4f(ft_weights: &[i8]) -> Box<[i8]> {
    debug_assert_eq!(ft_weights.len(), FT_SIZE * V4F_SPARSE_INPUTS);
    let mut transposed = vec![0i8; V4F_SPARSE_INPUTS * FT_SIZE].into_boxed_slice();
    for lane in 0..FT_SIZE {
        let row = &ft_weights[lane * V4F_SPARSE_INPUTS..(lane + 1) * V4F_SPARSE_INPUTS];
        for (feature, weight) in row.iter().enumerate() {
            transposed[feature * FT_SIZE + lane] = *weight;
        }
    }
    transposed
}

/// Static overflow proof at the v4f ceiling (nothing inherited from v3i
/// bounds). Exact worst-case i64 arithmetic; a violation refuses the load.
fn v4f_overflow_check(
    ft_bias: &[i32],
    hidden_weights: &[i8],
    hidden_bias: &[i32],
    output_weights: &[i8],
    output_bias: i32,
) -> Result<(), String> {
    let mut ft_max = 0i64;
    for &bias in ft_bias {
        let bound = i64::from(bias).abs() + V4F_MAX_ACTIVE_SPARSE * 127;
        ft_max = ft_max.max(bound);
    }
    if ft_max > i64::from(i32::MAX) {
        return Err(format!("v4f FT accumulator bound {ft_max} exceeds i32"));
    }
    let mut hidden_max = 0i64;
    for row in 0..HIDDEN_SIZE {
        let weights =
            &hidden_weights[row * (FT_SIZE + V4F_DENSE_INPUTS)..(row + 1) * (FT_SIZE + V4F_DENSE_INPUTS)];
        let mut bound = i64::from(hidden_bias[row]).abs();
        for &weight in weights {
            bound += i64::from(ACTIVATION_SCALE) * i64::from(weight).abs();
        }
        hidden_max = hidden_max.max(bound);
    }
    if hidden_max > i64::from(i32::MAX) {
        return Err(format!("v4f hidden bound {hidden_max} exceeds i32"));
    }
    let mut out_bound = i64::from(output_bias).abs();
    for &weight in output_weights {
        out_bound += i64::from(ACTIVATION_SCALE) * i64::from(weight).abs();
    }
    if out_bound > i64::from(i32::MAX) {
        return Err(format!("v4f output bound {out_bound} exceeds i32"));
    }
    Ok(())
}

/// The complete v4f feature extraction: active sparse indices (STM stays
/// transient, exactly as v3i) and the 12 dense scalars. Pure function of
/// the position; single shared topology + distance pair feeds the prefix
/// interdiction banks, the dense scalars, and the v4 sweep.
pub fn v4f_active_features(state: &State) -> Result<(Vec<usize>, [i32; V4F_DENSE_INPUTS]), String> {
    let topology = Topology::from_walls(state.h, state.v);
    let p0_distances = distances_to_row(&topology, 8);
    let p1_distances = distances_to_row(&topology, 0);
    let terminal = winner(state) >= 0;

    let mut active: Vec<usize> = Vec::with_capacity(64);
    active.push(P0_PAWN + state.p0 as usize);
    active.push(P1_PAWN + state.p1 as usize);
    let mut walls = state.h;
    while walls != 0 {
        let slot = walls.trailing_zeros() as usize;
        walls &= walls - 1;
        active.push(H_WALLS + slot);
    }
    walls = state.v;
    while walls != 0 {
        let slot = walls.trailing_zeros() as usize;
        walls &= walls - 1;
        active.push(V_WALLS + slot);
    }
    let interdiction = if terminal {
        InterdictionFeatures::ZERO
    } else {
        interdiction_features_with(state, &topology, &p0_distances, &p1_distances)?
    };
    for (bank, base) in Q3_BANK_BASES.iter().enumerate() {
        let mut mask = interdiction.masks[bank];
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            active.push(base + slot);
        }
    }

    let base = dense_inputs_with(state, &topology, &p0_distances, &p1_distances)?;
    let mut dense = [0i32; V4F_DENSE_INPUTS];
    dense[..6].copy_from_slice(&base);
    dense[6] = interdiction.a0_q;
    dense[7] = interdiction.a1_q;

    // Appended v4 ranges. Side-to-move framing: own = mover.
    let (own_stock, opp_stock) = if state.turn == 0 {
        (state.w0, state.w1)
    } else {
        (state.w1, state.w0)
    };
    if !terminal && (state.w0 > 0 || state.w1 > 0) {
        let mut sweep: Vec<crate::movegen::V4SweepEntry> = Vec::with_capacity(140);
        crate::movegen::v4_feature_sweep(state, &topology, &p0_distances, &p1_distances, &mut sweep);
        let own_delta = |entry: &crate::movegen::V4SweepEntry| -> u8 {
            if state.turn == 0 {
                entry.p0_delta
            } else {
                entry.p1_delta
            }
        };
        let opp_delta = |entry: &crate::movegen::V4SweepEntry| -> u8 {
            if state.turn == 0 {
                entry.p1_delta
            } else {
                entry.p0_delta
            }
        };
        // Sweep order is H slots ascending then V slots ascending, so the
        // strict-greater selection realizes the schema tie-break
        // (delta desc, H plane before V, slot asc) by first-seen-wins.
        let select_top16 = |key: &dyn Fn(&crate::movegen::V4SweepEntry) -> u8,
                            sweep: &[crate::movegen::V4SweepEntry]|
         -> Vec<usize> {
            let mut chosen: Vec<usize> = Vec::with_capacity(16);
            let mut used = vec![false; sweep.len()];
            for _ in 0..16 {
                let mut best: i32 = 1; // strikes require delta >= 2
                let mut best_index = usize::MAX;
                for (index, entry) in sweep.iter().enumerate() {
                    if used[index] {
                        continue;
                    }
                    let delta = i32::from(key(entry));
                    if delta > best {
                        best = delta;
                        best_index = index;
                    }
                }
                if best_index == usize::MAX {
                    break;
                }
                used[best_index] = true;
                chosen.push(best_index);
            }
            chosen
        };
        if own_stock > 0 {
            let picks = select_top16(&|entry| opp_delta(entry), &sweep);
            for &index in &picks {
                let entry = &sweep[index];
                let plane = if entry.horizontal { 0 } else { 64 };
                active.push(V4F_OPP_HOT2 + plane + entry.slot as usize);
                if opp_delta(entry) >= 4 {
                    active.push(V4F_OPP_HOT4 + plane + entry.slot as usize);
                }
            }
            let raw_count = sweep.iter().filter(|entry| opp_delta(entry) >= 2).count();
            dense[8] = quantize_ratio(raw_count.min(16) as u32, 16);
            let max_opp = sweep.iter().map(|entry| opp_delta(entry)).max().unwrap_or(0);
            dense[11] = quantize_ratio(u32::from(max_opp).min(8), 8);
        }
        if opp_stock > 0 {
            let picks = select_top16(&|entry| own_delta(entry), &sweep);
            for &index in &picks {
                let entry = &sweep[index];
                let plane = if entry.horizontal { 0 } else { 64 };
                active.push(V4F_OWN_COST2 + plane + entry.slot as usize);
            }
            let raw_count = sweep.iter().filter(|entry| own_delta(entry) >= 2).count();
            dense[9] = quantize_ratio(raw_count.min(16) as u32, 16);
            let max_own = sweep.iter().map(|entry| own_delta(entry)).max().unwrap_or(0);
            dense[10] = quantize_ratio(u32::from(max_own).min(8), 8);
        }
    }
    active.push(V4F_OWN_STOCK + usize::from(own_stock.min(10)));
    active.push(V4F_OPP_STOCK + usize::from(opp_stock.min(10)));
    Ok((active, dense))
}

/// Battery/dump row: sorted active indices then the 12 dense values, in the
/// v3i_feature_row text convention ("a,b,c|d0,...,d11"). Trainer-side
/// extraction must reproduce these bytes exactly.
pub fn v4f_feature_row(state: &State) -> Result<String, String> {
    let (mut active, dense) = v4f_active_features(state)?;
    if state.turn == 1 {
        active.push(STM);
    }
    active.sort_unstable();
    let mut row = String::with_capacity(512);
    for (index, feature) in active.iter().enumerate() {
        if index != 0 {
            row.push(',');
        }
        write!(row, "{feature}").expect("writing to String");
    }
    row.push('|');
    for (index, value) in dense.iter().enumerate() {
        if index != 0 {
            row.push(',');
        }
        write!(row, "{value}").expect("writing to String");
    }
    Ok(row)
}

impl NetworkV3i {
    /// v4f twin of `from_parts`: same container gates at the v4f shape, the
    /// v4f manifest law, no bank-inert analysis (the fast path is v3i-only).
    pub fn from_parts_v4f(
        raw: Vec<u8>,
        manifest_raw: Vec<u8>,
        path: PathBuf,
    ) -> Result<Self, String> {
        let path = path.as_path();
        if raw.len() != V4F_BLOB_BYTES {
            return Err(format!(
                "{}: v4f NNUE payload length {} != expected {V4F_BLOB_BYTES}",
                path.display(),
                raw.len()
            ));
        }
        let digest = sha256::hex_digest(&raw);
        let manifest_digest = sha256::hex_digest(&manifest_raw);
        let manifest = JsonParser::parse(&manifest_raw)
            .map_err(|error| format!("{}.manifest.json: invalid JSON: {error}", path.display()))?;
        validate_manifest_v4f(&manifest, &digest)?;
        if &raw[..8] != Q3_MAGIC {
            return Err(format!("{}: bad v4f NNUE magic", path.display()));
        }
        let version = read_u32(&raw, 8)?;
        if version != Q3_VERSION {
            return Err(format!(
                "{}: unsupported v4f NNUE version {version}",
                path.display()
            ));
        }
        let mut dims = [0u32; 5];
        for (index, value) in dims.iter_mut().enumerate() {
            *value = read_u32(&raw, 12 + 4 * index)?;
        }
        if dims != V4F_DIMS {
            return Err(format!(
                "{}: unsupported v4f NNUE dimensions {dims:?}, expected {V4F_DIMS:?}",
                path.display()
            ));
        }
        let scales = [
            read_f32(&raw, 32)?,
            read_f32(&raw, 36)?,
            read_f32(&raw, 40)?,
            read_f32(&raw, 44)?,
        ];
        if scales[0].to_bits() != 64.0f32.to_bits()
            || scales[1].to_bits() != 64.0f32.to_bits()
            || scales[2].to_bits() != 4096.0f32.to_bits()
            || !scales[3].is_finite()
            || scales[3] <= 0.0
        {
            return Err(format!(
                "{}: unsupported v4f NNUE scales {scales:?}",
                path.display()
            ));
        }
        let mut offset = HEADER_BYTES;
        let ft_weights = read_i8_array(&raw, &mut offset, FT_SIZE * V4F_SPARSE_INPUTS)?;
        let ft_bias = read_i32_array(&raw, &mut offset, FT_SIZE)?;
        let hidden_weights =
            read_i8_array(&raw, &mut offset, HIDDEN_SIZE * (FT_SIZE + V4F_DENSE_INPUTS))?;
        let hidden_bias = read_i32_array(&raw, &mut offset, HIDDEN_SIZE)?;
        let output_weights = read_i8_array(&raw, &mut offset, HIDDEN_SIZE)?;
        let output_bias = read_i32_array(&raw, &mut offset, 1)?[0];
        debug_assert_eq!(offset, raw.len());
        for (layer, weights) in [
            ("feature-transform", ft_weights.as_ref()),
            ("hidden", hidden_weights.as_ref()),
            ("output", output_weights.as_ref()),
        ] {
            if weights.contains(&i8::MIN) {
                return Err(format!(
                    "{}: v4f {layer} weights contain forbidden -128 (Q7.6 range is -127..127)",
                    path.display()
                ));
            }
        }
        v4f_overflow_check(
            &ft_bias,
            &hidden_weights,
            &hidden_bias,
            &output_weights,
            output_bias,
        )?;
        let ft_weights_t = transpose_ft_weights_v4f(&ft_weights);
        let network = Self {
            bank_inert: false,
            v4f: true,
            ft_weights,
            ft_weights_t,
            ft_bias,
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
            centisteps_per_logit: scales[3],
            digest,
            manifest_digest,
            path: path.to_owned(),
        };
        #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
        eprintln!(
            "info nnue_v4f_loaded path={} sha256={} dims=953,12,256,32,1",
            network.path.display(),
            network.digest
        );
        Ok(network)
    }

    pub fn is_v4f(&self) -> bool {
        self.v4f
    }

    /// v4f evaluation: lazy full rebuild from the extraction (R2-LAZY law
    /// unchanged); STM stays a transient forward-time column exactly as v3i.
    fn v4f_evaluate_raw(&self, state: &State) -> Result<i32, String> {
        let (active, dense) = v4f_active_features(state)?;
        let mut values = [0i32; FT_SIZE];
        values.copy_from_slice(&self.ft_bias[..FT_SIZE]);
        for &feature in &active {
            let column = &self.ft_weights_t[feature * FT_SIZE..(feature + 1) * FT_SIZE];
            for (value, &weight) in values.iter_mut().zip(column.iter()) {
                *value += i32::from(weight);
            }
        }
        let mut activations = [0i32; FT_SIZE];
        if state.turn == 1 {
            let stm_column = &self.ft_weights_t[STM * FT_SIZE..(STM + 1) * FT_SIZE];
            for index in 0..FT_SIZE {
                activations[index] =
                    (values[index] + i32::from(stm_column[index])).clamp(0, ACTIVATION_SCALE);
            }
        } else {
            for index in 0..FT_SIZE {
                activations[index] = values[index].clamp(0, ACTIVATION_SCALE);
            }
        }
        let mut hidden = [0i32; HIDDEN_SIZE];
        for (row, output) in hidden.iter_mut().enumerate() {
            let weights = &self.hidden_weights
                [row * (FT_SIZE + V4F_DENSE_INPUTS)..(row + 1) * (FT_SIZE + V4F_DENSE_INPUTS)];
            let mut sum = self.hidden_bias[row];
            for index in 0..FT_SIZE {
                sum += activations[index] * i32::from(weights[index]);
            }
            for index in 0..V4F_DENSE_INPUTS {
                sum += dense[index] * i32::from(weights[FT_SIZE + index]);
            }
            *output = round_divide_away(sum, WEIGHT_SCALE).clamp(0, ACTIVATION_SCALE);
        }
        let mut raw = self.output_bias;
        for index in 0..HIDDEN_SIZE {
            raw += hidden[index] * i32::from(self.output_weights[index]);
        }
        Ok(raw)
    }
}

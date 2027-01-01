use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::zk::{AdmittedZkSchedule, ResidualGeometry, MIN_RESIDUAL_SIGMA_BINDING_RANK};
use akita_schedules::ResolvedScheduleRow;
use akita_types::{sample_akita_setup_seed, AkitaExpandedSetup};
use akita_zk::{
    AkitaZkProfile, AkitaZkScheduleManifest, FirstMessageCommitSetup, PadCommitmentParams,
    Q128Profile, ResidualCommitmentSetup, SigmaWitnessLayout, TailMatrixMode, ZkTailManifestEntry,
    PAD_DIGITS_PER_FIELD_ELEMENT,
};
use jolt_akita::{configs::JoltOneHotK16, AkitaField, AkitaScheduleArtifacts};
use jolt_akita_verifier::zk::{
    config::{Zk, CHUNKING},
    setup::completion_key,
    tail::{TailPlan, ZWidth},
    zk_schedule_artifacts::{MANIFEST_FILE, PREFIXES_FILE},
    AkitaZkScheduleArtifacts, CompletionMode,
};
use jolt_field::CanonicalEncoding;
use jolt_zk::masking::{PadIndex, PadLayout};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env::VarError,
    error::Error,
    fs,
    io::{self, Write},
    sync::Arc,
};

type ReportResult<T> = Result<T, Box<dyn Error>>;

#[derive(Deserialize)]
struct Case {
    group: String,
    cut: u32,
    num_vars: usize,
    pads: Option<Pads>,
}

#[derive(Deserialize)]
struct Pads {
    base: usize,
    auxiliary: usize,
    operands: Vec<usize>,
}

struct Report {
    bundle: AkitaZkScheduleArtifacts,
    manifest: AkitaZkScheduleManifest,
    mode: CompletionMode,
}

fn main() -> ReportResult<()> {
    if std::env::args().skip(1).ne(["--json"]) {
        return Err("usage: zk_matrix_report --json".into());
    }
    let dir = AkitaScheduleArtifacts::packaged_directory();
    let catalog = TrustedScheduleCatalog::<Zk<JoltOneHotK16>>::from_artifact_bytes(
        &fs::read(dir.join("jolt-fp128-zk-onehot-k16.aks"))?,
        CHUNKING,
    )?;
    let config = catalog
        .rows()
        .filter_map(|r| r.schedule().zk)
        .max_by_key(|s| s.cut_level())
        .ok_or("no ZK config")?
        .config();
    let mode = match std::env::var("JOLT_ZK_OFFLOAD_TAIL").as_deref() {
        Ok("1") => CompletionMode::Offload,
        Ok("0") | Err(VarError::NotPresent) => CompletionMode::Direct,
        _ => return Err("JOLT_ZK_OFFLOAD_TAIL must be 0 or 1".into()),
    };
    let bundle = AkitaZkScheduleArtifacts::from_directory(&dir, config, mode)?;
    let tail_dir = mode.tail_directory(&dir);
    let manifest = AkitaZkScheduleManifest::from_artifact_bytes::<Q128Profile>(
        &fs::read(tail_dir.join(MANIFEST_FILE))?,
        &sample_akita_setup_seed(),
        mode.policy_binding(&fs::read(tail_dir.join(PREFIXES_FILE))?),
        config,
    )?;
    let report = Report {
        bundle,
        manifest,
        mode,
    };
    let shapes = std::env::var_os("JOLT_ZK_SCHEDULE_CASES")
        .map(|path| -> ReportResult<Vec<Case>> { Ok(serde_json::from_slice(&fs::read(path)?)?) })
        .transpose()?;
    let mut cases = Vec::new();
    for cut in [3, 2] {
        for log_t in [20, 22, 24] {
            cases.push(report.row(&report.bundle.k16, 16, log_t, cut, shapes.as_deref())?);
        }
        cases.push(report.row(&report.bundle.k256, 256, 24, cut, shapes.as_deref())?);
    }
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &cases)?;
    writeln!(out)?;
    Ok(())
}

impl Report {
    fn row<C: CommitmentConfig>(
        &self,
        catalog: &TrustedScheduleCatalog<C>,
        k: usize,
        log_t: usize,
        cut: u32,
        shapes: Option<&[Case]>,
    ) -> ReportResult<Value> {
        let mut rows = catalog
            .rows()
            .filter(|r| r.schedule().zk.is_some_and(|zk| zk.cut_level() == cut))
            .filter(|r| r.profiles().final_group.group.num_vars() == log_t + k.ilog2() as usize);
        let row = rows.next().ok_or("missing opening")?;
        assert!(rows.next().is_none());
        let mut tails = self
            .manifest
            .tails
            .iter()
            .filter(|e| e.opening_row_digest == row.selection().row_digest);
        let entry = tails.next().ok_or("missing tail")?;
        assert!(tails.next().is_none());
        let schedule = row.schedule();
        let admitted =
            AdmittedZkSchedule::new(schedule, C::committed_source_contract()?, C::EXT_DEGREE)?;
        let geometry = ResidualGeometry::new(admitted, AkitaField::MODULUS_BITS)?;
        let len = schedule
            .recursive_folds
            .get(geometry.config.cut_level() as usize - 1)
            .ok_or("missing cut")?
            .output_witness_len;
        let expanded = Arc::new(AkitaExpandedSetup::derive_stream(
            sample_akita_setup_seed(),
            entry.required_stream_len,
        )?);
        let residual = ResidualCommitmentSetup::<AkitaField>::new(geometry, expanded, len)?;
        let plan = if let Some(cases) = shapes {
            let group = format!("OneHotK{k}");
            let mut candidates = cases
                .iter()
                .filter(|c| {
                    c.group == group && c.cut == cut && c.num_vars == log_t + k.ilog2() as usize
                })
                .filter_map(|c| c.pads.as_ref());
            let pads = candidates.next().ok_or("missing collected pad layout")?;
            assert!(candidates.next().is_none());
            let mut layout = PadLayout::new(pads.base, pads.auxiliary)?;
            layout.operand_pads = pads.operands.iter().copied().map(PadIndex).collect();
            TailPlan::new(&residual, &layout, entry.opening_row_digest)?
        } else {
            self.tail(&residual, entry)?
        };
        let pad = plan.pad_setup.params();
        let first = First::from_expanded(
            Arc::clone(residual.expanded()),
            SigmaWitnessLayout::required_v_len(Some(residual.geometry()), &pad)?,
        )?;
        let w = SigmaWitnessLayout::compute(Some(&residual), &plan.pad_setup, &first)?;
        assert_eq!(entry.nu_z, plan.sigma.projection_plan.nu_z() as usize);
        assert_eq!(entry.nu_aux, w.nu_aux);
        assert_eq!(entry.required_stream_len, plan.required);
        assert_eq!(w.n_z, plan.sigma.n_z());
        assert_eq!(w.first_msg_commitment_len, First::IMAGE_LEN);
        let (joint, mode, root_setup_fields) = self.completion(&plan)?;
        let replayed = plan.entry(mode);
        assert_eq!(replayed.tail_digest, entry.tail_digest);
        if shapes.is_some() {
            assert_eq!(&replayed, entry);
        }
        let root = &joint.schedule().root.params;
        let [z_group, aux_group] = root.groups() else {
            return Err("expected response and auxiliary groups".into());
        };
        let z = &z_group.profile;
        let aux = &aux_group.profile;
        assert_eq!(joint.profiles().precommitteds.as_slice(), &[*z]);
        assert_eq!(joint.profiles().final_group, *aux);
        let d = residual.ring_dim();
        let blocks = residual.live_blocks();
        let slices = Q128Profile::FIRST_MSG_SLICES;
        let mut matrices = vec![
            matrix(
                "A_res",
                "residual inner",
                (residual.inner_rank(), residual.block_width(), d),
                "residual blocks",
                blocks,
                blocks,
            ),
            matrix(
                "[B_res|B'_res]",
                "residual outer",
                (
                    residual.outer_rank(),
                    (w.t_hat_res_len + w.r_res_len) / d,
                    d,
                ),
                "none",
                1,
                1,
            ),
            matrix(
                "A_p",
                "pad commitment",
                (pad.rank_p, pad.total_cols, pad.ring_dim),
                "none",
                1,
                1,
            ),
            matrix(
                "L",
                "masking row",
                (
                    pad.claim_extension_degree(),
                    pad.blinding_cols,
                    pad.ring_dim,
                ),
                "none",
                1,
                1,
            ),
            matrix(
                "A_fm",
                "first message",
                (
                    Q128Profile::FIRST_MSG_RANK,
                    first.slice_cols(),
                    Q128Profile::FIRST_MSG_RING_DIM,
                ),
                "first-message slices",
                0,
                slices,
            ),
        ];
        for (chain, compressor, attempt) in [
            ("res", residual.u_res_compression(), false),
            ("p", plan.pad_setup.compression(), false),
            ("fm", first.compression(), true),
        ] {
            for (name, cols, dim) in [
                ("K1", compressor.map1().input_width(), w.compression_d1),
                ("K2", compressor.map2().input_width(), w.compression_d2),
            ] {
                matrices.push(matrix(
                    &format!("{name}_{chain}"),
                    "binary compression",
                    (1, cols, dim),
                    "common prefix across chains",
                    usize::from(!attempt),
                    usize::from(attempt),
                ));
            }
        }
        // The two committed groups may use different ring dimensions and widths.
        let mut completion = BTreeMap::new();
        for (name, group) in [("A_0_z", z_group), ("A_0_aux", aux_group)] {
            let inner = &group.profile.inner;
            let a = &inner.matrix;
            matrices.push(matrix(
                name,
                "completion root",
                (a.output_rank(), a.input_width(), a.ring_dimension()),
                "blocks of this group",
                group.profile.blocks.live_blocks,
                0,
            ));
            let _ = completion.insert(
                name,
                json!({
                    "source_digits": inner.digits.num_digits,
                    "source_base": 1usize << inner.digits.log_basis,
                    "fold_digits": group.opening.num_digits_fold,
                    "fold_base": 1usize << group.opening.log_basis_open,
                    "opening_digits": group.opening.num_digits_open,
                }),
            );
        }
        let proj = &plan.sigma.projection_plan;
        let pad_rows = pad.rank_p + pad.claim_extension_degree();
        let pad_fields = pad_rows * pad.total_cols * pad.ring_dim;
        assert!(pad_fields <= plan.required);
        assert_eq!(
            w.bin_first_msg_len,
            w.first_msg_len * AkitaField::MODULUS_BITS as usize
        );
        let config = residual.geometry().config;
        let response = BTreeMap::from([
            ("w_k_padded", w.w_k_padded_len),
            ("t_hat_res", w.t_hat_res_len),
            ("r_res", w.r_res_len),
            ("pad", w.pad_len),
        ]);
        let auxiliary = BTreeMap::from([
            ("bin_a", w.bin_first_msg_len),
            ("bin_theta", w.bin_theta_len),
            ("xi_res", w.xi_a1_len + w.xi_a2_len),
            ("xi_p", w.xi_p1_len + w.xi_p2_len),
            ("xi_fm", w.xi_fm1_len + w.xi_fm2_len),
        ]);
        Ok(json!({
            "k": k, "log_t": log_t, "trace_length": 1usize << log_t,
            "cut_level": config.cut_level(), "response_digits": config.response_digits(),
            "d_res": d, "first_msg_slices": slices, "offload": matches!(self.mode, CompletionMode::Offload),
            "sigma": plan.sigma.sigma, "h_z": plan.sigma.z_l2_sq_bound,
            "z_linf": plan.sigma.z_linf_bound, "response_bits": plan.width as u8,
            "projection": {
                "groups": proj.groups(), "widths": proj.widths(), "radices": proj.radices(),
                "outputs": proj.num_outputs(), "q_z_upper": proj.q_z_upper().to_string(),
                "modulus": proj.modulus().to_string(),
            },
            "uncompressed_fields": {
                "a": w.first_msg_len, "u_res": residual.outer_image_len(),
                "t_p": pad.image_len, "t_fm": w.first_msg_commitment_len,
            },
            "pad_reservation": { "rows": pad_rows, "cols": pad.total_cols, "fields": pad_fields },
            "completion_root": completion,
            "root_setup_fields": root_setup_fields,
            "required_stream_len": entry.required_stream_len, "pad_parameters": pad,
            "matrices": matrices,
            "group_0": group(response,w.n_z,entry.nu_z,z.blocks.live_blocks),
            "group_1": group(auxiliary,w.n_aux,entry.nu_aux,aux.blocks.live_blocks),
            "compression_entries_by_level": {
                "xi_res": [w.xi_a1_len,w.xi_a2_len],
                "xi_p": [w.xi_p1_len,w.xi_p2_len],
                "xi_fm": [w.xi_fm1_len,w.xi_fm2_len]
            }
        }))
    }
}

type First = FirstMessageCommitSetup<
    AkitaField,
    { Q128Profile::FIRST_MSG_RING_DIM },
    { Q128Profile::COMPRESSION_D1 },
    { Q128Profile::COMPRESSION_D2 },
    { Q128Profile::CRT_NUM_PRIMES },
    { Q128Profile::FIRST_MSG_SLICES },
>;

fn group(parts: BTreeMap<&str, usize>, active: usize, log_size: usize, blocks: usize) -> Value {
    assert_eq!(parts.values().sum::<usize>(), active);
    assert!(active <= 1usize << log_size);
    json!({
        "components": parts, "active": active,
        "padded": 1usize << log_size, "padded_log_size": log_size, "root_blocks": blocks
    })
}

fn matrix(
    name: &str,
    role: &str,
    (rows, cols, ring_dim): (usize, usize, usize),
    shared: &str,
    fixed: usize,
    per_attempt: usize,
) -> Value {
    let field_bytes = AkitaField::MODULUS_BITS.div_ceil(8) as usize;
    let bytes = rows * cols * ring_dim * field_bytes;
    json!({
        "name": name, "role": role, "rows": rows, "cols": cols,
        "ring_dimension": ring_dim, "field_bytes": field_bytes,
        "bytes": bytes, "mib": bytes as f64 / 1_048_576.0,
        "shared_across": shared, "applications_per_proof": fixed + per_attempt,
        "additional_per_retry": per_attempt
    })
}

impl Report {
    fn completion(
        &self,
        plan: &TailPlan,
    ) -> ReportResult<(&ResolvedScheduleRow, TailMatrixMode, usize)> {
        let key = match plan.width {
            ZWidth::Z19 => completion_key(&self.bundle.z19, plan),
            ZWidth::Z20 => completion_key(&self.bundle.z20, plan),
        }?;
        let joint = self.bundle.aux.resolve_key(&key)?;
        let mode = if matches!(self.mode, CompletionMode::Offload) {
            TailMatrixMode::offloaded(joint)?
        } else {
            TailMatrixMode::Direct
        };
        let fields = akita_params::active_setup_field_len(
            &joint.schedule().root.params,
            &key.opening_layout()?,
        )?;
        Ok((joint, mode, fields))
    }

    fn tail(
        &self,
        residual: &ResidualCommitmentSetup<AkitaField>,
        entry: &ZkTailManifestEntry,
    ) -> ReportResult<TailPlan> {
        let d = residual.ring_dim();
        let rank = MIN_RESIDUAL_SIGMA_BINDING_RANK;
        // AKZKMD03 binds counts in the tail digest, but only stores a separate hash
        // of pad order. Any distinct operand indices suffice for geometry.
        let empty = PadLayout::new(0, 0)?;
        let minimum = PadCommitmentParams::new(Q128Profile::MODULUS_PROFILE, d, rank, &empty)?;
        let max_cols = entry.required_stream_len / d / (rank + minimum.claim_extension_degree());
        let capacity = max_cols
            .checked_sub(minimum.total_cols)
            .ok_or("short pad stream")?;
        let slots = d / PAD_DIGITS_PER_FIELD_ELEMENT;
        // Try a full-width pad matrix first. Another shared view can set the maximum.
        (0..capacity + 1)
            .into_par_iter()
            .by_exponential_blocks()
            .find_map_any(|unused| {
                let available = capacity - unused;
                let mut layout = empty.clone();
                for operands in 0..=available / minimum.g_mask_cols {
                    let regular_cols = available - operands * minimum.g_mask_cols;
                    layout.operand_pads = (0..operands).map(PadIndex).collect();
                    let end = regular_cols * slots;
                    for regular in (end + 1).saturating_sub(slots)..=end {
                        layout.num_pads = regular + operands;
                        layout.auxiliary = layout.num_pads..layout.num_pads;
                        if let Ok(plan) = TailPlan::new(residual, &layout, entry.opening_row_digest)
                        {
                            if (plan.nu_z, plan.nu_aux, plan.required)
                                != (entry.nu_z, entry.nu_aux, entry.required_stream_len)
                            {
                                continue;
                            }
                            let mode = if matches!(self.mode, CompletionMode::Offload) {
                                let Ok((_, mode, _)) = self.completion(&plan) else {
                                    continue;
                                };
                                mode
                            } else {
                                TailMatrixMode::Direct
                            };
                            if plan.entry(mode).tail_digest == entry.tail_digest {
                                return Some(plan);
                            }
                        }
                    }
                }
                None
            })
            .ok_or_else(|| "no pad counts reproduce the packaged tail digest".into())
    }
}

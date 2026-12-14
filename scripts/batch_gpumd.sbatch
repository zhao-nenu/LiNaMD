#!/bin/bash
#SBATCH --job-name=General
#SBATCH --partition=16V100
#SBATCH --nodes=1
#SBATCH --ntasks=1          # Nodes * GPUs-per-node * Ranks-per-GPU
#SBATCH --gpus-per-node=1   # Specify the GPUs-per-node
#SBATCH --qos=flood-1o2gpu  # Depending on your needs [Priority: rush-* > improper-* = huge-* > flood-* = ultimate-*]
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.out

JOB_START_EPOCH="$(date +%s)"
TIMING_FILE="$PWD/timing_${SLURM_JOB_ID:-manual}.tsv"
printf 'label\tstatus\tstart_epoch\tend_epoch\tduration_s\n' > "$TIMING_FILE"

log_timing() {
    local label="$1"
    local status="$2"
    local start_epoch="$3"
    local end_epoch="$4"
    printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$status" "$start_epoch" "$end_epoch" "$((end_epoch - start_epoch))" >> "$TIMING_FILE"
    printf '[TIME] %s status=%s duration_s=%s\n' "$label" "$status" "$((end_epoch - start_epoch))" >&2
}

run_timed() {
    local label="$1"
    local start_epoch
    local end_epoch
    local status

    shift
    start_epoch="$(date +%s)"
    "$@"
    status=$?
    end_epoch="$(date +%s)"
    log_timing "$label" "$status" "$start_epoch" "$end_epoch"
    return "$status"
}

run_gpumd() {
    "$GPUMD_BIN" > gpumd.log 2>&1
}

run_gpumd_with_status() {
    local status_file="$1"
    local status

    timeout "$SMOKE_TIMEOUT_SECONDS" "$GPUMD_BIN" > gpumd.log 2>&1
    status=$?
    printf '%s\n' "$status" > "$status_file"
    return 0
}

printf '[INFO] batch started: job=%s host=%s workdir=%s time=%s\n' "${SLURM_JOB_ID:-NA}" "$(hostname)" "$PWD" "$(date)"
finish_execution() {
    local status=$?
    local end_epoch publisher
    end_epoch="$(date +%s)"
    log_timing total "$status" "$JOB_START_EPOCH" "$end_epoch"
    if [[ -n "${MATERIAL_DIR:-}" && -n "${PYTHON_BIN:-}" ]]; then
        publisher="$(find_helper_script production_status.py)" && \
            "$PYTHON_BIN" "$publisher" execution "$MATERIAL_DIR" --phase first_pass --exit-code "$status" || true
    fi
    printf '[INFO] process finished: exit_code=%s (scheduler and scientific status recorded separately) time=%s\n' "$status" "$(date)"
}
trap finish_execution EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

start_epoch="$(date +%s)"
source /etc/profile.d/modules.sh 2>/dev/null
status=$?
end_epoch="$(date +%s)"
log_timing "load /etc/profile.d/modules.sh" "$status" "$start_epoch" "$end_epoch"

start_epoch="$(date +%s)"
source /usr/share/modules/init/bash 2>/dev/null
status=$?
end_epoch="$(date +%s)"
log_timing "load /usr/share/modules/init/bash" "$status" "$start_epoch" "$end_epoch"

run_timed "start nvidia-smi dmon" bash -c 'nvidia-smi dmon -s pucvmte -o T > "nvdmon_job-${SLURM_JOB_ID:-manual}.log" &'

source "${GPUMD_ENV_SH:-/path/to/gpumd/5.7-dpa/env.sh}"

set -u

SCRIPT_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
    SCRIPT_PATH="$(readlink -f "$SCRIPT_PATH" 2>/dev/null || printf '%s' "$SCRIPT_PATH")"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd -P)"

CASES=(0 1 2)
TEMPS=(700 600 500 400)
FOLLOWUP_TEMPS=(600 500 400)
PYTHON_BIN="${PYTHON_BIN:-/path/to/linamd/.venv/bin/python}"
POSTPROCESS_PYTHON_BIN="${POSTPROCESS_PYTHON_BIN:-/path/to/linamd/.venv/bin/python}"
POSTPROCESS_CUDA_HOME="${POSTPROCESS_CUDA_HOME:-/opt/devtools/nvidia/cuda-12.4.1}"
HELPER_SCRIPT_DIR="${HELPER_SCRIPT_DIR:-}"
GPUMD_BIN="${GPUMD_BIN:-/path/to/gpumd/5.7-dpa/bin/gpumd-source-order-aligned-20260827}"
GPUMD_SHA256="${GPUMD_SHA256:-9ee49bf2ce400419d7790d1a19cdf27eb7d8e7c12ebed69c6dbf947b7a1d29cf}"
POTENTIAL_FILE="${POTENTIAL_FILE:-/path/to/linamd/models/gpumd/DPA4C-Neo-OMat24-v20260819/compressed_model.pt2}"
DP_SETTINGS_FILE="${DP_SETTINGS_FILE:-}"
POTENTIAL_SHA256="${POTENTIAL_SHA256:-25db9f53fcd4a09f888030848e486d25820395395bc44b5871856a6dc586941b}"
SOURCE_CHECKPOINT_FILE="${SOURCE_CHECKPOINT_FILE:-/path/to/linamd/models/org/DPA4C-Neo-OMat24-v20260819.pt}"
SOURCE_CHECKPOINT_SHA256="${SOURCE_CHECKPOINT_SHA256:-db433ef9d9297543708eb5daf49538b46c019027f4de1846f910680550b55899}"
HIGH_DENSITY_BACKEND="${HIGH_DENSITY_BACKEND:-auto}"
HIGH_DENSITY_DELETE_TRAJECTORY="${HIGH_DENSITY_DELETE_TRAJECTORY:-yes}"
RUN_UNIT_CELL_VAN_HOVE="${RUN_UNIT_CELL_VAN_HOVE:-yes}"
VAN_HOVE_ORIGIN_COUNT="${VAN_HOVE_ORIGIN_COUNT:-32}"
RUN_HAVEN_POSTPROCESS="${RUN_HAVEN_POSTPROCESS:-yes}"
EA_MIN_R2_FOR_NORMAL="${EA_MIN_R2_FOR_NORMAL:-0.5}"
ADAPTIVE_REPEAT_SCRIPT="${ADAPTIVE_REPEAT_SCRIPT:-}"
SMOKE_STEPS=5000
SMOKE_TEMP=700
SMOKE_TIMEOUT_SECONDS=900
HEADER="#ICSD-ID atom_num ion_num 700_0 600_0 500_0 400_0 Ea_0 R2_0 700_1 600_1 500_1 400_1 Ea_1 R2_1 700_2 600_2 500_2 400_2 Ea_2 R2_2"

die() {
    printf '[ERROR] %s\n' "$*" >&2
    exit 1
}

find_root_dir() {
    local dir="$PWD"

    while [[ "$dir" != "/" ]]; do
        if [[ -f "${dir}/atomnum.dat" ]]; then
            printf '%s\n' "$dir"
            return 0
        fi
        dir="$(dirname "$dir")"
    done

    return 1
}

column_for() {
    local case_id="$1"
    local key="$2"
    local base

    base=$((4 + case_id * 6))
    case "$key" in
        700) printf '%d\n' "$base" ;;
        600) printf '%d\n' "$((base + 1))" ;;
        500) printf '%d\n' "$((base + 2))" ;;
        400) printf '%d\n' "$((base + 3))" ;;
        Ea) printf '%d\n' "$((base + 4))" ;;
        R2) printf '%d\n' "$((base + 5))" ;;
        *) return 1 ;;
    esac
}

update_atomnum() {
    local col="$1"
    local value="$2"
    local tmp_file

    {
        flock -x 200
        tmp_file="$(mktemp "${ROOT_DIR}/atomnum.XXXXXX")" || return 1
        awk -v id="$ICSD_ID" -v col="$col" -v value="$value" -v header="$HEADER" '
            BEGIN { found = 0 }
            NR == 1 && /^#/ { print header; next }
            $1 == id {
                for (i = NF + 1; i <= 21; i++) {
                    $i = "None"
                }
                $col = value
                found = 1
            }
            { print }
            END {
                if (!found) {
                    printf "%s", id
                    for (i = 2; i <= 21; i++) {
                        if (i == col) {
                            printf " %s", value
                        } else {
                            printf " None"
                        }
                    }
                    printf "\n"
                }
            }
        ' "$ATOMNUM_FILE" > "$tmp_file"
        mv "$tmp_file" "$ATOMNUM_FILE"
    } 200>"${ATOMNUM_FILE}.lock"
}

extract_sigma_total() {
    awk '/Sigma_accepted:/ { print $2; found = 1 } END { exit !found }' cond.dat
}

record_conductivity() {
    local case_id="$1"
    local temp="$2"
    local sigma
    local col

    check_md_complete "$PWD" || return 1
    local analyzer
    analyzer="$(find_helper_script production_transport.py)" || return 1
    "$PYTHON_BIN" "$analyzer" conductivity "$PWD" --ion "$ION" --temperature "$temp" || return 1
    sigma="$(extract_sigma_total)" || return 1
    if col="$(column_for "$case_id" "$temp")"; then
        update_atomnum "$col" "$sigma" || return 1
    elif [[ ! -f "${MATERIAL_DIR}/temperature_exploration.json" ]]; then
        return 1
    fi
    printf '%s\n' "$sigma"
}

record_ea() {
    local case_id="$1"
    local ea_col
    local r2_col
    local ea
    local r2

    rm -f activation_energy.dat
    local analyzer
    analyzer="$(find_helper_script production_transport.py)" || return 1
    "$PYTHON_BIN" "$analyzer" ea "$PWD" --ion "$ION" --min-r2 "$EA_MIN_R2_FOR_NORMAL" || return 1
    ea_col="$(column_for "$case_id" Ea)" || return 1
    r2_col="$(column_for "$case_id" R2)" || return 1
    if [[ ! -f activation_energy.dat ]]; then
        update_atomnum "$ea_col" None
        update_atomnum "$r2_col" None
        return 0
    fi
    read -r ea r2 < <(awk 'NR == 2 { print $1, $2 }' activation_energy.dat)
    if [[ -z "${ea:-}" || -z "${r2:-}" ]]; then
        ea=None
        r2=None
    fi
    update_atomnum "$ea_col" "$ea"
    update_atomnum "$r2_col" "$r2"
}

arrhenius_invalid_cases() {
    local base_dir="$1"
    shift
    local case_id
    local fit_file
    local ea
    local r2
    local invalid=""
    local reason

    for case_id in "$@"; do
        fit_file="${base_dir}/${case_id}/activation_energy.dat"
        reason=""
        if [[ ! -s "$fit_file" ]]; then
            reason="missing_fit"
        else
            read -r ea r2 < <(awk 'NR == 2 { print $1, $2 }' "$fit_file")
            if [[ -z "${ea:-}" || -z "${r2:-}" ]]; then
                reason="missing_fit"
            elif [[ ! "$ea" =~ ^[+-]?[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$ && ! "$ea" =~ ^[+-]?[.][0-9]+([eE][+-]?[0-9]+)?$ ]]; then
                reason="invalid_fit"
            elif [[ ! "$r2" =~ ^[+-]?[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$ && ! "$r2" =~ ^[+-]?[.][0-9]+([eE][+-]?[0-9]+)?$ ]]; then
                reason="invalid_fit"
            else
                reason="$(awk -v ea="$ea" -v r2="$r2" -v min_r2="$EA_MIN_R2_FOR_NORMAL" '
                    BEGIN {
                        if (ea + 0 > 1e308 || ea + 0 < -1e308 || r2 + 0 > 1e308 || r2 + 0 < -1e308) {
                            print "invalid_fit"
                        } else if (ea < 0) {
                            print "negative_ea"
                        } else if (r2 < min_r2) {
                            print "low_r2"
                        }
                    }
                ')"
            fi
        fi
        if [[ -n "$reason" ]]; then
            invalid="${invalid:+${invalid},}case${case_id}_${reason}"
        fi
    done

    printf '%s\n' "$invalid"
}

update_material_screen_status() {
    local publisher
    publisher="$(find_helper_script production_status.py)" || return 1
    local source_args=()
    "$PYTHON_BIN" "$publisher" override "$MATERIAL_DIR" \
        --root-status "${ROOT_DIR}/atomnum_screen_status.tsv" --icsd-id "$ICSD_ID" \
        --status "$1" --reason "$2" "${source_args[@]}"
}

find_helper_script() {
    local name="$1"
    local dir="$PWD"

    if [[ -f "${SCRIPT_DIR}/${name}" ]]; then
        printf '%s\n' "${SCRIPT_DIR}/${name}"
        return 0
    fi
    if [[ -f "${HELPER_SCRIPT_DIR}/${name}" ]]; then
        printf '%s\n' "${HELPER_SCRIPT_DIR}/${name}"
        return 0
    fi

    if command -v "$name" >/dev/null 2>&1; then
        command -v "$name"
        return 0
    fi

    while [[ "$dir" != "/" ]]; do
        if [[ -f "${dir}/${name}" ]]; then
            printf '%s\n' "${dir}/${name}"
            return 0
        fi
        if [[ -f "${dir}/results/${name}" ]]; then
            printf '%s\n' "${dir}/results/${name}"
            return 0
        fi
        dir="$(dirname "$dir")"
    done

    return 1
}

ensure_preprocess_success() {
    awk -v id="$ICSD_ID" '
        NR > 1 && $1 == id {
            found = 1
            ok = ($2 != "None" && $3 != "None" && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && $2 > 0 && $3 > 0)
        }
        END { exit !(found && ok) }
    ' "$ATOMNUM_FILE"
}

mobile_group_matches_target() {
    local case_id
    local model_path

    for case_id in "${CASES[@]}"; do
        model_path="${MATERIAL_DIR}/${case_id}/model.xyz"
        [[ -f "$model_path" ]] || model_path="${MATERIAL_DIR}/model.xyz"
        awk -v ion="$ION" '
            NR > 2 && $1 == ion { target++ }
            NR > 2 && $5 == 0 { group0++; if ($1 != ion) wrong++ }
            END { exit !(target > 0 && group0 == target && wrong == 0) }
        ' "$model_path" || return 1
    done
}

prepare_smoke_dir() {
    local smoke_dir="${MATERIAL_DIR}/smoke"

    mkdir -p "$smoke_dir"
    ln -sfn "${MATERIAL_DIR}/model.xyz" "${smoke_dir}/model.xyz"
    ln -sfn "$(readlink -f "$DP_SETTINGS_FILE")" "${smoke_dir}/dp_settings.txt"
    ln -sfn "$(readlink -f "$POTENTIAL_FILE")" "${smoke_dir}/potential.pt2"
    cat > "${smoke_dir}/run.in" <<EOF
potential       dp_settings.txt potential.pt2

time_step      2

ensemble       nvt_bdp ${SMOKE_TEMP} ${SMOKE_TEMP} 200

dump_thermo    100

dump_restart   100

dump_xyz       100 smoke.xyz precision double velocity force group_labels unwrapped_position

run            ${SMOKE_STEPS}
EOF
    if [[ -f "${MATERIAL_DIR}/md_timestep.json" ]]; then
        "$PYTHON_BIN" "$(find_helper_script md_timestep.py)" "$MATERIAL_DIR" "${smoke_dir}/run.in" || return 1
    fi
}

run_material_smoke() {
    local checker
    local smoke_dir="${MATERIAL_DIR}/smoke"
    local report="${MATERIAL_DIR}/smoke_status.json"
    local gpumd_status
    local reuse_status
    local evaluation_status
    local superseded_epoch

    checker="$(find_helper_script check_md_smoke.py)" || return 1
    if [[ -s "$report" ]]; then
        "$PYTHON_BIN" "$checker" reuse \
            --model "${MATERIAL_DIR}/model.xyz" \
            --potential "$POTENTIAL_FILE" \
            --gpumd-bin "$GPUMD_BIN" \
            --report "$report" --timestep-fs "${MD_TIMESTEP_FS:-2}"
        reuse_status=$?
        if [[ "$reuse_status" -ne 3 ]]; then
            return "$reuse_status"
        fi
        superseded_epoch="$(date +%s)"
        if [[ -d "$smoke_dir" ]]; then
            mv "$smoke_dir" "${MATERIAL_DIR}/smoke.superseded.${superseded_epoch}" || return 1
        fi
        cp -p "$report" "${report}.superseded.${superseded_epoch}" || return 1
    elif [[ -d "$smoke_dir" ]]; then
        superseded_epoch="$(date +%s)"
        mv "$smoke_dir" "${MATERIAL_DIR}/smoke.superseded.${superseded_epoch}" || return 1
    fi

    prepare_smoke_dir || return 1
    cd "$smoke_dir" || return 1
    run_gpumd_with_status gpumd.exit_code || return 1
    gpumd_status="$(cat gpumd.exit_code)"
    cd "$MATERIAL_DIR" || return 1
    "$PYTHON_BIN" "$checker" evaluate \
        --smoke-dir "$smoke_dir" \
        --material-dir "$MATERIAL_DIR" \
        --icsd-id "$ICSD_ID" \
        --gpumd-exit-code "$gpumd_status" \
        --model "${MATERIAL_DIR}/model.xyz" \
        --potential "$POTENTIAL_FILE" \
        --gpumd-bin "$GPUMD_BIN" \
        --report "$report" --timestep-fs "${MD_TIMESTEP_FS:-2}"
    evaluation_status=$?
    if [[ "$evaluation_status" -eq 0 ]]; then
        rm -f "${smoke_dir}/smoke.xyz" || return 1
    fi
    return "$evaluation_status"
}

first_match() {
    local pattern="$1"
    local match

    match="$(compgen -G "$pattern" | sort | head -n 1 || true)"
    [[ -n "$match" ]] || return 1
    printf '%s\n' "$match"
}

reference_cell_for_case() {
    local case_id="$1"
    local initial_dir="${MATERIAL_DIR}/${case_id}"
    local resolver

    [[ -f "${initial_dir}/model.xyz" ]] || initial_dir="$MATERIAL_DIR"
    resolver="$(find_helper_script postprocess_md/density_reference.py)" || return 1
    "$POSTPROCESS_PYTHON_BIN" "$resolver" --run-dir "$initial_dir"
}

reference_structure_for_case() {
    # Ionic radii retain the SC structure indexed by orthogonal_atom_index.
    local case_id="$1"
    local ref

    if ref="$(first_match "${MATERIAL_DIR}/${case_id}/*.normalized_SC_MinVol*.cif")" || ref="$(first_match "${MATERIAL_DIR}/*.normalized_SC_MinVol*.cif")" || ref="$(first_match "${MATERIAL_DIR}/${case_id}/*SC_MinVol*.cif")" || ref="$(first_match "${MATERIAL_DIR}/*SC_MinVol*.cif")" || ref="$(first_match "${MATERIAL_DIR}/${case_id}/*.cif")" || ref="$(first_match "${MATERIAL_DIR}/*.cif")" || ref="$(first_match "${MATERIAL_DIR}/${case_id}/*.vasp")" || ref="$(first_match "${MATERIAL_DIR}/*.vasp")"; then
        printf '%s\n' "$ref"
        return 0
    fi
    return 1
}

run_high_density_migration() {
    local run_dir="$1"
    check_md_complete "$run_dir" || return 1
    local case_id="$2"
    local temp="$3"
    local processor
    local reference_cell
    local reference_structure
    local delete_args=()

    processor="$(find_helper_script postprocess_md/high_density_migration.py)" || die "high_density_migration.py not found"
    reference_cell="$(reference_cell_for_case "$case_id")" || die "reference cell not found for case $case_id"
    reference_structure="$(reference_structure_for_case "$case_id")" || die "complete reference structure not found for case $case_id"
    [[ -s "${run_dir}/temp.xyz" ]] || die "missing high-density trajectory: ${run_dir}/temp.xyz"
    if [[ "$HIGH_DENSITY_DELETE_TRAJECTORY" == "yes" ]]; then
        delete_args=(--delete-trajectory)
    fi
    run_timed "high-density trajectory processing case=${case_id} temp=${temp}" \
        env CUDA_HOME="$POSTPROCESS_CUDA_HOME" \
        "$POSTPROCESS_PYTHON_BIN" "$processor" \
        --run-dir "$run_dir" \
        --trajectory-file temp.xyz \
        --output-dir "${run_dir}/postprocess" \
        --reference-cell "$reference_cell" \
        --reference-structure "$reference_structure" \
        --mobile-species "$ION" \
        --grid-spacing 0.1 \
        --model-grid-spacing 0.1 \
        --min-grid 32 \
        --max-grid 512 \
        --density-sigma 0.22 \
        --max-sites 0 \
        --assignment-radius 1.8 \
        --min-residence-ps 0.1 \
        --backend "$HIGH_DENSITY_BACKEND" \
        "${delete_args[@]}"
}

high_density_complete() {
    local run_dir="$1"
    local output_dir="${run_dir}/postprocess"
    local name

    for name in migration_summary.json migration_run_summary.json migration_site.csv migration_edges.csv migration_site_graph.json unit_cell_graph_features.npz; do
        [[ -s "${output_dir}/${name}" ]] || return 1
    done
    local checker
    checker="$(find_helper_script gpumd_completion.py)" || return 1
    "$PYTHON_BIN" "$checker" "$run_dir" --validate-high-density >/dev/null
}

compress_low_density_trajectory() {
    local run_dir="$1"
    check_md_complete "$run_dir" || return 1
    local compressor

    if [[ -s "${run_dir}/dump.npz" && ! -e "${run_dir}/dump.xyz" ]]; then
        local checker
        checker="$(find_helper_script gpumd_completion.py)" || return 1
        "$PYTHON_BIN" "$checker" "$run_dir" --validate-dump-npz >/dev/null
        return $?
    fi
    [[ -s "${run_dir}/dump.xyz" ]] || die "missing low-density trajectory in $run_dir"
    compressor="$(find_helper_script compress_trajectory.py)" || die "compress_trajectory.py not found"
    run_timed "compress low-density trajectory" \
        "$POSTPROCESS_PYTHON_BIN" "$compressor" to_npz \
        "${run_dir}/dump.xyz" "${run_dir}/dump.npz" --delete-input
}

run_unit_cell_van_hove() {
    local run_dir="$1"
    local case_id="$2"
    local temp="$3"
    local output_dir="${run_dir}/postprocess"
    local summary="${output_dir}/unit_cell_atom_van_hove_summary.json"
    local processor
    local reference_cell

    [[ "$RUN_UNIT_CELL_VAN_HOVE" == "yes" ]] || return 0
    if [[ -s "$summary" ]] && "$POSTPROCESS_PYTHON_BIN" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("merged_into")=="unit_cell_graph_features.npz" else 1)' "$summary"; then
        return 0
    fi
    processor="$(find_helper_script postprocess_md/unit_cell_van_hove.py)" || die "unit_cell_van_hove.py not found"
    reference_cell="$(reference_cell_for_case "$case_id")" || die "reference cell not found for case $case_id"
    run_timed "unit-cell van Hove case=${case_id} temp=${temp}" \
        "$POSTPROCESS_PYTHON_BIN" "$processor" \
        --run-dir "$run_dir" \
        --trajectory-file dump.npz \
        --output-dir "$output_dir" \
        --origin-count "$VAN_HOVE_ORIGIN_COUNT" \
        --unit-cell-structure "$reference_cell" \
        --no-plots
}

run_haven_eh_postprocess() {
    local run_dir="$1"
    local case_id="$2"
    local temp="$3"
    local output_file="${run_dir}/postprocess/haven_eh.json"
    local processor

    [[ "$RUN_HAVEN_POSTPROCESS" == "yes" ]] || return 0
    [[ -s "$output_file" ]] && return 0
    processor="$(find_helper_script postprocess_md/haven_ratio.py)" || die "haven_ratio.py not found"
    run_timed "host-COM Haven/EH case=${case_id} temp=${temp}" \
        "$POSTPROCESS_PYTHON_BIN" "$processor" run "$run_dir" \
        --ion "$ION" --temperature "$temp"
}

check_md_complete() {
    local checker
    checker="$(find_helper_script gpumd_completion.py)" || return 1
    "$PYTHON_BIN" "$checker" "$@" >/dev/null
}

ensure_completed_run_outputs() {
    local run_dir="$1"
    check_md_complete "$run_dir" || return 1
    local case_id="$2"
    local temp="$3"

    if [[ -s "${run_dir}/temp.xyz" && "$HIGH_DENSITY_DELETE_TRAJECTORY" == "yes" ]]; then
        run_high_density_migration "$run_dir" "$case_id" "$temp" || return 1
    elif ! high_density_complete "$run_dir"; then
        [[ -s "${run_dir}/temp.xyz" ]] || die "cond.dat exists but high-density outputs and temp.xyz are missing in $run_dir"
        run_high_density_migration "$run_dir" "$case_id" "$temp" || return 1
    fi
    compress_low_density_trajectory "$run_dir" || return 1
    run_unit_cell_van_hove "$run_dir" "$case_id" "$temp" || return 1
    run_haven_eh_postprocess "$run_dir" "$case_id" "$temp" || return 1
}

MATERIAL_DIR="$PWD"
ROOT_DIR="$(find_root_dir)" || die "cannot find atomnum.dat in parent directories"
ATOMNUM_FILE="${ROOT_DIR}/atomnum.dat"
ICSD_ID="${MATERIAL_DIR#"$ROOT_DIR"/}"

# Slurm snapshots this file under /var/spool/slurmd, so SCRIPT_DIR is not the
# project directory at runtime. Prefer the material's validated links and
# locate helper scripts by walking back to the project root.
if [[ -z "$HELPER_SCRIPT_DIR" ]]; then
    helper_dir="$MATERIAL_DIR"
    while [[ "$helper_dir" != "/" ]]; do
        if [[ -f "$helper_dir/scripts/dp_settings.txt" ]]; then
            HELPER_SCRIPT_DIR="$helper_dir/scripts"
            break
        fi
        helper_dir="$(dirname "$helper_dir")"
    done
fi
MD_TIMESTEP_FS="$("$PYTHON_BIN" -c 'import sys; sys.path.insert(0,sys.argv[1]); from md_timestep import timestep; print(timestep(sys.argv[2]))' "${HELPER_SCRIPT_DIR:-$SCRIPT_DIR}" "$MATERIAL_DIR")" || die "invalid timestep record"
explorer="$(find_helper_script temperature_exploration.py)" || die "temperature_exploration.py not found"
"$PYTHON_BIN" "$explorer" planned "$MATERIAL_DIR" >/dev/null || die "missing or invalid production exploration protocol; initialize 40/400 ps temperature exploration first"
status_publisher="$(find_helper_script production_status.py)" || die "production_status.py not found"
"$PYTHON_BIN" "$status_publisher" execution "$MATERIAL_DIR" --phase first_pass || die "cannot record execution state"
if [[ -z "$DP_SETTINGS_FILE" ]]; then
    DP_SETTINGS_FILE="${MATERIAL_DIR}/dp_settings.txt"
fi

case "$ICSD_ID" in
    disorder/*)
        disorder_checker="$(find_helper_script prepare_disorder.py)" || die "prepare_disorder.py not found"
        "$PYTHON_BIN" "$disorder_checker" verify "$MATERIAL_DIR" || die "invalid disorder preparation"
        ;;
esac

case "$ICSD_ID" in
    */Li/*) ION="Li" ;;
    */Na/*) ION="Na" ;;
    *) die "cannot determine migrating ion from path: $ICSD_ID" ;;
esac

ensure_preprocess_success || die "preprocess failed for $ICSD_ID: atom_num or ion_num is None in atomnum.dat"
mobile_group_matches_target || die "preprocess failed for $ICSD_ID: group 0 does not match target ion $ION"
[[ -s "$POTENTIAL_FILE" ]] || die "DPA4C compressed model not found: $POTENTIAL_FILE"
[[ -s "$DP_SETTINGS_FILE" ]] || die "DPA4C type map not found: $DP_SETTINGS_FILE"
[[ -x "$GPUMD_BIN" ]] || die "GPUMD binary not found or not executable: $GPUMD_BIN"
[[ "$(sha256sum "$GPUMD_BIN" | awk '{print $1}')" == "$GPUMD_SHA256" ]] || die "GPUMD binary SHA-256 mismatch for $GPUMD_BIN"
[[ -s "$SOURCE_CHECKPOINT_FILE" ]] || die "DPA4C source checkpoint not found: $SOURCE_CHECKPOINT_FILE"
[[ "$(sha256sum "$POTENTIAL_FILE" | awk '{print $1}')" == "$POTENTIAL_SHA256" ]] || die "DPA4C compressed model SHA-256 mismatch"
[[ "$(sha256sum "$SOURCE_CHECKPOINT_FILE" | awk '{print $1}')" == "$SOURCE_CHECKPOINT_SHA256" ]] || die "DPA4C source checkpoint SHA-256 mismatch"
[[ -s "${MATERIAL_DIR}/runtime_manifest.json" ]] || die "missing DPA4C runtime manifest for $ICSD_ID"
grep -Fq "\"sha256\": \"$POTENTIAL_SHA256\"" "${MATERIAL_DIR}/runtime_manifest.json" || die "runtime manifest model hash mismatch for $ICSD_ID"
grep -Fq "\"sha256\": \"$SOURCE_CHECKPOINT_SHA256\"" "${MATERIAL_DIR}/runtime_manifest.json" || die "runtime manifest source hash mismatch for $ICSD_ID"
grep -Fq "\"filename\": \"$GPUMD_BIN\"" "${MATERIAL_DIR}/runtime_manifest.json" || die "runtime manifest GPUMD path mismatch for $ICSD_ID"
grep -Fq "\"sha256\": \"$GPUMD_SHA256\"" "${MATERIAL_DIR}/runtime_manifest.json" || die "runtime manifest GPUMD hash mismatch for $ICSD_ID"

{
    flock -x 200
    if [[ ! -s "$ATOMNUM_FILE" ]]; then
        printf '%s\n' "$HEADER" > "$ATOMNUM_FILE"
    elif ! head -n 1 "$ATOMNUM_FILE" | grep -q '^#ICSD-ID '; then
        tmp_file="$(mktemp "${ROOT_DIR}/atomnum.XXXXXX")" || die "cannot create temp atomnum"
        {
            printf '%s\n' "$HEADER"
            cat "$ATOMNUM_FILE"
        } > "$tmp_file"
        mv "$tmp_file" "$ATOMNUM_FILE"
    fi
    if [[ ! -f "${ROOT_DIR}/atomnum_screen_status.tsv" ]]; then
        printf 'ICSD-ID\tstatus\treason\tscreen_temp\tmelting_status\thighest_non_melted_temp\tmelted_temps\tcase0_sigma700\tcase1_sigma700\tcase2_sigma700\tcase0_alpha\tcase1_alpha\tcase2_alpha\tcase0_alpha_std\tcase1_alpha_std\tcase2_alpha_std\tcase0_linear_r2\tcase1_linear_r2\tcase2_linear_r2\tcase0_host_alpha\tcase1_host_alpha\tcase2_host_alpha\tcase0_host_linear_r2\tcase1_host_linear_r2\tcase2_host_linear_r2\tcase0_host_slope\tcase1_host_slope\tcase2_host_slope\n' > "${ROOT_DIR}/atomnum_screen_status.tsv"
    fi
} 200>"${ATOMNUM_FILE}.lock"

run_timed "700 K material smoke" run_material_smoke
smoke_status=$?
if [[ "$smoke_status" -eq 2 && "$MD_TIMESTEP_FS" -eq 2 ]]; then
    retry_helper="$(find_helper_script md_timestep.py)" || die "md_timestep.py not found"
    if "$PYTHON_BIN" "$retry_helper" retry-after-smoke "$MATERIAL_DIR" "${MATERIAL_DIR}/smoke_status.json"; then
        MD_TIMESTEP_FS=1
        run_timed "700 K material smoke (1 fs stability retry)" run_material_smoke
        smoke_status=$?
        if [[ "$smoke_status" -eq 0 ]]; then
            update_material_screen_status "unconverged_or_mixed" \
                "1fs_stability_retry_passed; temperature_exploration_pending" || die "failed to publish retry status"
        fi
    fi
fi
if [[ "$smoke_status" -eq 2 ]]; then
    smoke_reason="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["reason"])' "${MATERIAL_DIR}/smoke_status.json")"
    update_material_screen_status "unstable_md" "$smoke_reason" || die "failed to record unstable smoke status"
    printf '[INFO] formal MD blocked for %s: unstable_md: %s\n' "$ICSD_ID" "$smoke_reason" >&2
    exit 0
elif [[ "$smoke_status" -ne 0 ]]; then
    die "material smoke test could not be evaluated for $ICSD_ID"
fi

exploration_shell="$(find_helper_script explore_temperatures.sh)" || die "exploration helper missing"
source "$exploration_shell"
run_temperature_exploration || die "temperature exploration failed; inspect stage evidence"
exit 0

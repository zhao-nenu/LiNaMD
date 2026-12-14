#!/usr/bin/env bash

# Usage:
#   bash prepare_gpumd_batch.sh test_sbatch_list.csv

set -u
shopt -s nullglob

SCRIPT_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
    SCRIPT_PATH="$(readlink -f "$SCRIPT_PATH" 2>/dev/null || printf '%s' "$SCRIPT_PATH")"
fi
ENTRY_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd -P)"
if [[ -f "${ENTRY_DIR}/dp_settings.txt" ]]; then
    DEFAULT_SCRIPT_TEMPLATE_DIR="$ENTRY_DIR"
else
    DEFAULT_SCRIPT_TEMPLATE_DIR="$(cd "${ENTRY_DIR}/.." && pwd -P)/scripts"
fi
SCRIPT_TEMPLATE_DIR="${SCRIPT_TEMPLATE_DIR:-$DEFAULT_SCRIPT_TEMPLATE_DIR}"
BATCH_SBATCH_TEMPLATE="${BATCH_SBATCH_TEMPLATE:-${SCRIPT_TEMPLATE_DIR}/batch_gpumd.sbatch}"
CLASSIFIER_SCRIPT="${CLASSIFIER_SCRIPT:-${SCRIPT_TEMPLATE_DIR}/classify_700k_screen.py}"
ADAPTIVE_REPEAT_SCRIPT="${ADAPTIVE_REPEAT_SCRIPT:-${SCRIPT_TEMPLATE_DIR}/adaptive_repeat.py}"
SET_MOBILE_GROUP_SCRIPT="${SET_MOBILE_GROUP_SCRIPT:-${SCRIPT_TEMPLATE_DIR}/set_mobile_group.py}"
CIF_NORMALIZER_SCRIPT="${CIF_NORMALIZER_SCRIPT:-${SCRIPT_TEMPLATE_DIR}/normalize_cif.py}"
GPUMD_BIN="${GPUMD_BIN:-/path/to/gpumd/5.7-dpa/bin/gpumd-source-order-aligned-20260827}"
GPUMD_SHA256="${GPUMD_SHA256:-9ee49bf2ce400419d7790d1a19cdf27eb7d8e7c12ebed69c6dbf947b7a1d29cf}"
POTENTIAL_FILE="${POTENTIAL_FILE:-/path/to/linamd/models/gpumd/DPA4C-Neo-OMat24-v20260819/compressed_model.pt2}"
DP_SETTINGS_FILE="${DP_SETTINGS_FILE:-${SCRIPT_TEMPLATE_DIR}/dp_settings.txt}"
POTENTIAL_SHA256="${POTENTIAL_SHA256:-25db9f53fcd4a09f888030848e486d25820395395bc44b5871856a6dc586941b}"
SOURCE_CHECKPOINT_FILE="${SOURCE_CHECKPOINT_FILE:-/path/to/linamd/models/org/DPA4C-Neo-OMat24-v20260819.pt}"
SOURCE_CHECKPOINT_SHA256="${SOURCE_CHECKPOINT_SHA256:-db433ef9d9297543708eb5daf49538b46c019027f4de1846f910680550b55899}"

PREPARE_KIND="${PREPARE_KIND:-order}"
CSV_FILE="${1:-sbatch_list.csv}"
ROOT_DIR="$(pwd -P)"
ATOMNUM_FILE="${ROOT_DIR}/atomnum.dat"
ATOMNUM_HEADER="#ICSD-ID atom_num ion_num 700_0 600_0 500_0 400_0 Ea_0 R2_0 700_1 600_1 500_1 400_1 Ea_1 R2_1 700_2 600_2 500_2 400_2 Ea_2 R2_2"
EMPTY_RESULT_FIELDS="None None None None None None None None None None None None None None None None None None"
REPEATS=(0 1 2)
MIN_CELL_LEN="${MIN_CELL_LEN:-27}"
ORTHOGONAL_ANGLE_TOL_DEG="2"
ORTHOGONAL_SEARCH_TIMEOUT_SEC="600"

log() {
    printf '[INFO] %s\n' "$*" >&2
}

warn() {
    printf '[WARN] %s\n' "$*" >&2
}

die() {
    printf '[ERROR] %s\n' "$*" >&2
    exit 1
}

record_atomnum() {
    local tmp_file
    local old_fields

    {
        flock -x 200
        tmp_file="$(mktemp "${ROOT_DIR}/atomnum.XXXXXX")" || return 1
        if [[ -f "$ATOMNUM_FILE" ]]; then
            old_fields="$(awk -v key="$1" '
                $1 == key || $1 == key "/0" || $1 == key "/1" || $1 == key "/2" {
                    for (i = 4; i <= 21; i++) {
                        printf "%s%s", (i == 4 ? "" : " "), (i <= NF ? $i : "None")
                    }
                }
            ' "$ATOMNUM_FILE" | tail -n 1)"
            awk -v key="$1" '
                /^#/ { print; next }
                $1 != key && $1 != key "/0" && $1 != key "/1" && $1 != key "/2" { print }
            ' "$ATOMNUM_FILE" > "$tmp_file"
        fi
        old_fields="${old_fields:-$EMPTY_RESULT_FIELDS}"
        if ! grep -q '^#ICSD-ID ' "$tmp_file" 2>/dev/null; then
            {
                printf '%s\n' "$ATOMNUM_HEADER"
                cat "$tmp_file"
            } > "${tmp_file}.new"
            mv "${tmp_file}.new" "$tmp_file"
        fi
        printf '%s %s %s %s\n' "$1" "$2" "$3" "$old_fields" >> "$tmp_file"
        mv "$tmp_file" "$ATOMNUM_FILE"
    } 200>"${ATOMNUM_FILE}.lock"
}

compact_atomnum() {
    local tmp_file

    [[ -f "$ATOMNUM_FILE" ]] || return 0
    {
        flock -x 200
        tmp_file="$(mktemp "${ROOT_DIR}/atomnum.XXXXXX")" || return 1
        awk -v header="$ATOMNUM_HEADER" '
            BEGIN { print header }
            /^#/ { next }
            NF >= 3 {
                key = $1
                if (key ~ /^disorder\/.*\/[012]$/) {
                    sub(/\/[012]$/, "", key)
                    $1 = key
                }
                if (!seen[key]++) {
                    keys[++n] = key
                }
                for (i = NF + 1; i <= 21; i++) {
                    $i = "None"
                }
                lines[key] = $0
            }
            END {
                for (i = 1; i <= n; i++) {
                    print lines[keys[i]]
                }
            }
        ' "$ATOMNUM_FILE" > "$tmp_file"
        mv "$tmp_file" "$ATOMNUM_FILE"
    } 200>"${ATOMNUM_FILE}.lock"
}

count_model_xyz() {
    awk '
        NR == 1 {
            total = $1
            if (total !~ /^[0-9]+$/) bad = 1
            next
        }
        NR > 2 && NF >= 5 && $5 == 0 { group0++ }
        END {
            if (bad || total == "") exit 1
            printf "%s %d\n", total, group0 + 0
        }
    ' model.xyz
}

model_matches_input() {
    local work_dir="$1"
    local input_file="$2"
    local marker="${work_dir}/model.xyz.source.sha256"
    local expected
    local recorded

    [[ -f "${work_dir}/model.xyz" && -f "$marker" ]] || return 1
    expected="$(sha256sum "${work_dir}/${input_file}" | awk '{print $1}')" || return 1
    read -r recorded < "$marker" || return 1
    [[ "$recorded" == "$expected" ]]
}

find_minvol() {
    local input_stem="$1"
    find . -maxdepth 1 -type f -name "${input_stem}_SC_MinVol*" -printf '%f\n' | sort -V | head -n 1
}

link_file() {
    local target="$1"
    local link_name="$2"

    if [[ "$target" = /* ]]; then
        target="$(readlink -f "$target")" || return 1
    else
        target="$(readlink -f "$(dirname "$link_name")/$target")" || return 1
    fi

    if [[ -L "$link_name" || ! -e "$link_name" ]]; then
        ln -sfn "$target" "$link_name"
    else
        warn "$link_name exists and is not a symlink; keep it"
    fi
}

link_batch_sbatch() {
    local object_dir="$1"

    link_file "$BATCH_SBATCH_TEMPLATE" "${object_dir}/batch_gpumd.sbatch"
}

order_ready() {
    local object_dir="$1"
    [[ -f "${object_dir}/model.xyz" && -s "${object_dir}/runtime_manifest.json" \
       && -s "${object_dir}/temperature_exploration.json" ]]
}

write_runtime_manifest() {
    local material_dir="$1"
    local atom_num="$2"
    local ion_num="$3"
    local model_sha
    local potential_sha
    local type_map_sha
    local source_sha
    local structure_contract_file=""
    local structure_contract_sha=""

    model_sha="$(sha256sum "${material_dir}/model.xyz" | awk '{print $1}')"
    potential_sha="$(sha256sum "$POTENTIAL_FILE" | awk '{print $1}')"
    type_map_sha="$(sha256sum "$DP_SETTINGS_FILE" | awk '{print $1}')"
    source_sha="$(sha256sum "$SOURCE_CHECKPOINT_FILE" | awk '{print $1}')"
    structure_contract_file="$(find "$material_dir" -maxdepth 1 -type f -name '*.structure_contract.json' -printf '%f\n' | sort | head -n 1)"
    if [[ -n "$structure_contract_file" ]]; then
        structure_contract_sha="$(sha256sum "${material_dir}/${structure_contract_file}" | awk '{print $1}')"
    fi
    "${PYTHON_BIN:-/path/to/linamd/.venv/bin/python}" - "$material_dir/runtime_manifest.json" \
        "$material_dir" "$atom_num" "$ion_num" "$model_sha" "$potential_sha" "$type_map_sha" "$SOURCE_CHECKPOINT_FILE" "$source_sha" "$GPUMD_BIN" "$GPUMD_SHA256" "$structure_contract_file" "$structure_contract_sha" <<'PY'
import json
from pathlib import Path
import sys

manifest, material, atom_num, ion_num, model_sha, potential_sha, type_map_sha, source_file, source_sha, gpumd_file, gpumd_sha, structure_contract_file, structure_contract_sha = sys.argv[1:]
payload = {
    "schema": "dpa4c-highthroughput-runtime-v1",
    "engine": "GPUMD 5.7 with DeePMD-kit PyTorch backend",
    "gpumd_binary": {"filename": gpumd_file, "sha256": gpumd_sha},
    "material_dir": material,
    "model": "DPA4C-Neo-OMat24-v20260819",
    "structure": {"atom_count": int(atom_num), "mobile_count": int(ion_num)},
    "source_checkpoint": {
        "filename": source_file,
        "sha256": source_sha,
    },
    "runtime_model": {"filename": "potential.pt2", "sha256": potential_sha},
    "type_map": {"filename": "dp_settings.txt", "sha256": type_map_sha},
    "model_xyz_sha256": model_sha,
    "slurm": {"partition": "16V100", "gpus_per_node": 1, "qos": "flood-1o2gpu"},
    "trajectory_seeds": {"0": 22, "1": 42, "2": 97},
}

if structure_contract_file:
    payload["structure_contract"] = {
        "filename": structure_contract_file,
        "sha256": structure_contract_sha,
    }
material_path = Path(material)
timing_record = material_path / 'md_timestep.json'
dt = 2
if timing_record.exists():
    timing = json.loads(timing_record.read_text())
    if timing.get('schema') != 'dpa4c-1fs-retry-v1' or timing.get('timestep_fs') != 1:
        raise ValueError('invalid md_timestep.json')
    dt = 1
if (material_path / 'temperature_exploration.json').exists() or not any(material_path.glob('[012]/*/gpumd.log')):
    payload['temperature_protocol'] = {
        'schema': 'dpa4c-temperature-exploration-v1', 'timestep_fs': dt,
        'equilibration_steps': 40000 // dt, 'production_steps': 400000 // dt,
        'temperature_bounds_K': [400, 1300], 'minimum_fit_points': 3,
        'production_initial_state': 'same-repeat equilibration/restart.xyz',
    }
Path(manifest).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
}

write_adaptive_policy() {
    local material_dir="$1"
    local python_bin="${PYTHON_BIN:-/path/to/linamd/.venv/bin/python}"

    "$python_bin" "$ADAPTIVE_REPEAT_SCRIPT" init "$material_dir"
}

make_model_xyz() {
    local work_dir="$1"
    local display_dir="$2"
    local record_key="$3"
    local input_file="$4"
    local minvol_file
    local counts
    local mobile_species
    local prepared_input="$input_file"
    local input_stem
    local normalized_file
    local contract_file

    log "orthogonalizing ${display_dir}/${input_file}"
    pushd "$work_dir" >/dev/null || {
        record_atomnum "$record_key" None None
        return 1
    }

    if [[ "$input_file" == *.cif ]]; then
        if [[ "$input_file" != *.normalized.cif ]]; then
            normalized_file="${input_file%.cif}.normalized.cif"
            contract_file="${input_file%.cif}.structure_contract.json"
            if ! "${PYTHON_BIN:-/path/to/linamd/.venv/bin/python}" \
                "$CIF_NORMALIZER_SCRIPT" "$input_file" "$normalized_file" --report "$contract_file"; then
                popd >/dev/null
                record_atomnum "$record_key" None None
                return 1
            fi
            prepared_input="$normalized_file"
        fi
    fi

    if ! orthogonal_supercell.py --use_numba --numba_threads 16 --numba_chunk_size 200000 --max_atoms 5000 --max_lattice 50 --max_size 5 --timeout "$ORTHOGONAL_SEARCH_TIMEOUT_SEC" -t "$ORTHOGONAL_ANGLE_TOL_DEG" --stop_first "$prepared_input"; then
        popd >/dev/null
        record_atomnum "$record_key" None None
        return 1
    fi

    input_stem="${prepared_input%.*}"
    minvol_file="$(find_minvol "$input_stem")"
    if [[ -z "$minvol_file" ]]; then
        popd >/dev/null
        record_atomnum "$record_key" None None
        return 1
    fi

    if ! struc2xyz.py "$minvol_file" "$MIN_CELL_LEN" || [[ ! -f model.xyz ]]; then
        popd >/dev/null
        record_atomnum "$record_key" None None
        return 1
    fi
    sha256sum "$prepared_input" | awk '{print $1}' > model.xyz.source.sha256 || {
        popd >/dev/null
        record_atomnum "$record_key" None None
        return 1
    }

    case "$record_key" in
        */Li/*) mobile_species="Li" ;;
        */Na/*) mobile_species="Na" ;;
        *)
            popd >/dev/null
            record_atomnum "$record_key" None None
            return 1
            ;;
    esac
    if ! python "$SET_MOBILE_GROUP_SCRIPT" model.xyz "$mobile_species"; then
        popd >/dev/null
        record_atomnum "$record_key" None None
        return 1
    fi

    counts="$(count_model_xyz)" || {
        popd >/dev/null
        record_atomnum "$record_key" None None
        return 1
    }

    popd >/dev/null
    record_atomnum "$record_key" $counts
}

process_disorder() {
    local rel_dir="$1"
    local object_dir="${ROOT_DIR}/${rel_dir}"
    local python_bin="${PYTHON_BIN:-/path/to/linamd/.venv/bin/python}"
    local repeat counts

    record_atomnum "$rel_dir" None None
    "$python_bin" "${SCRIPT_TEMPLATE_DIR}/prepare_disorder.py" prepare "$object_dir" || return 1
    link_batch_sbatch "$object_dir"
    link_file "$DP_SETTINGS_FILE" "${object_dir}/dp_settings.txt"
    link_file "$POTENTIAL_FILE" "${object_dir}/potential.pt2"
    if [[ ! -f "${object_dir}/model.xyz" ]]; then
        if "$python_bin" -c 'import json,sys; sys.exit("ordering_receipt" not in json.load(open(sys.argv[1])))' "${object_dir}/disorder_selection.json"; then
            "$python_bin" "${SCRIPT_TEMPLATE_DIR}/prepare_disorder.py" build_planned_model "$object_dir" || return 1
            "$python_bin" "$SET_MOBILE_GROUP_SCRIPT" "${object_dir}/model.xyz" "$(basename "$(dirname "$rel_dir")")" || return 1
        else
            make_model_xyz "$object_dir" "$rel_dir" "$rel_dir" resolved.normalized.cif || return 1
        fi
    fi
    record_atomnum "$rel_dir" None None
    "$python_bin" "${SCRIPT_TEMPLATE_DIR}/postprocess_md/density_reference.py" \
        --run-dir "$object_dir" || return 1
    for repeat in "${REPEATS[@]}"; do
        mkdir -p "${object_dir}/${repeat}"
    done
    counts="$(cd "$object_dir" && count_model_xyz)" || return 1
    write_adaptive_policy "$object_dir" || return 1
    write_runtime_manifest "$object_dir" "${counts%% *}" "${counts##* }" || return 1
    "$python_bin" "${SCRIPT_TEMPLATE_DIR}/prepare_disorder.py" finalize "$object_dir" || return 1
    "$python_bin" "${SCRIPT_TEMPLATE_DIR}/temperature_exploration.py" init "$object_dir" || return 1
    record_atomnum "$rel_dir" $counts
}

process_order() {
    local cif_rel="$1"
    local parent_rel
    local cif_name
    local id
    local object_dir
    local target_cif
    local normalized_cif
    local contract_file
    local repeat
    local prepared_fresh=0

    parent_rel="$(dirname "$cif_rel")"
    cif_name="$(basename "$cif_rel")"
    id="${cif_name%.cif}"
    object_dir="${ROOT_DIR}/${parent_rel}/${id}"
    target_cif="${object_dir}/${cif_name}"
    normalized_cif="${cif_name%.cif}.normalized.cif"
    contract_file="${cif_name%.cif}.structure_contract.json"

    mkdir -p "$object_dir"
    if [[ -f "${ROOT_DIR}/${cif_rel}" && ! -f "$target_cif" ]]; then
        mv "${ROOT_DIR}/${cif_rel}" "$target_cif" || return
    elif [[ ! -f "$target_cif" ]]; then
        warn "missing order cif: $cif_rel"
        record_atomnum "${parent_rel}/${id}" None None
        return
    fi

    log "processing order: ${parent_rel}/${id}"
    link_batch_sbatch "$object_dir"
    link_file "$DP_SETTINGS_FILE" "${object_dir}/dp_settings.txt"
    link_file "$POTENTIAL_FILE" "${object_dir}/potential.pt2"

    if ! "${PYTHON_BIN:-/path/to/linamd/.venv/bin/python}" \
        "$CIF_NORMALIZER_SCRIPT" "$target_cif" "${object_dir}/${normalized_cif}" \
        --report "${object_dir}/${contract_file}"; then
        record_atomnum "${parent_rel}/${id}" None None
        return
    fi

    if [[ -f "${object_dir}/model.xyz" ]] && ! model_matches_input "$object_dir" "$normalized_cif"; then
        warn "existing model.xyz has no matching normalized-CIF provenance: ${parent_rel}/${id}"
        record_atomnum "${parent_rel}/${id}" None None
        return
    fi

    if order_ready "$object_dir"; then
        log "skip finished order: ${parent_rel}/${id}"
    else
        prepared_fresh=1
        if [[ ! -f "${object_dir}/model.xyz" ]]; then
            make_model_xyz "$object_dir" "${parent_rel}/${id}" "${parent_rel}/${id}" "$normalized_cif" || return
        fi
        for repeat in "${REPEATS[@]}"; do
            mkdir -p "${object_dir}/${repeat}"
        done
    fi

    if ! "${PYTHON_BIN:-/path/to/linamd/.venv/bin/python}" \
        "${SCRIPT_TEMPLATE_DIR}/postprocess_md/density_reference.py" --run-dir "$object_dir"; then
        warn "prepared model failed source-cell mapping validation: ${parent_rel}/${id}"
        record_atomnum "${parent_rel}/${id}" None None
        return
    fi

    # Recount and rewrite the manifest on every preparation pass. Older
    # batches could retain valid atomnum.dat counts while missing the
    # manifest required by the runtime job, so valid counts alone are not a
    # sufficient completion check.
    counts="$(cd "$object_dir" && count_model_xyz)" || {
        record_atomnum "${parent_rel}/${id}" None None
        return
    }
    record_atomnum "${parent_rel}/${id}" $counts
    write_runtime_manifest "$object_dir" "${counts%% *}" "${counts##* }"
    if (( prepared_fresh )); then
        write_adaptive_policy "$object_dir" || return
    fi
    "${PYTHON_BIN:-/path/to/linamd/.venv/bin/python}" \
        "${SCRIPT_TEMPLATE_DIR}/temperature_exploration.py" init "$object_dir" || return
}

preflight() {
    [[ "$PREPARE_KIND" == order || "$PREPARE_KIND" == disorder ]] || die "PREPARE_KIND must be order or disorder"
    [[ -f "$CSV_FILE" ]] || die "CSV file not found: $CSV_FILE"
    [[ -f "$BATCH_SBATCH_TEMPLATE" ]] || die "batch sbatch template not found: $BATCH_SBATCH_TEMPLATE"
    [[ -f "$CLASSIFIER_SCRIPT" || -n "$(command -v classify_700k_screen.py 2>/dev/null)" ]] || die "classify_700k_screen.py not found"
    [[ -f "$ADAPTIVE_REPEAT_SCRIPT" ]] || die "adaptive_repeat.py not found"
    [[ -f "$SET_MOBILE_GROUP_SCRIPT" ]] || die "set_mobile_group.py not found"
    [[ -f "$CIF_NORMALIZER_SCRIPT" ]] || die "normalize_cif.py not found"
    [[ -f "${SCRIPT_TEMPLATE_DIR}/check_md_smoke.py" ]] || die "check_md_smoke.py not found"
    [[ -s "$POTENTIAL_FILE" ]] || die "DPA4C compressed model not found: $POTENTIAL_FILE"
    [[ -x "$GPUMD_BIN" ]] || die "GPUMD binary not found or not executable: $GPUMD_BIN"
    [[ -s "$DP_SETTINGS_FILE" ]] || die "DPA4C type map not found: $DP_SETTINGS_FILE"
    [[ -s "$SOURCE_CHECKPOINT_FILE" ]] || die "DPA4C source checkpoint not found: $SOURCE_CHECKPOINT_FILE"
    [[ "$(sha256sum "$POTENTIAL_FILE" | awk '{print $1}')" == "$POTENTIAL_SHA256" ]] || die "DPA4C compressed model SHA-256 mismatch"
    [[ "$(sha256sum "$GPUMD_BIN" | awk '{print $1}')" == "$GPUMD_SHA256" ]] || die "GPUMD binary SHA-256 mismatch for $GPUMD_BIN"
    [[ "$(sha256sum "$SOURCE_CHECKPOINT_FILE" | awk '{print $1}')" == "$SOURCE_CHECKPOINT_SHA256" ]] || die "DPA4C source checkpoint SHA-256 mismatch"
    command -v orthogonal_supercell.py >/dev/null 2>&1 || die "orthogonal_supercell.py not found in PATH"
    command -v struc2xyz.py >/dev/null 2>&1 || die "struc2xyz.py not found in PATH"
    command -v python >/dev/null 2>&1 || die "python not found in PATH"
}

main() {
    local line
    local failed=0

    preflight
    touch "$ATOMNUM_FILE"
    compact_atomnum

    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line//$'\r'/}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" ]] && continue

        case "$line" in
            disorder/*)
                [[ "$PREPARE_KIND" == disorder ]] || continue
                process_disorder "$line" || { warn "disorder preparation failed: $line"; failed=1; }
                ;;
            order/*.cif) [[ "$PREPARE_KIND" == order ]] && process_order "$line" ;;
            *) warn "skip unrecognized line: $line" ;;
        esac
    done < "$CSV_FILE"

    log "atom counts written to $ATOMNUM_FILE"
    return "$failed"
}

main "$@"

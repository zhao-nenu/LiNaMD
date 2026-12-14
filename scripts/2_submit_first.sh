#!/usr/bin/env bash
set -euo pipefail

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

safe_relpath() {
    case "$1" in
        ""|/*|..|../*|*/../*|*/..) return 1 ;;
    esac
}

ROOT_DIR="$(pwd -P)"
SCRIPT_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
    SCRIPT_PATH="$(readlink -f "$SCRIPT_PATH" 2>/dev/null || printf '%s' "$SCRIPT_PATH")"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd -P)"
SBATCH_TEMPLATE="${FIRST_PASS_SBATCH_TEMPLATE:-${SCRIPT_DIR}/batch_gpumd.sbatch}"
ARRAY_TEMPLATE="${FIRST_PASS_ARRAY_TEMPLATE:-${SCRIPT_DIR}/first_pass_array.sbatch}"
STATUS_FILE="${ROOT_DIR}/atomnum_screen_status.tsv"
SUBMITTED_FILE="${ROOT_DIR}/first_pass_submitted.tsv"
TARGETS_FILE="${FIRST_PASS_TARGETS_FILE:-}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-500}"
ACCOUNT_SUBMIT_LIMIT="${ACCOUNT_SUBMIT_LIMIT:-2000}"
SLURM_USER="${USER:-$(id -un)}"

[[ -s "${ROOT_DIR}/atomnum.dat" ]] || die "missing or empty atomnum.dat: ${ROOT_DIR}/atomnum.dat"
[[ -f "$SBATCH_TEMPLATE" ]] || die "batch template not found: $SBATCH_TEMPLATE"
[[ -f "$ARRAY_TEMPLATE" ]] || die "array template not found: $ARRAY_TEMPLATE"
[[ "$ARRAY_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || die "ARRAY_CONCURRENCY must be a positive integer"
[[ "$ACCOUNT_SUBMIT_LIMIT" =~ ^[1-9][0-9]*$ ]] || die "ACCOUNT_SUBMIT_LIMIT must be a positive integer"
(( ARRAY_CONCURRENCY <= 500 )) || die "ARRAY_CONCURRENCY must not exceed 500"
(( ACCOUNT_SUBMIT_LIMIT <= 2000 )) || die "ACCOUNT_SUBMIT_LIMIT must not exceed the confirmed default-account limit of 2000"
SBATCH_TEMPLATE="$(readlink -f "$SBATCH_TEMPLATE")"
ARRAY_TEMPLATE="$(readlink -f "$ARRAY_TEMPLATE")"

declare -A done=()
declare -A queued=()
declare -A active_job=()
declare -A requested=()
declare -A selected=()
target_filter_enabled=0

if [[ -n "$TARGETS_FILE" ]]; then
    [[ -f "$TARGETS_FILE" ]] || die "FIRST_PASS_TARGETS_FILE not found: ${TARGETS_FILE}"
    target_filter_enabled=1
    while read -r requested_id _; do
        [[ -z "${requested_id}" || "${requested_id}" == \#* ]] && continue
        safe_relpath "$requested_id" || die "unsafe material path in FIRST_PASS_TARGETS_FILE: $requested_id"
        requested["$requested_id"]=1
    done < "$TARGETS_FILE"
    (( ${#requested[@]} > 0 )) || die "FIRST_PASS_TARGETS_FILE contains no material IDs: ${TARGETS_FILE}"
fi

if [[ -f "$STATUS_FILE" ]]; then
    while IFS=$'\t' read -r done_id _; do
        [[ -z "${done_id}" || "${done_id}" == "ICSD-ID" ]] && continue
        done["$done_id"]=1
    done < "$STATUS_FILE"
fi

command -v sbatch >/dev/null 2>&1 || die "sbatch not found in PATH"
command -v squeue >/dev/null 2>&1 || die "squeue not found in PATH"

queue_snapshot="$(squeue -r -u "$SLURM_USER" -h -o '%i|%Z')" || die "squeue query failed"
current_submitted=0
while IFS='|' read -r job_id workdir; do
    [[ -z "${job_id}" ]] && continue
    current_submitted=$((current_submitted + 1))
    active_job["$job_id"]=1
    case "$workdir" in
        "$ROOT_DIR"/*) queued["${workdir#"$ROOT_DIR"/}"]=1 ;;
    esac
done <<< "$queue_snapshot"

for submission_log in "$SUBMITTED_FILE" "${ROOT_DIR}/first_pass_submitted.tsv"; do
    if [[ -f "$submission_log" ]]; then
        while IFS=$'\t' read -r relpath job_id _; do
            [[ -z "${relpath}" || -z "${job_id}" ]] && continue
            if [[ -n "${active_job[$job_id]:-}" ]]; then
                queued["$relpath"]=1
            fi
        done < "$submission_log"
    fi
done

available_slots=$((ACCOUNT_SUBMIT_LIMIT - current_submitted))
if (( available_slots <= 0 )); then
    printf 'No submission slots available: active/pending=%s, account limit=%s\n' \
        "$current_submitted" "$ACCOUNT_SUBMIT_LIMIT" >&2
    exit 0
fi

eligible=()
while read -r relpath atom_num ion_num _; do
    [[ -z "${relpath}" || "${relpath}" == \#* ]] && continue
    safe_relpath "$relpath" || die "unsafe material path in atomnum.dat: $relpath"

    if (( target_filter_enabled )) && [[ -z "${requested[$relpath]:-}" ]]; then
        continue
    fi
    if [[ ! "$atom_num" =~ ^[1-9][0-9]*$ || ! "$ion_num" =~ ^[1-9][0-9]*$ ]]; then
        printf 'Skip: preprocess failed: %s\n' "$relpath" >&2
        continue
    fi
    if [[ -n "${done[$relpath]:-}" ]]; then
        printf 'Skip: already has completion status: %s\n' "$relpath" >&2
        continue
    fi
    if [[ -n "${queued[$relpath]:-}" ]]; then
        printf 'Skip: first-pass job is currently queued/running: %s\n' "$relpath" >&2
        continue
    fi
    if [[ -n "${selected[$relpath]:-}" ]]; then
        printf 'Skip: duplicate atomnum.dat material: %s\n' "$relpath" >&2
        continue
    fi
    if [[ ! -d "${ROOT_DIR}/${relpath}" ]]; then
        printf 'Skip: directory not found: %s\n' "$relpath" >&2
        continue
    fi
    material_dir="$(readlink -f "${ROOT_DIR}/${relpath}")"
    case "$material_dir" in
        "$ROOT_DIR"/*) ;;
        *) die "material directory resolves outside the batch root: $relpath" ;;
    esac
    if [[ ! -s "${material_dir}/runtime_manifest.json" ]]; then
        printf 'Skip: runtime manifest missing; rerun preprocessing: %s\n' "$relpath" >&2
        continue
    fi
    if [[ "$relpath" == disorder/* ]]; then
        if ! "${PYTHON_BIN:-/path/to/linamd/.venv/bin/python}" "${SCRIPT_DIR}/prepare_disorder.py" verify "$material_dir"; then
            printf 'Skip: invalid disorder preparation: %s\n' "$relpath" >&2
            continue
        fi
    fi
    eligible+=("$relpath")
    selected["$relpath"]=1
done < "${ROOT_DIR}/atomnum.dat"

if (( ${#eligible[@]} == 0 )); then
    printf 'No eligible first-pass materials to submit.\n'
    exit 0
fi

deferred_count=0
if (( ${#eligible[@]} > available_slots )); then
    deferred_count=$((${#eligible[@]} - available_slots))
    eligible=("${eligible[@]:0:available_slots}")
fi

array_dir="${ROOT_DIR}/first_pass_arrays/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$array_dir"
tasks_file="${array_dir}/tasks.tsv"
batch_snapshot="${array_dir}/batch_gpumd.sbatch"
array_snapshot="${array_dir}/first_pass_array.sbatch"
cp -p "$SBATCH_TEMPLATE" "$batch_snapshot"
cp -p "$ARRAY_TEMPLATE" "$array_snapshot"

: > "$tasks_file"
for index in "${!eligible[@]}"; do
    relpath="${eligible[$index]}"
    printf '%s\t%s\n' "$index" "$relpath" >> "$tasks_file"
    ln -sfn "$batch_snapshot" "${ROOT_DIR}/${relpath}/batch_gpumd.sbatch"
done

task_count="${#eligible[@]}"
array_spec="0-$((task_count - 1))%${ARRAY_CONCURRENCY}"
printf 'Submitting %s first-pass materials as array %s\n' "$task_count" "$array_spec"
submit_output="$(
    cd "$ROOT_DIR"
    sbatch --parsable --array="$array_spec" --output="${array_dir}/launcher-%A_%a.out" \
        "$array_snapshot" \
        "$tasks_file" "$ROOT_DIR" "$batch_snapshot" "$SCRIPT_DIR"
)"
printf '%s\n' "$submit_output"
array_job_id="${submit_output%%;*}"
[[ "$array_job_id" =~ ^[0-9]+$ ]] || die "could not parse array job ID from sbatch output: $submit_output"

{
    flock -x 203
    for index in "${!eligible[@]}"; do
        printf '%s\t%s_%s\n' "${eligible[$index]}" "$array_job_id" "$index" >> "$SUBMITTED_FILE"
    done
} 203>"${SUBMITTED_FILE}.lock"

{
    printf 'array_job_id\t%s\n' "$array_job_id"
    printf 'array_spec\t%s\n' "$array_spec"
    printf 'task_count\t%s\n' "$task_count"
    printf 'batch_sha256\t%s\n' "$(sha256sum "$batch_snapshot" | awk '{print $1}')"
    printf 'array_runner_sha256\t%s\n' "$(sha256sum "$array_snapshot" | awk '{print $1}')"
} > "${array_dir}/submission.tsv"

printf 'Array artifacts: %s\n' "$array_dir"
if (( deferred_count > 0 )); then
    printf 'Deferred %s eligible materials to keep active/pending jobs within account limit %s.\n' \
        "$deferred_count" "$ACCOUNT_SUBMIT_LIMIT" >&2
fi

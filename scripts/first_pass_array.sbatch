#!/bin/bash
#SBATCH --job-name=General
#SBATCH --partition=16V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=flood-1o2gpu

set -euo pipefail

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

(( $# == 4 )) || die "expected: TASKS_FILE BATCH_ROOT BATCH_SNAPSHOT HELPER_SCRIPT_DIR"
tasks_file="$1"
batch_root="$(readlink -f "$2")"
batch_snapshot="$(readlink -f "$3")"
helper_script_dir="$(readlink -f "$4")"
task_id="${SLURM_ARRAY_TASK_ID:-}"

[[ "$task_id" =~ ^[0-9]+$ ]] || die "SLURM_ARRAY_TASK_ID is missing or invalid"
[[ -f "$tasks_file" ]] || die "task list not found: $tasks_file"
[[ -f "$batch_snapshot" ]] || die "batch snapshot not found: $batch_snapshot"
[[ -d "$helper_script_dir" ]] || die "helper script directory not found: $helper_script_dir"

IFS=$'\t' read -r listed_id relpath extra < <(sed -n "$((task_id + 1))p" "$tasks_file")
[[ "$listed_id" == "$task_id" && -n "${relpath:-}" && -z "${extra:-}" ]] || \
    die "task list has no valid row for array index $task_id"
case "$relpath" in
    /*|..|../*|*/../*|*/..) die "unsafe material path in task list: $relpath" ;;
esac

material_dir="$(readlink -f "${batch_root}/${relpath}")"
case "$material_dir" in
    "$batch_root"/*) ;;
    *) die "material directory resolves outside the batch root: $relpath" ;;
esac
[[ -d "$material_dir" ]] || die "material directory not found: $material_dir"

cd "$material_dir"
exec >"slurm-${SLURM_JOB_ID:-${SLURM_ARRAY_JOB_ID:-array}_${task_id}}.out" 2>&1
export HELPER_SCRIPT_DIR="$helper_script_dir"
printf '[INFO] array task %s running %s from %s\n' "$task_id" "$relpath" "$batch_snapshot"
exec bash "$batch_snapshot"

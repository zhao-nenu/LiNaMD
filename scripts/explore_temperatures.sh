# Sourced by batch_gpumd.sbatch after runtime validation and material smoke.

if ! declare -F adaptive_cases_for_temp >/dev/null 2>&1; then
    adaptive_cases_for_temp() {
        local temp="$1"
        local helper="${ADAPTIVE_REPEAT_SCRIPT:-}"
        if [[ -z "$helper" ]]; then
            helper="$(find_helper_script adaptive_repeat.py)" || return 1
        fi
        "$PYTHON_BIN" "$helper" plan "$MATERIAL_DIR" "$temp"
    }
fi

if ! declare -F aggregate_haven_for_temp >/dev/null 2>&1; then
    aggregate_haven_for_temp() {
        local temp="$1"
        shift
        local helper
        [[ "${RUN_HAVEN_POSTPROCESS:-yes}" == "yes" ]] || return 0
        helper="$(find_helper_script postprocess_md/haven_ratio.py)" || return 1
        "${POSTPROCESS_PYTHON_BIN:-$PYTHON_BIN}" "$helper" group "$MATERIAL_DIR" \
            --temperature "$temp" --cases "$@"
    }
fi

exploration_case() {
    local case_id="$1" temp="$2" run_dir equil gate
    run_dir="${MATERIAL_DIR}/${case_id}/${temp}"
    equil="${run_dir}/equilibration"
    "$PYTHON_BIN" "$explorer" prepare "$MATERIAL_DIR" --case "$case_id" --temperature "$temp" --stage equilibration || return 1
    check_md_complete "$equil" --allow-empty || return 1
    if [[ ! -s "${equil}/gpumd.log" ]]; then
        (cd "$equil" && run_timed "equilibration case=${case_id} temp=${temp}" run_gpumd) || return 1
    fi
    gate="$("$PYTHON_BIN" "$explorer" host "$equil")" || return 1
    [[ "$gate" == "melted" ]] && return 0
    [[ "$gate" == "not_melted" ]] || return 2
    "$PYTHON_BIN" "$explorer" prepare "$MATERIAL_DIR" --case "$case_id" --temperature "$temp" --stage production || return 1
    check_md_complete "$run_dir" --allow-empty || return 1
    if [[ ! -s "${run_dir}/gpumd.log" ]]; then
        (cd "$run_dir" && run_timed "production case=${case_id} temp=${temp}" run_gpumd) || return 1
    fi
    gate="$("$PYTHON_BIN" "$explorer" host "$run_dir")" || return 1
    (cd "$run_dir" && record_conductivity "$case_id" "$temp") || return 1
    ensure_completed_run_outputs "$run_dir" "$case_id" "$temp" || return 1
    [[ "$gate" != "unresolved" ]] || return 2
}

run_temperature_exploration() {
    local explorer temp verdict case_id result scheduled_cases cases_out finish_state col
    explorer="$(find_helper_script temperature_exploration.py)" || return 1
    export POTENTIAL_FILE DP_SETTINGS_FILE
    while true; do
        temp="$("$PYTHON_BIN" "$explorer" next "$MATERIAL_DIR")" || return 1
        [[ "$temp" == done ]] && break
        cases_out="$(adaptive_cases_for_temp "$temp")" || return 1
        read -r -a scheduled_cases <<< "$cases_out"
        (( ${#scheduled_cases[@]} > 0 )) || return 1
        exploration_case 0 "$temp"
        result=$?
        if [[ "$result" != 0 ]]; then
            update_material_screen_status analysis_failed "temperature_${temp}_case0_stage_failed_or_unresolved"
            return "$result"
        fi
        verdict="$("$PYTHON_BIN" "$explorer" probe "$MATERIAL_DIR" --temperature "$temp" --case 0)" || return 1
        if [[ "$verdict" == melted || "$verdict" == non_diffusive ]]; then
            "$PYTHON_BIN" "$explorer" record "$MATERIAL_DIR" --temperature "$temp" --cases 0 || return 1
            aggregate_haven_for_temp "$temp" 0 || return 1
            continue
        fi
        if [[ "$verdict" == unresolved ]]; then
            update_material_screen_status analysis_failed "temperature_${temp}_transport_unresolved"
            return 1
        fi
        for case_id in "${scheduled_cases[@]}"; do
            [[ "$case_id" == 0 ]] && continue
            exploration_case "$case_id" "$temp" || {
                update_material_screen_status analysis_failed "temperature_${temp}_case${case_id}_stage_failed_or_unresolved"
                return 1
            }
        done
        verdict="$("$PYTHON_BIN" "$explorer" record "$MATERIAL_DIR" --temperature "$temp" --cases "${scheduled_cases[@]}")" || return 1
        if [[ "$verdict" == melted || "$verdict" == unresolved ]]; then
            for case_id in "${scheduled_cases[@]}"; do
                if col="$(column_for "$case_id" "$temp")"; then
                    update_atomnum "$col" None || return 1
                fi
            done
        fi
        [[ "$verdict" != unresolved ]] || {
            update_material_screen_status analysis_failed "temperature_${temp}_repeats_unresolved"
            return 1
        }
        aggregate_haven_for_temp "$temp" "${scheduled_cases[@]}" || return 1
    done
    finish_state="$("$PYTHON_BIN" "$explorer" finish "$MATERIAL_DIR")" || return 1
    # Fit each repeat independently; intentional skips do not invalidate its other points.
    # production_transport applies both stage gates and temperature receipts.
    unset EA_MAX_TEMP
    for case_id in 0 1 2; do
        (cd "${MATERIAL_DIR}/${case_id}" && record_ea "$case_id") || return 1
    done
    if [[ "$finish_state" == complete && -z "$(arrhenius_invalid_cases "$MATERIAL_DIR" 0)" ]]; then
        update_material_screen_status normal_diffusion exploration_complete
    else
        update_material_screen_status unconverged_or_mixed "$finish_state"
    fi
}

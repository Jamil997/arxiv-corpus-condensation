#!/usr/bin/env bash
# Run inside a six-hour, single-A100 Jebel allocation from an immutable release.
set -Eeuo pipefail
umask 077
stage=${1:?expected pilot or main}
attempt=${2:-1}
case "$stage" in pilot) cap=4 ;; main) cap=11 ;; *) exit 2 ;; esac
[[ "$attempt" =~ ^[1-9][0-9]*$ ]] && (( attempt <= cap )) || { echo "Invalid allocation ordinal $attempt"; exit 2; }
job=${SLURM_JOB_ID:?}
work=${ARXIV_WORK:?}
data=${ARXIV_DATA:?}
py=${ARXIV_PYTHON:?}
release=${ARXIV_RELEASE:?}
launcher=${ARXIV_LAUNCHER:?}
chain="$work/chain"
mkdir -p "$chain" "$work/logs"
exec > >(tee -a "$work/logs/$stage-chain-$job.log") 2>&1
exec 8>"$chain/runner.lock"
flock -n 8 || { echo 'A different experiment job holds the shared run lock'; exit 1; }
cd "$release"
record() {
    printf '%s\t%s\t%s\t%s/%s\t%s\n' "$(date -u +%FT%TZ)" "$job" "$stage" "$attempt" "$cap" "$*" | tee -a "$chain/events.tsv"
}
trap 'rc=$?; if ((rc != 0)); then record "stopped rc=$rc line=$LINENO; completed cache and fits remain reusable"; fi' EXIT
submit_successor() {
    local next_stage=$1 next_attempt=$2 next_id existing status receipt
    receipt="$chain/from-$job-to-$next_stage-$next_attempt"
    if [[ -s "$receipt" ]]; then
        record "successor already submitted $(cat "$receipt")"
        return
    fi
    # Check the previous scheduler receipt too if a human resubmitted a launcher.
    if [[ -s "$chain/latest-$next_stage" ]]; then
        read -r existing < "$chain/latest-$next_stage"
        if [[ "$existing" != "$job" ]]; then
            # squeue can return an invalid-ID error for an already purged job. List
            # this user's jobs to distinguish that case from a scheduler outage.
            status=$(squeue -h -u "$(id -un)" -o '%i %T')
            if awk -v id="$existing" '$1==id && ($2=="PENDING" || $2=="RUNNING" || $2=="CONFIGURING"){found=1} END{exit !found}' <<<"$status"; then
                record "existing $next_stage successor $existing"
                return
            fi
        fi
    fi
    local options=(--parsable --partition="${SLURM_JOB_PARTITION:-a100}" --gres=gpu:1 --nodes=1 --ntasks=1
                   --cpus-per-task=4 --mem=32G --time=06:00:00 --dependency="afterok:$job"
                   --job-name="ml8504-$next_stage" --output="$work/logs/$next_stage-%j.out"
                   --error="$work/logs/$next_stage-%j.err")
    local controls field value option
    controls=$(scontrol show job -o "$job")
    # Jebel uses the Slurm comment to associate a job with the portal project.
    for field in Account QOS Comment; do
        value=$(awk -v field="$field" '{ for (i=1;i<=NF;i++) if (index($i, field "=")==1) {print substr($i,length(field)+2); exit} }' <<<"$controls")
        if [[ -n "$value" && "$value" != "(null)" && "$value" != "N/A" ]]; then
            case "$field" in Account) option=account ;; QOS) option=qos ;; Comment) option=comment ;; esac
            options+=("--$option=$value")
        fi
    done
    next_id=$(sbatch "${options[@]}" "$launcher" "$next_stage" "$next_attempt")
    next_id=${next_id%%;*}
    [[ "$next_id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch result: $next_id"; return 1; }
    printf '%s\n' "$next_id" > "$receipt.tmp" && mv "$receipt.tmp" "$receipt"
    printf '%s\n' "$next_id" > "$chain/latest-$next_stage.tmp" && mv "$chain/latest-$next_stage.tmp" "$chain/latest-$next_stage"
    record "submitted $next_stage allocation $next_attempt as job $next_id afterok:$job"
}
# Query the actual allocation's remaining time, including time spent in release setup.
# A planned TERM of the process group preserves all completed atomic paper/fit receipts.
if [[ "${SLURM_JOB_END_TIME:-}" =~ ^[1-9][0-9]*$ ]] && (( SLURM_JOB_END_TIME > $(date +%s) )); then
    remaining=$(( SLURM_JOB_END_TIME - $(date +%s) ))
else
    left=$(squeue -h -j "$job" -o %L)
    remaining=$("$py" -c 'import sys; v=sys.argv[1].strip(); d, _, t=v.rpartition("-"); fields=list(map(int,t.split(":"))); assert len(fields) in (2,3); print(86400*int(d or 0)+sum(x*60**i for i,x in enumerate(reversed(fields))))' "$left")
fi
slice=$((remaining - 480))
(( slice > 0 )) || { echo "Allocation has less than eight minutes remaining"; exit 1; }
record "starting; remaining_wall_seconds=$remaining release=$release"
if [[ "$stage" == main ]]; then
    "$py" pilot_gate.py --work "$work" --data "$data" --check-frozen
fi
rc=0
timeout --signal=TERM --kill-after=30s "${slice}s" "$py" -u stages.py "$stage" --work "$work" --data "$data" || rc=$?
if (( rc == 124 )); then
    record "planned timeout; paper_cache_entries=$(find "$work/cache/papers" -type f -name '*.json' 2>/dev/null | wc -l)"
    if (( attempt >= cap )); then
        record 'allocation budget exhausted; inspect timings before continuing'
        exit 75
    fi
    submit_successor "$stage" "$((attempt+1))"
    exit 0
fi
(( rc == 0 )) || { record "workload returned $rc; inspect this allocation log"; exit "$rc"; }
if [[ "$stage" == pilot ]]; then
    gate=0
    "$py" pilot_gate.py --work "$work" --data "$data" || gate=$?
    (( gate == 0 )) || { record "pilot review required; read pilot/validation_report.md or this job log"; exit "$gate"; }
    "$py" delivery/bundle.py --work "$work" --data "$data" --stage pilot
    submit_successor main 1
else
    "$py" delivery/bundle.py --work "$work" --data "$data" --stage main
fi
record "completed"

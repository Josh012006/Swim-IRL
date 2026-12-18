#!/bin/bash
# .github/ci/train_phase0b.sh
# Phase 0b -- combined GCL + AIRL training pipeline, one script instead
# of two separate ones. Originally split into train_phase0b_gcl.sh and
# train_phase0b_airl.sh, each with its own workflow/service -- merged
# after confirming empirically that two independent workflows, each
# doing a full checkout on the SAME shared self-hosted-runner working
# directory, corrupted a training run still active from the other
# workflow (silent, untraced process death mid-training). One workflow,
# one job, one service removes the race by construction: there is no
# longer a second checkout that can happen while training is running.
#
# 2x2 grid (easy/medium agent x easy/easy_medium seed_mode) -- "hard"
# was dropped from both axes, see README Limitations.
#
# Structure mirrors NanoGoal-RL's own single .github/ci/train.sh:
# - Unique RUN_ID per invocation
# - Optional SendGrid email notifications at key milestones
# - CPU watcher (alerts if training silently crashes)
# - 4h log reporter
# - Per-cell sequential training (all GCL cells, then all AIRL cells),
#   evaluation, plot generation
# - Auto-commit of results back to the branch
# - GitHub issue created at completion

FLAG_FILE="${FLAG_FILE}"
SHA="${SHA}"
BRANCH="${BRANCH}"
WORK_DIR="${WORK_DIR}"
VENV="$WORK_DIR/.venv/bin"
NANOGOAL_PATH="$WORK_DIR/external/NanoGoal-RL"
N_ENVS="${N_ENVS:-2}"

cd "$WORK_DIR"

RUN_ID="$(date -u '+%Y%m%d_%H%M%S')_${SHA:0:7}"
export RUN_ID
log_prefix="[phase0b:$RUN_ID]"

if [ -f ~/.sendgrid_config ]; then
  set -a
  source ~/.sendgrid_config
  set +a
fi
NOTIFY_EMAIL="josuesmjr.mongan@gmail.com"
FROM_EMAIL="josuesmjr.mongan@gmail.com"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] $log_prefix $*"; }

send_email() {
  local subject="$1"
  local body="$2"
  if [ -z "$SENDGRID_API_KEY" ]; then
    log "SENDGRID_API_KEY not set — skipping email."
    return
  fi
  local escaped_body
  escaped_body=$(echo "$body" | sed 's/"/\\"/g' | sed ':a;N;$!ba;s/\n/\\n/g')
  curl -s -o /dev/null -X POST https://api.sendgrid.com/v3/mail/send \
    -H "Authorization: Bearer $SENDGRID_API_KEY" \
    -H "Content-Type: application/json" \
    -d "{\"personalizations\":[{\"to\":[{\"email\":\"$NOTIFY_EMAIL\"}]}],\"from\":{\"email\":\"$FROM_EMAIL\"},\"subject\":\"$subject\",\"content\":[{\"type\":\"text/plain\",\"value\":\"$escaped_body\"}]}" || true
}

# ── Read flags ────────────────────────────────────────────────────────────────
TRAIN_GCL_EASY_EASY=false
FRESH_GCL_EASY_EASY=false
TRAIN_GCL_EASY_EASY_MEDIUM=false
FRESH_GCL_EASY_EASY_MEDIUM=false
TRAIN_GCL_MEDIUM_EASY=false
FRESH_GCL_MEDIUM_EASY=false
TRAIN_GCL_MEDIUM_EASY_MEDIUM=false
FRESH_GCL_MEDIUM_EASY_MEDIUM=false
TRAIN_AIRL_EASY_EASY=false
FRESH_AIRL_EASY_EASY=false
TRAIN_AIRL_EASY_EASY_MEDIUM=false
FRESH_AIRL_EASY_EASY_MEDIUM=false
TRAIN_AIRL_MEDIUM_EASY=false
FRESH_AIRL_MEDIUM_EASY=false
TRAIN_AIRL_MEDIUM_EASY_MEDIUM=false
FRESH_AIRL_MEDIUM_EASY_MEDIUM=false
# Stabilized AIRL variant (see experiments/phase0b_airl_training.py's
# STABILIZED_PARAMS): own checkpoints/models/logs, never touches the default
# variant's.
TRAIN_AIRL_EASY_EASY_STABILIZED=false
FRESH_AIRL_EASY_EASY_STABILIZED=false
# Same preset with ent_coef=0 (STABILIZED_NOENT_PARAMS): isolates the other
# three changes. Own checkpoints/models/logs again.
TRAIN_AIRL_EASY_EASY_STABILIZED_NOENT=false
FRESH_AIRL_EASY_EASY_STABILIZED_NOENT=false
# Intervention runs resumed from a copy of a default-run checkpoint (see BRANCH_VARIANTS in
# experiments/phase0b_airl_training.py): own checkpoints/models/logs, never touch the default's.
TRAIN_AIRL_EASY_EASY_BRANCH28_CTRL=false
FRESH_AIRL_EASY_EASY_BRANCH28_CTRL=false
TRAIN_AIRL_EASY_EASY_BRANCH28_ENT1E3=false
FRESH_AIRL_EASY_EASY_BRANCH28_ENT1E3=false
TRAIN_AIRL_EASY_EASY_BRANCH28_STD01=false
FRESH_AIRL_EASY_EASY_BRANCH28_STD01=false
TRAIN_AIRL_EASY_EASY_BRANCH60_STD01=false
FRESH_AIRL_EASY_EASY_BRANCH60_STD01=false
# Frozen-reward test (experiments/frozen_reward_ppo.py): a brand-new PPO trained on a FROZEN
# recovered reward, one run per arm, comma-separated list (e.g. true,branch28_ctrl_40M).
# Arms run in the order given, after every other requested cell; a failed arm does not stop
# the next ones.
FROZEN_REWARD_ARMS=""
FROZEN_REWARD_STEPS=3000000
FROZEN_REWARD_EVAL_EVERY=500000

while IFS='=' read -r key value || [ -n "$key" ]; do
  [ -z "$key" ] && continue
  case "$key" in
    train_gcl_easy_easy)           TRAIN_GCL_EASY_EASY="$value" ;;
    fresh_gcl_easy_easy)           FRESH_GCL_EASY_EASY="$value" ;;
    train_gcl_easy_easy_medium)    TRAIN_GCL_EASY_EASY_MEDIUM="$value" ;;
    fresh_gcl_easy_easy_medium)    FRESH_GCL_EASY_EASY_MEDIUM="$value" ;;
    train_gcl_medium_easy)         TRAIN_GCL_MEDIUM_EASY="$value" ;;
    fresh_gcl_medium_easy)         FRESH_GCL_MEDIUM_EASY="$value" ;;
    train_gcl_medium_easy_medium)  TRAIN_GCL_MEDIUM_EASY_MEDIUM="$value" ;;
    fresh_gcl_medium_easy_medium)  FRESH_GCL_MEDIUM_EASY_MEDIUM="$value" ;;
    train_airl_easy_easy)          TRAIN_AIRL_EASY_EASY="$value" ;;
    fresh_airl_easy_easy)          FRESH_AIRL_EASY_EASY="$value" ;;
    train_airl_easy_easy_medium)   TRAIN_AIRL_EASY_EASY_MEDIUM="$value" ;;
    fresh_airl_easy_easy_medium)   FRESH_AIRL_EASY_EASY_MEDIUM="$value" ;;
    train_airl_medium_easy)        TRAIN_AIRL_MEDIUM_EASY="$value" ;;
    fresh_airl_medium_easy)        FRESH_AIRL_MEDIUM_EASY="$value" ;;
    train_airl_medium_easy_medium) TRAIN_AIRL_MEDIUM_EASY_MEDIUM="$value" ;;
    fresh_airl_medium_easy_medium) FRESH_AIRL_MEDIUM_EASY_MEDIUM="$value" ;;
    train_airl_easy_easy_stabilized) TRAIN_AIRL_EASY_EASY_STABILIZED="$value" ;;
    fresh_airl_easy_easy_stabilized) FRESH_AIRL_EASY_EASY_STABILIZED="$value" ;;
    train_airl_easy_easy_stabilized_noent) TRAIN_AIRL_EASY_EASY_STABILIZED_NOENT="$value" ;;
    fresh_airl_easy_easy_stabilized_noent) FRESH_AIRL_EASY_EASY_STABILIZED_NOENT="$value" ;;
    train_airl_easy_easy_branch28_ctrl) TRAIN_AIRL_EASY_EASY_BRANCH28_CTRL="$value" ;;
    fresh_airl_easy_easy_branch28_ctrl) FRESH_AIRL_EASY_EASY_BRANCH28_CTRL="$value" ;;
    train_airl_easy_easy_branch28_ent1e3) TRAIN_AIRL_EASY_EASY_BRANCH28_ENT1E3="$value" ;;
    fresh_airl_easy_easy_branch28_ent1e3) FRESH_AIRL_EASY_EASY_BRANCH28_ENT1E3="$value" ;;
    train_airl_easy_easy_branch28_std01) TRAIN_AIRL_EASY_EASY_BRANCH28_STD01="$value" ;;
    fresh_airl_easy_easy_branch28_std01) FRESH_AIRL_EASY_EASY_BRANCH28_STD01="$value" ;;
    train_airl_easy_easy_branch60_std01) TRAIN_AIRL_EASY_EASY_BRANCH60_STD01="$value" ;;
    fresh_airl_easy_easy_branch60_std01) FRESH_AIRL_EASY_EASY_BRANCH60_STD01="$value" ;;
    frozen_reward_arms)            FROZEN_REWARD_ARMS="$value" ;;
    frozen_reward_steps)           FROZEN_REWARD_STEPS="$value" ;;
    frozen_reward_eval_every)      FROZEN_REWARD_EVAL_EVERY="$value" ;;
  esac
done < "$FLAG_FILE"

TRAINING_FAILED=false

log "Phase 0b training started. Run ID: $RUN_ID"
log "GCL flags:  easy/easy=$TRAIN_GCL_EASY_EASY  easy/easy_medium=$TRAIN_GCL_EASY_EASY_MEDIUM  medium/easy=$TRAIN_GCL_MEDIUM_EASY  medium/easy_medium=$TRAIN_GCL_MEDIUM_EASY_MEDIUM"
log "AIRL flags: easy/easy=$TRAIN_AIRL_EASY_EASY  easy/easy_medium=$TRAIN_AIRL_EASY_EASY_MEDIUM  medium/easy=$TRAIN_AIRL_MEDIUM_EASY  medium/easy_medium=$TRAIN_AIRL_MEDIUM_EASY_MEDIUM"
log "AIRL stabilized flags: easy/easy=$TRAIN_AIRL_EASY_EASY_STABILIZED  easy/easy noent=$TRAIN_AIRL_EASY_EASY_STABILIZED_NOENT"
log "AIRL branch flags: branch28_ctrl=$TRAIN_AIRL_EASY_EASY_BRANCH28_CTRL  branch28_ent1e3=$TRAIN_AIRL_EASY_EASY_BRANCH28_ENT1E3  branch28_std01=$TRAIN_AIRL_EASY_EASY_BRANCH28_STD01  branch60_std01=$TRAIN_AIRL_EASY_EASY_BRANCH60_STD01"
log "Frozen-reward arms: '$FROZEN_REWARD_ARMS' steps=$FROZEN_REWARD_STEPS eval_every=$FROZEN_REWARD_EVAL_EVERY"
log "n_envs=$N_ENVS"

send_email "🚀 Swim-IRL Phase 0b training started ($SHA)" \
  "Phase 0b training started.\nRun ID: $RUN_ID\nBranch: $BRANCH\nCommit: $SHA\n\nGCL cells:\n- easy/easy=$TRAIN_GCL_EASY_EASY\n- easy/easy_medium=$TRAIN_GCL_EASY_EASY_MEDIUM\n- medium/easy=$TRAIN_GCL_MEDIUM_EASY\n- medium/easy_medium=$TRAIN_GCL_MEDIUM_EASY_MEDIUM\n\nAIRL cells:\n- easy/easy=$TRAIN_AIRL_EASY_EASY\n- easy/easy_medium=$TRAIN_AIRL_EASY_EASY_MEDIUM\n- medium/easy=$TRAIN_AIRL_MEDIUM_EASY\n- medium/easy_medium=$TRAIN_AIRL_MEDIUM_EASY_MEDIUM"

# ── CPU watcher ───────────────────────────────────────────────────────────────
cpu_watcher() {
  local low_count=0
  local threshold=20
  local max_low=10
  log "[CPU watcher] Started."
  while true; do
    sleep 30
    local usage
    usage=$(top -bn1 | grep "Cpu(s)" | awk '{print $2}' | cut -d'%' -f1 | cut -d',' -f1)
    usage=${usage%.*}
    if [ "${usage:-0}" -lt "$threshold" ] 2>/dev/null; then
      low_count=$((low_count + 1))
      log "[CPU watcher] Low CPU: ${usage}% (${low_count}/${max_low})"
      if [ "$low_count" -ge "$max_low" ]; then
        log "[CPU watcher] ⚠️ CPU has been low for 5 minutes."
        send_email "⚠️ Swim-IRL Phase 0b — low CPU detected" \
          "CPU below ${threshold}% for 5 consecutive minutes.\nRun ID: $RUN_ID\nCheck: tail -f $WORK_DIR/logs/phase0b_session.log"
        low_count=0
      fi
    else
      low_count=0
    fi
  done
}

# ── 4h log reporter ───────────────────────────────────────────────────────────
log_reporter() {
  local interval=$((4 * 3600))
  while true; do
    sleep $interval
    local body="Phase 0b progress — $(date -u '+%Y-%m-%d %H:%M UTC')\nRun ID: $RUN_ID\n\n"
    for logfile in "$WORK_DIR"/logs/phase0b_gcl_*.log "$WORK_DIR"/logs/phase0b_airl_*.log "$WORK_DIR"/logs/phase0b_frozen_*.log; do
      if [ -f "$logfile" ]; then
        body+="=== $(basename "$logfile") ===\n$(tail -50 "$logfile")\n\n"
      fi
    done
    send_email "📊 Swim-IRL Phase 0b report — $(date -u '+%H:%M UTC')" "$body"
    log "[Log reporter] 4h report sent."
  done
}

cpu_watcher &
CPU_WATCHER_PID=$!
log_reporter &
LOG_REPORTER_PID=$!

cleanup() {
  log "Stopping background processes..."
  kill "$CPU_WATCHER_PID" 2>/dev/null || true
  kill "$LOG_REPORTER_PID" 2>/dev/null || true
}
trap cleanup EXIT

# ── Helper: run one cell, for either algorithm ────────────────────────────────
run_cell() {
  local algo="$1"     # "gcl" or "airl"
  local model="$2"
  local seed_mode="$3"
  local fresh="$4"    # "true" or "false" -- see irl/gcl.py's / irl/airl_wrapper.py's
                       # checkpoint_dir auto-resume: checkpoint_dir survives every
                       # checkout by design (see the two backup/restore steps
                       # above), so without an explicit --fresh, a cell whose
                       # hyperparameters changed since its last run would
                       # silently resume the OLD run instead of starting the
                       # new one -- including its TensorBoard step count.
  local variant="${5:-}"   # optional, AIRL only: e.g. "stabilized" -> --variant, and
                           # a "_stabilized" suffix on this cell's log/DONE/FAILED names
                           # (matching the suffix the python side puts on its checkpoints/models)
  local cell="${model}_${seed_mode}"
  local tag="${cell}${variant:+_$variant}"
  local logfile="$WORK_DIR/logs/phase0b_${algo}_${tag}.log"
  local module="experiments.phase0b_${algo}_training"

  local fresh_arg=""
  [ "$fresh" = "true" ] && fresh_arg="--fresh"
  local variant_arg=""
  [ -n "$variant" ] && variant_arg="--variant $variant"

  log "Starting $algo cell $tag... (fresh=$fresh)"
  send_email "🟢 Swim-IRL $algo — ${tag} started" \
    "$algo cell ${tag} started.\nRun ID: $RUN_ID\nCommit: $SHA\nFresh: $fresh"

  RUN_ID="$RUN_ID" "$VENV/python" -u -m "$module" \
      --seed 0 --n-envs "$N_ENVS" --cell "${model}_${seed_mode}" $fresh_arg $variant_arg \
      > "$logfile" 2>&1
  local exit_code=$?

  if [ "$exit_code" -eq 0 ]; then
    touch "$WORK_DIR/logs/phase0b_${algo}_${tag}.DONE"
    send_email "✅ Swim-IRL $algo — ${tag} complete" \
      "$algo cell ${tag} finished.\nRun ID: $RUN_ID\nCommit: $SHA"
    log "$algo cell $tag complete."
  else
    echo "exit_code=$exit_code" > "$WORK_DIR/logs/phase0b_${algo}_${tag}.FAILED"
    if [ "$exit_code" -gt 128 ]; then
      local signal_num=$((exit_code - 128))
      echo "killed by signal $signal_num (128 + $signal_num = $exit_code)" >> "$WORK_DIR/logs/phase0b_${algo}_${tag}.FAILED"
      log "$algo cell $tag FAILED -- killed by signal $signal_num (exit_code=$exit_code)"
    else
      echo "process-level failure, not a signal" >> "$WORK_DIR/logs/phase0b_${algo}_${tag}.FAILED"
      log "$algo cell $tag FAILED -- exit_code=$exit_code (not a signal)"
    fi
    send_email "❌ Swim-IRL $algo — ${tag} FAILED" \
      "$algo cell ${tag} failed with exit_code=$exit_code.\nRun ID: $RUN_ID\nCommit: $SHA\n\nLast logs:\n$(tail -50 "$logfile")"
    TRAINING_FAILED=true
  fi
}

# ── Helper: one frozen-reward PPO arm (see experiments/frozen_reward_ppo.py) ──────
# Resumable and a no-op when the arm already finished, so a service restart that re-enters the
# queue is harmless. Log is APPENDED for the same reason. A failure is recorded but does not
# stop the remaining arms (e.g. a checkpoint that only exists on another machine).
run_frozen_arm() {
  local arm="$1"
  local logfile="$WORK_DIR/logs/phase0b_frozen_${arm}.log"
  rm -f "$WORK_DIR/logs/phase0b_frozen_${arm}.DONE" "$WORK_DIR/logs/phase0b_frozen_${arm}.FAILED"
  log "Starting frozen-reward arm $arm (steps=$FROZEN_REWARD_STEPS, eval_every=$FROZEN_REWARD_EVAL_EVERY)..."
  send_email "🟢 Swim-IRL frozen-reward — ${arm} started" \
    "Frozen-reward PPO arm ${arm} started.\nRun ID: $RUN_ID\nCommit: $SHA"
  RUN_ID="$RUN_ID" "$VENV/python" -u -m experiments.frozen_reward_ppo \
      --arm "$arm" --steps "$FROZEN_REWARD_STEPS" --eval-every "$FROZEN_REWARD_EVAL_EVERY" \
      --n-envs "$N_ENVS" --seed 0 >> "$logfile" 2>&1
  local exit_code=$?
  if [ "$exit_code" -eq 0 ]; then
    touch "$WORK_DIR/logs/phase0b_frozen_${arm}.DONE"
    send_email "✅ Swim-IRL frozen-reward — ${arm} complete" \
      "Frozen-reward arm ${arm} finished.\nRun ID: $RUN_ID\n\n$(tail -8 "$logfile")"
    log "Frozen-reward arm $arm complete."
  else
    echo "exit_code=$exit_code" > "$WORK_DIR/logs/phase0b_frozen_${arm}.FAILED"
    log "Frozen-reward arm $arm FAILED -- exit_code=$exit_code"
    send_email "❌ Swim-IRL frozen-reward — ${arm} FAILED" \
      "Arm ${arm} failed with exit_code=$exit_code.\nRun ID: $RUN_ID\n\nLast logs:\n$(tail -50 "$logfile")"
  fi
}

# ── Run all requested cells: GCL first, then AIRL ─────────────────────────────
mkdir -p "$WORK_DIR/logs"

[ "$TRAIN_GCL_EASY_EASY"           = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell gcl easy easy "$FRESH_GCL_EASY_EASY"
[ "$TRAIN_GCL_EASY_EASY_MEDIUM"    = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell gcl easy easy_medium "$FRESH_GCL_EASY_EASY_MEDIUM"
[ "$TRAIN_GCL_MEDIUM_EASY"         = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell gcl medium easy "$FRESH_GCL_MEDIUM_EASY"
[ "$TRAIN_GCL_MEDIUM_EASY_MEDIUM"  = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell gcl medium easy_medium "$FRESH_GCL_MEDIUM_EASY_MEDIUM"
[ "$TRAIN_AIRL_EASY_EASY"          = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl easy easy "$FRESH_AIRL_EASY_EASY"
[ "$TRAIN_AIRL_EASY_EASY_MEDIUM"   = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl easy easy_medium "$FRESH_AIRL_EASY_EASY_MEDIUM"
[ "$TRAIN_AIRL_MEDIUM_EASY"        = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl medium easy "$FRESH_AIRL_MEDIUM_EASY"
[ "$TRAIN_AIRL_MEDIUM_EASY_MEDIUM" = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl medium easy_medium "$FRESH_AIRL_MEDIUM_EASY_MEDIUM"
[ "$TRAIN_AIRL_EASY_EASY_STABILIZED" = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl easy easy "$FRESH_AIRL_EASY_EASY_STABILIZED" stabilized
[ "$TRAIN_AIRL_EASY_EASY_STABILIZED_NOENT" = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl easy easy "$FRESH_AIRL_EASY_EASY_STABILIZED_NOENT" stabilized_noent
[ "$TRAIN_AIRL_EASY_EASY_BRANCH28_CTRL" = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl easy easy "$FRESH_AIRL_EASY_EASY_BRANCH28_CTRL" branch28_ctrl
[ "$TRAIN_AIRL_EASY_EASY_BRANCH28_ENT1E3" = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl easy easy "$FRESH_AIRL_EASY_EASY_BRANCH28_ENT1E3" branch28_ent1e3
[ "$TRAIN_AIRL_EASY_EASY_BRANCH28_STD01" = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl easy easy "$FRESH_AIRL_EASY_EASY_BRANCH28_STD01" branch28_std01
[ "$TRAIN_AIRL_EASY_EASY_BRANCH60_STD01" = "true" ] && [ "$TRAINING_FAILED" = "false" ] && run_cell airl easy easy "$FRESH_AIRL_EASY_EASY_BRANCH60_STD01" branch60_std01

# Frozen-reward arms last (they need the reward nets of the cells above, when those were requested too)
for frozen_arm in ${FROZEN_REWARD_ARMS//,/ }; do
  run_frozen_arm "$frozen_arm"
done

# ── Reset flag file ───────────────────────────────────────────────────────────
log "Resetting train_phase0b.flag..."
{
  echo "train=false"
  echo "train_gcl_easy_easy=false"
  echo "fresh_gcl_easy_easy=false"
  echo "train_gcl_easy_easy_medium=false"
  echo "fresh_gcl_easy_easy_medium=false"
  echo "train_gcl_medium_easy=false"
  echo "fresh_gcl_medium_easy=false"
  echo "train_gcl_medium_easy_medium=false"
  echo "fresh_gcl_medium_easy_medium=false"
  echo "train_airl_easy_easy=false"
  echo "fresh_airl_easy_easy=false"
  echo "train_airl_easy_easy_medium=false"
  echo "fresh_airl_easy_easy_medium=false"
  echo "train_airl_medium_easy=false"
  echo "fresh_airl_medium_easy=false"
  echo "train_airl_medium_easy_medium=false"
  echo "fresh_airl_medium_easy_medium=false"
  echo "train_airl_easy_easy_stabilized=false"
  echo "fresh_airl_easy_easy_stabilized=false"
  echo "train_airl_easy_easy_stabilized_noent=false"
  echo "fresh_airl_easy_easy_stabilized_noent=false"
  echo "train_airl_easy_easy_branch28_ctrl=false"
  echo "fresh_airl_easy_easy_branch28_ctrl=false"
  echo "train_airl_easy_easy_branch28_ent1e3=false"
  echo "fresh_airl_easy_easy_branch28_ent1e3=false"
  echo "train_airl_easy_easy_branch28_std01=false"
  echo "fresh_airl_easy_easy_branch28_std01=false"
  echo "train_airl_easy_easy_branch60_std01=false"
  echo "fresh_airl_easy_easy_branch60_std01=false"
  echo "frozen_reward_arms="
  echo "frozen_reward_steps=3000000"
  echo "frozen_reward_eval_every=500000"
} > "$FLAG_FILE"

# ── Commit & push ─────────────────────────────────────────────────────────────
log "Committing results..."
git config user.name "github-actions[bot]"
git config user.email "github-actions[bot]@users.noreply.github.com"
git add experiments/results/ logs/ models/ .github/ci/train_phase0b.flag
if [ -z "$(git status --porcelain)" ]; then
  log "No changes to commit."
else
  git commit -m "feat: Phase 0b results after commit $SHA [skip ci]"
  git push origin "$BRANCH"
  log "Pushed to branch $BRANCH."
fi

# ── Create GitHub issue ───────────────────────────────────────────────────────
log "Creating GitHub issue..."
BODY="Phase 0b training from commit: $SHA"$'\n\n'
for algo in gcl airl; do
  BODY+="=== $algo ==="$'\n'
  for cell in easy_easy easy_easy_medium medium_easy medium_easy_medium; do
    if [ -f "$WORK_DIR/logs/phase0b_${algo}_${cell}.DONE" ]; then
      BODY+="✅ ${cell} complete"$'\n'
    elif [ -f "$WORK_DIR/logs/phase0b_${algo}_${cell}.FAILED" ]; then
      BODY+="❌ ${cell} FAILED"$'\n'
    fi
  done
  BODY+=$'\n'
done
if [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_stabilized.DONE" ]; then
  BODY+="✅ airl easy_easy_stabilized complete"$'\n'
elif [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_stabilized.FAILED" ]; then
  BODY+="❌ airl easy_easy_stabilized FAILED"$'\n'
fi
if [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_stabilized_noent.DONE" ]; then
  BODY+="✅ airl easy_easy_stabilized_noent complete"$'\n'
elif [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_stabilized_noent.FAILED" ]; then
  BODY+="❌ airl easy_easy_stabilized_noent FAILED"$'\n'
fi
if [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_branch28_ctrl.DONE" ]; then
  BODY+="✅ airl easy_easy_branch28_ctrl complete"$'\n'
elif [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_branch28_ctrl.FAILED" ]; then
  BODY+="❌ airl easy_easy_branch28_ctrl FAILED"$'\n'
fi
if [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_branch28_ent1e3.DONE" ]; then
  BODY+="✅ airl easy_easy_branch28_ent1e3 complete"$'\n'
elif [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_branch28_ent1e3.FAILED" ]; then
  BODY+="❌ airl easy_easy_branch28_ent1e3 FAILED"$'\n'
fi
if [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_branch28_std01.DONE" ]; then
  BODY+="✅ airl easy_easy_branch28_std01 complete"$'\n'
elif [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_branch28_std01.FAILED" ]; then
  BODY+="❌ airl easy_easy_branch28_std01 FAILED"$'\n'
fi
if [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_branch60_std01.DONE" ]; then
  BODY+="✅ airl easy_easy_branch60_std01 complete"$'\n'
elif [ -f "$WORK_DIR/logs/phase0b_airl_easy_easy_branch60_std01.FAILED" ]; then
  BODY+="❌ airl easy_easy_branch60_std01 FAILED"$'\n'
fi
for done_file in "$WORK_DIR"/logs/phase0b_frozen_*.DONE; do
  [ -e "$done_file" ] && BODY+="✅ frozen-reward $(basename "$done_file" .DONE | sed 's/^phase0b_frozen_//') complete"$'\n'
done
for failed_file in "$WORK_DIR"/logs/phase0b_frozen_*.FAILED; do
  [ -e "$failed_file" ] && BODY+="❌ frozen-reward $(basename "$failed_file" .FAILED | sed 's/^phase0b_frozen_//') FAILED"$'\n'
done
BODY+=$'\n'
BODY+='- [ ] Review TensorBoard logs'$'\n'
BODY+='- [ ] Compare GCL results to AIRL'$'\n'
BODY+='- [ ] Update README with Phase 0b results'

gh issue create \
  --title "Phase 0b training finished ($SHA)" \
  --body "$BODY"

# ── Final notification ────────────────────────────────────────────────────────
send_email "🏁 Swim-IRL Phase 0b — all cells done" \
  "All requested cells completed.\n\n$BODY\n\nRun ID: $RUN_ID\nBranch: $BRANCH"
log "All done."

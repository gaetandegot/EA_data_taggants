#!/usr/bin/env bash
# Called over SSH by the laptop monitor (scripts/phi_watch/PhiWatch.ps1):
#   ssh <machine> bash ~/EA/EA_data_taggants/scripts/phi_tick.sh
# The machine's jobs are listed in ~/.config/data-taggants/phi_run.<host>, one per line, run in order:
#   <seed> <run folder> [preset]     preset: labelfree (default) | select | select2 | hard | hard_deit | real | backdoor | hard_mom | avail | avail_ho | avail_cls | avail_cls_any | relu | diag | diag_full | switches_rerun | split | ladder<k> | hardrep<k> | deit_auto | deit_auto_decide | relu_auto | relu_auto_decide | export
#                                  | robust | robust_deit | robust_spread | robust_same | robust_lf | robust_white0 | budget | budget_e16 | budget_e16_<b>_<b> | budget100 | <any>_retry
# The first job that is not finished is the active one. If its queue should be running but is not (GPU window open with
# >= 30 min left, GPU unused or >= 13 GB free, fewer than 8 consecutive failures), relaunches scripts/queue_phi_seed.sh detached with the
# preset's settings; then prints the state as ONE JSON line (scripts/phi_status.py --chain).
# This relaunches the queue after the nightly 00:33 cleanup: the user has taken responsibility for that (see
# CLAUDE.md, "Nightly cleanup"). `bash scripts/phi_launch.sh --stop` unregisters every job of this machine.
set -uo pipefail
exec </dev/null
repo="$(cd "$(dirname "$0")/.." && pwd)"
pointer="$HOME/.config/data-taggants/phi_run.$(hostname -s)"
[ -f "$pointer" ] || exec /usr/bin/python3 "$repo/scripts/phi_status.py" --none

marker() {  # marker <run folder> <preset>: file whose existence means the job is finished
  case $2 in select|select2|export|diag|diag_full|switches_rerun|split|ladder[0-9]*) echo "$1/state/$2.done" ;;
    hardrep[0-9]*) echo "$1/state/ladder${2#hardrep}.done" ;; *_retry) echo "$1/state/retry.done" ;; *) echo "$1/state/all.done" ;; esac
}
SEED="" R="" PRESET=""
while read -r s r p; do
  [ -n "${s:-}" ] || continue
  SEED=$s R=$r PRESET=${p:-labelfree}
  [ -f "$(marker "$R" "$PRESET")" ] || break   # first unfinished job (else: the last one, finished)
done < "$pointer"
[ -n "$R" ] || exec /usr/bin/python3 "$repo/scripts/phi_status.py" --none
mkdir -p "$R/state" && date -Is > "$R/state/tick_heartbeat"

relaunched=""
running=0
pid=$(cat "$R/state/queue.pid" 2>/dev/null) && tr "\\0" " " 2>/dev/null < "/proc/$pid/cmdline" | grep -q queue_phi_seed && running=1
if [ $running = 0 ] && [ ! -f "$(marker "$R" "$PRESET")" ]; then
  read -r wstate _ wleft <<< "$(/usr/bin/python3 "$repo/scripts/gpu_window.py" status)"
  fails=$(cat "$R/state/failures" 2>/dev/null || echo 0)
  read -r mem free <<< "$(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ',')"
  # GPU usable: (almost) unused, or shared with another job but >= 13 GB free (our peak was ~10-12 GB);
  # per-machine override in MiB: ~/.config/data-taggants/share_min_mib.<host>
  share_min=$(cat "$HOME/.config/data-taggants/share_min_mib.$(hostname -s)" 2>/dev/null || echo 13312)
  gpu_ok=0; { [ "${mem:-99999}" -lt 2000 ] || [ "${free:-0}" -ge "$share_min" ]; } && gpu_ok=1
  if [ "$wstate" = open ] && [ "$wleft" -ge 1800 ] && [ "$fails" -lt 8 ] && [ $gpu_ok = 1 ]; then
    base=${PRESET%_retry} done_tag=all   # <preset>_retry: the same job again on its finished run (state/retry.done)
    [ "$base" != "$PRESET" ] && done_tag=retry
    case $base in
      labelfree) job=seed set="" ;;
      hard) job=seed set="n_keys=20 per_key=25 eps=8 pick=target" ;;
      hard_deit) job=seed set="n_keys=20 per_key=25 eps=8 pick=target arch=deit_tiny_cifar" ;;
      real) job=seed set="n_keys=10 per_key=50 eps=16 pick=target keys=real k0s=28" ks=28 ;;   # real-image targets
      backdoor) job=seed set="n_keys=1 per_key=250 eps=16 pick=target keys=backdoor k0s=28" ks=28 ;;   # Sleeper Agent setup
      hard_mom) job=seed set="n_keys=20 per_key=25 eps=8 pick=target momentum=0.9 lr=0.01 k0s=28" ks=28 ;;   # SGD + momentum
      avail) job=seed set="n_keys=1 per_key=2500 eps=8 pick=any keys=avail k0s=28 ablation=0 restarts=1" ks=28 ;;   # availability, 5% budget
      avail_ho) job=seed set="n_keys=1 per_key=2500 eps=8 pick=any keys=avail avail_val=4000 avail_acc=1000 k0s=28 ablation=0 restarts=1" ks=28 ;;   # availability, held-out acceptance set
      avail_cls) job=seed set="n_keys=1 per_key=2500 eps=8 pick=any keys=avail avail_cls=5 avail_val=200 avail_acc=100 k0s=28 ablation=0 restarts=1" ks=28 ;;   # class-targeted availability: 5 classes, all their training images poisoned
      avail_cls_any) job=seed set="n_keys=1 per_key=2500 eps=8 pick=any keys=avail avail_cls=5 avail_cls_poisons=0 avail_val=200 avail_acc=100 k0s=28 ablation=0 restarts=1" ks=28 ;;   # same 5 target classes, poisons from any class
      relu) job=seed set="arch=resnet18_gn k0s=32 ablation=0" ks=32 ;;   # ReLU twin of the label-free SiLU run (section 5.2)
      ladder[0-9]*) job=seed set="" ks=$(echo "${base#ladder}" | tr + " ") done_tag=$base ;;   # 4-iteration ladder at k0=<k> on a finished run (ladder12+8: both k0, rounds interleaved)
      hardrep[0-9]*)   # rebuild a hard same-label run here (Alice + GM, checked against the exported poisons), then ladder at k0=<k>
        job=seed set="n_keys=20 per_key=25 eps=8 pick=target" ks=${base#hardrep} done_tag=ladder${base#hardrep} \
          ref="$repo/outputs/phi_poisons/phi20_e8_same_s$SEED/poisons.pt" ;;
      diag) job=diag set="" ;;   # section 5.2 diagnostics (keysel/phi_diag.py) on the run folder
      diag_full) job=diag set="" diag_stages=unroll diag_tag=diag_full ;;   # kappa followed to the end of training
      switches_rerun)   # switch counter again (SiLU runs were skipped before: their stage marker exists without switches.json)
        [ -f "$R/diag/switches.json" ] || rm -f "$R/state/diag_switches.done"
        job=diag set="" diag_stages=switches diag_tag=switches_rerun ;;
      split) job=diag set="" diag_stages=split diag_tag=split ;;   # propagation / kick split of the dynamics error (keysel/phi_split.py)
      select) job=select set="" ;;
      select2) job=select2 set="" ;;
      deit_auto) job=deit_auto set="" ;;
      deit_auto_decide) job=deit_auto set="" decide=1 ;;
      relu_auto|relu_auto_decide)   # fit-matched ReLU twin of the label-free run: lr search, GM, ladder k0=32, diagnostics
        job=deit_auto set="" ks=32 lrs="0.1 0.2 0.4" lr_target=0.25 auto_diag=1 \
          auto_set="arch=resnet18_gn k0s=32 ablation=0" lrfile="$repo/outputs/relu_lr_choice.json"
        [ "$base" = relu_auto_decide ] && decide=1 ;;
      export) job=export set="" ;;
      robust) job=robust set="" src="$repo/outputs/phi_poisons/phi20_e8_same_s$SEED" ;;
      robust_deit) job=robust set="" src="$repo/outputs/phi_poisons/phi20_e8_same_deit_auto_s$SEED" ;;
      robust_spread) job=robust set="" src="$repo/outputs/phi_poisons/phi20_e8_same_s$SEED" variants=shuffle_spread ;;
      robust_same) job=robust set="" src="/Data/gaetan.degot/checkpoints/phi10_silu_s$SEED" variants=shuffle,shuffle_spread \
        poisons=ablation/poisons_same.pt ;;
      robust_lf) job=robust set="" src="$repo/outputs/phi_poisons/phi10_silu_s$SEED" variants=shuffle ;;
      robust_white0) job=robust set="" src="$repo/outputs/phi_poisons/phi10_silu_s$SEED" variants=white0 ;;
      budget) job=budget set="" ;;
      budget_e16) job=budget set="" eps=16 budgets=2,5,10,25,50 ladder_budgets="2 5 10 25 50" ;;
      budget_e16_*) bl=${base#budget_e16_}   # e.g. budget_e16_15_20: GM + ladder at 15 and 20 only (same config as budget_e16)
        job=budget set="" eps=16 budgets=${bl//_/,} ladder_budgets="${bl//_/ }" ;;
      budget100) job=budget set="" per_key=100 budgets=50,75,100 ladder_budgets=none ;;
      *) echo "error: unknown preset $PRESET in $pointer" >&2; exit 1 ;;
    esac
    # whole subshell redirected: nothing may keep the caller's stdout (ssh channel / pipe) open
    ( cd "$repo" && SEED=$SEED R=$R JOB=$job SET=$set KS="${ks:-32 28 24}" DECIDE=${decide:-0} DONE_TAG=$done_tag DIAG_STAGES=${diag_stages:-} DIAG_TAG=${diag_tag:-} AUTO_SET=${auto_set:-} AUTO_DIAG=${auto_diag:-0} LR_TARGET=${lr_target:-0.5} LRS=${lrs:-} LRFILE=${lrfile:-} REF_POISONS=${ref:-} SRC=${src:-} VARIANTS=${variants:-} POISONS=${poisons:-} PER_KEY=${per_key:-} EPS=${eps:-} BUDGETS=${budgets:-2,5,10,25,50} \
        LADDER_BUDGETS=${ladder_budgets:-2 5 10} \
        exec setsid nohup bash scripts/queue_phi_seed.sh ) \
      >> "$R/queue.log" 2>&1 < /dev/null &
    echo "$(date -Is) relaunch by phi_tick ($PRESET, queue was not running)" >> "$R/state/events.log"
    relaunched="--relaunched"
    sleep 2
  fi
fi
# copy this machine's logs / JSON results to the shared outputs/phi_results/<host> (at most every 20 min, detached)
stamp="$HOME/.config/data-taggants/collected.$(hostname -s)"
if [ -z "$(find "$stamp" -mmin -20 2>/dev/null)" ]; then
  touch "$stamp"
  ( exec setsid nohup bash "$repo/scripts/collect_phi_logs.sh" ) > /dev/null 2>&1 < /dev/null &
fi
exec /usr/bin/python3 "$repo/scripts/phi_status.py" --chain "$pointer" $relaunched

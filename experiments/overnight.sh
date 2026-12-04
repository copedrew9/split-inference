# overnight.sh -- run E3, E4 and E5 on the Pi, overnight
# AI generated bash script for running E3, E4, and E5 experiments on the Raspberry Pi overnight. This script automates the process of running these experiments in sequence, ensuring that any existing run queues are completed before starting new ones, and handling calibration and smoke tests to ensure the system is ready for the experiments.

#!/usr/bin/env bash
# The whole night on the Pi: E3, then E4 and E5. Start it inside tmux:
#
#     tmux new -s night
#     bash ~/split-inference/experiments/overnight.sh
#
# Order:
#   1. wait for any run_queue already running (an E3 started earlier, say)
#   2. move E3 runs made on the wrong trace (step_drop) to experiments/logs/e2b
#   3. smoke test of the new controllers      (~1 min)
#   4. load calibration, must say GO           (~2.5 min)
#   5. E3: 2 -> 50 Mbit/s                      (~1.6 h; runs already done are skipped)
#   6. E4 and E5, alternating by seed          (~4.5 h)
#
# Watch it until step 4 prints GO, then you can leave it. If the smoke test or the
# calibration fails, E3 still runs, but E4/E5 are skipped. Everything is logged to
# experiments/logs/overnight.log.

set -u
cd "$(dirname "$0")/.." || exit 1
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p experiments/logs
LOG=experiments/logs/overnight.log
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }

say "=== overnight start ==="

# 1. Don't run two queues at once.
if pgrep -f "experiments.run_queue" > /dev/null; then
  say "A run_queue is already running. Waiting for it to finish (checking every minute)..."
  while pgrep -f "experiments.run_queue" > /dev/null; do sleep 60; done
  say "It finished."
fi

# 2. E3 runs on the wrong trace would otherwise count as done and be skipped.
python - <<'EOF' || exit 1
import glob, os, shutil, sys
bad = [p for p in glob.glob("experiments/logs/e3/shape_*.csv") if ",step_drop" in open(p).read()]
if bad:
    if os.path.exists("experiments/logs/e2b"):
        sys.exit("experiments/logs/e3 holds runs on the wrong trace (step_drop) and e2b already exists. "
                 "Move them by hand, then start this again.")
    shutil.move("experiments/logs/e3", "experiments/logs/e2b")
    print("Moved the wrong-trace E3 runs to experiments/logs/e2b.")
EOF

# 3. Smoke test.
say "Smoke test of the new controllers (~1 min)"
if python -m experiments.smoke_device; then SMOKE=ok; else SMOKE=failed; fi
say "Smoke test: $SMOKE"

# 4. Calibration (only worth doing if the smoke test passed).
CAL=skipped
if [ "$SMOKE" = ok ]; then
  say "Calibrating the load (~2.5 min)"
  if python -m experiments.calibrate_load; then CAL=GO; else CAL=NO-GO; fi
  say "Calibration: $CAL"
fi
if [ "$CAL" = GO ]; then
  say "Smoke test and calibration passed. Safe to leave it now."
else
  say "E4/E5 will be SKIPPED (smoke: $SMOKE, calibration: $CAL). E3 still runs."
fi

# 5. E3.
say "E3 starting"
python -m experiments.run_queue --experiment e3 --runs 3 --no-noctx \
  --only fixed_k0,fixed_k5,formula,linucb,dlinucb,swlinucb \
  || say "E3 queue stopped early; see experiments/logs/e3/queue.log"
say "E3 done"

# 6. E4 and E5, one seed at a time, so stopping early leaves both with the same seeds.
if [ "$CAL" = GO ]; then
  for s in 0 1 2; do
    for e in e4 e5; do
      say "$e seed $s starting"
      if ! python -m experiments.run_queue --experiment "$e" --runs 1 --start-seed "$s"; then
        say "$e seed $s stopped early (see experiments/logs/$e/queue.log); stopping the night here"
        say "=== overnight end ==="
        exit 1
      fi
    done
  done
fi
say "=== overnight end ==="

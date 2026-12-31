"""Run a Modal job without going over a monthly usage limit.

    python modal_run.py test
    python modal_run.py bench [options of bench.py]
    python modal_run.py compare [options of compare.py]
    python modal_run.py text [options of compare.py]
    python modal_run.py profile [options of profile_engines.py]
    python modal_run.py torch214    this code and an old commit, on two versions of torch.
    python modal_run.py torch216    First: mkdir old && git archive ee9105b | tar -x -C old

Usage is what Modal has metered this month, credits included. Its numbers can lag, so
we also keep our own estimate (time x price) and always trust the higher of the two.

    before    refuse to start if the job's worst case would pass the limit
    during    stop the job once usage reaches the limit, or it runs past its time
    after     stop anything of ours that is still running, also on Ctrl-C or a crash
"""

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

LIMIT = 4.00  # dollars per month, well below the usage limit set on Modal itself
APP = "pageattention"
# Dollars per hour at full use: A10, 4 CPU cores, 16 GiB. From `modal billing rates`.
RATE = 0.99 + 4 * 0.0473 + 16 * 0.008
# Minutes: the timeout in modal_app.py plus startup time.
MAX_MINUTES = {"test": 15, "bench": 20, "compare": 65, "text": 12, "profile": 25, "torch214": 30, "torch216": 30}
POLL_SECONDS = 15
MODAL = os.environ.get("MODAL_BIN", str(Path(sys.executable).with_name("modal")))
LEDGER = Path(os.environ.get("MODAL_LEDGER", Path.home() / ".modal_usage.json"))


def modal(*args):
    out = subprocess.run([MODAL, *args], capture_output=True, text=True, timeout=60, check=True)
    return out.stdout


def metered():
    return float(json.loads(modal("billing", "summary", "--json"))["metered_cost"])


def month():
    return datetime.now(timezone.utc).strftime("%Y-%m")


def read_ledger():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {}


def add_to_ledger(cost):
    ledger = read_ledger()
    ledger[month()] = ledger.get(month(), 0) + cost
    LEDGER.write_text(json.dumps(ledger))


def live_apps():
    apps = json.loads(modal("app", "list", "--json"))
    return [a["app_id"] for a in apps if a["description"] == APP and a["state"] != "stopped"]


def stop_everything():
    """Killing `modal run` can leave its container running, so stop the app on Modal too."""
    for _ in range(10):
        try:
            apps = live_apps()
            if not apps:
                print("[guard] nothing of ours is running on Modal")
                return True
            for app_id in apps:
                print(f"[guard] stopping {app_id}")
                modal("app", "stop", "--yes", app_id)
        except (subprocess.SubprocessError, ValueError) as error:
            print(f"[guard] stop failed, retrying: {error}")
        time.sleep(3)
    print("[guard] COULD NOT CONFIRM THE STOP. Check https://modal.com/apps")
    return False


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MAX_MINUTES or (sys.argv[1] == "test" and sys.argv[2:]):
        sys.exit(__doc__)
    job = sys.argv[1]
    options = ["--args", shlex.join(sys.argv[2:])] if sys.argv[2:] else []
    if live_apps():
        sys.exit("[guard] refused: a job is already running")
    # If this fails we stop here: no billing data, no job.
    before = max(metered(), read_ledger().get(month(), 0))
    worst = MAX_MINUTES[job] / 60 * RATE
    print(f"[guard] used ${before:.2f}, worst case +${worst:.2f}, limit ${LIMIT:.2f}", flush=True)
    if before + worst > LIMIT:
        sys.exit("[guard] refused: this job could pass the limit")

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)

    start = time.monotonic()
    reason = process = None
    try:
        process = subprocess.Popen([MODAL, "run", f"modal_app.py::{job}", *options], cwd=Path(__file__).parent)
        while process.poll() is None and not reason:
            try:
                process.wait(POLL_SECONDS)
            except subprocess.TimeoutExpired:
                pass
            hours = (time.monotonic() - start) / 3600
            used = before + hours * RATE
            try:
                used = max(used, metered())
            except (subprocess.SubprocessError, ValueError, KeyError):
                pass  # keep going on our own estimate
            if used >= LIMIT:
                reason = f"usage reached ${used:.2f}"
            elif hours * 60 >= MAX_MINUTES[job]:
                reason = f"ran past {MAX_MINUTES[job]} minutes"
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        if process and process.poll() is None:
            process.kill()
        stopped = stop_everything()
        cost = (time.monotonic() - start) / 3600 * RATE
        add_to_ledger(cost)
        print(f"[guard] {reason or 'finished'}, at most ${cost:.3f} for this run")
    sys.exit(1 if reason or not stopped else process.returncode)


if __name__ == "__main__":
    main()

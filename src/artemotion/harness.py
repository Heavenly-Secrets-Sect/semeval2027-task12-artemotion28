"""Session harness (stdlib only): absolute deadline, job-time estimates, heartbeat, partial and final result zips.

Why (c2-r2, 2026-12-03): Kaggle killed a session at its hard limit and 16 GPU-h of work vanished, because results were
zipped only at a normal exit, nothing had an absolute deadline and failed jobs recorded no time. Rules implemented here:
- HARD_STOP = SESSION_T0 + (BUDGET_HOURS - 1.25) h, SESSION_T0 taken at the very top of run_kaggle.sh (exported, with
  HARD_STOP, as environment variables). The bot sets the Kaggle limit to BUDGET_HOURS + 0.5 h.
- No job STARTS if its estimate (max of the prior and every measured duration of that kind, failed jobs included,
  times 1.3) would cross HARD_STOP.
- After every job an atomic `<stage>_s<k>_partial.zip` (results and logs only) is written into $CI_OUTPUT_DIR, so a
  killed session still yields its finished jobs. The final zip replaces it.
- One heartbeat line per job start/end with elapsed and remaining time.

CLI (used by run_kaggle.sh, works even when numpy/torch are broken):
    python -m artemotion.harness partial --src DIR [--extra FILE ...]
    python -m artemotion.harness final   --src DIR --name NAME.zip [--extra FILE ...]
    python -m artemotion.harness left                      (prints seconds until HARD_STOP)
"""
import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

MARGIN_H = 1.25          # HARD_STOP = T0 + budget - 1.25 h (the Kaggle limit is budget + 0.5 h)
SAFETY = 1.3             # job estimate = measured prior x 1.3
SKIP_SUFFIXES = (".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".npy", ".arrow", ".parquet", ".jpg", ".jpeg", ".png", ".webp", ".gif", ".tif", ".tiff")
MAX_FILE_MB = 150        # any single bigger file is left out of a zip (results are small; caches never belong there)


class Deadline(RuntimeError):
    """Raised inside a long job when it would run past HARD_STOP."""


# ---------------------------------------------------------------- clock
def session_t0():
    return float(os.environ.get("SESSION_T0") or time.time())


def budget_h():
    return float(os.environ.get("BUDGET_HOURS") or 9)


def hard_stop(t0=None, budget=None, margin_h=MARGIN_H):
    """Absolute epoch second after which nothing may run. HARD_STOP in the environment wins (set by run_kaggle.sh)."""
    if t0 is None and budget is None and os.environ.get("HARD_STOP"):
        return float(os.environ["HARD_STOP"])
    t0 = session_t0() if t0 is None else t0
    budget = budget_h() if budget is None else budget
    return t0 + (budget - margin_h) * 3600.0


def seconds_left(now=None, stop=None):
    return (hard_stop() if stop is None else stop) - (time.time() if now is None else now)


def check_deadline(margin_s=0.0, now=None, stop=None):
    """Raise Deadline when less than margin_s seconds are left (call it every few hundred steps of a long job)."""
    left = seconds_left(now, stop)
    if left < margin_s:
        raise Deadline(f"deadline: {left:.0f}s left < margin {margin_s:.0f}s")
    return left


class JobClock:
    """Duration estimates per job kind. Measurements are appended as JSON lines (safe across worker processes);
    failed and deadline-aborted jobs are recorded too, so late failures can never leave the estimate at zero."""

    def __init__(self, path, priors=None, safety=SAFETY):
        self.path, self.priors, self.safety = Path(path), dict(priors or {}), safety

    def records(self):
        out = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out

    def record(self, kind, secs, ok=True, note=""):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as h:
            h.write(json.dumps({"kind": kind, "secs": float(secs), "ok": bool(ok), "note": note,
                                "t": time.strftime("%F %T")}) + "\n")

    def estimate(self, kind):
        seen = [r["secs"] for r in self.records() if r.get("kind") == kind]
        return self.safety * max([self.priors.get(kind, 0.0)] + seen)

    def can_start(self, kind, now=None, stop=None):
        now = time.time() if now is None else now
        return now + self.estimate(kind) <= (hard_stop() if stop is None else stop)


def heartbeat(msg, log=None, done=None, total=None):
    """One line: elapsed since SESSION_T0, time left to HARD_STOP, optional job counter. Printed and appended to log."""
    el, left = time.time() - session_t0(), seconds_left()
    cnt = f" jobs {done}/{total}" if done is not None else ""
    line = f"[{time.strftime('%H:%M:%S')}] HEARTBEAT elapsed {el / 3600:.2f}h left {left / 3600:.2f}h{cnt} | {msg}"
    print(line, flush=True)
    if log:
        try:
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as h:
                h.write(line + "\n")
        except OSError:
            pass
    return line


# ---------------------------------------------------------------- zips
def _keep(path, max_mb=MAX_FILE_MB):
    n = path.name
    if ".tmp" in n or n.endswith((".lock", ".partial")) or n.lower().endswith(SKIP_SUFFIXES):
        return False
    try:
        return path.stat().st_size <= max_mb * 1024 * 1024
    except OSError:
        return False


def zip_dir(src, dest, extra=(), max_mb=MAX_FILE_MB):
    """Atomically write `dest` holding the results under `src` (+ `extra` files at the zip root). Returns n files."""
    src, dest = Path(src), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    n = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        if src.exists():
            for p in sorted(src.rglob("*")):
                if p.is_file() and _keep(p, max_mb):
                    try:
                        z.write(p, p.relative_to(src).as_posix())
                        n += 1
                    except (OSError, ValueError):
                        pass  # a file that vanished or is being replaced: the next zip takes it
        for e in extra:
            e = Path(e)
            if e.is_file():
                try:
                    z.write(e, e.name)
                    n += 1
                except OSError:
                    pass
    os.replace(tmp, dest)
    return n


def zip_names(stage=None, session=None):
    stage = stage or os.environ.get("STAGE", "stage")
    session = session or os.environ.get("SESSION", os.environ.get("CI_SESSION", "0"))
    base = f"{stage}_s{session}"
    return {"partial": f"{base}_partial.zip", "final": f"{base}.zip", "failed": f"{base}_FAILED.zip"}


def out_dir():
    return Path(os.environ.get("CI_OUTPUT_DIR", "/kaggle/working"))


def partial_zip(src, extra=None, out=None):
    """Rolling `<stage>_s<k>_partial.zip`; never raises (a zip failure must not kill a job)."""
    try:
        extra = list(extra) if extra is not None else [os.environ.get("SESSION_LOG", "")]
        return zip_dir(src, Path(out or out_dir()) / zip_names()["partial"], [e for e in extra if e])
    except Exception as e:  # noqa: BLE001
        print(f"WARN partial zip failed: {type(e).__name__}: {e}", flush=True)
        return -1


def final_zip(src, name, extra=(), out=None):
    """Write the final zip and remove the partial one."""
    out = Path(out or out_dir())
    n = zip_dir(src, out / name, extra)
    p = out / zip_names()["partial"]
    if p.exists() and p.name != name:
        p.unlink()
    return n


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["partial", "final", "left"])
    p.add_argument("--src", default=".")
    p.add_argument("--name")
    p.add_argument("--extra", action="append", default=[])
    a = p.parse_args(argv)
    if a.cmd == "left":
        print(int(seconds_left()))
    elif a.cmd == "partial":
        print(partial_zip(a.src, a.extra))
    else:
        print(final_zip(a.src, a.name, a.extra))


if __name__ == "__main__":
    sys.exit(main())

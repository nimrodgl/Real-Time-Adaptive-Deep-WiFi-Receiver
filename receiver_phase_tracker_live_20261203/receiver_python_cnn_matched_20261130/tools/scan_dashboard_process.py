"""Display-only SDR dashboard in its own Python process and CPU affinity."""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
# The outer launcher puts the parent repository on PYTHONPATH. Even when
# this trial root is already present later (e.g. from cwd), it must precede
# that parent so tools.run_scan and gui resolve from the 64-QAM runtime.
sys.path.insert(0, str(ROOT))


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.02)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def timing_summary(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "p95": None, "maximum": None}
    ordered = sorted(values)
    return {"count": len(values), "mean": sum(values) / len(values),
            "p95": ordered[int(.95 * (len(values) - 1))], "maximum": ordered[-1]}


def isolate_gui_cpu() -> dict:
    count = os.cpu_count() or 1
    # Backend uses 0/2; radio uses 4--7. Prefer an available core outside both.
    cpu = 8 if count > 8 else 3 if count > 3 else count - 1
    applied = False
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        kernel32.SetProcessAffinityMask.restype = ctypes.c_int
        applied = bool(kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), 1 << cpu))
    return {"requested_cpu": cpu, "affinity_applied": applied}


def follow_diagnostic_run(window, snapshot):
    """Keep packet files/commands on the receiver run, not the plot stream."""
    source=snapshot.get('display_source_run_folder')
    if not source:
        return
    run=Path(source)
    if window._run_folder==run:
        return
    window._run_folder=run
    window._tx_control_file=run/'tx_control.json'
    window._channel_panel.set_run_folder(run)
    # Do not reattach the poller: it must continue reading the aggregate display
    # snapshot, which carries both live diagnostics and completed SNR points.
    for field in ('_last_frame_count','_last_frame_ts',
                  '_avg_frame_start_count','_avg_frame_start_ts'):
        setattr(window._control_strip,field,None)
    window._ber_baseline=0
    window._ber_computed_baseline=0


class ScanDashboardProcess:
    def __init__(self, stem: Path, modulation: str, *, seed: int | None = None,
                 environment: dict | None = None):
        self.control_path = stem.with_name(stem.name + "_gui_control.json").resolve()
        self.status_path = stem.with_name(stem.name + "_gui_timing.json").resolve()
        self.log_path = stem.with_name(stem.name + "_gui.log").resolve()
        self.launch_token = uuid.uuid4().hex
        self.control = {"run_folder": None, "close": False}
        atomic_json(self.control_path, self.control)
        env = os.environ.copy()
        if environment:
            env.update(environment)
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--control", str(self.control_path),
                   "--status", str(self.status_path), "--modulation", modulation,
                   "--launch-token", self.launch_token]
        if seed is not None:
            command.extend(["--seed", str(seed)])
        with self.log_path.open("w", encoding="utf-8") as log:
            self.process = subprocess.Popen(
                command,
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        try:
            self._wait("visible")
        except Exception:
            self.close()
            raise

    def _wait(self, wanted: str, timeout: float = 30) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = read_json(self.status_path)
            # Windows venv launchers can have a different PID from Python.
            # Match this launch while still rejecting a stale status file.
            if (status.get("launch_token") == self.launch_token
                    and status.get("state") == wanted):
                return status
            if self.process.poll() is not None:
                raise RuntimeError(f"Dashboard exited before {wanted}; inspect {self.log_path}")
            time.sleep(.05)
        raise TimeoutError(f"Dashboard did not reach {wanted}; inspect {self.log_path}")

    def attach(self, run: Path) -> dict:
        self.control["run_folder"] = str(run.resolve())
        atomic_json(self.control_path, self.control)
        return self._wait("following")

    def close(self) -> dict:
        if self.process.poll() is None:
            self.control["close"] = True
            atomic_json(self.control_path, self.control)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=5)
        return read_json(self.status_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--modulation", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--launch-token", required=True)
    args = parser.parse_args()
    affinity = isolate_gui_cpu()
    # Import Qt and GUI modules only in the child, after changing CPU affinity.
    from tools.run_scan import _open_live_dashboard, _attach_live_dashboard, _pump_gui_events
    app, window = _open_live_dashboard(None, args.modulation)
    loads, callbacks, events = (deque(maxlen=4096) for _ in range(3))
    event_path = args.status.with_suffix(".jsonl")
    event_log = event_path.open("w", encoding="utf-8")
    def record_event(stage, wall, elapsed, sequence=None):
        event_log.write(json.dumps({"pid": os.getpid(), "stage": stage,
                                   "started_timestamp_s": wall, "elapsed_ms": elapsed,
                                   "snapshot_seq": sequence}) + "\n")
        event_log.flush()
    original_load = window._poller._load
    def timed_load():
        wall = time.time()
        start = time.perf_counter()
        result = original_load()
        if result is not None:
            elapsed = (time.perf_counter() - start) * 1000
            loads.append(elapsed)
            record_event("snapshot_load", wall, elapsed, result.get("snapshot_seq"))
        return result
    window._poller._load = timed_load
    window._poller.new_snapshot.disconnect(window._on_snapshot)
    def timed_update(snapshot):
        wall = time.time()
        start = time.perf_counter()
        follow_diagnostic_run(window,snapshot)
        window._on_snapshot(snapshot)
        elapsed = (time.perf_counter() - start) * 1000
        callbacks.append(elapsed)
        record_event("snapshot_callback", wall, elapsed, snapshot.get("snapshot_seq"))
    window._poller.new_snapshot.connect(timed_update)
    status = {"state": "visible", "pid": os.getpid(),
              "runtime_root": str(ROOT),
              "launch_token": args.launch_token, **affinity,
              "event_file": str(event_path),
              "timing_scope": "Last 4096 GUI child wall-clock samples per stage; callback excludes deferred Qt painting"}
    atomic_json(args.status, status)
    attached = None
    published = time.monotonic()
    try:
        while window.isVisible():
            control = read_json(args.control)
            if control.get("close"):
                break
            run = control.get("run_folder")
            if run and run != attached:
                _attach_live_dashboard(window, Path(run))
                attached = run
                status.update(state="following", run_folder=run)
                atomic_json(args.status, status)
            wall = time.time()
            start = time.perf_counter()
            _pump_gui_events(app)
            elapsed = (time.perf_counter() - start) * 1000
            events.append(elapsed)
            if elapsed >= 10:
                record_event("event_pump", wall, elapsed)
            if time.monotonic() - published >= 1:
                status.update(snapshot_load_ms=timing_summary(loads),
                              snapshot_callback_ms=timing_summary(callbacks),
                              event_pump_ms=timing_summary(events))
                atomic_json(args.status, status)
                published = time.monotonic()
            time.sleep(.02)
    finally:
        if attached:
            final = read_json(Path(attached) / "metrics_snapshot.json")
            if final:
                timed_update(final)
                _pump_gui_events(app, .35)
            try:
                run = Path(attached)
                label = "".join(c if c.isalnum() or c in "_-" else "_"
                                for c in args.modulation)
                seed_label = f"seed_{args.seed}" if args.seed is not None else "seed_unspecified"
                capture = run / f"gui_{label}_{seed_label}_{run.name}.png"
                window.repaint()
                app.processEvents()
                pixmap = window.grab()
                if pixmap.isNull() or not pixmap.save(str(capture), "PNG"):
                    raise RuntimeError("Qt could not save the rendered dashboard")
                metadata = {
                    "image": str(capture.resolve()), "modulation": args.modulation,
                    "seed": args.seed, "run_folder": str(run.resolve()),
                    "captured_timestamp_s": time.time(),
                    "snapshot_seq": final.get("snapshot_seq"),
                    "snapshot_state": final.get("state"),
                    "scan_status": (final.get("ber_snr_scan") or {}).get("status"),
                    "width": pixmap.width(), "height": pixmap.height(),
                    "source": "actual_Qt_dashboard_final_snapshot",
                }
                atomic_json(capture.with_suffix(".json"), metadata)
                status.update(gui_screenshot=str(capture.resolve()),
                              gui_screenshot_metadata=str(capture.with_suffix(".json").resolve()))
            except Exception as exc:
                status["gui_screenshot_error"] = repr(exc)
        window.close()
        _pump_gui_events(app)
        status.update(state="closed", snapshot_load_ms=timing_summary(loads),
                      snapshot_callback_ms=timing_summary(callbacks),
                      event_pump_ms=timing_summary(events))
        atomic_json(args.status, status)
        event_log.close()


if __name__ == "__main__":
    main()

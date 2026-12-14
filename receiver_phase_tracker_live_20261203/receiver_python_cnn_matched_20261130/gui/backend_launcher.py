"""
Backend subprocess launcher — starts/stops the backend from the GUI.

Pipe safety:
  - stdout and stderr are opened as PIPEs initially.
  - A dedicated QThread immediately drains both pipes.
  - The drain thread parses the first RUN_FOLDER:<path> line, then
    copies all remaining output to log files inside the run folder.
  - Pipes are NEVER left unread.

On Windows, CREATE_NEW_PROCESS_GROUP is used so we can send
CTRL_BREAK_EVENT for clean shutdown (backend handles KeyboardInterrupt).
"""

import logging
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QObject, QThread, pyqtSignal

log = logging.getLogger(__name__)

# Use the GUI interpreter unless explicitly overridden.
_PYTHON = os.environ.get("WIFI_AI_PYTHON", sys.executable)


class _PipeDrainThread(QThread):
    """Reads subprocess stdout/stderr, emits run_folder, drains to log files."""

    run_folder_found = pyqtSignal(str)   # absolute path
    process_exited = pyqtSignal(int)     # return code
    error_before_folder = pyqtSignal(str)  # stderr content if exit before RUN_FOLDER

    def __init__(self, proc: subprocess.Popen, parent=None):
        super().__init__(parent)
        self._proc = proc

    def run(self):
        proc = self._proc
        run_folder: Optional[Path] = None
        stdout_log = None
        stderr_log = None
        collected_before_folder = []

        try:
            # Read stdout line by line looking for RUN_FOLDER:
            for raw_line in iter(proc.stdout.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip("\n\r")

                if run_folder is None and line.startswith("RUN_FOLDER:"):
                    folder_str = line[len("RUN_FOLDER:"):]
                    run_folder = Path(folder_str)
                    self.run_folder_found.emit(folder_str)
                    # Open log files now that we know the folder
                    stdout_log = open(
                        run_folder / "gui_backend_stdout.log", "w", encoding="utf-8"
                    )
                    stderr_log = open(
                        run_folder / "gui_backend_stderr.log", "w", encoding="utf-8"
                    )
                    # Flush any collected lines
                    for prev in collected_before_folder:
                        stdout_log.write(prev + "\n")
                    collected_before_folder = None
                    continue

                if stdout_log is not None:
                    stdout_log.write(line + "\n")
                    stdout_log.flush()
                else:
                    collected_before_folder.append(line)

            # Drain stderr
            if proc.stderr is not None:
                for raw_line in iter(proc.stderr.readline, b""):
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\n\r")
                    if stderr_log is not None:
                        stderr_log.write(line + "\n")
                        stderr_log.flush()

        except Exception as exc:
            log.error("Pipe drain error: %s", exc)
        finally:
            if stdout_log:
                stdout_log.close()
            if stderr_log:
                stderr_log.close()

        rc = proc.wait()
        if run_folder is None:
            msg = "\n".join(collected_before_folder or [])
            self.error_before_folder.emit(msg)
        self.process_exited.emit(rc)


class BackendLauncher(QObject):
    """Manages the backend subprocess lifecycle."""

    started = pyqtSignal(str)       # run folder path
    stopped = pyqtSignal(int)       # return code
    launch_error = pyqtSignal(str)  # error message

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: Optional[subprocess.Popen] = None
        self._drain: Optional[_PipeDrainThread] = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start_backend(self, config_path: Path) -> None:
        """Launch the backend subprocess with the given config."""
        if self.is_running:
            log.warning("Backend already running")
            return

        self._stop_file = config_path.with_name(config_path.name+'.stop')
        self._stop_file.unlink(missing_ok=True)
        cmd = [_PYTHON, "-u", "-m", "backend", "--config", str(config_path)]
        log.info("Launching backend: %s", " ".join(cmd))

        try:
            # CREATE_NEW_PROCESS_GROUP on Windows so CTRL_BREAK works
            kwargs = {}
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

            from python_radio.safety import process_identity
            environment = os.environ.copy()
            environment.setdefault('WIFI_APPLICATION_OWNER', json.dumps(
                [process_identity(), process_identity(os.getppid())]))
            environment['WIFI_APPLICATION_STOP_FILE'] = str(self._stop_file.resolve())
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=environment,
                cwd=str(Path(__file__).resolve().parent.parent),  # repo root
                **kwargs,
            )
        except Exception as exc:
            self.launch_error.emit(str(exc))
            return

        # Start drain thread immediately — pipes are never unread
        self._drain = _PipeDrainThread(self._proc, parent=self)
        self._drain.run_folder_found.connect(self.started.emit)
        self._drain.process_exited.connect(self._on_exited)
        self._drain.error_before_folder.connect(
            lambda msg: self.launch_error.emit(f"Backend exited before startup:\n{msg}")
        )
        self._drain.start()

    def stop_backend(self) -> None:
        """Send clean shutdown signal to the backend subprocess."""
        if not self.is_running:
            return
        log.info("Stopping backend (PID %d)", self._proc.pid)
        try:
            self._stop_file.write_text('stop\n', encoding='utf8')
            return
        except OSError:
            log.exception('Cannot write backend shutdown request')
        try:
            if sys.platform == "win32":
                # CTRL_BREAK triggers KeyboardInterrupt in the backend
                self._proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                self._proc.terminate()
        except OSError as exc:
            log.error("Error sending stop signal: %s", exc)

    def kill_backend(self) -> None:
        """Force-kill if clean shutdown failed."""
        if self._proc is not None and self._proc.poll() is None:
            from python_radio.safety import kill_process_tree
            kill_process_tree(self._proc)

    def _on_exited(self, rc: int) -> None:
        self._proc = None
        self._drain = None
        self.stopped.emit(rc)

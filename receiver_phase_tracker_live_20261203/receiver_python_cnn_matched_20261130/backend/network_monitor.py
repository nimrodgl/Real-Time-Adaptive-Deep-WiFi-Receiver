"""Per-run Windows network counter collection for the Pluto interface."""

import csv
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


class NetworkAdapterMonitor:
    """Record one-second PDH samples for a named Windows adapter."""

    _COUNTERS = (
        "Bytes Received/sec",
        "Bytes Sent/sec",
        "Packets Received Discarded",
        "Packets Received Errors",
        "Packets Outbound Discarded",
        "Packets Outbound Errors",
        "Output Queue Length",
    )

    def __init__(self, run_folder: Path, interface_alias: str,
                 link_speed_mbps: int = 100):
        self._run_folder = Path(run_folder)
        self._interface_alias = interface_alias
        self._link_speed_mbps = int(link_speed_mbps)
        self._description: Optional[str] = None
        self._instance: Optional[str] = None
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_handle = None
        self._started_s: Optional[float] = None
        self._error: Optional[str] = None
        self.csv_path = self._run_folder / "network_adapter_counters.csv"
        self.summary_path = self._run_folder / "network_adapter_diag.json"
        self.stderr_path = self._run_folder / "network_adapter_typeperf.log"

    @staticmethod
    def _creation_flags() -> int:
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))

    @staticmethod
    def _pdh_instance_name(description: str) -> str:
        return description.translate(str.maketrans({
            "(": "[", ")": "]", "#": "_", "/": "_", "\\": "_",
        }))

    def _find_description(self) -> str:
        result = subprocess.run(
            ["ipconfig", "/all"], capture_output=True, text=True,
            errors="replace", timeout=10, creationflags=self._creation_flags(),
        )
        if result.returncode != 0:
            raise RuntimeError(f"ipconfig failed with exit code {result.returncode}")

        in_target = False
        target_suffix = f"adapter {self._interface_alias}:".lower()
        for raw_line in result.stdout.splitlines():
            stripped = raw_line.strip()
            if stripped and not raw_line[:1].isspace() and stripped.endswith(":"):
                in_target = stripped.lower().endswith(target_suffix)
                continue
            if in_target and stripped.lower().startswith("description"):
                _, value = stripped.split(":", 1)
                description = value.strip()
                if description:
                    return description
        raise RuntimeError(f"interface alias not found: {self._interface_alias}")

    def start(self) -> dict:
        if self._proc is not None:
            return self.status()
        try:
            self._description = self._find_description()
            self._instance = self._pdh_instance_name(self._description)
            paths = [
                f"\\Network Interface({self._instance})\\{counter}"
                for counter in self._COUNTERS
            ]
            self._stderr_handle = open(self.stderr_path, "w", encoding="utf-8")
            command = [
                "typeperf", *paths, "-si", "1", "-f", "CSV",
                "-o", str(self.csv_path),
            ]
            self._proc = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_handle,
                creationflags=self._creation_flags(),
            )
            self._started_s = time.time()
            log.info(
                "Network counter monitor started: alias=%s instance=%s pid=%d",
                self._interface_alias, self._instance, self._proc.pid,
            )
        except Exception as exc:
            self._error = str(exc)
            log.warning("Network counter monitor could not start: %s", exc)
            self._close_stderr()
            self._write_summary(self._empty_summary("start_failed"))
        return self.status()

    def status(self) -> dict:
        running = self._proc is not None and self._proc.poll() is None
        return {
            "status": "running" if running else ("error" if self._error else "idle"),
            "interface_alias": self._interface_alias,
            "interface_description": self._description,
            "performance_counter_instance": self._instance,
            "configured_link_speed_mbps": self._link_speed_mbps,
            "error": self._error,
        }

    def stop(self) -> dict:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2)
        self._close_stderr()
        summary = self._summarize_csv()
        self._write_summary(summary)
        log.info(
            "Network counter monitor stopped: samples=%d rx_avg_mbps=%s drops=%s",
            summary.get("sample_count", 0),
            summary.get("receive_rate_mbps_average"),
            summary.get("received_discards_delta"),
        )
        return summary

    def _close_stderr(self) -> None:
        if self._stderr_handle is not None:
            self._stderr_handle.close()
            self._stderr_handle = None

    def _empty_summary(self, status: str) -> dict:
        return {
            "status": status,
            "interface_alias": self._interface_alias,
            "interface_description": self._description,
            "performance_counter_instance": self._instance,
            "configured_link_speed_mbps": self._link_speed_mbps,
            "started_timestamp_s": self._started_s,
            "stopped_timestamp_s": time.time(),
            "sample_count": 0,
            "error": self._error,
        }

    @staticmethod
    def _number(value: str) -> Optional[float]:
        try:
            return float(value.strip().strip('"'))
        except (TypeError, ValueError):
            return None

    def _summarize_csv(self) -> dict:
        if not self.csv_path.exists():
            return self._empty_summary("no_samples")
        try:
            with open(self.csv_path, "r", encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.reader(fh))
        except OSError as exc:
            self._error = str(exc)
            return self._empty_summary("read_failed")
        if len(rows) < 2:
            return self._empty_summary("no_samples")

        headers = rows[0]
        values = {counter: [] for counter in self._COUNTERS}
        for row in rows[1:]:
            if len(row) != len(headers):
                continue
            for index, header in enumerate(headers[1:], start=1):
                counter = header.rsplit("\\", 1)[-1]
                if counter in values:
                    number = self._number(row[index])
                    if number is not None:
                        values[counter].append(number)

        rx_rates = values["Bytes Received/sec"]
        tx_rates = values["Bytes Sent/sec"]
        summary = self._empty_summary("complete")
        summary["sample_count"] = max((len(v) for v in values.values()), default=0)
        summary.update({
            "receive_rate_mbps_average": self._rate_average_mbps(rx_rates),
            "receive_rate_mbps_maximum": self._rate_maximum_mbps(rx_rates),
            "send_rate_mbps_average": self._rate_average_mbps(tx_rates),
            "send_rate_mbps_maximum": self._rate_maximum_mbps(tx_rates),
            "received_discards_delta": self._counter_delta(
                values["Packets Received Discarded"]),
            "received_errors_delta": self._counter_delta(
                values["Packets Received Errors"]),
            "outbound_discards_delta": self._counter_delta(
                values["Packets Outbound Discarded"]),
            "outbound_errors_delta": self._counter_delta(
                values["Packets Outbound Errors"]),
            "output_queue_length_maximum": self._maximum(
                values["Output Queue Length"]),
            "raw_csv": self.csv_path.name,
        })
        if summary["receive_rate_mbps_average"] is not None:
            summary["receive_link_utilization_percent_average"] = round(
                summary["receive_rate_mbps_average"] * 100.0
                / self._link_speed_mbps, 2)
        if summary["receive_rate_mbps_maximum"] is not None:
            summary["receive_link_utilization_percent_maximum"] = round(
                summary["receive_rate_mbps_maximum"] * 100.0
                / self._link_speed_mbps, 2)
        return summary

    @staticmethod
    def _rate_average_mbps(values) -> Optional[float]:
        if not values:
            return None
        return round(sum(values) * 8.0 / len(values) / 1e6, 3)

    @staticmethod
    def _rate_maximum_mbps(values) -> Optional[float]:
        if not values:
            return None
        return round(max(values) * 8.0 / 1e6, 3)

    @staticmethod
    def _counter_delta(values) -> Optional[int]:
        if not values:
            return None
        return max(0, int(round(values[-1] - values[0])))

    @staticmethod
    def _maximum(values) -> Optional[int]:
        if not values:
            return None
        return int(round(max(values)))

    def _write_summary(self, summary: dict) -> None:
        try:
            self.summary_path.write_text(
                json.dumps(summary, indent=2), encoding="utf-8")
        except OSError as exc:
            log.warning("Could not write network adapter diagnostics: %s", exc)

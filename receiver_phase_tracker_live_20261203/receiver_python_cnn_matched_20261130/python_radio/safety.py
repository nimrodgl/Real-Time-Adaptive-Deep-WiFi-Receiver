# SPDX-License-Identifier: MIT
"""Session ownership and a device-side, eight-second radio shutdown lease."""
import json
import logging
import os
from pathlib import Path
import shlex
import signal
import threading
import uuid

import paramiko
import psutil

log = logging.getLogger(__name__)


def process_identity(pid=None):
    process = psutil.Process(os.getpid() if pid is None else int(pid))
    return dict(pid=process.pid, created=process.create_time())


def owner_alive(owner):
    try:
        process = psutil.Process(int(owner['pid']))
        return process.is_running() and process.create_time() == owner['created']
    except (psutil.Error, KeyError):
        return False


def shutdown_requested():
    return any(Path(value).exists() for key in
        ('WIFI_APPLICATION_STOP_FILE', 'WIFI_APPLICATION_EXIT_FILE')
        if (value := os.environ.get(key)))


def application_owners():
    owners = []
    for key in ('WIFI_APPLICATION_OWNER', 'WIFI_SWEEP_OWNER', 'WIFI_RADIO_OWNER'):
        if value := os.environ.get(key):
            parsed = json.loads(value)
            owners.extend(parsed if isinstance(parsed, list) else [parsed])
    return owners


def remote_script(token):
    # Tokens are generated locally; never interpolate shell text from a config.
    if len(token) != 32 or any(c not in '0123456789abcdef' for c in token):
        raise ValueError('Invalid radio lease token')
    return r'''
umask 077
token=TOKEN
owner=/tmp/wifi_receiver.owner
powerdown=
for device in /sys/bus/iio/devices/iio:device*; do
    if [ "$(cat "$device/name" 2>/dev/null)" = ad9361-phy ]; then
        powerdown="$device/out_altvoltage1_TX_LO_powerdown"
        break
    fi
done
[ -w "$powerdown" ] || { echo RADIO_LEASE_NO_TX_MUTE; exit 72; }
if [ -e "$owner" ]; then
    [ "$(cat "$owner")" = "$token" ] || { echo RADIO_LEASE_BUSY; exit 73; }
else
    (set -C; printf '%s\n' "$token" > "$owner") 2>/dev/null || exit 73
fi
cleanup() {
    trap '' HUP INT TERM PIPE
    lock=/tmp/wifi_receiver.cleanup
    if [ "$(cat "$owner" 2>/dev/null)" = "$token" ]; then
        acquired=0
        for attempt in 1 2 3 4; do
            if mkdir "$lock" 2>/dev/null; then acquired=1; break; fi
            sleep 1
        done
        if [ "$acquired" != 1 ]; then echo RADIO_LEASE_LOCK_FAILED; return; fi
        # A peer may have completed cleanup while this guard waited.
        if [ "$(cat "$owner" 2>/dev/null)" != "$token" ]; then
            rmdir "$lock" 2>/dev/null || true
            echo RADIO_LEASE_CLOSED
            return
        fi
        failed=0
        printf '1\n' > "$powerdown" || failed=1
        pid=$(cat /tmp/edge_rx.pid 2>/dev/null)
        case "$pid" in ''|*[!0-9]*) pid=;; esac
        if [ -n "$pid" ] && [ "$(cat /proc/$pid/comm 2>/dev/null)" = edge_rx_daemon ]; then
            kill -TERM "$pid" 2>/dev/null || true
            sleep 1
            if [ "$(cat /proc/$pid/comm 2>/dev/null)" = edge_rx_daemon ]; then
                kill -KILL "$pid" 2>/dev/null || true
            fi
        fi
        # Buffer teardown can change AD9361 ENSM/LO state. Mute last.
        for device in /sys/bus/iio/devices/iio:device*; do
            if [ "$(cat "$device/name" 2>/dev/null)" = cf-ad9361-dds-core-lpc ]; then
                if [ -w "$device/buffer/enable" ]; then
                    printf '0\n' > "$device/buffer/enable" || failed=1
                fi
            fi
        done
        printf '1\n' > "$powerdown" || failed=1
        rm -f /tmp/edge_rx.pid "$owner"
        rmdir "$lock" 2>/dev/null || true
        [ "$failed" = 0 ] || { echo RADIO_LEASE_MUTE_FAILED; return; }
    fi
    echo RADIO_LEASE_CLOSED
}
trap cleanup EXIT
trap 'exit 0' HUP INT TERM
echo RADIO_LEASE_READY
while IFS= read -r -t 8 heartbeat; do
    [ "$(cat "$owner" 2>/dev/null)" = "$token" ] || break
    [ "$heartbeat" = ping ] || break
done
'''.replace('TOKEN', token, 1)


class RadioLease:
    """Keep a remote guard alive; EOF, host loss or missing owners mute TX."""
    def __init__(self, host, token=None, owners=(), status_path=None):
        self.host = host
        self.token = token or uuid.uuid4().hex
        self.owners = list(owners)
        self.status_path = Path(status_path) if status_path else None
        self.stop = threading.Event()
        self.lost = threading.Event()
        self.confirmed = False
        self.error = None
        self.reason = None
        self.client = None
        self.channel = None
        self.thread = None

    def start(self):
        if shutdown_requested() or not all(owner_alive(owner) for owner in self.owners):
            raise RuntimeError('Application owner exited before radio startup')
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            self.client.connect(self.host,
                username=os.environ.get('PLUTO_USER', 'root'),
                password=os.environ.get('PLUTO_PASSWORD', 'analog'),
                timeout=5, banner_timeout=5, auth_timeout=5)
            self.stdin, self.stdout, self.stderr = self.client.exec_command(
                'sh -c ' + shlex.quote(remote_script(self.token)), timeout=3)
            self.channel = self.stdout.channel
            ready = self.stdout.readline().strip()
            if ready != 'RADIO_LEASE_READY':
                raise RuntimeError('Cannot arm radio shutdown guard: ' + ready)
            self.thread = threading.Thread(target=self._heartbeat,
                                           name='radio-shutdown-lease', daemon=True)
            self._record('armed')
            self.thread.start()
            return self
        except BaseException:
            self.client.close()
            self.client = None
            raise

    def _record(self, state):
        if self.status_path:
            try:
                self.status_path.write_text(json.dumps(dict(state=state,
                    shutdown_confirmed=self.confirmed, error=self.error, reason=self.reason), indent=2),
                    encoding='utf8')
            except OSError:
                log.exception('Cannot write radio guard status')

    def _heartbeat(self):
        try:
            while not self.stop.is_set():
                if shutdown_requested() or not all(owner_alive(owner) for owner in self.owners):
                    self.reason = 'Application stop requested or owner exited'
                    self.lost.set()
                    break
                if self.channel.exit_status_ready():
                    self.reason = 'Device guard ended'
                    self.lost.set()
                    break
                self.channel.sendall(b'ping\n')
                self.stop.wait(1)
            self.channel.shutdown_write()
            # Device cleanup includes a one-second graceful ARM stop.
            self.channel.settimeout(4)
            output = self.stdout.read().decode('utf8', 'replace')
            self.confirmed = 'RADIO_LEASE_CLOSED' in output
            if not self.confirmed:
                raise RuntimeError('Radio shutdown was not acknowledged: ' + output)
        except Exception as exc:
            self.error = str(exc)
            self.lost.set()
            log.error('Radio lease lost; device timeout will mute TX: %s', exc)
        finally:
            self.client.close()
            self._record('closed' if self.confirmed else 'unconfirmed')

    def ensure_alive(self):
        if shutdown_requested() or self.lost.is_set() or not self.thread or not self.thread.is_alive():
            raise RuntimeError('Radio shutdown lease expired or application owner exited')

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=6)
            if self.thread.is_alive():
                self.client.close()
                self.thread.join(timeout=1)
        elif self.client:
            self.client.close()
        return self.confirmed


class ShutdownSignals:
    """Signals request bounded cleanup rather than interrupting a finally block."""
    def __init__(self):
        self.event = threading.Event()
        self.previous = {}

    def __enter__(self):
        for name in ('SIGINT', 'SIGTERM', 'SIGBREAK'):
            value = getattr(signal, name, None)
            if value is not None:
                self.previous[value] = signal.signal(value, lambda *_: self.event.set())
        return self.event

    def __exit__(self, *_):
        for value, previous in self.previous.items():
            signal.signal(value, previous)


def kill_process_tree(proc):
    """Capture descendants before killing a Windows venv redirector."""
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for process in reversed(children + [parent]):
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(children + [parent], timeout=3)
    proc.wait(timeout=3)

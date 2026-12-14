"""Atomic commands shared by GUI and receiver."""
import json
import os
import time
from pathlib import Path


def atomic_json(path, value):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    try:
        temporary.write_text(json.dumps(value,indent=2),encoding='utf8')
        for attempt in range(5):
            try:os.replace(temporary,path);return
            except PermissionError:
                if attempt==4:raise
                time.sleep(.002)
    finally:temporary.unlink(missing_ok=True)

# SPDX-License-Identifier: MIT
"""Equal-seed LS-MMSE / CNN-SGD / CNN-BONG report (retained tracker campaign report)."""
import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / 'phase_tracker_five_seed_20261203/report.py'
_spec = importlib.util.spec_from_file_location('_rbs_tracker_report', _path)
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
generate = _m.generate

if __name__ == '__main__':
    import sys
    generate(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'reports/five_seed_sdr')

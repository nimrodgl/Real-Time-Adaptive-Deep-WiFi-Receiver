# SPDX-License-Identifier: MIT
"""Live residual-BONG configuration with the packet-end stage on all three lanes.

Lane configuration (identical to the saved-data replay in experiments/residual_bong_all_20261204):
  * numpy CPU path, causal CPE tracker, TGn-D gain policy, per-carrier 16-QAM DATA estimate;
  * continuous residual CNN-BONG for every modulation (no guard, freeze, residual-off or direct LS);
  * LS-MMSE baseline (unchanged live code).
Packet-end stage (variants.REFINE['gain16pv'] = gain_bong.refine(online=False, em=2, c=0.5,
symbol_phase=True, var_pool=True)) is applied identically to LS-MMSE, CNN-SGD and CNN-BONG:
the lane's own per-symbol demapper inputs (z, gain, variance) are recorded, verified to
reproduce the lane's soft bits exactly, refined once at packet end and re-demapped before the
common soft Viterbi. No payload, decoder output or label is used.
"""
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OFFLINE = ROOT / 'experiments/residual_bong_all_20261204'
STAGE = dict(online=False, em=2, c=.5, symbol_phase=True, var_pool=True)
POLICY = 'residual_bong_packet_end_stage_v1'
REC = dict(on=False, rows=[])
REC_LS = dict(on=False, rows=[])
STATS = dict(packets=0, verified=0, ms_total=0., ms_max=0.)
LS_STATS = dict(packets=0, verified=0, ms_total=0., ms_max=0., pid=os.getpid())
_ORIG = {}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def _stack(rows):
    z = np.concatenate([np.asarray(r[0], complex).reshape(-1, 48) for r in rows])
    g = np.concatenate([np.asarray(r[1], complex).reshape(-1, 48) for r in rows])
    v = np.concatenate([np.asarray(r[2], float).reshape(-1, 48) for r in rows])
    return z, g, v


def stage(rows, soft, bits, stats):
    """Verify the recorded demapper inputs reproduce `soft`, then return the staged soft bits."""
    t0 = time.perf_counter()
    demap = _ORIG['phy_demap']; soft = np.asarray(soft, np.float32).ravel()
    Z, G, V = _stack(rows)
    check = np.clip(np.asarray(demap(Z, bits, gain=G, variance=V), float), -64, 64).ravel()
    if Z.size * bits != soft.size or not np.allclose(check, soft, atol=1e-3, rtol=1e-5):
        raise RuntimeError(f'Packet-end stage: recorded demapper inputs do not reproduce lane soft bits ({Z.shape}, {soft.size})')
    stats['verified'] += 1
    gb = _ORIG['gain_bong']; gb.constellation(bits)
    g, v = gb.refine(Z, G, V, **STAGE)
    out = np.clip(np.asarray(demap(Z, bits, gain=g, variance=v), float), -64, 64).ravel().astype(np.float32)
    ms = (time.perf_counter() - t0) * 1000
    stats['packets'] += 1; stats['ms_total'] += ms; stats['ms_max'] = max(stats['ms_max'], ms)
    return out


def _write_ls_stats():
    path = os.environ.get('RBS_STAGE_FILE')
    if not path:
        return
    tmp = path + f'.{os.getpid()}.tmp'
    Path(tmp).write_text(json.dumps(dict(LS_STATS, policy=POLICY, stage=STAGE)))
    os.replace(tmp, path)


def install():
    from cnn_live import bootstrap
    if getattr(bootstrap.install, '_rbs_policy', False):
        return
    load('_rbs_gain_policy', ROOT / 'experiments/tgn_d_5pct_20261203/policy.py').activate()
    from ai.online import lean_ltf_observer as lean
    import backend.ai_bridge as bridge_module
    old_taps = lean.data_channel_taps
    def taps(bits):  # per-carrier 16-QAM DATA estimate in both CNN lanes (as replayed)
        return 0 if bits == 4 else old_taps(bits)
    lean.data_channel_taps = taps; bridge_module.data_channel_taps = taps
    _ORIG['gain_bong'] = load('_rbs_gain_bong', OFFLINE / 'gain_bong.py')
    # demapper-input recorders (identity on the output)
    from cnn_live import pipeline, fast_gain
    import python_rx.phy as phy
    cnn_demap = pipeline.soft_demap; _ORIG['phy_demap'] = phy_demap = phy.soft_demap
    def rec_cnn(symbols, n_bpsc, *, gain=1., variance=1.):
        if REC['on']:
            z = np.asarray(symbols, complex)
            REC['rows'].append((z, np.broadcast_to(np.asarray(gain, complex), z.shape).copy(),
                                np.broadcast_to(np.asarray(variance, float), z.shape).copy()))
        return cnn_demap(symbols, n_bpsc, gain=gain, variance=variance)
    def rec_ls(symbols, n_bpsc, *, gain=1., variance=1.):
        if REC_LS['on']:
            z = np.asarray(symbols, complex)
            REC_LS['rows'].append((z, np.broadcast_to(np.asarray(gain, complex), z.shape).copy(),
                                   np.broadcast_to(np.asarray(variance, float), z.shape).copy()))
        return phy_demap(symbols, n_bpsc, gain=gain, variance=variance)
    pipeline.soft_demap = rec_cnn; fast_gain.soft_demap = rec_cnn; phy.soft_demap = rec_ls
    # stage hooks (inner to tools.measurement_hooks, which re-derives hard bytes from soft)
    from backend.ai_bridge import AiBridge
    process = AiBridge.process_raw_packet; ls_slice = AiBridge._ls_equalize_and_slice
    def staged_process(self, *a, **kw):
        REC['on'] = True; REC['rows'] = []
        try:
            r = process(self, *a, **kw)
        finally:
            REC['on'] = False
        if r is not None and r.ai_soft_bits is not None:
            r.ai_soft_bits = stage(REC['rows'], r.ai_soft_bits, r.n_bpsc, STATS)
        REC['rows'] = []
        return r
    def staged_ls(self, degraded, n_bpsc, n_data, *a, timing=None, **kw):
        REC_LS['on'] = True; REC_LS['rows'] = []
        try:
            r = ls_slice(self, degraded, n_bpsc, n_data, *a, timing=timing, **kw)
        finally:
            REC_LS['on'] = False
        if timing is not None and timing.get('soft_bits') is not None:
            timing['soft_bits'] = stage(REC_LS['rows'], timing['soft_bits'], n_bpsc, LS_STATS)
            timing['packet_end_stage'] = POLICY
            _write_ls_stats()
        REC_LS['rows'] = []
        return r
    AiBridge.process_raw_packet = staged_process; AiBridge._ls_equalize_and_slice = staged_ls
    previous = bootstrap.install; previous_receipt = bootstrap.receipt
    def attach(bridge, bits):
        previous(bridge, bits)
    attach._rbs_policy = True; bootstrap.install = attach
    def receipt(receiver):
        value = previous_receipt(receiver)
        value.update(experiment_policy=POLICY, actual_DATA_taps=receiver.data_taps,
                     packet_end_stage=dict(STATS, settings=STAGE))
        return value
    bootstrap.receipt = receipt

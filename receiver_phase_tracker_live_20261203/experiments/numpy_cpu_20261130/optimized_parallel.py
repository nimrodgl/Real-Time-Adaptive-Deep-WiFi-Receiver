"""Optional two-process pilot receiver with shared post-FFT packet buffers.

Each lane owns its optimizer state. The parent submits packets in order and
joins the two results by packet ID. IQ is placed in shared memory once and is
never serialized through a multiprocessing queue.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import multiprocessing
from multiprocessing import shared_memory
import os
import json
from pathlib import Path
import threading
import time


import numpy as np
from shared_packet_pool import SharedPacketPool,worker_handles,attach_worker

def initialize_numpy_lane(model_key,lane,cpu,descriptors):
    from activation import activate
    activate()
    _initialize_lane(model_key,lane,cpu)
    attach_worker(descriptors,lane)


from backend.ai_bridge import AiBridge, AiResult
from ai.common.model_store import get_model
from backend.cpu_placement import cpu_plan

_LANE_BRIDGE: AiBridge | None = None
_LANE_GENERATION: int | None = None


def _lane_identity():
    import psutil
    p=psutil.Process()
    return dict(pid=p.pid,cpus=p.cpu_affinity())


def _initialize_lane(model_key: str, lane: str, cpu: int) -> None:
    global _LANE_BRIDGE, _LANE_GENERATION
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    # Windows spawn does not inherit monkey-patched class methods. Install
    # explicitly so coded BER always uses the actual common soft-input signs.
    from tools.measurement_hooks import install
    install()
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        kernel32.SetProcessAffinityMask.restype = ctypes.c_int
        if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), 1 << cpu):
            raise RuntimeError(f"Could not pin {lane} pilot worker to CPU {cpu}")
    bridge = AiBridge.from_model_entry(
        get_model(model_key,models_root=Path(__file__).resolve().parents[2]/'receiver_python_cnn_matched_20261130/ai/models'), cnn_pilot_sgd_enabled=True,
        equalizer_architecture="legacy",
    )
    if bridge._ltf_bong_mode != "lean":
        raise RuntimeError("Parallel pilot lanes require the shared Lean LTF observer")
    if lane not in ("bong","sgd"):
        raise ValueError(lane)
    # Both lanes exercise exactly the same neural receiver entry point.
    # Only the attached joint update differs; result field names stay stable.
    bridge._matched_optimizer=lane
    bridge._cnn_pilot_sgd_enabled = False
    bridge._pilot_lane_only = True
    # The parent uses BONG's LTF/phase-shadow diagnostics. Computing them in
    # the SGD lane duplicates slicing and IPC without contributing evidence.
    bridge._pilot_comparison_diagnostics = False
    bridge._cnn_live_pending=True
    _LANE_BRIDGE = bridge
    _LANE_GENERATION = None


def _process_lane(packet_id: int, generation: int, input_name: str,
                  output_name: str, n_symbols: int, input_dtype: str,
                  signal_identity: tuple[int, int] | None,
                  overlay_active: bool, expected_psdu: bytes | None,
                  ) -> tuple[int, AiResult | None, dict | None, float, float, float, dict | None]:
    global _LANE_GENERATION
    bridge = _LANE_BRIDGE
    if bridge is None:
        raise RuntimeError("Pilot lane was not initialized")
    if _LANE_GENERATION != generation:
        bridge.reset_adaptation_to_checkpoint("parallel pilot generation change")
        _LANE_GENERATION = generation
    started = time.perf_counter()
    input_shm,output_shm=worker_handles(input_name,output_name)
    try:
        shared = np.ndarray((2,n_symbols,64),np.dtype(input_dtype),input_shm.buf)
        packet=shared[0];iq=shared[1]
        packet.flags.writeable = False
        iq.flags.writeable=False
        output = np.ndarray((n_symbols - 3, 2, 52), np.float64, output_shm.buf)
        cnn_receiver=None
        if getattr(bridge,'_cnn_live_pending',False):
            from cnn_live.bootstrap import prepare_bridge
            if signal_identity is None:raise RuntimeError('Packet sizing identity is missing')
            cnn_receiver=prepare_bridge(bridge,iq,signal_identity[0])
        result = bridge.process_raw_packet(
            [packet[index] for index in range(n_symbols)],
            skip_training=True, packet_id=packet_id,
            signal_identity=signal_identity,
            channel_symbols_64=[packet[index] for index in range(n_symbols)],
            channel_overlay_active=overlay_active,
            pilot_lane_output_buffer=output,
        )
        if result is not None and cnn_receiver is not None:
            from cnn_live.bootstrap import receipt
            result.lsig_diagnostics=dict(result.lsig_diagnostics or {},cnn_live=receipt(cnn_receiver))
        fec = None
        if result is not None and expected_psdu is not None:
            from backend.controller import (
                _fec_decode_summary, _apply_lsig_fec_erasure,
            )
            fec = _fec_decode_summary(
                result.ai_hard_bytes, result.encoding, result.frame_bytes,
                expected_psdu, result.ai_soft_bits,
            )
            fec["l_sig_identity"] = result.bong_lsig_identity
            fec["l_sig_valid"] = result.bong_lsig_valid
            if result.bong_lsig_valid is False:
                _apply_lsig_fec_erasure(fec)
        done_perf = time.perf_counter()
        done_wall = time.time()
        diagnostic_fec = None
        if (result is not None and expected_psdu is not None
                and result.ltf_only_hard_bytes is not None):
            diagnostic_fec = _fec_decode_summary(
                result.ltf_only_hard_bytes, result.encoding,
                result.frame_bytes, expected_psdu, result.ltf_only_soft_bits,
            )
        return (packet_id, result, fec, done_perf, done_wall,
                (done_perf - started) * 1000.0, diagnostic_fec)
    finally:
        if 'cnn_receiver' in locals() and cnn_receiver is not None:
            from cnn_live.bootstrap import release_views
            release_views(cnn_receiver)
        # Mappings live until worker shutdown; parent alone owns their lifetime.


@dataclass
class ParallelPilotResult:
    bong: AiResult | None
    sgd: AiResult | None
    bong_equalized_52: np.ndarray
    sgd_equalized_52: np.ndarray
    input_copy_ms: float
    join_ms: float
    bong_fec: dict | None
    sgd_fec: dict | None
    bong_done_perf: float
    sgd_done_perf: float
    bong_done_wall: float
    sgd_done_wall: float
    bong_service_ms: float
    sgd_service_ms: float
    ltf_only_fec: dict | None = None


class ParallelPilotReceiver:
    """Own two FIFO process lanes; one in-flight packet per caller."""

    def __init__(self, model_key: str, run_folder=None):
        self.run_folder=Path(run_folder) if run_folder is not None else None
        self._packet_buffers=SharedPacketPool()
        # One dispatcher preserves packet order while the parent reports the
        # previous packet. At most one lookahead is submitted by the controller.
        self._dispatcher = ThreadPoolExecutor(max_workers=1)
        self._pools = {
            lane: ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_numpy_lane, initargs=(model_key,lane,cpu,self._packet_buffers.descriptors()),
            )
            for lane, cpu in (("bong", cpu_plan()["bong"]), ("sgd", cpu_plan()["sgd"]))
        }
        self._slots = {lane: multiprocessing.BoundedSemaphore(2)
                       for lane in self._pools}
        try:
            ready = {lane: pool.submit(_lane_identity)
                     for lane, pool in self._pools.items()}
            self.worker_placement={lane:future.result(timeout=30.0) for lane,future in ready.items()}
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._dispatcher.shutdown(wait=True, cancel_futures=True)
        for pool in self._pools.values():
            pool.shutdown(wait=True, cancel_futures=True)
        self._packet_buffers.close()

    def submit_packet(self, *args, **kwargs):
        submitted = threading.Event()
        future = self._dispatcher.submit(
            self.process_packet, *args, _submitted_event=submitted, **kwargs,
        )
        future.add_done_callback(lambda _: submitted.set())
        if not submitted.wait(timeout=30.0):
            raise TimeoutError("Pilot packet submission timed out")
        return future

    def process_packet(self, packet_id: int, generation: int,
                       symbols_64: list[np.ndarray],
                       signal_identity: tuple[int, int] | None,
                       overlay_active: bool,
                       expected_psdu: bytes | None = None,
                       _submitted_event=None,iq_windows=None) -> ParallelPilotResult:
        n_symbols = len(symbols_64)
        if n_symbols < 4:
            raise ValueError("Pilot packet must contain LTF, L-SIG, and DATA")
        copy_started = time.perf_counter()
        packet = np.ascontiguousarray(np.stack(symbols_64))
        if packet.shape != (n_symbols, 64) or not np.issubdtype(
            packet.dtype, np.complexfloating,
        ):
            raise ValueError("Pilot input must contain 64-bin complex FFT symbols")
        from cnn_live.transport import validate_windows
        iq_windows=validate_windows(iq_windows,n_symbols)
        output_bytes = (n_symbols - 3) * 2 * 52 * np.dtype(np.float64).itemsize
        input_shm = None
        output_shm = {}
        futures = {}
        acquired = []
        lease=None
        try:
            slot,token=self._packet_buffers.acquire(packet_id,generation,n_symbols,packet.dtype.itemsize)
            lease=(slot,token)
            input_shm=slot.input;output_shm=slot.output
            shared=np.ndarray((2,n_symbols,64),packet.dtype,input_shm.buf)
            shared[0]=packet;shared[1]=iq_windows
            copy_ms = (time.perf_counter() - copy_started) * 1000.0
            for lane, pool in self._pools.items():
                if not self._slots[lane].acquire(timeout=1.0):
                    raise RuntimeError(f"{lane} pilot queue is full")
                acquired.append(lane)
                futures[lane] = pool.submit(
                    _process_lane, packet_id, generation, input_shm.name,
                    output_shm[lane].name, n_symbols, packet.dtype.str,
                    signal_identity,
                    overlay_active, expected_psdu,
                )
            joined = time.perf_counter()
            if _submitted_event is not None:
                _submitted_event.set()
            results = {}
            for lane, future in futures.items():
                completed_id, result, fec, done_perf, done_wall, service_ms, diagnostic_fec = (
                    future.result(timeout=30.0)
                )
                if completed_id != packet_id:
                    raise RuntimeError(f"{lane} pilot packet ID mismatch")
                results[lane] = (result, fec, done_perf, done_wall, service_ms, diagnostic_fec)
            join_ms = (time.perf_counter() - joined) * 1000.0
            if self.run_folder is not None:
                entry=dict(packet_id=packet_id,generation=generation,lanes={
                    lane:dict(receipt=(record[0].lsig_diagnostics or {}).get('cnn_live') if record[0] is not None else None,
                              fec={k:v for k,v in (record[1] or {}).items() if k!='decoded_psdu'},service_ms=record[4])
                    for lane,record in results.items()})
                with (self.run_folder/'matched_cnn.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(entry)+'\n')
            return ParallelPilotResult(
                bong=results["bong"][0], sgd=results["sgd"][0],
                bong_equalized_52=np.ndarray(
                    (n_symbols - 3, 2, 52), np.float64,
                    output_shm["bong"].buf,
                ).copy(),
                sgd_equalized_52=np.ndarray(
                    (n_symbols - 3, 2, 52), np.float64,
                    output_shm["sgd"].buf,
                ).copy(),
                input_copy_ms=copy_ms, join_ms=join_ms,
                bong_fec=results["bong"][1],
                sgd_fec=results["sgd"][1],
                bong_done_perf=results["bong"][2],
                sgd_done_perf=results["sgd"][2],
                bong_done_wall=results["bong"][3],
                sgd_done_wall=results["sgd"][3],
                bong_service_ms=results["bong"][4],
                sgd_service_ms=results["sgd"][4],
                ltf_only_fec=results["bong"][5],
            )
        finally:
            for future in futures.values():
                if not future.done():
                    future.cancel()
                    try:
                        future.result(timeout=30.0)
                    except Exception:
                        pass
            for lane in acquired:
                self._slots[lane].release()
            if lease is not None:
                safe=all(f.done() for f in futures.values())
                self._packet_buffers.release(*lease,safe=safe)
                if not safe:
                    # A timed-out job must lose access before close can free its slot.
                    for pool in self._pools.values():pool.terminate_workers()

"""Choose non-overlapping SDR worker CPUs from Windows' actual topology."""
from functools import lru_cache
import os


def windows_cores():
    if os.name != "nt":
        return []
    import ctypes
    import struct
    kernel = ctypes.windll.kernel32
    size = ctypes.c_ulong()
    kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
    if not size.value:
        return []
    buffer = ctypes.create_string_buffer(size.value)
    if not kernel.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(size)):
        return []
    raw, offset, cores = buffer.raw, 0, []
    while offset < size.value:
        _, length = struct.unpack_from("II", raw, offset)
        if length < 48 or offset + length > size.value:
            return []
        efficiency = raw[offset + 9]
        groups = struct.unpack_from("H", raw, offset + 30)[0]
        # Our SDR affinity API uses a single processor group. Fall back rather
        # than assigning a CPU from a different group to the wrong mask.
        if groups != 1 or struct.unpack_from("H", raw, offset + 40)[0] != 0:
            return []
        mask = struct.unpack_from("Q", raw, offset + 32)[0]
        cpus = [i for i in range(min(os.cpu_count() or 1, 64)) if mask & (1 << i)]
        if cpus:
            cores.append((efficiency, cpus))
        offset += length
    return cores




@lru_cache(maxsize=1)
def cpu_plan():
    cores=windows_cores()
    reserved={4,5,6,7,8}
    available=sorted([(eff,cpus) for eff,cpus in cores if not set(cpus)&reserved],key=lambda x:(-x[0],x[1][0]))
    roles=('bong','sgd','parent','ls','rx_sync','rx_post','channel')
    if len(available)<len(roles):
        available=sorted(cores,key=lambda x:(-x[0],x[1][0]))
    if len(available)<len(roles):raise RuntimeError('Matched three-method comparison needs seven independent physical CPU cores')
    plan={role:cpus[0] for role,(_,cpus) in zip(roles,available)}
    for role in roles:
        key='WIFI_HOST_CHANNEL_CPU' if role=='channel' else 'WIFI_CPU_'+role.upper()
        plan[role]=int(os.environ.get(key,plan[role]))
    groups=[]
    for role,cpu in plan.items():
        matches=[i for i,(_,cpus) in enumerate(cores) if cpu in cpus]
        if not matches:raise RuntimeError('CPU assignment outside topology: '+role)
        groups.append(matches[0])
    if len(groups)!=len(set(groups)):raise RuntimeError('Live receiver roles share a physical CPU core')
    return plan


def pin_process(cpus):
    import psutil
    process=psutil.Process();process.cpu_affinity(list(cpus))
    actual=process.cpu_affinity()
    if set(actual)!=set(cpus):raise RuntimeError('CPU affinity was not applied')
    return dict(pid=process.pid,cpus=actual)


def pin_thread(cpu):
    if os.name!='nt':return
    import ctypes
    kernel=ctypes.windll.kernel32
    kernel.GetCurrentThread.restype=ctypes.c_void_p
    kernel.SetThreadAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    kernel.SetThreadAffinityMask.restype=ctypes.c_size_t
    if not kernel.SetThreadAffinityMask(kernel.GetCurrentThread(),1<<cpu):
        raise RuntimeError('Thread CPU affinity failed for CPU '+str(cpu))

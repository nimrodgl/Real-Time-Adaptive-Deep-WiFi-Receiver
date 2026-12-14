# SPDX-License-Identifier: MIT
def install():
    from activation import activate
    activate()
    import backend.parallel_pilot as retained
    from optimized_parallel import ParallelPilotReceiver
    retained.ParallelPilotReceiver = ParallelPilotReceiver

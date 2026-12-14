"""Optional exact post-overlay input journal for reproducible receiver ablations."""
import json
import numpy as np


def append_packet(folder,packet_id,generation,symbols,signal_identity,overlay_active):
    array=np.asarray(symbols)
    if array.ndim!=2 or array.shape[1]!=64 or not np.iscomplexobj(array):
        raise ValueError('Invalid refinement input layout')
    with (folder/'refinement_inputs.npy').open('ab') as stream:
        offset=stream.tell()
        np.save(stream,array,allow_pickle=False)
    with (folder/'refinement_inputs.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(dict(packet_id=int(packet_id),generation=int(generation),offset=offset,
            signal_identity=signal_identity,overlay_active=bool(overlay_active)))+'\n')

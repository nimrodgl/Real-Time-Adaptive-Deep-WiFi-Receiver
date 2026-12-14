"""Verify bundled ARM source/binary or rebuild with an external ARM sysroot."""
from pathlib import Path
import argparse,hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1];RECORD=ROOT/'release/arm/pluto/host_iq_build.json'
def verify():
    record=json.loads(RECORD.read_text())
    for name,digest in record['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('ARM build/source mismatch: '+name)
    return record
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true')
    p.add_argument('--cc',default='arm-linux-gnueabihf-gcc');p.add_argument('--sysroot',type=Path)
    p.add_argument('--include',type=Path,action='append',default=[]);p.add_argument('--lib-dir',type=Path,action='append',default=[]);a=p.parse_args()
    if a.check:verify();print('ARM_SOURCE_AND_BINARY_VERIFIED');return
    source=ROOT/'edge_rx/arm';binary=ROOT/'release/arm/pluto/edge_rx_daemon'
    cmd=[a.cc,'-O3','-std=c11','-Wall','-Wextra','-Werror','-s']
    if a.sysroot:cmd+=['--sysroot='+str(a.sysroot.resolve())]
    cmd+=['-I'+str(i.resolve()) for i in a.include]+['-L'+str(i.resolve()) for i in a.lib_dir]
    cmd += [str(source/'edge_rx_daemon.c'),str(source/'wifi_lsig.c'),'-Wl,--allow-shlib-undefined','-liio','-lm','-pthread','-o',str(binary)]
    subprocess.run(cmd,check=True)
    paths=[binary,*[source/n for n in ['edge_rx_daemon.c','wifi_lsig.c','wifi_lsig.h','protocol.h','capture_queue.h']]]
    record=dict(lsig_decoder='soft_viterbi',scope='Physical IQ and soft L-SIG gate; HOST owns channel/AWGN and DATA FFT/FEC',sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    RECORD.write_text(json.dumps(record,indent=2)+'\n');verify();print('ARM_BUILD_OK')
if __name__=='__main__':main()

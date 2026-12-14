# SPDX-License-Identifier: MIT
"""Check the installed receiver dependencies without opening the radio."""
import importlib
import importlib.metadata
import json
import sys


def check_native_iio():
    """Resolve/load the external 0.x ABI without creating any radio context."""
    import ctypes
    import os
    from pathlib import Path
    from python_radio.native_iio import library_path
    path=library_path()
    directory=os.add_dll_directory(str(Path(path).parent)) if os.name=='nt' and Path(path).is_absolute() else None
    try:
        library=ctypes.CDLL(path,use_errno=True,use_last_error=True)
        symbols=('iio_create_context_from_uri','iio_context_destroy','iio_context_set_timeout',
            'iio_context_find_device','iio_device_find_channel','iio_channel_attr_write',
            'iio_channel_enable','iio_channel_disable','iio_device_create_buffer',
            'iio_buffer_destroy','iio_buffer_start','iio_buffer_end','iio_buffer_step',
            'iio_buffer_push','iio_buffer_refill')
        missing=[name for name in symbols if not hasattr(library,name)]
        if missing:raise RuntimeError('Native libiio 0.x ABI symbols missing: '+', '.join(missing))
        return dict(passed=True,ABI='libiio 0.x',required_symbols=len(symbols),radio_context_created=False)
    finally:
        if directory is not None:directory.close()

def check():
    for module in ('PyQt5.QtWidgets', 'numpy', 'scipy', 'matplotlib', 'pyqtgraph', 'zmq', 'paramiko', 'psutil'):
        importlib.import_module(module)
    packages = ('numpy', 'scipy', 'matplotlib', 'PyQt5', 'pyqtgraph', 'pyzmq', 'paramiko', 'psutil')
    native=check_native_iio()
    return dict(passed=True, interpreter=sys.executable, python=sys.version,native_iio=native,
                packages={name: importlib.metadata.version(name) for name in packages})

if __name__ == '__main__':
    print(json.dumps(check(), indent=2))

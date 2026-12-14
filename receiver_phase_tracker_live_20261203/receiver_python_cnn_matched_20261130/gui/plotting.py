"""Load dashboard plotting without the unused optional HDF5 native plugin."""
import importlib
import sys

# PyQtGraph's MetaArray eagerly imports h5py even for ordinary on-screen
# plots. That native import can stall in the receiver's Windows environment.
# No dashboard uses MetaArray HDF5 persistence. Block only that optional import
# while PyQtGraph initializes; restore normal h5py imports immediately after.
_blocked_hdf5 = 'h5py' not in sys.modules
if _blocked_hdf5:
    sys.modules['h5py'] = None
try:
    pg = importlib.import_module('pyqtgraph')
finally:
    if _blocked_hdf5:
        sys.modules.pop('h5py', None)

"""Recompute reference thresholds and figures without radio or original raw captures."""
import importlib.util
from pathlib import Path
from verify import check_thresholds

ROOT=Path(__file__).resolve().parent


def main():
    count=check_thresholds()
    spec=importlib.util.spec_from_file_location('paper_figures',ROOT/'figures.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DATA=ROOT/'results/reference/measurements.csv'
    module.FIGS=ROOT/'generated/figures'
    module.FIGS.mkdir(parents=True,exist_ok=True)
    module.main()
    print('THRESHOLDS_VERIFIED',count,'FIGURES',module.FIGS,'RF_NOT_STARTED')


if __name__=='__main__':main()

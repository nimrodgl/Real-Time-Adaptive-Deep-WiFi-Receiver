# SPDX-License-Identifier: MIT
"""Regenerate BER and BLER figures from the saved measurements.

Three lines per panel (LS-MMSE solid blue, CNN-BONG dashed red, CNN-SGD dotted orange), legend on top,
equal-seed mean of the five seeds at every configured SNR point measured by all five seeds, plotted at the
mean measured active-carrier SNR (no interpolation); exact zeros are drawn at a display floor.
Data: experiments/residual_bong_sdr_20261204/reports/five_seed_sdr/measurements.csv
Writes figs/ng_ber_curves.{pdf,png} and figs/ng_bler_curves.{pdf,png}.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results/reference/measurements.csv'
FIGS = ROOT / 'generated/figures'
SEEDS = range(98821, 98826)
MODES = [('bpsk_1_2', 'BPSK'), ('qpsk_1_2', 'QPSK'), ('qam16_1_2', '16-QAM'), ('qam64_2_3', '64-QAM')]
STYLES = [('LS', 'LS-MMSE', '-', '#2686d8'), ('BONG', 'CNN-BONG', '--', '#e34c3d'), ('SGD', 'CNN-SGD', ':', '#ee9200')]
FLOOR = {'RF_BLER': 1e-4, 'pre_viterbi_BER': 1e-5}


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = list(csv.DictReader(DATA.open(encoding='utf8')))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})
    for metric, stem, ylabel, ylim in [('pre_viterbi_BER', 'ng_ber_curves', 'Pre-Viterbi coded-bit BER', (1e-3, .3)),
                                       ('RF_BLER', 'ng_bler_curves', 'RF-slot BLER', (1e-4, .6))]:
        fig, axes = plt.subplots(1, 4, figsize=(13.7, 3.25), sharey=True)
        for ax, (mode, label) in zip(axes, MODES):
            groups = [[r for r in rows if r['modulation'] == mode and int(float(r['seed'])) == s] for s in SEEDS]
            assert all(groups), mode
            points = {}
            for seed_rows in groups:
                for r in seed_rows:
                    points.setdefault(float(r['requested_active_esn0_db']), []).append(r)
            points = [v for k, v in sorted(points.items()) if len(v) == len(SEEDS)]
            x = np.array([np.mean([float(r['primary_active_esn0_db']) for r in v]) for v in points])
            points = [points[i] for i in np.argsort(x)]; x = np.sort(x)
            for method, legend, style, color in STYLES:
                key = method + ('_pre_viterbi_BER' if metric == 'pre_viterbi_BER' else '_RF_BLER')
                y = np.array([np.mean([float(r[key]) for r in v]) for v in points])
                ax.semilogy(x, np.maximum(y, FLOOR[metric]), ls=style, color=color, lw=1.8, marker='o', markersize=2.6)
            ax.text(.03, .97, 'Mean of 5 seeds', transform=ax.transAxes, va='top', fontsize=8, color='#555555')
            if metric == 'RF_BLER':
                for level in (.05, .1):
                    ax.axhline(level, color='#777777', alpha=.45, lw=.7)
            ax.set_ylim(*ylim)
            ax.set_title(label, fontsize=11)
            ax.set_xlabel('Mean active-carrier SNR (dB)', fontsize=11)
            ax.grid(which='major', color='#777777', alpha=.25)
        axes[0].set_ylabel(ylabel, fontsize=11)
        fig.legend(handles=[Line2D([0], [0], color=c, ls=s, lw=2, label=l) for _, l, s, c in STYLES],
                   loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.03), frameon=False, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .92))
        for ext in ('pdf', 'png'):
            fig.savefig(FIGS / f'{stem}.{ext}', dpi=220, bbox_inches='tight')
        plt.close(fig)
    print('FIGS_V07_WRITTEN')


if __name__ == '__main__':
    main()

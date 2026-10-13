"""All frozen amplitude-width results, without selecting a width."""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'out_glitch_regression_20261013/released'
LABELS = {'released_o2_gengli': 'Released O2 VAE5', 'released_o3_pca8': 'Cached O3 VAE5',
          'new_global_original': 'New global bank', 'new_local_original': 'New local bank',
          'old_grouped_pca8_reconstruction': 'Earlier grouped PCA8',
          'old_grouped_vae5_reconstruction': 'Earlier grouped VAE5'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source = OUT / 'amplitude_width_acceptance.csv'
    with source.open() as f:
        rows = list(csv.DictReader(f))
    widths = [1., 10., 100., 1000.]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    panels = [('observed_blip', -1., 25, 'Historical real blips'),
              ('glitch', 20., 128, 'Artificial pulse, SNR 20'),
              ('signal', 6., 128, 'CCSN, SNR 6')]
    for model, label in LABELS.items():
        for ax, (kind, snr, total, title) in zip(axes, panels):
            selected = {float(r['width_multiplier']): r for r in rows if r['glitch_model'] == model and
                        r['kind'] == kind and float(r['nominal_snr']) == snr}
            values = [int(selected[w]['accepted_as_signal']) for w in widths]
            ax.plot(widths, values, marker='o', linewidth=1.8, label=label)
            ax.set(xscale='log', xticks=widths, xlabel='Shared amplitude width / original width',
                   title=title, ylabel=f'Accepted as signal / {total}')
            ax.set_ylim((-0.5, 25.8) if total == 25 else (60, 130))
            ax.set_xticklabels(['1', '10', '100', '1,000'])
            ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, .02))
    fig.suptitle('Amplitude width alone does not recover the earlier released model', fontsize=14)
    fig.text(.5, .16, 'Fixed finite banks; same width for signal and glitch; separate 10% Gaussian-noise calibration.\n'
             'Reused development observations. This does not replicate historical continuous-VAE evidence.',
             ha='center', fontsize=9, color='#444444')
    fig.tight_layout(rect=[0, .23, 1, .94])
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / ('amplitude_widths.' + extension), dpi=180)
    plt.close(fig)
    (OUT / 'amplitude_width_display.json').write_text(json.dumps(dict(
        source_sha256=sha(__file__), acceptance_sha256=sha(source), widths=widths,
        displayed_models=LABELS, outputs={name: sha(OUT / name) for name in ('amplitude_widths.png', 'amplitude_widths.pdf')},
        scope='All fixed width outcomes displayed; no selection, new fits or calibration changes'), indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    main()

"""Scalar summaries and figures; never load waveform/checkpoint arrays."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out_wgd_training_20261013'
HERE = Path(__file__).resolve().parent
ROLE = 'evidence_validation'
VARIANTS = ('time_dense', 'meyer_dense', 'gaussian_dense', 'gaussian_local', 'compact_time')
LABELS = dict(time_dense='Time dense', meyer_dense='Meyer dense', gaussian_dense='Gaussian dense',
              gaussian_local='Gaussian local', compact_time='Compact time')
COLORS = dict(zip(VARIANTS, ('#4c78a8', '#59a14f', '#f28e2b', '#b279a2', '#76b7b2')))

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def csv_write(path, records):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)

def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
                     + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])

def main():
    recon = read(OUT / 'reconstruction_summary.json')
    completion = read(OUT / 'scoring/completion.json')
    freeze = read(OUT / 'models_frozen.json')
    if len(freeze['fits']) != 60 or completion['method_count'] != 72:
        raise ValueError('Incomplete predeclared matrix')
    groups = [g for g in recon['seed_groups'] if g['role'] == ROLE]
    rows = [g for g in recon['rows'] if g['role'] == ROLE]
    if len(rows) != 72 or len(groups) != 20:
        raise ValueError('Incomplete heldout scalar assessment')
    scoring = {}
    costs = []
    draw_hashes = {}
    for entry in completion['methods']:
        p = OUT / 'scoring' / entry['method'] / 'result.json'
        if sha(p) != entry['result_sha256']:
            raise ValueError('Completed score hash differs')
        r = read(p); scoring[r['method']] = r
        if r['draw_count'] != 65536:
            raise ValueError('Scoring draw budget changed')
        draw_hashes.setdefault(r['dimension'], set()).add(r['latent_draw_sha256'])
        payload = (r.get('decoder_float32_payload_bytes', 0) + r.get('stored_source_mean_scale_float32_bytes', 0)
                   + r.get('basis_mean_scale_float32_payload_bytes', 0) + r['training_bank_latent_float32_bytes'])
        deployed = r['actual_decoder_archive_bytes'] + r['actual_latent_archive_bytes'] + r['mandatory_configuration_file_bytes']
        for c in r['contexts']:
            for timing in (c['direct'], c['optimized']):
                if (timing['draws'], timing['chunk'], timing['warm_repeats']) != (65536, 256, 3):
                    raise ValueError('Scoring timing design changed')
            costs.append(dict(method=r['method'], dimension=r['dimension'], context=c['name'],
                mandatory_array_payload_bytes=payload, bank_and_configuration_archive_bytes=deployed,
                optional_local_source_map_float32_bytes=r.get('optional_local_source_map_float32_bytes', 0),
                optional_local_source_map_archive_bytes=r.get('optional_local_source_map_archive_bytes', 0),
                optional_source_basis_float32_bytes=405 * 2048 * 4,
                optional_measurement_float32_bytes=c['measurement']['optional_measurement_operator_float32_bytes'],
                optional_score_cache_float32_bytes=c['optional_cache']['optional_score_cache_float32_bytes'],
                optional_score_cache_archive_bytes=c['optional_score_cache_archive_bytes'],
                geometry_setup_seconds=c['measurement']['setup_seconds'],
                deployment_setup_seconds=r['deployment_setup_seconds'],
                score_cache_setup_seconds=c['optional_cache']['setup_seconds'],
                direct_warm_seconds=c['direct']['median_warm_complete_pass_seconds'],
                optimized_warm_seconds=c['optimized']['median_warm_complete_pass_seconds'],
                direct_compile_plus_first_pass_seconds=c['direct']['compile_plus_first_complete_pass_seconds'],
                optimized_compile_plus_first_pass_seconds=c['optimized']['compile_plus_first_complete_pass_seconds'],
                float32_score_max_absolute_difference=c['float32_score_max_absolute_difference'],
                float64_control_max_absolute_difference=c['float64_independent_control']['max_absolute_score_difference'],
                numerical_parity_passed=c['float32_score_parity_passed'] and c['float64_independent_control']['passed'],
                training_bank_score_p90_abs_change=c['static_training_bank']['p90_absolute_score_difference']))
    if any(len(values) != 1 for values in draw_hashes.values()):
        raise ValueError('Same-dimensional methods used different scoring draws')
    csv_write(OUT / 'costs.csv', costs)
    group_rows = []
    for g in groups:
        record = {k:g[k] for k in ('variant', 'dimension', 'beta', 'role')}
        for name, metric in g['metrics'].items():
            for stat in ('median_of_seed_medians', 'seed_median_min', 'seed_median_max'):
                record[name + '_' + stat] = metric[stat]
        group_rows.append(record)
    csv_write(OUT / 'group_reconstruction.csv', group_rows)
    pca = [r for r in rows if r['method'].startswith('pca_')]
    fit_records = [read(OUT / 'models' / entry['method'] / 'fit.json') for entry in freeze['fits']]
    by_method = {r['method']:r for r in rows}
    beta_wins = {}
    for metric in ('hybrid_relative_residual', 'reference_absolute_mismatch', 'physical_relative_residual'):
        pairs = [r for r in rows if r['seed'] is not None and r['beta'] == 0]
        beta_wins[metric] = dict(beta1_lower_median_pairs=sum(
            by_method[r['method'].replace('beta0', 'beta1')]['metrics'][metric]['median'] < r['metrics'][metric]['median'] for r in pairs),
            pairs=len(pairs))
    summary = dict(scope='Historically exposed development CCSN compression; synthetic fixed-amplitude scoring only',
        number_of_fits=60, number_of_pca_controls=12, development_sources=194,
        group_rows=groups, pca_rows=pca,
        beta_pair_development_comparison=beta_wins,
        selected_update_min=min(r['selected_update'] for r in fit_records),
        selected_update_max=max(r['selected_update'] for r in fit_records),
        selected_at_budget_count=sum(r['selected_update'] == 8000 for r in fit_records),
        sum_of_individual_fit_wall_seconds=sum(r['training_seconds'] for r in fit_records),
        fit_timing_note='Sum of parallel fit wall times; neither CPU seconds nor total elapsed study time',
        all_score_parity_passed=completion['all_numerical_parity_passed'],
        maximum_float32_score_difference=max(r['float32_score_max_absolute_difference'] for r in costs),
        maximum_float64_score_difference=max(r['float64_control_max_absolute_difference'] for r in costs),
        metric_definition='0.5 summed hybrid SSE plus beta total KL; G=trace-normalized PSD band quadratic+0.05I',
        no_evidence_or_search_sensitivity_claim=True)
    write(OUT / 'summary.json', summary)
    figures = OUT / 'figures'; figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'savefig.dpi':160, 'figure.constrained_layout.use':True})
    # All seeds and both beta values remain visible; no favourable heldout selection.
    keys = ('hybrid_relative_residual', 'physical_relative_residual', 'reference_absolute_mismatch')
    titles = ('Hybrid squared residual / energy', 'Complete squared residual / energy', 'PSD-weighted overlap mismatch')
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for di, d in enumerate((4, 8)):
        for ki, key in enumerate(keys):
            ax = axes[di, ki]
            for vi, variant in enumerate(VARIANTS):
                for beta, marker, offset in ((0, 'o', -.12), (1, '^', .12)):
                    selected = [r for r in rows if r.get('variant') == variant and r['dimension'] == d and r['beta'] == beta]
                    ys = [r['metrics'][key]['median'] for r in selected]
                    ax.scatter(np.arange(len(ys)) * .035 + vi + offset, ys,
                               marker=marker, color=COLORS[variant], s=30, label=f'beta {beta}' if vi == 0 else None)
            for rank, style in ((4, ':'), (8, '--'), (16, '-.'), (32, '-')):
                value = next(r['metrics'][key]['median'] for r in pca if r['method'] == f'pca_hybrid{rank}')
                ax.axhline(value, color='.35', linestyle=style, linewidth=1, label=f'PCA{rank}')
            ax.set_yscale('log'); ax.set_title(f'Latent {d}: {titles[ki]}')
            ax.set_xticks(range(5), [LABELS[x] for x in VARIANTS], rotation=30, ha='right')
            ax.grid(axis='y', alpha=.2)
            if di == 0 and ki == 0: ax.legend(fontsize=8, ncol=2)
    fig.suptitle('194 development waveforms: each marker is one seed median; both beta values retained')
    fig.savefig(figures / 'reconstruction.png'); plt.close(fig)
    # Fair deployed bytes versus reconstruction and scoring; mark shared local map separately.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9))
    for variant in VARIANTS:
        selected = [r for r in rows if r.get('variant') == variant and r['dimension'] == 8 and r['beta'] == 1]
        for i, r in enumerate(selected):
            cost = next(c for c in costs if c['method'] == r['method'] and c['context'] == 'reference_delay0')
            kw = dict(color=COLORS[variant], label=LABELS[variant] if i == 0 else None)
            y = r['metrics']['reference_absolute_mismatch']['median']
            axes[0].scatter(cost['bank_and_configuration_archive_bytes'] / 1000, y, **kw)
            if variant == 'gaussian_local':
                cached_kb = (cost['bank_and_configuration_archive_bytes'] + cost['optional_local_source_map_archive_bytes']) / 1000
                axes[0].scatter(cached_kb, y, facecolors='none', edgecolors=COLORS[variant], s=45,
                                label='Local + projection cache' if i == 0 else None)
            axes[1].scatter(cost['optimized_warm_seconds'], y, **kw)
            axes[2].scatter(cost['direct_warm_seconds'], cost['optimized_warm_seconds'], **kw)
    for r in pca:
        if not r['method'].startswith('pca_hybrid'): continue
        cost = next(c for c in costs if c['method'] == r['method'] and c['context'] == 'reference_delay0')
        y = r['metrics']['reference_absolute_mismatch']['median']
        axes[0].scatter(cost['bank_and_configuration_archive_bytes'] / 1000, y, color='black', marker='x')
        axes[0].annotate(f"PCA{r['dimension']}", (cost['bank_and_configuration_archive_bytes'] / 1000, y), xytext=(4, 3), textcoords='offset points', fontsize=8)
        axes[1].scatter(cost['optimized_warm_seconds'], y, color='black', marker='x')
        axes[1].annotate(f"PCA{r['dimension']}", (cost['optimized_warm_seconds'], y), xytext=(4, 3), textcoords='offset points', fontsize=8)
        axes[2].scatter(cost['direct_warm_seconds'], cost['optimized_warm_seconds'], color='black', marker='x')
    axes[0].set_xlabel('1,065-template bank + decoder + config (kB)\nHollow local points add the 3.3 MB projection cache')
    axes[1].set_xlabel('Cached seconds / 65,536 draws\nLocal: source Gram; dense/PCA: hidden quadratic')
    axes[2].set_xlabel('Direct source scoring seconds / 65,536 draws')
    axes[0].set_ylabel('Development median PSD overlap mismatch'); axes[1].set_ylabel('Development median PSD overlap mismatch')
    axes[2].set_ylabel('Optimized scoring seconds / 65,536 draws')
    for ax in axes:
        ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Beta1 / latent8 VAE seeds versus exact hybrid PCA: fidelity, storage and scoring')
    fig.savefig(figures / 'cost_fidelity.png'); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for variant in VARIANTS:
        for entry in fit_records:
            if entry['variant'] != variant or entry['dimension'] != 8 or entry['beta'] != 1:continue
            with (OUT / 'models' / entry['method'] / 'history.csv').open() as f:
                history = list(csv.DictReader(f))
            axes[0].plot([int(r['update']) for r in history], [float(r['checkpoint_validation_sse']) for r in history], color=COLORS[variant], alpha=.65, label=LABELS[variant] if entry['seed'] == 0 else None)
            axes[1].scatter(VARIANTS.index(variant) + .04 * entry['seed'], entry['selected_update'], color=COLORS[variant])
    axes[0].set_xlabel('Adam updates'); axes[0].set_ylabel('177-source hybrid checkpoint-validation SSE'); axes[0].legend(fontsize=8)
    axes[1].set_xticks(range(5), [LABELS[v] for v in VARIANTS], rotation=25, ha='right'); axes[1].set_ylabel('Selected update'); axes[1].set_ylim(0, 8500)
    fig.suptitle('Fixed 8,000-update budget; checkpoint chosen before development assessment')
    fig.savefig(figures / 'learning.png'); plt.close(fig)
    # Markdown tables are source-derived drafts for the concise wiki page.
    table_rows = []
    for g in groups:
        if g['dimension'] != 8 or g['beta'] != 1:continue
        methods = g['methods']; cr = [c for c in costs if c['method'] in methods and c['context'] == 'reference_delay0']
        m = g['metrics']['reference_absolute_mismatch']
        table_rows.append([LABELS[g['variant']], f"{m['median_of_seed_medians']:.5g} ({m['seed_median_min']:.5g}–{m['seed_median_max']:.5g})",
            f"{g['metrics']['physical_relative_residual']['median_of_seed_medians']:.5g}",
            f"{np.median([c['bank_and_configuration_archive_bytes'] for c in cr])/1000:.1f}",
            f"{np.median([c['optional_local_source_map_float32_bytes'] for c in cr])/1e6:.2f}",
            f"{np.median([c['optimized_warm_seconds'] for c in cr]):.4g}"])
    for r in pca:
        if not r['method'].startswith('pca_hybrid'):continue
        c = next(c for c in costs if c['method'] == r['method'] and c['context'] == 'reference_delay0')
        table_rows.append([f"PCA{r['dimension']}", f"{r['metrics']['reference_absolute_mismatch']['median']:.5g}",
            f"{r['metrics']['physical_relative_residual']['median']:.5g}",
            f"{c['bank_and_configuration_archive_bytes']/1000:.1f}", '0.00', f"{c['optimized_warm_seconds']:.4g}"])
    (OUT / 'tables.md').write_text(table(['Model (VAE beta1 / latent8)', 'PSD mismatch (seed range)', 'Physical residual', 'Bank kB', 'Extra map MB', 'Score s / 65,536'], table_rows) + '\n')
    pca_table = []
    for r in sorted(pca, key=lambda r:(r['variant'], r['dimension'])):
        m = r['metrics']
        pca_table.append([r['method'], f"{m['hybrid_relative_residual']['median']:.6g}",
            f"{m['physical_relative_residual']['median']:.6g}",
            f"{m['reference_absolute_mismatch']['median']:.6g}",
            f"{m['reference_absolute_mismatch']['p90']:.6g}",
            f"{m['secondary_absolute_mismatch']['median']:.6g}"])
    (OUT / 'pca_controls.md').write_text('# All exact training-only PCA controls\n\n'
        + table(['Control', 'Hybrid residual', 'Physical residual', 'Reference PSD mismatch',
                 'Reference mismatch p90', 'Secondary PSD mismatch'], pca_table) + '\n')
    all_groups = []
    for g in sorted(groups, key=lambda g:(g['variant'], g['dimension'], g['beta'])):
        m = g['metrics']['reference_absolute_mismatch']
        all_groups.append([LABELS[g['variant']], g['dimension'], g['beta'],
            f"{g['metrics']['hybrid_relative_residual']['median_of_seed_medians']:.6g}",
            f"{g['metrics']['physical_relative_residual']['median_of_seed_medians']:.6g}",
            f"{m['median_of_seed_medians']:.6g}", f"{m['seed_median_min']:.6g}–{m['seed_median_max']:.6g}"])
    (OUT / 'all_vae_groups.md').write_text('# All VAE development groups\n\n'
        + table(['Model', 'Dimension', 'Beta', 'Hybrid residual', 'Physical residual', 'PSD mismatch', 'Seed range'], all_groups) + '\n')
    write(OUT / 'report_manifest.json', dict(source_sha256={p.name:sha(p) for p in HERE.glob('*') if p.is_file()},
        scalar_sha256={p.name:sha(p) for p in (OUT / 'summary.json', OUT / 'costs.csv', OUT / 'group_reconstruction.csv', OUT / 'reconstruction_summary.json', OUT / 'metrics.csv')},
        figure_sha256={p.name:sha(p) for p in figures.glob('*.png')},
        freeze_sha256=sha(OUT / 'models_frozen.json'), scoring_completion_sha256=sha(OUT / 'scoring/completion.json')))
    print((OUT / 'tables.md').read_text(), flush=True)

if __name__ == '__main__': main()

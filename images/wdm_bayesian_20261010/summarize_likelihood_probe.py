"""Small scalar summary; keeps likelihood, evidence, odds and posterior distinct."""
import hashlib
import json
from pathlib import Path

import numpy as np

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'out_wdm_bayesian_20261010'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    report=json.loads((OUT/'likelihood_probe.json').read_text())
    band=json.loads((OUT/'band_rank_probe.json').read_text())
    exact_mean=exact_variance=exact_odds=0.
    approximations={}
    for case in report['cases']:
        for bank in case['finite_bank_evidence'].values():
            for method in ('time','exact_wdm','whiten_first_wdm'):
                exact_mean=max(exact_mean,float(np.max(abs(np.asarray(bank[method]['amplitude_posterior_mean_per_template'])-bank['fourier']['amplitude_posterior_mean_per_template']))))
                exact_variance=max(exact_variance,float(np.max(abs(np.asarray(bank[method]['amplitude_posterior_variance_per_template'])-bank['fourier']['amplitude_posterior_variance_per_template']))))
        odds=case['toy_chirplet_vs_blip_like_log_odds_equal_model_priors']
        exact_odds=max(exact_odds,max(abs(odds[m]-odds['fourier']) for m in ('time','exact_wdm','whiten_first_wdm')))
    for method in ('diagonal_exact_marginals','diagonal_channel_centres'):
        loglike=[];bf=[];odds=[];means=[];variances=[]
        for case in report['cases']:
            loglike.extend(values[method]['log_likelihood_difference_from_fourier'] for values in case['normalized_likelihood'].values())
            model_odds=case['toy_chirplet_vs_blip_like_log_odds_equal_model_priors']
            odds.append(model_odds[method]-model_odds['fourier'])
            for bank in case['finite_bank_evidence'].values():
                bf.append(bank[method]['log_bayes_factor_difference_from_fourier'])
                means.extend(np.asarray(bank[method]['amplitude_posterior_mean_per_template'])-bank['fourier']['amplitude_posterior_mean_per_template'])
                variances.extend(np.asarray(bank[method]['amplitude_posterior_variance_per_template'])-bank['fourier']['amplitude_posterior_variance_per_template'])
        approximations[method]=dict(normalized_log_likelihood_error_range=[min(loglike),max(loglike)],bank_log_bayes_factor_error_range=[min(bf),max(bf)],toy_bank_model_log_odds_error_range=[min(odds),max(odds)],conditional_amplitude_mean_max_error=float(np.max(abs(np.asarray(means)))),conditional_amplitude_variance_max_error=float(np.max(abs(np.asarray(variances)))))
    summary=dict(
        scope='Synthetic colored full-rank likelihood parity plus covariance/rank geometry of the frozen VAE band projection; no detector strain, waveform evaluation, training or search performance',numerical_passed=report['numerical_passed'] and band['numerical_passed'],
        exact=dict(normalized_log_likelihood_max_error=max(c['maximum_exact_likelihood_error'] for c in report['cases']),absolute_bank_log_evidence_max_error=max(c['maximum_exact_absolute_evidence_error'] for c in report['cases']),toy_bank_log_odds_max_error=exact_odds,conditional_amplitude_posterior_mean_max_error=exact_mean,conditional_amplitude_posterior_variance_max_error=exact_variance,data_gradient_max_error=max(c['exact_data_gradient_max_error'] for c in report['cases']),amplitude_time_gradient_max_error=max(c['exact_parameter_gradient_max_error'] for c in report['cases'])),
        diagonal_approximations=approximations,
        actual_wdm_vae_band=dict(active_feature_coordinates=band['selected_wdm_coordinates'],independent_real_rank=band['operator_rank'],constrained_directions=band['dependent_wdm_directions'],max_offdiagonal_correlation=band['maximum_absolute_offdiagonal_correlation'],true_expected_dd=band['exact_white_band_expected_dd'],diagonal_marginal_expected_dd=band['diagonal_exact_marginal_expected_dd'],training_distinction=band['training_distinction']),
        interpretation='Exact coordinate equivalence requires covariance and normalization, or fixed-covariance whitening with its Jacobian. Diagonal-WDM is a separate likelihood approximation; band-limited active coordinates need a retained-subspace measure. These synthetic banks do not prove CCSN/glitch discrimination or search gain.',
        hashes=dict(summary_code=sha(__file__),likelihood_probe=sha(OUT/'likelihood_probe.json'),band_rank_probe=sha(OUT/'band_rank_probe.json')),
    )
    (OUT/'likelihood_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()

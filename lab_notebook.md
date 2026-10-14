# VAE LnZ Ranking statistic

| Github | [https://github.com/starccato/starccato\_jax](https://github.com/starccato/starccato_jax) |
| :---- | :---- |
| **Paper PDF build**  | [https://starccato.github.io/lnz\_draft/ms.pdf](https://starccato.github.io/lnz_draft/ms.pdf) |
| **Overleaf** | [https://www.overleaf.com/3331231783vdycsqmgvqyf\#79bd0c](https://www.overleaf.com/3331231783vdycsqmgvqyf#79bd0c) |
| **Notes ** | [https://github.com/starccato/starccato_lvk/wiki/lab_notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook) |

 ​​[https://colab.research.google.com/drive/1EvaOD2VjHdi6x1J2QflEj0rsjVztPtpL](https://colab.research.google.com/drive/1EvaOD2VjHdi6x1J2QflEj0rsjVztPtpL)

### 2026-10-15 — L1 timing resolved; bounded continuation stops at H1

**Question:** Can the L1 timing discrepancy be resolved with the priors and gates retained, then the frozen five-case pilot continued?

**Changed:** Replaced timing indicators with per-run conditional expectations for exactly zero-mean local Gaussian targets; added convergent quadrature checks. Optimized an equivalent posterior contraction and verified historical source snapshots. Original evidence, priors, samples, bins and thresholds stayed fixed.

**Observed:** Run `out_continuous_pca_vae_20261014_pilot_v6_r1` reduces maximum L1 timing TV to **0.007780**; raw **0.104018** remains recorded. Ordinary-noise PCA/VAE scores **0.091673/0.268321** pass full-odds checks. The continuation totals **39 attempts, 36 integrations, 8/20 attempted targets, 5/20 validated terms, 1/5 complete observations**. H1 VAE error **0.059662 nat** and best local error **0.198468 nat** exceed **0.05**; the final local refinement timed out. **93 tests pass**.

**Limit:** The other three observations were not inferred. No classification, calibrated threshold or posterior-coverage result follows. Stop reached the original resource boundary; 0.1-nat numerical agreement is an accuracy standard.

**Decision:** Stop dependent cases; further bounded work must resolve H1 precision, independent-reference completion and timing convergence. [Home](https://github.com/starccato/starccato_lvk/wiki/Home) remains authoritative.

**Evidence:** [Canonical report](https://github.com/starccato/starccato_lvk/wiki/Continuous_PCA_VAE_pilot_report) · Attempts (`pilot_results.csv`, retained locally) · Verified review (`out_continuous_pca_vae_20261014_pilot_v6_r1_review_r3.zip`, retained locally).

### 2026-10-14 — Repaired workflow reaches a posterior-consistency limit

**Question:** Can Gaussian PCA32 and frozen VAE4/seed0 independently validate complete coherent versus local-glitch/noise odds?

**Changed:** Repaired validation, resume, reporting and downstream dispatch; fixed the VAE decoder closure and posterior diagnostic defects. Priors, covariance likelihood and weights stayed fixed. Five development cases were frozen, including a metadata-selected balanced SNR-12 control.

**Observed:** Run `out_continuous_pca_vae_20261014_pilot_v6_r1` completed **16 integrations from 18 attempts** across **4/20 targets**. Three terms validate; L1 glitch timing TV **0.104018** exceeds the predeclared **0.10** limit after the final profile. Thus **0/5 observations** have validated full odds. **89 focused software/control tests pass**, including synthetic downstream success.

**Limit:** Evidence precision/agreement does not establish posterior consistency. The other four cases were not inferred; classification, calibrated thresholds and posterior coverage remain open. The stop was numerical, not the resource cap.

**Decision:** Audit the retained L1 timing posterior and Monte Carlo uncertainty before another same-target amendment; require complete ordinary-noise odds before the next case. [Home](https://github.com/starccato/starccato_lvk/wiki/Home) is authoritative for the current decision.

**Evidence:** Report in the local r2 review snapshot · Attempts/diagnostics (`pilot_results.csv`, retained locally) · Review archive (`out_continuous_pca_vae_20261014_pilot_v6_r1_review_r2.zip`, retained locally).

## 14 October 2026 — continuous PCA–VAE candidate study

- **Question:** compare continuous VAE and training-only PCA priors at 10% mixed-background acceptance, using the prepared known-sky H1/L1 rotating-collapse campaign.
- **Preserved:** 1,705 catalogue waveforms, 96 episodes, 384 campaign cases and existing checkpoints. The shortlist is bounded PCA32, Gaussian PCA32, VAE4/seed0 and VAE12/seed2; primary evidence selection remains pending.
- **Likelihood repair:** the historical diagonal/window-covariance discrepancy reached **34.7557 nats**. Full covariance and a 257-node timing-norm grid reduce the maximum checked discrepancy to **0.004391 nat**, below the **0.01-nat** tolerance across eight development cases.
- **Evidence still blocked:** 20 attempts reached 4/48 candidate reference targets; four integrations completed. Two reference errors, **0.079686/0.139393 nat**, exceed the retained **0.05-nat** requirement. Balanced-response validation is also missing; no VAE evidence attempt completed.
- **Checks and cost:** 57 focused tests pass; about 900 seconds of charged controls/references, including failed attempts. Evaluation remains sealed. No signal-efficiency, complete-candidate speed or posterior-coverage conclusion follows.
- [Short findings and diagnostic figure](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#continuous-pca-vae) · [Detailed record and reproduction](images/continuous_pca_vae_20261014/source/README.md) · [Evidence bundle and checksums](images/continuous_pca_vae_20261014/README.md).

## 13 October 2026 — consolidated project summary

> **14 October 2026 — superseded decision:** The earlier choice among compression, continuous priors and WDG/noise is historical. The selected paper question is now continuous waveform-prior inference. Use [Home](https://github.com/starccato/starccato_lvk/wiki/Home) for the current decision; the original dated summary below is preserved.

- **Goal:** useful compressed CCSN and glitch models for Bayesian searches, with VAE and PCA evaluated as a possible SMEE alternative.
- **Current conclusion:** VAE has small-dimension reconstruction gains; stronger PCA usually wins fidelity/storage/scoring. A VAE search advantage or superiority to SMEE remains unproven.
- **Scope:** recorded studies, largely reused development data. No new experiment is selected here.

### Findings to keep

| Question | Consolidated finding | Evidence |
|---|---|---|
| Does Bayesian model comparison help? | PCA network odds improved signal/blip AUC **0.305→0.957**, but reduced signal/background AUC **0.948→0.869** versus recovered SNR. Known sky/selected blips; no search FAR. | [September confirmation](#14-september-2026--main-progress) |
| Can VAE represent nonlinear families efficiently? | Matched-dimension gains occur in shift/chirp toys and short Richers bounce shapes. Larger PCA ranks remain strong; accurate reconstruction does not validate prior draws. | [Nonlinear studies](#18-september-2026--nonlinear-waveforms-and-the-joint-vae-lnz-test) |
| Does training in wavelets help? | Direct Meyer/Gaussian VAEs can beat PCA8 reconstruction. Dense domains are similar; the tested local decoder is worse. **PCA16 is more accurate, smaller and faster here; PCA32 adds fidelity at higher storage cost.** | [WDM training](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-wdm-vae), [Gaussian training](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-gaussian-training) |
| Is compression practically useful? | Gaussian VAE8: mismatch **0.0265**, **172 kB**, **9.38 ms** per 65,536 cached scores; PCA16: **0.0120**, **116 kB**, **1.16 ms**. Fixed-PSD warm costs exclude setup/convergence. | [Cost benchmark](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-gaussian-training), [finite-bank study](https://github.com/starccato/starccato_lvk/wiki/Banks_and_compression#compressed-search-bank) |
| Is regularisation the explanation? | `beta` is ignored with `use_capacity=True`. Beta effects depend on reconstruction-loss scaling; beta=0 does not ensure a valid Gaussian latent prior. Timing/polarization can produce genuine posterior modes. | [Objective and posterior checks](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation) |
| Does Gaussian-window inference improve LnZ? | Matched Fourier/WDM/Gaussian evidence agrees with correct covariance. Independent-cell approximations distort Bayes factors; tighter localization alone establishes no sensitivity gain. | [Covariance controls](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm), [Gaussian inference](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-inference) |
| Are there useful inference components? | Time-marginalized VAE evidence passed four conditional cases. Joint PCA reduced overlap bias in six selected injections, with modest gain over using the clean detector. | [VAE pilot](#15-september-2026--time-marginalization-rescues-the-small-vae-importance-pilot), [joint recovery](#15-september-2026--coherent-signal-overlapping-a-real-glitch-pca-pilot) |
| Does WDG glitch denoising work? | Signed banks and PCA/VAE generators were built from **97/25 O3a events**. Local denoising helps some loud whitened cases, but loses at low SNR/physical metrics. Unwhitening amplifies PSD lines; PCA remains the stronger compressor. | [Glitch-bank pilot](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#wdg-glitch-bank) |
| Did the earlier released blip VAE regress? | Not established. Released O2/gengli, cached O3/PCA8 and grouped O3 are distinct. The new **97-shape prior** differs from continuous inference; amplitude widening alone does not rescue finite O2. | [Released-model diagnosis](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#glitch-regression) |

### What remains unresolved

- **Search:** invalid real-noise cases and **120/188 inconclusive inference targets** block recent performance claims. September O3b found no convincing low-SNR gain; neural calibration integrals also failed. [September synthesis](#23-september-2026--what-the-september-explorations-have-established).
- **Glitch coverage:** global/local banks call **128/128 or 118/128** artificial SNR20 pulses signal, versus **5/25 or 8/25** real development blips. Line masking does not solve coverage; these are not population rates. [Diagnosis](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#glitch-regression).
- **Priors/posteriors:** full-network evidence and posterior coverage remain open. Encoding PCA-posterior waveforms does not produce the VAE detector posterior. Low reconstruction error has not guaranteed evidence fidelity. [Posterior checks](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation), [bank-score changes](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#wdg-glitch-bank).
- **Publication:** the faithful PCA/VAE campaign is prepared but unscored. A published SMEE baseline, broader source/glitch families and independent background livetime remain needed. [Campaign status](#faithful-pcavae-comparison-prepared-not-scored), [SMEE scope](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-smee).

### Intended waveform/noise separation

- Learn **signed physical signal/glitch morphology** with PCA/VAE. Current WDG glitch banks are point estimates; extraction uncertainty is not propagated.
- Estimate **S(t,f)** separately and propagate it through the actual window into the likelihood covariance. PSD changes should not require waveform retraining. Within-candidate evolution and PSD uncertainty remain untested. [Design](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#evolving-noise).

### Re-evaluate before more experiments

- Choose one primary claim: **compression/cost**, **continuous VAE priors**, or **WDG glitches/evolving noise**.
- Keep exact training-only PCA at matched and stronger ranks; restore the released continuous baseline when comparing earlier performance.
- Agree on data, conditioning, priors, hypotheses and background acceptance before another run; preserve negative results and reserved evaluation data.

<details>
<summary>Dated experiment log and older meeting notes (preserved)</summary>

Earlier entries describe the status at their recording date. Use the consolidated summary above for the current interpretation; detailed protocols and results remain linked below.


## 13 October 2026 — released blip VAE clarification

- **Identity:** the earlier successful campaign used released O2/gengli VAE5. The previous 2/25 comparison used a separate grouped O3 candidate. Exact cached O2/O3 weights have now been checked without retraining.
- **Finding:** continuous decoder fits improve O2 median overlap from 0.56 to 0.65; broadening the shared Gaussian amplitude prior by 10/100/1000 does not rescue its finite 97-template bank. Historical continuous latent priors, log-amplitude and noise-scale marginalization remain different. [Results, limits and independent checks](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#glitch-regression).

## 13 October 2026 — glitch regression diagnosis

- **Corrected interpretation:** the near-total failure concerns one artificial pulse in a finite single-detector bank; it is not a regression test of the earlier continuous VAE or network statistic.
- **Found:** new wide-band unwhitening puts about 94–96% of full physical energy in PSD-line bins. Earlier narrow-band training targets differ strongly; timing and ordinary WDG/time PCA parity are not demonstrated failures.
- **Matched check:** 2,593 cases, no retraining, exact original-baseline replay. Earlier grouped PCA/VAE misclassify 2/25 real blips, versus 5/25 or 8/25 for new banks. A synthesis-only line mask gives 4/25 for both but does not solve the pulse test. Restore earlier preprocessing controls before further architecture tuning. [Results and audit](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#glitch-regression).

## 13 October 2026 — WDG glitch-bank pilot completed

- **User clarification:** time–frequency localization is intended to extract glitch waveforms and build a glitch bank from Gravity Spy O3a/O3b strain. An evolving PSD models the residual background.
- **Completed:** raw O3a 97/25 development split, signed physical WDG bank, analytic recovery/overlap/noise controls, 72 VAE fits and exact PCA4/8/16/32. Local denoising has greater capacity; PCA64/96 controls preserve negative comparisons.
- **Compression:** teacher-amplitude factoring helps VAE8, but PCA32 is more faithful and uses roughly half its physical deployment storage. Time/Meyer/Gaussian dense models offer no demonstrated practical advantage.
- **Evidence:** 2,690 original-observation cases; native-crop covariance and Fourier/WDG parity pass. At the fixed calibration thresholds, the original global/local bank misclassifies 128/128 or 118/128 analytic SNR20 glitches as signal. Broader glitch coverage is the next gate; no SMEE/search superiority follows. [Results, figures and reproducible bundle](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#wdg-glitch-bank).

## 13 October 2026 — evolving noise with WGD models

- **Clarified aim:** train signed unwhitened signal/glitch representations; estimate evolving detector noise separately and use it in inference. Existing reference-PSD controls do not require a run-wide fixed PSD.
- **Next gate:** map local spectra through the Gaussian window, validate coefficient correlations and evidence against full covariance; retain exact PCA4/8/16/32 controls. No new run here. [Design and references](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#evolving-noise).

## 13 October 2026 — WGD signal and blip views

- **Added:** three simulated CCSN sources and three real calibration blips; full time/signed/power views, plus source-in-noise/reference-PSD comparison. Same Gaussian tiling as training; unit display norms and shared colours.
- **Finding:** raw detector background can obscure the transient; after conditioning both classes make compact patches. Signed structure and coherent modelling still matter. Reconstruction/energy and independent display replay checks pass. [Figures and provenance](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#signal-glitch-views).

## 13 October 2026 — direct Gaussian-window training

- **Hypothesis:** local/sparse coefficient generation could improve compression or scoring; a dense coordinate change alone adds no waveform information or VAE expressivity.
- **Controls:** matched time/Meyer/Gaussian training and exact PCA4/8/16/32; current inference already avoids per-draw transforms through caching.
- **Completed:** 60 matched VAE fits and 12 exact PCA controls; independent reconstruction, deployment and scoring audits pass. Gaussian VAE8 median PSD mismatch 0.0265 is similar to time/Meyer; PCA16/32 reach 0.0120/0.00123.
- **Cost/result:** Gaussian VAE8 bank 172 kB and 9.38 ms per 65,536 cached scores; PCA16 uses 116 kB and 1.16 ms. The local decoder is less faithful and much slower, including the tested inverse-kernel alternative.
- **Scope:** 194 development CCSN waveforms, common hybrid loss and fixed synthetic scoring; final pool reserved. Search/noise/prior validation remains open. [Results, figures and reproducible bundle](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-gaussian-training).

## 12 October 2026 — existing-model Gaussian-window inference

- **Completed:** twelve noise/signal/blip/overlap cases and 188 targets; all VAE seeds, PCA4/8/16/32 and grouped glitch models. Gaussian/Fourier evidence and posterior weights agree at numerical precision.
- **Limits:** 68 importance gates pass; 120 targets and 6/8 independent references remain inconclusive. Noise power is 3.1–10.6× expectation; several injections stress the amplitude prior. Normalized glitch PCA has a redundant latent radius.
- **Cost/next:** reduced same-target PCA scores faster in this cached test. Validate noise, amplitude-prior coverage and directional sampling before a sensitivity/SMEE claim. [Results, figures and reproducible bundle](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-inference).

## 12 October 2026 — Gaussian window and SMEE comparison

- **Updated source checked:** Gaussian Wilson API; one matched packet has time RMS 3.153 ms versus Meyer's 6.663 ms, with wider frequency spreading.
- **Numerical control passed:** full-covariance likelihood/Bayes factors match Fourier within 1.2 × 10⁻¹³. An independent-cell approximation spuriously raises one toy bank log Bayes factor by 1.226 nats.
- **Paper direction:** cached PCA products/direct signed coefficients, followed by matched VAE/PCA candidate-background acceptance and total cost. SMEE2019 already used spectrogram PCA; broader claims need longer 3D source classes and an explicit published-method baseline.
- **Details and next study:** [Gaussian-window/SMEE investigation](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-smee).

## 10 October 2026 — time/WDM and Bayesian signal–glitch models

- **Visual comparison:** same intrinsic CCSN, noisy injection and real calibration blip in time, signed WDM and energy; shared processing and display normalization.
- **Bayesian control:** four colored-Gaussian synthetic cases reproduce normalized Fourier likelihoods/evidence in WDM within 4.6 × 10⁻¹³. A diagonal approximation changes one toy model's log odds by 12.21 nats.
- **Feature catch:** the WDM-VAE's 576 band-limited cells have rank 502; treating every cell as independent detector noise is incorrect.
- **Next:** actual-window covariance checks, then matched noise/signal/glitch/overlap tests and time/WDM training ablations. [Figures, equations and protocol](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm).

## 10 October 2026 — direct WDM-VAE

- **Completed:** 12 small tanh VAEs trained directly on signed WDM coefficients; beta0/beta1, latent4/8, three paired seeds. Independent replay passes.
- **Matched dimension:** beta1 VAE8 median mismatch 0.0217–0.0220 versus exact training-only PCA8 0.0364; beta1 improves aggregate median/tail fidelity over beta0 in every pair.
- **Stronger PCA:** PCA16 is more accurate at 96 kB, versus VAE8 at 201 kB. PCA32 reaches 0.000540 median mismatch at 190 kB.
- **Scope/next:** one reference PSD, canonical time and development waveforms; fixed-budget training. Validate bank scores/delays and shared-background search sensitivity before claiming a practical gain. [Plots, protocol and audit](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-wdm-vae).

## 10 October 2026 — WDM template-bank preflight

- **Implementation reused:** `wdm_transform` JAX forward/inverse; white-noise Fourier/WDM evidence and gradient checks pass.
- **First comparison:** signed sparse coefficients, exact reference-PSD-weighted PCA4/8/16/32 and six existing time-trained VAE baselines; 194 development-heldout waveforms.
- **Result:** WDM K32 uses 204 kB at median mismatch 0.071; weighted PCA32 uses 190 kB at 0.00054. Both tilings and all fixed sparsity levels are retained.
- **Scope/next:** representation preflight only; test band-aware sparsity, scoring/delay cost and colored noise before interpreting search performance. [Details](https://github.com/starccato/starccato_lvk/wiki/Banks_and_compression#wdm-template-bank).

## 10 October 2026 — VAE as a compressed search bank

- **Trying the paper direction:** original training bank versus VAE4/8 and exact training-only PCA4/8/16/32, with identical template weights and nuisance priors.
- **Storage:** VAE4/8 compress the 1,065-template bank by 6.6×/6.2× including the decoder; PCA32 gives 9.1×.
- **Fidelity:** VAE4 improves the median over PCA4, but PCA32 is more faithful, smaller and faster to decode than the tested VAEs.
- **Run completed:** 96 matched known-sky network cases; 90 passed integration checks. Severe endpoint leakage persists in some backgrounds; all apparent detections came from the invalid episode, so search performance remains unvalidated.
- **Follow-up:** the native-band full-covariance probe passes Gaussian reference checks, while actual noise still has excess power. Validate covariance and PSD/noise-scale treatment, then rerun the same bank. Failed runs and negative comparisons are retained.
- **Details and results:** [compressed-bank investigation](https://github.com/starccato/starccato_lvk/wiki/Banks_and_compression#compressed-search-bank).

## 10 October 2026 — VAE regularisation and posterior sanity

- **Where we are:** useful VAE compression; no established detection advantage over stronger PCA. The faithful held-out ranking campaign remains unscored.
- **Regularisation catch:** `beta` is ignored when `use_capacity=True`. A fresh matched check compares fixed β=0, fixed β=1 and the capacity objective explicitly.
- **Posterior check:** PCA posterior waveforms encoded with the VAE are a diagnostic or proposal, rather than samples from the VAE detector posterior. Multiple modes can also arise from timing and polarization.
- **Next:** validate waveform posteriors and priors on small, matched low-SNR cases before extending the ranking campaign.
- **Details, results and open questions:** [VAE regularisation investigation](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation). Kept separately to keep this notebook short.

## 29 September

[VAE-LnZ Updates, 29 Sept 2026.pdf](https://github.com/user-attachments/files/32790784/VAE-LnZ.Updates.29.Sept.2026.pdf)



## 23 September 2026 — what the September explorations have established

*Status review of work recorded on 15–18 September; no new evaluation results are implied by this entry.*

- **Nonlinear representation is real, but it is not yet a ranking gain.** On controlled shift/chirp families, a compact VAE can beat equal-dimensional PCA. In the corrected Richers bounce holdout, shared training improved VAE4 median mismatch to 0.0284 versus PCA4's 0.0547. PCA at larger dimension remains strong, and the toy VAE's Gaussian-prior draws can leave the known waveform family. See the [nonlinear study and its figures](#18-september-2026--nonlinear-waveforms-and-the-joint-vae-lnz-test), especially the toy, Richers and prior-draw panels.
- **The joint Richers/Mitra VAE evidence calculation worked numerically in its small single-detector test.** All 288 final evidence estimates passed the study's checks. At SNR 8, adding Mitra changed median signal log evidence by +0.360 for the three Mitra waveforms and −0.314 for the three Richers waveforms. Signal/blip AUC was 0.944 for joint VAE8, 0.972 for Richers-only VAE8 and 0.917 for pooled PCA8; paired intervals include zero. The glitch hypothesis exceeded joint signal evidence for 4/6 genuine injections. See the [pooling and ranking plots](#17-september-run-the-actual-joint-vae-lnz-test). These 48 shared-noise cases do not establish a VAE detection advantage.
- **The larger O3b ranking comparison did not show a convincing low-SNR gain.** At single-detector SNR 6, Gaussian PCA accepted 9/48 injections and 7/48 blips; the learned PCA mixture accepted 7/48 injections and 3/48 blips under separately calibrated thresholds. Network recovery was 19/48 for either PCA prior. VAE/WAE had 9/160 failed numerical evidence screens, including calibration terms, so their ranking thresholds remain unvalidated. See the [O3b table and uncertainty plot](#15-september-2026--real-o3b-ranking-learned-pca-priors-bcr-and-vaewae).
- **Some methods work under narrower conditions.** Time-marginalized importance sampling rescued a small conditional VAE evidence calculation, with SNR-8 pilot ESS rising from 3.2 to 331–349; this is not full-network evidence validation. Joint PCA signal-plus-glitch inference substantially reduced bias from ignoring an overlapping blip in six selected injections, but improved little over the clean detector alone. The direct conditional-posterior VAE failed all four reference accuracy cases despite fast draws. The [importance](#15-september-2026--time-marginalization-rescues-the-small-vae-importance-pilot), [joint-recovery](#15-september-2026--coherent-signal-overlapping-a-real-glitch-pca-pilot) and [posterior](#15-september-2026--conditional-vae-posterior-pilot-option-b) entries retain the figures, checks and limits.

### Faithful PCA–VAE comparison: prepared, not scored

- The follow-up uses a verified 1,705-waveform Richers set, separated by canonical EOS into 1,065 training, 177 checkpoint-validation, 194 evidence-validation and 269 evaluation waveforms. It froze 96 archived two-detector O3b episodes and 384 paired campaign cases, with development preflight cases held apart. This archive has historical development exposure: the pilot cannot serve as blind confirmation.
- Two distinct PCA comparator grids were fitted at 18 dimensions each: bounded-coefficient SMEE-style PCA and empirical Gaussian PCA. The VAE grid has seven dimensions and three training seeds each. Every VAE reached 8,000 updates; all three dimension-16 runs met the predefined extension rule and reached 16,000.
- All 12 direct-Fourier versus compact-likelihood parity cases passed (largest noise-marginal log-likelihood difference `1.43e-5`, tolerance `0.01`). Four 500-live-point coherent signal/noise smoke runs completed on **one development noise case**; sampled and analytic Gaussian PCA differed by `0.0118` in log evidence. Thirteen focused tests passed. These are implementation and single-case checks, not calibration of the full odds.
- **Still pending:** development evidence selection of dimensions and VAE seed; multi-case numerical references; detector-local glitch/source terms; posterior waveform checks; the physical-amplitude and PCA-mixture controls; and the held-out campaign. No faithful PCA/VAE evaluation ranking, recovery, coverage or runtime comparison has been produced. The full design and exact status are in the local `starccato_lvk/docs/faithful_pca_vae_pilot_plan.md` and `starccato_lvk/docs/faithful_pca_vae_implementation.md`; frozen artifacts are under `starccato_lvk/out_faithful_pca_vae/`.

**Next decision gate:** validate every term of the full coherent signal versus detector-local background odds on separate development cases, then select models without seeing evaluation scores. Only after that can the frozen paired campaign test ranking and posterior recovery at measured background acceptance. Keep representation, prior support, numerical evidence, ranking and recovery as separate outcomes.

## 18 September 2026 — nonlinear waveforms and the joint VAE LnZ test

*18 September 2026. Notes from the experiments on 15–17 September.*

I started with a fairly simple expectation: if the waveform family is curved,
PCA should need more coordinates than a VAE. That does happen in the toy tests.
The harder question is whether the VAE puts probability on the right waveforms
and gives a useful signal/glitch ranking.

The project is still **VAE waveform priors for LnZ**. PCA is the comparison.
I don't need the VAE to win every reconstruction plot, but I do need to understand
what it adds to the evidence calculation.

### The data we actually used

| Data | What went into these tests | Things to remember |
|---|---|---|
| Richers | 1,705 waveforms after identity and time-coverage checks; EOS, differential rotation A and central angular velocity labels | The original release is larger. This is our usable subset, not the full catalogue. |
| Mitra | 402 waveforms; four progenitor masses and five A labels | Downloaded, checksum checked and used. It is now development data. |
| O3b detector data | Archived H1/L1 blips and nearby noise for the LnZ pilot | Real detector noise; the CCSN signals are simulated injections. |
| Dimmelmeier | Catalogue format inspected | Not added to training or the evidence runs. |

- [Richers paper](https://arxiv.org/abs/1701.02752) and
  [original HDF5 release](https://zenodo.org/records/201145): rotating collapse,
  bounce and early post-bounce signals. The release stores time relative to bounce
  and strain multiplied by distance.
- [Mitra paper](https://arxiv.org/abs/2209.14542) and
  [CSV release](https://zenodo.org/records/7090935): rotating-collapse signals
  labelled by progenitor mass, A and angular velocity. Native time range
  −15 to +20 ms, sampled every 0.001 ms. The published quantity is a quadrupole
  amplitude, so the raw columns cannot simply be treated as detector strain.
- [Dimmelmeier catalogue](https://wwwmpa.mpa-garching.mpg.de/rel_hydro/wave_catalog.shtml):
  another possible transfer test. Mitra was the easier first addition because
  its fixed-mass/A rotation sequences are more populated in our inspection.

For the combined study, both catalogues were put on the same 4,096 Hz grid over
roughly −10 to +15 ms: 102 samples per waveform. Mitra was filtered before
downsampling. Each waveform was centred and scaled to unit RMS. The evidence
run then used a common taper and a separate amplitude prior. So this tests
short-bounce **shapes**, not an astrophysical distribution of distances or amplitudes.

**A data mistake worth keeping in the log:** the first Richers slice run joined
waveforms and parameters by row order. That pairing was wrong. Some fractional
rotation attributes were inconsistent too. The corrected loader checks original
HDF5 group identities against the reduced parameter table. The preliminary
Richers results were marked invalid and replaced. Equal row counts were not
enough to establish the correspondence.

### First: make sure PCA really can lose on a curved family

Built linear-amplitude, time-shift and chirp families with one known physical
parameter. Reused the PCA routines, waveform normalization, VAE training code
and reconstruction metrics. Added an ordinary AE and saved the data splits,
checkpoints, latent coordinates and reconstructed waveforms.

- Linear control: one PCA component reconstructs it to numerical precision.
- Shift/chirp: low-dimensional nonlinear models can be much better.
- A later, denser interpolation test used 81 training waveforms and 257 unseen
  analytic targets. At four latent coordinates, the current VAE had about
  **102× lower shift MSE** and **41× lower chirp MSE** than PCA4.
- A label-guided spline could describe these toys with one coordinate. That
  uses the known physical parameter during training; it is not an unsupervised
  VAE result.

![PCA needs more coordinates for the shifted and chirping families](images/nonlinear_lnz_20260918/toy_dimensions.png)

*Read this across each panel: increasing PCA dimension eventually closes the
gap. The purple points are the VAE without hidden decoder LayerNorm. The dashed
line is the supervised one-coordinate spline, not a VAE.*

This cleared up part of the confusion. A curved arc can lie in a plane: it needs
one coordinate along the arc, but only two PCA coordinates to describe the plane.
Likewise, a shifted pulse is nonlinear in its shift, yet several PCA components
can approximate it well. PCA catching up at larger dimension does not mean the
family was linear.

An alignment check gave the same message. Removing the **known** synthetic shift,
fitting PCA, and putting the shift back reduced MSE from 0.340 for PCA2 to 0.000885.
The corrected representation stores one PCA coefficient plus the shift. This was
an oracle check; we have not shown that an inferred warp works equally well on CCSNe.

### Then: try the real Richers slices with very little training data

Held EOS and A fixed, varied rotation, and ordered the waveforms by that parameter.
The corrected comparison had 13 A=300 km slices, each with 31 waveforms. Only
19 were available for training in each slice.

The first results were mixed: modest VAE improvements at two or four dimensions,
but PCA was stronger at eight or sixteen. Neither AE nor VAE reliably recovered
a single latent coordinate that tracked rotation and reconstructed well.

Tried a smaller tanh AE, beta-VAEs, WAEs, removing hidden decoder LayerNorm,
kernel PCA, shorter windows and sharing training across EOSs. The useful changes
were **more shared training and concentrating on the bounce**.

![Shared Richers training, comparing full and bounce windows](images/nonlinear_lnz_20260918/richers_shared.png)

*Below one means lower mismatch than matched PCA4. On the reserved split,
the current VAE's median bounce mismatch was 0.0284 versus 0.0547 for PCA.
The full-window high-error tail was less convincing. These EOS slices share
rotation levels, so the dots are not independent experiments.*

Kernel PCA was also useful with only 19 local training waveforms. On the reserved
split its median bounce mismatch/PCA ratio was 0.472, compared with 0.617 for the
local VAE. It is worth keeping as a small-data reconstruction comparison. It
doesn't yet provide the normalized generative prior needed for LnZ.

### The catch: reconstruction and drawing from the prior are different tests

A decoder can reconstruct examples well and still generate poor waveforms when
fed random standard-normal latent samples. The chirp toy makes this easy to
check because the exact waveform family is known.

![Two chirp prior draws compared with their closest true family members](images/nonlinear_lnz_20260918/chirp_prior.png)

*These are generated samples, not reconstructions of supplied waveforms.
The dashed curve is the closest member of the known chirp family.*

For this four-dimensional VAE ablation, median prior-to-family mismatch was
0.164. Drawing along a curve through the training encodings, ordered by the
physical parameter, reduced it to 0.014. Useful clue, but that changes the prior
and uses labels. It does not repair the original Gaussian-prior VAE by itself.

This is why I want to keep three questions separate in future plots:

1. Can the model reconstruct an input waveform?
2. What waveforms does its prior actually generate?
3. Does averaging the detector likelihood over that prior improve ranking?

### 17 September: add Mitra and check transfer

Trained on Richers and tested on Mitra without using Mitra for training or
checkpoint selection. Also trained on Mitra masses 12/15, selected checkpoints
on mass 27, and tested on mass 40. These are separate comparisons.

![Reconstruction on Richers, external Mitra, and held-out Mitra mass](images/nonlinear_lnz_20260918/transfer_errors.png)

*At d=8, VAE MSE is about 30% lower on the Richers holdout and 17% lower in
Richers-to-Mitra transfer. On held-out mass 40 it is about 17% higher. PCA16
beats every tested neural configuration in all three comparisons. Bands show
two training seeds, not confidence intervals. The error here is not PSD weighted.*

![Rotation-coloured trajectory for the held-out Mitra s40/A1 slice](images/nonlinear_lnz_20260918/mitra_trajectory.png)

*The VAE projection is smoother, which is interesting, but this only shows two
coordinates from a four-dimensional model. It does not establish intrinsic
dimension or say how much probability the prior puts along the curve.*

Mitra gave us a real extra waveform catalogue, but not a completely different
CCSN population. Both sets describe rotating collapse. A longer, 3D,
two-polarization family would be a bigger change and needs different preparation.

### 17 September: run the actual joint VAE LnZ test

The next question was whether pooling helps the **signal prior**, even when it
doesn't win every MSE comparison.

- Kept the existing VAE8 architecture. Joint batches contained equal numbers
  of Richers and Mitra waveforms. Trained a Richers-only VAE8 alongside it.
- Two seeds each, 8,000 updates. Selected checkpoints using validation MSE
  before computing evaluation evidence. Held out Richers EOS groups and Mitra
  progenitor mass; these differ from the earlier transfer-screen splits.
- Compared with pooled PCA8/PCA16 and an equal mixture of family-specific PCA8
  priors. The mixture averages **evidences**, not log evidences.
- Used 12 archived O3b episodes: six calibration, six evaluation. Each supplies
  a real blip, nearby noise, and an injection at SNR 6 and 8. That is 48 cases,
  with shared waveform/noise across the two SNRs.
- Same glitch model, amplitude/time priors and 300–800 Hz likelihood for every
  signal model. Single detector, fixed measured PSD.

For the VAE calculation, amplitude was integrated analytically and arrival time
on a refined grid. Importance sampling handled the latent coordinates, with
independent reference integrations. This computes LnZ from the detector
likelihood; the VAE training loss is not used as an evidence estimate.

**288/288 final estimates passed the numerical checks.** Nine initially failed
estimates needed finer integration or more samples. Those attempts are saved.
The largest neural/reference disagreement was 0.021 in LnZ. The focused test
suite had 17 passes. This establishes that the calculation works in this pilot,
not that every possible waveform or noise realization will be easy.

#### What pooling changed

![Change in evidence after adding Mitra, and comparison with PCA8](images/nonlinear_lnz_20260918/pooling.png)

*Joint minus Richers-only: every evaluated Mitra waveform improves, and every
Richers waveform worsens, at both SNRs. The six dots per catalogue are three
waveforms at two SNRs. The shared glitch denominator makes this difference
in ranking score equal to the difference in signal LnZ.*

At SNR 8, the median change is **+0.360 for Mitra** and **−0.314 for Richers**.
So adding Mitra does something measurable. It also moves some glitch scores.
The selected training seeds differ, so repeated seeds are still needed before
attributing every change to pooling.

#### Did it improve the ranking?

The score was

```text
lnZ_signal − log(0.5 + 0.5 exp(lnZ_glitch))
```

Here evidence is relative to noise, so `lnZ_noise = 0`. The half-and-half weights
are assumptions for this test, not measured astrophysical rates.

| Model | Signal/blip AUC, SNR 6 | Signal/blip AUC, SNR 8 |
|---|---:|---:|
| Joint VAE8 | 0.972 | 0.944 |
| Richers-only VAE8 | 0.972 | 0.972 |
| Pooled PCA8 | 0.972 | 0.917 |
| Pooled PCA16 | 0.944 | 0.917 |
| Family PCA8 mixture | 0.972 | 0.917 |

AUC is the fraction of signal/background pairs ordered correctly, with half
credit for ties. There are only 36 such pairs here, built from six signals and
six blips. The joint VAE's SNR-8 gain over PCA is one pair. The paired bootstrap
intervals all include zero.

![Ranking curves for the six evaluation episodes](images/nonlinear_lnz_20260918/ranking.png)

*Left: discrimination against real blips. Right: against ordinary noise using
the same combined score. Several curves overlap. These are descriptive curves,
not a search false-alarm rate. Thresholds chosen on calibration data also accept
different background fractions on evaluation data.*

#### The more important problem showed up in the denominator

![Signal/noise evidence compared with the score that also includes glitches](images/nonlinear_lnz_20260918/evidence_competition.png)

*At SNR 8, signal/noise evidence alone separates all six injections from the
six noise cases for every model. Adding the competing glitch hypothesis makes
the ordering much worse. Above the diagonal on the right, the glitch model has
higher evidence than the joint signal VAE.*

The glitch hypothesis wins for **4/6 genuine injections** in that joint-VAE
comparison. One Richers injection has signal LnZ 20.446 and glitch LnZ 24.209.
It is clearly unlike ordinary noise, but its short waveform is even better
supported by the glitch model. This happens with PCA too.

This diagnostic was added after seeing the poor noise ranking. It gives a
specific thing to investigate; it doesn't prove that changing the network
statistic will solve it.

### Where I would go next

1. **Keep the trained VAE priors fixed for the next check.** Use the existing
   multi-detector code to compare one coherent signal with detector-local
   glitches and noise. Check a few cases carefully before scaling up.
2. **Include balanced and weak-partner responses.** A result that only works
   when both detectors see a loud signal won't answer the difficult case.
   Keep both VAE versions and the PCA comparisons, with the same priors and
   numerical checks. Earlier network experiments are already in the main log;
   this follow-up is specifically for the new joint VAE8 models.
3. **Then decide on the larger simulation study.** Use more waveform identities,
   repeated noise realizations and fresh evaluation episodes. Check training-seed
   variation and compare recovery at matched background acceptance.

If the new network test remains a tie, a next modelling experiment could be a
physical-parameter-conditioned decoder or an explicit mixture of family VAEs.
That follows from the low-data/structured-prior results. It is still an idea to
test, not a reason to assume the VAE will win.

**Current view:** there is enough here to continue with VAE LnZ. Nonlinear
compression works, pooling changes the prior, and the evidence calculations can
be checked. A repeatable ranking gain is still missing. I would work on the
signal/glitch ambiguity next, before another broad architecture search or bulk
catalogue download. The proposed network follow-up has not been run here.

### Papers to keep beside these notes

The data papers are linked above. These explain why the comparisons matter:

- [Powell et al. — SMEE, 2017](https://arxiv.org/abs/1709.00955): existing
  Bayesian CCSN mechanism/noise discrimination, including a one-detector study.
  Useful context when deciding what the VAE contribution actually is.
- [Cornish & Littenberg — BayesWave](https://arxiv.org/abs/1410.3835): models
  burst signals and instrumental glitches within Bayesian inference. A reminder
  that the background model is part of the scientific problem.
- [Tolstikhin et al. — Wasserstein Auto-Encoders](https://arxiv.org/abs/1711.01558):
  the formulation behind the WAE/MMD alternative we tried. Those settings did
  not give a clear win in our small-data screen.

These are starting references, not a complete novelty review.

### Local code and saved results

These links point to the local workspace. The figures are copied into the wiki
so they stay with the notes; the larger arrays and checkpoints remain with the
studies. None of this update has been pushed to the online wiki.

| Part | What was coded | Details / rerun instructions |
|---|---|---|
| Initial benchmark | [run_benchmark.py](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/nonlinear_manifold/run_benchmark.py): toys, physical slices, PCA/AE/VAE curves | [Methods](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/nonlinear_manifold/README.md) |
| Geometry check | [probe.py](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/nonlinear_manifold/geometry_probe/probe.py): wider PCA dimension sweep, labelled spline, decoder search | [Results](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/nonlinear_manifold/geometry_probe/README.md) |
| Low-data models | [models.py](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/nonlinear_manifold/low_data/models.py), [structured_prior.py](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/nonlinear_manifold/low_data/structured_prior.py) | [Results](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/nonlinear_manifold/low_data/RESULTS.md) |
| Mitra transfer | [prepare_mitra.py](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/ranking_feasibility/prepare_mitra.py), [run_screen.py](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/ranking_feasibility/run_screen.py) | [Results](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/ranking_feasibility/SCREEN.md) |
| Joint VAE evidence | [train_joint.py](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/joint_vae_lnz/train_joint.py), [joint_vae_lnz.py](/Users/avi/Documents/projects/starccato_jax/starccato_lvk/studies/joint_vae_lnz.py) | [Results](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/joint_vae_lnz/RESULTS.md), [commands](/Users/avi/Documents/projects/starccato_jax/starccato_jax/docs/studies/joint_vae_lnz/README.md), [raw outputs](/Users/avi/Documents/projects/starccato_jax/starccato_lvk/out_joint_vae_lnz) |

Some earlier study reports say to postpone LnZ. Those were the decisions at that
stage. The later joint-prior pilot above is the completed follow-up; it does not
erase the earlier reconstruction losses or failed numerical attempts.

## 15 September 2026 — time marginalization rescues the small VAE importance pilot

**Result: the VAE importance estimator works on this bounded conditional test after integrating out arrival time.** A cheap prior-pilot Gaussian or Student-t proposal passes the numerical screens without a flow or an expensive posterior-training run. This changes the conclusion of the first vectorized-IS pilot: the main failure was the way the narrow arrival-time coordinate was sampled, not vectorization itself. It does not yet establish competitive full-network evidence or population performance.

### Why run one more test?

The first benchmark evaluated the VAE cheaply, but its SNR-8 CCSN importance proposal had worst-batch ESS about 5 even with 262,144 draws per batch. Its initial 16,384-draw prior pilot had ESS only 3.2; resampling that pilot into more training points did not add support. At SNR 4 and 6 the pilot ESS values were 42 and 11. The saved candidate posterior also showed arrival time becoming much narrower with SNR.

Rather than add a more complicated proposal, we removed arrival time from the sampled vector:

```text
L_bar(z) = integral L(d | z, amplitude, time) p(amplitude) p(time) d amplitude d time
Z = E_{z ~ N(0,I)} [L_bar(z)]
```

Amplitude was already integrated analytically under the signed Gaussian prior. Arrival time is now averaged over a normalized trapezoidal grid, not maximized or fixed at the best fit. The decoder runs once per latent draw; the projected waveform is multiplied by all time correlations in a batch. Evidence weights and reductions remain float64.

### Fixed experiment and checks

- **Four cases / two underlying groups:** the same held-out CCSN waveform at SNR 4, 6 and 8 in shared Gaussian noise, plus one independent noise case. Historically examined development inputs; no new waveform-family or population claim. No blip or full-network case was added in this follow-up.
- Same weighted VAE5 seed0, fixed one-detector PSD, 300–800 Hz band, signed amplitude `Normal(0,6^2)` in the benchmark's normalized coordinates, and arrival `Uniform(-10,+10) ms`. No model retraining or physical-prior change.
- **Two independent proposal pilots**, each with 16,384 prior draws, followed by four independent evaluation batches at N=1,024, 4,096, 16,384 and 65,536. Each fitted Gaussian/t proposal retains 5% standard-normal prior support. Training draws are excluded from the evidence estimate.
- Five approaches: scrambled prior Sobol; prior-pilot Gaussian; prior-pilot Student-t mixture; PCA posterior waveforms encoded into a fitted VAE-coordinate Gaussian; and a Gaussian fitted to each of the two archived VAE posterior samples.
- The PCA encoder push-forward is only an initializer. The final proposal is an explicit normalized density in VAE coordinates; no identity between PCA and VAE latents, or unavailable encoder Jacobian, is assumed.
- **Time checks:** 513-node evaluation with a paired 257-node check on every batch; separate 4,097-node audits on prior/posterior points. Reject paired evidence refinement ≥0.002 nat or sampled log-likelihood refinement ≥0.01 nat. The independent reference uses 1,025 nodes.
- **Independent prior reference:** four new scrambled Sobol banks, independent of all proposal training/evaluation. SNR-6/8 use four batches of 1,048,576 latent draws, checked against four batches of 262,144; SNR-4/noise use four batches of 262,144. On SNR 6 and 8, budget changes are respectively 0.0000455 and 0.000756 nat; final batch scatter is 0.000161 and 0.000519 nat. These are numerical crosschecks, not exact integrals or a global convergence proof.
- Retain the original importance gates: each batch ESS ≥100, ESS/N ≥0.01, maximum normalized weight <0.01, batch lnZ scatter <0.1 nat, and absolute error <0.1 nat against the independent checked reference. No thresholds were loosened to obtain a pass.

### Outcome

Time marginalization increases SNR-8 prior-pilot ESS from **3.2 to 331–349**, across the two new pilots. At SNR 6 it increases from 11 to 590–614. The larger pool of useful training draws makes the simple proposals much more effective.

For the **prior-pilot Student-t proposal with four batches of 16,384 evaluation draws**, all four cases pass under both independent pilot seeds:

| Case | Independent reference lnZ | Maximum absolute error across pilot seeds | Minimum batch ESS | Maximum weight | Maximum batch scatter | Median CPU seconds |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CCSN SNR 4 | 2.297750 | 0.00267 | 9,351 | 0.00284 | 0.00683 | 0.547 |
| CCSN SNR 6 | 11.563630 | 0.00681 | 9,033 | 0.00172 | 0.01036 | 0.536 |
| CCSN SNR 8 | 25.007880 | 0.00403 | 7,780 | 0.00311 | 0.00933 | 0.583 |
| Noise | -1.283768 | 0.00378 | 11,752 | 0.00024 | 0.00635 | 0.605 |

The smallest ESS/N is 0.475. At 4,096 draws, one SNR-8 Student-t repeat still fails the maximum-weight gate (0.0126); it remains recorded. At 65,536 draws, both pilot repeats continue to pass.

| Method, N=16,384 per batch | Passing case/pilot combinations | Largest absolute error | Median CPU seconds |
| :--- | ---: | ---: | ---: |
| Prior-pilot Gaussian | 8/8 | 0.0109 | 0.490 |
| Prior-pilot Student-t mixture | 8/8 | 0.00681 | 0.546 |
| PCA-encoder Gaussian | 4/8 | 0.0223 | 0.563 |
| Archived-posterior Gaussian | 8/8 | 0.0128 | 41.6, including historical posterior acquisition |
| Prior Sobol | 7/8 | 0.00968 | 0.409 |

The PCA initializer did not help enough to keep developing in this bounded test. The archived-posterior proposal works but is unnecessary once time is integrated. Its displayed total charges the saved nested-run runtime; it is not a fresh end-to-end timing measurement. Sobol's failure is a weight-concentration gate, not a large measured error.

![Time marginalization improves pilot support and evidence accuracy](images/progress_20260915_time_marginal_importance.png)

*Left: previous sampled-time pilot versus the mean of two new time-integrated pilots. Middle/right: worst errors and ESS fractions across the four cases and two independent pilots. Curves retain failed settings. Weight, time-refinement and independent-batch screens remain necessary in addition to these plotted quantities.*

### A correction to the earlier interpretation

The SNR-6 Gaussian importance result previously differed from the nested candidate by about 0.18 nat despite healthy weight diagnostics. The new high-budget prior reference gives **lnZ=11.56363**, supporting the fast importance value. The old nested repeats were 11.6641 and 11.7934 with quoted errors about 0.10 each. That earlier discrepancy mostly reflects the candidate reference's limited accuracy; it was not evidence that the apparently healthy SNR-6 importance estimate was wrong. The SNR-8 sampled-time weight failure was much clearer and is directly improved here.

### Timing, scope and decision

CPU times include table preparation, cold JIT, the fresh proposal pilot and fit, and four evaluation batches. Shared model loading and independent validation/grid audits are separate. The reference calculation ran after the benchmark, not concurrently. Five focused mathematical tests pass, including time-prior normalization and draws from the exact conditional Gaussian PCA posterior.

**Keep time marginalization and the simple proposals; stop this follow-up here rather than add flows or further initializer complexity.** The VAE now takes roughly 0.5–0.6 s for the checked setting, while the accurate conditional PCA integral previously took 0.08–0.09 s including table preparation. This is a reliability success on a small conditional example, not yet wall-time parity, a GPU result, or a general CCSN-specific BCR validation.

The next useful experiment is a small frozen full-network/OzSTAR validation of this approach with the intended amplitude/PSD/polarization priors and the same H_C/H_I/H_N definitions. The larger real-noise/background/injection campaign remains gated. No production inference, model weights, dependencies, cluster jobs or external wiki publication were changed by this follow-up.

Reproducibility (paths relative to `starccato_lvk`):

- `studies/time_marginal_importance.py`: bounded experiment, Gaussian/t/PCA/posterior proposals, all per-batch diagnostics.
- `studies/time_marginal_reference.py`: independent finer-grid scrambled-prior checks.
- `studies/summarize_time_marginal_importance.py`: source-backed tables/figure.
- `tests/test_time_marginal_importance.py`: independent normalization and conditional-Gaussian checks.
- `out_time_marginal_followup/validated_comparison.csv`, `results.json`, `independent_pilot_checks.csv`, `summary.md`: every setting, including failures.
- `out_time_marginal_reference/results.json`: reference moments, scatter, time refinement and budget checks.
- Both output directories contain manifests with source, model and input hashes. Run the study with `uv run --no-sync python studies/time_marginal_importance.py --outdir NEW_DIRECTORY`, then the reference script with its own fresh output directory. The summary script currently targets the recorded output directory names.

## 15 September 2026 — real O3b ranking: learned PCA priors, BCR and VAE/WAE

**Result: no convincing low-SNR improvement over Gaussian-prior PCA.** The learned PCA mixture accepted fewer single-detector blips, but did not improve low-SNR signal recovery at the separately calibrated thresholds. Adding independent CCSN-like transients to the network denominator did not improve recovery. VAE/WAE results remain inconclusive because some evidence integrals failed their numerical checks.

**Question:** can we combine the PCA evidence approach with Bayesian coherence/glitch rejection to obtain a better ranking statistic, especially for one detector or a weak partner detector? This study uses separate signal, glitch and noise cases; it does not test a signal overlapping a glitch, as in the joint-recovery entry below.

### Data and comparison

- **96 fresh O3b Gravity Spy blips:** 48 calibration episodes from the earlier period and 48 evaluation episodes from the later period, each split equally between H1 and L1. Select ML Blip confidence ≥0.9, catalogue SNR 7.5–30, peak frequency 300–800 Hz and duration ≤0.25 s. The labels are classifier outputs, not verified ground truth.
- **Time-lagged partner data:** host glitch at `t`, partner at `t+128 s`; ordinary-noise controls at host `t−128 s` and partner `t+256 s`. All 384 source intervals are nonoverlapping and the 96 episodes occupy different 4096-s blocks. Retain 24 acquisition failures/exclusions; no score-based or quiet-partner selection.
- **Measured noise:** 4-s strain segments at 4096 Hz, conditioned and analyzed over 300–800 Hz, with a separate 64-s off-source median-Welch PSD for each source. Require valid data and no CBC/burst/detector-characterization hardware injection; continuous-wave hardware injections are not vetoed.
- **Frozen models:** PCA8 signal and blip models with standard-normal coefficients versus previously fitted Gaussian-mixture coefficient priors. No retraining or selection on these evaluation scores. The blip prior was trained on O3a.
- **Injections at SNR 4, 6 and 8:** true single-detector SNR for the single-detector experiment; total network SNR for the network experiment. Evaluation uses 48 distinct validation waveform rows. Repeated SNRs share episode noise, so they are not independent events. These waveforms have historical development exposure; this is not a waveform-family holdout.
- **Conditional network test:** known physical antenna responses and delays, one plus polarization, fixed PSDs. Choose balanced/weak partner responses from a sky bank using PSD sensitivity only, targeting partner/host ratios of 1 and 0.25. Actual waveform-specific detector SNRs are saved. No sky marginalization or upstream trigger search.

### What changes in the Bayesian statistic?

Write `B_S = Z_S / Z_N` and `B_G = Z_G / Z_N` for noise-relative signal and glitch evidences. For one detector, rank by:

```text
ln B_S − ln(0.5 + 0.5 B_G)
```

For the network, use a coherent signal numerator and the product of the detector-local background factors. The extended alternative adds independent CCSN-shaped transients:

```text
ordinary:  ln B_coherent − sum_i ln(0.5 + 0.5 B_G,i)
extended:  ln B_coherent − sum_i ln(0.5 + 0.25 B_G,i + 0.25 B_S,i)
```

The weights are fixed assumptions, not measured population probabilities. This is a controlled comparison of hypothesis sets, not a rerun of every production BCR setting or a calibrated astrophysical probability.

PCA coefficients integrate analytically within each Gaussian component. Amplitude and arrival time integrate numerically, using a signed scalar amplitude prior `Normal(0, (1e−22)^2)` and arrival time `Uniform(−0.25, +0.25) s`. PCA waveforms have variable RMS whereas neural waveforms are normalized: the induced waveform-amplitude priors differ, so this tests complete priors rather than architecture alone.

### Held-out ranking results

For each statistic, choose the larger calibration 90th-percentile threshold from noise and blips, using the higher empirical quantile and strict `score > threshold`. **Evaluation false-positive fractions differ between methods; these are not comparisons at an identical achieved false-alarm rate.** Every count below has denominator **48**.

| Mode and statistic | Signals, SNR 4 | SNR 6 | SNR 8 | Blips accepted | Noise accepted |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Single, Gaussian PCA | 2 | 9 | 22 | 7 | 2 |
| Single, learned PCA mixture | 2 | 7 | 25 | 3 | 1 |
| Network, Gaussian PCA | 7 | 19 | 27 | 0 | 4 |
| Network, learned PCA mixture | 10 | 19 | 29 | 0 | 5 |
| Network, Gaussian PCA + independent CCSN alternative | 5 | 18 | 22 | 0 | 3 |
| Network, mixture + independent CCSN alternative | 6 | 18 | 25 | 0 | 3 |

The single-detector mixture changes SNR-6 recovery by **−4.2 percentage points**, with paired 95% bootstrap interval **[−12.5, +16.7]**. At SNR 8 the change is **+6.3 points [−14.6, +18.8]**. Its reduction in accepted blips is **−8.3 points [−18.8, +4.2]**. The bootstrap resamples whole episodes within detector/period groups and recalibrates thresholds on every draw.

![Recovery changes relative to Gaussian PCA, with paired 95% bootstrap intervals](images/progress_20260915_o3_ranking_difference.png)

*Intervals include threshold recalibration. Small positive point estimates do not establish an improvement; the thresholds also produce different held-out background acceptance rates.*

**Weak partner remains difficult:** at network SNR 6, Gaussian PCA and the learned mixture each recover **2/24**, while the extended mixture statistic recovers **1/24**. In the balanced subset, all three recover **17/24**. These are descriptive subgroup counts using the full calibration threshold.

### Numerical checks and neural outcome

- **All 6,720 recorded PCA evidence occurrences passed** amplitude/time refinement screens of 0.02 nat. Reused background terms appear in more than one case; this is not a count of independent computations.
- **16 selected reference checks:** dense Fourier templates and adaptive amplitude integration agree within **0.001051 nat**. Maximum waveform compression errors are `2.36e−6` in the data inner product and `3.31e−8` relative in the waveform norm. Seven focused tests passed.
- **VAE5/WAE5 subset:** four prespecified episodes per host/period, totaling 16 episodes, eight of them evaluation. Each model has 80 evidence estimates. **9/160 estimates failed** the fixed scrambled-Sobol precision/weight screens. A few samples can dominate these integrals.
- **Both neural models have a failed background integral entering calibration.** Their ranking thresholds are therefore not validated. Retain all estimates and failures; do not interpret provisional neural recovery counts as superiority or infer that the waveform models themselves are necessarily worse.

**Decision and paper scope:** retain Gaussian PCA as the reference. This pilot does not establish improved low-SNR sensitivity, a general detection-volume gain, or a search FAR. A stronger ranking claim needs a larger comparison at matched background acceptance, broader glitch backgrounds and waveform families, and reliable evidence estimates for every challenger. These results do not yet support a paper claiming that WAE/VAE or the learned mixture beats PCA.

**Reproducibility:** local `starccato_lvk` report `docs/o3_gravityspy_prior_test.md`; scripts `studies/o3_gravityspy_acquire.py`, `studies/o3_gravityspy_fetch_parallel.py`, `studies/o3_gravityspy_test.py`, `studies/o3_prior_likelihood.py`, `studies/o3_neural_augment.py`, `studies/o3_prior_reference.py` and `studies/summarize_o3_gravityspy.py`; tests `tests/test_o3_prior_likelihood.py`. Frozen plans, source/data hashes, all 96 episode results, acquisition exclusions, numerical failures, reference checks, ranking tables and subgroup counts are under `out_o3_gravityspy_prior_test/`. The execution-only parallelization amendment preserves the statistical plan.

## 15 September 2026 — coherent signal overlapping a real glitch: PCA pilot

**Result: joint recovery works in these selected cases, but the gain over using only the clean detector is modest.** This is a feasibility result for a possible paper direction, not a demonstrated sensitivity gain or general glitch robustness.

**Question:** can we recover a coherent CCSN signal when a blip overlaps it in one detector? The previous ranking study treated signal and glitch as separate cases. Here the contaminated detector contains `response × signal + glitch + noise`; the other contains `response × signal + noise`.

### Test setup

- **Two real O3b blips:** `H1_403` and `L1_406`, the first available group for each host in the existing frozen confirmation order, without fit-based selection. Two validation waveform rows from the rotating-CCSN catalogue; no retraining or new waveform-family holdout.
- **Six mixed cases:** network SNR 8 and 16 at zero nominal offset, and SNR 16 at +20 ms, for each blip. The offset is relative to the catalogue trigger, not a guarantee of exact peak alignment.
- **Six controls:** signal-only, glitch-only and off-trigger noise for each group. These are **12 cases from two episodes**, not 12 independent events.
- **Frozen PCA8 signal and PCA8 blip models.** Integrate all 16 Gaussian coefficients jointly, retaining the signal–glitch cross terms and posterior correlations. Nested sampling handles four parameters: separate signal/glitch amplitudes and arrival times.
- **Known sky, polarization and glitch host; fixed measured off-source PSD.** Band 300–800 Hz. Signal time prior ±30 ms around the predicted host arrival; glitch time prior ±10 ms. Both log amplitudes have a uniform `[-8, 4]` prior multiplying the existing `1e-21` strain scale. These are pilot assumptions, not the full production model.

Compare joint inference with ignoring the glitch and with using only the clean detector. The clean-detector fit uses the same source prior and predicts the signal in both detectors. All recovery errors use the same PSD-weighted network norm and known injected signal; the real glitch waveform itself is unknown.

### Recovery results

Relative error is `||posterior-mean signal − injected truth|| / ||truth||`; lower is better. Values below come from the initial runs, using 192 posterior waveform draws.

| Glitch host | Network SNR | Offset (ms) | Clean-detector SNR | Joint error | Ignore glitch | Clean only |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 | 8 | 0 | 6.99 | 0.192 | 1.362 | 0.250 |
| H1 | 16 | 0 | 13.97 | 0.127 | 0.705 | 0.127 |
| H1 | 16 | 20 | 13.97 | 0.158 | 0.150 | 0.160 |
| L1 | 8 | 0 | 4.94 | 0.339 | 3.005 | 0.352 |
| L1 | 16 | 0 | 9.88 | 0.264 | 1.315 | 0.283 |
| L1 | 16 | 20 | 9.88 | 0.252 | 1.708 | 0.284 |

Joint waveform overlaps are **0.954–0.992**. Joint inference largely removes the severe bias from ignoring the glitch. The offset H1 case is an exception: ignoring the glitch already reconstructs the signal about as well. Gains over the clean detector are small; H1 at SNR 16 and zero offset is effectively tied. Independent repeats support the broad finding, but some small differences are comparable to posterior sampling variation. For example, the H1 SNR-8 joint/clean errors change from `0.192 / 0.250` to `0.187 / 0.214` in the repeat.

![PCA joint recovery compared with ignoring the glitch and using only the clean detector](images/progress_20260915_joint_pca_recovery.png)

![Joint PCA signal and glitch reconstruction for H1_403 with an SNR-16 injection](images/progress_20260915_joint_pca_reconstruction.png)

*Reconstruction example selected as the first host, SNR 16, zero nominal offset. Blue bands are 90% pointwise signal credible bands conditional on the assumed model; they are not a coverage validation. The dotted glitch curve is an inferred component, not known glitch truth.*

### The hypothesis set matters

Give equal prior mass to noise (`N`), signal (`S`), glitch (`G`) and signal plus glitch (`SG`). The illustrative signal-present odds are:

```text
(Z_S + Z_SG) / (Z_N + Z_G)
```

For the six overlapping injections, the exclusive comparison `Z_S / (Z_N + Z_G)` gives log ratios **−251 to −173**. Allowing `SG` gives signal-present log odds **+9.8 to +118.3**. The exclusive comparison omits the process that generated these data. This simplified comparison is **not a rerun of the production BCR**, whose alternative also includes independent CCSN-shaped transients.

Glitch-only and noise-only controls have weak negative signal-present log odds (**−0.48 to −0.75**). They do not favor adding a signal, but this tiny background sample does not calibrate a detection threshold or false-alarm rate.

### Numerical checks, cost and next step

- **48/48 initial fits passed:** 250 live points, remaining-evidence target `dlogZ = 0.1`, plus direct Fourier likelihood audits. Maximum initial likelihood discrepancy: **1.51e-5 nat**.
- **18/18 independent references passed:** 500 live points, repeating every joint fit and all six mixed-case clean-detector fits. Evidence agreement tolerance was `max(0.5 nat, 3 × combined logZ error)`. This checks numerical repeatability; `dlogZ` does not guarantee mode discovery or bound total evidence error.
- **Three independent tests passed:** joint Gaussian integral/conditional covariance, Fourier correlation normalization/time-shift sign, and retained uncertainty for inseparable signal/glitch components.
- **Median initial joint evidence fit: 5.01 s.** Includes the likelihood audit, but excludes imports, data preparation, correlation tables, waveform reconstruction and reference runs. No matched BayesWave timing or end-to-end speedup claim.

**Paper implication:** simultaneous recovery is worth pursuing, but the strongest claim would require useful information from the contaminated detector when the signal is weak in the clean detector. That is the next targeted test. Broader claims also require more independent episodes and waveform families, uncertain polarization/sky, PSD and prior sensitivity checks, and a matched comparator. Joint signal–glitch inference already exists in BayesWave and in the learned-glitch work discussed below; this pilot does not establish novelty by itself.

**Reproducibility:** local `starccato_lvk` files: `studies/joint_pca_glitch_pilot.py`, `studies/joint_pca_glitch_assess.py`, `tests/test_joint_pca_glitch_pilot.py` and `docs/joint_pca_glitch_pilot.md`. Saved inputs/provenance, posterior samples, evidence checks, figures and the full `assessment.md` are under `out_joint_pca_glitch_pilot/`. Production settings and manuscript were not changed.

## 15 September 2026 — conditional VAE posterior pilot (option B)

**Result: very fast posterior draws, but neither trained model is accurate enough yet.** Both fail all four prespecified comparisons against independently repeated PCA-reference runs. This is a failed first accuracy gate, not a demonstrated inference speedup.

**What did we try?** Train a conditional VAE (CVAE) to map noisy H1/L1 data directly to posterior samples. This is a new inference network, distinct from our existing VAE that generates waveforms inside a sampler. Both the simulator and reference use the **same frozen PCA8 waveform prior**: we are testing approximate inference, not whether a VAE represents waveforms better than PCA.

- Known sky, fixed measured off-source PSDs, simulated Gaussian noise; 300–800 Hz analysis band.
- Infer eight waveform coefficients, amplitude, arrival time and polarization. Arrival offset is restricted to ±10 ms; the pilot log-amplitude prior has width 0.5, narrower than the production prior.
- Train on independent simulations; assess pooled coverage on 256 fresh simulations per model and detailed reference agreement on the first four, selected before inspecting results.

| Inference model | Training time | Warm time for 2,048 joint posterior draws | Reference accuracy checks passed |
| :--- | ---: | ---: | ---: |
| Full CVAE: learns all 11 parameters | 49.5 s | 3.8 ms | 0 / 4 |
| Factorized: CVAE learns 3 nuisance parameters, then analytic coefficient draws | 201.9 s | 13.7 ms | 0 / 4 |

Timings start from prepared 344-component data summaries and exclude acquisition, Fourier projection, compilation and training. The runs used different seeds and training budgets, so differences cannot be attributed to factorization alone.

### How does the PCA reference get a posterior?

PCA provides a **linear waveform model**, not a posterior by itself: `h = mean + Bz`, with eight coefficients having prior `z ~ Normal(0, I)`. The likelihood and priors turn this into Bayesian inference.

At fixed amplitude, arrival time and polarization (collectively `lambda`), the whitened detector data satisfy:

```text
y = m0(lambda) + M(lambda) z + noise,       noise ~ Normal(0, I)
```

Here `m0` is the projected mean waveform and `M` contains the projected PCA basis waveforms, including detector response, amplitude and time shift. Because this is linear in `z`, with Gaussian noise and a Gaussian prior, its conditional posterior is available analytically:

```text
K = I + M^T M
m = K^(-1) M^T (y - m0)
z | lambda, y ~ Normal(m, K^(-1))
```

The implementation uses an 8×8 Cholesky solve rather than explicitly inverting `K`. The full procedure is:

1. **Integrate out `z` analytically** to evaluate the likelihood for each proposed `lambda`.
2. **Run nested sampling** on the three remaining parameters to obtain their weighted posterior samples. This pilot fixes noise scales; the production coherent calculation described below samples five remaining parameters.
3. Resample those weights, then **draw `z` from its data-conditioned Gaussian for each nuisance draw**. These are not prior draws or a single best-fit coefficient vector.
4. Generate a waveform from each joint draw to obtain posterior reconstructions and credible bands.

The resulting joint posterior can be multimodal: it mixes different conditional Gaussians over possible arrival times and polarizations. Only the coefficient calculation is exact; the numerical nuisance posterior still needs convergence and repeat checks. The fourth factorized reference initially failed its repeat check at 500 live points. Two new 1,000-live-point runs agreed and confirmed the CVAE failure.

### Why is the VAE doing badly here?

**Observed:** the networks do not reproduce the event-specific timing and polarization distributions. In the factorized SNR-25 example, the 90% arrival-time interval is **4.34 times wider** than the reference. Drawing the coefficients exactly cannot repair incorrect probabilities assigned to arrival times or polarization modes.

![Full conditional VAE versus PCA reference: arrival time and polarization for all four prespecified cases](images/progress_20260915_conditional_posterior.png)

*Full CVAE pilot: blue is the PCA reference, orange the learned posterior, dotted lines the injected values. The overly broad or misplaced probability is visible even where the true value falls inside a wide interval.*

**Why did coverage look reasonable?** Across the 256 test simulations, nominal 90% marginal intervals covered approximately 86–93% of injected values. This pools different events: even returning the prior can achieve nominal coverage when injections come from that prior. It does not show that the network extracted the information in an individual event. We therefore also checked distribution shapes, interval widths, mean shifts and waveform recovery against the reference.

**Possible causes, not established explanations:** the small network and its data representation may struggle with narrow peaks and multiple modes. In the SNR-25 case, the decoder's timing standard deviation approaches its imposed 0.015 minimum in transformed coordinates; that floor limits timing resolution. Revisiting this floor, using more time-resolved features and testing a more expressive conditional distribution are concrete next experiments. None is a demonstrated fix, and the timing floor alone does not explain the polarization failures.

Independent checks of the Gaussian integral, conditional coefficient covariance, noise projection and detector response passed. This supports diagnosing the learned approximation, but does not prove that all VAEs fail. Training on waveform overlap alone would not establish correct posterior uncertainty or mode probabilities either.

**Decision:** resolve this known-sky accuracy failure before adding sky-position conditioning. These runs do not establish real-noise performance, unseen-waveform-family generalization, evidence estimation or a publishable speed advantage.

**Reproducibility:** local `starccato_lvk` files: `studies/conditional_posterior_pilot.py` and `docs/conditional_posterior_pilot.md`. Saved weights, simulations, reference samples and reports are in `out_conditional_posterior_pilot/` and `out_conditional_posterior_factorized_run1/`; the latter's `reference_refinement/summary.json` records the successful reference repeat and persistent neural failure.

## 15 September 2026 — related work: PCA evidence, GW VAEs and blip models

**PCA + lnZ already has a CCSN precedent: SMEE**

[Powell, Szczepanczyk & Heng — *Inferring the core-collapse supernova explosion mechanism with three-dimensional gravitational-wave simulations* (2017)](https://arxiv.org/pdf/1709.00955)

- **PCA waveform models:** linear combinations of principal components from CCSN simulation catalogues (Sec. III B).
- **Evidence via nested sampling:** compute signal/noise Bayes factors and compare explosion mechanisms (Sec. III C). Also test coherent versus incoherent hypotheses and glitch models for transient rejection (Sec. III D).
- **Relevance to us:** PCA-based CCSN evidence and Bayesian glitch rejection are established ideas. This paper is a precedent for PCA + NS; it does not establish our particular Gaussian-coefficient analytic marginalization.

**VAEs have also been used for GW inference**

[Gabbard et al. — *Bayesian parameter estimation using conditional variational autoencoders for gravitational-wave astronomy* (arXiv:1909.06296; first posted 2019)](https://arxiv.org/pdf/1909.06296)

- **Conditional VAE:** noisy binary-black-hole data → approximate posterior samples for physical source parameters. Train once over a chosen prior, then reuse for fast inference.
- **Different role from our VAE:** their decoder produces parameter distributions conditioned on data; ours generates waveform shapes used inside a likelihood.
- **Posterior estimation, not a direct lnZ result:** the paper explicitly sets aside the evidence normalization for parameter estimation (Eq. 1 discussion). Its VAE training objective does not supply our signal/glitch Bayes factors.

**Constructing a blip-glitch model from real data**

[Malz & Veitch — *Joint inference for gravitational wave signals and glitches using a data-informed glitch model* (arXiv:2505.00657v2)](https://arxiv.org/html/2505.00657v2)

- **Training data:** 1,785 O1 Gravity Spy blips; bandpass 20–400 Hz, whiten, cut to 1/8 s and apply a Hann window (Sec. III.1–2).
- **Waveform basis:** SVD compression retaining 97% of the total training power; 12 basis coefficients for their chosen setup.
- **Learned prior:** train a normalising flow on the joint coefficient distribution. Generate a glitch via `Gaussian draw → inverse flow → coefficients → linear combination of SVD basis waveforms` (Sec. III.3; Fig. 2).
- **Inference:** unwhiten with the analysis-data ASD; add amplitude and time-shift parameters. Bilby + Nessai nested sampling jointly fits signal and glitch and computes model evidences (Sec. III.4).
- **Connection to us:** a concrete precedent for learning a glitch prior over a compact linear basis. Their flow prior allows non-Gaussian coefficient distributions; our current Gaussian PCA prior enables the analytic coefficient integral described below. That analytic shortcut does not directly carry over to their flow prior.

**Implication for our paper:** cite all three precedents. Focus the contribution on the tested CCSN/glitch hypotheses, ranking trade-offs, numerical reliability and computational cost—not simply “PCA + evidence”, “VAE for GWs” or a learned glitch model.

## 14 September 2026 — main progress

- **Do we need a VAE? Probably not for this paper.** No established network-ranking advantage over PCA in the 98-group comparison. Maybe we keep it as a secondary comparison.
- **VAE is slower:** median matched-case cost **3.17× PCA**; median analysis times **11.41 vs 3.47 min**. Includes repeats/audits. excludes acquisition, initialization and queues.
- **NUTS + MorphZ unreliable in the affected runs:** multimodal posteriors, chains stuck in different modes. good ``within mode'' convergence does not give correct mode weights. MorphZ cannot fix missing posterior coverage. Sadness.
- **NS is usable:** PCA completed **285 cases / 95 groups**.
- **Use PCA8:** Gaussian coefficients integrated analytically. NS handles remaining parameters. Simpler, cheaper, adequate for current ranking study—not proof of universally better waveform modelling.

**How is PCA lnZ calculated? (15 September)**

- **Partly analytic; we still use nested sampling.** PCA waveform: `h = mean + Bz`, with eight Gaussian coefficients `z ~ Normal(0, I)`.
- **Analytic part:** at fixed amplitude, arrival time, polarization and detector noise scales, the likelihood is Gaussian in `z`. Integrate all eight coefficients exactly using an 8×8 matrix solve and log-determinant. No sampling of `z` needed.
- **Numerical part:** NS integrates the resulting likelihood over the remaining parameters. For coherent H1/L1: **five parameters**—log amplitude, arrival time, polarization, and two log noise scales. For each detector-local transient: **three**—log amplitude, arrival time, and one log noise scale. Sky position is fixed.
- **Why faster:** remove eight waveform dimensions from NS and avoid repeated neural-network decoding. The remaining posterior can still be difficult; keep the numerical checks.
- **Assumption:** linear waveform model + Gaussian coefficient prior. Per-waveform renormalization would break this linearity. The saved evidence terms are relative to the noise evidence, `ln(Z_model / Z_noise)`.

Code: [analytic Gaussian integral](https://github.com/starccato/starccato_lvk/blob/e562e2ac3a15acd31083c45f5773c8c4d5327ea2/studies/evidence_comparison_models.py#L183), [remaining parameters and likelihood](https://github.com/starccato/starccato_lvk/blob/e562e2ac3a15acd31083c45f5773c8c4d5327ea2/studies/evidence_comparison_models.py#L197), [nested-sampling runner](https://github.com/starccato/starccato_lvk/blob/e562e2ac3a15acd31083c45f5773c8c4d5327ea2/studies/evidence_comparison.py#L30).

**Other things figured out / done**

- **Fixed blip training leakage:** split by physical event before denoising/sign augmentation. retrained three VAE candidates. Still no clear blip-VAE advantage.
- **Fixed taper leakage:** 10 ms → 0.4 s taper. substantial improvement in affected backgrounds/injection scores.
- **Better alternative hypothesis:** include independent CCSN-shaped transients, so a CCSN-like glitch need not favour the coherent signal model.
- **Confirmation trade-off:** lnBCR improves signal/blip AUC **0.305 → 0.957** versus recovered SNR, but worsens signal/background AUC **0.948 → 0.869**. Different blip/injection loudness distributions.
- **Keep full waveforms:** early-only / split-tail models gave no consistent improvement. tail representation and timing remain imperfect.
- **Scope:** selected blips, restricted CCSN catalogue, known sky, synthetic detector pairing. No calibrated search false-alarm rate or unseen-family validation yet.

**Plots**

![PCA vs VAE: development ROC](images/progress_20260914_pca_vae_roc.png)

![Multimodality: chains in the same vs different basins](images/image52.png)

![Confirmation: lnBCR vs recovered SNR](images/progress_20260914_confirmation_roc.png)

![PCA posterior reconstructions](images/progress_20260914_reconstruction.png)

*The posterior reconstructions are illustrative, not a coverage test.*


BTW here is some plots from the richers catalog of "signals" that look like glitches:

<img width="1620" height="1440" alt="image" src="https://github.com/user-attachments/assets/b209beae-1eaa-4bf6-9efa-5cbf89398671" />

Comparing all 1,129 waveforms used against the H1 reconstruction:

Training archive row | Normalized overlap
-- | --
800 | 0.9930
642 | 0.9928
1670 | 0.9907



## 7th Sept

The posteriors are NOT normally distributed as I previously thought.   
As the SNR decreases, the posteriors become multimodal. I guess this makes sense.

In 50 injections with SNR \~10, running a simple optimiser with 100 different random seeds/init points, we find \~15-20 different optima. Yikes.

The issue is \-- we kindof need to demonstrate our method ON the low-SNR cases (high SNR is easy and can be done with plenty of methods \-- dont need bayesian inference for high SNR events). 

NUTS \+ HMC suck at multimodal. This leads to bad MorphZ estimates (morphZ is given a bad posterior)  
To me, this means switching to NS.... Non ideal as in the current configuration this takes 30min. 

I think there are some ways we can improve this... In transit atm more next week. 

Some plots:

Running two chains of the sampler using different "optima" as the starting point:

![][image1]

We could run both chains from the same optima, and we will be stuck in one mode:   
![][image2]

## 4th Feb

- Why Capacity VAE? – supposedly because of disentanglement, get intuition  
    
- Real LVK noise – we missclassify signal → glitch 81 times, Why? Real non-stationarity? Get a metric to check.  
- 

## 

## 5th Dec

Anyways, here are the results:

**Flat-PSD (simulated noise)​**  
​![][image3]

Real LVK noise:​  
![][image4]

Some posterior predictions:

Prior:   
​![][image5]

Posterior: ​

​​![][image6]

​

​  
Failed case example: 

Note that the signal injection is **below the PSD**.   
Yet the 'excess power' SNR is still \~50  
![][image7]  
**This might be due to some \_actual\_ nonstationarity**

## 

## 

## 4th Dec

* LnZ vs SNR was failing sometimes for real LVK noise and gaussian stationary noise…   
* Decided to go back to the VAE training…  
* Found that the decoder was garbage, lots of latents were dead.  
* Fixed the decoder (yay nice catch matt\!). But now we need to explore the latent vector size to be used.

We originally observed that ln Z versus SNR occasionally failed to behave correctly when applying the VAE likelihood on both real LVK noise and idealised stationary Gaussian noise.  
 This pointed to the possibility that the learned latent likelihood geometry was not well conditioned, rather than a problem with the samplers themselves.

1\. Decoder diagnosis and fix  
Inspection of the original VAE showed that:

* The decoder was over-parameterised and poorly regularised.  
* Multiple latent dimensions were effectively unused (“dead”) or strongly correlated.  
* The posterior geometry contained narrow correlated degeneracies that are difficult for MCMC and nested sampling to explore robustly.

We addressed this by:

* Adding LayerNorm and dropout to the decoder.  
* Reducing excessive depth.  
* Rebalancing the β-VAE regularisation.

After these architectural fixes, all latent dimensions became active. but this raised a new question: How many latents should we actually keep for inference?  
Using too many dimensions risks reintroducing geometry problems (correlations), while too few might suppress reconstruction fidelity or class separability.

2\. Quantitative exploration of latent dimension  
We performed a systematic scan over latent dimensionality using three independent diagnostic panels.

Figure 1: Disentanglement / geometry diagnostics  
![][image8]

Metrics:

* Total Correlation (TC): multivariate dependence of the latent space (lower \= more factorised).  
* Max off-diagonal correlation: worst covariance coupling between any latent pair.

Findings:

* For small z ≲ 4–6:  
  * TC ≈ 0–1 (near-factorised latent distributions).  
  * Max |corr| ≲ 0.2–0.3 (weak inter-dimension coupling).

* For z ≳ 8–16:  
  * TC increases rapidly (orders of magnitude).  
  * Max correlation reaches ≳0.6–0.8.

Interpretation:

* Latent spaces are well-behaved and sampler-friendly at small dimensionality.  
* Larger latent dimensions do not provide new independent descriptive power — instead they introduce strong correlations and poor geometry.

Figure 2: Cross-model separability

![][image9]  
Metrics:

* Linear discriminant ROC-AUC: how well CCSNe vs Blip populations can be separated in latent space.  
* Gaussian Jensen–Shannon divergence (JSD): global distributional separation under Gaussian approximation.

Findings:

* At z ≈ 2–3: Moderate separability (AUC ≈ 0.7–0.85).  
* At z ≈ 4–5: Strong separability emerges (AUC ≳ 0.9), JSD increases noticeably.  
* At z ≥ 6: Separation becomes essentially perfect (AUC ≈ 0.98–1.0), JSD continues to grow.

Interpretation:

* Low-dimensional latent spaces already contain sufficient information to discriminate populations.  
* Increasing z mainly amplifies redundancy rather than fundamentally improving discrimination.

Figure 3: Reconstruction and KL behaviour  
![][image10]

Metrics:

* Train/validation reconstruction loss.  
* Total KL divergence at the final epoch.

Findings:

* Reconstruction loss decreases rapidly up to z ≈ 4–5 and then saturates.  
  * Beyond this point, gains are marginal.  
* Total KL divergence plateaus near \~4 nats for all z.  
  * This shows that the VAE models a fixed total information content;  
     increasing the number of latents merely spreads that same information across more correlated dimensions.  
* No evidence of new information capacity at large z, only more complex geometry.

3\. Combined conclusions  
Taken together, all diagnostics converge to the same picture:

1. Effective intrinsic dimensionality of the waveform morphology is low, ≈ 4–6 latent dimensions.  
2. Reconstruction fidelity saturates at small z; larger dimensions give negligible improvement.  
3. Discriminative power is already near optimal at z ≈ 4–5.  
4. Latent geometry degrades rapidly at large z due to escalating total correlation and pairwise coupling, harming PE and nested sampling performance — the likely cause of the inconsistent ln Z vs SNR observed originally.

Plan  
**Use VAEs with latent dimension z ≈ 4–6.**

Training with Z=5:

* KL: train/val KL climb smoothly and then sit just under C (\~3.6–3.8). That’s exactly what we want from capacity-style training: the model uses most of the allowed information but doesn’t blow past it.  
* Recon loss: monotonic decrease, train and val are nearly on top of each other the whole way. No obvious overfitting, if anything we could probably stop a bit earlier than 1200–1300 epochs.  
- So the optimisation looks stable and well-behaved  
* 5/5 active dims (KL ≥ 0.1), 80% KL in 4 dims, 90% in all 5\.  
* mean |corr| \= 0.039, max |corr| \= 0.106  
* Total correlation TC \= 0.016

Good cause:

* TC \~ 0 and max corr \~ 0.1 means the latent is almost perfectly factorised.  
* All dims contribute, but none are strongly entangled.

![][image11]![][image12]![][image13]![][image14]![][image15]![][image16]

## Nov 28th

Some things to do:

- ~~Make the encoder and decoder symmetric.  Double check the number of neurons in the first layer of the encoder.~~    
  - ~~Try 3 layers in each.  256 \-\> 128 \-\> 64 for encoder.  Then 64 \-\> 128 \-\> 256 for decoder.  Use LeakyReLU as nonlinear activation in all but the final layer of each neural net.~~   
  - Test 16 and 32 dimensions in the bottleneck for both VAEs.    
- Plot of NS vs NUTS+MorphZ showing they are comparable. Some timings on the speed too?  
- Plot of glitch encoded in SN VAE. Is it an outlier?  Likewise for signal in glitch VAE.    
- Side by side plot of SN vs glitch to show similarity.  
- SNR \[10, 100\] should be a good range for SN.  log BF vs SNR plot.  
- Double check validation loss is going down parallel to training loss.


## Nov 12th 

***– from email thread oct 10 —***  
Right now, in the presence of a real glitch in LVK data  
\> log BF(CCSNe vs (Blip, Noise)) is favouring the CCSNe model (sadness).  
**This is incorrect – our model seems to think the glitch is a signal**

For this real glitch:  
![][image17]

CCSNE log\_evidence: \-12,203.5733  
BLIP log\_evidence: \-13,804.6025  
Noise log\_evidence: \-17,019.2089  
log\_BF(CCSNE vs Noise): 4,815.6356  
log\_BF(BLIP vs Noise): 3,214.6064  
log\_BF(CCSNE vs BLIP): 1,601.0292  
**log\_BF(CCSNE vs (BLIP, Noise)): 1601.7223 \<-- BAD, we want this to be low**  
CCSNE-Matched Filter SNR: 113.104

## 

## 

## Sept 5th

Things finally working with real LVK noise

CCSNE log\_evidence: \-90.6129  
BLIP log\_evidence: \-390.0266  
Noise log\_evidence: \-472.3214  
Log Bayes Factor (CCSNE / (Noise \+ BLIP)): 771.7352

![][image18]  
![][image19]

![][image20]

## July 22

Glitch DB: [https://zenodo.org/records/5649212\#.YrHBzC0lNQL](https://zenodo.org/records/5649212#.YrHBzC0lNQL)

## May

- Mehdi had cool idea about training a ‘noise’ VAE  
  - Source-agnostic gravitational-wave detection with recurrent autoencoders  
  - [https://iopscience.iop.org/article/10.1088/2632-2153/ac5435/ampdf](https://iopscience.iop.org/article/10.1088/2632-2153/ac5435/ampdf)  
  - Potential followup for a low-latency search  
- Question about PSD

|  | Data: glitch | Data: Signal |
| :---- | :---- | :---- |
| Model: Glitch | ![][image21] | ![][image22] |
| Model: CCSNe | ![][image23] | ![][image24] |

## ![][image25]

## 

## April

Nested sampling: 

- More success with from numpyro.contrib.nested\_sampling import NestedSampler 

![][image26]

Length mismatch between the Lopez et al glitches  \+ Richers signals:   
![][image27]

Padding, alginging, truncating to len of 512 :   
![][image28]

Im thinking about padding the CCSNe signal training set to match the length of the glitches.   
Im also tempted to window the CCSNe and Glitches between \[-0.05,0.05\], and apply a tukey window. 

Then I'll retrain both the CCSNe \+ Glitch VAE, making the VAEs easier to compare. 

![][image29]

Glitch modelling:  
`Simulating transient noise bursts in LIGO with generative adversarial networks`  
[`https://arxiv.org/pdf/2203.06494`](https://arxiv.org/pdf/2203.06494)

`Simulating Transient Noise Bursts in LIGO with gengli`  
https://arxiv.org/pdf/2205.09204

|  |  |
| :---- | :---- |
| [https://arxiv.org/html/2311.09159v2](https://arxiv.org/html/2311.09159v2) Assessing and Mitigating the Impact of Glitches on Gravitational-Wave Parameter Estimation: a Model Agnostic Approach (Ghonge et al ‘24, inlc Meg, Neil, Tyson)  | ![][image30] |
| “DeepExtractor”, Dooney ‘25 ([https://arxiv.org/html/2501.18423v1](https://arxiv.org/html/2501.18423v1)) → | ![][image31] |
| [https://par.nsf.gov/servlets/purl/10337270](https://par.nsf.gov/servlets/purl/10337270) **Transient glitch mitigation in Advanced LIGO data (JD et al 2021**  |  |
|  |  |

Some other relevant literature: 

- [https://journals.aps.org/prd/abstract/10.1103/PhysRevD.106.042006](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.106.042006) (Accurate modeling and mitigation of overlapping signals and glitches in gravitational-wave data)  
- Modeling compact binary signals and instrumental glitches in gravitational wave data  
  - [https://arxiv.org/pdf/2101.01200](https://arxiv.org/pdf/2101.01200)  
- [https://dcc.ligo.org/public/0176/T2100202/001/LIGO\_SURF\_Final\_Report.pdf](https://dcc.ligo.org/public/0176/T2100202/001/LIGO_SURF_Final_Report.pdf)  
- [https://pure.port.ac.uk/ws/portalfiles/portal/82578100/Quasiphysical\_model\_for\_removing\_short\_glitches.pdf](https://pure.port.ac.uk/ws/portalfiles/portal/82578100/Quasiphysical_model_for_removing_short_glitches.pdf)  
- [https://journals.aps.org/prd/abstract/10.1103/PhysRevD.107.024030](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.107.024030)  
- [https://indico.cern.ch/event/658267/papers/2868647/files/8356-Machine\_Learning\_for\_transient\_noise\_event\_classification\_in\_LIGO\_and\_Virgo.pdf](https://indico.cern.ch/event/658267/papers/2868647/files/8356-Machine_Learning_for_transient_noise_event_classification_in_LIGO_and_Virgo.pdf)  
- [https://arxiv.org/pdf/1803.11346](https://arxiv.org/pdf/1803.11346)  
- https://academic.oup.com/mnras/article/520/2/2983/7028786?login=true

Typical parameters for blip glitches include:

* Central frequency (`f0`) between 20-1000 Hz  
- Quality factor `Q` around 9  
- Duration of \~10 ms (0.01s) embedded in a 0.1s window

Avi’s JSD computations not matching the ‘24 GAN paper:

| From GAN paper | Avi’s attempt at recreating (full Richers data) |
| :---- | :---- |
| ![][image32] Comparing GAN vs Tarin’s VAE | ![][image33] |

## 

| Gradients |
| :---- |
| ![][image34] |

## Nested sampling; 

- [https://jaxns.readthedocs.io/en/latest/](https://jaxns.readthedocs.io/en/latest/)  
- 

## 

## 18 March

- Characteristic strain (see GWPlotter)   
- Our ML model is covering the bounce well – not the stochastic part   
  - Maybe thats ok  
  -  How do we quantify?   
  - Bin signal in time – compute fraction of signal in model  
  - Majority of SNR/energy is in the bounce   
  - Duration of the bounce independent   
  - Define the duration of the bounce in the different waveforms   
  - [p.maturana.russel@aut.ac.nz](mailto:p.maturana.russel@aut.ac.nz) suggests “Coverage at the bounce?  
  - 2D simulations should be fine at the bounce.  
- EM makes GW search bust?  
  - MA: galactic supernova – not detected at 5 sigma   
  - Come with a method where we can confidently detect a supernova (not a glitch)  
  - Improving measurement of significance   
- Some collapse – no EM (yes neutrino)  
  - Potentially invisible supernova   
  - If in galactic plane –   
- Maybe we can still sell an independent GW-supernovae search / followup search.   
    
- **Galactic supernova not detectable at 5 sigma… Can we improve this?**


  
Discussion items:

- Project goals  
- Our surrogate model isnt 99% accurate – but is that ok for model comparisons?  
- Suggestions on how we can demonstrate the ranking stat![][image35]  
- 

| SIGNAL ![][image36] | GLITCH ![][image37] |
| :---- | :---- |

## 

## 

## 14 March, 2025

**Discussion items:**

- VAE vs PCA  
- Mehdi’s analytical LnZ   
- Patricio’s LnZ test   
- Nelson \+ Marie-Anne interested in chatting 

– GRADIENT PLOTS For diagnostics 

Avi to code up NZ lnZ 

**VAE vs PCA**

**![][image38]**![][image39]

## 

## 

## 7 March, 2025

Patricio: 

- what happens if the we 256 latent vectors? 

Medhi: 

- Bayes Facors distributiuoins for latent vectors? 

Matt: 

- If reconstruction is not great sometimes PE is still gives a better reconstruction   
- Examples of poor coverage  
- Use the mean of the encoded z   
- Vanishing gradients?  

### **Updates:**

Posterior predictive coverage:

| Using validation dataset | Using generated data  (we have true signal, true z)  | Using generated data (we have true signal, true z)  |
| :---- | :---- | :---- |
| ![][image40] | ![][image41] | ![][image42] |

[Coverage](https://github.com/starccato/starccato_jax/blob/fe4bd4130ca46c53c5087927a8cad7d33a01f01b/src/starccato_jax/credible_intervals.py#L80): mean(lower\_qtl \<= true\_signal) & (true\_signal \<= upper\_qtl)       
\[lower\_qtl → 0.05, upper\_qtl → 0.95\]  
     
[PP-plot:](https://github.com/starccato/starccato_sampler/blob/main/src/starccato_sampler/pp_test.py) 

- Compute fraction of posterior samples\<  true value.   
  - → empirical cumulative distribution function (ECDF)-based measure of how well the posterior distribution recovers the true injected parameters.  
- If the inference is well-calibrated, these values should be **uniformly distributed** between 0 and 1\.  
- If the posterior is biased, the credible levels will systematically deviate from uniformity.

A perfectly calibrated posterior should have **credible levels distributed uniformly in \[0,1\]**. To check this, we:

1. **Generate an expected uniform cumulative distribution** (diagonal line in the P-P plot).  
2. **Plot empirical credible levels**: For each dataset, compute how many samples fall below different credible interval thresholds.  
3. **Perform a Kolmogorov-Smirnov (K-S) test**:  
   * This checks whether the empirical distribution deviates significantly from a uniform distribution.  
   * A large p-value suggests the posterior is well-calibrated, while a small p-value indicates systematic bias.

**Fancier ML model**  
…seems unnecessary? [https://github.com/starccato/starccato\_jax/pull/1](https://github.com/starccato/starccato_jax/pull/1)

**Even with low noise, latent vectors not centered at true?**   
**![][image43]**

### **Questions:**

1. **How can we determine latent vector size?** 

Currently, I plot the loss (both reconstruction loss and KL divergence) against different latent sizes → help identify the point where increasing latent dimensions no longer significantly improves performance.

Additionally, we could:

* Compare the “Silhouette score” for different latent dimensions to assess cluster quality  
* Use the adaptive compression method to dynamically adjust latent size during training ?  
* Can we visualize the latent space using t-SNE or UMAP for different latent sizes?

FONDUE paper (2023) [https://openreview.net/pdf?id=x9S5kdaQkkY](https://openreview.net/pdf?id=x9S5kdaQkkY)  
*“FONDUE: an algorithm which quickly finds the number of latent dimensions after which the mean and sampled representations start to diverge (i.e., when passive variables are introduced), providing a principled method for selecting the number of latent dimensions for VAEs and autoencoders.”*

2. **Is my VAE latent space disentangled?** 

A disentangled latent space is one where each dimension corresponds to a single semantic factor of variation and different dimensions represent non-overlapping concepts. VAEs can be trained and designed specifically to produce latent spaces with disentangled representations.  
[https://arxiv.org/pdf/1804.03599](https://arxiv.org/pdf/1804.03599), https://github.com/YannDubs/disentangling-vae

Plot correlation: [https://openaccess.thecvf.com/content\_CVPR\_2019/papers/Zheng\_Disentangling\_Latent\_Space\_for\_VAE\_by\_Label\_RelevantIrrelevant\_Dimensions\_CVPR\_2019\_paper.pdf](https://openaccess.thecvf.com/content_CVPR_2019/papers/Zheng_Disentangling_Latent_Space_for_VAE_by_Label_RelevantIrrelevant_Dimensions_CVPR_2019_paper.pdf)

Many metrics: [https://arxiv.org/pdf/2012.09276](https://arxiv.org/pdf/2012.09276)  
![][image44]  
![][image45]![][image46]

3. **How do we check the VAE model accuracy?**  
* Visual check \+ JSD like used in GAN paper  
* [Fréchet Inception Distance (FID)](https://en.wikipedia.org/wiki/Fr%C3%A9chet_inception_distance) between generated and real waveforms?  
* Overlap between generated and real waveforms?   
* This paper talks about “MMD” and “RJSD” as better metrics to compare?   
  * [https://arxiv.org/pdf/2305.16446](https://arxiv.org/pdf/2305.16446)

4. **Posterior/Evidence Estimation Accuracy**

To demonstrate the accuracy of the MCMC-based posterior estimation:

* Plot posterior predictive checks: overlay reconstructed signals on the original data  
* Calculate the coverage probability of the 95% credible intervals for a set of test signals  
* Show trace plots and autocorrelation plots to demonstrate MCMC convergence


And for evidence: 

* For some simulations, show that SS evidence, NS evidence, Etc match up

Max’s paper (BCR)  
[https://arxiv.org/pdf/1803.09783](https://arxiv.org/pdf/1803.09783)

—-   
Train glitch model:

* https://arxiv.org/pdf/1803.11346

### **Other:**

- Mehdi had an idea about model averaging.. 

## 

## 

## 21 Feb, 2025

![][image47]![][image48]  
![][image49]

1. **Evidence Calculations**  
   * Stepping stone \+ Gaussian approx: fast  
     1. Can we do smth like:   
     2. Z \= L(d|MAP) prior(MAP)/  p(MAP|data)  
     3. [https://github.com/starccato/starccato\_sampler/blob/main/src/starccato\_sampler/evidence/gaussian\_approximation\_evidence.py](https://github.com/starccato/starccato_sampler/blob/main/src/starccato_sampler/evidence/gaussian_approximation_evidence.py)  
        1. Patricio – Avg posterior sample  
           1. Za \= avg(   
           2. Harmonic mean \+ normalizing flow: slow  
           3. TODO [p.maturana.russel@aut.ac.nz](mailto:p.maturana.russel@aut.ac.nz)  
2. **LVK Response Function \+ Bilby**  
   * Analysis now takes \~5 minutes  
   * Speed optimizations?  
3. **Next Steps & Action Items**  
- Coverage for reconstrutions \+ posterior predictive   
- VAE-BF better than SNR   
- Timing wise similar   
- Evid(signal) vs \[Evid(glitch) or Evid\[noise\]\]  
- VAE – Sine-gaussian glitch model   
- **Why is it running so slow in bilby?**  
- Can we do this *without* the response function, a 1-detector case…

4\. VAE std \== 1 for z

Section1 : 

How do we demonstrate that the fit is good enough? 

- JSD comparison with validation  
- Continuity aspect – how can we quantify? 

Compute coverage at different SNRs and L2 error 

**QS – are BF/LnZ incorrect if coverage is incorrect?** 

MATT:   
Fittingn the VAE – estimating mean and var of latent distributions 

- Often STD \== 1 …. Why dont all posterior distributions of Z have STD \=1? 

Patricio:

- Expensive model → 80% for VAE-surrogate   
- VAE-surrogate → simulate model

Inputs: Physics Parameters → Expensive model → Outputs: real signals \[TRAINING\]  
Inputs: LATENT VECTOR Parameters → VAE-Surrgoate → Outputs: surrogate Signals 

Latent vector \!= Physics parameters 

Matt asks:  
	– what happens when we feed in noise to datastream? 

- **Use VAE akin to a classifier**  
- 

## ![][image50]

https://medium.com/geekculture/variational-autoencoder-vae-9b8ce5475f68

## 

## 7th Feb, 2025

Discussion points:

- [https://starccato.github.io/starccato\_jax/](https://starccato.github.io/starccato_jax/)  
- How do we want to pitch this work? 

![][image51]  
![][image52]

## 

What plots do we want? 

- JSD of GAN vs Truth and VAE vs Truth \- Done  
- Signal reconstruction using PPD  
- Loss vs number of latent dimensions  
- PE for 8 (??) latent dimensions   
- Histograms of evidences (https://arxiv.org/abs/1803.09783)

Evidence calculation?  
![][image53]

## Oct 25, 2024

**Discussion points**

* Matched filter SNRs:   
  * [https://github.com/nz-gravity/burst\_search\_pipeline/blob/main/docs/examples/supernova.png](https://github.com/nz-gravity/burst_search_pipeline/blob/main/docs/examples/supernova.png)  
* Contacted Mly – amin given some scripts   
  *   
* Search papers are quite involved …   
  * we’ll need to do *alot* for it to be published i think?   
* [\- Powell et al '24, Determining the core-collapse supernova explosion mechanism with current and future gravitational-wave observatories](https://arxiv.org/pdf/2311.18221)  
* [\- Faisal et al '24, Search for core collapse supernovae signals in LIGO’s third observation run using a network of gravitational wave detectors integrated with a multiclass convolutional neural network](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.110.064055)  
* [\- Mishra et al '24, Gravitational Waves Detected by a Burst Search in LIGO/Virgo’s Third Observing Run](https://arxiv.org/html/2410.15191v1)  
* \- [Sasaoka et al '23 Visualizing convolutional neural network for classifying gravitational waves from core-collapse supernovae,](https://arxiv.org/pdf/2310.09551)  
* [\- Iess et al '23, LSTM and CNN application for core-collapse supernova search in gravitational wave real data](https://arxiv.org/pdf/2301.09387)  
* [\- Boudart '22, A convolutional neural network to distinguish glitches from minute-long gravitational wave transients](https://arxiv.org/pdf/2210.04588)  
* [\- Iess et al '20, Core-Collapse supernova gravitational-wave search and deep learning classification](https://iopscience.iop.org/article/10.1088/2632-2153/ab7d31/pdf)


    
- How do we proceed?   
  - Search pipeline:  
    - Simulate data, Find triggers, COmpute matched-filter SNR, rank?  
  - Tarinn to give avi VAE code – not working   
    

[Training Generative Adversarial Networks with Limited Data](https://arxiv.org/pdf/2006.06676)

## 

## 

## Oct 11, 2024

**Discussion points**

* Pipeline:  
  * Use CNN on both channels to find ‘triggers’  
  * On co-incident triggers, model comparison statistic using starcatto VS sine-gaussian?  
  * Rank triggers?   
      
* NSF Challenge:  
  * Has other ‘things’ in the datastream.. Not just bursts  
  * Maybe not ideal place to test our pipeline :(   
      
* CNN work – is it better then MLy?  
  * ​​https://arxiv.org/html/2009.14611v4

**Action items**

- [ ] Tarin and Matt to discuss about VAE for generating CCSN signals  
- [ ] Avi – to compute SNR using 100 randomly sampled Starcatto signal, compare against sine gaussian   
- [ ] Patricio \+ Mehdi – talk about CNN code – available in python?

</details>

[image1]: images/image1.png
[image2]: images/image2.png
[image3]: images/image3.png
[image4]: images/image4.png
[image5]: images/image5.png
[image6]: images/image6.png
[image7]: images/image7.png
[image8]: images/image8.png
[image9]: images/image9.png
[image10]: images/image10.png
[image11]: images/image11.png
[image12]: images/image12.png
[image13]: images/image13.png
[image14]: images/image14.png
[image15]: images/image15.png
[image16]: images/image16.png
[image17]: images/image17.png
[image18]: images/image18.png
[image19]: images/image19.png
[image20]: images/image20.png
[image21]: images/image21.png
[image22]: images/image22.png
[image23]: images/image23.png
[image24]: images/image24.png
[image25]: images/image25.png
[image26]: images/image26.png
[image27]: images/image27.png
[image28]: images/image28.png
[image29]: images/image29.png
[image30]: images/image30.png
[image31]: images/image31.png
[image32]: images/image32.png
[image33]: images/image33.png
[image34]: images/image34.png
[image35]: images/image35.png
[image36]: images/image36.png
[image37]: images/image37.png
[image38]: images/image38.png
[image39]: images/image39.png
[image40]: images/image40.png
[image41]: images/image41.png
[image42]: images/image42.png
[image43]: images/image43.png
[image44]: images/image44.png
[image45]: images/image45.png
[image46]: images/image46.png
[image47]: images/image47.png
[image48]: images/image48.png
[image49]: images/image49.png
[image50]: images/image50.png
[image51]: images/image51.png
[image52]: images/image52.png
[image53]: images/image53.png

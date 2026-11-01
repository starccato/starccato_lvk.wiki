# VAE regularisation and posteriors — technical results

[Meeting notes](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors) · [Models and training](https://github.com/starccato/starccato_lvk/wiki/Models_and_training)

These are the existing experiments and supporting results moved from the meeting page. The original numerical findings, plots, references and section headings are retained. The two additional figures replot saved results; no new training or inference was run.

## Two views of existing results

![Saved reconstruction and prior-draw results for capacity, beta-zero and beta-one VAEs.](images/meeting_results_20261102_v2/reconstruction_and_prior.png)

*Each marker is one training seed. Left and right: held-out encoder-mean reconstruction. Middle: Gaussian-prior draws compared with a known synthetic chirp family. Grey dashed and dotted lines show training-only PCA4 and PCA16. Richers has seven held-out waveforms. These are not event-posterior or ROC results. [Data and methods](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/meeting_results_20261102_v2/README.md) · [PDF](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/meeting_results_20261102_v2/reconstruction_and_prior.pdf).*

![WDG pilot BCR scores for two injected signals, one glitch and one noise observation, with PCA and VAE models.](images/meeting_results_20261102_v2/wdg_pilot.png)

*The SNR-4 injection ranks below both displayed backgrounds in both WDG setups. Whiskers are the reported internal numerical standard error, not a global convergence guarantee. The injections share a source waveform and source block; the four observations do not establish an ROC curve or population performance. [Scores](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/meeting_results_20261102_v2/wdg_pilot_scores.csv) · [PDF](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/meeting_results_20261102_v2/wdg_pilot.pdf).*

## Previous experiments

### 1. What does changing β do?

- The usual objective is **reconstruction error + β × KL**. KL penalizes differences between the encoder distribution and the standard-normal latent prior.
- **β=0:** removes that penalty. The encoder can retain more waveform information, but its codes need not match the prior used to generate new waveforms.
- **β=1:** keeps the penalty. Its strength depends on the units and scaling of the reconstruction term; “1” is not a universal optimum.
- **Our default training code uses a different, capacity objective:** `MSE + 5 × max(KL − C, 0)`, with the KL budget `C` rising to 12 nats. Changing `beta` alone has no effect in this mode.
- **The matched test correctly disabled capacity mode for β=0/1**, keeping architecture, splits, initializations and training budget fixed. It compared objective forms, not every released checkpoint.

![Matched reconstruction comparison for time shifts, chirps and Richers waveforms, including stronger PCA ranks and both neural training seeds.](images/vae_questions_20261102_v1/beta_reconstruction.png)

*Figure 1. Encoder-mean reconstruction error; lower is better. Whiskers show the two-seed range, not population uncertainty. Logarithmic axes; the time-shift panel has a wider range. Richers has only seven held-out waveforms. [Data](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/vae_questions_20261102_v1/regularisation_metrics.csv) · [PDF](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/vae_questions_20261102_v1/beta_reconstruction.pdf).*

- **β=0 helped chirps but barely changed Richers.** Richers PCA16 reached MSE **0.0608**, versus **0.112–0.113** for β=0/capacity VAE8.
- **Observed:** β=1 reconstructed poorly under this mean-MSE scaling and lost useful latent information.
- **Counterexample:** later tanh wavelet VAEs with a summed reconstruction loss favoured β=1 in all six paired comparisons. Architecture and representation also changed; the cause is not isolated.
- **Answer to Matt:** removing KL is a useful diagnostic, but we do not have a general reason to replace the current model with β=0. [Matched study and later control](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation-new-matched-β-check).

### 2. Why not optimize only for complete reconstruction?

- **We tried deterministic autoencoders:** strong on synthetic examples, not consistently better on Richers.
- **β=0 is not quite a deterministic autoencoder:** our β=0 VAE still samples latent noise and uses dropout during training.
- Reconstruction checks **waveform → encoder → decoder**. Generation checks **prior draw → decoder**, which can visit different latent regions.
- **Observed:** both capacity and β=0 chirp models produced many Gaussian-prior draws away from the known waveform family.
- A reconstruction-only model can support Bayesian inference with a proper prior. That prior still needs assessment against the source population. [Evidence](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation-is-regularisation-the-problem).

### 3. Why do we get multiple posterior modes?

- A **mode** is a plausible parameter region. Noisy data can support several explanations.
- The encoder's **q(z | clean waveform)** is a Gaussian approximation. Event inference targets **p(z, arrival time, amplitude, polarization | detector data)**. These are different distributions.
- Causes can include different waveform shapes, arrival times, polarization/sign symmetries, or different latent points producing similar waveforms.
- **One inspected blip case had different decoded shapes**, with mismatch **0.18–0.23**, rather than duplicate latent codes. [Recorded example](https://github.com/starccato/starccato_jax/blob/71c1dd9/docs/studies/vae_retraining/README.md#hardened-candidate-selection).
- PCA has a Gaussian coefficient posterior only with a linear waveform map, Gaussian prior/noise and fixed nuisance parameters. Unknown timing or polarization can give PCA competing solutions too.
- **Recover all important modes and their probability.** Good mixing within one mode does not prove that other modes were found. [Mode checks](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation-should-there-be-multiple-modes).

### 4. Would tanh or a simpler linear network help?

- **The final dense decoder layer is already linear.** The normal decoder then centres and RMS-normalizes its output; hidden LayerNorm also remains nonlinear.
- **Small tanh networks have been tested.** Reducing width did not consistently improve reconstruction.
- **Tanh is smooth but nonlinear:** no guarantee of a one-to-one decoder or one posterior mode. An inference advantage from changing only the activation remains untested.
- **Genuinely linear AE/VAE controls were also tested**, with nonlinear normalization removed. Their short training runs underperformed exact PCA, even on a rank-one example.
- Assigning PCA weights to the linear AE recovered that example to numerical precision: the poor trained result exposed an optimization limitation.
- **Exact PCA is the right linear reference.** A linear-Gaussian VAE is closely related to probabilistic PCA. [Our controls](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation-simpler-network-tanh-or-a-linear-last-layer) · [Linear-VAE theory](https://arxiv.org/abs/1911.02469).

### 5. Should PCA posterior → VAE encoder match direct VAE sampling?

- **Not generally.** The first route transforms samples from the **PCA posterior**. The second samples the **VAE posterior**.
- Different waveform priors, encoding/decoding error or missed probability can cause disagreement. A difference alone does not identify the cause.
- **We tried the PCA-encoder route as a proposal** to suggest VAE sample locations, corrected using **VAE likelihood × VAE prior / proposal density**.
- **Observed:** at the displayed budget, that proposal passed **4/8** case/pilot checks. Simpler Gaussian and Student-t proposals fitted from prior-pilot draws passed **8/8** each.

![PCA-encoder and prior-pilot proposals compared using log-evidence error and largest importance weight; failed checks remain visible.](images/vae_questions_20261102_v1/posterior_proposal_check.png)

*Figure 2. One signal at SNR 4/6/8 plus noise; two independent proposal pilots; four batches of 16,384 evaluation draws per calculation. Hollow points failed a check. The right panel shows the largest normalized weight across batches. This tests proposal reliability, not equality of posterior distributions or population calibration. [All methods and budgets](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/vae_questions_20261102_v1/proposal_checks.csv) · [PDF](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/vae_questions_20261102_v1/posterior_proposal_check.pdf).*

- **Compare decoded waveforms, residuals, likelihoods and physical parameters**, including how much VAE encoding/decoding changes PCA waveforms. [Detailed experiment](https://github.com/starccato/starccato_lvk/wiki/lab_notebook#15-september-2026--time-marginalization-rescues-the-small-vae-importance-pilot).

### 6. Where is VAE better, and would orientations help?

- **A reconstruction gain:** Richers bounce VAE4 mismatch **0.0284**, versus **0.0547** for PCA4. This does not establish better detection.
- **Stronger PCA must stay in the comparison.** In the wavelet study, VAE8 mismatch was about **0.022**, versus **0.0115** for PCA16 and **0.00054** for PCA32. PCA16 was also smaller to store. [Wavelet comparison](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-wdm-vae-heldout-reconstruction).
- **Changing detector sky position** mixes existing polarizations and changes arrival delays. It does not create new intrinsic source shapes.
- **A different view of a genuinely 3D source can change waveform structure**, as measured in our CCSN records. Keep all views of one simulation in the same training/test partition. [Orientation evidence](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation-rotation-orientations-and-low-snr).
- **Open:** how both models perform in inference and detection, and at what computational cost. [Latest campaign status](https://github.com/starccato/starccato_lvk/wiki/Home).

### The focused next check

- Start with exact linear-Gaussian PCA and fixed nuisance parameters, where the posterior is known.
- Release arrival time and polarization separately, then compare the PCA and VAE waveform posteriors.
- Use independent initializations and assess probability in competing modes.
- This is a proposed diagnostic, not a completed experiment or a replacement for the current campaign.

[Figure sources and reproduction](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/vae_questions_20261102_v1/README.md) · [Original regularisation evidence index](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/regularisation_20261010/evidence_index.md)

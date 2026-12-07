# Phase 1: Lightweight Diffusion-Based Adversarial Detection on MNIST

## Role and objective
You are an expert PyTorch research engineer. Implement a reproducible, modular proof-of-concept experiment to investigate whether changes induced by diffusion-based reconstruction distinguish clean MNIST images from adversarial MNIST images. This is a course research baseline, **not a claim of novelty or guaranteed detection**. Design it to extend to CIFAR-10 and potentially face-embedding systems later.

## Non-negotiable constraints
- Hardware: Apple MacBook Air M2, 8 GB unified RAM. Prefer PyTorch MPS if supported, otherwise CPU. Do not require CUDA, Docker, cloud GPUs, or model training from scratch.
- MNIST 28x28 grayscale; avoid large image generation models (e.g., Stable Diffusion).
- Use a **verified pretrained MNIST CNN** and a **verified pretrained MNIST DDPM or equivalent pixel-space diffusion denoiser**. Do not fabricate repository IDs, filenames, APIs, checkpoint architectures, performance, or download links. Check model cards, licensing, dependencies, input normalization, checkpoint loading, and actual denoising interface. If a suitable small pretrained diffusion checkpoint cannot be verified, stop and report the blocker with alternatives; do not silently replace diffusion with Gaussian blur or an untrained network. A small from-scratch DDPM is a separately approved fallback only.
- The previously discussed Vecrist MNIST CNN checkpoint is a *candidate*, not assumed verified. Confirm exact architecture and file name before writing loader. A small LeNet-type MNIST-trained CNN is acceptable.
- Keep pilot experiment small (e.g., 100-200 clean images plus matched adversarial attempts); batch size 8-16 or lower if memory constrained. Use configurable limits.
- Never run lengthy experiments or download multi-GB checkpoints without approval. Give estimated resource needs and a smoke-test command first.
- Use `torch.inference_mode()` for inference except attack generation, where gradients w.r.t. input are required. Freeze model parameters for FGSM/PGD. Avoid storing large tensors, use CPU transfer for saved results, clear references as needed.

## Research question and hypotheses
Primary: Do classifier-output consistency and intermediate-feature consistency between an image and its diffusion reconstruction separate clean MNIST inputs from *successful* adversarial examples?
Secondary: Does diffusion add detection value beyond simple non-diffusion transformations, and how does detection change with noise level, number of denoising evaluations (NFE), and runtime?
Hypotheses are unproven. Clean samples can be unstable; adversarial samples can remain stable. Report null/negative results.

## Core architecture
1. Load MNIST test images with correct `[0,1]` scaling and `[B,1,28,28]` shape.
2. Load verified MNIST classifier `f(x)` (10 logits). Evaluate test accuracy before anything else; record expected preprocessing.
3. Generate adversarial examples `x_adv` on correctly classified clean samples using FGSM and optionally PGD. Keep images clipped to `[0,1]`. Choose epsilon(s) explicitly, e.g. 0.05, 0.1, 0.2 on `[0,1]` MNIST; report success rates and distortion. Avoid claiming any epsilon is imperceptible.
4. Load a verified small pretrained MNIST diffusion model. Implement **partial noising and reverse denoising conditioned on the noisy input**, not unconditional generation from pure noise. For each input `x`, sample noise `eps ~ N(0,I)` and form `x_t = sqrt(alpha_bar_t)*x + sqrt(1-alpha_bar_t)*eps` using the checkpoint's actual scheduler. Reverse from timestep `t` to 0 using a compatible scheduler/sampler. Ensure correct model input range (often `[-1,1]`) and convert back to `[0,1]` for classifier. Verify `t`, beta schedule, timestep indexing, prediction type (`epsilon`, `v`, or `x0`), sampler, and image channel compatibility. **Do not call `model(x)` once and label it DiffPure.**
5. Reconstruct **both** clean and adversarial inputs using identical diffusion hyperparameters. Use paired random seeds/noise draws where helpful for fair comparison; repeat with multiple seeds if affordable.
6. Pass original and reconstructed images through the *same frozen classifier* to compute prediction and feature consistency.
7. Compute detector scores, calibrate thresholds on separate clean validation samples, and evaluate on held-out clean/adversarial samples.
8. Compare against no-diffusion transformations (Gaussian blur and optionally median filter) at documented strengths; measure added value of diffusion.

## Data splits and leakage prevention
- MNIST train split may be used only as allowed by the selected pretrained checkpoints. Do not retrain classifier or diffusion in the core experiment.
- Partition MNIST test data deterministically into disjoint subsets: a clean **calibration** set and an **evaluation** set. Use fixed seeds and save sample indices. Prefer calibration ~200 clean correctly classified examples, evaluation ~100-200 correctly classified clean examples for pilot, if time allows. No sample appears in both.
- Calibrate detector thresholds **only** on clean calibration scores, never on adversarial evaluation labels. Optionally create an additional development split for tuning hyperparameters, with final evaluation untouched.
- For adversarial detection metrics, evaluate against adversarial examples that actually cause classifier misclassification; report the number of attack attempts and success rate separately. Avoid treating failed attacks as successful adversarial examples. Preserve matched clean/adv pair IDs.
- Note that restricting evaluation to clean-correct samples narrows the claimed population; document this.

## Attack implementation
- FGSM: `x_adv = clamp(x + epsilon * sign(grad_x cross_entropy(f(x), y)), 0, 1)` for untargeted attack.
- Ensure model in `eval()`; only `x` requires gradient, no optimizer updates. Verify logits shape and labels.
- For PGD (optional): random start within L-infinity epsilon-ball, iterative sign gradient ascent, projection onto epsilon-ball around original image, clamp to valid pixel range. Configurable iterations and step size.
- Report attack success rate, clean accuracy, adversarial accuracy, L-infinity distance, epsilon, targeted/untargeted status, and examples of successful attacks.
- Save a small visual comparison of clean/adv/perturbation; don't assume visual similarity from epsilon alone.

## Diffusion integration and correctness tests
- Use a real pretrained diffusion denoiser and compatible noise scheduler. Verify scheduler and model from the same training setup or correctly adapted.
- Prefer small image-space DDPM; configure `t_start`/noise strength and sampler NFE explicitly. A full 1000-step reverse pass is not required for pilot, but any step skipping must be supported by the sampler and tested. `t_start` (noise magnitude) and `NFE` (number of model calls) are different variables; never conflate them.
- For each reconstructed sample, assert shape, finite values, pixel range, and no accidental channel expansion. Display side-by-side examples and compute MSE/PSNR to identify gross reconstruction failures.
- Run a single-image smoke test on CPU, then MPS; handle MPS unsupported operations with CPU fallback, noting any performance consequences.
- Fix random seeds for Python/NumPy/Torch and document that exact MPS determinism may vary.
- Time denoiser inference separately from classifier inference. Synchronize MPS before/after timing (`torch.mps.synchronize()` when available).

## Detection scores
Let `p(x)=softmax(f(x))`, `R_t(x)` be diffusion reconstruction, and `h(x)` be a chosen fixed intermediate classifier embedding (e.g., penultimate layer).
1. **Prediction L1 score**: `D_pred(x)=sum_k |p_k(x)-p_k(R_t(x))|`. Optionally Jensen-Shannon divergence as a secondary score.
2. **Feature score**: `D_feat(x)=||normalize(h(x))-normalize(h(R_t(x)))||_2`, with clearly defined L2 normalization or calibration-based scaling; guard against zero vectors. Also consider cosine distance. Hook the correct layer and verify feature shape and stable ordering.
3. **Class flip indicator**: `argmax f(x) != argmax f(R_t(x))` as an interpretable auxiliary binary statistic, not the only score.
4. **Pixel difference**: `||x-R_t(x)||_2` or mean absolute error as a non-classifier baseline.
5. Do not use ground-truth labels to calculate per-image detection scores at test time; scores must work on unlabeled incoming images.
6. A high score means reconstruction instability, not proof of attack. Compare clean/adv score distributions empirically.

## Calibration and evaluation
- Calibrate score threshold on clean calibration samples at target false-positive rate, e.g., 5% for pilot; 1% FPR needs substantially more clean calibration data to estimate reliably. Use empirical quantile and report achieved FPR on held-out clean samples.
- Report AUROC (primary ranking metric), AUPRC with class balance stated, TPR at calibrated threshold, held-out FPR, balanced accuracy, confusion matrix, and bootstrap uncertainty intervals if feasible. Explain small-sample uncertainty.
- Use exactly the same classifier, transforms, reconstruction parameters, and score definitions for clean and adversarial images.
- Compare FGSM epsilon settings, PGD if feasible, and at least two noise levels / NFE budgets. Don't claim robustness to unseen or adaptive attacks from FGSM alone.
- Critical caveat: attacks optimized only against the classifier may be detectable, but adaptive attacks optimized against the full detector can evade it. This Phase 1 is exploratory, not a security guarantee. An adaptive attack study belongs in a more advanced phase.

## Baselines and ablations
- Baseline A: Gaussian blur with a small documented kernel/sigma.
- Baseline B: Median filtering or Gaussian-noise-only transform if affordable.
- Main method: diffusion-based partial noising/reconstruction.
- Compare all with the same `D_pred`, `D_feat`, and class-flip measurements.
- Ablate: diffusion noise level (`t_start`), NFE, attack strength, and optionally 2-3 random seeds. Keep experiment matrix small on 8GB hardware.
- Report both detection quality and milliseconds per image, including amortized model load time separately if relevant.

## Proposed project layout
```
phase1/
  README.md
  requirements.txt
  configs/pilot.yaml
  src/
    data.py
    classifier.py
    attacks.py
    diffusion.py
    features.py
    scores.py
    evaluation.py
    utils.py
  scripts/
    verify_checkpoints.py
    smoke_test.py
    run_pilot.py
    plot_results.py
  tests/
    test_shapes.py
    test_attacks.py
    test_scores.py
    test_splits.py
  results/
    .gitkeep
```
- Save config, seed, library versions, checkpoint URLs and hashes, model architecture and license, sample IDs, device, timings, attack settings, and metrics.
- Use CSV/JSON for results and PNG for figures; no need for a database or web application.
- Include clear installation commands for Apple Silicon, model download/checkpoint verification, and one-command smoke/pilot execution.

## Implementation sequence / gates
**Gate 0 — Verify assets and feasibility:** Identify exact pretrained classifier and diffusion checkpoints, compatibility, licenses, expected disk size and inference cost. Do not implement a fake diffusion model. Ask for approval before large downloads.
**Gate 1 — Classifier:** Load pretrained MNIST classifier, validate 10-class output and test accuracy on ~100 images. Unit test normalization and shapes.
**Gate 2 — Attacks:** Implement FGSM, confirm successful misclassification on a subset, save clean/adversarial examples and distortion statistics.
**Gate 3 — Diffusion:** Load verified pretrained MNIST DDPM, reconstruct one clean image with partial noising, inspect output, benchmark single-image NFE and RAM usage.
**Gate 4 — Scores:** Implement original/reconstructed prediction and feature comparisons, unit tests for score invariants and hooks.
**Gate 5 — Pilot:** Run 20 clean + matched successful adversarial examples, report runtime and preliminary score distributions; do not draw strong conclusions.
**Gate 6 — Evaluation:** Scale to disjoint calibration/evaluation subsets and compute AUROC, FPR/TPR, plots, and non-diffusion baselines.
**Gate 7 — Report:** Produce a concise methods/results/limitations report and a thesis-extension section, highlighting actual evidence rather than assuming success.

## Plots and outputs
- Example panels: original clean, adversarial, perturbation magnified, reconstructed clean, reconstructed adversarial.
- Histograms/violin plots of clean vs adversarial prediction and feature scores.
- ROC curves for diffusion and blur baselines.
- Detection AUROC vs NFE and inference latency vs NFE.
- Summary table: attack, epsilon, number of successful attacks, detector, AUROC, TPR/FPR, latency, notes.
- Clear conclusion on whether diffusion adds measurable value beyond cheap filtering.

## Acceptance criteria
1. Runs on Mac M2 8GB without CUDA and without training a diffusion model from scratch.
2. Uses **real verified pretrained weights** for both classifier and diffusion model.
3. Correctly produces successful adversarial examples and documents success rates.
4. Applies diffusion reconstruction to both clean and adversarial images.
5. Implements at least prediction and feature consistency scores without using true labels at inference.
6. Avoids data leakage in threshold calibration and evaluation.
7. Produces metrics, plots, timings, reproducible configuration, and tests.
8. Reports limitations honestly, including stochastic reconstruction, clean-image instability, model/checkpoint compatibility, sample size, and adaptive attack risk.

## Instructions to coding assistant
First respond with: (a) verified candidate classifier checkpoint, (b) verified candidate MNIST diffusion checkpoint and exact inference API, (c) expected CPU/MPS compatibility and memory footprint, (d) proposed pilot runtime budget, and (e) a stepwise plan. If you cannot verify checkpoints with available access, clearly request links or permission to browse. **Do not invent checkpoint details.** Implement only Gate 0 and Gate 1 first, run tests, show results, and wait for approval before moving to subsequent gates. Keep code straightforward, commented, modular, and beginner-readable.

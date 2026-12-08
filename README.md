# Detecting adversarial images with diffusion reconstruction

A deep learning course project that asks one question: **if you add noise to an image and let a pretrained diffusion model denoise it, does an adversarially attacked image change more than a clean one, and can that change be used as a detector?**

The detector needs no training. It reuses a pretrained diffusion model and the classifier being protected, and scores each incoming image without knowing its label.

## Method

For an input image `x` and a noise level `t`:

1. Add Gaussian noise to `x` up to diffusion step `t`.
2. Use a pretrained DDPM to reconstruct a clean image from the noisy one.
3. Score how much changed between `x` and its reconstruction:
   - **pixel score**: how far the pixels moved;
   - **prediction score**: how much the classifier's output distribution moved (KL divergence on CIFAR-10, L1 distance on MNIST);
   - **feature score** (MNIST only): how far the classifier's penultimate-layer features moved.
4. Flag the image if its score is above a threshold set on clean calibration images at a 5% false-positive rate.

Detection is evaluated on clean images the classifier gets right (negatives) against adversarial images that actually fool it (positives).

## Results

Full tables are in [`experiment_results.txt`](experiment_results.txt).

### CIFAR-10 (main experiment)

ResNet-18 classifier (90.8% clean accuracy), pretrained `google/ddpm-cifar10-32`, 500 calibration and 500 evaluation images. The detector configuration (prediction score at `t = 100`) was chosen on the calibration split and reported on the evaluation split, where it flagged 4.6% of clean images.

| Attack | Attack success rate | AUROC | Detected at threshold |
|---|---|---|---|
| FGSM 2/255 | 67.6% | 0.946 | 66.8% |
| FGSM 4/255 | 89.0% | 0.953 | 72.3% |
| FGSM 8/255 | 93.6% | 0.946 | 68.7% |
| PGD 2/255 | 90.7% | 0.961 | 78.4% |
| PGD 4/255 | 100% | 0.964 | 79.5% |
| PGD 8/255 | 100% | 0.950 | 75.1% |

Other findings:

- **Prediction score beats pixel score.** Averaged over all attacks, AUROC is 0.953 for the prediction score against 0.616 for the pixel score at `t = 100`. The pixel score only works on large perturbations.
- **Cost.** About 7 ms per image on a Colab T4 GPU, roughly 28 times one classifier forward pass.
- **Adaptive attack.** An attacker who knows the detector and optimises against it raises the evasion rate from 22% to 43% (PGD 8/255, 100 images), so the detector is not robust to an informed attacker.

### MNIST (proof of concept)

Pretrained CNN (99.03% accuracy) and pretrained `1aurent/ddpm-mnist`, run on an Apple M2 laptop. This stage stops at a 20-pair pilot; the full calibrated evaluation was not run.

- Clean images are stable under reconstruction: 0% to 1.5% of predictions change, depending on the noise level.
- In the pilot, the median prediction score is about 0.001 for clean images and 1.5 to 2.0 for FGSM and PGD images (`eps = 0.1`).
- Reconstruction restores the true digit for 17 to 19 of the 20 adversarial images.

## Limitations

- Every experiment uses a single random seed and reports no confidence intervals.
- No non-diffusion baseline (Gaussian blur, median filter) was run, so the results do not show whether diffusion beats a cheap filter.
- The CIFAR-10 and MNIST pipelines differ (one-step versus multi-step reconstruction, different scores), so their numbers are not directly comparable.
- The adaptive attack is small (100 images, one noise draw per step) and probably underestimates a stronger attacker.

## Repository contents

| Path | What it is |
|---|---|
| `cifar10_detection.ipynb` | CIFAR-10 experiment, end to end: classifier, attacks, diffusion scores, detection metrics, cost, adaptive attack, figures. Saved with outputs. |
| `phase1_gate0_gate1.ipynb` | MNIST: verify and load the pretrained classifier and diffusion model. |
| `phase1_gate2_attacks.ipynb` | MNIST: FGSM and PGD attacks. |
| `phase1_gate3_diffusion_reconstruction.ipynb` | MNIST: partial noising and reverse denoising. |
| `phase1_gate4_scores.ipynb` | MNIST: detection scores and clean-image stability. |
| `phase1_gate5_pilot.ipynb` | MNIST: 20-pair pilot of the full pipeline. |
| `Phase0&1.ipynb`, `phase2.ipynb` | Earlier executed runs of the Gate 0-1 and Gate 2 notebooks, kept for their saved outputs. |
| `phase1_results/` | MNIST tables (CSV, JSON), figures (PNG), saved scores and run records. |
| `experiment_results.txt` | All results in one plain-text file. |
| `phase1/phase1_diffusion_adversarial_detection_spec.md` | The specification the MNIST stage was built against. |
| `phases.txt` | The original three-phase roadmap. |

## Reproducing the results

Install the dependencies (Python 3.10 to 3.12):

```bash
pip install -r requirements.txt
```

The MNIST notebooks were run with torch 2.7.0, torchvision 0.22.0, diffusers 0.41.0 and huggingface_hub 1.33.0.

**CIFAR-10.** Open `cifar10_detection.ipynb` in Google Colab with a GPU runtime and run it top to bottom. It mounts Google Drive and writes its outputs to `MyDrive/cifar10_results`; to run it elsewhere, remove the Drive cell and change `OUT` in the setup cell. The first run downloads CIFAR-10 and the diffusion weights and trains the classifier for 8 epochs.

**MNIST.** Run the `phase1_gate*` notebooks in order (0-1, 2, 3, 4, 5). They run on a laptop CPU or Apple GPU, download MNIST and both pretrained models from Hugging Face, and write to `phase1_results/`. Gate 5 reads `phase1_results/gate2_dev_attacks.pt`, which is produced by the Gate 2 notebook and is not stored in this repository because of its size.

## Credits

The experiment evaluation was done by Kendrian Sanders.

## Pretrained models and data

- MNIST classifier: [`Vecrist/mnist-pytorch-digit-classifiers`](https://huggingface.co/Vecrist/mnist-pytorch-digit-classifiers)
- MNIST diffusion model: [`1aurent/ddpm-mnist`](https://huggingface.co/1aurent/ddpm-mnist)
- CIFAR-10 diffusion model: [`google/ddpm-cifar10-32`](https://huggingface.co/google/ddpm-cifar10-32)
- CIFAR-10 data: [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10)

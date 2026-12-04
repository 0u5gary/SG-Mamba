# SG-Mamba: Sparse Graph-Guided Mamba for Audio-Visual Speech Enhancement

## Usage Instruction
Clone this GitHub repo

Create a virtual environment:
```bash
conda create -y -n sg-mamba python=3.10.18
conda activate sg-mamba
pip install -r requirements.txt
pip install causal_conv1d-1.5.3.post1+cu121torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install mamba_ssm-2.2.6.post3+cu121torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```
(We recommend downloading `causal-conv1d` and `mamba-ssm` from their original GitHub repositories and installing them via the `.whl` files.)

:exclamation: FIRST, change `PROJECT_ROOT` in `config.py` before proceeding.

Then run 
`export PYTHONPATH='/your/path/to/this_project'` in your terminal and change directory to `src` folder. 

## Data Preprocessing

We use [LRS3](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/) for our training. Please download the dataset and change the `LRS3_FOLDER_PATH` in `config.py` to the folder path you saved the data to. 

We use [VoxCeleb2](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html) for our training. Please download the dataset and change the `VOX2_FOLDER_PATH` in `config.py` to the folder path you saved the data to. 

We also use [DNS-Challenge](https://github.com/microsoft/DNS-Challenge) for creating our noisy input mixture (run their `download-dns-challenge-5-noise-ir.sh` script). Please download the dataset and change the `DNS_FOLDER_PATH` to the folder path you saved the DNS-Challenge data to. 

First, extract clean audio from the videos for LRS3 dataset. Make sure the file paths in your data match our provided split files (`lrs3_split.csv`, `vox2_split.csv` and `dns_noise_split.csv`).

```bash
python -W ignore data/extract_audio_from_video.py
```
(We recommend change file paths to absolute paths for all provided split files.)


### Extract Pretrained Visual Embeddings

Prior to extracting pretrained visual embeddings from the dataset, clone the corresponding GitHub repo into the `src/data/Visual_Encoder` folder and download the checkpoints of the selected pretrained model. Follow the environment setup instructions in each pretrained model's GitHub README and then run the feature extractor script in the setup environment from `src/data` folder. The features will be saved to `src/Visual_Feature/LRS3_{encoder}_Features/{split}` and `src/Visual_Feature/VOX2_{encoder}_Features/{split}`.

| Encoder Task | Encoder Name | GitHub Repo | Checkpoint Used | Feature Extractor Script |
|--------------|--------------|-------------|-----------------|---------------------------|
| AVSR         | [VSRiW](https://arxiv.org/pdf/2202.13084)        |[link](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages): save to `/benchmarks/GRID/models/` | `---` | `---` |
| AVSR         | AVHuBERT [Paper 1](https://arxiv.org/abs/2201.02184), [2](https://arxiv.org/pdf/2201.01763)    |[link](https://github.com/facebookresearch/av_hubert)<sup>1</sup>: save to `avhubert/conf/finetune/`              |base fine-tuned for VSR on LRS3-433h [\[src\]](https://dl.fbaipublicfiles.com/avhubert/model/lrs3/vsr/base_lrs3_433h.pt)<sup>2</sup> |`src/data/avhubert_extract_visual_features.py` |
| ASD          | [TalkNet](https://arxiv.org/pdf/2107.06592) |[link](https://github.com/TaoRuijie/TalkNet-ASD): save to repo root folder |  [\[src\]](https://drive.google.com/file/d/1NVIkksrD3zbxbDuDbPc_846bLfPSZcZm/view)   | `src/data/TalkNet_extract_visual_features.py`|

<sup>1</sup> Paths in `avhubert_extract_visual_features.py` and `TalkNet_extract_visual_features.py` need to modify.

<sup>2</sup> We use Voxceleb2 test set for cross dataset evaluation. No need to extract features of dev set.

<sup>3</sup> We have provided a patch with several fixes (see `src/data/Visual_Encoder/fix.patch`).

<sup>4</sup> Go to the official model checkpoint [page](https://facebookresearch.github.io/av_hubert/) and sign the license agreement first. 

### Simulate the Noisy Input Mixture for Training

Run the below command to create the noisy input mixture (only LRS3), assuming you are at `src` level. The mixture will be saved to `src/LRS3_Mixed/{split}`.
```
python -W ignore utils/mix_speech_gpu.py
```

## Training
Run the below terminal command to start training the model. By default, logs and checkpoints will be saved to the CHECKPOINT_DIR defined in config.py. You can override parameters like visual encoder, batch size, and checkpoint directory using command-line arguments.

```
python -W ignore train.py
```
To resume training from a saved checkpoint, add the --train_from_checkpoint flag and specify the path using --ckpt_path:

```
python -W ignore train.py --train_from_checkpoint --ckpt_path=checkpoints/last-v1.ckpt
```

## Evaluation

First generate test input mixtures of different conditions and SNR scenarios, run 
```
python -W ignore data/generate_test_data.py --condition=noise_only --snr=mixed
```
If you want to generate different conditions and SNRs at once, you could use comma to separate them. For example: `--condition="noise_only, one_interfering_speaker, three_interfering_speakers" --snr="mixed, 0, 5, 10"`

The mixture will be saved to `src/LRS3_Mixed/test/{condition}/{snr}/` and `src/VOX2_Mixed/test/{condition}/{snr}/`. 


To evaluate a single visual encoder under a specific test condition and SNR, use test.py, which accepts command-line arguments for full flexibility:

```
python -W ignore test.py --visual_encoder=AVHuBERT_TalkNet_concatenate --ckpt_path path/to/checkpoint --test_condition=noise_only --test_snr=mixed --dataset {LRS3 or VOX2} --fusion_method gat_mamba
```

## Implementation Clarifications

This section provides additional implementation details and clarifies an evaluation inconsistency identified after the publication of our SLT 2026 paper, *SG-Mamba: Sparse Graph-Guided Mamba for Audio-Visual Speech Enhancement*.

### 1. Visual Feature Augmentation

In the experiments reported in our SLT 2026 paper, we followed the visual feature augmentation strategy of [RAVEN (Interspeech 2025)](https://www.isca-archive.org/interspeech_2025/ma25c_interspeech.html) to improve robustness against missing or partially unavailable visual information. This implementation detail was omitted from the original paper.

Three masking techniques are applied to the pre-extracted visual embeddings:

- **Average Masking:** Replaces selected visual embeddings with the temporal mean embedding of the corresponding clip.
- **Duplicate Frame Masking:** Replaces selected visual embeddings with embeddings from the preceding frame.
- **Zero Frame Masking:** Replaces selected visual embeddings with the output of the corresponding pre-trained visual encoder given an all-zero visual input, rather than zero-valued embeddings.

For each 5-second clip, one masking technique is randomly selected with equal probability. Within each second, a randomly positioned segment of 1–10 consecutive frames (40–400 ms at 25 FPS) is masked. Augmentation is applied during training and validation, while the original, unaugmented visual embeddings are used during testing.

For additional implementation details, please refer to the [official RAVEN repository](https://github.com/Bose/RAVEN).

### 2. Noisy Baseline Evaluation Clarification

We identified an inconsistency between the standalone Noisy baseline evaluation script and the model evaluation pipeline used in our SLT 2026 paper.

Specifically:

- **Original Noisy evaluation:** Truncated audio to the shorter available length and used the original clean speech as the reference.
- **Model evaluation:** Applied zero-padding to a fixed duration of 5 seconds, used DeepFilterNet-denoised clean speech as the reference, and averaged metrics using equal-weight batch means.

The discrepancy primarily arose from differences in audio padding/evaluation length and reference signal selection.

To ensure a consistent evaluation protocol, we recomputed the Noisy baseline using the same settings as the model evaluation pipeline.

**Recomputed Noisy baseline (consistent evaluation protocol):**

| Condition | SNR (dB) | PESQ | SI-SDR | ESTOI |
|---|---|---:|---:|---:|
| Noise-only | Mixed | 1.841 | -0.516 | 0.816 |
| 1-interferer | 0 | 1.289 | -0.087 | 0.633 |
| 1-interferer | 5 | 1.445 | 4.825 | 0.737 |
| 1-interferer | 10 | 1.710 | 9.578 | 0.826 |
| 3-interferer | 0 | 1.172 | -0.085 | 0.537 |
| 3-interferer | 5 | 1.292 | 4.826 | 0.677 |
| 3-interferer | 10 | 1.530 | 9.578 | 0.796 |

**Previously reported Noisy baseline (inconsistent evaluation protocol):**

| Condition | SNR (dB) | PESQ | SI-SDR | ESTOI |
|---|---|---:|---:|---:|
| Noise-only | Mixed | 1.841 | 2.551 | 0.812 |
| 1-interferer | 0 | 1.314 | 0.941 | 0.627 |
| 1-interferer | 5 | 1.553 | 5.942 | 0.732 |
| 1-interferer | 10 | 1.956 | 10.942 | 0.824 |
| 3-interferer | 0 | 1.200 | 1.064 | 0.526 |
| 3-interferer | 5 | 1.406 | 6.064 | 0.665 |
| 3-interferer | 10 | 1.794 | 11.063 | 0.786 |

**Impact on the reported results.** This correction affects only the Noisy baseline values. All model evaluation results remain unchanged, as do the relative rankings among the evaluated models.

We have also rechecked the descriptions and findings in the original paper. The main methodological claims and conclusions remain valid, including the observed SI-SDR degradation under high-SNR interference conditions. The recomputed Noisy baseline values above should be used for comparisons against the enhanced outputs under the consistent evaluation protocol.

## Acknowledgement

Our code is based in part on [RAVEN](https://github.com/Bose/RAVEN). Thanks for their great work.
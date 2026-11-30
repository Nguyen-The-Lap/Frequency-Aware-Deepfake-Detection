# Frequency-Aware Deepfake Detection

Research code for binary face-frame classification (`REAL=0`, `FAKE=1`). It provides an RGB EfficientNet-B0 baseline, a differentiable DCT frequency branch, and concatenation or gated fusion. The frequency thresholds are experimental hyperparameters; no performance claim is included. See `docs/RESEARCH_AUDIT.md` and `docs/FREQUENCY_THRESHOLD_ANALYSIS.md` for the implementation audit and mathematical convention.

## Data and split discipline

No dataset is downloaded or included. Obtain FaceForensics++ (FF++) and Celeb-DF v2 through their official access processes, review each dataset's license and your university storage rules, extract face frames locally, and maintain manifests with columns `image_path,label,video_id`. Paths may be absolute or relative to the process working directory. Labels may be `REAL`/`FAKE` or `0`/`1`. `video_id` must identify the source video consistently across manipulated variants; keep every source video and its derivatives wholly in one split.

Create manifests from official FF++ video-level split assignments. Do not create random frame-level splits. Keep Celeb-DF v2 in a separate manifest used only for unseen evaluation, never training or model selection. Recommended columns include `source_video_id,source_group_id,original_video_id,dataset_name,split,frame_index,timestamp,manipulation_method,extraction_config_id,file_hash`. The repository does not ship datasets or official split lists.

## Data integrity and preparation

The FaceForensics++ downloader can be run after completing the official access
process and accepting the dataset terms. It defaults to `data/FaceForensics++`
and enforces hard byte limits using binary GiB (1 GiB = 1,073,741,824 bytes):
`downloads/` 8 GiB, `extracted/` 3 GiB, `temp/` 1 GiB, and 12 GiB total across
all files under the dataset root, including metadata and in-progress files.
Downloads are staged in `temp/` and moved into `downloads/` only after a
successful, size-checked transfer. The downloader does not automatically
extract videos or make train/validation/test assignments.

```bat
python scripts\faceforensics_download_v4.py -d original -c c23 -t videos -n 10
python scripts\faceforensics_download_v4.py -d Deepfakes -c c23 -t videos -n 10
```

The limits are checked against existing files before downloading and for every
streamed chunk; a rejected or interrupted download removes its partial file.
Downloaded videos are raw inputs and are not automatically assigned to train,
validation, or test manifests. See `docs/DATASET_PIPELINE.md` for storage and
preparation details.

The validator enforces split isolation using `video_id` and, when supplied, `source_video_id`, `source_group_id`, and `file_hash`. To compute hashes and review perceptual near-duplicate candidates, run:

```powershell
python scripts/audit_data.py --train data/manifests/ffpp_train.csv --val data/manifests/ffpp_val.csv --test data/manifests/ffpp_test.csv
```

Inspect `outputs/data_audit/uncertain_matches_review.csv` manually and reconcile lineage with official dataset metadata. No files are deleted or reassigned automatically. Perceptual candidates are not proof of shared source. Run extraction from a locally authorized metadata CSV with `python scripts/process_videos.py --videos data/manifests/authorized_video_metadata.csv --config configs/processing.yaml`. Details are in `docs/DATASET_PIPELINE.md` and `docs/DATA_LEAKAGE_ANALYSIS.md`.

## Windows CMD setup and run

Run these from the repository root in **Command Prompt**. Install a PyTorch build appropriate for your CUDA setup from the official PyTorch selector first if needed; CPU PyTorch is sufficient for the smoke tests.

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q -p no:cacheprovider --basetemp=.pytest-tmp
python scripts\validate_manifests.py --train data\manifests\ffpp_train.csv --val data\manifests\ffpp_val.csv --test data\manifests\ffpp_test.csv --unseen data\manifests\celebdf_v2.csv
python scripts\process_videos.py --videos data\manifests\authorized_video_metadata.csv --config configs\processing.yaml
python scripts\audit_data.py --train data\manifests\ffpp_train.csv --val data\manifests\ffpp_val.csv --test data\manifests\ffpp_test.csv
python scripts\train.py --config configs\default.yaml
python scripts\evaluate.py --manifest data\manifests\ffpp_test.csv --checkpoint outputs\checkpoints\ffpp_rgb.pt --kind rgb
python scripts\evaluate.py --manifest data\manifests\celebdf_v2.csv --checkpoint outputs\checkpoints\ffpp_rgb.pt --kind rgb
python scripts\evaluate.py --manifest data\manifests\ffpp_test.csv --checkpoint outputs\checkpoints\ffpp_rgb.pt --kind rgb --corruption jpeg --severity 3
```

PowerShell users can run `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -CpuOnly` to create `.venv` and install `requirements.txt`.

After manifests and checkpoints are available, run the complete configured experiment grid with:

```bat
python scripts\run_experiments.py --no-pretrained
python scripts\visualize_results.py
python scripts\analyze_thresholds.py --predictions outputs\results\00_rgb_concat_dct_predictions.csv
```

Training can initialize pretrained ImageNet weights when available; this may fetch weights from torchvision on first use. Pass `--no-pretrained` to avoid fetching and use random initialization. Test and unseen manifests are excluded from training and validation. See `docs/EXPERIMENT_PROTOCOL.md` for model-selection discipline. The code supports selected frequency bands through `FrequencyBands(selected_bands=...)`, configured branch/robustness experiments, result visualization, and Youden-J threshold analysis.

## Code map

- `configs/`: YAML experiment defaults.
- `src/datasets/`: CSV validation and OpenCV frame dataset.
- `src/models/`: EfficientNet RGB, DCT bands/CNN, and fusion.
- `src/training/`: AdamW, validation scheduler, early stopping, checkpoints.
- `src/evaluation/`: frame/video metrics.
- `scripts/`: manifest checks, data audit, training, evaluation.
- `tests/`: synthetic CPU smoke tests; no real faces or benchmark results.
- `outputs/`: local experiment outputs (ignored by git).

## Planned research experiments

JPEG compression, blur, resize, noise, and further robustness experiments; FFT versus DCT versus SRM front ends; frequency-only, RGB-only, concatenation, and gated fusion ablations. Evaluation supports one corruption at a selected severity. `configs/experiments.yaml` is a proposed grid, not experimental evidence. Official split manifests and real-data runs remain necessary before reporting results.

# Research code audit

Audit scope: repository contents present at the time of this change. No dataset files are included.

## Implemented

- CSV frame loader normalizes labels (`REAL=0`, `FAKE=1`) and checks required path, label, and video ID columns.
- Frame dataset reads OpenCV images, converts BGR to RGB, resizes, and returns tensors.
- Train/validation/test manifests are checked for repeated `video_id`; labels within a video are checked for consistency.
- RGB EfficientNet-B0, DCT/FFT/SRM front ends, a frequency CNN, and concatenation/gated RGB-frequency fusion exist.
- Training uses AdamW, validation-loss scheduling, early stopping, and a checkpoint. Evaluation reports frame and mean-score video ROC-AUC, accuracy, EER, and confusion matrix.
- Seed utility sets Python, NumPy, and PyTorch seeds; a corruption helper supports JPEG, blur, resize, and noise.

## Partial implementation

- The manifest carries only three required fields. The loader tolerates additional columns but has no standard lineage schema or provenance checks.
- Split checks only `video_id`, so alternate manipulation IDs, duplicate files, and source groups can cross splits.
- Preprocessing is external/manual. There is no registered dataset ingestion, video metadata, face detector, resume log, or failure ledger.
- Evaluation CLI runs one checkpoint/condition. There is no experiment registry, config snapshot, threshold grid, or automated ablation runner.
- Frequency method options appear as DCT, FFT, and three fixed SRM residual filters; SRM is not a DCT decomposition. Frequency front ends emit three bands, but only full-band model use was exposed.

## Missing

- Official FF++/Celeb-DF metadata import and lineage resolution.
- Scalable source-level split assignment/validation and human adjudication flow.
- Dataset preparation reports, processing provenance, and source dataset checksums.
- Comprehensive model, processing, and mathematical tests; external dataset results.
- Threshold selection on a defined training/validation protocol and robustness/ablation outcomes.

## Scientific weaknesses and risks

- Original splitting claims rely on `video_id` semantics; the code cannot establish them from CSV alone.
- A perceptual frame match indicates visual similarity, not identity or source provenance. Automated matches must be reviewed; identity-level grouping needs separate metadata and protocol.
- The original DCT mask coordinates were centered like an FFT despite DCT bins beginning at DC. This did not represent low-to-high DCT radius correctly. Coordinates are corrected in this revision and the changed preprocessing may alter previous model behavior.
- Existing values `0.12` and `0.35` had no documented derivation. They are hyperparameters, not evidence-backed cutoffs.
- The old radial normalization divided axis-normalized radius by sqrt(2), corresponding to corner-normalized radius for DCT; FFT now follows the same nominal Nyquist-corner convention. Discrete grid and transform boundary conventions still differ.
- Validation loss drives checkpoint choice; test data must remain untouched until final evaluation. Frame metrics alone overweight videos with more frames, so video-level results should be primary.
- Pretrained weights may be fetched by torchvision unless disabled; environment and weight identifier should be logged for exact reproduction.

## Recommended next research work

1. Register official source IDs/splits before extraction and retain source metadata as provenance.
2. Run the reviewable data audit, resolve uncertain pairs against official metadata, then freeze group-safe split manifests.
3. Compare thresholds and frequency-only/selected-band/fusion baselines on fixed train/validation splits; select without test data.
4. Record checkpoint config, manifest checksum, versions, seed, and video-level metrics.
5. Evaluate the frozen model once on FF++ test and separately on Celeb-DF v2; report uncertainty and corruption degradation.

No data or performance results were fabricated. The repository contains no datasets or official split metadata.

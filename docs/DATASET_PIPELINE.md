# Dataset pipeline status

Acquire FF++ and Celeb-DF v2 only through their official access processes and
preserve official split assignments. The FF++ downloader requires the user's
terms confirmation and does not include credentials, split files, or dataset
metadata. Keep dataset roots separate. FF++ is for train/validation/internal
test; Celeb-DF v2 is held out for cross-dataset evaluation.

The downloader defaults to `data/FaceForensics++/` with `downloads/`,
`extracted/`, `temp/`, and `metadata/` subdirectories. Its enforced allocation
is 8 GiB for downloads, 3 GiB for extracted files, 1 GiB for temporary files,
and 12 GiB total over every file inside the root, including metadata and
partial downloads. Limits use binary GiB (1 GiB = 1,073,741,824 bytes). Existing
files count against the limits. Downloads are streamed to `temp/`, capped
before each write, then moved into `downloads/`; failed transfers remove their
partial file. Do not have another process write into this dataset root while a
download is running. The downloader does not extract videos.

The supported input today is an extracted-frame CSV. Required columns are `image_path,label,video_id`; recommended provenance columns are `source_video_id,source_group_id,original_video_id,manipulation_method,dataset_name,split,frame_index,timestamp,extraction_config_id,file_hash,perceptual_hash`. Paths are interpreted relative to the invoking process unless absolute.

`scripts/process_videos.py` provides deterministic linspace frame sampling with OpenCV metadata/decode checks, largest-face Haar cropping, fixed-size JPEG output, SHA-256 provenance, per-run config fingerprint, per-video checkpoint/resume, and a failure CSV. Prepare a user-owned CSV containing `video_path,video_id,label` and, preferably, official `source_video_id,source_group_id,original_video_id,manipulation_method,dataset_name,split` values. Configure extraction in `configs/processing.yaml`, then run:

```powershell
python scripts/process_videos.py --videos data/manifests/authorized_video_metadata.csv --config configs/processing.yaml
```

Sampling is deterministic and does not use randomness; the configured seed is recorded for provenance. The bundled Haar cascade is a simple reproducible baseline, not a validated face alignment system. A missing face at any sampled frame fails that video and is recorded; review failures rather than silently treating a partial extraction as complete. The processor checkpoints completed per-video rows in `manifest.csv`. Each run is stored under its configuration hash. It does not discover official dataset relationships from filenames.

Check class/video/frame/source-group distributions from the CSV before fitting. Never split frames randomly. Source groups and official split assignments must stay intact. The audit outputs are review aids, not automatic sample reassignment.

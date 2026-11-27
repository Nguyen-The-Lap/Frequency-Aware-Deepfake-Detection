# Experiment protocol

Freeze official source-group splits and manifest checksums before training. Use only training data for optimization and validation data for checkpoint/threshold selection. Keep FF++ test and all Celeb-DF v2 samples untouched until final evaluation. Report frame and video-aggregated metrics, with video-level performance primary; publish class/video/frame counts and all failures.

For threshold or branch comparisons, fix manifests, image size, optimizer, epoch/early-stopping policy, and seeds. Save the full config and checkpoint under a unique run identifier. Compare RGB, selected frequency bands, and dual fusion without changing data conditions. Evaluate corruption on the same held-out videos and report degradation against clean performance. Do not claim improvement until repeated real-data experiments support it. This repository currently has no robust run registry or automated ablation runner.

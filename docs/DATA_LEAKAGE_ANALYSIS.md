# Data leakage analysis

The original validator compared only `video_id`. This is insufficient if manipulated variants receive distinct IDs. The updated strict validator additionally compares `source_video_id`, `source_group_id`, and `file_hash` if those columns are present. Without official lineage metadata, it conservatively falls back to video ID and cannot infer an original/manipulated relationship.

Run `python scripts/audit_data.py --train ... --val ... --test ...`. It creates `outputs/data_audit/` with split reports, file hashes, frame pHashes, likely duplicate records, and an uncertain-match review CSV. SHA-256 matches indicate byte-identical files. Perceptual hash matches are candidate visual duplicates only, not proof of a shared recording; inspect these against official dataset metadata. The current scalable LSH candidate search can miss pairs whose hash differs in every band, so a clean report does not certify absence of near duplicates.

No samples are deleted or moved. Resolve candidates by adding documented lineage and a reviewer decision to source metadata, then regenerate group-safe manifests. Identity-level grouping is a separate optional evaluation protocol and must not be inferred from face similarity alone.

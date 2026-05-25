# Video2Prompt

This repository contains the scripts, captions, storyboards, evaluation summaries, and dataset metadata used in the `autodl-tmp` workspace.

## Included

- `scripts/`: generation, captioning, and evaluation scripts
- `video-200/`: selected ids, captions, and evaluation summaries
- `v100/`: storyboards, captions, and evaluation summaries
- `MovieGenVideoBenchWithTag.csv`: source metadata used for selection

## Excluded

The following content is intentionally not tracked, either because it is machine-local, privacy-sensitive, or too large for a normal GitHub repository:

- `model/`: local model weights
- `MovieGenVideoBench.tar.gz`: large local archive
- `.autodl/`: AutoDL machine-local state
- `*.mp4`: generated and source videos
- `*.npy`: prepared STREAM caches and feature arrays
- `video-200/water_mark_out/`
- `video-200/wan_out_last100/`

## Notes

- Script defaults were normalized to repository-relative paths so the project is not tied to a machine-local absolute path.
- Some generated summaries and index files were rewritten from absolute paths to relative paths before publishing.

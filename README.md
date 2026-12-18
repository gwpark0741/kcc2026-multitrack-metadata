# Automatic Multi-Track Sound Metadata Generation via Hierarchical Video Analysis Using Vision Language Models

[![Paper](https://img.shields.io/badge/Paper-KCC%202026-blue)](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12930030)
[![Poster](https://img.shields.io/badge/Poster-PDF-orange)](https://gwpark0741.github.io/assets/slides/kcc-poster.pdf)
[![Homepage](https://img.shields.io/badge/Homepage-gwpark0741.github.io-green)](https://gwpark0741.github.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation of "Automatic Multi-Track Sound Metadata Generation via Hierarchical Video Analysis Using Vision Language Models", Korea Computer Congress (KCC) 2026.
The paper is written in Korean.

Gwangwoong Park, Youngwoo Cho, Suhwan Tcha, Jaewon Choi, Du-Seong Chang — Sogang University

## TL;DR

Existing video-to-audio models produce a single mixed waveform, while sound designers work with separate tracks.
This pipeline analyzes a video with a vision language model (Gemini) in three steps: a global sound source registry, per-cut sound event inference, and track merging across cuts.
The output is structured multi-track metadata (source, sound type, event type, timestamps, sound description per track) that a text-to-audio or video-to-audio model can use to generate each track separately.

<p align="center">
  <img src="assets/pipeline.png" width="560" alt="Pipeline overview">
</p>
<p align="center"><em>Pipeline overview (Figure 1 of the paper; labels in Korean).</em></p>

| Stage | Paper | Code (`prototype/src/v2t_prototype/`) |
|---|---|---|
| 01 | Cut detection (PySceneDetect `AdaptiveDetector`) | `preprocessing.py` |
| 02 | Video upload (Gemini File API, audio removed) | `preprocessing.py`, `gemini_client.py`, `ffmpeg_utils.py` |
| 03 | Global analysis: sound source registry (`EntityRegistry`) and `cut_mapping` | `agent_a_runtime.py`, `agent_a.py`, `entity_registry.py`, `prompts/agent_a_*.md` |
| 04 | Per-cut clip generation | `segment_prep.py` |
| 05 | Per-cut sound event inference (absolute timestamps) | `agent_b_runtime.py`, `agent_b.py`, `prompts/agent_b_*.md` |
| 06 | Track merging on ⟨source, sound type, event type⟩ + TrackJudge | `synthesizer.py`, `track_judge.py`, `agent_c.py`, `prompts/track_judge_system.md` |

## Installation

Requirements: Python ≥ 3.11, [uv](https://docs.astral.sh/uv/), a Gemini API key.
ffmpeg is taken from the system if available; otherwise the binary bundled with `imageio-ffmpeg` is used.

```bash
git clone https://github.com/gwpark0741/kcc2026-multitrack-metadata.git
cd kcc2026-multitrack-metadata/prototype
uv sync
```

Stages 02, 03, 05 and 06 call the Gemini API. Create `.env` in the repository root and load it before running:

```bash
cp ../.env.example ../.env          # then set GEMINI_API_KEY in ../.env
set -a; source ../.env; set +a
```

## Data

The pipeline takes any video file (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`, `.mpeg`, `.mpg`).
The paper evaluates 15 videos at three difficulty levels (5 each): two VGGSound clips interleaved a-b-a-b from different classes (easy) or from the same class (medium), and public animation and film clips (hard).
The evaluation videos are not redistributed in this repository.

## Usage

All commands are run from `prototype/`.

Full pipeline (Stages 01–06) for one video:

```bash
uv run python -m v2t_prototype.pipeline_automation path/to/video.mp4 --runs-dir runs
```

Batch run over a directory:

```bash
uv run python -m v2t_prototype.pipeline_automation path/to/videos --runs-dir runs \
  --recursive --max-video-concurrency 1 --max-agent-b-concurrency 5
```

Defaults: `gemini-2.5-pro` for Stages 03 and 05, `gemini-2.5-flash` for TrackJudge, temperature 0.0, seed 42, video fps 5.0.
Audio is stripped before upload unless `--preserve-audio` is given.
See all options with `uv run python -m v2t_prototype.pipeline_automation --help`.

Cut detection only (no API key needed):

```bash
uv run python -c "
from pathlib import Path
from v2t_prototype.preprocessing import run_local_preprocessing
for cut in run_local_preprocessing(Path('path/to/video.mp4')).cuts:
    print(cut)
"
```

Tests (CPU only, no API key needed):

```bash
uv run python -m pytest
```

## Output format

Each run writes to `runs/<run_id>/`:

```text
runs/<run_id>/
  run_manifest.json            # status of each stage
  pipeline_report.html         # HTML report of all stages
  stage_01_local_preprocessing/output.json   # video metadata and cuts
  stage_02_full_video_asset/output.json      # uploaded video reference
  stage_03_agent_a/output.json               # EntityRegistry and cut_mapping
  stage_04_segment_prep/output.json          # per-cut clips
  stage_05_agent_b/output.json               # per-cut sound events
  stage_06_agent_c/output.json               # multi-track metadata
```

The multi-track metadata is `pipeline_result.track_manifest.tracks` in `stage_06_agent_c/output.json`:

```json
{
  "track_number": 1,
  "track_id": "ping_pong_ball__sfx__onset",
  "track_type": "sfx",
  "source_entity_id": "ping_pong_ball",
  "sound_description": "Quick, sharp bounce of a ping pong ball on a hard wooden table",
  "events": [
    {"type": "onset", "timestamp": 0.5},
    {"type": "onset", "timestamp": 0.9}
  ]
}
```

`track_type` is `sfx` or `ambience`; each event is either `{"type": "onset", "timestamp"}` or `{"type": "continuous", "start_time", "end_time"}` in seconds on the full-video timeline.

## Results

Numbers are copied from the paper.
The evaluation videos, run outputs, and the scripts for the cut-stability comparison (Table 1) and the registry ablation (Table 7) are not included in this release.

**Table 1.** Number of detected cuts over three repeated runs (run 1 / 2 / 3).

| Video | PySceneDetect | Gemini 2.5 pro |
|---|---|---|
| 1 | 4 / 4 / 4 | 4 / 6 / 6 |
| 2 | 8 / 8 / 8 | 8 / 4 / 4 |
| 3 | 14 / 14 / 14 | 10 / 12 / 18 |
| 4 | 12 / 12 / 12 | 11 / 12 / 9 |
| 5 | 6 / 6 / 6 | 5 / 6 / 6 |

**Table 6.** Results per difficulty level (averages per video).

| Difficulty | Videos | Entities | Sound events | Tracks |
|---|---|---|---|---|
| Easy | 5 | 7.2 | 25.4 | 7.2 |
| Medium | 5 | 7.2 | 26.0 | 5.0 |
| Hard | 5 | 11.0 | 43.2 | 16.0 |

**Table 7.** Pipeline results with and without the sound source registry (one animation video, three runs).

| Run | Sound events, w/o Registry | Sound events, w/ Registry | Tracks, w/o Registry | Tracks, w/ Registry |
|---|---|---|---|---|
| 1 | 17 | 76 | 8 | 19 |
| 2 | 10 | 71 | 5 | 21 |
| 3 | 13 | 71 | 6 | 19 |
| Mean | 13.3 | 72.7 | 6.3 | 19.7 |
| Std. dev. | 3.51 | 2.87 | 1.53 | 1.15 |

## Related

[SoundPilot](https://github.com/gwpark0741/soundpilot) is a later agent-based system that builds on this pipeline and routes each track to a text-to-audio or video-to-audio model.

## Citation

```bibtex
@inproceedings{park2026multitrack,
  title     = {Automatic Multi-Track Sound Metadata Generation via Hierarchical Video Analysis Using Vision Language Models},
  author    = {Park, Gwangwoong and Cho, Youngwoo and Tcha, Suhwan and Choi, Jaewon and Chang, Du-Seong},
  booktitle = {Proceedings of the Korea Computer Congress (KCC)},
  publisher = {Korean Institute of Information Scientists and Engineers (KIISE)},
  pages     = {2466--2468},
  year      = {2026},
  month     = jun,
  url       = {https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12930030},
  note      = {In Korean. Original title: 비전 언어 모델(VLM) 기반 계층적 비디오 분석을 통한 멀티트랙 사운드 메타데이터 생성 파이프라인 개발}
}
```

## License

This code is released under the [MIT License](LICENSE).

## Acknowledgements

This work was supported by the AI-Centered University Program of the Ministry of Science and ICT (MSIT) and the Institute of Information & Communications Technology Planning & Evaluation (IITP) in 2026 (2026-0-00036).

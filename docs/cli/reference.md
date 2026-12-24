# CLI reference

`chaosengine-cli` reaches every backend route, through a typed shortcut or the generic `call` dispatcher. This page
lists the routes, grouped by prefix. A running backend prints the same list:

```bash
./scripts/chaosengine-cli routes --filter /api/<prefix>
```

## Generic dispatcher

```bash
./scripts/chaosengine-cli call <METHOD> <PATH> [--body JSON | --file FILE] [--query KEY=VALUE ...] [--stream]
```

Examples:

```bash
./scripts/chaosengine-cli call GET /api/health
./scripts/chaosengine-cli call POST /api/models/load \
    --body '{"modelRef":"Qwen/Qwen3-4B","speculativeDecoding":true}'
./scripts/chaosengine-cli call GET /api/settings
```

## Endpoints by prefix

### /api/adapters
LoRA adapters found on disk

| Method | Path | Operation |
|---|---|---|
| GET | `/api/adapters` | Get Adapters |

### /api/agent
Agent access: token, permissions, guide, file upload and download

| Method | Path | Operation |
|---|---|---|
| GET | `/api/agent/access` | Get Agent Access |
| POST | `/api/agent/access` | Update Agent Access |
| GET | `/api/agent/files` | Download Output File |
| GET | `/api/agent/guide` | Agent Guide |
| POST | `/api/agent/uploads` | Upload Input Image |

### /api/auth
The API key of the running app

| Method | Path | Operation |
|---|---|---|
| GET | `/api/auth/session` | Auth Session |

### /api/benchmarks
Benchmark runs

| Method | Path | Operation |
|---|---|---|
| POST | `/api/benchmarks/cancel` | Cancel Benchmark |
| GET | `/api/benchmarks/progress` | Benchmark Progress |
| POST | `/api/benchmarks/run` | Run Benchmark |
| DELETE | `/api/benchmarks/{run_id}` | Delete Benchmark |

### /api/busy-advice
What to wait for or unload before a heavy job

| Method | Path | Operation |
|---|---|---|
| GET | `/api/busy-advice` | Busy Advice Route |

### /api/cache
Memory and speed preview per cache strategy

| Method | Path | Operation |
|---|---|---|
| GET | `/api/cache/preview` | Cache Preview |

### /api/chat
Chat sessions, generate, compare, HTML challenges

| Method | Path | Operation |
|---|---|---|
| POST | `/api/chat` | Model server API: chat |
| POST | `/api/chat/compare` | Compare Models |
| POST | `/api/chat/generate` | Generate |
| POST | `/api/chat/generate/stream` | Generate Stream |
| POST | `/api/chat/generate/{session_id}/cancel` | Cancel Generate |
| GET | `/api/chat/html-challenges` | List Html Challenges |
| POST | `/api/chat/html-challenges` | Run Html Challenge |
| POST | `/api/chat/html-challenges/open-file` | Open Html Challenge File |
| DELETE | `/api/chat/html-challenges/{challenge_id}` | Delete Html Challenge |
| GET | `/api/chat/html-challenges/{challenge_id}` | Get Html Challenge |
| GET | `/api/chat/html-challenges/{challenge_id}/files/{slot_id}` | Get Html Challenge File |
| POST | `/api/chat/html-challenges/{challenge_id}/slots/{slot_id}/repair` | Repair Html Challenge Slot |
| POST | `/api/chat/html-challenges/{challenge_id}/slots/{slot_id}/retry` | Retry Html Challenge Slot |
| PATCH | `/api/chat/html-challenges/{challenge_id}/slots/{slot_id}/validation` | Update Html Challenge Slot Validation |
| GET | `/api/chat/keepgoing/{session_id}` | Keep Going Status |
| POST | `/api/chat/keepgoing/{session_id}/stop` | Keep Going Stop |
| POST | `/api/chat/search` | Search Chats |
| POST | `/api/chat/sessions` | Create Session |
| DELETE | `/api/chat/sessions/{session_id}` | Delete Session |
| GET | `/api/chat/sessions/{session_id}` | Get Session |
| PATCH | `/api/chat/sessions/{session_id}` | Update Session |
| POST | `/api/chat/sessions/{session_id}/delve/{message_index}` | Delve Message |
| GET | `/api/chat/sessions/{session_id}/documents` | List Session Documents |
| POST | `/api/chat/sessions/{session_id}/documents` | Upload Session Document |
| DELETE | `/api/chat/sessions/{session_id}/documents/{doc_id}` | Delete Session Document |
| POST | `/api/chat/sessions/{session_id}/fork` | Fork Session |
| POST | `/api/chat/sessions/{session_id}/variants` | Add Message Variant |
| GET | `/api/chat/studio/jobs/{job_id}` | Studio Job Status |
| POST | `/api/chat/studio/jobs/{job_id}/cancel` | Cancel Studio Job |
| GET | `/api/chat/studio/jobs/{job_id}/media` | Studio Job Media |
| POST | `/api/chat/studio/plans/{plan_id}/decision` | Decide Studio Plan |
| POST | `/api/chat/studio/price` | Price Studio Render |
| GET | `/api/chat/studio/sessions/{session_id}/turn` | Studio Turn |
| GET | `/api/chat/studio/tiers` | Studio Tiers |

### /api/cleanup
Settings > Disk usage > Clean up

| Method | Path | Operation |
|---|---|---|
| POST | `/api/cleanup/delete` | Delete Cleanup Items |
| GET | `/api/cleanup/items` | List Cleanup Items |

### /api/diagnostics
Snapshot, log tail, runtime re-extract

| Method | Path | Operation |
|---|---|---|
| POST | `/api/diagnostics/hf-repo/delete` | Diagnostics Delete Hf Repo |
| GET | `/api/diagnostics/log-tail` | Diagnostics Log Tail |
| POST | `/api/diagnostics/reextract-runtime` | Reextract Runtime |
| GET | `/api/diagnostics/snapshot` | Diagnostics Snapshot |
| GET | `/api/diagnostics/storage-children` | Diagnostics Storage Children |
| GET | `/api/diagnostics/storage-top` | Diagnostics Storage Top |

### /api/embed
Embeddings in another common format

| Method | Path | Operation |
|---|---|---|
| POST | `/api/embed` | Model server API: embed |

### /api/embeddings
Embeddings in another common format

| Method | Path | Operation |
|---|---|---|
| POST | `/api/embeddings` | Model server API: embeddings |

### /api/files
Open or show a file on this computer

| Method | Path | Operation |
|---|---|---|
| POST | `/api/files/open` | Open Media File |

### /api/finetuning
Fine-tuning (not built yet: start answers 501)

| Method | Path | Operation |
|---|---|---|
| POST | `/api/finetuning/start` | Start Finetuning |
| GET | `/api/finetuning/status` | Get Finetuning Status |

### /api/generate
Text generation for apps that use a model server host setting

| Method | Path | Operation |
|---|---|---|
| POST | `/api/generate` | Model server API: generate |

### /api/health
Liveness probe; needs no API key

| Method | Path | Operation |
|---|---|---|
| GET | `/api/health` | Health |

### /api/hf-stats
Download and like counts from Hugging Face

| Method | Path | Operation |
|---|---|---|
| GET | `/api/hf-stats` | Hf Stats For Rows |

### /api/images
Image generation, gallery, models and upscaling

| Method | Path | Operation |
|---|---|---|
| POST | `/api/images/cancel` | Cancel Image Generation |
| GET | `/api/images/catalog` | Image Catalog |
| POST | `/api/images/download` | Download Image Model |
| POST | `/api/images/download/cancel` | Cancel Image Download |
| POST | `/api/images/download/delete` | Delete Image Download |
| GET | `/api/images/download/status` | Image Download Status |
| POST | `/api/images/generate` | Generate Image |
| GET | `/api/images/library` | Image Library |
| GET | `/api/images/outputs` | Image Outputs |
| DELETE | `/api/images/outputs/{artifact_id}` | Delete Image Output Endpoint |
| GET | `/api/images/outputs/{artifact_id}` | Image Output Detail |
| GET | `/api/images/outputs/{artifact_id}/file` | Image Output File |
| GET | `/api/images/outputs/{artifact_id}/preview` | Image Output Preview |
| POST | `/api/images/preload` | Preload Image Model |
| GET | `/api/images/progress` | Image Generation Progress |
| GET | `/api/images/runtime` | Image Runtime Status |
| POST | `/api/images/unload` | Unload Image Model |
| GET | `/api/images/upscale` | Image Upscale Status |
| POST | `/api/images/upscale` | Upscale Image |

### /api/jobs
The shared queue of heavy jobs

| Method | Path | Operation |
|---|---|---|
| GET | `/api/jobs/finished` | Jobs Finished |

### /api/licence-gate
Models with territory limits

| Method | Path | Operation |
|---|---|---|
| GET | `/api/licence-gate` | Licence Gate Status |
| POST | `/api/licence-gate/confirm` | Confirm Licence Gate |
| POST | `/api/licence-gate/withdraw` | Withdraw Licence Gate |

### /api/metrics
Live GPU metrics

| Method | Path | Operation |
|---|---|---|
| GET | `/api/metrics/gpu` | Gpu Snapshot |

### /api/models
Chat models: catalog, library, download, convert, load, unload

| Method | Path | Operation |
|---|---|---|
| POST | `/api/models/convert` | Convert Model |
| POST | `/api/models/convert/cancel` | Cancel Conversion |
| GET | `/api/models/convert/progress` | Conversion Progress |
| POST | `/api/models/delete` | Delete Model Path |
| POST | `/api/models/download` | Download Model |
| POST | `/api/models/download/cancel` | Cancel Download |
| POST | `/api/models/download/delete` | Delete Download |
| GET | `/api/models/download/status` | Download Status |
| GET | `/api/models/hub-files` | Hub Files |
| GET | `/api/models/hub-readme` | Hub Readme |
| GET | `/api/models/hub-repo` | Hub Repo |
| GET | `/api/models/hub-search` | Search Hub |
| POST | `/api/models/import` | Import Model |
| GET | `/api/models/import/scan` | Import Scan |
| GET | `/api/models/list-weights` | List Weights |
| POST | `/api/models/load` | Load Model |
| POST | `/api/models/load/cancel` | Cancel Model Load |
| GET | `/api/models/memory-check` | Model Memory Check |
| POST | `/api/models/processes/stop` | Stop Model Process |
| POST | `/api/models/processes/stop-idle` | Stop Idle Model Processes |
| GET | `/api/models/quantized-variants` | Quantized Variants |
| POST | `/api/models/rescan` | Rescan Library |
| POST | `/api/models/resolve-hf` | Resolve Hf |
| POST | `/api/models/reveal` | Reveal Model Path |
| GET | `/api/models/search` | Search Models |
| POST | `/api/models/share-lmstudio` | Share a downloaded model with another app's folder |
| POST | `/api/models/unload` | Unload Model |

### /api/music
Music, sounds and the Music and Audio Library

| Method | Path | Operation |
|---|---|---|
| POST | `/api/music/acemusic/install` | Start Acemusic Install |
| POST | `/api/music/acemusic/install/cancel` | Cancel Acemusic Install |
| GET | `/api/music/acemusic/install/status` | Acemusic Install Status |
| POST | `/api/music/cancel` | Cancel Music |
| GET | `/api/music/catalog` | Music Catalog |
| POST | `/api/music/download` | Download Music Model |
| POST | `/api/music/download/cancel` | Cancel Music Download |
| POST | `/api/music/download/delete` | Delete Music Download |
| GET | `/api/music/download/status` | Music Download Status |
| POST | `/api/music/estimate` | Music Estimate |
| POST | `/api/music/generate` | Generate Music |
| POST | `/api/music/install` | Start Install |
| POST | `/api/music/install/cancel` | Cancel Install |
| GET | `/api/music/install/status` | Install Status |
| GET | `/api/music/library` | List Library |
| POST | `/api/music/library/delete` | Delete Library Items |
| DELETE | `/api/music/library/{item_id}` | Delete Library Item |
| GET | `/api/music/library/{item_id}` | Get Library Item |
| POST | `/api/music/library/{item_id}` | Update Library Item |
| GET | `/api/music/library/{item_id}/audio` | Get Library Audio |
| POST | `/api/music/preload` | Preload Music |
| GET | `/api/music/progress` | Music Progress |
| GET | `/api/music/runtime` | Music Runtime Status |
| GET | `/api/music/settings` | Get Settings |
| POST | `/api/music/settings` | Put Settings |
| POST | `/api/music/sound/generate` | Generate Sound |
| POST | `/api/music/sound/install` | Start Sound Install |
| POST | `/api/music/sound/install/cancel` | Cancel Sound Install |
| GET | `/api/music/sound/install/status` | Sound Install Status |
| POST | `/api/music/unload` | Unload Music |
| POST | `/api/music/weights/copy` | Start Weight Copy |
| POST | `/api/music/weights/copy/cancel` | Cancel Weight Copy |
| GET | `/api/music/weights/copy/status` | Weight Copy Status |

### /api/rag
Document search model

| Method | Path | Operation |
|---|---|---|
| GET | `/api/rag/status` | Get Rag Status |

### /api/running-work
What a restart or quit would end

| Method | Path | Operation |
|---|---|---|
| GET | `/api/running-work` | Running Work Route |

### /api/runtime
The loaded model and the engines found

| Method | Path | Operation |
|---|---|---|
| GET | `/api/runtime` | Runtime Status |

### /api/server
Server status, logs and events

| Method | Path | Operation |
|---|---|---|
| GET | `/api/server/events` | Server Events |
| GET | `/api/server/events/stream` | Stream Server Events |
| GET | `/api/server/logs/stream` | Stream Server Logs |
| POST | `/api/server/shutdown` | Shutdown Server |
| GET | `/api/server/status` | Server Status |

### /api/settings
Settings and storage folders

| Method | Path | Operation |
|---|---|---|
| GET | `/api/settings` | Settings |
| PATCH | `/api/settings` | Update Settings |
| POST | `/api/settings/lmstudio-dir` | Set the other app's model folder |
| GET | `/api/settings/storage` | Storage Settings |
| POST | `/api/settings/storage` | Update Storage Path |
| POST | `/api/settings/storage/data-folder` | Change Data Folder |
| POST | `/api/settings/storage/data-folder/check` | Check Data Folder |
| POST | `/api/settings/storage/move` | Start Model Move |
| POST | `/api/settings/storage/move/cancel` | Cancel Model Move |
| GET | `/api/settings/storage/move/status` | Model Move Status |
| GET | `/api/settings/storage/notices` | Storage Notices |

### /api/setup
Install and refresh engines

| Method | Path | Operation |
|---|---|---|
| DELETE | `/api/setup/ffmpeg` | Ffmpeg Remove |
| GET | `/api/setup/ffmpeg` | Ffmpeg Status |
| POST | `/api/setup/ffmpeg/custom` | Ffmpeg Custom |
| POST | `/api/setup/ffmpeg/install` | Ffmpeg Install |
| POST | `/api/setup/ffmpeg/install/cancel` | Ffmpeg Install Cancel |
| GET | `/api/setup/ffmpeg/install/status` | Ffmpeg Install Status |
| GET | `/api/setup/gpu-bundle-info` | Gpu Bundle Info |
| POST | `/api/setup/install-cuda-torch` | Install Cuda Torch |
| POST | `/api/setup/install-embedding-model` | Start Install Embedding Model |
| GET | `/api/setup/install-embedding-model/status` | Install Embedding Model Status |
| POST | `/api/setup/install-gpu-bundle` | Start Install Gpu Bundle |
| GET | `/api/setup/install-gpu-bundle/status` | Install Gpu Bundle Status |
| POST | `/api/setup/install-lipsync-score` | Install Lipsync Score |
| POST | `/api/setup/install-llama-cuda` | Start Llama Cuda Install |
| GET | `/api/setup/install-llama-cuda/status` | Llama Cuda Install Status |
| POST | `/api/setup/install-ltx2` | Start Ltx2 Install |
| GET | `/api/setup/install-ltx2/status` | Ltx2 Install Status |
| POST | `/api/setup/install-mflux` | Start Mflux Install |
| GET | `/api/setup/install-mflux/status` | Mflux Install Status |
| POST | `/api/setup/install-mtplx` | Start Mtplx Install |
| GET | `/api/setup/install-mtplx/status` | Mtplx Install Status |
| POST | `/api/setup/install-package` | Install Pip Package |
| POST | `/api/setup/install-splash` | Post Install Splash |
| GET | `/api/setup/install-splash/status` | Get Install Splash Status |
| POST | `/api/setup/install-system-package` | Install System Package |
| POST | `/api/setup/install-tensorfold` | Start Tensorfold Install |
| POST | `/api/setup/install-tensorfold-native` | Start Tensorfold Native Install |
| GET | `/api/setup/install-tensorfold-native/status` | Tensorfold Native Install Status |
| GET | `/api/setup/install-tensorfold/status` | Tensorfold Install Status |
| POST | `/api/setup/install-video-upscale` | Install Video Upscale |
| POST | `/api/setup/install-video-upscale-quality` | Install Video Upscale Quality |
| POST | `/api/setup/install-vllm` | Start Install Vllm |
| POST | `/api/setup/install-vllm-wsl` | Start Install Vllm Wsl |
| GET | `/api/setup/install-vllm-wsl/status` | Vllm Wsl Status |
| GET | `/api/setup/install-vllm/status` | Vllm Install Status |
| GET | `/api/setup/lipsync-score/status` | Lipsync Score Status |
| GET | `/api/setup/llama-cuda-status` | Llama Cuda Status |
| GET | `/api/setup/llama-server-status` | Llama Server Status |
| GET | `/api/setup/ltx2-status` | Ltx2 Status |
| GET | `/api/setup/mflux-status` | Mflux Status |
| GET | `/api/setup/mtplx-status` | Mtplx Status |
| POST | `/api/setup/refresh-capabilities` | Refresh Capabilities Endpoint |
| DELETE | `/api/setup/sdcpp` | Remove Sdcpp |
| GET | `/api/setup/sdcpp` | Get Sdcpp Status |
| POST | `/api/setup/sdcpp/cancel` | Cancel Sdcpp Install |
| POST | `/api/setup/sdcpp/install` | Install Sdcpp |
| POST | `/api/setup/splash-enabled` | Post Splash Enabled |
| GET | `/api/setup/splash-status` | Get Splash Status |
| POST | `/api/setup/system-install/cancel` | Cancel System Install |
| POST | `/api/setup/system-install/start` | Start System Install |
| GET | `/api/setup/system-install/status` | System Install Status |
| GET | `/api/setup/tensorfold-native-status` | Tensorfold Native Status |
| GET | `/api/setup/tensorfold-status` | Tensorfold Status |
| GET | `/api/setup/torch-upgrade-available` | Torch Upgrade Available |
| GET | `/api/setup/turbo-update-check` | Turbo Update Check |
| POST | `/api/setup/upgrade-torch` | Start Upgrade Torch |
| GET | `/api/setup/upgrade-torch/status` | Upgrade Torch Status |
| POST | `/api/setup/video-upscale-quality/cancel` | Cancel Video Upscale Quality |
| GET | `/api/setup/video-upscale-quality/status` | Video Upscale Quality Status |
| GET | `/api/setup/video-upscale/status` | Video Upscale Status |
| GET | `/api/setup/vllm-status` | Vllm Status |

### /api/show
Model details for apps that use a model server host setting

| Method | Path | Operation |
|---|---|---|
| POST | `/api/show` | Model server API: show a model |

### /api/skills
Imported skills

| Method | Path | Operation |
|---|---|---|
| GET | `/api/skills` | List Skills |
| POST | `/api/skills/import` | Import Skill |
| DELETE | `/api/skills/{skill_id}` | Delete Skill |
| POST | `/api/skills/{skill_id}/enabled` | Set Skill Enabled |

### /api/storyboard
Studio Projects: films, shots, takes, audio, export

| Method | Path | Operation |
|---|---|---|
| POST | `/api/storyboard/import` | Import Bundle |
| GET | `/api/storyboard/lead-status` | Lead Statuses |
| GET | `/api/storyboard/lyrics/speech` | Lyrics Speech |
| GET | `/api/storyboard/projects` | List Projects |
| POST | `/api/storyboard/projects` | Create Project |
| DELETE | `/api/storyboard/projects/{project_id}` | Delete Project |
| GET | `/api/storyboard/projects/{project_id}` | Get Project |
| GET | `/api/storyboard/projects/{project_id}/ambience` | Ambience State |
| POST | `/api/storyboard/projects/{project_id}/ambience/make` | Make Ambience |
| GET | `/api/storyboard/projects/{project_id}/ambience/{job_id}` | Ambience Job |
| POST | `/api/storyboard/projects/{project_id}/ambience/{job_id}/cancel` | Cancel Ambience Job |
| POST | `/api/storyboard/projects/{project_id}/batches` | Create Batch |
| GET | `/api/storyboard/projects/{project_id}/batches/{batch_id}` | Batch Status |
| POST | `/api/storyboard/projects/{project_id}/batches/{batch_id}/cancel` | Cancel Batch |
| POST | `/api/storyboard/projects/{project_id}/batches/{batch_id}/pause` | Pause Batch |
| POST | `/api/storyboard/projects/{project_id}/batches/{batch_id}/resume` | Resume |
| POST | `/api/storyboard/projects/{project_id}/brief/tidy` | Tidy Brief |
| POST | `/api/storyboard/projects/{project_id}/bundle` | Export Bundle |
| GET | `/api/storyboard/projects/{project_id}/candidates` | List Candidate Jobs |
| POST | `/api/storyboard/projects/{project_id}/candidates` | Make Candidates |
| GET | `/api/storyboard/projects/{project_id}/candidates/estimate` | Price Candidates |
| GET | `/api/storyboard/projects/{project_id}/candidates/{job_id}` | Candidate Job |
| POST | `/api/storyboard/projects/{project_id}/candidates/{job_id}/cancel` | Cancel Candidate Job |
| POST | `/api/storyboard/projects/{project_id}/captions/export` | Export Captions |
| POST | `/api/storyboard/projects/{project_id}/captions/generate` | Generate Captions |
| GET | `/api/storyboard/projects/{project_id}/colour` | Colour Overview |
| GET | `/api/storyboard/projects/{project_id}/colour/frame` | Colour Frame |
| POST | `/api/storyboard/projects/{project_id}/cut-plan` | Propose Cut Plan |
| GET | `/api/storyboard/projects/{project_id}/effects` | Effects Status |
| POST | `/api/storyboard/projects/{project_id}/effects` | Make Effect |
| POST | `/api/storyboard/projects/{project_id}/estimate` | Estimate Batch |
| GET | `/api/storyboard/projects/{project_id}/files` | Get File |
| GET | `/api/storyboard/projects/{project_id}/films` | List Films |
| POST | `/api/storyboard/projects/{project_id}/flow/describe` | Describe Character |
| POST | `/api/storyboard/projects/{project_id}/flow/step` | Remember Step |
| POST | `/api/storyboard/projects/{project_id}/flow/style-words` | Write Style Words |
| POST | `/api/storyboard/projects/{project_id}/flow/suggest-cast` | Suggest Cast |
| GET | `/api/storyboard/projects/{project_id}/guide` | Get Guide |
| GET | `/api/storyboard/projects/{project_id}/lead` | Lead Read |
| POST | `/api/storyboard/projects/{project_id}/lead` | Lead Open |
| GET | `/api/storyboard/projects/{project_id}/lead/ready` | Lead Ready |
| POST | `/api/storyboard/projects/{project_id}/lead/start` | Lead Start |
| POST | `/api/storyboard/projects/{project_id}/lead/stop` | Lead Stop |
| GET | `/api/storyboard/projects/{project_id}/lines` | Lines State |
| POST | `/api/storyboard/projects/{project_id}/lines/speak` | Speak Lines |
| GET | `/api/storyboard/projects/{project_id}/lines/{job_id}` | Speak Job |
| POST | `/api/storyboard/projects/{project_id}/lines/{job_id}/cancel` | Cancel Speak Job |
| POST | `/api/storyboard/projects/{project_id}/lyrics/captions` | Lyric Captions |
| POST | `/api/storyboard/projects/{project_id}/lyrics/transcribe` | Lyric Transcribe |
| POST | `/api/storyboard/projects/{project_id}/ops` | Run Op |
| POST | `/api/storyboard/projects/{project_id}/otio` | Export Otio |
| GET | `/api/storyboard/projects/{project_id}/peaks` | Get Peaks |
| POST | `/api/storyboard/projects/{project_id}/plan/direct` | Plan Direct |
| POST | `/api/storyboard/projects/{project_id}/plan/fill` | Plan Fill |
| POST | `/api/storyboard/projects/{project_id}/plan/propose` | Plan Propose |
| POST | `/api/storyboard/projects/{project_id}/plan/rework` | Plan Rework |
| GET | `/api/storyboard/projects/{project_id}/plan/status` | Plan Status |
| POST | `/api/storyboard/projects/{project_id}/proxies` | Preview Copies |
| POST | `/api/storyboard/projects/{project_id}/redo` | Redo |
| GET | `/api/storyboard/projects/{project_id}/render` | Render Status |
| POST | `/api/storyboard/projects/{project_id}/render` | Render |
| POST | `/api/storyboard/projects/{project_id}/render/cancel` | Cancel Render |
| GET | `/api/storyboard/projects/{project_id}/score` | Score Status |
| POST | `/api/storyboard/projects/{project_id}/score` | Make Score |
| POST | `/api/storyboard/projects/{project_id}/score/pick` | Pick Score |
| POST | `/api/storyboard/projects/{project_id}/score/write` | Write Score |
| GET | `/api/storyboard/projects/{project_id}/shot-checks` | Shot Checks |
| GET | `/api/storyboard/projects/{project_id}/shot-templates` | Shot Templates Of |
| POST | `/api/storyboard/projects/{project_id}/song` | Attach |
| POST | `/api/storyboard/projects/{project_id}/song/lines-out` | Lines Out |
| POST | `/api/storyboard/projects/{project_id}/song/vocals` | Attach Song Vocals |
| POST | `/api/storyboard/projects/{project_id}/undo` | Undo |
| POST | `/api/storyboard/projects/{project_id}/variant` | Save Variant |
| POST | `/api/storyboard/projects/{project_id}/voices/suggest` | Suggest Voices |
| GET | `/api/storyboard/sample` | Sample Info |
| POST | `/api/storyboard/sample` | Install Sample |
| GET | `/api/storyboard/sample/poster` | Sample Poster |
| GET | `/api/storyboard/still-models` | Still Models |
| POST | `/api/storyboard/uploads` | Upload Picture |
| POST | `/api/storyboard/uploads/media` | Upload Media |

### /api/system
GPU probe

| Method | Path | Operation |
|---|---|---|
| GET | `/api/system/gpu-status` | System Gpu Status |

### /api/tags
Model list for apps that use a model server host setting

| Method | Path | Operation |
|---|---|---|
| GET | `/api/tags` | Model server API: list the models |

### /api/tools
Built-in tools

| Method | Path | Operation |
|---|---|---|
| GET | `/api/tools` | List Tools |

### /api/version
Version for apps that use a model server host setting

| Method | Path | Operation |
|---|---|---|
| GET | `/api/version` | Model server API: version |

### /api/video
Video generation, gallery, models and upscaling

| Method | Path | Operation |
|---|---|---|
| POST | `/api/video/cancel` | Cancel Video Generation |
| GET | `/api/video/catalog` | Video Catalog |
| POST | `/api/video/download` | Download Video Model |
| POST | `/api/video/download/cancel` | Cancel Video Download |
| POST | `/api/video/download/delete` | Delete Video Download |
| GET | `/api/video/download/status` | Video Download Status |
| POST | `/api/video/generate` | Generate Video |
| POST | `/api/video/inputs/picture` | Start Picture |
| POST | `/api/video/inputs/vocal` | Vocal Length |
| GET | `/api/video/library` | Video Library |
| GET | `/api/video/mlx-runtime` | Mlx Video Runtime Status |
| GET | `/api/video/outputs` | Video Outputs |
| DELETE | `/api/video/outputs/{artifact_id}` | Delete Video Output Endpoint |
| GET | `/api/video/outputs/{artifact_id}` | Video Output Detail |
| GET | `/api/video/outputs/{artifact_id}/file` | Video Output File |
| GET | `/api/video/outputs/{artifact_id}/poster` | Video Output Poster |
| POST | `/api/video/preload` | Preload Video Model |
| GET | `/api/video/progress` | Video Generation Progress |
| GET | `/api/video/runtime` | Video Runtime Status |
| GET | `/api/video/sdcpp-runtime` | Sdcpp Runtime Status |
| POST | `/api/video/unload` | Unload Video Model |
| POST | `/api/video/upscale` | Start Upscale |
| GET | `/api/video/upscale/folder` | Get Output Folder |
| POST | `/api/video/upscale/folder` | Set Output Folder |
| GET | `/api/video/upscale/jobs` | List Upscale Jobs |
| GET | `/api/video/upscale/jobs/{job_id}` | Upscale Status |
| POST | `/api/video/upscale/jobs/{job_id}/cancel` | Cancel Upscale |
| GET | `/api/video/upscale/jobs/{job_id}/file` | Upscale File |
| GET | `/api/video/upscale/jobs/{job_id}/frame` | Upscale Frame |
| POST | `/api/video/upscale/jobs/{job_id}/resume` | Resume Upscale |
| GET | `/api/video/upscale/models` | Upscale Models |
| POST | `/api/video/upscale/probe` | Probe Upscale Input |

### /api/voice
Voice setup, speech, cloned voices, transcripts and the Voice Library

| Method | Path | Operation |
|---|---|---|
| GET | `/api/voice/clone/models` | Clone Models |
| POST | `/api/voice/clone/models/delete` | Delete Speech Model |
| GET | `/api/voice/clone/models/delete-plan` | Speech Model Delete Plan |
| POST | `/api/voice/clone/models/download` | Download Clone Model |
| POST | `/api/voice/clone/models/download/cancel` | Cancel Speech Model Download |
| POST | `/api/voice/clone/speak` | Speak Cloned |
| GET | `/api/voice/clone/voices` | List Cloned Voices |
| POST | `/api/voice/clone/voices` | Create Cloned Voice |
| DELETE | `/api/voice/clone/voices/{voice_id}` | Delete Cloned Voice |
| GET | `/api/voice/clone/watermark/{item_id}` | Detect Library Watermark |
| POST | `/api/voice/encode` | Encode Audio |
| POST | `/api/voice/extras/remove` | Remove Extra |
| POST | `/api/voice/install` | Start Install |
| POST | `/api/voice/install/cancel` | Cancel Install |
| GET | `/api/voice/install/status` | Install Status |
| GET | `/api/voice/library` | List Library |
| POST | `/api/voice/library/delete` | Delete Library Items |
| POST | `/api/voice/library/speech` | Save Speech |
| POST | `/api/voice/library/transcript` | Save Transcript |
| DELETE | `/api/voice/library/{item_id}` | Delete Library Item |
| GET | `/api/voice/library/{item_id}` | Get Library Item |
| POST | `/api/voice/library/{item_id}` | Update Library Item |
| GET | `/api/voice/library/{item_id}/audio` | Get Library Audio |
| GET | `/api/voice/models` | List Voice Models |
| GET | `/api/voice/runtime` | Voice Runtime |
| GET | `/api/voice/settings` | Get Settings |
| POST | `/api/voice/settings` | Put Settings |
| POST | `/api/voice/speak` | Speak |
| POST | `/api/voice/speak/cancel` | Speak Cancel |
| GET | `/api/voice/speak/queue` | Speak Queue |
| POST | `/api/voice/speak/stream` | Speak Stream |
| POST | `/api/voice/stt/delete` | Delete Dictation Model |
| POST | `/api/voice/synthesize` | Synthesize |
| POST | `/api/voice/transcribe` | Transcribe |
| POST | `/api/voice/transcribe/cancel` | Transcribe Cancel |
| POST | `/api/voice/uninstall` | Remove Voice Runtime |
| POST | `/api/voice/vad` | Voice Activity |
| GET | `/api/voice/voices` | List Voices |
| POST | `/api/voice/worker/stop` | Stop Worker |

### /api/workspace
Everything the app needs at start, in one answer

| Method | Path | Operation |
|---|---|---|
| GET | `/api/workspace` | Workspace |

### /api/workspaces
Groups of documents shared by chats

| Method | Path | Operation |
|---|---|---|
| GET | `/api/workspaces` | List Workspaces |
| POST | `/api/workspaces` | Create Workspace |
| DELETE | `/api/workspaces/{workspace_id}` | Delete Workspace |
| PATCH | `/api/workspaces/{workspace_id}` | Update Workspace |
| POST | `/api/workspaces/{workspace_id}/documents` | Upload Workspace Document |
| DELETE | `/api/workspaces/{workspace_id}/documents/{doc_id}` | Delete Workspace Document |

### /mcp
The agent bridge (MCP)

| Method | Path | Operation |
|---|---|---|
| GET | `/mcp` | Mcp Get |
| POST | `/mcp` | Mcp Endpoint |

### /v1
OpenAI-compatible API

| Method | Path | Operation |
|---|---|---|
| POST | `/v1/chat/completions` | Openai Chat Completion |
| POST | `/v1/embeddings` | Openai Embeddings |
| GET | `/v1/models` | List Openai Models |

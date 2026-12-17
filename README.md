# HazeBusters: Clear Air Window

**Build for winter, run it on AWS.** Winter smog makes a cold morning harder. A college captain picking a slot for nets, a school deciding whether PE goes outdoors, or anyone planning a morning walk usually gets one city-wide number. HazeBusters compares the grounds near you, finds **the hours when the air clears**, and tells you how far away and how old each reading is.

Built for **Winter Hacks**, in collaboration with **AWS Builder Center**. Theme: *winter and the festive season*. Our "one person, one moment": **a campus cricket captain during a spell of December smog**, picking a time and ground for practice.

**Code:** https://github.com/Jiyare06/winter-hacks · **Live demo:** https://main.dxwuap9t49si3.amplifyapp.com · **Demo video:** https://youtu.be/rxz5jJ9uge0 · Write-up: [`docs/WRITEUP.md`](docs/WRITEUP.md)

## What it does

### Clear Air Window (new for winter)
1. **Add up to four grounds** (presets or GPS) and pick what it's for: team practice, school PE or a walk/run.
2. **Compare.** Each ground gets its own CPCB-style AQI: the nearest WAQI station if it is within 25 km and reported in the last 3 hours, otherwise the CAMS model (~45 km grid, via Open-Meteo). Every row shows **where the number came from and when that station last reported**.
3. **The hard part: fair comparison.** A station next door and a model estimate aren't equally good, so each ground gets a likely range: about ±15% for a fresh station, ±30% for an old or distant one, ±35% for CAMS. A ground is only called better when the ranges don't overlap. Otherwise the app says **"too close to call"**, or that two grounds sit in **the same CAMS grid cell** and can't be told apart.
4. **Best window.** The earliest 3-hour slot with AQI ≤ 100 inside the profile's hours, today or tomorrow.
5. **Alerts.** Save the grounds with an email address. An **EventBridge Scheduler** job checks them every hour from 06:00 to 19:00 IST and emails through **SNS** when a clear window opens, and straight away when one closes. "Too close to call" results stay quiet, and alerts are at least 2 h apart, so patchy station updates don't turn into spam.

### Single-place check (with an optional clip)
Pick a profile and a place to get the AQI, its source and confidence, an outdoor yes/limit/no, and advice in English and Hindi (Amazon Bedrock, with a template fallback) read aloud by Amazon Polly. An optional 10 s clip goes through a quality gate, then a smoke/fire classifier with a CAM heatmap and a YOLO11n vehicle count. These are hints only and never change the AQI.

## AWS architecture (ap-south-1)

```
Amplify Hosting (PWA)
 ├─► API Gateway HTTP API (throttled)
 │     ├─ POST /compare ─► Lambda compare ──┐                      AirLayer (Lambda layer):
 │     ├─ POST/GET/DELETE /watches ─► Lambda watches ─► SNS subscribe   air logic + CPCB AQI
 │     ├─ POST /jobs ─► Lambda create_job ─► DynamoDB Jobs (TTL) + presigned S3 PUT
 │     └─ GET /jobs/{id} ─► Lambda get_job ─► presigned audio / heatmap URLs
 │                                          ▼
 │                          DynamoDB Readings: 20-min air cache per ~1 km cell
 │                          + hourly station-vs-CAMS validation log (TTL)
 │
 ├─ EventBridge Scheduler cron(0 6-19 * * ? *) Asia/Kolkata
 │     └─► Lambda watcher ─► DynamoDB Watches (TTL) ─► SNS topic (filter policy per watch) ─► email
 │
 └─ S3 uploads/ ─(event)─► Lambda container image (ECR) "processor":
       quality gate → smoke/fire ONNX + CAM, YOLO11n ONNX → air (WAQI + CAMS) → Bedrock Nova 2 Lite → Polly
       → DynamoDB; failures → SQS dead-letter queue

Ops: X-Ray tracing on every function · CloudWatch alarms (processor errors, DLQ, watcher) → SNS ops topic
     · CloudWatch dashboard with custom EMF metrics (WatchesChecked, AlertsSent, CacheHits, WeakDataGrounds)
```

| AWS service | What it does here |
|---|---|
| **EventBridge Scheduler** | Hourly Clear Air Window checks in IST, with retry and max event age |
| **Lambda** (zip + container image) | compare, watches, watcher, create/get job, ONNX clip processor |
| **Lambda layer** | One copy of the air logic shared by the zip functions |
| **DynamoDB** | Jobs, Watches, Readings; TTL everywhere, point-in-time recovery on jobs |
| **SNS** | Encrypted alert topic; one topic, per-watch subscription filter policies; ops topic for alarms |
| **API Gateway (HTTP API)** | Public API with stage throttling |
| **S3** | Clip uploads (presigned), audio and heatmaps; 7-day lifecycle |
| **ECR** | Container image for the processor (ONNX Runtime, OpenCV) |
| **Bedrock** (Amazon Nova 2 Lite, Converse) | Phrases our computed numbers as EN/HI advice; validated, template fallback |
| **Polly** (neural, hi-IN / en-IN) | Spoken advice |
| **SQS** | Dead-letter queue for failed clip jobs |
| **CloudWatch + X-Ray** | Alarms, dashboard, EMF custom metrics, traces |
| **Amplify Hosting** | The PWA |
| **SAM / CloudFormation** | All of the above as code: [`infra/template.yaml`](infra/template.yaml) |

## Repo layout
| Path | What |
|---|---|
| `frontend/` | PWA (plain HTML/CSS/JS, no build step); Clear Air Window UI in `window.js` |
| `infra/` | SAM template; Lambdas in `functions/` (`compare`, `watches`, `watcher`, `create_job`, `get_job`, shared `common/`); container processor in `processor/`; `build_layer.py`; `validation_report.py`; e2e test |
| `backend/` | Air logic (`src/air/`: WAQI, Open-Meteo/CAMS, combine, decision rules, **`grounds.py`** for comparison and alert rules), API contract, official station index |
| `shared/` | `cpcb_aqi`: CPCB-style AQI from PM2.5/PM10 (no dependencies) |
| `ml/` | Experiments and models: image→AQI (dropped), CAMS validation, smoke/fire classifier, YOLO export; results in `ml/RESULTS.md` |
| `design/`, `docs/` | Design notes, write-up, blog |

## Run the tests
```bash
cd shared && uv run pytest -q
cd backend && uv run pytest -q          # HTTP mocked; includes test_grounds.py
cd ml && uv run pytest -q               # data-dependent tests skip without $DATA_DIR
cd infra && uv run --no-project --with pytest --with boto3 --with numpy --with pillow --with onnxruntime==1.31.0 pytest -q tests
```

## Deploy
1. **Models** (clip check only): produce them with `ml/` and copy `smokefire.onnx`, `head.npz`, `export_report.json` and `yolo11n.onnx` into `infra/processor/models/` (not in git).
2. **Layer + stack:**
   ```bash
   python infra/build_layer.py            # assembles infra/layers/air/ (gitignored)
   cd infra && sam build && sam deploy    # first time: sam deploy --guided
   ```
   `WaqiToken` is a NoEcho parameter. `OpsEmail` is optional and subscribes an address to the alarm topic. Keep `samconfig.toml` out of git.
3. **Frontend:** set `API_BASE` in `frontend/config.js` to the stack's `ApiUrl` output, bump `CACHE_VERSION` in `sw.js`, then upload to Amplify Hosting (`frontend/README.md`). `?mock=window` shows a sample comparison without the API.
4. **Validation:** after a few days of alerts, `python infra/validation_report.py --stack hazebusters` re-checks the CAMS ×1.25 correction against this winter's hourly station pairs.

Never commit `.env`, tokens, account IDs, datasets, clips or model weights.

## Honest limits
- CPCB-style AQI from hourly PM, not the official 24-hour multi-pollutant index.
- CAMS is coarse (~45 km). Its ×1.25 correction was fitted on daily 2023-24 data from three cities; the hourly validation log exists to re-fit it.
- The uncertainty ranges are documented heuristics, not calibrated intervals.
- The smoke detector doesn't transfer well to distant plumes (Pyro-SDIS recall 13%). It's an experimental hint and never changes the AQI or the decision.

## Credits
- **TRAQID:** Kathalkar et al., ICVGIP 2024 (research use).
- **India/Nepal air-pollution images:** Kaggle, CC BY-NC-SA 3.0 IGO, with Eff-AQI (Utomo et al., GoodIT '23).
- **D-Fire:** Venâncio et al. 2022, CC0. **Pyro-SDIS:** Pyronear, Apache-2.0.
- **CAMS** (Copernicus Atmosphere Monitoring Service) via **Open-Meteo** (non-commercial use, attribution required).
- **Live station readings:** World Air Quality Index project (aqicn.org).
- **PyTorch / torchvision** (EfficientNet-B0 ImageNet weights).
- **Official station index** (`backend/src/air/official_stations.json`): derived from Kaggle "India AQI 2010–2024" by omsandeeppatil (https://www.kaggle.com/datasets/omsandeeppatil/indian-aqi-stations), **CC BY-SA 4.0**. We kept only station code, city, state and rounded coordinates (`backend/build_station_index.py`); the derived file is shared under the same licence.

## Licence
- **Ultralytics YOLO11n** (vehicle detection) is **AGPL-3.0**, so this repository stays open source under AGPL-3.0-compatible terms. Weights are downloaded at build time and not committed.
- **Our code:** AGPL-3.0, see [`LICENSE`](LICENSE). Third-party data and models keep their own licences.
- **Data:** TRAQID, the India/Nepal images and the Open-Meteo free tier are non-commercial.

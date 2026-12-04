# Image Registry + Verification API (Weeks 1-3)

Backend for the image verification project. Every uploaded image is fingerprinted with a SHA-256 hash
(exact match) and a perceptual hash (near-duplicate match), stored in PostgreSQL, and served through a
FastAPI REST API. `POST /verify` looks an image up in the registry, runs it through the three verification
barriers (watermark, deepfake, tampering) and returns a verdict.

## Setup

### 1. PostgreSQL 14 or newer
Version 14+ is required because similarity search uses SQL `bit_count`.
Create two databases (the second is used only by the tests):

```bash
psql -U postgres -c "CREATE DATABASE image_registry;"
psql -U postgres -c "CREATE DATABASE image_registry_test;"
```

Set both databases to UTC (otherwise one registry test sees your local time zone and fails):

```sql
ALTER DATABASE image_registry SET timezone TO 'UTC';
ALTER DATABASE image_registry_test SET timezone TO 'UTC';
```

### 2. Python environment
Python 3.10 to 3.12.
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # includes torch: a large download
```

### 3. Configure
```bash
cp .env.example .env             # Windows: copy .env.example .env
```
Edit `DATABASE_URL` and `TEST_DATABASE_URL` in `.env` so the user and password match your PostgreSQL install.
Optional Week 3 settings (defaults shown):

| Variable | Default | Meaning |
|---|---|---|
| `BARRIER_TIMEOUT_SECONDS` | 60 | Time limit per barrier; a slower one is reported as an error (0 = no limit) |
| `MAX_BARRIER_RESULT_BYTES` | 200000 | A barrier result bigger than this is replaced by a short note |
| `WARMUP_ON_STARTUP` | true | Load the models when the server starts, so the first request is fast |

### 4. Create the tables
```bash
alembic upgrade head
```

### 5. Run the server
```bash
uvicorn app.main:app --reload
```
The first start is slower: it loads the deepfake model (`AI_Detector/best.pth`).
Open http://127.0.0.1:8000/docs for interactive API docs (you can upload images from the browser there).

### 6. Run the tests
```bash
pytest
```
Tests use `TEST_DATABASE_URL` and roll back after every test, so real data is never touched.
Almost all tests replace the barrier pipeline with a fake. The one exception is
`test_works_with_persons_1_pipeline_unchanged`, which runs the real pipeline (it loads the model, so it takes a few seconds).

## API

| Method | Path | Description | Success |
|---|---|---|---|
| POST | `/images` | Upload a JPEG/PNG (multipart field `file`) and **register** it | 201 new, 200 duplicate |
| GET | `/images/{id}` | Image metadata | 200 |
| GET | `/images/{id}/file` | The stored image file | 200 |
| GET | `/images?limit=50&offset=0` | List registered images (newest first) | 200 |
| POST | `/verify` | Upload a JPEG/PNG (multipart field `file`); registry lookup + barriers + verdict; saves a verification record. **Does not register the image.** | 200 |
| GET | `/verifications/{id}` | A saved verification record | 200 |
| GET | `/verifications?limit=50&offset=0` | List saved verifications (newest first) | 200 |
| GET | `/health` | Liveness check | 200 |

Errors always look like `{"error": {"code": "...", "message": "..."}}`:

| Status | When |
|---|---|
| 400 | empty file, corrupt/truncated JPEG or PNG, invalid parameters, missing `file` field |
| 404 | unknown image or verification id, unknown route, stored file missing |
| 413 | file larger than `MAX_UPLOAD_BYTES` (default 10 MB) |
| 415 | not a JPEG or PNG (decided from file contents, not the filename or Content-Type) |
| 500 | unexpected server error (`internal_error`); details go to the server log, never to the client |

`POST /verify` uses exactly the same validation as `POST /images`, so its 400/413/415 errors are identical.

Try it:
```bash
curl -F file=@photo.png http://127.0.0.1:8000/images
curl -F file=@photo.png http://127.0.0.1:8000/verify
curl http://127.0.0.1:8000/verifications/1
```
(On Windows PowerShell use `curl.exe`.) `phash` is returned as a 16-character hex string (a 64-bit number can lose precision as a JSON number).

### `POST /verify` response example (abbreviated)

```json
{
  "status": "success",
  "request_id": 12,
  "registry": {"found": true, "image_id": 7, "match_type": "similar", "distance": 2},
  "barriers_results": {
    "watermark": {"status": "ok", "result": {"barrier": "watermark", "status": "not_found", "payload_found": false, "payload": null, "payload_matched": null}},
    "deepfake":  {"status": "ok", "result": {"barrier": "ai_deepfake", "score": 0.12, "label": "real", "error": null}},
    "tampering": {"status": "ok", "result": {"barrier": "tampering", "status": "tampered", "score": 0.9, "region_count": 1,
                  "evidence": {"tampered_regions": [{"nx": 0.15, "ny": 0.15, "nw": 0.3, "nh": 0.25, "score": 0.88, "severity": "high"}]}}}
  },
  "verdict": "TAMPERED",
  "confidence_score": 0.7,
  "message": "All 3 barriers completed. Verdict: TAMPERED. Tampering detector identified strong evidence of manipulation. 1 suspicious region covering 13.3% of the image; strongest is in the upper-center (score 0.88, high)."
}
```

- `status`: `success` (all barriers ok), `partial` (at least one failed), `failed` (all failed). A barrier that crashes,
  times out, or returns an `error` of its own never fails the request; it shows up as
  `{"status": "error", "result": null, "error": "..."}`.
- `registry.match_type`: `exact` (same bytes, distance 0), `similar` (closest near-duplicate within the Hamming
  threshold), `none` (`image_id` and `distance` are `null`).
- `barriers_results.<name>.result` is what the barrier's `process()` returned, cleaned for JSON: numpy values become
  plain lists/numbers, NaN becomes `null`, the deepfake heat-map (`heatmap_png_base64`) is removed, and a result bigger
  than `MAX_BARRIER_RESULT_BYTES` is replaced by `{"omitted": "..."}`.
- `verdict`: `AUTHENTIC`, `AI_GENERATED`, `TAMPERED` or `INCONCLUSIVE` (from `VerdictFusionEngine`, Person 1).
  `confidence_score` is a rule-based number between 0.05 and 0.95 (not a probability) that goes up when barriers agree and
  down when they conflict; it is `null` for `INCONCLUSIVE`. The reasons, and any conflicts between barriers, are written into `message`.

## How `/verify` works (Week 3)

1. The upload is validated exactly like `POST /images`.
2. Registry lookup (read-only): exact, similar or none.
3. If there is a match, the **stored original is passed to the tampering barrier as `reference_path`**, so it can
   compare the submitted image with the registered one. The other barriers do not use it.
4. The three barriers run in parallel on a temporary file (deleted afterwards), each with a time limit.
5. `VerdictFusionEngine.fuse(...)` produces the verdict from the three results (a failed barrier is passed as an error).
6. The record is saved in `verification_requests` and returned.

Code: `app/services/verification.py` (`verify_image`).

**Watermark:** the watermark barrier extracts the hidden text and compares it with the matched registry image's
`images.watermark_id` (the expected payload). Nothing sets `watermark_id` yet: until the team decides how it is filled,
a found watermark has `payload_matched: null` ("not checked"). The invisible watermark survives lossless files (PNG) only;
saving as JPEG or resizing destroys it, and then the result is `not_found`. Checking a large image with no watermark can take
about 20 seconds (12 megapixels).

### Decision: `/verify` is read-only for the registry

`POST /verify` looks the image up but never registers it. `POST /images` is the only way to add an image to the
registry. Reasons: verifying an image should not change what counts as "known", otherwise a tampered image
that is verified once would match itself as a known image forever. Each `/verify` call only writes a row to
`verification_requests` (with `image_id` set to the matched registry image, if any, and `NULL` if the image is
later deleted).

## For barrier owners (Persons 2, 3, 4)

A barrier is any object with `process(image_path)` or `process(image_path, reference_path=None)`, returning a
JSON-friendly dict. The API calls it as `pipeline.watermark_barrier`, `pipeline.deepfake_barrier` and
`pipeline.tampering_barrier`; `run_pipeline` is not used by the API. Rules:

- A barrier may also accept `expected_payload` (the registered watermark text); it is passed only to the watermark barrier.
- Report problems either by raising or by returning `"error": "<message>"` or `"status": "error"`; both count as a failed barrier.
- Return small results. Do not embed images (base64) in the result; they are dropped.
- Finish within `BARRIER_TIMEOUT_SECONDS`.
- Optional: add a `warm_up()` method to load models at startup (the deepfake barrier's `_get_detector()` is used if there is none).

## For the pipeline owner: direct registry lookup

```python
from app.db.session import get_session_factory
from app.registry.lookup import lookup_image

with get_session_factory()() as db:
    result = lookup_image(db, image_bytes)      # optional: threshold=...
print(result.to_dict())
# {"found": True, "image_id": 7, "match_type": "similar", "distance": 4}
```

## Layout

```
app/
  main.py              the single FastAPI app (loads the models at startup)
  config.py            settings from environment / .env
  api/                 routes.py (images), verify_routes.py (verification), validation, errors, schemas
  registry/            hashing.py, service.py (register/find), lookup.py (registry lookup)
  services/            pipeline.py (barriers), verification.py (registry + barriers + verdict + saved record),
                       ela_forensics.py + tampering_report.py (tampering), verdict_fusion.py (verdict)
  schemas/             verification_schema.py (Person 1)
  storage/             saves image files (named by hash, never by user filename)
  db/                  SQLAlchemy base, models (Image, VerificationRequest), session
  watermark_utils.py   watermark embedding/extraction (Person 2; used by the watermark barrier)
AI_Detector/           deepfake detector (ai_detector.py, best.pth, thresholds.json)
alembic/versions/      0001 images table, 0002 verification_requests table
tests/                 hashing, registry, API, lookup, verify, Week 3 tests
```

## Design notes
- **pHash storage:** pHash is an unsigned 64-bit value but PostgreSQL BIGINT is signed. `to_signed` /
  `from_signed` in `hashing.py` convert on write/read; the bit pattern is preserved so SQL and Python agree.
- **Similarity in SQL:** `bit_count((phash # :q)::bit(64))` computes Hamming distance inside the database.
  It scans all rows, which is fine at this scale.
- **Threshold:** `HAMMING_THRESHOLD` (default 10 of 64 bits) decides what counts as "similar". Tune it on real images.
- **Duplicates:** the same file bytes (same SHA-256) return the existing record and store nothing new.
- **Timeouts:** a timed-out barrier cannot be killed; the request continues without it, but its thread runs until it finishes.

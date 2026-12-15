# Ocean Metabolome API

The Ocean Metabolome Portal's backend. It holds the datasets
(GNPS2 FBMN or Everything Bagel tasks, or uploaded tables) and does all the filtering,
counting and statistics; the React portal (`ocean-metabolome-portal/frontend`) and any
other client only show the results.

Production: **https://ocean-metabolome-portal.gnps2.org** (Docker on GNPS2's servers).

- Interactive docs: `/docs`
- OpenAPI spec: `/openapi.json`

## Run

With Docker (local, http://localhost:8001):

```bash
make server-compose           # or: make server-compose-interactive (foreground)
```

Without Docker:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8001 --env-file .env
```

The portal in development, against this API:

```bash
cd ../ocean-metabolome-portal/frontend
API_URL=http://127.0.0.1:8001 npm run dev
```

## Endpoints

Reading is open to everyone. Adding, editing and deleting datasets needs a sign-in by
rithi1203 or daniel (`POST /api/auth/login`, then `Authorization: Bearer <token>`).

| Endpoint | Does |
|---|---|
| `GET /api/datasets` | every dataset: name, workflow, task ID, tables, import status |
| `GET /api/datasets/{name}` | one dataset, with each table's size |
| `GET /api/datasets/{name}/tables/{table}` | a page of a table (features, metadata, annotations) |
| `POST /api/datasets` | add a dataset from a GNPS2 task: `{"task_id", "dataset_name"}` |
| `POST /api/datasets/upload` | add a dataset from uploaded files (features, metadata, optional annotations) |
| `PATCH /api/datasets/{name}` | rename it, re-import it, hide it or hide some metadata columns |
| `DELETE /api/datasets/{name}` | delete it |
| `POST /api/samples/search` | samples of chosen datasets filtered by metadata, as map points |
| `GET /api/samples/metadata?dataset=&sample=` | one sample's metadata |
| `GET /api/samples/metabolites?dataset=&sample=` | the features detected in one sample |
| `POST /api/metabolites/search` | features in the samples a sample search keeps, by row ID, m/z, RT or annotation |
| `GET /api/stats/options?dataset=` | what the statistics forms offer: samples, metadata columns, classes |
| `POST /api/stats/{boxplot,pcoa,vankrevelen,nosc}` | run one analysis; `?with_report=true` adds figures and a summary |
| `POST /api/stats/{test}/jobs`, `GET /api/stats/jobs/{job}` | the same as a job, with progress |
| `POST /api/auth/login`, `GET /api/auth/me`, `POST /api/auth/logout` | sign-in |

How each analysis is calculated: [STATS.md](STATS.md).

## Add a dataset

From a client: `POST /api/datasets` (signed in). From the server:

```bash
make download ARGS="<task_id> <dataset_name>"
```

Each dataset is a folder `data/<name>/` with `info.json` and its tables as Parquet.
The running API sees new data at once.

## Sign-in

Only two people can sign in, rithi1203 and daniel. Their passwords go in a `.env` file
next to `docker-compose.yml` (it isn't in git, so ask one of them for it):

```
RITHI1203_PASSWORD=...
DANIEL_PASSWORD=...
```

## Code

| File | Role |
|---|---|
| `app.py` | the API routes |
| `index.html` | a simple page at `/` for looking at and managing datasets |
| `auth.py` | sign-in |
| `visibility.py` | hidden datasets and metadata columns |
| `tables.py` | reading and writing the Parquet tables |
| `importer.py` | imports a GNPS2 task or uploaded files |
| `convert.py` | rewrites older datasets in row groups |
| `stats.py`, `report.py`, `progress.py` | the four analyses, their reports and job progress |

## Deploy (ocean-metabolome-portal.gnps2.org)

On the GNPS2 server: `make server-compose-production`. It joins the `nginx-net` network of
nginx-proxy, which serves `ocean-metabolome-portal.gnps2.org` with a Let's Encrypt certificate.

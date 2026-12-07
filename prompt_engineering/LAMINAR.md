# Laminar tracing

`run.py` records each meeting as a Laminar trace. The root span stores the complete
prompt and transcript. Each Groq request attempt is a child span with its attempt
number, identifying metadata, and either the response or the error. Failed attempts
are flushed before the runner retries. The runner stops if Laminar cannot confirm a
flush.

`run.py` resumes by querying successful attempt spans in Laminar. `score.py` reads
those same spans directly through Laminar's SQL API; it does not use answer JSON
files.

Install the SDK and configure a project API key from the local Laminar UI at
`http://localhost:5667`:

```powershell
python -m pip install -r requirements.txt
$env:LMNR_PROJECT_API_KEY = "<project-api-key>"
$env:LMNR_BASE_URL = "http://localhost"
$env:LMNR_HTTP_PORT = "8000"
$env:LMNR_GRPC_PORT = "8001"
$env:GROQ_API_KEY = "<groq-api-key>"
```

The two keys can instead be stored in a project-root `.env` file. Do not commit that
file. The self-hosted Laminar SDK takes the base host separately from its HTTP and
gRPC ports.

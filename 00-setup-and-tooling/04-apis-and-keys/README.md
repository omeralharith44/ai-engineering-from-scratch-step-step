# Phase 00 · Lesson 04 | APIs & Keys

[Roadmap](../../ROADMAP.md#phase-00) · [Previous lab](../03-gpu-setup-and-cloud/README.md) · [Client](main.py) · [Local API](mock_api.py) · [Tests](tests/test_api.py) · [Troubleshooting template](outputs/prompt-api-troubleshooter.md)

## 1 · The Problem | A successful request with an unusable answer

A checkout outage arrives in the support queue. The backend expects one of two labels, `Urgent` or `Normal`. The API returns HTTP 200 with the text `Urg`. If the service treats every value other than `Urgent` as `Normal`, a critical incident quietly loses priority.

This lab sends a request over a real local HTTP connection. A deterministic server simulates the model, token counts and failure cases. The same experiment runs with a standard-library client and the Anthropic Python SDK. It needs no provider account, real credentials or model download.

## 2 · The Concept | What crosses the network

An **API** defines the operations a service offers and the format of each request and response. An **endpoint** combines a method and a path, here `POST /v1/messages`. An **SDK** is a client library that handles tasks such as building the request, parsing the response and translating status codes into exceptions.

| Part | Example | Purpose |
|---|---|---|
| Header | `Content-Type: application/json` | Tell the server how to read the body. |
| Credential header | `x-api-key` in the raw client | Present a credential separately from the ticket. |
| Body | `model`, `messages`, `max_tokens` | Choose a model, supply the input and bound the output. |
| Response | `content`, `stop_reason`, `usage` | Read the answer, check why generation stopped and inspect consumption. |

**Authentication** checks the credential. **Authorization** checks whether the authenticated caller may use the requested resource. A valid key can still lack access to a model.

## 3 · Under the Hood | From configuration to a decision

1. `load_lab_key()` checks the process environment for `LAB_API_KEY`. If absent, it reads only this lesson's `.env` using [python-dotenv](https://saurabh-kumar.com/python-dotenv/). Python does not automatically import values from that file. File parsing leaves the process environment unchanged.
2. With neither setting present, the client generates a temporary value in memory. An explicitly blank or malformed value fails before the server starts. Only synthetic values matching `lab-` followed by letters, digits, underscores or hyphens belong here.
3. The operating system assigns a free port on `127.0.0.1`. Both clients receive the port and the synthetic key. The server accepts the raw client's key header and the pinned SDK's bearer header. SDK proxies from the environment, redirects and automatic retries are disabled. The lab refuses custom provider headers.
4. The server reads a bounded request, checks the credential, validates the JSON fields, checks model access and applies a two-success allowance. The allowance resets when the server closes. It simulates a limit without a clock or a real billing policy.
5. Each client converts its response to the same `Result`. The routing function requires both `end_turn` and an allowed label. Unknown or incomplete answers go to `Manual review`.

The body of the complete request is shown below. The key never belongs in the prompt.

```json
{
  "model": "lab-ticket-router",
  "max_tokens": 64,
  "messages": [
    {
      "role": "user",
      "content": "Classify this support ticket as Urgent or Normal. Checkout is down."
    }
  ]
}
```

## 4 · Mathematics | The output budget and actual usage

A token is a unit of text used by a model. A single word may span multiple tokens. Here the server supplies invented counts so both clients can be checked against the same answer.

- Let `I` be the input token count and `O` the generated output count. The total for one request is `T = I + O`.
- With an output limit of 64, the complete reply reports `I = 12` and `O = 2`. That gives `T = 12 + 2 = 14`. The limit is a ceiling. The unused 62 tokens never appear in this example's usage.
- The second client sends another request. The first two successful requests together report `14 + 14 = 28` tokens.
- A separate request caps the output at one token. The fixture returns `Urg` and `max_tokens`, with `12 + 1 = 13` tokens. A smaller limit can change whether an answer is usable.

Actual tokenization and billing depend on the model and provider. See the [Messages API](https://platform.claude.com/docs/en/api/messages/create) for the response contract.

## 5 · Visualization | Two layers of success

```mermaid
sequenceDiagram
    participant App as Ticket service
    participant Client as HTTP client or SDK
    participant API as Local Messages API
    App->>Client: Classify synthetic ticket
    Client->>API: POST /v1/messages + key header + JSON
    alt Invalid credential
        API-->>Client: 401
        Client-->>App: Authentication failure
    else Complete reply
        API-->>Client: 200, Urgent, end_turn
        Client-->>App: Result
        App->>App: Route to urgent queue
    else Output limit reached
        API-->>Client: 200, Urg, max_tokens
        Client-->>App: Result
        App->>App: Request manual review
    end
```

## 6 · Build From Scratch | Two clients, one contract

Start with `send_http()` in [main.py](main.py). It uses `http.client.HTTPConnection` and `json` from the Python standard library. It serializes a dictionary to UTF-8 bytes, sends the request, checks the status and decodes the JSON. A `finally` block closes the connection even on failure.

Then follow `send_sdk()`. The SDK accepts keyword arguments and returns typed objects. The local server provides a small subset of the protocol and accepts a fictional model. A live provider requires its own HTTPS endpoint, authentication and API version rules.

| Operation | Raw HTTP | Python SDK |
|---|---|---|
| Send | `connection.request(...)` | `client.messages.create(...)` |
| Read a text block | `block["text"]` | `block.text` |
| Count output | `data["usage"]["output_tokens"]` | `message.usage.output_tokens` |
| Handle an invalid key | `RequestFailed` with status 401 | `anthropic.AuthenticationError` |
| Handle a limit | `RequestFailed` with status 429 | `anthropic.RateLimitError` |

The [server](mock_api.py) always returns a fixed test answer for a valid request. Changing the prompt will not train or query a model.

## 7 · Code Explanation | Separate transport from routing

```python
def route_ticket(result: Result) -> str:
    label = result.text.strip()
    if result.stop_reason == "end_turn" and label in {"Urgent", "Normal"}:
        return label
    return "Manual review"
```

- `strip()` removes surrounding whitespace. Exact membership prevents a sentence containing both labels from entering either automatic queue.
- `stop_reason` matters even when the visible label appears valid. The test suite covers an apparently complete label with a truncation signal.
- A frozen Python dataclass plays a role similar to a Java `record` here. Both clients return one application-level value, so routing does not depend on a particular HTTP library.
- Each client joins only text blocks. An empty text result falls back to review. A production service that supports tool requests would handle those blocks separately.
- For `n` bytes of response text, reading and joining the blocks takes linear time and linear space in this buffered example. Network delay and model inference time are separate costs.

## 8 · Execution | Run locally

Run from the repository root in Windows PowerShell using the environment in the [quick start](../../README.md#quick-start).

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\00-setup-and-tooling\04-apis-and-keys'
& $python -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
& $python -m pip check
```

Optional configuration uses the dummy value in [.env.example](.env.example). To try file loading, copy it only when the local file is absent. Keep real credentials out of both files.

```powershell
if (-not (Test-Path "$lab\.env")) { Copy-Item "$lab\.env.example" "$lab\.env" }
if (Test-Path '.git') { git check-ignore -v --no-index "$lab\.env" "$lab\.env.example" }
```

The project's ignore rules exclude `.env` and allow `.env.example`. The automated tests use a temporary directory for file settings.

### Observed output

```text
Local Messages API | simulated model and token counts
HTTP: Urgent | end_turn | 12 in + 2 out = 14
SDK: Urgent | end_turn | 12 in + 2 out = 14
invalid limit: HTTP 400
wrong key: HTTP 401
restricted model: HTTP 403
allowance exhausted: HTTP 429
HTTP 200: Urg | max_tokens -> Manual review
```

The four error responses are deliberate. The final request runs against a fresh server. All 14 [tests](tests/test_api.py) passed, including SDK exceptions, malformed JSON, configuration precedence, output redaction and routing. The dependency check passed.

## 9 · Production Approach | Decide when to retry

Use the provider's [error documentation](https://platform.claude.com/docs/en/api/errors) and inspect both status and error type.

| Signal | First action |
|---|---|
| 400 | Correct the schema or invalid parameter before resending. |
| 401 | Check credential availability and validity without exposing its value. |
| 403 | Verify project scope and model permissions. |
| 429 | Distinguish a temporary limit from an exhausted allowance. Respect any retry delay and cap retries for temporary limits. |
| 500, 502, 503 or timeout | Check service health and whether repeating the operation could duplicate work or charges. Use bounded backoff with jitter for safe retries. |
| 200 with incomplete output | Validate the result and use a fallback. Revisit the output budget. |

Use HTTPS outside this loopback experiment. Keep credentials on the backend, scope permissions narrowly, rotate exposed credentials and use a managed secret store in deployment. Environment variables may reach child processes or diagnostic logs. Follow the [OWASP secrets management guidance](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html).

Use the [SDK documentation](https://github.com/anthropics/anthropic-sdk-python) to configure deadlines and retries. Streaming can surface the first text sooner. Wait for the final event and validate the complete result before taking action. This lab uses buffered responses only.

## 10 · Real World Applications | Support ticket routing

A Spring Boot service can keep ticket ownership and queue updates in Java. A Python adapter can send a minimal, redacted ticket description to an approved model and return a validated label. Log request identifiers, latency, status, stop reason and usage. Keep credentials and raw tickets out of logs. Measure classification quality separately on labeled tickets.

[Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/apis-and-keys) · [Reference implementation](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/04-apis-and-keys) · **Next** · [05 · Jupyter Notebooks](../05-jupyter-notebooks/README.md)

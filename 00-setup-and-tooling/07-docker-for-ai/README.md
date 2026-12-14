# Phase 00 · Lesson 07 | Docker for AI

[Dockerfile](Dockerfile) · [Compose services](compose.yaml) · [Application](main.py) · [Stack verification](verify_stack.ps1) · [Tests](tests/test_main.py) · [Roadmap](../../ROADMAP.md#phase-00)

## 1 · The Problem | A working script still needs a deployment plan

The [environment lab](../06-python-environments/README.md) resolved a package conflict. The ticket service now needs a compatible Python runtime, a CSV file, a network address and storage for a companion database. A Python virtual environment covers only part of that setup.

This lab runs the same filter on Windows and inside Linux containers. The API reads **synthetic scores** and selects tickets at or above a threshold. A second container runs Qdrant. An empty test collection demonstrates database connectivity and persistence. No model inference, embedding generation or vector search is involved.

## 2 · The Concept | What gets built and what runs

| Component | Role in this lab |
|---|---|
| Dockerfile | The instructions for assembling two versions of the application. |
| Image | The packaged filesystem layers and runtime defaults. |
| Container | An instance of the image with its own process and network context. |
| Bind mount | Makes the host's [data](data/tickets.csv) available at `/app/data` in read-only mode. |
| Named volume | Keeps the Qdrant storage directory outside the container's writable layer. |
| Compose | Describes services, ports, mounts and the shared network in one file. |

A Spring Boot JAR packages the application and usually its library dependencies. A container image can also carry the runtime and operating system libraries. Linux containers on Docker Desktop for Windows share the kernel of Docker's Linux environment. The physical GPU and its host driver remain external to the image.

## 3 · Under the Hood | Follow a request

1. The Docker client asks the local engine to build from the lesson directory. The [.dockerignore](.dockerignore) allowlist keeps unrelated files, credentials and datasets out of the build context.
2. Compose starts `api` and `qdrant` on a project network. The server listens on `0.0.0.0:8000` inside its container. Docker publishes it on the host's loopback interface at `127.0.0.1:18087` by default.
3. A request to `GET /tickets?threshold=0.70` reads the mounted CSV, compares the scores with the threshold and returns the matching IDs as JSON.
4. A separate [database check](check_db.py) runs inside `api` and reaches `qdrant:6333` by service name. Inside `api`, `localhost` refers to that container. The database has no host port.
5. The stack test replaces the database container while retaining the volume, then looks up the existing collection without creating it again.

Stopping and starting the same container normally preserves its writable layer. Removing the container discards that layer. A named volume can remain attached to a replacement container.

## 4 · Mathematics | Why model weights belong outside frequent builds

Let $P$ be a parameter count and $b$ the number of bytes stored per parameter. Raw weight storage is $P \times b$. With 16-bit floating-point weights, $b = 16 / 8 = 2$ bytes.

A hypothetical model with 7 billion parameters needs $7{,}000{,}000{,}000 \times 2 = 14{,}000{,}000{,}000$ bytes, or 14 GB (about 13.04 GiB), for the weights alone. Activations, caches and training state can consume more. A versioned model directory mounted read-only lets the application change independently of those large files.

For the actual five tickets, the cutoff of 0.70 produces the mask `[0, 0, 0, 1, 1]`. The total is two. Raising the cutoff to 0.90 leaves only T5.

## 5 · Visualization | Separate data, service and storage

```mermaid
flowchart LR
    H["Windows client"] -->|"127.0.0.1:18087"| A
    D["Host CSV"] -->|"read-only bind mount"| A
    subgraph C["Compose network"]
        A["api · port 8000"]
        A -->|"check_db.py only"| Q["qdrant · port 6333"]
    end
    Q -->|"/qdrant/storage"| V[("qdrant_data volume")]
```

## 6 · Build From Scratch | Keep business logic independent

The default path in [main.py](main.py) uses Python's standard library.

```python
urgent = [ticket for ticket, score in tickets.items() if score >= threshold]
```

The optional tensor path turns the same scores into a PyTorch tensor, compares them on the requested device and maps the Boolean mask back to the original ticket IDs. Both paths preserve order. The filter scans $n$ tickets once. The Python result holds $k$ matching IDs. The tensor path also allocates a score array and a mask of length $n$.

## 7 · Code Explanation | Read the Dockerfile in stages

- `FROM` starts from a digest-pinned Python 3.12 slim image. The `standard` stage needs no third-party Python packages.
- `RUNTIME=tensor` adds a stage that installs PyTorch 2.6.0 and NumPy 2.5.5. The default build skips it. Installing dependencies before copying the source helps Docker reuse the expensive layer across source edits.
- `WORKDIR /app` sets the working directory. `COPY` adds only the application and database check. The CSV arrives at runtime.
- `USER 10001:10001` runs the service without root privileges. Compose also makes the API filesystem read-only.
- `EXPOSE 8000` documents the listening port. The Compose `ports` entry publishes it. `CMD` starts the HTTP service by default. A CLI command passed to `docker run` replaces that default.

The health endpoint checks CSV readability. Database readiness is checked separately because ticket filtering does not depend on Qdrant. The database check retries transient connection failures for a bounded number of attempts.

## 8 · Execution | Reproduce the lab

Use PowerShell 7 from the repository root with Docker Desktop running Linux containers and the [project interpreter](../../README.md#quick-start). Initial builds require access to the image and package registries.

### Local baseline

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\00-setup-and-tooling\07-docker-for-ai'
$file = "$lab\compose.yaml"
$data = (Resolve-Path -LiteralPath "$lab\data").Path
& $python -B "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
```

### Start the services and check the API

```powershell
docker compose -f $file config --quiet
docker compose -f $file up -d --build --wait --wait-timeout 90
docker compose -f $file ps
$address = docker compose -f $file port api 8000
Invoke-RestMethod -Uri "http://$address/tickets?threshold=0.70" -NoProxy
docker compose -f $file exec -T api python main.py
```

If the host port is occupied, set `$env:LAB07_PORT` to a free local port before starting Compose. The verification script discovers the actual published port.

The local CLI, container CLI and HTTP endpoint agreed on this response.

```json
{"threshold": 0.7, "total": 5, "urgent": ["T4", "T5"]}
```

| Request | Status | Result |
|---|---:|---|
| `/health` | 200 | CSV available |
| `/tickets?threshold=0.50` | 200 | T2, T3, T4, T5 |
| `/tickets?threshold=0.70` | 200 | T4, T5 |
| `/tickets?threshold=0.90` | 200 | T5 |
| `/tickets?threshold=1.5` | 400 | Threshold outside the valid range |
| `/unknown` | 404 | Unknown route |

### Verify persistence

[verify_stack.ps1](verify_stack.ps1) checks three HTTP responses, creates the empty `lab07_tickets` collection if needed and recreates only the lab's Qdrant container. It requires a changed container ID and a successful read-only lookup afterward. Run this against the disposable lab stack.

```powershell
& "$lab\verify_stack.ps1"
```

```text
Threshold 0.50 | T2,T3,T4,T5
Threshold 0.70 | T4,T5
Threshold 0.90 | T5
qdrant:6333 | lab07_tickets present
qdrant:6333 | lab07_tickets present
PASS | Qdrant was replaced and the collection survived.
```

### Compare the optional CPU image

```powershell
docker build --build-arg RUNTIME=tensor -t lab07-tickets-torch:cpu $lab
docker run --rm --read-only --network none --mount "type=bind,source=$data,target=/app/data,readonly" lab07-tickets-torch:cpu python main.py --device cpu --threshold 0.70
docker image ls lab07-tickets-api
docker image ls lab07-tickets-torch
```

| Local image | Reported size | Output at 0.70 |
|---|---:|---|
| `lab07-tickets-api:local` | 177 MB | T4, T5 |
| `lab07-tickets-torch:cpu` | 1.37 GB | T4, T5 |

These are the displayed image sizes from `docker image ls`. Shared layers and compression affect actual disk and transfer costs. Both images contain the same application. The larger one also supports tensor operations.

### Run the same tests in Linux and stop the lab

```powershell
$tests = (Resolve-Path -LiteralPath "$lab\tests").Path
docker run --rm --read-only --network none --tmpfs /tmp:rw,nosuid,size=16m --mount "type=bind,source=$data,target=/app/data,readonly" --mount "type=bind,source=$tests,target=/app/tests,readonly" lab07-tickets-api:local python -B -m unittest discover -s tests -v
docker compose -f $file down
```

All 13 tests passed on Windows with Python 3.14.7 and on Linux with Python 3.12.16. The suite covers CSV validation, threshold boundaries, HTTP responses and database-check behavior. The separate Compose run exercised the real database. Normal `down` retains the named volume.

## 9 · Production Approach | Choose the runtime deliberately

Development images may need Jupyter and compilers. Training images need the chosen framework and compatible accelerator libraries. Serving images should include only what is needed to answer requests. This example is a local HTTP lab. A production service also needs a suitable HTTP server, access controls, observability, resource limits and a versioned model artifact.

**Optional NVIDIA path.** On a compatible NVIDIA host, Docker needs access to the host driver. Native Linux deployments typically use the NVIDIA Container Toolkit. Docker Desktop on Windows supports NVIDIA GPU passthrough with the WSL 2 backend. The local machine has Intel Iris Xe graphics. The CUDA build configuration passed a static Docker check. The CUDA image was not built or run.

```powershell
docker build --build-arg RUNTIME=tensor --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 -t lab07-tickets-torch:cuda $lab
docker run --rm --gpus all --network none --mount "type=bind,source=$data,target=/app/data,readonly" lab07-tickets-torch:cuda python main.py --device cuda
```

The base image and Qdrant are pinned by digest. The optional tensor image pins its direct dependencies. A deployment build should also lock transitive dependencies for the target platform and verify model and runtime compatibility.

## 10 · Real World Applications | A Java backend and a Python service

A Spring Boot service on the host can call the published endpoint. A service on the same Compose network can use `http://api:8000`. The Python service owns the selection rule. Qdrant has its own lifecycle and storage. Later retrieval work can use the database without embedding its state in the application image.

[Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/docker-for-ai) · [Reference files](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/07-docker-for-ai) · [Compose networking](https://docs.docker.com/compose/how-tos/networking/) · [Volume lifecycle](https://docs.docker.com/engine/storage/volumes/) · [GPU support](https://docs.docker.com/desktop/features/gpu/) · [PyTorch builds](https://pytorch.org/get-started/previous-versions/) · [Qdrant collections](https://api.qdrant.tech/api-reference/collections/create-collection)

[Previous · Python Environments](../06-python-environments/README.md) · [Next · Editor Setup](../08-editor-setup/README.md)

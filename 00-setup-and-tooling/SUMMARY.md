# Phase 00 - Setup & Tooling

[PDF edition](SUMMARY.pdf) | [Course map](../ROADMAP.md#phase-00) | [Phase exam](exam/README.md)

How to run an AI experiment, trust its measurements and reproduce a decision in a service. Each section connects one concept to a recorded lab result. The examples use synthetic data. Timings describe individual runs.

<a id="contents"></a>

## Contents

| Lesson | Review | Implementation |
|---|---|---|
| 01 | [Dev Environment](#lesson-01) | [Lab 01](01-dev-environment/README.md) |
| 02 | [Git & Collaboration](#lesson-02) | [Lab 02](02-git-and-collaboration/README.md) |
| 03 | [GPU Setup & Cloud](#lesson-03) | [Lab 03](03-gpu-setup-and-cloud/README.md) |
| 04 | [APIs & Keys](#lesson-04) | [Lab 04](04-apis-and-keys/README.md) |
| 05 | [Jupyter Notebooks](#lesson-05) | [Lab 05](05-jupyter-notebooks/README.md) |
| 06 | [Python Environments](#lesson-06) | [Lab 06](06-python-environments/README.md) |
| 07 | [Docker for AI](#lesson-07) | [Lab 07](07-docker-for-ai/README.md) |
| 08 | [Editor Setup](#lesson-08) | [Lab 08](08-editor-setup/README.md) |
| 09 | [Data Management](#lesson-09) | [Lab 09](09-data-management/README.md) |
| 10 | [Terminal & Shell](#lesson-10) | [Lab 10](10-terminal-and-shell/README.md) |
| 11 | [Linux for AI](#lesson-11) | [Lab 11](11-linux-for-ai/README.md) |
| 12 | [Debugging & Profiling](#lesson-12) | [Lab 12](12-debugging-and-profiling/README.md) |
| 13 | [Python for AI Engineering](#lesson-13) | [Lab 13](13-python-for-ai-engineering/README.md) |

[From experiment to service](#service)

<a id="lesson-01"></a>

## 01 - Dev Environment

A Python version identifies a release. The interpreter that starts the process determines which packages the program can actually import.

**From command to calculation**

| Shell | Interpreter | Library |
|---|---|---|
| Chooses a program | Resolves imports | Runs the operation |

### The runtime

PowerShell starts an executable in a working directory. A short command can resolve to a different executable in another terminal. A project-specific interpreter makes that choice explicit.

### Package scope

A virtual environment gives a project its own installed packages. Run the package manager through the intended interpreter so installation and execution use the same environment. A Java comparison is choosing both the JDK and the classpath.

### A known result

Start with a calculation simple enough to check by hand. The dot product of (1, 2, 3) with itself is 1 + 4 + 9 = 14. Matching that result checks more than whether an import succeeds.

> **In the lab**
>
> The base interpreter could not import the required package. The project interpreter returned 14 in Python and NumPy, and 14.0 in PyTorch. The decimal reflects a different numeric type.

[Open lab 01](01-dev-environment/README.md) | [Contents](#contents)

<a id="lesson-02"></a>

## 02 - Git & Collaboration

A change to one threshold can reroute many tickets. Git lets a team identify the exact policy that produced a result.

**Three versions of one file**

| Current commit | Staged snapshot | Working file |
|---|---|---|
| 0.50 | 0.70 | 0.90 |

### Snapshots

The working tree holds files on disk. Staging captures the selected content at that moment. A later edit can change the working tree while the index still holds an earlier version. A normal commit records the index.

### Shared history

A branch names a line of work. A commit records a snapshot and links to its parent history. A remote is a separate repository. Fetch updates local knowledge of remote branches, while a merge combines histories.

### Experiment identity

Pair the commit with a data fingerprint, dependency versions and decision settings. Track small configurations and tests. Keep credentials, temporary runs and large generated weights out of ordinary source history.

> **In the lab**
>
> The reviewer received the 0.70 policy. The 0.90 experiment stayed on a separate branch. Running the working file alone would have described a different experiment from the one under review.

[Open lab 02](02-git-and-collaboration/README.md) | [Contents](#contents)

<a id="lesson-03"></a>

## 03 - GPU Setup & Cloud

A GPU can finish a calculation quickly and still make a request slower. Include the time spent moving inputs to the device and returning results.

**Matrix product at size 1,024**

| CPU computation | GPU kernel | GPU with transfers |
|---|---|---|
| 11.921 ms | 20.685 ms | 25.435 ms |

### Parallel work

A matrix product computes one output cell from a row and a column. Many cells can be computed independently. A GPU can schedule many similar calculations together, while a CPU also handles varied control flow efficiently.

### Hardware access

A backend connects a framework to a device and its driver. CUDA targets NVIDIA GPUs. The lab ran PyTorch on the CPU and used OpenCL on Intel graphics. A CUDA check alone would have missed that second option.

### Memory and cost

Estimate array storage by multiplying the number of values by bytes per value. Training may also require gradients, optimizer state and temporary activations. For cloud planning, include startup, storage, transfers and idle time.

> **In the lab**
>
> The CPU won this local comparison. The GPU total already includes the kernel time. The difference of 4.750 ms includes transfer and related overhead. Check equivalent outputs before comparing timings.

[Open lab 03](03-gpu-setup-and-cloud/README.md) | [Contents](#contents)

<a id="lesson-04"></a>

## 04 - APIs & Keys

A request can succeed at the HTTP layer and still return an incomplete model answer. Routing depends on both outcomes.

**Two checks before a decision**

| Transport | Completion | Application |
|---|---|---|
| HTTP status | Stop reason | Validate and route |

### The contract

An API sets the rules for requests and responses. The endpoint specifies a method and path. Headers carry credentials and content type. The body holds inputs and limits. An SDK is a client library that handles this exchange.

### Credentials and limits

Keep keys in runtime configuration and out of source files, notebooks and logs. An output budget caps generated tokens. A token is a unit of text processed by the model, and a word can span several tokens.

### Failure handling

Distinguish malformed input, rejected credentials and temporary capacity limits. Fix invalid requests before resending them. For a temporary limit, respect the service guidance and bound retries. Validate the response structure before using it.

> **In the lab**
>
> The local simulator returned HTTP 200 with only “Urg” when the budget was one token. Its stop reason showed truncation. The client sent the result for review. The experiment made no live provider calls.

[Open lab 04](04-apis-and-keys/README.md) | [Contents](#contents)

<a id="lesson-05"></a>

## 05 - Jupyter Notebooks

A notebook has a visible document and a running Python process. Each can tell a different story about how a result was produced.

**Tickets selected from five scores**

| Threshold 0.50 | Threshold 0.70 | Threshold 0.90 |
|---|---|---|
| 4 tickets | 2 tickets | 1 ticket |

### Three layers

The notebook file stores cells, metadata and any saved outputs. JupyterLab provides the editing interface. The kernel holds the active variables, imports and functions until its state changes or the process ends.

### Execution order

A cell uses the values available when it runs. Changing the threshold later does not refresh an earlier filtered list. Even a correct plot can therefore describe an older policy than the text beside it.

### A clean replay

Restart the kernel and run cells in order. Verify the interpreter and the input data. Put calculations in functions with explicit arguments so a script, a notebook and a test can all exercise the same logic.

> **In the lab**
>
> A cell counted two tickets at 0.70. After the threshold changed to 0.90, the display still showed two until the count was recomputed. The correct result was one. The five scores themselves never changed.

[Open lab 05](05-jupyter-notebooks/README.md) | [Contents](#contents)

<a id="lesson-06"></a>

## 06 - Python Environments

Reproducing an experiment requires both a compatible package set and a check that the resulting behavior is still correct.

**From requirements to evidence**

| Declaration | Lockfile | Behavior test |
|---|---|---|
| Allowed versions | Resolved versions | Expected output |

### Requirements

A project declaration describes supported Python and library versions. A resolver searches for a compatible set, including indirect dependencies. Two distinct exact versions of one package cannot both satisfy a single environment.

### Isolation

Separate environments allow old and new versions to run independently. A lockfile records a resolution for its target environment. Artifact hashes help verify downloaded files. A fresh process also prevents a previous import from hiding a change.

### Migration

Compare the same input and expected output on both versions. A deprecation warning identifies an operation scheduled for change. A successful installation alone cannot establish that old application code still works.

> **In the lab**
>
> In the comparison, NumPy 2.3.5 warned about the old in1d operation. Version 2.5.5 no longer provided it. The replacement, isin, selected the same two tickets in both environments.

[Open lab 06](06-python-environments/README.md) | [Contents](#contents)

<a id="lesson-07"></a>

## 07 - Docker for AI

A deployable service needs a predictable runtime, a network boundary and a deliberate choice about which data survives replacement.

**Service storage in the lab**

| Input data | Python service | Database |
|---|---|---|
| Read-only mount | Replaceable container | Persistent volume |

### Build and run

A Dockerfile describes build steps. An image contains filesystem layers and runtime defaults. A container is a running or stopped instance of that image. Small, stable dependency layers help later builds reuse work.

### Service boundaries

Compose describes related services and their networks. Containers can reach services by their network names. A published port makes a service reachable from the host. Inside a container, localhost refers to that container.

### Storage lifetime

A bind mount exposes a host path. Mount an input dataset read-only when the process only needs to read it. A named volume keeps state separate from a particular container. Persistent storage still needs a backup plan.

> **In the lab**
>
> The ticket API ran as a non-root user. A replacement Qdrant container found the existing lab collection through its named volume. Only the API port was published locally. This was a CPU deployment.

[Open lab 07](07-docker-for-ai/README.md) | [Contents](#contents)

<a id="lesson-08"></a>

## 08 - Editor Setup

A formatter can make a comparison easy to read. Only a check against the intended rule can tell you whether a score at the threshold belongs in the queue.

**A decision at the boundary**

| Input score | Policy | Decision |
|---|---|---|
| 0.70 | At least 0.70 | Include |

### Execution context

Workspace settings guide interpreter selection, analysis and launch behavior. Check the actual executable and working directory used by each run. A notebook kernel can differ from the environment used by the debugger.

### Static tools

Black formats source layout. Ruff reports issues such as unused imports. Pylance can flag a suspicious argument type before execution. These tools help with different concerns and have no knowledge of the intended business threshold.

### Runtime evidence

A conditional breakpoint pauses on a specific record so you can inspect the incoming value, threshold and comparison result. Turn a confirmed boundary case into a regression test that can run without the editor.

> **In the lab**
>
> Ticket T4 scored exactly 0.70. An inclusive policy selected T4 and T5 at 0.70, then only T5 at 0.71. The boundary test caught a strict comparison that silently excluded T4.

[Open lab 08](08-editor-setup/README.md) | [Contents](#contents)

<a id="lesson-09"></a>

## 09 - Data Management

A model can look accurate because its evaluation data contains information it would never have at prediction time. Split design matters as much as split size.

**Stratified ticket split**

| Training | Validation | Test |
|---|---|---|
| 16 rows / 7 urgent | 2 rows / 1 urgent | 2 rows / 1 urgent |

### Roles and leakage

A feature is an input available at decision time. A label is the target. Fit model parameters and preprocessing statistics on training rows. Use validation for choices and reserve the test set for an independent evaluation.

### Membership

Stratification aims to preserve class proportions. Related records may also need grouped or chronological splits. A seed controls a random procedure. A manifest records actual ID assignments, while a fingerprint identifies the input bytes.

### Storage choices

CSV is easy to inspect. JSON Lines stores a record per line. Parquet groups values by column for efficient analysis. Arrow supports columnar processing and interchange. A cache saves repeated work, while versioned data identifies the experiment.

> **In the lab**
>
> A plain split left validation with zero urgent tickets. Stratification kept the same split sizes and placed one urgent ticket in each held-out set. The saved manifest confirmed complete coverage and no ID overlap.

[Open lab 09](09-data-management/README.md) | [Contents](#contents)

<a id="lesson-10"></a>

## 10 - Terminal & Shell

An automation pipeline can leave a convincing log behind after the process that produced it has failed. Both the exit status and the output matter.

**An interrupted training simulation**

| Producer | Log writer | Last stage |
|---|---|---|
| Exit 3 | Exit 0 | Exit 0 |

### Programs and streams

A terminal provides the interface. A shell parses commands and connects processes. Standard output carries results, standard error carries diagnostics and the exit code reports completion. Mixing diagnostics into structured output can break downstream readers.

### Pipelines

A later stage can finish normally after receiving only partial input. Inspect the producer status and validate the record count or completion marker. In Bash, pipefail lets a failing stage affect the overall pipeline status.

### Long-running work

A process ID identifies a running job. Waiting for the child retrieves its status. A tmux session can keep a remote workspace alive between terminal connections. SSH provides a remote session, while transfer tools move files.

> **In the lab**
>
> The interrupted simulation wrote only three rows. The last stage exited successfully, even though the producer failed. Checking the pipeline status and the expected ending exposed the incomplete run.

[Open lab 10](10-terminal-and-shell/README.md) | [Contents](#contents)

<a id="lesson-11"></a>

## 11 - Linux for AI

A worker may see a filename and still fail to open it. Linux evaluates the identity of the process and the permissions along the whole path.

**Checks along a file path**

| Worker | Directories | File |
|---|---|---|
| User and groups | Search each level | Read requested data |

### Paths and identity

Absolute paths start at the filesystem root. Relative paths start at the working directory. Check case, owner, group membership and the effective account inside the container. A host path may have a different mount location in the worker.

### Permissions

Read, write and execute carry weights 4, 2 and 1 in each owner, group and other digit. On a directory, read allows listing names and execute allows searching known entries. On a regular file, read controls access to contents.

### Operations

A creation mask limits permissions on new files. Apply the smallest access change required by the job. Check disk space, processes and service readiness before blaming application code. A process can exist before its network listener is ready.

> **In the lab**
>
> A non-root worker read a group-readable input and generated a report for 20 tickets. After the local server signaled readiness, the downloaded bytes matched the saved report. The temporary service then shut down.

[Open lab 11](11-linux-for-ai/README.md) | [Contents](#contents)

<a id="lesson-12"></a>

## 12 - Debugging & Profiling

A valid number can hide an invalid comparison. Inspect intermediate shapes and example IDs before reducing a batch to one metric.

**One score per ticket**

| Scores and labels | Broadcast result | Aligned result |
|---|---|---|
| [2, 1] and [2] | [2, 2] / four pairs | [2] / two pairs |

### Tensor contracts

A tensor holds values along one or more axes, or a single scalar. Its shape gives axis sizes, dtype gives the element type and device gives the location. Broadcasting expands compatible axes. Verify IDs and keep the batch axis when removing extra dimensions.

### Loss and monitoring

Mean squared error averages squared differences between paired values. Check for invalid numbers and missing gradients, which guide parameter updates. TensorBoard plots training and validation loss so you can see when the curves diverge.

### Measurement

Debuggers expose program state. Profilers attribute cost to calls or lines. Compare methods on equal inputs, warm up and time repeated runs. Python allocation tracing excludes some native memory and cannot establish GPU memory usage.

> **In the lab**
>
> Two ticket predictions produced an all-pairs mean of 0.34 instead of the paired 0.04. In a separate 20-step CPU run, validation error reached its minimum at step 9. Two validation examples were too few to establish generalization.

[Open lab 12](12-debugging-and-profiling/README.md) | [Contents](#contents)

<a id="lesson-13"></a>

## 13 - Python for AI Engineering

Window R18 had six retries and 100 ms of latency. Expressing the same delay as 0.1 seconds changed its class until both features were put on a common scale.

**R18 and the nearest class**

| Raw milliseconds | Raw seconds | Standardized |
|---|---|---|
| Routine | Review | Review in both units |

### Objects and iteration

Assignment can share a mutable list. Create independent rows and fresh defaults. A frozen dataclass gives fields names and prevents reassignment. A generator yields one batch at a time. Each new pass needs a fresh iterator over a replayable source.

### Scaling

For each feature, subtract its training mean and divide by its training standard deviation. This measures distance from the mean in units of typical spread. A closure is a function that remembers these fitted values for later inputs.

### Classification

A centroid is the mean vector for a class. Subtract that center from a new point and take the dot product of the difference with itself. The closest center has the smallest squared distance. NumPy can apply these calculations to arrays in compiled code.

> **In the lab**
>
> One epoch is a pass over the training data. The 16 rows arrived in batches of 6, 6 and 4. Reusing the iterator yielded zero rows next time. After scaling, R18 was closer to Review (2.25) than Routine (3.45) by squared distance in either time unit.

[Open lab 13](13-python-for-ai-engineering/README.md) | [Contents](#contents)

<a id="service"></a>

## From experiment to service

A Java backend routes support tickets using scores from a Python service. Follow one decision through the system and keep enough evidence to reproduce it.

### 1. Freeze the decision rule

A support team wants to review tickets with scores of at least 0.70. Save the policy with the source revision, a dependency lock and a small set of known examples. Include a ticket on the boundary.

[Lesson 01](#lesson-01) | [Lesson 02](#lesson-02) | [Lesson 06](#lesson-06) | [Lesson 08](#lesson-08)

### 2. Identify the input

Record the dataset fingerprint and the membership of each split. Replay the notebook from a fresh kernel. Fit any preprocessing on training data and keep its feature order, units and parameters with the model.

[Lesson 05](#lesson-05) | [Lesson 09](#lesson-09) | [Lesson 13](#lesson-13)

### 3. Check one prediction

The Java caller sends an ID and the agreed fields. The Python service checks units, shape and numeric validity. When it calls a model API, it checks the response status, completion and schema before returning a decision.

[Lesson 04](#lesson-04) | [Lesson 12](#lesson-12) | [Lesson 13](#lesson-13)

### 4. Reproduce the runtime

Package the service with its required libraries. Give the worker read access to inputs and a separate durable location for results. Check that its process starts, becomes ready and reports failures to the caller.

[Lesson 07](#lesson-07) | [Lesson 10](#lesson-10) | [Lesson 11](#lesson-11)

### 5. Measure the whole request

Compare a known answer first. Then measure preprocessing, transfer, inference and response time separately. A faster kernel is useful only if the complete service meets its latency, throughput and cost targets.

[Lesson 03](#lesson-03) | [Lesson 12](#lesson-12)

**Evidence for a reproducible decision**

Source revision, runtime versions, input fingerprint, split IDs, preprocessing parameters, threshold, completion status and measured result.

[Contents](#contents) | [Lab results](../PROGRESS.md) | [Phase exam](exam/README.md)

# Dataset selection brief

Use this prompt with a description of a task and its constraints. Keep private examples and credentials out of the request.

> I need a dataset for **[task]**. One example represents **[unit]**. At prediction time the available inputs are **[fields]**. The target is **[definition]**. My language, domain, storage and usage constraints are **[constraints]**.
>
> Recommend at most two candidates. Verify each against its publisher's dataset card and link to it. Report the exact dataset ID, configuration, revision, available splits, field types, label meanings, class counts, download size and permitted uses. Mark unavailable information as unknown. Flag any mismatch between the published labels and the intended decision.
>
> Explain which fields would leak the target, which records should stay together and whether time order matters. Prefer an established evaluation split when one exists. Describe how to detect duplicates and missing classes before training. Include a small read-only preview plan, a local cache policy and the metadata needed to replay a run.
>
> If neither candidate fits, outline the smallest labeled dataset that could be collected with permission. Keep sensitive fields out of examples.

## Worked example

A ticket router needs to predict urgency from the initial request. For the [synthetic CSV](../data/tickets.csv), the input is `summary`, the target is `urgent` and the membership key is `ticket_id`. The 20 rows contain nine urgent requests. The [manifest](split-manifest.json) records each assigned ID and the normalized content hash.

The [movie review dataset](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) is useful for testing the file loader. Its sentiment labels do not measure support urgency. Real routing data would need an agreed definition of urgency, examples sampled from the intended workload and a policy for grouping related requests.

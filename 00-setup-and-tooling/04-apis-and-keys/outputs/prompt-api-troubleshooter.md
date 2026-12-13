# API troubleshooting prompt

Use only synthetic or redacted details. Omit credentials, key fragments, headers, environment dumps, private URLs, customer text and raw exceptions.

```text
Help diagnose a failed text classification request.

Client library and version = ...
Transport = loopback HTTP or provider HTTPS
Method and public path = ...
Status or exception class = ...
Sanitized error type = ...
Stop reason and output limit, if available = ...
Credential configured = yes, no or unknown
Retry attempts and timeout = ...
Expected result = ...
Observed behavior with synthetic input = ...

Identify the most likely failure layer and explain the evidence.
Separate credential validity from model permissions.
Give one low-risk check that can confirm or reject the diagnosis.
Explain whether another request is appropriate and when to stop retrying.
For a successful response, verify completeness and the allowed output labels.
Do not ask for a key, a .env file, a full request or private input.
```

[Return to the API lab](../README.md)

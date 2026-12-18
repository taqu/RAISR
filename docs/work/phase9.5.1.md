# Phase 9.5 — Dataset Acquisition Reliability Fix

## 1. Observed Problem

Executing:

```powershell
uv run python -m tools.dataset build --config configs/dataset/standard.yaml --root D:\Projects\Cpp\RAISR\datasets\RAISR
```

produces errors such as:

```text
ERROR: Failed openimages::0699ab9cc2072eb5:
Server error '502 Bad Gateway' for url
'https://farm6.staticflickr.com/7683/17326724800_d92335c70c_o.jpg'
```

The Open Images adapter appears to download image payloads directly from the original Flickr URLs.

This approach is unreliable for large-scale reproducible dataset construction.

## 2. Correct the Open Images Download Source

Inspect:

```text
tools/dataset/sources/openimages.py
```

Use the official Open Images downloader as the reference implementation:

https://github.com/openimages/dataset/blob/master/downloader.py

The official downloader uses the public AWS S3 bucket:

```text
s3://open-images-dataset/{split}/{image_id}.jpg
```

The equivalent HTTPS endpoint is:

```text
https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg
```

Requirements:

- Prefer the Open Images S3 distribution endpoint.
- Use the original upstream split and Image ID.
- Do not use the locally assigned training, validation, or test split to construct the upstream URL.
- Do not require AWS credentials for public image downloads.
- Verify which upstream image populations are actually available through the S3 distribution.
- Preserve the original Flickr URL as provenance metadata.
- Record the actual download URL separately.
- Preserve source license and attribution metadata.

Do not assume that every Open Images metadata record has a corresponding S3 object.

Use the original image URL as an optional fallback only when explicitly enabled and permitted.

Do not introduce unnecessary dependencies if the existing HTTP client can perform the required downloads.

## 3. Implement Robust Retry and Failure Handling

Handle temporary download failures, including:

- HTTP 429.
- HTTP 500.
- HTTP 502.
- HTTP 503.
- HTTP 504.
- Connection timeouts.
- Read timeouts.
- Interrupted transfers.

Use bounded exponential backoff with jitter.

Respect Retry-After when supplied.

Do not retry permanent failures indefinitely.

After retry exhaustion:

- Record the failed sample.
- Preserve the failure reason.
- Remove incomplete temporary files.
- Release the associated storage reservation.
- Continue with the next eligible candidate.

An individual image download failure must not terminate the complete dataset construction process.

## 4. Implement Deterministic Candidate Replacement

Audit the current sampling implementation.

The current report states that candidates are ranked by SHA-256 and then sliced to the requested quota.

This may prevent replacement of unavailable or rejected images.

Maintain a deterministic ordered candidate population or a sufficiently extensible candidate iterator.

Continue acquiring samples until one of the following conditions is reached:

1. The requested number of validated samples has been committed.
2. The storage budget is exhausted.
3. The eligible candidate population is exhausted.
4. A genuine source-wide external blocker is detected.
5. An explicit acquisition attempt limit is reached.

The quota must count successfully validated and committed samples, not attempted downloads.

Replacement candidates must preserve:

- Source quota.
- Official split restrictions.
- Group isolation.
- License policy.
- Image eligibility requirements.
- Deterministic candidate ordering.

Concurrent download completion order must not arbitrarily determine the final selected population.

## 5. Improve Source-Wide Failure Detection

Distinguish individual missing images from systematic endpoint failures.

If repeated failures indicate that an entire source endpoint is unavailable:

- Stop unnecessary requests to the affected endpoint.
- Record the observed failure pattern.
- Apply bounded backoff.
- Continue independent work on other enabled sources where possible.
- Report a source-specific failure status.

Do not repeatedly retry thousands of candidates against an unavailable service.

Do not silently redistribute the failed source's quota to another source.

## 6. Preserve Resume Compatibility

Existing successfully downloaded and validated images must remain usable.

Do not require the user to delete the current dataset directory.

Audit the SQLite construction state and ensure that:

- VALIDATED samples are not downloaded again.
- FAILED samples can be retried through an explicit documented policy.
- Stale DOWNLOADING states are recovered.
- Incomplete temporary files are cleaned safely.
- Storage accounting remains correct.
- Previously committed sample hashes remain unchanged.

Do not silently change a frozen dataset manifest.

If the current dataset is not frozen, allow the corrected acquisition pipeline to resume construction.

## 7. Validate All Source Adapters Against Real Upstream Services

The previous Phase 9.5 report marked live dataset construction as pending.

Execute real upstream smoke tests for:

- GameIR.
- Open Images.
- PD12M.

For each source:

- Resolve the actual upstream revision.
- Select real sample identifiers.
- Download real image payloads.
- Validate downloaded images.
- Verify license and provenance metadata.
- Verify storage accounting.
- Verify interruption and resume behavior.
- Verify candidate replacement.

Do not classify authentication as required unless the actual upstream request demonstrates that requirement.

Public upstream sources must support unauthenticated access wherever the official service permits it.

## 8. Improve Progress Reporting

Report per-source progress:

```text
Source
Target samples
Validated samples
Attempted downloads
Retry count
Rejected samples
Failed samples
Current storage usage
Remaining storage budget
```

Report individual recoverable failures as warnings or structured sample failures.

Reserve fatal error reporting and non-zero termination for genuine construction failures, according to a documented CLI exit-code policy.

Provide a final summary that clearly distinguishes:

- Completed quotas.
- Budget-limited quotas.
- Exhausted candidate populations.
- Source-wide failures.
- Authentication failures.
- Incomplete construction.

## 9. Tests

Add regression tests covering:

- Open Images S3 URL construction.
- Original upstream split preservation.
- Unavailable S3 objects.
- HTTP 502 followed by successful retry.
- Retry exhaustion.
- Candidate replacement after permanent failure.
- Candidate replacement after image rejection.
- Quota accounting based on validated samples.
- Source-wide endpoint failure.
- Resume after a downloader implementation change.
- Storage reservation release after failed downloads.

Normal unit tests must not depend on external network services.

Execute separate live integration tests to verify actual upstream compatibility.

## 10. Completion Requirements

Update the Phase 9.5 report to distinguish fixture-based validation from live upstream validation.

Do not mark selective downloading as fully validated solely because mocked adapter tests pass.

Execute the corrected smoke build.

Proceed to the pilot build after successful smoke validation.

Resume the existing standard dataset construction where practical.

Preserve the 100 GB storage ceiling and the no-image-redistribution policy.

The expected result is a reliable, resumable dataset acquisition pipeline that tolerates individual upstream image failures without silently reducing the requested dataset population.

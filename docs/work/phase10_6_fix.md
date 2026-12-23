# Fix Phase 10.6 Human Response Aggregation

The human preference viewer has successfully generated the following response file:

`artifacts/phase10_6/human_review/responses/session_001.jsonl`

However, `tools/phase10_6_aggregate_human_responses.py` reports:

`No response files found. Run the viewer first.`

Investigate and fix the incompatibility between the viewer's response output and the aggregation script.

## Requirements

- Verify response directory resolution and file discovery.
- Verify that the aggregator recognizes `session_*.jsonl` files.
- Ensure that JSONL records are parsed line by line rather than treating the entire file as a single JSON document.
- Validate the actual viewer response schema against the internal trial manifest.
- Preserve all existing human responses.
- Correctly handle incomplete sessions, repeated submissions, ties, and unable-to-judge responses according to the existing protocol.
- Report malformed records explicitly rather than silently ignoring them.
- Distinguish between a missing directory, no matching files, and no valid response records.
- Add regression tests using the actual viewer output format.
- Execute the aggregation command using the existing uv-managed environment and verify that the existing responses are successfully aggregated.

Do not modify, regenerate, or fabricate human preference responses. Do not require the user to repeat the evaluation.
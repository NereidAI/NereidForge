<!-- Copyright (C) 2026 NereidAI; SPDX-License-Identifier: Apache-2.0 -->

# Database migrations

NereidForge has no Alembic migration runner. Apply these numbered, paired
PostgreSQL scripts explicitly with `psql` and `ON_ERROR_STOP=1`, using the same
database owner credentials as the backend. Do not run them automatically from
application startup.

- `001_model_versions_size_bytes_bigint.up.sql` widens
  `model_versions.size_bytes` to `BIGINT` for large HuggingFace bundles.
- The matching `.down.sql` restores `INTEGER`; it fails rather than truncating
  any value outside the 32-bit range.
- `002_base_model_version_publication.up.sql` adds nullable
  `base_models.source_model_id` and `source_version_id`, plus a unique partial
  index on non-NULL `source_version_id`. These columns record references to
  existing Model Registry artifacts and do not copy or relocate S3 data.
- The matching `.down.sql` drops the index and both lineage columns; pool rows
  and artifact bytes are otherwise left untouched.

Always back up the database and test the migration in a non-production
environment first. Wrap the statement in a transaction when your PostgreSQL
deployment and migration tooling support transactional DDL.

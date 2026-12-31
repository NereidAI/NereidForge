<!-- Copyright (C) 2026 NereidAI; SPDX-License-Identifier: Apache-2.0 -->

# Database migrations

NereidForge has no Alembic migration runner. Apply these numbered, paired
PostgreSQL scripts explicitly with `psql` and `ON_ERROR_STOP=1`, using the same
database owner credentials as the backend. Do not run them automatically from
application startup.

For version publication, apply `002` before deploying backend code that reads
the new lineage columns. The expansion is additive, so the previous backend can
keep running after it. Before applying `002` down, first roll back that backend
code; otherwise its pool queries will reference dropped columns.

- `001_model_versions_size_bytes_bigint.up.sql` widens
  `model_versions.size_bytes` to `BIGINT` for large HuggingFace bundles.
  Verify the current type first with
  `SELECT data_type FROM information_schema.columns WHERE table_name = 'model_versions' AND column_name = 'size_bytes';`.
  If it already reports `bigint`, skip `001`; apply it when it reports `integer`.
  Migration `002` does not depend on `001`.
- The matching `.down.sql` restores `INTEGER`; it fails rather than truncating
  any value outside the 32-bit range.
- `002_base_model_version_publication.up.sql` adds nullable
  `base_models.source_model_id` and `source_version_id`, plus a unique partial
  index on non-NULL `source_version_id`. These columns record references to
  existing Model Registry artifacts and do not copy or relocate S3 data. The
  `IF NOT EXISTS` forms allow completion after an earlier manual addition of
  the columns. Duplicate non-NULL `source_version_id` values make the unique
  index fail and roll back the whole migration; resolve duplicates first.
- The matching `.down.sql` drops the index and both lineage columns; pool rows
  and artifact bytes are otherwise left untouched.
- `003_rpc_worker_leases.up.sql` creates the durable exclusive llama.cpp RPC
  lease table and its owner-task index. Apply it before deploying backend code
  that reserves managed Workers. `scale_started` distinguishes an NF-issued
  zero-to-one scale from a pre-existing external replica so failed acquisition
  never scales down an unowned Deployment. The additive table has no
  foreign-key or data migration dependency on `001`/`002`. The down script drops
  only lease records and never scales or deletes an RPC Deployment; roll back
  the backend first.
- `004_rpc_worker_device_group.up.sql` adds `vendor`, `backend`, and
  `device_group` to RPC leases and a unique index on `device_group`.
  Existing rows backfill `device_group` from their endpoint, preserving the
  old one-endpoint exclusivity; new side-by-side backend Profiles for one
  physical GPU must share the same directory `device_group` so the database
  prevents concurrent leases of both alternatives. Controlled deployments
  should apply `004` before rolling out backend code; API startup also runs an
  idempotent lightweight equivalent for existing databases. The matching down
  script drops only the constraint/index and added metadata columns; it never
  scales a Worker.

Always back up the database and test the migration in a non-production
environment first. The `002`, `003`, and `004` scripts each use one explicit
transaction, and each `001` type change is a single atomic PostgreSQL DDL
statement. Run one script per
`psql` invocation with `ON_ERROR_STOP=1`; do not continue after an error.

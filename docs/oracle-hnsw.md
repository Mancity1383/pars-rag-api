# Oracle HNSW setup and verification

`HNSW` is not a separate table in this project. It is a vector index named
`IDX_DOC_CHUNKS_VEC` on `DOCUMENT_CHUNKS.EMBEDDING`.

The normal and safe default is exact Oracle vector search:

```dotenv
RETRIEVAL_VECTOR_BACKEND=oracle_exact
ORACLE_VECTOR_TARGET_ACCURACY=95
```

Run the read-only health check before enabling HNSW:

```powershell
.\.venv\Scripts\python.exe scripts/check_oracle_vector_schema.py
```

The report must show:

- `vector_column_compatible: true`
- `hnsw_ready: true`
- an index subtype of `INMEMORY_NEIGHBOR_GRAPH_HNSW`
- an index status of `VALID`

If the vector column is already compatible but the HNSW index is missing, run
the explicit schema command during a maintenance window:

```powershell
.\.venv\Scripts\python.exe scripts/reset_oracle_vector_schema.py `
  --yes-drop-existing-embeddings `
  --create-hnsw
```

The confirmation flag is required because an incompatible vector column is
recreated and its existing embeddings are discarded. Re-embed documents after
such a reset. Oracle must also have sufficient `VECTOR_MEMORY_SIZE`; otherwise
index creation is reported as `skipped_insufficient_vector_memory`.

Only after the health report says `hnsw_ready: true`, set:

```dotenv
RETRIEVAL_VECTOR_BACKEND=oracle_hnsw
```

HNSW retrieval fails closed when the configured index is absent or invalid, so
the application cannot silently claim approximate indexed search while Oracle
is actually doing an exact scan.

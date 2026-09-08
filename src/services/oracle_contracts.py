"""Canonical Oracle type and identifier contracts.

Keeping these values here prevents schema migration, persistence, and the query
builder from accepting subtly different identifier or VECTOR definitions.
"""

from __future__ import annotations

import re
from types import MappingProxyType

import oracledb

ORACLE_LOB_TYPES = MappingProxyType(
    {
        "BLOB": oracledb.DB_TYPE_BLOB,
        "CLOB": oracledb.DB_TYPE_CLOB,
        "NCLOB": oracledb.DB_TYPE_NCLOB,
    }
)
SQL_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_$#]*$")
VECTOR_INFO_PATTERN = re.compile(
    r"^VECTOR\(\s*(\*|\d+)\s*,\s*([A-Z0-9]+)(?:\s*,[^)]*)?\)$",
    re.IGNORECASE,
)

DOCUMENT_CHUNKS_VECTOR_INDEX = "IDX_DOC_CHUNKS_VEC"
ORACLE_VECTOR_FORMAT = "FLOAT32"

__all__ = [
    "DOCUMENT_CHUNKS_VECTOR_INDEX",
    "ORACLE_LOB_TYPES",
    "ORACLE_VECTOR_FORMAT",
    "SQL_IDENTIFIER_PATTERN",
    "VECTOR_INFO_PATTERN",
]

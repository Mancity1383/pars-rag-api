"""Oracle DDL schema management for spreadsheet relational indexing."""

from __future__ import annotations

import threading

from src.config.logging import get_logger
from src.services.oracle_db import get_connection

logger = get_logger(__name__)

_SCHEMA_LOCK = threading.Lock()
_SCHEMA_READY = False


def _safe_execute_ddl(cursor, statement: str) -> None:
    try:
        cursor.execute(statement)
    except Exception as exc:
        err_msg = str(exc).upper()
        if any(
            code in err_msg
            for code in ("ORA-00955", "ORA-01430", "ORA-01408", "ORA-14411")
        ):
            logger.debug(
                "ddl_already_applied", statement=statement[:100], error=str(exc)
            )
        else:
            logger.warning(
                "ddl_execution_failed", statement=statement[:100], error=str(exc)
            )
            raise


def ensure_spreadsheet_schema() -> None:
    """Create the generic relational schema lazily for existing deployments."""
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    with _SCHEMA_LOCK:
        if _SCHEMA_READY:
            return
        connection = get_connection()
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT table_name FROM user_tables")
            tables = {str(row[0]).upper() for row in cursor.fetchall()}
            statements = []
            if "SPREADSHEET_ROWS" not in tables:
                statements.append(
                    """
                    CREATE TABLE spreadsheet_rows (
                        id VARCHAR2(36) PRIMARY KEY,
                        batch_id VARCHAR2(36) NOT NULL,
                        project_id VARCHAR2(36) NOT NULL,
                        document_id VARCHAR2(36) NOT NULL,
                        sheet_index NUMBER NOT NULL,
                        sheet_name VARCHAR2(512 CHAR) NOT NULL,
                        table_id VARCHAR2(512 CHAR),
                        row_number NUMBER NOT NULL,
                        row_data CLOB NOT NULL,
                        search_text CLOB NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
            if "SPREADSHEET_CELLS" not in tables:
                statements.append(
                    """
                    CREATE TABLE spreadsheet_cells (
                        id VARCHAR2(36) PRIMARY KEY,
                        batch_id VARCHAR2(36) NOT NULL,
                        project_id VARCHAR2(36) NOT NULL,
                        document_id VARCHAR2(36) NOT NULL,
                        row_id VARCHAR2(36) NOT NULL,
                        sheet_index NUMBER NOT NULL,
                        sheet_name VARCHAR2(512 CHAR) NOT NULL,
                        row_number NUMBER NOT NULL,
                        column_index NUMBER NOT NULL,
                        column_name VARCHAR2(1000 CHAR) NOT NULL,
                        normalized_column_name VARCHAR2(1000 CHAR) NOT NULL,
                        raw_value_text CLOB,
                        value_text CLOB,
                        normalized_value VARCHAR2(2000 CHAR),
                        value_number NUMBER,
                        value_date TIMESTAMP,
                        value_type VARCHAR2(20) NOT NULL,
                        number_format VARCHAR2(255 CHAR),
                        is_percentage NUMBER(1) DEFAULT 0 NOT NULL,
                        format_metadata VARCHAR2(2000 CHAR),
                        cell_reference VARCHAR2(64 CHAR),
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
            for statement in statements:
                _safe_execute_ddl(cursor, statement)
            cursor.execute(
                """
                SELECT column_name
                FROM user_tab_columns
                WHERE table_name = 'SPREADSHEET_CELLS'
                """
            )
            cell_columns = {str(row[0]).upper() for row in cursor.fetchall()}
            if "NUMBER_FORMAT" not in cell_columns:
                _safe_execute_ddl(
                    cursor,
                    "ALTER TABLE spreadsheet_cells ADD number_format VARCHAR2(255)",
                )
            if "IS_PERCENTAGE" not in cell_columns:
                _safe_execute_ddl(
                    cursor,
                    "ALTER TABLE spreadsheet_cells ADD is_percentage NUMBER(1) DEFAULT 0 NOT NULL",
                )
            if "RAW_VALUE_TEXT" not in cell_columns:
                _safe_execute_ddl(
                    cursor,
                    "ALTER TABLE spreadsheet_cells ADD raw_value_text CLOB",
                )
            if "FORMAT_METADATA" not in cell_columns:
                _safe_execute_ddl(
                    cursor,
                    "ALTER TABLE spreadsheet_cells ADD format_metadata VARCHAR2(2000)",
                )
            cursor.execute("SELECT index_name FROM user_indexes")
            indexes = {str(row[0]).upper() for row in cursor.fetchall()}
            index_statements = {
                "IDX_SS_ROWS_PROJECT": (
                    "CREATE INDEX idx_ss_rows_project "
                    "ON spreadsheet_rows(project_id, document_id)"
                ),
                "IDX_SS_ROWS_SOURCE": (
                    "CREATE INDEX idx_ss_rows_source "
                    "ON spreadsheet_rows(project_id, document_id, sheet_name)"
                ),
                "IDX_SS_CELLS_PROJECT": (
                    "CREATE INDEX idx_ss_cells_project "
                    "ON spreadsheet_cells(project_id, document_id)"
                ),
                "IDX_SS_CELLS_COLUMN": (
                    "CREATE INDEX idx_ss_cells_column "
                    "ON spreadsheet_cells(project_id, normalized_column_name)"
                ),
                "IDX_SS_CELLS_VALUE": (
                    "CREATE INDEX idx_ss_cells_value "
                    "ON spreadsheet_cells(project_id, normalized_value)"
                ),
                "IDX_SS_CELLS_ROW": (
                    "CREATE INDEX idx_ss_cells_row ON spreadsheet_cells(row_id)"
                ),
            }
            for index_name, statement in index_statements.items():
                if index_name not in indexes:
                    _safe_execute_ddl(cursor, statement)
            connection.commit()
            _SCHEMA_READY = True
            logger.info("spreadsheet_relational_schema_ready")
        except Exception:
            connection.rollback()
            raise
        finally:
            cursor.close()
            connection.close()

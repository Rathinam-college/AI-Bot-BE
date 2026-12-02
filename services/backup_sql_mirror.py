"""
Dynamic Backup SQL Schema Mirror & Zero-Duplicate Ingestion Engine.

Reads PostgreSQL/SQL dump files (directly or extracted from backup ZIPs),
creates exact matching tables and primary keys in campus_ai_db, and performs
atomic, idempotent upserts so re-running daily backups never creates duplicates.
"""
import hashlib
import io
import json
import logging
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from database.db import get_active_db_engine, get_connection, init_db
from database.postgres_db import get_postgres_connection

logger = logging.getLogger("backup_sql_mirror")

# Core chatbot tables that must never be overwritten by an external backup dump.
PROTECTED_CORE_TABLES: Set[str] = {
    "users",
    "user_sessions",
    "chat_sessions",
    "chat_messages",
    "software_records",
    "sql_file_tracking",
    "sync_history",
    "backup_sync_log",
}


def compute_normalized_sql_sha256(sql_path: str) -> str:
    """
    Compute deterministic SHA-256 hash of an SQL dump ignoring pg_dump header comments
    and volatile \\restrict / \\unrestrict session tokens so identical DB dumps
    always produce the exact same hash.
    """
    hasher = hashlib.sha256()
    with open(sql_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if (
                not stripped
                or stripped.startswith("--")
                or stripped.startswith("\\restrict ")
                or stripped.startswith("\\unrestrict ")
            ):
                continue
            hasher.update(line.encode("utf-8", errors="replace"))
    return hasher.hexdigest()


def _resolve_target_table_name(raw_name: str) -> str:
    clean = raw_name.strip().replace("public.", "").replace('"', "").replace("`", "")
    if clean.lower() in PROTECTED_CORE_TABLES:
        return f"backup_{clean}"
    return clean


def _extract_schema_metadata(sql_path: str) -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, List[Tuple[str, str]]]]:
    """
    Scan a pg_dump SQL file and extract:
      1. CREATE TABLE definitions keyed by resolved table name
      2. PRIMARY KEY column lists keyed by resolved table name
      3. Column definitions [(col_name, col_type)] keyed by resolved table name
    """
    create_ddls: Dict[str, str] = {}
    primary_keys: Dict[str, List[str]] = {}
    table_columns: Dict[str, List[Tuple[str, str]]] = {}

    in_create = False
    cur_table: Optional[str] = None
    cur_lines: List[str] = []
    in_copy = False

    with open(sql_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()

            # Skip COPY payload bodies fast
            if in_copy:
                if stripped == "\\.":
                    in_copy = False
                continue
            if stripped.startswith("COPY ") and stripped.endswith("FROM stdin;"):
                in_copy = True
                continue

            if not in_create:
                m_ct = re.match(
                    r'^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([^\s(]+)\s*\(',
                    stripped,
                    re.IGNORECASE,
                )
                if m_ct:
                    in_create = True
                    cur_table = _resolve_target_table_name(m_ct.group(1))
                    cur_lines = [line]
                    if stripped.endswith(");"):
                        in_create = False
                        ddl = "".join(cur_lines)
                        _register_create_ddl(cur_table, ddl, create_ddls, primary_keys, table_columns)
                        cur_table = None
                        cur_lines = []
                    continue

                # Check ALTER TABLE ... ADD CONSTRAINT ... PRIMARY KEY (...)
                m_pk = re.match(
                    r'^ALTER\s+TABLE\s+(?:ONLY\s+)?([^\s]+)\s+ADD\s+CONSTRAINT\s+\S+\s+PRIMARY\s+KEY\s*\(([^)]+)\)\s*;',
                    stripped,
                    re.IGNORECASE,
                )
                if m_pk:
                    tname = _resolve_target_table_name(m_pk.group(1))
                    cols = [c.strip().replace('"', "").replace("`", "") for c in m_pk.group(2).split(",") if c.strip()]
                    if cols:
                        primary_keys[tname] = cols
            else:
                cur_lines.append(line)
                if stripped == ");" or stripped.endswith(");"):
                    in_create = False
                    ddl = "".join(cur_lines)
                    if cur_table:
                        _register_create_ddl(cur_table, ddl, create_ddls, primary_keys, table_columns)
                    cur_table = None
                    cur_lines = []

    return create_ddls, primary_keys, table_columns


def _register_create_ddl(
    target_table: str,
    raw_ddl: str,
    create_ddls: Dict[str, str],
    primary_keys: Dict[str, List[str]],
    table_columns: Dict[str, List[Tuple[str, str]]],
) -> None:
    """Normalize a CREATE TABLE statement and parse its columns."""
    # Extract body between first '(' and last ');'
    idx_open = raw_ddl.find("(")
    idx_close = raw_ddl.rfind(");")
    if idx_open == -1 or idx_close == -1:
        return

    body = raw_ddl[idx_open + 1 : idx_close]
    cleaned_lines: List[str] = []
    cols_meta: List[Tuple[str, str]] = []

    for raw_col_line in body.splitlines():
        s = raw_col_line.strip().rstrip(",")
        if not s:
            continue
        upper_s = s.upper()

        # Inline PRIMARY KEY constraint
        m_pk = re.match(r'^(?:CONSTRAINT\s+\S+\s+)?PRIMARY\s+KEY\s*\(([^)]+)\)', s, re.IGNORECASE)
        if m_pk:
            pk_cols = [c.strip().replace('"', "").replace("`", "") for c in m_pk.group(1).split(",") if c.strip()]
            if pk_cols:
                primary_keys[target_table] = pk_cols
            continue

        # Keep valid column lines and CHECK constraints; drop sequence defaults if any
        if upper_s.startswith("CONSTRAINT ") or upper_s.startswith("CHECK ") or upper_s.startswith("UNIQUE "):
            cleaned_lines.append(f"    {s}")
            continue

        # Remove DEFAULT nextval(...) which references sequences not created here
        s_no_seq = re.sub(r"\s+DEFAULT\s+nextval\([^)]+\)(?:::[a-zA-Z0-9_\s]+)?", "", s, flags=re.IGNORECASE)
        if "PRIMARY KEY" in upper_s:
            col_tok = s_no_seq.split()[0].replace('"', "").replace("`", "")
            primary_keys.setdefault(target_table, [col_tok])
            s_no_seq = re.sub(r"\s+PRIMARY\s+KEY\b", "", s_no_seq, flags=re.IGNORECASE)

        cleaned_lines.append(f"    {s_no_seq}")

        # Capture column name and type
        m_col = re.match(r'^("[^"]+"|\S+)\s+(.+)$', s_no_seq)
        if m_col:
            cname = m_col.group(1).replace('"', "").replace("`", "")
            ctype = re.split(r'\s+(?:NOT\s+NULL|NULL|DEFAULT|CONSTRAINT|CHECK|REFERENCES)\b', m_col.group(2), maxsplit=1, flags=re.IGNORECASE)[0].strip()
            cols_meta.append((cname, ctype))

    if cleaned_lines:
        joined_body = ",\n".join(cleaned_lines)
        create_ddls[target_table] = f'CREATE TABLE IF NOT EXISTS "{target_table}" (\n{joined_body}\n);'
        table_columns[target_table] = cols_meta


def _ensure_table_schema(
    raw_cur,
    table_name: str,
    ddl: str,
    pk_cols: List[str],
    cols_meta: List[Tuple[str, str]],
) -> List[str]:
    """Ensure the exact table, columns, and primary key exist in PostgreSQL."""
    raw_cur.execute(ddl)

    # Check existing columns & add any newly introduced columns in newer backups
    raw_cur.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = %s",
        (table_name,),
    )
    existing_cols = {r[0] for r in raw_cur.fetchall()}
    for cname, ctype in cols_meta:
        if cname not in existing_cols:
            raw_cur.execute(f'ALTER TABLE "{table_name}" ADD COLUMN IF NOT EXISTS "{cname}" {ctype};')

    # Ensure primary key exists
    raw_cur.execute(
        """
        SELECT kcu.column_name
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        WHERE tc.table_schema = 'public'
          AND tc.table_name = %s
          AND tc.constraint_type = 'PRIMARY KEY'
        ORDER BY kcu.ordinal_position;
        """,
        (table_name,),
    )
    actual_pks = [r[0] for r in raw_cur.fetchall()]
    if not actual_pks and pk_cols:
        quoted_pk = ", ".join(f'"{c}"' for c in pk_cols)
        # Ensure columns in PK exist before adding constraint
        raw_cur.execute(f'ALTER TABLE "{table_name}" ADD PRIMARY KEY ({quoted_pk});')
        actual_pks = list(pk_cols)

    return actual_pks


def _upsert_copy_block(
    raw_cur,
    table_name: str,
    copy_cols: List[str],
    pk_cols: List[str],
    copy_lines: List[str],
) -> Tuple[int, int, int]:
    """
    Stream a pg_dump COPY block into an isolated TEMP table and perform an atomic
    ON CONFLICT DO UPDATE upsert with zero duplicates.
    Returns (inserted, updated, unchanged_skipped).
    """
    if not copy_lines:
        return 0, 0, 0

    tmp_table = f"_tmp_mirror_{re.sub(r'[^a-zA-Z0-9_]', '_', table_name)}"
    quoted_cols = ", ".join(f'"{c}"' for c in copy_cols)

    raw_cur.execute(f'DROP TABLE IF EXISTS pg_temp."{tmp_table}";')
    raw_cur.execute(f'CREATE TEMP TABLE "{tmp_table}" (LIKE "{table_name}");')

    payload = "".join(copy_lines)
    raw_cur.copy_expert(f'COPY "{tmp_table}" ({quoted_cols}) FROM STDIN', io.StringIO(payload))

    raw_cur.execute(f'SELECT COUNT(*) FROM "{tmp_table}";')
    total_rows = int(raw_cur.fetchone()[0])
    if total_rows == 0:
        raw_cur.execute(f'DROP TABLE IF EXISTS pg_temp."{tmp_table}";')
        return 0, 0, 0

    if pk_cols and all(pk in copy_cols for pk in pk_cols):
        quoted_pks = ", ".join(f'"{pk}"' for pk in pk_cols)
        non_pk_cols = [c for c in copy_cols if c not in pk_cols]

        # Deduplicate temp rows by PK just in case
        dedup_select = f'SELECT DISTINCT ON ({quoted_pks}) {quoted_cols} FROM "{tmp_table}"'

        if non_pk_cols:
            set_clause = ", ".join(f'"{c}" = EXCLUDED."{c}"' for c in non_pk_cols)
            lhs_cols = ", ".join(f'"{table_name}"."{c}"' for c in non_pk_cols)
            rhs_cols = ", ".join(f'EXCLUDED."{c}"' for c in non_pk_cols)
            sql = f"""
                INSERT INTO "{table_name}" ({quoted_cols})
                {dedup_select}
                ON CONFLICT ({quoted_pks}) DO UPDATE SET
                    {set_clause}
                WHERE ({lhs_cols}) IS DISTINCT FROM ({rhs_cols})
                RETURNING (xmax = 0) AS is_insert;
            """
            raw_cur.execute(sql)
            res_rows = raw_cur.fetchall()
            inserted = sum(1 for r in res_rows if r[0])
            updated = sum(1 for r in res_rows if not r[0])
            skipped = max(0, total_rows - inserted - updated)
        else:
            sql = f"""
                INSERT INTO "{table_name}" ({quoted_cols})
                {dedup_select}
                ON CONFLICT ({quoted_pks}) DO NOTHING
                RETURNING 1;
            """
            raw_cur.execute(sql)
            inserted = len(raw_cur.fetchall())
            updated = 0
            skipped = max(0, total_rows - inserted)
    else:
        # Keyless table fallback: insert distinct rows not already present
        cond = " AND ".join(f'd."{c}" IS NOT DISTINCT FROM s."{c}"' for c in copy_cols)
        sql = f"""
            INSERT INTO "{table_name}" ({quoted_cols})
            SELECT DISTINCT {quoted_cols}
            FROM "{tmp_table}" s
            WHERE NOT EXISTS (
                SELECT 1 FROM "{table_name}" d WHERE {cond}
            )
            RETURNING 1;
        """
        raw_cur.execute(sql)
        inserted = len(raw_cur.fetchall())
        updated = 0
        skipped = max(0, total_rows - inserted)

    raw_cur.execute(f'DROP TABLE IF EXISTS pg_temp."{tmp_table}";')
    return inserted, updated, skipped


def is_hash_already_synced(content_sha256: str, db_path: Optional[str] = None) -> bool:
    """Check whether an identical normalized SQL dump was already successfully mirrored."""
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM backup_sync_log WHERE content_sha256 = ? AND status = 'SUCCESS' LIMIT 1;",
            (content_sha256,),
        )
        return cur.fetchone() is not None
    except Exception:
        return False
    finally:
        conn.close()


def is_backup_id_already_synced(backup_id: str, db_path: Optional[str] = None) -> bool:
    """Check whether a HexTorq backup ID was already synced."""
    if not backup_id:
        return False
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM backup_sync_log WHERE backup_id = ? AND status IN ('SUCCESS', 'SKIPPED_DUPLICATE') LIMIT 1;",
            (backup_id,),
        )
        return cur.fetchone() is not None
    except Exception:
        return False
    finally:
        conn.close()


def record_backup_sync_log(
    backup_id: Optional[str],
    archive_name: Optional[str],
    source_db_name: Optional[str],
    sql_filename: str,
    content_sha256: str,
    tables_synced: int,
    rows_inserted: int,
    rows_updated: int,
    rows_skipped: int,
    status: str = "SUCCESS",
    details: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
) -> None:
    """Persist backup sync telemetry to backup_sync_log and sync_history."""
    now_ts = datetime.now(timezone.utc).isoformat()
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO backup_sync_log (
                    backup_id, archive_name, source_db_name, sql_filename,
                    content_sha256, tables_synced, rows_inserted, rows_updated,
                    rows_skipped, status, details_json, synced_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    backup_id,
                    archive_name,
                    source_db_name,
                    sql_filename,
                    content_sha256,
                    tables_synced,
                    rows_inserted,
                    rows_updated,
                    rows_skipped,
                    status,
                    json.dumps(details or {}),
                    now_ts,
                ),
            )
            if status == "SUCCESS":
                fetched = rows_inserted + rows_updated + rows_skipped
                label = source_db_name or archive_name or sql_filename
                conn.execute(
                    """
                    INSERT INTO sync_history (
                        synced_at, software_name, fetched_count, inserted_count, updated_count, skipped_count
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (now_ts, f"Backup:{label}"[:64], fetched, rows_inserted, rows_updated, rows_skipped),
                )
    finally:
        conn.close()


def _pg_type_to_sqlite(pg_type: str) -> str:
    low = pg_type.lower()
    if any(k in low for k in ["bigint", "smallint", "integer", "int", "serial", "boolean"]):
        return "INTEGER"
    if any(k in low for k in ["numeric", "decimal", "real", "double", "float"]):
        return "REAL"
    return "TEXT"


def _decode_pg_copy_token(token: str, is_bool: bool = False) -> Any:
    if token == "\\N":
        return None
    val = re.sub(
        r"\\([\\nrt])",
        lambda m: {"\\": "\\", "n": "\n", "r": "\r", "t": "\t"}[m.group(1)],
        token,
    )
    if is_bool:
        if val == "t":
            return 1
        if val == "f":
            return 0
    return val


def _ensure_sqlite_table_schema(
    cur,
    table_name: str,
    cols_meta: List[Tuple[str, str]],
    pk_cols: List[str],
) -> List[str]:
    col_defs = [f'"{cname}" {_pg_type_to_sqlite(ctype)}' for cname, ctype in cols_meta]
    if pk_cols:
        quoted_pk = ", ".join(f'"{c}"' for c in pk_cols)
        col_defs.append(f"PRIMARY KEY ({quoted_pk})")
    ddl = f'CREATE TABLE IF NOT EXISTS "{table_name}" (\n  ' + ",\n  ".join(col_defs) + "\n);"
    cur.execute(ddl)

    cur.execute(f'PRAGMA table_info("{table_name}");')
    existing_cols = {r[1] for r in cur.fetchall()}
    for cname, ctype in cols_meta:
        if cname not in existing_cols:
            cur.execute(f'ALTER TABLE "{table_name}" ADD COLUMN "{cname}" {_pg_type_to_sqlite(ctype)};')

    return list(pk_cols)


def _upsert_sqlite_copy_block(
    cur,
    table_name: str,
    copy_cols: List[str],
    pk_cols: List[str],
    copy_lines: List[str],
    cols_meta: List[Tuple[str, str]],
) -> Tuple[int, int, int]:
    if not copy_lines:
        return 0, 0, 0

    type_map = {c: t.lower() for c, t in cols_meta}
    bool_flags = ["boolean" in type_map.get(c, "") for c in copy_cols]
    parsed_rows = []
    for line in copy_lines:
        raw_parts = line.rstrip("\r\n").split("\t")
        parsed_rows.append(
            tuple(_decode_pg_copy_token(tok, is_bool=bool_flags[i]) for i, tok in enumerate(raw_parts))
        )

    total_rows = len(parsed_rows)
    if total_rows == 0:
        return 0, 0, 0

    quoted_cols = ", ".join(f'"{c}"' for c in copy_cols)
    qmarks = ", ".join("?" for _ in copy_cols)
    tmp_table = "_tmp_mirror_sqlite"

    cur.execute(f'DROP TABLE IF EXISTS "{tmp_table}";')
    cur.execute(f'CREATE TEMP TABLE "{tmp_table}" AS SELECT * FROM "{table_name}" WHERE 0;')
    cur.executemany(f'INSERT INTO "{tmp_table}" ({quoted_cols}) VALUES ({qmarks});', parsed_rows)

    if pk_cols and all(pk in copy_cols for pk in pk_cols):
        quoted_pks = ", ".join(f'"{pk}"' for pk in pk_cols)
        pk_join = " AND ".join(f'd."{pk}" = s."{pk}"' for pk in pk_cols)
        non_pk_cols = [c for c in copy_cols if c not in pk_cols]

        cur.execute(
            f'SELECT COUNT(*) FROM "{tmp_table}" s WHERE NOT EXISTS (SELECT 1 FROM "{table_name}" d WHERE {pk_join});'
        )
        inserted = int(cur.fetchone()[0])

        if non_pk_cols:
            diff_cond = " OR ".join(f'd."{c}" IS NOT s."{c}"' for c in non_pk_cols)
            cur.execute(
                f'SELECT COUNT(*) FROM "{tmp_table}" s JOIN "{table_name}" d ON {pk_join} WHERE ({diff_cond});'
            )
            updated = int(cur.fetchone()[0])
            skipped = max(0, total_rows - inserted - updated)

            set_clause = ", ".join(f'"{c}" = excluded."{c}"' for c in non_pk_cols)
            cur.execute(
                f"""
                INSERT INTO "{table_name}" ({quoted_cols})
                SELECT {quoted_cols} FROM "{tmp_table}" WHERE 1
                ON CONFLICT ({quoted_pks}) DO UPDATE SET {set_clause};
                """
            )
        else:
            updated = 0
            skipped = max(0, total_rows - inserted)
            cur.execute(
                f"""
                INSERT INTO "{table_name}" ({quoted_cols})
                SELECT {quoted_cols} FROM "{tmp_table}" WHERE 1
                ON CONFLICT ({quoted_pks}) DO NOTHING;
                """
            )
    else:
        cond = " AND ".join(f'd."{c}" IS s."{c}"' for c in copy_cols)
        cur.execute(
            f'SELECT COUNT(*) FROM "{tmp_table}" s WHERE NOT EXISTS (SELECT 1 FROM "{table_name}" d WHERE {cond});'
        )
        inserted = int(cur.fetchone()[0])
        updated = 0
        skipped = max(0, total_rows - inserted)
        cur.execute(
            f"""
            INSERT INTO "{table_name}" ({quoted_cols})
            SELECT DISTINCT {quoted_cols} FROM "{tmp_table}" s
            WHERE NOT EXISTS (SELECT 1 FROM "{table_name}" d WHERE {cond});
            """
        )

    cur.execute(f'DROP TABLE IF EXISTS "{tmp_table}";')
    return inserted, updated, skipped


def _mirror_sql_dump_to_sqlite(
    path_obj: Path,
    content_hash: str,
    create_ddls: Dict[str, str],
    primary_keys: Dict[str, List[str]],
    table_columns: Dict[str, List[Tuple[str, str]]],
    backup_id: Optional[str] = None,
    archive_name: Optional[str] = None,
    source_db_name: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """SQLite path for mirroring backup SQL schemas & rows with zero duplicates."""
    conn = get_connection(db_path)
    total_inserted = 0
    total_updated = 0
    total_skipped = 0
    per_table_stats: Dict[str, Dict[str, int]] = {}
    actual_pks_map: Dict[str, List[str]] = {}

    try:
        cur = conn.cursor()
        for tname in create_ddls:
            pk_cols = primary_keys.get(tname, [])
            cols_meta = table_columns.get(tname, [])
            actual_pks_map[tname] = _ensure_sqlite_table_schema(cur, tname, cols_meta, pk_cols)

        cur_copy_table: Optional[str] = None
        cur_copy_cols: List[str] = []
        copy_buffer: List[str] = []

        with open(path_obj, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if cur_copy_table is not None:
                    if stripped == "\\.":
                        ins, upd, skp = _upsert_sqlite_copy_block(
                            cur,
                            cur_copy_table,
                            cur_copy_cols,
                            actual_pks_map.get(cur_copy_table, []),
                            copy_buffer,
                            table_columns.get(cur_copy_table, []),
                        )
                        total_inserted += ins
                        total_updated += upd
                        total_skipped += skp
                        per_table_stats[cur_copy_table] = {"inserted": ins, "updated": upd, "skipped": skp}
                        cur_copy_table = None
                        cur_copy_cols = []
                        copy_buffer = []
                    else:
                        copy_buffer.append(line)
                    continue

                if stripped.startswith("COPY ") and stripped.endswith("FROM stdin;"):
                    m_copy = re.match(r'^COPY\s+([^\s(]+)\s*\(([^)]+)\)\s+FROM\s+stdin;$', stripped)
                    if m_copy:
                        t_resolved = _resolve_target_table_name(m_copy.group(1))
                        if t_resolved in create_ddls:
                            cur_copy_table = t_resolved
                            cur_copy_cols = [c.strip().replace('"', "").replace("`", "") for c in m_copy.group(2).split(",")]
                            copy_buffer = []

        conn.commit()
    except Exception as exc:
        conn.rollback()
        record_backup_sync_log(
            backup_id=backup_id,
            archive_name=archive_name,
            source_db_name=source_db_name,
            sql_filename=path_obj.name,
            content_sha256=content_hash,
            tables_synced=len(per_table_stats),
            rows_inserted=total_inserted,
            rows_updated=total_updated,
            rows_skipped=total_skipped,
            status="FAILED",
            details={"error": str(exc)},
            db_path=db_path,
        )
        raise
    finally:
        conn.close()

    record_backup_sync_log(
        backup_id=backup_id,
        archive_name=archive_name,
        source_db_name=source_db_name,
        sql_filename=path_obj.name,
        content_sha256=content_hash,
        tables_synced=len(create_ddls),
        rows_inserted=total_inserted,
        rows_updated=total_updated,
        rows_skipped=total_skipped,
        status="SUCCESS",
        details={"per_table": per_table_stats},
        db_path=db_path,
    )

    logger.info(
        f"[SQLITE MIRROR SUCCESS] '{path_obj.name}': {len(create_ddls)} tables ensured, "
        f"+{total_inserted} inserted, ~{total_updated} updated, ={total_skipped} unchanged."
    )

    return {
        "status": "success",
        "sql_filename": path_obj.name,
        "content_sha256": content_hash,
        "tables_synced": len(create_ddls),
        "rows_inserted": total_inserted,
        "rows_updated": total_updated,
        "rows_skipped": total_skipped,
        "per_table": per_table_stats,
    }


def mirror_sql_dump_to_postgres(
    sql_path: str,
    backup_id: Optional[str] = None,
    archive_name: Optional[str] = None,
    source_db_name: Optional[str] = None,
    force: bool = False,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create exact tables from a pg_dump .sql file inside the active database
    (PostgreSQL or SQLite) and idempotently upsert all rows with zero duplicates.
    """
    init_db(db_path)
    path_obj = Path(sql_path).resolve()
    if not path_obj.is_file():
        raise FileNotFoundError(f"SQL file not found: {sql_path}")

    content_hash = compute_normalized_sql_sha256(str(path_obj))
    if not force and is_hash_already_synced(content_hash, db_path=db_path):
        logger.info(f"[MIRROR SKIP] '{path_obj.name}' matches already-synced dump SHA {content_hash[:12]}. Zero duplicates guaranteed.")
        return {
            "status": "skipped_duplicate",
            "sql_filename": path_obj.name,
            "content_sha256": content_hash,
            "tables_synced": 0,
            "rows_inserted": 0,
            "rows_updated": 0,
            "rows_skipped": 0,
            "per_table": {},
        }

    create_ddls, primary_keys, table_columns = _extract_schema_metadata(str(path_obj))
    if not create_ddls:
        return {
            "status": "warning",
            "message": f"No CREATE TABLE definitions found in {path_obj.name}",
            "sql_filename": path_obj.name,
            "content_sha256": content_hash,
            "tables_synced": 0,
            "rows_inserted": 0,
            "rows_updated": 0,
            "rows_skipped": 0,
            "per_table": {},
        }

    use_sqlite = bool(db_path and "test" in str(db_path).lower()) or get_active_db_engine() != "postgresql"
    if use_sqlite:
        return _mirror_sql_dump_to_sqlite(
            path_obj=path_obj,
            content_hash=content_hash,
            create_ddls=create_ddls,
            primary_keys=primary_keys,
            table_columns=table_columns,
            backup_id=backup_id,
            archive_name=archive_name,
            source_db_name=source_db_name,
            db_path=db_path,
        )

    pg_wrapper = get_postgres_connection()
    raw_conn = pg_wrapper._raw_conn
    total_inserted = 0
    total_updated = 0
    total_skipped = 0
    per_table_stats: Dict[str, Dict[str, int]] = {}
    actual_pks_map: Dict[str, List[str]] = {}

    try:
        raw_cur = raw_conn.cursor()

        # 1. Create / update exact table schemas & PKs
        for tname, ddl in create_ddls.items():
            pk_cols = primary_keys.get(tname, [])
            cols_meta = table_columns.get(tname, [])
            actual_pks = _ensure_table_schema(raw_cur, tname, ddl, pk_cols, cols_meta)
            actual_pks_map[tname] = actual_pks

        # 2. Stream COPY blocks into PostgreSQL idempotently
        cur_copy_table: Optional[str] = None
        cur_copy_cols: List[str] = []
        copy_buffer: List[str] = []

        with open(path_obj, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if cur_copy_table is not None:
                    if stripped == "\\.":
                        ins, upd, skp = _upsert_copy_block(
                            raw_cur,
                            cur_copy_table,
                            cur_copy_cols,
                            actual_pks_map.get(cur_copy_table, []),
                            copy_buffer,
                        )
                        total_inserted += ins
                        total_updated += upd
                        total_skipped += skp
                        per_table_stats[cur_copy_table] = {
                            "inserted": ins,
                            "updated": upd,
                            "skipped": skp,
                        }
                        cur_copy_table = None
                        cur_copy_cols = []
                        copy_buffer = []
                    else:
                        copy_buffer.append(line)
                    continue

                if stripped.startswith("COPY ") and stripped.endswith("FROM stdin;"):
                    m_copy = re.match(r'^COPY\s+([^\s(]+)\s*\(([^)]+)\)\s+FROM\s+stdin;$', stripped)
                    if m_copy:
                        t_raw = m_copy.group(1)
                        t_resolved = _resolve_target_table_name(t_raw)
                        if t_resolved in create_ddls:
                            cur_copy_table = t_resolved
                            cur_copy_cols = [c.strip().replace('"', "").replace("`", "") for c in m_copy.group(2).split(",")]
                            copy_buffer = []

        raw_conn.commit()
    except Exception as exc:
        raw_conn.rollback()
        logger.error(f"Error mirroring SQL dump '{path_obj.name}': {exc}", exc_info=True)
        record_backup_sync_log(
            backup_id=backup_id,
            archive_name=archive_name,
            source_db_name=source_db_name,
            sql_filename=path_obj.name,
            content_sha256=content_hash,
            tables_synced=len(per_table_stats),
            rows_inserted=total_inserted,
            rows_updated=total_updated,
            rows_skipped=total_skipped,
            status="FAILED",
            details={"error": str(exc)},
        )
        raise
    finally:
        pg_wrapper.close()

    record_backup_sync_log(
        backup_id=backup_id,
        archive_name=archive_name,
        source_db_name=source_db_name,
        sql_filename=path_obj.name,
        content_sha256=content_hash,
        tables_synced=len(create_ddls),
        rows_inserted=total_inserted,
        rows_updated=total_updated,
        rows_skipped=total_skipped,
        status="SUCCESS",
        details={"per_table": per_table_stats},
    )

    logger.info(
        f"[MIRROR SUCCESS] '{path_obj.name}': {len(create_ddls)} tables ensured, "
        f"+{total_inserted} inserted, ~{total_updated} updated, ={total_skipped} unchanged."
    )

    return {
        "status": "success",
        "sql_filename": path_obj.name,
        "content_sha256": content_hash,
        "tables_synced": len(create_ddls),
        "rows_inserted": total_inserted,
        "rows_updated": total_updated,
        "rows_skipped": total_skipped,
        "per_table": per_table_stats,
    }


def ingest_backup_zip(
    zip_path: str,
    backup_id: Optional[str] = None,
    archive_name: Optional[str] = None,
    force: bool = False,
    db_path: Optional[str] = None,
    target_databases: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Extract a backup .zip file, optionally filter to target databases (e.g. CCTV, Food, Transport),
    deduplicate identical .sql dumps inside it, mirror exact tables + upsert data, and run domain analysis.
    """
    zpath = Path(zip_path).resolve()
    if not zpath.is_file():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")

    extract_dir = zpath.parent / f"_extracted_{zpath.stem}"
    extract_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes_in_zip: Set[str] = set()
    files_results: List[Dict[str, Any]] = []
    tot_inserted = 0
    tot_updated = 0
    tot_skipped = 0
    tot_tables = 0
    dedup_files_skipped = 0
    filtered_out_entries = 0
    domain_tables_found: Set[str] = set()
    duplicate_db_warning: Optional[str] = None

    target_tokens = [
        t.strip().lower().replace("_", "-")
        for t in (target_databases or [])
        if t and t.strip()
    ]

    try:
        with zipfile.ZipFile(zpath, "r") as zf:
            sql_entries = [n for n in zf.namelist() if n.lower().endswith(".sql") and not n.endswith("/")]
            for entry in sorted(sql_entries):
                safe_name = Path(entry).name
                norm_entry_name = safe_name.lower().replace("_", "-")
                if target_tokens and not any(tok in norm_entry_name for tok in target_tokens):
                    filtered_out_entries += 1
                    continue

                target_sql = extract_dir / safe_name
                with zf.open(entry) as src, open(target_sql, "wb") as dst:
                    dst.write(src.read())

                norm_hash = compute_normalized_sql_sha256(str(target_sql))
                if norm_hash in seen_hashes_in_zip:
                    dedup_files_skipped += 1
                    files_results.append({
                        "sql_filename": safe_name,
                        "status": "skipped_duplicate_in_archive",
                        "content_sha256": norm_hash,
                    })
                    continue
                seen_hashes_in_zip.add(norm_hash)

                # Infer source db name from filename (e.g. rathinam-postgresql-rgu-cctv-...)
                src_db = None
                for candidate in [
                    "rgu_cctv", "rgu_food_db", "rgu_transport_db", "rgu_maintenance_tracker",
                    "rgu_nextup_db", "rgu_power_db", "rgu_reports_db", "rgu_water_db",
                ]:
                    if candidate.replace("_", "-") in norm_entry_name or candidate in safe_name.lower():
                        src_db = candidate
                        break

                res = mirror_sql_dump_to_postgres(
                    sql_path=str(target_sql),
                    backup_id=backup_id,
                    archive_name=archive_name or zpath.name,
                    source_db_name=src_db,
                    force=force,
                    db_path=db_path,
                )
                files_results.append(res)
                tot_inserted += res.get("rows_inserted", 0)
                tot_updated += res.get("rows_updated", 0)
                tot_skipped += res.get("rows_skipped", 0)
                tot_tables = max(tot_tables, res.get("tables_synced", 0))

                # Detect all CREATE TABLE names across the full SQL dump (never miss tail tables like transport)
                create_ddls_check, _, _ = _extract_schema_metadata(str(target_sql))
                dump_table_names = {t.lower() for t in create_ddls_check.keys()}
                domain_tables_found.update(dump_table_names)
                if any(k in dump_table_names for k in [
                    "core_purchaserequest", "core_item", "core_inventory",
                    "cctv_camera", "cctv_nvr", "maintenance_ticket",
                    "transport_department_vehicle", "transport_department_fuelentry",
                ]):
                    try:
                        from services.sql_analyzer import process_sql_file
                        process_sql_file(str(target_sql), db_path=db_path)
                    except Exception as ana_exc:
                        logger.warning(f"Optional domain analyzer skip for {safe_name}: {ana_exc}")
    finally:
        # Clean extracted SQL files to avoid wasting disk space
        try:
            for item in extract_dir.glob("*"):
                item.unlink(missing_ok=True)
            extract_dir.rmdir()
        except Exception:
            pass

    if dedup_files_skipped > 0 and domain_tables_found and not any(
        any(prefix in t for prefix in ("cctv_", "maintenance_", "core_", "transport_"))
        for t in domain_tables_found
    ):
        duplicate_db_warning = (
            "HexTorq archive anomaly: target SQL dumps (rgu_cctv / rgu_food_db / rgu_transport_db) "
            "contained identical tasks_* tables instead of CCTV, Food, or Transport tables."
        )
        logger.warning(f"[MIRROR WARNING] {duplicate_db_warning}")

    return {
        "status": "success",
        "archive_name": archive_name or zpath.name,
        "backup_id": backup_id,
        "target_databases": target_databases or [],
        "filtered_out_entries": filtered_out_entries,
        "sql_files_found": len(files_results),
        "unique_sql_processed": sum(1 for r in files_results if r.get("status") == "success"),
        "duplicate_sql_skipped": dedup_files_skipped + sum(1 for r in files_results if r.get("status") == "skipped_duplicate"),
        "tables_synced": tot_tables,
        "rows_inserted": tot_inserted,
        "rows_updated": tot_updated,
        "rows_skipped": tot_skipped,
        "archive_anomaly": duplicate_db_warning,
        "files": files_results,
    }


def get_mirrored_tables_overview(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Return live mirrored backup tables, row counts, and sync history (PostgreSQL or SQLite)."""
    is_pg = get_active_db_engine() == "postgresql" and not (db_path and "test" in str(db_path).lower())
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        if is_pg:
            cur.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY table_name;"
            )
            all_tables = [r[0] for r in cur.fetchall()]
        else:
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            )
            all_tables = [r[0] for r in cur.fetchall()]

        mirrored_counts: Dict[str, int] = {}
        total_rows = 0
        for t in all_tables:
            if t in PROTECTED_CORE_TABLES:
                continue
            cur.execute(f'SELECT COUNT(*) FROM "{t}";')
            cnt = int(cur.fetchone()[0])
            mirrored_counts[t] = cnt
            total_rows += cnt

        cur.execute(
            """
            SELECT id, backup_id, archive_name, source_db_name, sql_filename,
                   content_sha256, tables_synced, rows_inserted, rows_updated,
                   rows_skipped, status, synced_at
            FROM backup_sync_log
            ORDER BY id DESC LIMIT 15;
            """
        )
        logs = [dict(r) for r in cur.fetchall()]
        for lg in logs:
            if lg.get("synced_at"):
                lg["synced_at"] = str(lg["synced_at"])

        return {
            "tables": mirrored_counts,
            "table_count": len(mirrored_counts),
            "total_rows": total_rows,
            "recent_syncs": logs,
        }
    finally:
        conn.close()

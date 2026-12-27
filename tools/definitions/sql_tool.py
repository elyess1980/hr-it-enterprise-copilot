"""Read-only, allow-listed employee-data tool (owned by the Code Agent).

Security model (see CLAUDE.md):
- The LLM never writes SQL. It picks a pre-approved *dataset* and column names; the query is
  assembled here with ``psycopg.sql`` identifiers and bound parameters.
- Every query is filtered by the authenticated employee id, which is injected from the graph
  state (``state["user_id"]``). The LLM cannot see or override it.
- Connections use the read-only role (SUPABASE_READONLY_DB_URL), a read-only session and a
  statement timeout. The database role itself should also have SELECT-only grants.

The schema/table names below are assumptions; align them with your Supabase schema.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from typing import Annotated, Any, Literal

import structlog
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from psycopg import AsyncConnection, sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

log = structlog.get_logger(__name__)

MAX_ROWS = 50
DEFAULT_ROWS = 20
STATEMENT_TIMEOUT_MS = int(os.getenv("SQL_STATEMENT_TIMEOUT_MS", "5000"))

DatasetName = Literal["leave_balance", "leave_requests", "benefit_enrollment", "employee_profile"]


class SQLToolError(ValueError):
    """Invalid request to the SQL tool (safe to show to the LLM)."""


@dataclass(frozen=True)
class Dataset:
    """An allow-listed, employee-scoped slice of the HR database."""

    schema: str
    table: str
    owner_column: str
    columns: frozenset[str]
    default_columns: tuple[str, ...]
    order_column: str
    descending: bool = False


# Anything not listed here is unreachable: no salary, national id, bank details, etc.
DATASETS: dict[str, Dataset] = {
    "leave_balance": Dataset(
        schema="hr",
        table="leave_balances",
        owner_column="employee_id",
        columns=frozenset(
            {"leave_type", "entitled_days", "taken_days", "remaining_days", "as_of_date"}
        ),
        default_columns=(
            "leave_type",
            "entitled_days",
            "taken_days",
            "remaining_days",
            "as_of_date",
        ),
        order_column="leave_type",
    ),
    "leave_requests": Dataset(
        schema="hr",
        table="leave_requests",
        owner_column="employee_id",
        columns=frozenset(
            {"request_id", "leave_type", "start_date", "end_date", "days", "status", "submitted_at"}
        ),
        default_columns=("request_id", "leave_type", "start_date", "end_date", "days", "status"),
        order_column="start_date",
        descending=True,
    ),
    "benefit_enrollment": Dataset(
        schema="hr",
        table="benefit_enrollments",
        owner_column="employee_id",
        columns=frozenset({"plan_name", "coverage_level", "status", "effective_date"}),
        default_columns=("plan_name", "coverage_level", "status", "effective_date"),
        order_column="plan_name",
    ),
    "employee_profile": Dataset(
        schema="hr",
        table="employee_profiles",
        owner_column="employee_id",
        columns=frozenset({"job_title", "department", "hire_date", "work_location"}),
        default_columns=("job_title", "department", "hire_date", "work_location"),
        order_column="hire_date",
    ),
}


def build_query(
    dataset_name: str,
    columns: list[str] | None,
    limit: int,
) -> tuple[sql.Composed, int, tuple[str, ...]]:
    """Validate the request and build a parameterized SELECT.

    Returns ``(query, fetch_limit, columns)``. The query has two placeholders: the employee id
    and the row limit. We fetch ``limit + 1`` rows to detect truncation.
    """
    dataset = DATASETS.get(dataset_name)
    if dataset is None:
        raise SQLToolError(f"Unknown dataset '{dataset_name}'. Allowed: {sorted(DATASETS)}")

    selected = tuple(dict.fromkeys(columns)) if columns else dataset.default_columns
    unknown = [c for c in selected if c not in dataset.columns]
    if unknown:
        raise SQLToolError(
            f"Columns {unknown} are not available in '{dataset_name}'. "
            f"Allowed: {sorted(dataset.columns)}"
        )
    if not 1 <= limit <= MAX_ROWS:
        raise SQLToolError(f"limit must be between 1 and {MAX_ROWS}")

    query = sql.SQL(
        "SELECT {cols} FROM {table} WHERE {owner} = %s ORDER BY {order} {direction} LIMIT %s"
    ).format(
        cols=sql.SQL(", ").join(sql.Identifier(c) for c in selected),
        table=sql.Identifier(dataset.schema, dataset.table),
        owner=sql.Identifier(dataset.owner_column),
        order=sql.Identifier(dataset.order_column),
        direction=sql.SQL("DESC" if dataset.descending else "ASC"),
    )
    return query, limit + 1, selected


def _jsonable(value: Any) -> Any:
    """Convert DB values to JSON-friendly types without losing meaning."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    return value


# ───────────────────────── Connection pool (read-only) ─────────────────────────
_pool: AsyncConnectionPool | None = None
_pool_lock = asyncio.Lock()


async def _configure(conn: AsyncConnection[Any]) -> None:
    """Make every pooled connection read-only with a statement timeout."""
    await conn.set_read_only(True)
    await conn.execute(
        sql.SQL("SET statement_timeout = {}").format(sql.Literal(STATEMENT_TIMEOUT_MS))
    )
    await conn.commit()


async def get_pool() -> AsyncConnectionPool:
    """Lazily open the read-only pool."""
    global _pool
    async with _pool_lock:
        if _pool is None:
            pool = AsyncConnectionPool(
                conninfo=os.environ["SUPABASE_READONLY_DB_URL"],
                min_size=1,
                max_size=int(os.getenv("SQL_POOL_MAX_SIZE", "5")),
                configure=_configure,
                kwargs={"row_factory": dict_row, "prepare_threshold": None},
                open=False,
            )
            await pool.open()
            _pool = pool
        return _pool


async def close_sql_pool() -> None:
    """Close the pool (call from the FastAPI shutdown hook)."""
    global _pool
    async with _pool_lock:
        if _pool is not None:
            await _pool.close()
            _pool = None


async def fetch_employee_data(
    user_id: str,
    dataset: str,
    columns: list[str] | None = None,
    limit: int = DEFAULT_ROWS,
) -> dict[str, Any]:
    """Run the scoped query and return JSON-friendly rows (testable core of the tool)."""
    if not user_id:
        raise SQLToolError("No authenticated employee in this session.")
    query, fetch_limit, selected = build_query(dataset, columns, limit)

    pool = await get_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(query, (user_id, fetch_limit))
        rows = await cur.fetchall()

    truncated = len(rows) > limit
    rows = rows[:limit]
    log.info(
        "sql_tool.query",
        dataset=dataset,
        employee_hash=hashlib.sha256(user_id.encode()).hexdigest()[:12],
        row_count=len(rows),
    )
    return {
        "dataset": dataset,
        "columns": list(selected),
        "rows": [{k: _jsonable(v) for k, v in row.items()} for row in rows],
        "row_count": len(rows),
        "truncated": truncated,
    }


@tool
async def query_employee_data(
    dataset: DatasetName,
    state: Annotated[dict[str, Any], InjectedState],
    columns: list[str] | None = None,
    limit: int = DEFAULT_ROWS,
) -> dict[str, Any]:
    """Read the CURRENT employee's own HR records. Results are automatically limited to them.

    Datasets and their columns:
    - leave_balance: leave_type, entitled_days, taken_days, remaining_days, as_of_date
    - leave_requests: request_id, leave_type, start_date, end_date, days, status, submitted_at
    - benefit_enrollment: plan_name, coverage_level, status, effective_date
    - employee_profile: job_title, department, hire_date, work_location

    Args:
        dataset: Which dataset to read.
        columns: Columns to return; omit for the sensible defaults.
        limit: Maximum rows to return (1-50).
    """
    try:
        return await fetch_employee_data(str(state.get("user_id", "")), dataset, columns, limit)
    except SQLToolError as exc:
        return {"error": str(exc)}
    except Exception:
        log.exception("sql_tool.failure", dataset=dataset)
        return {"error": "The employee data service is temporarily unavailable."}

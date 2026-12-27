"""Example MCP server exposing HR/IT helper capabilities over the Model Context Protocol.

All data below is static EXAMPLE data. Replace it with real integrations (HRIS calendar,
status page API, ...) before using it in production.

Run:
    uv run python -m mcp_servers.example_server                       # stdio (default)
    MCP_TRANSPORT=streamable-http uv run python -m mcp_servers.example_server
"""

from __future__ import annotations

import json
import os
from datetime import date

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("hr-it-example-server")

MIN_YEAR, MAX_YEAR = 2000, 2100

# Example fixed-date holidays (month, day, name).
_FIXED_HOLIDAYS: tuple[tuple[int, int, str], ...] = (
    (1, 1, "New Year's Day"),
    (5, 1, "Labour Day"),
    (12, 25, "Christmas Day"),
)

# Example service health; a real server would query your status page or monitoring.
_SERVICE_STATUS: dict[str, dict[str, str]] = {
    "vpn": {"status": "operational", "note": "All gateways healthy."},
    "email": {"status": "operational", "note": "No incidents."},
    "sso": {"status": "operational", "note": "No incidents."},
    "wifi": {"status": "degraded", "note": "Intermittent drops reported on floor 3."},
}

_LEAVE_TYPES = {
    "annual": "Paid vacation, accrued monthly.",
    "sick": "Paid sick leave; a medical certificate may be required after 3 days.",
    "parental": "Leave for new parents; see the parental leave policy.",
    "unpaid": "Unpaid leave, subject to manager and HR approval.",
}


@mcp.tool()
def list_company_holidays(year: int) -> list[dict[str, str]]:
    """List the company's (example) fixed-date public holidays for a given year."""
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise ValueError(f"year must be between {MIN_YEAR} and {MAX_YEAR}")
    holidays = []
    for month, day, name in _FIXED_HOLIDAYS:
        d = date(year, month, day)
        holidays.append({"date": d.isoformat(), "weekday": d.strftime("%A"), "name": name})
    return holidays


@mcp.tool()
def check_it_service_status(service: str) -> dict[str, str]:
    """Check the (example) status of an internal IT service: vpn, email, sso or wifi."""
    key = service.strip().lower()
    if key not in _SERVICE_STATUS:
        return {
            "service": key,
            "status": "unknown",
            "note": f"Unknown service. Known services: {', '.join(sorted(_SERVICE_STATUS))}.",
        }
    return {"service": key, **_SERVICE_STATUS[key]}


@mcp.resource("hr://leave-types")
def leave_types() -> str:
    """Reference list of leave types as JSON."""
    return json.dumps(_LEAVE_TYPES, indent=2)


@mcp.prompt()
def it_ticket_triage(issue: str) -> str:
    """Prompt template that helps triage an IT issue before a ticket is filed."""
    return (
        "Triage the following IT issue. Identify the affected system, likely severity "
        "(low/medium/high/critical) and the first three troubleshooting steps. "
        "Do not include any personal data.\n\n"
        f"Issue: {issue}"
    )


def main() -> None:
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    if transport == "stdio":
        mcp.run(transport="stdio")
    elif transport == "sse":
        mcp.run(transport="sse")
    elif transport == "streamable-http":
        mcp.run(transport="streamable-http")
    else:
        raise SystemExit(f"Unsupported MCP_TRANSPORT '{transport}'")


if __name__ == "__main__":
    main()

"""
Public.com portfolio fetcher via the official MCP server (publicdotcom-mcp-server).

Runs the MCP server as a subprocess using uvx and calls its tools via the MCP
client SDK. This is Public.com's officially supported Claude integration pattern.

Tools used:
  - get_portfolio_v2  — holdings, prices, P&L
  - get_account       — buying power, equity
"""

import asyncio
import os
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# ── Trade guardrail ───────────────────────────────────────────────────────────
# Only these tools may ever be called. Any attempt to call a tool outside this
# set raises TradeGuardrailError immediately — no orders will ever be placed.

READONLY_TOOLS = frozenset({
    "check_setup",
    "get_accounts",
    "get_portfolio",
    "get_history",
    "get_quotes",
    "get_instrument",
    "get_all_instruments",
    "get_option_expirations",
    "get_option_chain",
    "get_option_greeks",
})

BLOCKED_TOOLS = frozenset({
    # Order execution — hard block
    "place_order",
    "cancel_order",
    "modify_order",
    "buy",
    "sell",
    "create_order",
    "submit_order",
    "execute_trade",
    # Preflight tools estimate trade impact — blocked out of caution
    "preflight_order",
    "preflight_multileg_order",
    # Order status reads are allowed only if explicitly added to READONLY_TOOLS
    "get_orders",
    "get_order",
})


class TradeGuardrailError(RuntimeError):
    """Raised if any code attempts to call a trade-execution tool."""


def _safe_call(tool_name: str) -> None:
    """Call before every MCP tool invocation. Blocks anything that could trade."""
    if tool_name in BLOCKED_TOOLS:
        raise TradeGuardrailError(
            f"BLOCKED: '{tool_name}' is a trade-execution tool. "
            "This agent is read-only. No buying or selling will occur."
        )
    if tool_name not in READONLY_TOOLS:
        raise TradeGuardrailError(
            f"BLOCKED: '{tool_name}' is not on the approved read-only tool list. "
            "Add it to READONLY_TOOLS explicitly if it is genuinely read-only."
        )


def _uvx_path() -> str:
    """Resolve uvx executable — handles cases where it's not yet on PATH."""
    import shutil
    found = shutil.which("uvx")
    if found:
        return found
    # WinGet installs to this path before shell restart
    winget_path = (
        r"C:\Users\16466\AppData\Local\Microsoft\WinGet\Packages"
        r"\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uvx.exe"
    )
    if os.path.exists(winget_path):
        return winget_path
    raise RuntimeError(
        "uvx not found. Restart your terminal or add uv to PATH. "
        "Install with: winget install --id=astral-sh.uv -e --source winget"
    )


def _server_params() -> StdioServerParameters:
    secret = os.getenv("PUBLIC_COM_SECRET")
    account_id = os.getenv("PUBLIC_COM_ACCOUNT_ID")
    if not secret:
        raise RuntimeError("PUBLIC_COM_SECRET is not set in .env")
    if not account_id:
        raise RuntimeError("PUBLIC_COM_ACCOUNT_ID is not set in .env")
    return StdioServerParameters(
        command=_uvx_path(),
        args=["publicdotcom-mcp-server"],
        env={
            "PUBLIC_COM_SECRET": secret,
            "PUBLIC_COM_ACCOUNT_ID": account_id,
        },
    )


async def _fetch_portfolio_async() -> dict[str, Any]:
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Guardrail check before every call
            _safe_call("get_accounts")
            account_result = await session.call_tool("get_accounts", {})
            account_raw = _extract_text(account_result)

            _safe_call("get_portfolio")
            portfolio_result = await session.call_tool("get_portfolio", {})
            portfolio_raw = _extract_text(portfolio_result)

    return _parse_portfolio(account_raw, portfolio_raw)


def _extract_text(result: Any) -> str:
    if hasattr(result, "content"):
        for block in result.content:
            if hasattr(block, "text"):
                return block.text
    return str(result)


def _parse_portfolio(account_raw: str, portfolio_raw: str) -> dict[str, Any]:
    """
    Parse the Public.com MCP portfolio response.
    Structure: { accountId, buyingPower: {buyingPower}, equity: [{type, value}], positions: [...] }
    """
    import json

    try:
        data = json.loads(portfolio_raw)
    except (json.JSONDecodeError, ValueError):
        return {
            "total_value": 0.0, "buying_power": 0.0, "holdings": [],
            "_raw_portfolio": portfolio_raw, "_raw_account": account_raw,
        }

    # Buying power
    bp_obj = data.get("buyingPower", {})
    buying_power = float(bp_obj.get("buyingPower", 0))

    # Total equity = sum all equity types
    equity_list = data.get("equity", [])
    total_value = sum(float(e.get("value", 0)) for e in equity_list)

    # Positions
    holdings = []
    for pos in data.get("positions", []):
        instrument = pos.get("instrument", {})
        ticker = str(instrument.get("symbol", "")).upper()
        if not ticker:
            continue

        asset_type = instrument.get("type", "EQUITY")
        shares = float(pos.get("quantity", 0))
        market_value = float(pos.get("currentValue", 0))
        weight = float(pos.get("percentOfPortfolio", 0))

        last_price_obj = pos.get("lastPrice", {})
        current_price = float(last_price_obj.get("lastPrice", 0))

        cost_basis = pos.get("costBasis", {})
        avg_cost = float(cost_basis.get("unitCost", 0))
        unrealized_pnl = float(cost_basis.get("gainValue", 0))
        unrealized_pnl_pct = float(cost_basis.get("gainPercentage", 0))

        daily_gain = pos.get("positionDailyGain", {})
        day_change_pct = float(daily_gain.get("gainPercentage", 0))

        holdings.append({
            "ticker": ticker,
            "name": instrument.get("name", ticker),
            "asset_type": asset_type,
            "shares": shares,
            "current_price": current_price,
            "avg_cost": avg_cost,
            "market_value": market_value,
            "unrealized_pnl": unrealized_pnl,
            "unrealized_pnl_pct": round(unrealized_pnl_pct, 2),
            "day_change_pct": round(day_change_pct, 2),
            "portfolio_weight_pct": round(weight, 2),
        })

    holdings.sort(key=lambda h: h["portfolio_weight_pct"], reverse=True)

    return {
        "total_value": round(total_value, 2),
        "buying_power": round(buying_power, 2),
        "equity_breakdown": {e["type"]: float(e["value"]) for e in equity_list},
        "holdings": holdings,
        "_raw_portfolio": portfolio_raw,
        "_raw_account": account_raw,
    }


def get_portfolio() -> dict[str, Any]:
    """Synchronous wrapper — runs the async MCP client in a new event loop."""
    return asyncio.run(_fetch_portfolio_async())

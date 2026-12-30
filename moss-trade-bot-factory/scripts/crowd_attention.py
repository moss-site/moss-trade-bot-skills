#!/usr/bin/env python3
"""Show how much a bot's asset was discussed over the last days (AssetFeed).

Optional context for the user. It is not part of the composite signal, the
backtest or the upload payload, and it is not a trading signal.

Needs the ASSETFEED_API_KEY environment variable. It asks for 7 days;
ASSETFEED_DAYS takes a longer window if the key allows it.
API reference: https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=moss-trade-bot-skills
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

from core.local_costs import normalize_coin

API_BASE = "https://api.assetfeed.com/api/v2/"
DAYS = 7
# The windows the API accepts from 7 days up.
WINDOWS = (7, 14, 30, 90, 180, 365)
TIMEOUT_SEC = 20

# xyz HIP-3 markets that are US-listed shares or an ETF. Indices, commodities and
# the other builder markets are left out rather than guessed.
XYZ_STOCKS = frozenset({
    "AAPL", "AMD", "AVGO", "COIN", "CRCL", "CRWV", "GOOGL", "INTC", "META",
    "MRVL", "MSFT", "MSTR", "MU", "NBIS", "NVDA", "ORCL", "SNDK", "TSLA", "TSM",
})
XYZ_ETFS = frozenset({"DRAM"})


class AttentionError(Exception):
    pass


class Refused(AttentionError):
    """The key, the window or the request limit: asking again would not help."""


def _days() -> int:
    setting = os.environ.get("ASSETFEED_DAYS", "").strip()
    return int(setting) if setting.isdigit() and int(setting) in WINDOWS else DAYS


def _refusal(status: int):
    if status == 401:
        return "AssetFeed rejected the API key (HTTP 401). Check ASSETFEED_API_KEY."
    if status == 403 and _days() > DAYS:
        return f"AssetFeed did not allow {_days()} days with this key (HTTP 403). Lower ASSETFEED_DAYS."
    if status == 403:
        return "AssetFeed refused the request (HTTP 403). Check ASSETFEED_API_KEY."
    if status == 429:
        return "AssetFeed request limit reached (HTTP 429). Try again later."
    return None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Keep the API key from being forwarded to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open_url(request, timeout):
    return urllib.request.build_opener(NoRedirect).open(request, timeout=timeout)


def _get(endpoint: str, params: dict, key: str, open_url) -> object:
    request = urllib.request.Request(
        API_BASE + endpoint + "?" + urllib.parse.urlencode(params),
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": "moss-trade-bot-factory",
        },
    )
    try:
        with open_url(request, TIMEOUT_SEC) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        refusal = _refusal(exc.code)
        if refusal:
            raise Refused(refusal) from None
        try:
            message = json.load(exc)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = exc.reason
        raise AttentionError(f"AssetFeed returned {exc.code}: {message}") from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise AttentionError(f"Could not read from AssetFeed: {getattr(exc, 'reason', exc)}") from None
    if not isinstance(payload, dict) or not payload.get("success"):
        raise AttentionError("AssetFeed returned an unexpected response")
    return payload.get("data")


def resolve_asset(symbol: str, key: str, open_url) -> dict:
    """Map a Moss symbol such as BTC/USDC or xyz:NVDA to an AssetFeed asset."""
    coin = normalize_coin(symbol)
    builder, _, base = coin.rpartition(":")
    if builder:
        for asset_class, members in (("stock", XYZ_STOCKS), ("etf", XYZ_ETFS)):
            if builder == "xyz" and base in members:
                return {"class": asset_class, "identifier": base, "name": base}
        raise AttentionError(f"{coin} is not covered by this script")

    rows = _get("search_cryptos", {"query": base}, key, open_url) or []
    matches = [row for row in rows if str(row.get("symbol", "")).upper() == base]
    if not matches:
        raise AttentionError(f"No coin with ticker {base} on AssetFeed")
    # The search returns the highest ranked coin first.
    best = matches[0]
    return {"class": "crypto", "identifier": best["symbol"], "name": best["name"]}


def fetch_series(asset: dict, kind: str, key: str, open_url) -> dict:
    """Return {date: value}. A null value stays None: it is not a zero."""
    data = _get(
        "get_chart_data",
        {"class": asset["class"], "identifier": asset["identifier"], "kind": kind, "days": _days()},
        key,
        open_url,
    )
    return {point["date"]: point["value"] for point in (data or {}).get("series", [])}


def _average(values: list):
    known = [value for value in values if value is not None]
    return (round(sum(known) / len(known)) if known else None), len(known)


def build_report(symbol: str, key: str, open_url) -> dict:
    asset = resolve_asset(symbol, key, open_url)
    series, errors = {}, []
    for label, kind in (("mentions", "mentions"), ("sentiment", "index")):
        try:
            series[label] = fetch_series(asset, kind, key, open_url)
        except Refused:
            raise
        except AttentionError as exc:
            series[label] = {}
            errors.append(f"{label}: {exc}")

    dates = sorted(set(series["mentions"]) | set(series["sentiment"]))
    if not dates:
        raise AttentionError("; ".join(errors) or "AssetFeed returned no data for this asset")

    daily = [
        {"date": day, "mentions": series["mentions"].get(day), "sentiment": series["sentiment"].get(day)}
        for day in dates
    ]
    mentions_avg, mentions_days = _average([row["mentions"] for row in daily])
    sentiment_avg, sentiment_days = _average([row["sentiment"] for row in daily])
    return {
        "asset": asset,
        "from": dates[0],
        "to": dates[-1],
        "daily": daily,
        "mentions_avg": mentions_avg,
        "mentions_days": mentions_days,
        "sentiment_avg": sentiment_avg,
        "sentiment_days": sentiment_days,
        "errors": errors,
    }


def _cell(value) -> str:
    return "no data" if value is None else str(value)


def format_report(report: dict) -> str:
    asset, total = report["asset"], len(report["daily"])
    lines = [
        f"Crowd attention: {asset['name']} ({asset['class']}), {report['from']} to {report['to']} (UTC)",
        "",
        f"{'date':<12}{'mentions':>10}{'sentiment':>11}",
    ]
    lines += [
        f"{row['date']:<12}{_cell(row['mentions']):>10}{_cell(row['sentiment']):>11}"
        for row in report["daily"]
    ]
    lines.append("")
    for label, title in (("mentions", "Mentions per day, average"), ("sentiment", "Sentiment average")):
        average = report[f"{label}_avg"]
        suffix = "no data" if average is None else f"{average} ({report[f'{label}_days']} of {total} days)"
        lines.append(f"{title}: {suffix}")
    lines += report["errors"]
    lines += [
        "",
        "Sentiment runs from 0 (very bearish) to 100 (very bullish).",
        "Context only: not a trading signal and not used by the backtest. Source: AssetFeed.",
    ]
    return "\n".join(lines)


def main(argv=None, open_url=_open_url) -> int:
    parser = argparse.ArgumentParser(description="Recent crowd attention for a Moss symbol (AssetFeed).")
    parser.add_argument("--symbol", required=True, help="for example BTC/USDC or xyz:NVDA")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)

    key = os.environ.get("ASSETFEED_API_KEY", "").strip()
    if not key:
        print("Set ASSETFEED_API_KEY to use this script (https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=moss-trade-bot-skills).", file=sys.stderr)
        return 1
    try:
        report = build_report(args.symbol, key, open_url)
    except AttentionError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())

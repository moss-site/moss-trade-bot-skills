from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import crowd_attention

# Seven days that end the day before yesterday. All numbers are invented.
DAYS = [(date.today() - timedelta(days=offset)).isoformat() for offset in range(8, 1, -1)]
MENTIONS = [100, 200, 300, 400, 500, 600, 700]
INDEX = [40, 50, 60, 70, 30, 45, 55]


def chart(kind, values):
    return {
        "success": True,
        "data": {
            "kind": kind,
            "days": 7,
            "series": [{"date": d, "value": v} for d, v in zip(DAYS, values)],
        },
        "meta": None,
    }


def coins(*rows):
    return {
        "success": True,
        "data": [
            {"symbol": symbol, "name": name}
            for symbol, name in rows
        ],
    }


BITCOIN = coins(("WBTC", "Wrapped"), ("BTC", "Bitcoin"))


class FakeApi:
    def __init__(self, search=BITCOIN, mentions=None, index=None):
        self.requests = []
        self.replies = {
            "search_cryptos": search,
            "mentions": chart("mentions", MENTIONS) if mentions is None else mentions,
            "index": chart("index", INDEX) if index is None else index,
        }

    def __call__(self, request, timeout):
        self.requests.append(request)
        url = urllib.parse.urlsplit(request.full_url)
        query = dict(urllib.parse.parse_qsl(url.query))
        endpoint = url.path.rsplit("/", 1)[-1]
        reply = self.replies[query.get("kind", endpoint)]
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode("utf-8"))

    def queries(self):
        return [
            dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(r.full_url).query))
            for r in self.requests
        ]


def http_error(status, code, message):
    body = json.dumps({"success": False, "error": {"code": code, "message": message}})
    return urllib.error.HTTPError(
        "https://api.assetfeed.com", status, message, {}, io.BytesIO(body.encode("utf-8"))
    )


def run(argv, api, key="test-key", days=None):
    out, err = io.StringIO(), io.StringIO()
    env = {"ASSETFEED_API_KEY": key} if key else {}
    if days is not None:
        env["ASSETFEED_DAYS"] = days
    with mock.patch.dict("os.environ", env, clear=True), redirect_stdout(out), redirect_stderr(err):
        code = crowd_attention.main(argv, open_url=api)
    return code, out.getvalue(), err.getvalue()


class CrowdAttentionTest(unittest.TestCase):
    def test_crypto_report_over_seven_days(self):
        api = FakeApi()
        code, out, _ = run(["--symbol", "BTC/USDC", "--json"], api)
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["asset"], {"class": "crypto", "identifier": "BTC", "name": "Bitcoin"})
        self.assertEqual((report["from"], report["to"]), (DAYS[0], DAYS[-1]))
        self.assertEqual(report["mentions_avg"], 400)
        self.assertEqual(report["mentions_days"], 7)
        self.assertEqual(report["sentiment_avg"], 50)
        self.assertEqual(len(report["daily"]), 7)

    def test_requests_ask_for_seven_days_with_bearer_key(self):
        api = FakeApi()
        run(["--symbol", "BTC"], api)
        self.assertEqual(
            api.queries(),
            [
                {"query": "BTC"},
                {"class": "crypto", "identifier": "BTC", "kind": "mentions", "days": "7"},
                {"class": "crypto", "identifier": "BTC", "kind": "index", "days": "7"},
            ],
        )
        for request in api.requests:
            self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
            self.assertTrue(request.full_url.startswith("https://api.assetfeed.com/api/v2/"))

    def test_null_days_are_not_zero(self):
        api = FakeApi(index=chart("index", [40, 50, 60, None, 30, 45, None]))
        code, out, _ = run(["--symbol", "BTC", "--json"], api)
        report = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(report["sentiment_days"], 5)
        self.assertEqual(report["sentiment_avg"], 45)
        self.assertIsNone(report["daily"][-1]["sentiment"])
        _, text, _ = run(["--symbol", "BTC"], api)
        last_row = next(line for line in text.splitlines() if line.startswith(DAYS[-1]))
        self.assertIn("no data", last_row)
        self.assertIn("5 of 7 days", text)

    def test_all_null_sentiment_has_no_average(self):
        api = FakeApi(index=chart("index", [None] * 7))
        _, out, _ = run(["--symbol", "BTC"], api)
        self.assertIn("Sentiment average: no data", out)

    def test_text_report_is_labelled_as_context(self):
        _, out, _ = run(["--symbol", "BTC"], FakeApi())
        self.assertIn("Bitcoin", out)
        self.assertIn("not a trading signal", out)
        self.assertIn("400 (7 of 7 days)", out)

    def test_us_stock_perp_uses_stock_class_without_coin_search(self):
        api = FakeApi()
        code, _, _ = run(["--symbol", "xyz:NVDA"], api)
        self.assertEqual(code, 0)
        self.assertEqual({q["class"] for q in api.queries()}, {"stock"})
        self.assertEqual({q["identifier"] for q in api.queries()}, {"NVDA"})

    def test_memory_etf_uses_etf_class(self):
        api = FakeApi()
        run(["--symbol", "DRAM/USDC"], api)
        self.assertEqual({q["class"] for q in api.queries()}, {"etf"})

    def test_unmapped_builder_markets_make_no_request(self):
        for symbol in ("SP500", "GOLD", "CXMT", "PAPER"):
            with self.subTest(symbol=symbol):
                api = FakeApi()
                code, _, err = run(["--symbol", symbol], api)
                self.assertEqual((code, api.requests), (1, []))
                self.assertIn("not covered", err)

    def test_unknown_coin(self):
        api = FakeApi(search=coins(("BTCX", "Other")))
        code, _, err = run(["--symbol", "BTC"], api)
        self.assertEqual(code, 1)
        self.assertEqual(len(api.requests), 1)
        self.assertIn("No coin with ticker BTC", err)

    def test_missing_key_makes_no_request(self):
        api = FakeApi()
        code, _, err = run(["--symbol", "BTC"], api, key=None)
        self.assertEqual((code, api.requests), (1, []))
        self.assertIn("ASSETFEED_API_KEY", err)

    def test_one_series_without_data_keeps_the_other(self):
        api = FakeApi(index=http_error(422, "no_data", "No index for this asset."))
        code, out, _ = run(["--symbol", "BTC"], api)
        self.assertEqual(code, 0)
        self.assertIn("No index for this asset.", out)
        self.assertIn("400 (7 of 7 days)", out)

    def test_api_error_is_reported_without_the_key(self):
        api = FakeApi(search=http_error(401, "unauthorized", "Invalid API key."))
        code, _, err = run(["--symbol", "BTC"], api)
        self.assertEqual(code, 1)
        self.assertIn("401", err)
        self.assertIn("Check ASSETFEED_API_KEY", err)
        self.assertNotIn("test-key", err)

    def test_longer_window_is_used_only_when_the_api_has_it(self):
        for setting, days in (("30", "30"), ("10", "7"), ("abc", "7")):
            api = FakeApi()
            run(["--symbol", "BTC"], api, days=setting)
            self.assertEqual({q["days"] for q in api.queries() if "days" in q}, {days})

    def test_refusal_says_what_to_do_and_stops_asking(self):
        for status, setting, words in (
            (401, "7", "rejected the API key (HTTP 401). Check ASSETFEED_API_KEY"),
            (403, "90", "did not allow 90 days with this key (HTTP 403). Lower ASSETFEED_DAYS"),
            (403, "7", "refused the request (HTTP 403). Check ASSETFEED_API_KEY"),
            (429, "7", "request limit reached (HTTP 429)"),
        ):
            api = FakeApi(mentions=http_error(status, "x", "Server text."))
            code, _, err = run(["--symbol", "BTC"], api, days=setting)
            self.assertEqual(code, 1)
            self.assertIn(words, err)
            self.assertNotIn("Server text.", err)
            self.assertEqual(len(api.requests), 2)

    def test_network_error(self):
        api = FakeApi(search=urllib.error.URLError("offline"))
        code, _, err = run(["--symbol", "BTC"], api)
        self.assertEqual(code, 1)
        self.assertIn("offline", err)

    def test_redirects_are_not_followed(self):
        handler = crowd_attention.NoRedirect()
        self.assertIsNone(handler.redirect_request(None, None, 302, "Found", {}, "https://example.com"))


if __name__ == "__main__":
    unittest.main()

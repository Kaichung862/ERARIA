import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests


class SECEdgarClient:
    """
    SEC EDGAR REST API client for ERARIA (WBS 1.1).
    Implements SEC Fair Access headers, rate limiting, local JSON caching,
    US-GAAP tag alias resolution, and structured missing-metric fallbacks.
    """

    BASE_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
    BASE_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

    # Pre-mapped prototype CIKs (zero-padded to 10 digits)
    PROTOTYPE_CIKS = {
        "WMT": "0000104169",  # Walmart Inc. (Fiscal Year End: Jan 31)
        "TGT": "0000027419",  # Target Corp. (52/53-week FY End: Saturday nearest Jan 31)
    }

    # Canonical financial metric -> ordered US-GAAP XBRL tag candidates
    METRIC_TAG_MAP: Dict[str, List[str]] = {
        "revenue": [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
        ],
        "cost_of_revenue": [
            "CostOfGoodsAndServicesSold",
            "CostOfRevenue",
            "CostOfGoodsSold",
        ],
        "gross_profit": [
            "GrossProfit",
        ],
        "operating_income": [
            "OperatingIncomeLoss",
        ],
        "net_income": [
            "NetIncomeLoss",
        ],
        "inventory": [
            "InventoryNet",
            "InventoryFinishedGoods",
        ],
        "current_assets": [
            "AssetsCurrent",
        ],
        "current_liabilities": [
            "LiabilitiesCurrent",
        ],
        "total_assets": [
            "Assets",
        ],
        # Metrics typically disclosed in Item 7 MD&A / Item 1A rather than standalone XBRL tags
        "retail_shrink": [],
        "inventory_shrinkage": [],
    }

    # Suggested RAG query terms when an XBRL tag is unavailable
    RAG_FALLBACK_QUERIES: Dict[str, List[str]] = {
        "retail_shrink": ["inventory shrink", "theft", "shortage", "gross margin rate"],
        "inventory_shrinkage": ["inventory shrink", "theft", "shortage", "merchandise"],
    }

    def __init__(
        self,
        user_agent: str = "UGA-MSBA-ERARIA-GroupB3 kaichung862@gmail.com",
        cache_dir: str = "data/sec_cache",
        max_requests_per_sec: float = 8.0,
    ):
        self.headers = {
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        }
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = 1.0 / max_requests_per_sec
        self._last_request_ts = 0.0

    def _rate_limited_get(self, url: str) -> Dict[str, Any]:
        """Enforces SEC Fair Access rate limit (max 10 req/sec) before GET."""
        elapsed = time.time() - self._last_request_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

        response = requests.get(url, headers=self.headers, timeout=30)
        self._last_request_ts = time.time()
        response.raise_for_status()
        return response.json()

    def get_cik(self, ticker: str) -> str:
        """Resolves a stock ticker to a zero-padded 10-digit SEC CIK string."""
        symbol = ticker.strip().upper()
        if symbol in self.PROTOTYPE_CIKS:
            return self.PROTOTYPE_CIKS[symbol]

        tickers_cache = self.cache_dir / "company_tickers.json"
        if tickers_cache.exists():
            data = json.loads(tickers_cache.read_text(encoding="utf-8"))
        else:
            data = self._rate_limited_get(self.COMPANY_TICKERS_URL)
            tickers_cache.write_text(json.dumps(data), encoding="utf-8")

        for entry in data.values():
            if entry.get("ticker", "").upper() == symbol:
                return str(entry["cik_str"]).zfill(10)

        raise ValueError(f"Ticker '{ticker}' not found in SEC company tickers registry.")

    def fetch_submissions(self, ticker: str, force_refresh: bool = False) -> Dict[str, Any]:
        """Fetches entity metadata and recent 10-K/10-Q/8-K filing index."""
        symbol = ticker.strip().upper()
        cik = self.get_cik(symbol)
        cache_path = self.cache_dir / f"{symbol}_submissions.json"

        if cache_path.exists() and not force_refresh:
            return json.loads(cache_path.read_text(encoding="utf-8"))

        url = self.BASE_SUBMISSIONS_URL.format(cik=cik)
        payload = self._rate_limited_get(url)
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def fetch_company_facts(self, ticker: str, force_refresh: bool = False) -> Dict[str, Any]:
        """Fetches full US-GAAP XBRL company facts JSON (with local caching)."""
        symbol = ticker.strip().upper()
        cik = self.get_cik(symbol)
        cache_path = self.cache_dir / f"{symbol}_companyfacts.json"

        if cache_path.exists() and not force_refresh:
            return json.loads(cache_path.read_text(encoding="utf-8"))

        url = self.BASE_COMPANY_FACTS_URL.format(cik=cik)
        payload = self._rate_limited_get(url)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def get_recent_filings(
        self,
        ticker: str,
        forms: tuple = ("10-K", "10-Q"),
        limit: int = 5,
        force_refresh: bool = False,
    ) -> List[Dict[str, str]]:
        """Extracts direct SEC document URLs for recent 10-K / 10-Q filings (feeds WBS 1.3)."""
        submissions = self.fetch_submissions(ticker, force_refresh=force_refresh)
        cik_int = str(int(self.get_cik(ticker)))  # SEC archive paths strip leading zeros
        recent = submissions.get("filings", {}).get("recent", {})

        results = []
        for idx, form in enumerate(recent.get("form", [])):
            if form in forms:
                accn = recent["accessionNumber"][idx]
                accn_no_hyphens = accn.replace("-", "")
                primary_doc = recent["primaryDocument"][idx]
                doc_url = (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{cik_int}/{accn_no_hyphens}/{primary_doc}"
                )
                results.append(
                    {
                        "ticker": ticker.strip().upper(),
                        "form": form,
                        "filing_date": recent["filingDate"][idx],
                        "report_date": recent["reportDate"][idx],
                        "accession_number": accn,
                        "document_url": doc_url,
                    }
                )
                if len(results) >= limit:
                    break
        return results

    def get_metric_series(
        self,
        ticker: str,
        metric_name: str,
        forms: tuple = ("10-K", "10-Q"),
        unit: str = "USD",
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        Extracts historical XBRL observations for a canonical metric, preserving
        fiscal metadata (end, fy, fp, form) for comparability checks.
        If the metric is omitted from XBRL, returns an explicit routing fallback
        flag for the LangGraph router and Qualitative RAG pipeline.
        """
        symbol = ticker.strip().upper()
        key = metric_name.strip().lower()
        candidate_tags = self.METRIC_TAG_MAP.get(key, [metric_name])

        if not candidate_tags:
            return self._build_missing_metric_response(symbol, metric_name, reason="Non-XBRL narrative metric")

        facts_payload = self.fetch_company_facts(symbol, force_refresh=force_refresh)
        us_gaap = facts_payload.get("facts", {}).get("us-gaap", {})

        for tag in candidate_tags:
            if tag in us_gaap:
                units_dict = us_gaap[tag].get("units", {})
                observations = units_dict.get(unit, [])
                filtered = [
                    {
                        "val": item.get("val"),
                        "start": item.get("start"),
                        "end": item.get("end"),
                        "fy": item.get("fy"),
                        "fp": item.get("fp"),
                        "form": item.get("form"),
                        "filed": item.get("filed"),
                        "accn": item.get("accn"),
                    }
                    for item in observations
                    if item.get("form") in forms
                ]
                # Sort chronologically by period end date and filing date
                filtered.sort(key=lambda x: (x["end"] or "", x["filed"] or ""))

                if filtered:
                    return {
                        "status": "OK",
                        "ticker": symbol,
                        "cik": self.get_cik(symbol),
                        "entity_name": facts_payload.get("entityName"),
                        "requested_metric": metric_name,
                        "resolved_xbrl_tag": tag,
                        "unit": unit,
                        "observations": filtered,
                    }

        return self._build_missing_metric_response(
            symbol,
            metric_name,
            reason=f"No XBRL observations found across candidate tags: {candidate_tags}",
        )

    def _build_missing_metric_response(
        self, ticker: str, metric_name: str, reason: str
    ) -> Dict[str, Any]:
        """Structured missing-metric payload preventing LLM guessing and triggering RAG."""
        key = metric_name.strip().lower()
        return {
            "status": "Metric Unavailable in XBRL — Route to Qualitative RAG",
            "routing_hint": "qualitative_rag",
            "ticker": ticker,
            "requested_metric": metric_name,
            "reason": reason,
            "rag_search_terms": self.RAG_FALLBACK_QUERIES.get(key, [metric_name]),
            "observations": [],
        }
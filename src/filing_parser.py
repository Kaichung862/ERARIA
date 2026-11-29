import re
import time
from pathlib import Path
from typing import Dict, List, Optional
import requests
from bs4 import BeautifulSoup
from src.sec_edgar_client import SECEdgarClient


class Filing10KParser:
    """
    Downloads, caches, and parses SEC Form 10-K HTML filings to isolate
    Item 1A (Risk Factors) and Item 7 (MD&A) narrative text (WBS 1.3).
    """

    def __init__(
        self,
        edgar_client: Optional[SECEdgarClient] = None,
        html_cache_dir: str = "data/sec_cache/filings_html",
    ):
        self.client = edgar_client or SECEdgarClient()
        self.html_cache_dir = Path(html_cache_dir)
        self.html_cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_filing_html(
        self, ticker: str, form: str = "10-K", force_refresh: bool = False
    ) -> Dict[str, str]:
        """Fetches the latest 10-K HTML document and caches it on disk."""
        symbol = ticker.strip().upper()
        filings = self.client.get_recent_filings(
            symbol, forms=(form,), limit=1, force_refresh=force_refresh
        )
        if not filings:
            raise ValueError(f"No {form} filings found for {symbol}")

        meta = filings[0]
        period_end = meta["report_date"]
        cache_path = self.html_cache_dir / f"{symbol}_{form}_{period_end}.html"

        if cache_path.exists() and not force_refresh:
            html_text = cache_path.read_text(encoding="utf-8", errors="ignore")
        else:
            time.sleep(0.2)  # Respect SEC Fair Access rate limits
            resp = requests.get(
                meta["document_url"], headers=self.client.headers, timeout=60
            )
            resp.raise_for_status()
            html_text = resp.text
            cache_path.write_text(html_text, encoding="utf-8")

        return {
            "ticker": symbol,
            "form": form,
            "filing_date": meta["filing_date"],
            "period_end": period_end,
            "accession_number": meta["accession_number"],
            "document_url": meta["document_url"],
            "html": html_text,
        }

    def _html_to_clean_text(self, html_text: str) -> str:
        """Strips hidden inline-XBRL header tags and normalizes whitespace."""
        soup = BeautifulSoup(html_text, "lxml")

        # Remove hidden inline XBRL metadata blocks and scripts/styles
        for tag in soup(["script", "style", "ix:header", "ix:hidden"]):
            tag.decompose()
        for hidden_div in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
            hidden_div.decompose()

        raw_text = soup.get_text(separator="\n")
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines()]
        lines = [line for line in lines if line]
        return "\n".join(lines)

    def _extract_section_between(
        self, clean_text: str, start_pattern: str, end_pattern: str
    ) -> str:
        """
        Finds the main body occurrence of a 10-K section header (skipping the
        Table of Contents match near the top of the document) and slices until
        the next Item header.
        """
        starts = list(re.finditer(start_pattern, clean_text, flags=re.IGNORECASE | re.MULTILINE))
        if not starts:
            return ""

        # Skip TOC entries (usually appear in the first ~15,000 characters)
        body_starts = [m for m in starts if m.start() > 15000]
        start_match = body_starts[0] if body_starts else starts[-1]
        start_idx = start_match.start()

        ends = list(
            re.finditer(end_pattern, clean_text[start_idx + 200 :], flags=re.IGNORECASE | re.MULTILINE)
        )
        if ends:
            end_idx = start_idx + 200 + ends[0].start()
            return clean_text[start_idx:end_idx].strip()

        return clean_text[start_idx : start_idx + 120000].strip()

    def extract_key_sections(
        self, ticker: str, force_refresh: bool = False
    ) -> Dict[str, any]:
        """Extracts Item 1A (Risk Factors) and Item 7 (MD&A) for a ticker's latest 10-K."""
        filing = self.fetch_filing_html(ticker, form="10-K", force_refresh=force_refresh)
        clean_text = self._html_to_clean_text(filing["html"])

        item_1a = self._extract_section_between(
            clean_text,
            start_pattern=r"^Item\s+1A\.?\s+Risk\s+Factors",
            end_pattern=r"^Item\s+1B\.?\s+Unresolved\s+Staff\s+Comments",
        )
        item_7 = self._extract_section_between(
            clean_text,
            start_pattern=r"^Item\s+7\.?\s+Management[’']?s\s+Discussion\s+and\s+Analysis",
            end_pattern=r"^Item\s+7A\.?\s+Quantitative\s+and\s+Qualitative\s+Disclosures",
        )

        return {
            "ticker": filing["ticker"],
            "form": filing["form"],
            "filing_date": filing["filing_date"],
            "period_end": filing["period_end"],
            "accession_number": filing["accession_number"],
            "document_url": filing["document_url"],
            "sections": {
                "Item 1A": item_1a,
                "Item 7": item_7,
            },
        }
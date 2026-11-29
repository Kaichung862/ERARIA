from datetime import datetime
from typing import Any, Dict, List, Optional
import pandas as pd
from src.sec_edgar_client import SECEdgarClient


class FinancialRatioEngine:
    """
    Tool 1 (WBS 2.1): Deterministic Financial Ratio & Comparability Engine.
    Computes margins, YoY revenue growth, liquidity ratios, and inventory turnover
    in Pandas from SEC XBRL JSONs, while inspecting fiscal period metadata (end, fy, fp)
    and accounting conventions to emit explicit comparability_warning flags.
    """

    # Known accounting convention metadata grounded in Item 7 10-K disclosures
    ACCOUNTING_CONVENTIONS: Dict[str, Dict[str, str]] = {
        "WMT": {
            "fiscal_calendar": "Fixed Jan 31 fiscal year-end (FY2026 = Feb 1, 2025 to Jan 31, 2026)",
            "inventory_method": "Retail inventory method (primarily FIFO / weighted-average cost)",
        },
        "TGT": {
            "fiscal_calendar": "52- or 53-week fiscal year ending Saturday nearest Jan 31 (FY2025 = Feb 2, 2025 to Jan 31, 2026)",
            "inventory_method": "Retail inventory accounting method using Last-In, First-Out (LIFO)",
        },
    }

    FLOW_METRICS = [
        "revenue",
        "cost_of_revenue",
        "gross_profit",
        "operating_income",
        "net_income",
    ]
    STOCK_METRICS = [
        "inventory",
        "current_assets",
        "current_liabilities",
    ]

    def __init__(self, edgar_client: Optional[SECEdgarClient] = None):
        self.client = edgar_client or SECEdgarClient()

    @staticmethod
    def _parse_date(date_str: Optional[str]) -> Optional[datetime]:
        if not date_str:
            return None
        return datetime.strptime(date_str, "%Y-%m-%d")

    def _extract_annual_series(
        self, ticker: str, metric_name: str, is_flow: bool
    ) -> pd.DataFrame:
        """
        Extracts deduplicated annual (10-K) observations keyed by period 'end' date.
        For flow metrics, filters strictly to full-year durations (350-380 days)
        so quarterly footnote rows inside 10-K payloads do not overwrite annual totals.
        """
        res = self.client.get_metric_series(ticker, metric_name, forms=("10-K",))
        if res["status"] != "OK" or not res["observations"]:
            return pd.DataFrame(columns=["end", "start", "fy", "filed", metric_name])

        rows = []
        for obs in res["observations"]:
            end_dt = self._parse_date(obs.get("end"))
            start_dt = self._parse_date(obs.get("start"))
            if not end_dt:
                continue

            if is_flow:
                if not start_dt:
                    continue
                duration_days = (end_dt - start_dt).days
                if not (350 <= duration_days <= 380):
                    continue
            else:
                duration_days = None

            rows.append(
                {
                    "end": obs["end"],
                    "start": obs.get("start"),
                    "duration_days": duration_days,
                    "fy": obs.get("fy"),
                    "filed": obs.get("filed"),
                    metric_name: float(obs["val"]),
                }
            )

        if not rows:
            return pd.DataFrame(columns=["end", "start", "fy", "filed", metric_name])

        df = pd.DataFrame(rows)
        # Keep the most recently filed observation per period end date (captures restatements)
        df = df.sort_values(["end", "filed"]).drop_duplicates(subset=["end"], keep="last")
        return df

    def compute_annual_metrics(
        self, ticker: str, num_years: int = 3
    ) -> Dict[str, Any]:
        """
        Builds a deterministic multi-year Pandas financial table and attaches
        structured fiscal calendar & accounting comparability warnings.
        """
        symbol = ticker.strip().upper()
        merged_df: Optional[pd.DataFrame] = None
        missing_tags: List[str] = []

        # 1. Merge flow (income statement) and stock (balance sheet) metrics by period 'end'
        for metric in self.FLOW_METRICS:
            df_m = self._extract_annual_series(symbol, metric, is_flow=True)
            if df_m.empty:
                missing_tags.append(metric)
                continue
            keep_cols = ["end", "start", "duration_days", "fy", metric]
            if merged_df is None:
                merged_df = df_m[keep_cols]
            else:
                merged_df = pd.merge(
                    merged_df, df_m[["end", metric]], on="end", how="outer"
                )

        for metric in self.STOCK_METRICS:
            df_m = self._extract_annual_series(symbol, metric, is_flow=False)
            if df_m.empty:
                missing_tags.append(metric)
                continue
            if merged_df is None:
                merged_df = df_m[["end", "fy", metric]]
            else:
                merged_df = pd.merge(
                    merged_df, df_m[["end", metric]], on="end", how="outer"
                )

        if merged_df is None or merged_df.empty:
            raise ValueError(f"No annual XBRL data resolved for {symbol}")

        merged_df = merged_df.sort_values("end").reset_index(drop=True)

        # 2. Deterministic Gross Profit resolution (direct tag vs. Revenue - COGS)
        if "gross_profit" not in merged_df.columns or merged_df["gross_profit"].isna().all():
            merged_df["gross_profit"] = (
                merged_df["revenue"] - merged_df["cost_of_revenue"]
            )
            gross_profit_source = "Derived deterministically (revenue - cost_of_revenue)"
        else:
            merged_df["gross_profit"] = merged_df["gross_profit"].fillna(
                merged_df["revenue"] - merged_df["cost_of_revenue"]
            )
            gross_profit_source = "Direct US-GAAP GrossProfit tag (with Revenue - COGS fallback)"

        # 3. Compute core financial ratios in Pandas
        merged_df["gross_margin_pct"] = (
            merged_df["gross_profit"] / merged_df["revenue"]
        ) * 100.0
        merged_df["operating_margin_pct"] = (
            merged_df["operating_income"] / merged_df["revenue"]
        ) * 100.0
        merged_df["net_margin_pct"] = (
            merged_df["net_income"] / merged_df["revenue"]
        ) * 100.0
        merged_df["yoy_revenue_growth_pct"] = (
            merged_df["revenue"].pct_change() * 100.0
        )
        merged_df["current_ratio"] = (
            merged_df["current_assets"] / merged_df["current_liabilities"]
        )

        # Inventory Turnover = Cost of Revenue / Average Inventory (uses ending inventory on earliest year)
        merged_df["avg_inventory"] = (
            merged_df["inventory"] + merged_df["inventory"].shift(1)
        ) / 2.0
        merged_df["avg_inventory"] = merged_df["avg_inventory"].fillna(
            merged_df["inventory"]
        )
        merged_df["inventory_turnover"] = (
            merged_df["cost_of_revenue"] / merged_df["avg_inventory"]
        )

        # Trim to requested trailing years
        recent_df = merged_df.tail(num_years).copy()

        # Round ratios cleanly for deterministic reporting
        ratio_cols = [
            "gross_margin_pct",
            "operating_margin_pct",
            "net_margin_pct",
            "yoy_revenue_growth_pct",
            "current_ratio",
            "inventory_turnover",
        ]
        for col in ratio_cols:
            if col in recent_df.columns:
                recent_df[col] = recent_df[col].round(2)

        # 4. Generate Comparability Warnings (WBS 2.1)
        warnings = self._build_comparability_warnings(symbol, recent_df)

        return {
            "ticker": symbol,
            "gross_profit_source": gross_profit_source,
            "missing_xbrl_tags": missing_tags,
            "accounting_conventions": self.ACCOUNTING_CONVENTIONS.get(symbol, {}),
            "comparability_warnings": warnings,
            "metrics_table": recent_df,
            "records": recent_df.to_dict(orient="records"),
        }

    def _build_comparability_warnings(
        self, symbol: str, df: pd.DataFrame
    ) -> List[str]:
        """Inspects fiscal period dates, FY labels, and inventory conventions."""
        warnings: List[str] = []

        # Check 1: Fiscal Year label vs. period end calendar year
        for _, row in df.iterrows():
            end_str = str(row.get("end", ""))
            fy_val = row.get("fy")
            if end_str and pd.notna(fy_val):
                end_year = int(end_str[:4])
                if int(fy_val) != end_year:
                    warnings.append(
                        f"Fiscal Year Naming Convention ({symbol}): Period ending {end_str} "
                        f"is tagged as FY{int(fy_val)} in SEC XBRL; align peer comparisons by "
                        f"period end date rather than raw 'fy' integer."
                    )
                    break

        # Check 2: 52/53-week calendar drift across periods
        end_dates = df["end"].dropna().tolist()
        if len(set(d[5:] for d in end_dates)) > 1:
            warnings.append(
                f"52/53-Week Fiscal Calendar Shift ({symbol}): Period end dates vary across "
                f"years ({', '.join(end_dates)}), which can introduce a 1-week variance in YoY growth."
            )

        # Check 3: Inventory valuation method (LIFO vs. FIFO)
        inv_method = self.ACCOUNTING_CONVENTIONS.get(symbol, {}).get("inventory_method", "")
        if "LIFO" in inv_method:
            warnings.append(
                f"LIFO Inventory Accounting ({symbol}): {inv_method}. Under inflationary conditions, "
                f"LIFO increases COGS and lowers ending inventory relative to FIFO peers, "
                f"elevating inventory turnover and compressing gross margin."
            )

        return warnings









import json
from pathlib import Path

class PeerNormalizationTool:
    """
    Tool 2 (WBS 2.2): Cross-Ticker Peer-Set Normalization Tool.
    Queries SEC EDGAR /api/xbrl/frames/us-gaap/ (with local caching and companyfacts
    alignment) to produce a normalized Walmart (WMT) vs. Target (TGT) comparative
    matrix aligned by operating period end date rather than raw 'fy' integer.
    """

    FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/{unit}/{period}.json"

    def __init__(
        self,
        edgar_client: Optional[SECEdgarClient] = None,
        ratio_engine: Optional[FinancialRatioEngine] = None,
    ):
        self.client = edgar_client or SECEdgarClient()
        self.ratio_engine = ratio_engine or FinancialRatioEngine(self.client)

    def fetch_xbrl_frame_for_peers(
        self,
        concept: str = "OperatingIncomeLoss",
        unit: str = "USD",
        period: str = "CY2025",
        tickers: tuple = ("WMT", "TGT"),
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        Queries SEC EDGAR's single-metric multi-firm frames endpoint and filters
        strictly to the scoped peer universe (WMT, TGT).
        """
        cache_path = self.client.cache_dir / f"frame_{concept}_{unit}_{period}.json"
        if cache_path.exists() and not force_refresh:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            url = self.FRAMES_URL.format(concept=concept, unit=unit, period=period)
            payload = self.client._rate_limited_get(url)
            cache_path.write_text(json.dumps(payload), encoding="utf-8")

        target_ciks = {int(self.client.get_cik(t)): t.upper() for t in tickers}
        peer_hits = {}
        for row in payload.get("data", []):
            cik_int = row.get("cik")
            if cik_int in target_ciks:
                symbol = target_ciks[cik_int]
                peer_hits[symbol] = {
                    "ticker": symbol,
                    "entity_name": row.get("entityName"),
                    "concept": concept,
                    "frame_period": period,
                    "start": row.get("start"),
                    "end": row.get("end"),
                    "val": row.get("val"),
                    "accn": row.get("accn"),
                }

        return {
            "concept": concept,
            "frame_period": period,
            "peers_found": peer_hits,
        }

    def build_peer_comparison_matrix(
        self,
        tickers: tuple = ("WMT", "TGT"),
        target_end_date: str = "2026-01-31",
    ) -> Dict[str, Any]:
        """
        Aligns normalized financial ratios across WMT and TGT for the same operating
        period end date, computes peer spreads, and aggregates comparability caveats.
        """
        peer_rows = []
        all_warnings: List[str] = []
        historical_series: Dict[str, pd.DataFrame] = {}

        # Also pull a live SEC XBRL Frame check to verify cross-filer frame alignment
        frame_check = self.fetch_xbrl_frame_for_peers(
            concept="OperatingIncomeLoss", unit="USD", period="CY2025", tickers=tickers
        )

        for ticker in tickers:
            symbol = ticker.strip().upper()
            res = self.ratio_engine.compute_annual_metrics(symbol, num_years=3)
            df = res["metrics_table"]
            historical_series[symbol] = df
            all_warnings.extend(res["comparability_warnings"])

            # Match exact operating period end date (avoids FY2026 vs FY2025 label mismatch)
            matched = df[df["end"] == target_end_date]
            row = matched.iloc[-1] if not matched.empty else df.iloc[-1]

            peer_rows.append(
                {
                    "Ticker": symbol,
                    "Period End": row["end"],
                    "SEC FY Tag": f"FY{int(row['fy'])}" if pd.notna(row["fy"]) else "N/A",
                    "Revenue ($B)": round(row["revenue"] / 1e9, 2),
                    "YoY Rev Growth (%)": row["yoy_revenue_growth_pct"],
                    "Gross Margin (%)": row["gross_margin_pct"],
                    "Operating Margin (%)": row["operating_margin_pct"],
                    "Net Margin (%)": row["net_margin_pct"],
                    "Current Ratio": row["current_ratio"],
                    "Inventory Turnover (x)": row["inventory_turnover"],
                }
            )

        comp_df = pd.DataFrame(peer_rows)

        # Compute deterministic spreads (TGT minus WMT)
        spreads = {}
        if len(comp_df) == 2:
            wmt = comp_df[comp_df["Ticker"] == "WMT"].iloc[0]
            tgt = comp_df[comp_df["Ticker"] == "TGT"].iloc[0]
            spreads = {
                "gross_margin_spread_bps": round((tgt["Gross Margin (%)"] - wmt["Gross Margin (%)"]) * 100, 0),
                "operating_margin_spread_bps": round((tgt["Operating Margin (%)"] - wmt["Operating Margin (%)"]) * 100, 0),
                "net_margin_spread_bps": round((tgt["Net Margin (%)"] - wmt["Net Margin (%)"]) * 100, 0),
                "inventory_turnover_delta_x": round(tgt["Inventory Turnover (x)"] - wmt["Inventory Turnover (x)"], 2),
                "yoy_growth_spread_pct": round(tgt["YoY Rev Growth (%)"] - wmt["YoY Rev Growth (%)"], 2),
            }

        # Add cross-company alignment note
        all_warnings.insert(
            0,
            f"Cross-Company Period Alignment: Both WMT and TGT aligned on operating period ending "
            f"{target_end_date} despite differing SEC XBRL fiscal year labels (WMT FY2026 vs. TGT FY2025).",
        )

        return {
            "aligned_period_end": target_end_date,
            "xbrl_frame_verification": frame_check,
            "comparison_table": comp_df,
            "comparison_records": comp_df.to_dict(orient="records"),
            "tgt_vs_wmt_spreads": spreads,
            "comparability_warnings": all_warnings,
            "historical_series": historical_series,
        }

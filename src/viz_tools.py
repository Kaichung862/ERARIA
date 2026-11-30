from pathlib import Path
from typing import Any, Dict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class FinancialVisualizationEngine:
    """
    Tool 3 (WBS 2.3): Deterministic Financial Visualization Engine.
    Generates publication-grade peer comparison charts from normalized
    SEC EDGAR XBRL data with chronologically aligned retail fiscal periods.
    """

    COLORS = {
        "WMT": "#1B365D",  # Deep Navy
        "TGT": "#B22222",  # Crimson Red
    }

    def __init__(self, output_dir: str = "data/charts"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_margin_trajectories(
        self,
        peer_data: Dict[str, Any],
        filename: str = "wmt_vs_tgt_margin_trajectories.png",
    ) -> str:
        """
        Plots 3-year Gross Margin and Operating Margin trajectories aligned
        chronologically by operating period end year (Jan/Feb 2024 -> Jan 2026)
        to prevent retail 52/53-week calendar dates from sorting out of order.
        """
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

        ordered_years = ["2024", "2025", "2026"]
        year_labels = {
            "2024": "Period End\nJan/Feb 2024",
            "2025": "Period End\nJan/Feb 2025",
            "2026": "Period End\nJan 31, 2026",
        }

        for ticker, payload in peer_data.get("historical_series", {}).items():
            raw_df = payload["metrics_table"] if isinstance(payload, dict) else payload
            df = pd.DataFrame(raw_df).sort_values("end").tail(3).copy()
            df["op_year"] = df["end"].astype(str).str[:4]
            df = df[df["op_year"].isin(ordered_years)]

            x_positions = [ordered_years.index(y) for y in df["op_year"]]
            color = self.COLORS.get(ticker, "#333333")

            # Left panel: Gross Margin (%)
            axes[0].plot(
                x_positions,
                df["gross_margin_pct"],
                marker="o",
                linewidth=2.5,
                markersize=7,
                label=ticker,
                color=color,
            )
            for x, y in zip(x_positions, df["gross_margin_pct"]):
                axes[0].annotate(
                    f"{y:.2f}%",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=color,
                )

            # Right panel: Operating Margin (%)
            axes[1].plot(
                x_positions,
                df["operating_margin_pct"],
                marker="o",
                linewidth=2.5,
                markersize=7,
                label=ticker,
                color=color,
            )
            for x, y in zip(x_positions, df["operating_margin_pct"]):
                axes[1].annotate(
                    f"{y:.2f}%",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=color,
                )

        titles = ["Gross Margin Trajectory (%)", "Operating Margin Trajectory (%)"]
        y_limits = [(22.5, 29.5), (3.8, 5.6)]

        for ax, title, ylim in zip(axes, titles, y_limits):
            ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
            ax.set_xticks(range(len(ordered_years)))
            ax.set_xticklabels([year_labels[y] for y in ordered_years], fontsize=9)
            ax.set_ylabel("Margin (%)", fontsize=9.5)
            ax.set_ylim(*ylim)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(frameon=False, fontsize=9.5, loc="best")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.suptitle(
            "ERARIA Peer Benchmark: Walmart (WMT) vs. Target (TGT) Margin Trends",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        out_path = self.output_dir / filename
        plt.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)

    def plot_peer_efficiency_bars(
        self,
        peer_data: Dict[str, Any],
        filename: str = "wmt_vs_tgt_peer_comps.png",
    ) -> str:
        """
        Plots a grouped bar comparison across Operating Margin, Net Margin,
        Current Ratio, and Inventory Turnover for the aligned operating period.
        """
        comp_df = pd.DataFrame(peer_data["comparison_table"])
        period_end = (
            comp_df["Period End"].iloc[0]
            if "Period End" in comp_df.columns and not comp_df.empty
            else "2026-01-31"
        )

        metrics = [
            "Operating Margin (%)",
            "Net Margin (%)",
            "Current Ratio",
            "Inventory Turnover (x)",
        ]

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=150)

        for idx, (_, row) in enumerate(comp_df.iterrows()):
            ticker = row["Ticker"]
            fy_tag = row.get("SEC FY Tag", "")
            label = f"{ticker} ({fy_tag} Tag)" if fy_tag else ticker
            color = self.COLORS.get(ticker, "#4A5568")

            values = [float(row[m]) for m in metrics]
            offset = -width / 2 if idx == 0 else width / 2
            bars = ax.bar(x + offset, values, width, label=label, color=color)

            for bar, val in zip(bars, values):
                ax.annotate(
                    f"{val:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#1A202C",
                )

        ax.set_title(
            f"Normalized Peer Comparison — Operating Period Ending {period_end}",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(11.0, comp_df["Inventory Turnover (x)"].max() * 1.2))
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=False, fontsize=9.5, loc="upper left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        out_path = self.output_dir / filename
        plt.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)
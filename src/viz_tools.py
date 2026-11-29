from pathlib import Path
from typing import Any, Dict
import matplotlib.pyplot as plt
import numpy as np


class FinancialVisualizationEngine:
    """
    Tool 3 (WBS 2.3): Deterministic Financial Visualization Engine.
    Renders quarterly/annual margin trajectory plots and WMT vs. TGT peer
    comparison bar charts saved as PNG artifacts for the research memo and UI.
    """

    COLORS = {
        "WMT": "#1B365D",  # Executive Navy
        "TGT": "#B91C1C",  # Target Crimson
    }

    def __init__(self, output_dir: str = "data/charts"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_margin_trajectories(
        self, peer_data: Dict[str, Any], filename: str = "wmt_vs_tgt_margin_trajectories.png"
    ) -> str:
        """Generates a 2-panel 3-year Gross Margin & Operating Margin trajectory chart."""
        hist = peer_data["historical_series"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)

        panels = [
            ("gross_margin_pct", "Gross Margin Trajectory (%)", axes[0]),
            ("operating_margin_pct", "Operating Margin Trajectory (%)", axes[1]),
        ]

        for col, title, ax in panels:
            for ticker, df in hist.items():
                x_labels = [d[:7] for d in df["end"]]  # YYYY-MM operating period end
                y_vals = df[col].values
                ax.plot(
                    x_labels,
                    y_vals,
                    marker="o",
                    linewidth=2.4,
                    markersize=7,
                    label=ticker,
                    color=self.COLORS.get(ticker, "#334155"),
                )
                for x_i, y_i in enumerate(y_vals):
                    ax.annotate(
                        f"{y_i:.2f}%",
                        (x_labels[x_i], y_i),
                        textcoords="offset points",
                        xytext=(0, 8),
                        ha="center",
                        fontsize=8.5,
                        fontweight="bold",
                        color=self.COLORS.get(ticker, "#334155"),
                    )

            ax.set_title(title, fontsize=11, fontweight="bold", color="#1E293B", pad=10)
            ax.set_xlabel("Operating Period End (YYYY-MM)", fontsize=9, color="#475569")
            ax.set_ylabel("Margin (%)", fontsize=9, color="#475569")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.margins(y=0.22)
            ax.legend(frameon=False, fontsize=9.5)

        fig.suptitle(
            "ERARIA Peer Benchmark: Walmart (WMT) vs. Target (TGT) Margin Trends",
            fontsize=12.5,
            fontweight="bold",
            color="#0F172A",
            y=1.02,
        )
        plt.tight_layout()
        out_path = self.output_dir / filename
        plt.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)

    def plot_peer_efficiency_bars(
        self, peer_data: Dict[str, Any], filename: str = "wmt_vs_tgt_peer_comps.png"
    ) -> str:
        """Generates a grouped bar chart comparing Profitability & Inventory Turnover."""
        comp_df = peer_data["comparison_table"]
        period_end = peer_data["aligned_period_end"]

        metrics = [
            "Operating Margin (%)",
            "Net Margin (%)",
            "Current Ratio",
            "Inventory Turnover (x)",
        ]
        wmt_vals = [comp_df[comp_df["Ticker"] == "WMT"].iloc[0][m] for m in metrics]
        tgt_vals = [comp_df[comp_df["Ticker"] == "TGT"].iloc[0][m] for m in metrics]

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=150)
        rects1 = ax.bar(x - width / 2, wmt_vals, width, label="WMT (FY2026 Tag)", color=self.COLORS["WMT"])
        rects2 = ax.bar(x + width / 2, tgt_vals, width, label="TGT (FY2025 Tag)", color=self.COLORS["TGT"])

        for rects in [rects1, rects2]:
            for rect in rects:
                h = rect.get_height()
                ax.annotate(
                    f"{h:.2f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

        ax.set_title(
            f"Normalized Peer Comparison — Operating Period Ending {period_end}",
            fontsize=11.5,
            fontweight="bold",
            color="#0F172A",
            pad=12,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=9.5, fontweight="bold", color="#1E293B")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(y=0.18)
        ax.legend(frameon=False, fontsize=9.5)

        plt.tight_layout()
        out_path = self.output_dir / filename
        plt.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)
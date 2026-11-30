import os
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eraria_graph import ERARIAAgent

st.set_page_config(
    page_title="ERARIA | Sell-Side Equity Research Agent",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Initializing ERARIA Agent (Local Qwen2.5-1.5B + SEC XBRL + ChromaDB 10-K RAG)...")
def load_eraria_agent() -> ERARIAAgent:
    return ERARIAAgent()


with st.sidebar:
    st.title("📊 ERARIA Controls")
    st.caption("Equity Research Analyst for Retail Investors & Analysts (Group B3)")
    st.divider()

    preset_queries = {
        "Scenario A: TGT vs. WMT Coverage + Retail Shrink": (
            "Generate an initiating coverage memo on Target (TGT), comparing its operating margins "
            "and inventory turnover against Walmart (WMT) over the last fiscal year, and evaluate "
            "retail theft/shrink disclosures."
        ),
        "Scenario B: Gross Margin & LIFO Accounting Comparison": (
            "Compare Target (TGT) and Walmart (WMT) gross margins, net margins, and inventory valuation "
            "methods (LIFO vs. FIFO) for the fiscal year ended January 31, 2026."
        ),
        "Custom Query": "",
    }

    selected_preset = st.selectbox("Select Research Scenario", list(preset_queries.keys()))
    query_input = st.text_area(
        "Research Prompt",
        value=preset_queries[selected_preset],
        height=140,
        placeholder="Enter a retail equity research question covering WMT and/or TGT...",
    )

    stress_test = st.toggle(
        "Auditor-Critic Hallucination Stress Test",
        value=True,
        help="Injects deliberate errors into Draft 1 to demonstrate the 3-rule Auditor-Critic self-correction loop live.",
    )

    run_btn = st.button("Run ERARIA Analysis", type="primary", use_container_width=True)

    st.divider()
    st.markdown(
        "**Architecture Stack**\n"
        "- **Orchestration:** LangGraph StateGraph\n"
        "- **Backbone LLM:** Qwen2.5-1.5B-Instruct (Local MPS)\n"
        "- **Quant Engine:** SEC EDGAR XBRL + Pandas/Matplotlib\n"
        "- **Qualitative RAG:** ChromaDB (`BAAI/bge-small-en-v1.5`)\n"
        "- **Guardrail:** 3-Rule Deterministic Auditor-Critic"
    )

st.title("ERARIA: Autonomous Sell-Side Equity Research Terminal")
st.markdown(
    "Deterministic SEC EDGAR XBRL financial normalization paired with 10-K Item 1A/7 RAG "
    "and multi-criteria Auditor-Critic verification."
)

agent = load_eraria_agent()

if run_btn:
    if not query_input.strip():
        st.warning("Please enter a research query before running ERARIA.")
    else:
        with st.spinner("Running LangGraph pipeline (Routing → XBRL Tools → 10-K RAG → Synthesis → 3-Rule Audit)..."):
            st.session_state["last_result"] = agent.run_query(
                query=query_input.strip(),
                stress_test_hallucination=stress_test,
            )

if "last_result" in st.session_state:
    res = st.session_state["last_result"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Auditor-Critic Status", "APPROVED" if res.get("audit_passed") else "MAX RETRIES REACHED")
    col2.metric("Revision Loops Triggered", res.get("revision_count", 0))
    col3.metric("10-K Chunks Cited", len(res.get("valid_chunk_ids", [])))
    col4.metric("Aligned Period End", res.get("quant_summary", {}).get("aligned_period_end", "2026-01-31"))

    if res.get("audit_passed"):
        st.success("All 3 Auditor-Critic rules passed: Numeric Fidelity, ChromaDB Chunk Attribution, and Accounting Comparability.")
    else:
        st.error(f"Audit flagged remaining issues: {res.get('audit_issues')}")

    tab_memo, tab_quant, tab_rag, tab_trace = st.tabs(
        [
            "📄 Verified Coverage Memo",
            "📈 Peer Financial Matrix & Charts",
            "🔍 10-K RAG Evidence",
            "⚙️ LangGraph Audit Trace",
        ]
    )

    with tab_memo:
        st.markdown(res.get("draft_memo", ""))
        st.divider()
        st.download_button(
            label="Download Verified Memo (.md)",
            data=res.get("draft_memo", ""),
            file_name="ERARIA_TGT_vs_WMT_Coverage_Memo.md",
            mime="text/markdown",
        )

    with tab_quant:
        quant = res.get("quant_summary", {})
        records = quant.get("comparison_records", [])
        if records:
            st.subheader("SEC EDGAR XBRL Normalized Peer Matrix")
            st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)

        spreads = quant.get("tgt_vs_wmt_spreads", {})
        if spreads:
            st.subheader("Target vs. Walmart Spreads (TGT minus WMT)")
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Gross Margin Spread", f"{spreads.get('Gross Margin Spread (bps)', 0):+.0f} bps")
            sc2.metric("Operating Margin Spread", f"{spreads.get('Operating Margin Spread (bps)', 0):+.0f} bps")
            sc3.metric("Net Margin Spread", f"{spreads.get('Net Margin Spread (bps)', 0):+.0f} bps")
            sc4.metric("Inventory Turnover Delta", f"{spreads.get('Inventory Turnover Delta (x)', 0):+.2f}x")

        charts = res.get("chart_paths", [])
        if charts:
            st.subheader("Generated Financial Visualizations")
            c_left, c_right = st.columns(2)
            if len(charts) >= 1 and Path(charts[0]).exists():
                c_left.image(str(charts[0]), caption="Margin Trajectories (WMT vs. TGT)", use_container_width=True)
            if len(charts) >= 2 and Path(charts[1]).exists():
                c_right.image(str(charts[1]), caption="Peer Efficiency & Turnover Comparison", use_container_width=True)

        warnings = quant.get("comparability_warnings", [])
        if warnings:
            st.info("**Accounting Comparability Notes:**\n" + "\n".join(f"- {w}" for w in warnings))

    with tab_rag:
        chunks = res.get("rag_chunks", [])
        st.subheader(f"Retrieved SEC Form 10-K Disclosures ({len(chunks)} Unique Chunks)")
        for chunk in chunks:
            with st.expander(
                f"[{chunk['chunk_id']}] — {chunk['ticker']} | {chunk['section']} (Period End: {chunk['period_end']})"
            ):
                st.write(chunk["excerpt"])

    with tab_trace:
        st.subheader("Step-by-Step LangGraph State & Auditor-Critic Log")
        for idx, step in enumerate(res.get("execution_trace", []), start=1):
            if "REJECTED" in step:
                st.error(f"**Step {idx}:** {step}")
            elif "APPROVED" in step:
                st.success(f"**Step {idx}:** {step}")
            else:
                st.code(f"Step {idx}: {step}", language="text")
else:
    st.info("Select a scenario in the left sidebar and click **Run ERARIA Analysis** to generate a verified coverage memo.")

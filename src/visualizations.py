"""Publication-grade, domain-driven visualizations for EDA, statistics, and ML validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from .config import VIS_DIR

# Clean professional styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["font.size"] = 10

PALETTE_OWNERSHIP = {
    "Owner Operator Owned": "#64748B",
    "Operating Lease": "#2563EB",
    "Financed": "#059669",
    "Lease Purchase": "#D97706",
    "Rental": "#7C3AED",
    "FMV Lease": "#0891B2",
    "Unknown": "#DC2626",
}

PALETTE_STATUS = {
    "Normal / Consistent Record": "#94A3B8",
    "Data Quality / Completeness Issue": "#F59E0B",
    "Statistical Financial Anomaly": "#2563EB",
    "Both Financial Anomaly & Data Quality Issue": "#DC2626",
}


def generate_all_visualizations(
    scored_df: pd.DataFrame,
    val_metrics: Dict[str, Any],
    vis_dir: Path = VIS_DIR,
) -> List[Path]:
    """Generate and save all 10 analytical & ML validation figures."""
    vis_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []

    paths.append(_plot_01_missingness_and_batches(scored_df, vis_dir))
    paths.append(_plot_02_fleet_composition(scored_df, vis_dir))
    paths.append(_plot_03_financial_distributions(scored_df, vis_dir))
    paths.append(_plot_04_purchase_vs_monthly_regimes(scored_df, vis_dir))
    paths.append(_plot_05_amortization_forensic(scored_df, vis_dir))
    paths.append(_plot_06_balloon_and_fmv(scored_df, vis_dir))
    paths.append(_plot_07_duplicates_and_chronology(scored_df, vis_dir))
    paths.append(_plot_08_correlation_and_stats(scored_df, vis_dir))
    paths.append(_plot_09_ml_validation_and_threshold(scored_df, val_metrics, vis_dir))
    paths.append(_plot_10_verification_queue_summary(scored_df, vis_dir))
    return paths


def _plot_01_missingness_and_batches(df: pd.DataFrame, vis_dir: Path) -> Path:
    cols = [
        "purchase_odometer_update", "fair_market_value_date", "payment_end_date",
        "odometer", "odometer_update", "fair_market_value", "down_payment",
        "balloon_payment", "purchase_odometer", "payment_start_date",
        "lender", "date_acquired", "interest_rate", "purchase_amount",
        "monthly_payment", "model", "ownership_type", "year", "make",
    ]
    n = len(df)
    miss_pct = [df[c].isna().mean() * 100 for c in cols]
    zero_pct = [
        (df[c] == 0).mean() * 100 if pd.api.types.is_numeric_dtype(df[c]) else 0.0
        for c in cols
    ]
    pos_pct = [max(0.0, 100.0 - m - z) for m, z in zip(miss_pct, zero_pct)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.4, 1]})
    y = np.arange(len(cols))
    ax1.barh(y, pos_pct, color="#0D9488", label="Populated (>0 / Valid)")
    ax1.barh(y, zero_pct, left=pos_pct, color="#94A3B8", label="Zero Placeholder / Structural $0")
    ax1.barh(y, miss_pct, left=np.array(pos_pct) + np.array(zero_pct), color="#EF4444", alpha=0.85, label="Missing (NULL)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(cols, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("% of All 968 Records")
    ax1.set_title("A. Missingness vs Zero-Value Structure Across Columns", fontweight="bold")
    ax1.axvline(48.0, color="#1E293B", linestyle="--", linewidth=1, alpha=0.6)
    ax1.text(49.5, 6.5, "~48% Batch Null Block", fontsize=8.5, color="#1E293B", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Batch signature vs Date format
    ct = pd.crosstab(df["date_acquired_raw_format"], df["ingestion_batch_pattern"].str.split(" ").str[0])
    ct.plot(kind="bar", stacked=True, ax=ax2, color=["#F59E0B", "#2563EB"], edgecolor="white")
    ax2.set_title("B. Two-Batch Origin of ~48% Missingness", fontweight="bold")
    ax2.set_xlabel("Raw `date_acquired` Encoding Format")
    ax2.set_ylabel("Number of Records")
    ax2.tick_params(axis="x", rotation=20)
    ax2.legend(title="Schema Batch Pattern", fontsize=8)
    for container in ax2.containers:
        ax2.bar_label(container, label_type="center", fontsize=8, color="white", fontweight="bold")

    fig.suptitle("Data Completeness Architecture: Structural Two-Batch Schema & Zero-Obligation Split", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = vis_dir / "01_missingness_and_batch_structure.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_02_fleet_composition(df: pd.DataFrame, vis_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    ct_own = pd.crosstab(df["ownership_type"], df["status"]).sort_values(by=["ACTIVE", "INACTIVE"], ascending=True)
    ct_own.plot(kind="barh", stacked=True, ax=ax1, color={"ACTIVE": "#10B981", "INACTIVE": "#64748B"}, edgecolor="white")
    ax1.set_title("A. Fleet Composition by Standardized Ownership & Status", fontweight="bold")
    ax1.set_xlabel("Record Count")
    ax1.set_ylabel("")
    for container in ax1.containers:
        labels = [f"{int(v)}" if v >= 12 else "" for v in container.datavalues]
        ax1.bar_label(container, labels=labels, label_type="center", color="white", fontsize=8.5, fontweight="bold")
    totals = ct_own.sum(axis=1)
    for idx_y, val in enumerate(totals):
        ax1.text(val + 8, idx_y, f"{int(val)} ({val/len(df)*100:.1f}%)", va="center", fontsize=8.5, color="#1E293B")
    ax1.set_xlim(0, totals.max() * 1.18)

    # Panel B: Raw casing inconsistencies fixed
    issue_counts = pd.Series({
        "Mixed `make` Variants (26 raw forms)": int((df["raw_make"].astype(str) != df["make"]).sum()),
        "US `MM/DD/YYYY` `date_acquired`": int((df["date_acquired_raw_format"] == "US_SLASH_TEXT").sum()),
        "Lowercase `Owner operator owned` / `FMV lease`": int(df["ownership_raw_nonstandard"].sum()),
        "Placeholder `Temp Vendor` Lender": int((df["lender_category"] == "Temp Vendor Placeholder").sum()),
        "Duplicate `unit_id` Rows (13 IDs)": int(df["is_duplicate_unit_id"].sum()),
        "Lowercase `active` / `inactive` Status": int(df["status_raw_case_nonstandard"].sum()),
    }).sort_values()
    issue_counts.plot(kind="barh", ax=ax2, color="#3B82F6", edgecolor="white")
    ax2.set_title("B. Systemic Standardization & Hygiene Corrections Applied", fontweight="bold")
    ax2.set_xlabel("Affected Records")
    for idx_y, val in enumerate(issue_counts.values):
        ax2.text(val + 6, idx_y, f"{val} ({val/len(df)*100:.1f}%)", va="center", fontsize=8.5)
    ax2.set_xlim(0, issue_counts.max() * 1.22)

    fig.suptitle("Fleet Structure & Standardization Profile (n = 968 Records, 955 Unique Trucks)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = vis_dir / "02_fleet_composition_ownership_status.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_03_financial_distributions(df: pd.DataFrame, vis_dir: Path) -> Path:
    comp = df[df["financial_regime"] == "Company_Contract"].copy()
    order = ["Operating Lease", "Financed", "Lease Purchase", "Rental", "FMV Lease"]
    order = [o for o in order if o in comp["ownership_type"].unique()]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    panels = [
        ("purchase_amount", "A. Purchase Amount ($) — Company Contracts", "$"),
        ("monthly_payment", "B. Monthly Payment ($) — Company Contracts", "$"),
        ("interest_rate", "C. Interest Rate (% APR)", "%"),
        ("down_payment", "D. Down Payment ($)", "$"),
    ]
    for ax, (col, title, unit) in zip(axes.flat, panels):
        sub = comp[comp[col].notna()].copy()
        sns.boxplot(data=sub, x="ownership_type", y=col, hue="ownership_type", order=order,
                    palette=PALETTE_OWNERSHIP, dodge=False, legend=False, ax=ax, showfliers=False, width=0.55)
        sns.stripplot(data=sub, x="ownership_type", y=col, order=order, color="#0F172A", alpha=0.45, size=3.5, jitter=0.22, ax=ax)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=15)
        if unit == "$":
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        else:
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))

    fig.suptitle("Financial Variable Distributions Across Company-Contracted Fleet (n = 288)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = vis_dir / "03_financial_distributions_by_ownership.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_04_purchase_vs_monthly_regimes(df: pd.DataFrame, vis_dir: Path) -> Path:
    comp = df[df["financial_regime"] == "Company_Contract"].copy()
    fig, ax = plt.subplots(figsize=(11.5, 6.8))

    for own, grp in comp.groupby("ownership_type"):
        ax.scatter(
            grp["purchase_amount"].fillna(0),
            grp["monthly_payment"].fillna(0),
            label=f"{own} (n={len(grp)})",
            color=PALETTE_OWNERSHIP.get(own, "#334155"),
            s=58,
            alpha=0.82,
            edgecolors="white",
            linewidth=0.6,
        )

    # Highlight notable anomalies
    zero_leases = comp[(comp["ownership_type"].isin(["Operating Lease", "FMV Lease"])) & (comp["monthly_payment"].fillna(0) == 0)]
    if len(zero_leases):
        ax.scatter(zero_leases["purchase_amount"].fillna(0), zero_leases["monthly_payment"].fillna(0),
                   s=140, facecolors="none", edgecolors="#DC2626", linewidths=2, label="Zero-Payment Lease/FMV")
        ax.annotate(f"{len(zero_leases)} Leases/FMV at $0/$0\n(incl. 2026 Kenworths)",
                    xy=(2000, 120), xytext=(22000, 850),
                    arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=9, fontweight="bold", color="#DC2626")

    zero_pa_pos_mp = comp[(comp["ownership_type"] == "Operating Lease") & (comp["purchase_amount"].fillna(0) == 0) & (comp["monthly_payment"].fillna(0) > 0)]
    if len(zero_pa_pos_mp):
        ax.annotate(f"Op. Leases with $0 Purchase\nbut $3.6k-$4.1k/mo (n={len(zero_pa_pos_mp)})",
                    xy=(0, 3850), xytext=(22000, 4400),
                    arrowprops=dict(arrowstyle="->", color="#B91C1C"), fontsize=8.5, fontweight="bold", color="#B91C1C")

    extreme_ratio = comp[comp["total_to_purchase_ratio"].fillna(0) >= 1.80]
    if len(extreme_ratio):
        r0 = extreme_ratio.iloc[0]
        ax.annotate(f"High payment ratio\n(1.85x total-to-purchase)",
                    xy=(r0["purchase_amount"], r0["monthly_payment"]), xytext=(65000, 4650),
                    arrowprops=dict(arrowstyle="->", color="#1D4ED8"), fontsize=8.5, fontweight="bold", color="#1D4ED8")

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_xlabel("Purchase Amount ($)")
    ax.set_ylabel("Monthly Payment ($)")
    ax.set_title("Purchase Amount vs Monthly Payment Across Company Contracts — Revealing Structural Regimes & Outliers", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    out = vis_dir / "04_purchase_vs_monthly_payment_regimes.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_05_amortization_forensic(df: pd.DataFrame, vis_dir: Path) -> Path:
    sub = df[df["theoretical_monthly_payment"].notna()].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0))

    normal = sub[sub["amortization_abs_rel_error"] < 0.05]
    mid = sub[(sub["amortization_abs_rel_error"] >= 0.05) & (sub["amortization_abs_rel_error"] < 0.15)]
    sev = sub[sub["amortization_abs_rel_error"] >= 0.15]

    ax1.scatter(normal["theoretical_monthly_payment"], normal["monthly_payment"], c="#10B981", s=45, alpha=0.8, label=f"Exact/Near-Exact (<5% err, n={len(normal)})")
    ax1.scatter(mid["theoretical_monthly_payment"], mid["monthly_payment"], c="#F59E0B", s=65, alpha=0.9, label=f"Moderate Deviation (5-15%, n={len(mid)})")
    ax1.scatter(sev["theoretical_monthly_payment"], sev["monthly_payment"], c="#DC2626", s=85, marker="D", alpha=0.9, label=f"Severe Discrepancy (>=15%, n={len(sev)})")

    lims = [1200, 5800]
    ax1.plot(lims, lims, "k--", linewidth=1.2, label="Exact Amortization Identity (y = x)")
    ax1.set_xlim(lims)
    ax1.set_ylim(1200, 5200)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.set_xlabel("Theoretical PV Amortized Monthly Payment ($)")
    ax1.set_ylabel("Recorded Monthly Payment ($)")
    ax1.set_title("A. Recorded vs Exact Compound PV Amortization (n = 121)", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)

    # Annotate top outlier & gross-price cluster
    top_pos = sub.sort_values("amortization_rel_error", ascending=False).iloc[0]
    ax1.annotate(f"id={int(top_pos['id'])} ({top_pos['unit_id_clean']})\n+{top_pos['amortization_rel_error']*100:.1f}% vs PV math",
                 xy=(top_pos["theoretical_monthly_payment"], top_pos["monthly_payment"]),
                 xytext=(2300, 2000), arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=8.5, fontweight="bold", color="#DC2626")
    ax1.annotate("Gross-Price / Unrecorded\nBalloon Cluster (-17.6% to -22.2%)",
                 xy=(5477, 4260), xytext=(3850, 2700),
                 arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=8.5, fontweight="bold", color="#DC2626")

    # Panel B: Signed relative error distribution
    err_pct = sub["amortization_rel_error"] * 100
    ax2.hist(err_pct, bins=30, color="#2563EB", edgecolor="white", alpha=0.85)
    ax2.axvline(0, color="#0F172A", linestyle="--", linewidth=1.3)
    ax2.axvline(-15, color="#DC2626", linestyle=":", linewidth=1.3, label="±15% Severe Audit Bound")
    ax2.axvline(15, color="#DC2626", linestyle=":", linewidth=1.3)
    ax2.set_xlabel("Signed Amortization Discrepancy (%)")
    ax2.set_ylabel("Contract Count")
    ax2.set_title(f"B. Amortization Error Distribution (Median |err| = {sub['amortization_abs_rel_error'].median()*100:.3f}%)", fontweight="bold")
    ax2.legend(fontsize=8.5)

    fig.suptitle("Forensic Loan & Lease-Purchase Amortization Validation", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = vis_dir / "05_amortization_forensic_validation.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_06_balloon_and_fmv(df: pd.DataFrame, vis_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    pos_bp = df[df["balloon_payment"].fillna(0) > 0].copy()
    cats = ["$1 (Nominal Buyout)", "$100-$101 (Nominal Buyout)", "$7,190-$11,500 (Mid Residual)", "$25,000-$35,000 (High Residual)"]
    vals = [
        int((pos_bp["balloon_payment"] == 1).sum()),
        int(((pos_bp["balloon_payment"] > 1) & (pos_bp["balloon_payment"] <= 101)).sum()),
        int(((pos_bp["balloon_payment"] > 101) & (pos_bp["balloon_payment"] < 20000)).sum()),
        int((pos_bp["balloon_payment"] >= 20000).sum()),
    ]
    colors_bp = ["#10B981", "#059669", "#F59E0B", "#DC2626"]
    bars = ax1.bar(range(len(cats)), vals, color=colors_bp, edgecolor="white")
    ax1.set_xticks(range(len(cats)))
    ax1.set_xticklabels(cats, rotation=15, fontsize=9)
    ax1.set_ylabel("Contract Count")
    ax1.set_title("A. Bimodal Balloon Payment Structure (n = 47 Positive Balloons)", fontweight="bold")
    for b in bars:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, str(int(b.get_height())), ha="center", fontweight="bold")

    fmv_sub = df[(df["fair_market_value"].fillna(0) > 0) & (df["purchase_amount"].fillna(0) > 0)].copy()
    sc = ax2.scatter(
        fmv_sub["purchase_amount"],
        fmv_sub["fair_market_value"],
        c=fmv_sub["year"].astype(float),
        cmap="viridis",
        s=65,
        edgecolors="white",
        linewidth=0.6,
    )
    cbar = plt.colorbar(sc, ax=ax2)
    cbar.set_label("Model Year")
    x_grid = np.linspace(fmv_sub["purchase_amount"].min(), fmv_sub["purchase_amount"].max(), 50)
    ax2.plot(x_grid, 0.5 * x_grid, "k--", linewidth=1, alpha=0.6, label="50% FMV/Purchase Reference")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
    ax2.set_xlabel("Purchase Amount ($)")
    ax2.set_ylabel("Fair Market Value ($)")
    ax2.set_title(f"B. Fair Market Value vs Purchase Amount (n = {len(fmv_sub)} Populated)", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Buyout / Residual Balloon Structure & Recorded Asset Valuations", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = vis_dir / "06_balloon_and_fmv_patterns.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_07_duplicates_and_chronology(df: pd.DataFrame, vis_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))

    dup_sub = df[df["is_duplicate_unit_id"]].groupby("duplicate_subtype")["unit_id_clean"].nunique().sort_values()
    dup_colors = {
        "System_Double_Entry_Same_ID": "#DC2626",
        "Simultaneous_Active_Collision": "#B91C1C",
        "Near_Exact_Truck_Reentry": "#F59E0B",
        "Historical_Unit_Number_Reuse": "#3B82F6",
    }
    bars = ax1.barh(dup_sub.index, dup_sub.values, color=[dup_colors.get(k, "#64748B") for k in dup_sub.index])
    ax1.set_xlabel("Number of Duplicate `unit_id` Pairs (Total = 13 Pairs / 26 Rows)")
    ax1.set_title("A. Forensic Breakdown of the 13 Duplicate `unit_id` Pairs", fontweight="bold")
    for b in bars:
        ax1.text(b.get_width() + 0.12, b.get_y() + b.get_height()/2, f"{int(b.get_width())} pairs ({int(b.get_width())*2} rows)", va="center", fontsize=9)
    ax1.set_xlim(0, dup_sub.max() * 1.45)

    # Panel B: Odometer delta vs Purchase Odometer
    odo_sub = df[df["odometer_delta"].notna()].copy()
    rollbacks = odo_sub[odo_sub["odometer_delta"] < 0]
    normal_odo = odo_sub[odo_sub["odometer_delta"] >= 0]
    ax2.scatter(normal_odo["purchase_odometer"], normal_odo["odometer"], c="#0D9488", s=45, alpha=0.8, label=f"Valid Progression (n={len(normal_odo)})")
    ax2.scatter(rollbacks["purchase_odometer"], rollbacks["odometer"], c="#DC2626", s=100, marker="X", label=f"Odometer Rollback (n={len(rollbacks)})")
    lim_max = max(odo_sub["purchase_odometer"].max(), odo_sub["odometer"].max()) * 1.05
    ax2.plot([0, lim_max], [0, lim_max], "k--", linewidth=1.1, label="odometer = purchase_odometer")
    for _, r in rollbacks.iterrows():
        ax2.annotate(f"id={int(r['id'])} ({r['unit_id_clean']})", (r["purchase_odometer"], r["odometer"]),
                     xytext=(8, -12), textcoords="offset points", fontsize=8, color="#DC2626", fontweight="bold")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax2.set_xlabel("Purchase Odometer (miles)")
    ax2.set_ylabel("Current Odometer (miles)")
    ax2.set_title("B. Odometer Progression & Rollback Audit", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Identifier Integrity & Odometer Consistency Diagnostics", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = vis_dir / "07_duplicate_and_chronology_audit.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_08_correlation_and_stats(df: pd.DataFrame, vis_dir: Path) -> Path:
    comp = df[df["financial_regime"] == "Company_Contract"].copy()
    corr_cols = [
        "purchase_amount", "monthly_payment", "down_payment", "interest_rate",
        "balloon_payment", "contract_term_months", "monthly_payment_to_purchase_ratio",
        "total_to_purchase_ratio", "truck_age_years", "odometer",
    ]
    corr = comp[corr_cols].corr(method="spearman")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.35, 1]})
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax1, annot_kws={"size": 8})
    ax1.set_title("A. Spearman Rank Correlation (Company Contracts)", fontweight="bold")
    plt.setp(ax1.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor", fontsize=8.5)
    ax1.tick_params(axis="y", labelsize=8.5)

    # Panel B: Skewness across positive numerical columns
    skew_rows = {}
    for c in ["purchase_amount", "monthly_payment", "down_payment", "interest_rate", "balloon_payment", "odometer", "purchase_odometer", "fair_market_value"]:
        s = df.loc[df[c].fillna(0) > 0, c]
        if len(s) >= 10:
            skew_rows[c] = float(s.skew())
    skew_s = pd.Series(skew_rows).sort_values()
    bars = ax2.barh(skew_s.index, skew_s.values, color=["#DC2626" if abs(v) > 1.0 else "#2563EB" for v in skew_s.values])
    ax2.axvline(0, color="#0F172A", linewidth=1)
    ax2.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1, alpha=0.6, label="|Skew| = 1.0")
    ax2.axvline(-1.0, color="#DC2626", linestyle="--", linewidth=1, alpha=0.6)
    ax2.set_xlabel("Sample Skewness (Positive Observations Only)")
    ax2.set_title("B. Distributional Skewness Diagnostic", fontweight="bold")
    for b in bars:
        val = b.get_width()
        ax2.text(val + (0.08 if val >= 0 else -0.08), b.get_y() + b.get_height()/2, f"{val:.2f}",
                 va="center", ha="left" if val >= 0 else "right", fontsize=8.5)
    ax2.set_xlim(min(skew_s.min() - 0.6, -1.5), max(skew_s.max() + 0.6, 2.8))
    ax2.legend(fontsize=8.5)

    fig.suptitle("Statistical Investigation: Rank Correlations & Distributional Skewness", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = vis_dir / "08_correlation_and_statistical_profile.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_09_ml_validation_and_threshold(df: pd.DataFrame, val_metrics: Dict[str, Any], vis_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Sorted score knee curve for both regimes
    for reg, col_c, thr in [
        ("Company_Contract", "#2563EB", float(df.loc[df["financial_regime"] == "Company_Contract", "ml_threshold_used"].iloc[0])),
        ("Owner_Operator_or_Unclassified", "#D97706", float(df.loc[df["financial_regime"] != "Company_Contract", "ml_threshold_used"].iloc[0])),
    ]:
        s = np.sort(df.loc[df["financial_regime"] == reg, "ml_anomaly_score"].values)
        pct_x = np.linspace(0, 100, len(s))
        axes[0].plot(pct_x, s, color=col_c, linewidth=2.2, label=f"{reg.split('_')[0]} (Thr={thr:.0f})")
        axes[0].axhline(thr, color=col_c, linestyle="--", linewidth=1.1, alpha=0.7)
    axes[0].set_xlabel("Within-Regime Empirical Rank (%)")
    axes[0].set_ylabel("Consensus Anomaly Score (0-100)")
    axes[0].set_title("A. Consensus Score Curves & Cutoff Thresholds", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    # Panel B: Concordance scatter IForest vs LOF in Company Contracts
    comp = df[df["financial_regime"] == "Company_Contract"]
    flagged = comp[comp["ml_anomaly_flag"]]
    norm = comp[~comp["ml_anomaly_flag"]]
    axes[1].scatter(norm["iforest_score"], norm["lof_score"], c="#94A3B8", s=35, alpha=0.65, label="Normal Company Contracts")
    axes[1].scatter(flagged["iforest_score"], flagged["lof_score"], c="#DC2626", s=65, edgecolors="white", label=f"ML Flagged (n={len(flagged)})")
    axes[1].set_xlabel("Isolation Forest Score (0-100)")
    axes[1].set_ylabel("LOF Novelty Score (0-100)")
    rho = val_metrics["concordance"]["Company_Contract"]["spearman_if_vs_lof"]
    axes[1].set_title(f"B. Paradigm Concordance (IF vs LOF ρ={rho:.2f})", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.5)

    # Panel C: Bootstrap stability & Naive comparison bars
    st_comp = val_metrics["stability"]["Company_Contract"]
    st_oo = val_metrics["stability"]["Owner_Operator_or_Unclassified"]
    metrics_names = ["Company\nSpearman ρ", "Company\nTop-k Jaccard", "Owner-Op\nSpearman ρ", "Owner-Op\nTop-k Jaccard"]
    metrics_vals = [
        st_comp["mean_spearman_rho"],
        st_comp["mean_topk_jaccard"],
        st_oo["mean_spearman_rho"],
        st_oo["mean_topk_jaccard"],
    ]
    bars = axes[2].bar(metrics_names, metrics_vals, color=["#2563EB", "#1D4ED8", "#D97706", "#B45309"], width=0.58)
    axes[2].set_ylim(0, 1.12)
    axes[2].set_ylabel("Stability Score (0 - 1)")
    axes[2].set_title(f"C. Bootstrap Stability (B = {st_comp['n_bootstrap']} Resamples)", fontweight="bold")
    for b in bars:
        axes[2].text(b.get_x() + b.get_width()/2, b.get_height() + 0.025, f"{b.get_height():.3f}", ha="center", fontweight="bold", fontsize=9)

    fig.suptitle("Machine Learning Validation: Threshold Justification, Paradigm Concordance & Bootstrap Stability", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = vis_dir / "09_ml_model_comparison_and_threshold.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_10_verification_queue_summary(df: pd.DataFrame, vis_dir: Path) -> Path:
    ver = df[df["requires_verification"]].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    cat_prio = pd.crosstab(ver["verification_category"], ver["priority_level"])
    for pcol in ["High Priority", "Medium Priority", "Low Priority"]:
        if pcol not in cat_prio.columns:
            cat_prio[pcol] = 0
    cat_prio = cat_prio[["High Priority", "Medium Priority", "Low Priority"]]
    cat_prio["Total"] = cat_prio.sum(axis=1)
    cat_prio = cat_prio.sort_values("Total", ascending=True).drop(columns=["Total"])

    cat_prio.plot(
        kind="barh",
        stacked=True,
        ax=ax1,
        color={"High Priority": "#DC2626", "Medium Priority": "#F59E0B", "Low Priority": "#3B82F6"},
        edgecolor="white",
    )
    ax1.set_title(f"A. Verification Queue by Category & Priority (n = {len(ver)} / {len(df)})", fontweight="bold")
    ax1.set_xlabel("Number of Flagged Records")
    ax1.set_ylabel("")
    totals = cat_prio.sum(axis=1)
    for idx_y, val in enumerate(totals):
        ax1.text(val + 0.5, idx_y, str(int(val)), va="center", fontweight="bold", fontsize=9)
    ax1.set_xlim(0, totals.max() * 1.15)

    # Panel B: Anomaly Status breakdown & financial exposure
    st_counts = df["anomaly_status"].value_counts()
    colors_st = [PALETTE_STATUS.get(k, "#64748B") for k in st_counts.index]
    bars = ax2.barh(st_counts.index, st_counts.values, color=colors_st, edgecolor="white")
    ax2.invert_yaxis()
    ax2.set_xlabel("Record Count (All 968 Records)")
    ax2.set_title("B. Mutual-Exclusive ML vs Data-Quality Classification", fontweight="bold")
    for b in bars:
        w = b.get_width()
        ax2.text(w + 10, b.get_y() + b.get_height()/2, f"{int(w)} ({w/len(df)*100:.1f}%)", va="center", fontsize=9, fontweight="bold")
    ax2.set_xlim(0, st_counts.max() * 1.24)

    fig.suptitle("Management Action Queue: Flagged Records by Verification Reason & Priority", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = vis_dir / "10_verification_queue_executive_summary.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out

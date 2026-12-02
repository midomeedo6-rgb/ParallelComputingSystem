"""PDF Performance Report generator using ReportLab and Matplotlib."""
from __future__ import annotations

from datetime import datetime
import os
import tempfile
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from core.models import ExperimentResult
from monitoring.system_monitor import SystemMonitor


def _render_comparison_chart(experiments: List[ExperimentResult], chart_path: str) -> None:
    """Render a high-DPI 2x2 summary figure for the PDF report."""
    labels = [f"{e.config.execution_mode.value[:4]}\n({e.experiment_id[:4]})" for e in experiments[:8]]
    times = [e.execution_time_sec for e in experiments[:8]]
    speedups = [e.speedup if e.speedup is not None else 0.0 for e in experiments[:8]]
    rams = [e.ram_peak_mb for e in experiments[:8]]
    utils = [e.avg_worker_utilization_pct for e in experiments[:8]]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    palette = ["#3b82f6", "#10b981", "#8b5cf6", "#f59e0b", "#06b6d4", "#ec4899", "#6366f1", "#14b8a6"]
    bar_colors = [palette[i % len(palette)] for i in range(len(labels))]

    axes[0, 0].bar(labels, times, color=bar_colors)
    axes[0, 0].set_title("Execution Time (sec)", fontweight="bold")
    axes[0, 0].grid(axis="y", alpha=0.3)

    axes[0, 1].bar(labels, speedups, color=bar_colors)
    axes[0, 1].set_title("Speedup (Ts / Tp)", fontweight="bold")
    axes[0, 1].grid(axis="y", alpha=0.3)

    axes[1, 0].bar(labels, rams, color=bar_colors)
    axes[1, 0].set_title("Peak RAM Usage (MB)", fontweight="bold")
    axes[1, 0].grid(axis="y", alpha=0.3)

    axes[1, 1].bar(labels, utils, color=bar_colors)
    axes[1, 1].set_title("Avg Worker Utilization (%)", fontweight="bold")
    axes[1, 1].set_ylim(0, 110)
    axes[1, 1].grid(axis="y", alpha=0.3)

    for ax in axes.flat:
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)


def generate_pdf_report(experiments: List[ExperimentResult], output_path: str) -> str:
    """Create a multi-section PDF performance evaluation report for the selected experiments."""
    if not experiments:
        raise ValueError("At least one experiment is required to generate a PDF report.")

    doc = SimpleDocTemplate(
        output_path,
        pagesize=landscape(A4),
        rightMargin=1.4 * cm,
        leftMargin=1.4 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontSize=20,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = styles["BodyText"]

    hw = SystemMonitor.hardware_info()
    elements = [
        Paragraph("Parallel & Distributed Computing System - Performance Report", title_style),
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Hardware: {hw['physical_cores']} Physical / {hw['logical_cores']} Logical CPU Cores | "
            f"System RAM: {hw['total_ram_gb']} GB | Experiments Included: {len(experiments)}",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("1. Experiment Summary & Parallel Metrics", h2_style),
    ]

    table_data = [[
        "ID", "Algorithm", "Mode", "Scheduling", "Size", "Workers",
        "Chunk", "Time (s)", "Speedup", "Eff (%)", "Peak RAM (MB)", "Tasks (OK/Fail)"
    ]]
    for e in experiments:
        c = e.config
        algo_lbl = c.algorithm.value
        if c.algorithm.name == "GRAPH":
            algo_lbl = f"Graph: {c.graph_sub_algorithm.value[:18]}"
        table_data.append([
            e.experiment_id,
            algo_lbl,
            c.execution_mode.value,
            c.scheduling_strategy.value.split()[0],
            f"{c.dataset_size:,}",
            str(c.num_workers),
            f"{c.chunk_size:,}",
            f"{e.execution_time_sec:.3f}",
            f"{e.speedup:.2f}x" if e.speedup is not None else "-",
            f"{e.efficiency_pct:.1f}%" if e.efficiency_pct is not None else "-",
            f"{e.ram_peak_mb:.1f}",
            f"{e.completed_tasks}/{e.failed_tasks}",
        ])

    tbl = Table(table_data, repeatRows=1)
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("ALIGN", (4, 1), (-1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    elements.append(tbl)
    elements.append(Spacer(1, 12))

    # Render charts into temporary PNG
    with tempfile.TemporaryDirectory() as tmpdir:
        chart_file = os.path.join(tmpdir, "summary_charts.png")
        _render_comparison_chart(experiments, chart_file)
        elements.append(Paragraph("2. Visual Performance Comparison", h2_style))
        elements.append(Image(chart_file, width=24 * cm, height=14.5 * cm))
        elements.append(Spacer(1, 10))

        # Fault recovery & detailed worker notes
        fault_exps = [e for e in experiments if e.fault_recovery and e.fault_recovery.failure_simulated]
        if fault_exps:
            elements.append(Paragraph("3. Fault Tolerance & Recovery Log", h2_style))
            for fe in fault_exps:
                fr = fe.fault_recovery
                elements.append(
                    Paragraph(
                        f"<b>Experiment {fe.experiment_id}</b> ({fe.config.execution_mode.value}): "
                        f"Failed Worker: <b>{fr.failed_worker_name}</b> at {fr.failure_time_sec:.2f}s "
                        f"({fr.failure_timestamp}). Affected Tasks: {fr.affected_tasks}, "
                        f"Recovered: {fr.recovered_tasks}, Lost: {fr.lost_tasks}. "
                        f"Completed: {fr.computation_completed}. Notes: {fr.recovery_notes}",
                        body_style,
                    )
                )
                elements.append(Spacer(1, 4))

        # Algorithm output metrics for latest experiment
        latest = experiments[0]
        elements.append(Paragraph(f"4. Latest Experiment Algorithm Output ({latest.experiment_id})", h2_style))
        pretty_items = [
            f"<b>{k}:</b> {v}"
            for k, v in latest.algorithm_metrics.items()
            if k not in ("centroids", "wcss_history")
        ]
        if pretty_items:
            elements.append(Paragraph(" | ".join(pretty_items[:12]), body_style))

        doc.build(elements)

    return output_path

"""Screen 2: Algorithm Selection with domain-specific animated previews and scientific specifications."""
from __future__ import annotations

from typing import Callable, Dict
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.models import AlgorithmType
from gui.widgets import AlgoPreviewCanvas, HoverCard


ALGO_DETAILS: Dict[AlgorithmType, dict] = {
    AlgorithmType.KMEANS: {
        "badge": "UNSUPERVISED CLUSTERING",
        "accent": "#A78BFA",
        "preview": "kmeans",
        "short": "Manual Euclidean K-Means clustering with partial-sum reduction and WCSS convergence.",
        "description": (
            "<h3>Large-Scale K-Means Clustering (Manual Implementation)</h3>"
            "<p>Partitions <i>N</i> multi-dimensional numerical points into <i>K</i> clusters by iteratively "
            "computing Euclidean distances <code>d(x, c) = sqrt(sum((x_j - c_j)^2))</code>, assigning each point "
            "to its nearest centroid, and updating centroids <code>C_k = (1/N_k) * sum(x_i)</code> until convergence.</p>"
            "<ul>"
            "<li><b>Execution Modes:</b> Sequential (single process) • Multiprocessing (chunked partial sums) • Dask Distributed (fault-tolerant chunk map-reduce).</li>"
            "<li><b>Dataset Scales:</b> 10,000 | 100,000 | 1,000,000 points across K = 3, 5, 10 (validated against scikit-learn).</li>"
            "<li><b>Characteristics:</b> Iterative synchronization barrier per iteration; compute-bound distance matrix with low reduction payload.</li>"
            "</ul>"
        ),
    },
    AlgorithmType.GRAPH: {
        "badge": "NETWORK ANALYTICS",
        "accent": "#34D399",
        "preview": "graph",
        "short": "Manual BFS, Shortest Path (Unweighted & Dijkstra), PageRank, and Degree Centrality.",
        "description": (
            "<h3>Large-Scale Graph Processing (4 Manual Algorithms)</h3>"
            "<p>Analyzes directed or undirected networks (Sparse, Medium, Dense) without calling NetworkX in the core engine:</p>"
            "<ul>"
            "<li><b>Breadth-First Search (BFS):</b> Queue-based traversal tracking visit order and reachability; parallelized across source batches.</li>"
            "<li><b>Shortest Path:</b> Unweighted BFS Shortest Path and Weighted Binary-Heap Dijkstra across source-target pairs.</li>"
            "<li><b>PageRank:</b> Iterative power method <code>PR(v) = (1-d)/N + d * sum(PR(u)/L(u))</code> with dangling-node mass handling and inter-iteration sync.</li>"
            "<li><b>Degree Centrality:</b> Normalized <code>C_in(v) = InDegree(v)/(N-1)</code> and <code>C_out(v) = OutDegree(v)/(N-1)</code>.</li>"
            "</ul>"
        ),
    },
    AlgorithmType.MONTE_CARLO: {
        "badge": "STOCHASTIC SIMULATION",
        "accent": "#67C5E8",
        "preview": "monte_carlo",
        "short": "Millions of independent portfolio scenarios estimating Return, Loss Probability, VaR 95%, and Worst-Case.",
        "description": (
            "<h3>Large-Scale Financial Monte Carlo Simulation</h3>"
            "<p>Simulates random market returns <code>R_i ~ N(mu*T, sigma^2*T)</code> and portfolio outcomes "
            "<code>V_i = V_0*(1 + R_i)</code>, <code>P_i = V_i - V_0</code> using independent per-task "
            "<code>np.random.SeedSequence</code> streams so parallel workers never overlap random numbers.</p>"
            "<ul>"
            "<li><b>Risk Metrics:</b> Average Return, Loss Probability <code>P(P_i &lt; 0)</code>, Value at Risk <code>VaR_95% = -Q_0.05(P)</code>, CVaR, and Worst-Case.</li>"
            "<li><b>Dataset Scales:</b> 100,000 | 1,000,000 | 10,000,000 independent simulations.</li>"
            "<li><b>Characteristics:</b> Embarrassingly parallel with zero inter-iteration barriers and near-linear scaling on large workloads.</li>"
            "</ul>"
        ),
    },
}


class _AlgorithmHoverCard(HoverCard):
    """Algorithm card that gently animates its preview canvas on hover."""

    def __init__(self, preview: AlgoPreviewCanvas) -> None:
        super().__init__()
        self._preview = preview

    def enterEvent(self, event) -> None:
        self._preview.set_hovered(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._preview.set_hovered(False)
        super().leaveEvent(event)


class AlgorithmSelectionScreen(QWidget):
    """Screen 2: Select one of the 3 computational problem suites and inspect specifications."""

    def __init__(self, on_configure_algorithm: Callable[[AlgorithmType], None]) -> None:
        super().__init__()
        self.on_configure_algorithm = on_configure_algorithm
        self.selected_algo = AlgorithmType.KMEANS
        self._cards: Dict[AlgorithmType, _AlgorithmHoverCard] = {}
        self._previews: list[AlgoPreviewCanvas] = []
        self._init_ui()
        self.select_algorithm(AlgorithmType.KMEANS)

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        hdr = QLabel("Algorithm Selection")
        hdr.setProperty("class", "PageTitle")
        sub = QLabel("Select a computational problem suite to inspect its mathematical formulation, scaling behavior, and configure an experiment.")
        sub.setProperty("class", "Muted")
        root.addWidget(hdr)
        root.addWidget(sub)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(14)

        for algo in [AlgorithmType.KMEANS, AlgorithmType.GRAPH, AlgorithmType.MONTE_CARLO]:
            info = ALGO_DETAILS[algo]
            preview = AlgoPreviewCanvas(info["preview"])
            self._previews.append(preview)

            card = _AlgorithmHoverCard(preview)
            lay = QVBoxLayout(card)
            lay.setContentsMargins(18, 16, 18, 16)
            lay.setSpacing(8)

            badge = QLabel(info["badge"])
            badge.setStyleSheet(
                f"color: {info['accent']}; font-size: 10.5px; font-weight: 800; letter-spacing: 0.8px;"
            )
            title = QLabel(algo.value)
            title.setStyleSheet("font-size: 16.5px; font-weight: 700;")
            short = QLabel(info["short"])
            short.setProperty("class", "Muted")
            short.setWordWrap(True)

            btn_pick = QPushButton("Select Suite")
            btn_pick.setCursor(Qt.PointingHandCursor)
            btn_pick.clicked.connect(lambda _chk=False, a=algo: self.select_algorithm(a))

            lay.addWidget(badge)
            lay.addWidget(title)
            lay.addWidget(preview)
            lay.addWidget(short)
            lay.addStretch()
            lay.addWidget(btn_pick)

            self._cards[algo] = card
            cards_row.addWidget(card, 1)

        root.addLayout(cards_row)

        detail_card = QFrame()
        detail_card.setProperty("class", "Card")
        d_lay = QVBoxLayout(detail_card)
        d_lay.setContentsMargins(20, 16, 20, 16)
        d_lay.setSpacing(10)

        self.lbl_detail = QLabel()
        self.lbl_detail.setWordWrap(True)
        self.lbl_detail.setTextFormat(Qt.RichText)
        self.lbl_detail.setStyleSheet("font-size: 13px; line-height: 1.48;")

        act_row = QHBoxLayout()
        act_row.addStretch()
        self.btn_proceed = QPushButton("Configure Selected Experiment  ›")
        self.btn_proceed.setProperty("class", "Primary")
        self.btn_proceed.setMinimumHeight(38)
        self.btn_proceed.setCursor(Qt.PointingHandCursor)
        self.btn_proceed.clicked.connect(lambda: self.on_configure_algorithm(self.selected_algo))
        act_row.addWidget(self.btn_proceed)

        d_lay.addWidget(self.lbl_detail)
        d_lay.addStretch()
        d_lay.addLayout(act_row)
        root.addWidget(detail_card, stretch=1)

    def set_theme(self, is_dark: bool) -> None:
        for p in self._previews:
            p.set_theme(is_dark)

    def select_algorithm(self, algo: AlgorithmType) -> None:
        self.selected_algo = algo
        for a, card in self._cards.items():
            card.set_selected(a == algo)
        self.lbl_detail.setText(ALGO_DETAILS[algo]["description"])
        self.btn_proceed.setText(f"Configure {algo.value}  ›")

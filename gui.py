#!/usr/bin/env python3
"""
Article Research Assistant — PyQt6 Desktop GUI.

Запуск:
    python gui.py
"""

import sys
import os
import subprocess
import platform

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("QtAgg")

from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QFrame,
    QMessageBox,
    QGroupBox,
    QTabWidget,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QUrl
from PyQt6.QtGui import QDesktopServices

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

from src.agent import ResearchAgent
from src.arxiv_search import ArticleInfo
from src.summarizer import ArticleSummary
from src.uniqueness import UniquenessResult


# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

# Цвета (Catppuccin Mocha)
C_BASE = "#1e1e2e"
C_SURFACE0 = "#313244"
C_SURFACE1 = "#45475a"
C_OVERLAY0 = "#6c7086"
C_SUBTEXT = "#a6adc8"
C_TEXT = "#cdd6f4"
C_BLUE = "#89b4fa"
C_GREEN = "#a6e3a1"
C_PINK = "#f5c2e7"
C_PEACH = "#fab387"
C_RED = "#f38ba8"
C_LAVENDER = "#b4befe"

BAR_COLORS = [C_BLUE, C_GREEN, C_PINK, C_PEACH, C_LAVENDER, C_RED]


# ---------------------------------------------------------------------------
# Стили
# ---------------------------------------------------------------------------
STYLESHEET = """
QMainWindow {
    background-color: #1e1e2e;
}
QWidget {
    color: #cdd6f4;
    font-family: "Segoe UI", "SF Pro Display", "Helvetica Neue", sans-serif;
    font-size: 13px;
}
QLabel#titleLabel {
    font-size: 20px;
    font-weight: bold;
    color: #89b4fa;
    padding: 0;
}
QLabel#subtitleLabel {
    font-size: 12px;
    color: #a6adc8;
    padding: 0;
}
QLineEdit {
    background-color: #313244;
    border: 2px solid #45475a;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    color: #cdd6f4;
    selection-background-color: #89b4fa;
}
QLineEdit:focus {
    border-color: #89b4fa;
}
QPushButton#searchBtn {
    background-color: #89b4fa;
    color: #1e1e2e;
    border: none;
    border-radius: 8px;
    padding: 8px 20px;
    font-size: 13px;
    font-weight: bold;
}
QPushButton#searchBtn:hover {
    background-color: #b4d0fb;
}
QPushButton#searchBtn:pressed {
    background-color: #74a8f7;
}
QPushButton#searchBtn:disabled {
    background-color: #45475a;
    color: #6c7086;
}
QPushButton#fileBtn {
    background-color: #a6e3a1;
    color: #1e1e2e;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-size: 12px;
    font-weight: bold;
}
QPushButton#fileBtn:hover {
    background-color: #c4eec1;
}
QProgressBar {
    background-color: #313244;
    border: none;
    border-radius: 6px;
    height: 8px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #89b4fa;
    border-radius: 6px;
}
QLabel#statusLabel {
    color: #a6adc8;
    font-size: 12px;
    padding: 2px 0;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QFrame#articleCard {
    background-color: #313244;
    border: 1px solid #45475a;
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 8px;
}
QFrame#articleCard:hover {
    border-color: #89b4fa;
}
QLabel#articleTitle {
    font-size: 14px;
    font-weight: bold;
    color: #89b4fa;
}
QLabel#articleMeta {
    font-size: 11px;
    color: #a6adc8;
}
QLabel#sectionHeader {
    font-size: 12px;
    font-weight: bold;
    color: #f5c2e7;
    padding-top: 6px;
}
QLabel#articleBody {
    font-size: 12px;
    color: #bac2de;
    line-height: 1.5;
}
QPushButton#pdfBtn {
    background-color: transparent;
    color: #89b4fa;
    border: 1px solid #89b4fa;
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 11px;
}
QPushButton#pdfBtn:hover {
    background-color: #89b4fa;
    color: #1e1e2e;
}
QGroupBox {
    border: 1px solid #45475a;
    border-radius: 8px;
    margin-top: 6px;
    padding-top: 14px;
    font-weight: bold;
    color: #cdd6f4;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QTabWidget::pane {
    border: 1px solid #45475a;
    border-radius: 6px;
    background-color: #1e1e2e;
}
QTabBar::tab {
    background-color: #313244;
    color: #a6adc8;
    padding: 8px 18px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #45475a;
    color: #89b4fa;
    font-weight: bold;
}
"""


# ---------------------------------------------------------------------------
# Matplotlib chart widget
# ---------------------------------------------------------------------------
class StatsChartWidget(QWidget):
    """Виджет с двумя графиками: bar chart сходства + кольцо уникальности."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(320)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.figure = Figure(figsize=(10, 3.5), dpi=100, facecolor=C_BASE)
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

    def draw_charts(self, result: UniquenessResult):
        """Отрисовывает графики по данным UniquenessResult."""
        self.figure.clear()

        # ---------- Левый: горизонтальный bar chart ----------
        ax_bar = self.figure.add_subplot(121)
        ax_bar.set_facecolor(C_BASE)

        titles = [s.title[:45] + ("..." if len(s.title) > 45 else "")
                  for s in result.per_article]
        values = [s.similarity_pct for s in result.per_article]
        y_pos = np.arange(len(titles))

        colors = [BAR_COLORS[i % len(BAR_COLORS)] for i in range(len(values))]

        bars = ax_bar.barh(y_pos, values, color=colors, height=0.6, edgecolor="none")
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(titles, fontsize=8, color=C_TEXT)
        ax_bar.set_xlabel("Сходство, %", fontsize=9, color=C_SUBTEXT)
        ax_bar.set_title("Сходство с найденными статьями", fontsize=11,
                         color=C_TEXT, fontweight="bold", pad=10)
        ax_bar.set_xlim(0, 100)
        ax_bar.invert_yaxis()

        # Значения на барах
        for bar, val in zip(bars, values):
            ax_bar.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1f}%", va="center", fontsize=8, color=C_TEXT)

        ax_bar.tick_params(axis="x", colors=C_OVERLAY0, labelsize=8)
        ax_bar.tick_params(axis="y", colors=C_TEXT, labelsize=8)
        for spine in ax_bar.spines.values():
            spine.set_color(C_SURFACE1)

        # ---------- Правый: кольцевая диаграмма уникальности ----------
        ax_ring = self.figure.add_subplot(122)
        ax_ring.set_facecolor(C_BASE)

        uniqueness = result.overall_uniqueness
        remainder = 100 - uniqueness

        # Цвет кольца зависит от уникальности
        if uniqueness >= 70:
            ring_color = C_GREEN
        elif uniqueness >= 40:
            ring_color = C_PEACH
        else:
            ring_color = C_RED

        wedges, _ = ax_ring.pie(
            [uniqueness, remainder],
            colors=[ring_color, C_SURFACE0],
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.3, edgecolor=C_BASE, linewidth=2),
        )

        # Текст в центре
        ax_ring.text(0, 0.05, f"{uniqueness:.1f}%",
                     ha="center", va="center",
                     fontsize=28, fontweight="bold", color=ring_color)
        ax_ring.text(0, -0.22, "уникальность",
                     ha="center", va="center",
                     fontsize=10, color=C_SUBTEXT)
        ax_ring.set_title("Уникальность темы", fontsize=11,
                          color=C_TEXT, fontweight="bold", pad=10)

        self.figure.tight_layout(pad=2.0)
        self.canvas.draw()


# ---------------------------------------------------------------------------
# Worker-поток (использует ReAct-агента)
# ---------------------------------------------------------------------------
class ResearchWorker(QThread):
    """Фоновый поток: запускает ReAct-агента и транслирует события в GUI."""

    progress = pyqtSignal(int, str)
    article_found = pyqtSignal(object, object)        # ArticleInfo, ArticleSummary
    stats_ready = pyqtSignal(object)                   # UniquenessResult
    finished_ok = pyqtSignal(str, object)              # report_path, analysis
    error = pyqtSignal(str)

    def __init__(self, user_query: str):
        super().__init__()
        self.user_query = user_query

    def _on_agent_event(self, event_type: str, data: dict):
        """Callback от ResearchToolkit — транслирует события в Qt-сигналы."""
        if event_type == "progress":
            self.progress.emit(data.get("pct", 0), data.get("text", ""))
        elif event_type == "article_found":
            self.article_found.emit(data["article"], data["summary"])
        elif event_type == "stats_ready":
            self.stats_ready.emit(data["result"])

    def run(self):
        try:
            self.progress.emit(5, "Запуск ReAct-агента...")

            agent = ResearchAgent(
                max_articles=6,
                output_dir="output",
                callback=self._on_agent_event,
                verbose=False,   # В GUI не нужен консольный вывод
            )

            result = agent.research(self.user_query)

            if not result.report_path:
                self.error.emit("Агент не сгенерировал отчёт. Попробуйте другую тему.")
                return

            self.progress.emit(100, "Готово!")
            self.finished_ok.emit(result.report_path, result.analysis)

        except Exception as e:
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Виджет карточки статьи
# ---------------------------------------------------------------------------
class ArticleCard(QFrame):
    """Карточка одной статьи."""

    def __init__(self, idx: int, article: ArticleInfo, summary: ArticleSummary):
        super().__init__()
        self.setObjectName("articleCard")
        self._build(idx, article, summary)

    def _build(self, idx: int, article: ArticleInfo, summary: ArticleSummary):
        layout = QVBoxLayout(self)
        layout.setSpacing(4)

        # Заголовок
        title = QLabel(f"{idx}. {article.title}")
        title.setObjectName("articleTitle")
        title.setWordWrap(True)
        layout.addWidget(title)

        # Мета
        authors = ", ".join(article.authors[:4])
        if len(article.authors) > 4:
            authors += f" и ещё {len(article.authors) - 4}"
        meta = QLabel(f"{authors}  |  {article.published}  |  {', '.join(article.categories)}")
        meta.setObjectName("articleMeta")
        meta.setWordWrap(True)
        layout.addWidget(meta)

        # Кнопка PDF
        btn_row = QHBoxLayout()
        pdf_btn = QPushButton(f"PDF  ({article.arxiv_id})")
        pdf_btn.setObjectName("pdfBtn")
        pdf_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        pdf_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(article.pdf_url)))
        btn_row.addWidget(pdf_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        # Секции
        self._section(layout, "Резюме (AI)", summary.summary)
        findings_text = "\n".join(f"  \u2022 {f}" for f in summary.key_findings)
        self._section(layout, "Ключевые выводы", findings_text)
        methods_text = "\n".join(f"  \u2022 {m}" for m in summary.methods)
        self._section(layout, "Методы", methods_text)
        self._section(layout, "Релевантность", summary.relevance)

    @staticmethod
    def _section(layout: QVBoxLayout, header: str, body: str):
        h = QLabel(header)
        h.setObjectName("sectionHeader")
        layout.addWidget(h)
        b = QLabel(body)
        b.setObjectName("articleBody")
        b.setWordWrap(True)
        layout.addWidget(b)


# ---------------------------------------------------------------------------
# Главное окно
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Article Research Assistant — ReAct Agent")
        self.setMinimumSize(900, 750)
        self.resize(1100, 850)
        self.worker = None
        self._article_idx = 0
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 12, 20, 12)
        root.setSpacing(6)

        # --- Заголовок ---
        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("Article Research Assistant")
        title.setObjectName("titleLabel")
        header.addWidget(title)
        subtitle = QLabel("ReAct Agent — Mistral AI + arXiv")
        subtitle.setObjectName("subtitleLabel")
        header.addWidget(subtitle)
        header.addStretch()
        root.addLayout(header)

        # --- Поле ввода + кнопка ---
        input_row = QHBoxLayout()
        self.query_input = QLineEdit()
        self.query_input.setPlaceholderText("Введите тему статьи, которую хотите написать...")
        self.query_input.returnPressed.connect(self._on_search)
        input_row.addWidget(self.query_input)

        self.search_btn = QPushButton("Найти")
        self.search_btn.setObjectName("searchBtn")
        self.search_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.search_btn.clicked.connect(self._on_search)
        input_row.addWidget(self.search_btn)
        root.addLayout(input_row)

        # --- Прогресс ---
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        root.addWidget(self.progress_bar)

        self.status_label = QLabel("Готов к работе")
        self.status_label.setObjectName("statusLabel")
        root.addWidget(self.status_label)

        # --- Табы: Статистика | Статьи ---
        self.tabs = QTabWidget()
        self.tabs.setVisible(False)

        # Вкладка «Статистика»
        self.stats_widget = StatsChartWidget()
        self.tabs.addTab(self.stats_widget, "Статистика уникальности")

        # Вкладка «Статьи»
        self.articles_scroll = QScrollArea()
        self.articles_scroll.setWidgetResizable(True)
        self.articles_container = QWidget()
        self.articles_layout = QVBoxLayout(self.articles_container)
        self.articles_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.articles_layout.setSpacing(10)
        self.articles_scroll.setWidget(self.articles_container)
        self.tabs.addTab(self.articles_scroll, "Найденные статьи")

        root.addWidget(self.tabs, stretch=1)

        # --- Панель файлов (только отчёт .txt) ---
        self.files_group = QGroupBox("Файл отчёта")
        files_lay = QHBoxLayout(self.files_group)

        self.report_btn = QPushButton("Открыть отчёт (.txt)")
        self.report_btn.setObjectName("fileBtn")
        self.report_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.report_btn.clicked.connect(self._open_report)
        files_lay.addWidget(self.report_btn)

        files_lay.addStretch()
        self.files_group.setVisible(False)
        root.addWidget(self.files_group)

        self._report_path = ""

    # ---- Слоты ------------------------------------------------------------
    def _on_search(self):
        query = self.query_input.text().strip()
        if not query:
            return

        self._clear_results()
        self.files_group.setVisible(False)
        self.tabs.setVisible(False)
        self._article_idx = 0

        self.search_btn.setEnabled(False)
        self.query_input.setEnabled(False)
        self.progress_bar.setValue(0)

        self.worker = ResearchWorker(query)
        self.worker.progress.connect(self._on_progress)
        self.worker.article_found.connect(self._on_article)
        self.worker.stats_ready.connect(self._on_stats)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, pct: int, text: str):
        self.progress_bar.setValue(pct)
        self.status_label.setText(text)

    def _on_article(self, article: ArticleInfo, summary: ArticleSummary):
        self._article_idx += 1
        card = ArticleCard(self._article_idx, article, summary)
        self.articles_layout.addWidget(card)
        # Показываем вкладку статей, если ещё не видна
        if not self.tabs.isVisible():
            self.tabs.setVisible(True)
            self.tabs.setCurrentIndex(1)

    def _on_stats(self, result: UniquenessResult):
        """Графики готовы — показываем вкладку статистики."""
        self.stats_widget.draw_charts(result)
        self.tabs.setVisible(True)
        self.tabs.setCurrentIndex(0)  # Переключить на статистику

    def _on_finished(self, report_path: str, analysis: object):
        self._report_path = report_path

        self.report_btn.setText(f"Открыть отчёт  ({os.path.basename(report_path)})")
        self.files_group.setVisible(True)

        self.search_btn.setEnabled(True)
        self.query_input.setEnabled(True)
        self.status_label.setText(
            f"Готово! Найдено {self._article_idx} статей. Отчёт: {report_path}"
        )

    def _on_error(self, msg: str):
        self.search_btn.setEnabled(True)
        self.query_input.setEnabled(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Ошибка")
        QMessageBox.warning(self, "Ошибка", msg)

    def _clear_results(self):
        while self.articles_layout.count():
            item = self.articles_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    # ---- Открытие файлов --------------------------------------------------
    def _open_report(self):
        self._open_file(self._report_path)

    @staticmethod
    def _open_file(path: str):
        if not path or not os.path.isfile(path):
            return
        abs_path = os.path.abspath(path)
        if platform.system() == "Darwin":
            subprocess.Popen(["open", abs_path])
        elif platform.system() == "Windows":
            os.startfile(abs_path)
        else:
            subprocess.Popen(["xdg-open", abs_path])


# ---------------------------------------------------------------------------
# Запуск
# ---------------------------------------------------------------------------
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

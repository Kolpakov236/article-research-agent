"""Инструменты (tools) для ReAct-агента исследования научных статей."""

from typing import Callable, Optional
from langchain_core.tools import tool

from .query_analyzer import QueryAnalyzer, QueryAnalysisResult
from .arxiv_search import ArxivSearcher, ArticleInfo
from .summarizer import ArticleSummarizer, ArticleSummary
from .uniqueness import UniquenessAnalyzer, UniquenessResult
from .file_generator import ReportGenerator


class ResearchToolkit:
    """
    Набор инструментов для исследовательского агента.

    Хранит общее состояние (найденные статьи, резюме, анализ запроса)
    и предоставляет tool-функции, которые агент вызывает через tool-calling.

    Args:
        output_dir: Директория для сохранения отчётов.
        max_articles: Максимальное количество статей.
        callback: Опциональный callback(event_type: str, data: dict)
                  для интеграции с GUI.
    """

    def __init__(
        self,
        output_dir: str = "output",
        max_articles: int = 6,
        callback: Optional[Callable] = None,
    ):
        self.output_dir = output_dir
        self.max_articles = max_articles
        self.callback = callback

        # Общее состояние между инструментами
        self.analysis: Optional[QueryAnalysisResult] = None
        self.articles: list[ArticleInfo] = []
        self.summaries: list[tuple[ArticleInfo, ArticleSummary]] = []
        self.uniqueness_result: Optional[UniquenessResult] = None
        self.report_path: Optional[str] = None
        self._seen_ids: set[str] = set()

        # Компоненты (создаются лениво, чтобы не грузить LLM при импорте)
        self._query_analyzer: Optional[QueryAnalyzer] = None
        self._arxiv_searcher: Optional[ArxivSearcher] = None
        self._summarizer: Optional[ArticleSummarizer] = None
        self._uniqueness_analyzer: Optional[UniquenessAnalyzer] = None
        self._report_generator: Optional[ReportGenerator] = None

    # ------------------------------------------------------------------
    # Ленивая инициализация компонентов
    # ------------------------------------------------------------------
    @property
    def query_analyzer(self) -> QueryAnalyzer:
        if self._query_analyzer is None:
            self._query_analyzer = QueryAnalyzer()
        return self._query_analyzer

    @property
    def arxiv_searcher(self) -> ArxivSearcher:
        if self._arxiv_searcher is None:
            self._arxiv_searcher = ArxivSearcher(max_results_per_query=5)
        return self._arxiv_searcher

    @property
    def summarizer(self) -> ArticleSummarizer:
        if self._summarizer is None:
            self._summarizer = ArticleSummarizer()
        return self._summarizer

    @property
    def uniqueness_analyzer(self) -> UniquenessAnalyzer:
        if self._uniqueness_analyzer is None:
            self._uniqueness_analyzer = UniquenessAnalyzer()
        return self._uniqueness_analyzer

    @property
    def report_generator(self) -> ReportGenerator:
        if self._report_generator is None:
            self._report_generator = ReportGenerator(output_dir=self.output_dir)
        return self._report_generator

    # ------------------------------------------------------------------
    # Callback-хелпер
    # ------------------------------------------------------------------
    def _emit(self, event_type: str, data: dict):
        """Отправляет событие через callback (если задан)."""
        if self.callback:
            self.callback(event_type, data)

    # ------------------------------------------------------------------
    # Создание списка tools для агента
    # ------------------------------------------------------------------
    def get_tools(self) -> list:
        """Возвращает список LangChain-tools, привязанных к этому toolkit."""

        toolkit = self  # замыкание

        @tool
        def analyze_query(query: str) -> str:
            """Analyze user query and extract English keywords and search queries for arXiv.
            Call this first to understand the research topic.
            Input: the user's research topic (any language).
            Output: extracted keywords, search queries, and topic summary."""
            toolkit._emit("progress", {"pct": 10, "text": "Анализ запроса..."})
            result = toolkit.query_analyzer.analyze(query)
            toolkit.analysis = result
            toolkit._emit("progress", {"pct": 15, "text": f"Тема: {result.topic_summary}"})
            return (
                f"Тема: {result.topic_summary}\n"
                f"Ключевые слова: {', '.join(result.keywords)}\n"
                f"Поисковые запросы для arXiv:\n"
                + "\n".join(f"  - {q}" for q in result.search_queries)
            )

        @tool
        def search_arxiv(search_query: str) -> str:
            """Search arXiv for scientific articles using ONE search query.
            Call this tool multiple times with different queries to find more articles.
            Input: a single English search query.
            Output: list of found articles (titles, authors, dates)."""
            toolkit._emit("progress", {"pct": 25, "text": f"Поиск: {search_query[:50]}..."})
            found = toolkit.arxiv_searcher.search(search_query)

            new_articles = []
            for article in found:
                if article.arxiv_id not in toolkit._seen_ids:
                    toolkit._seen_ids.add(article.arxiv_id)
                    toolkit.articles.append(article)
                    new_articles.append(article)

            # Ограничиваем общее количество
            if len(toolkit.articles) > toolkit.max_articles:
                toolkit.articles = toolkit.articles[: toolkit.max_articles]

            total = len(toolkit.articles)
            new_count = len(new_articles)
            toolkit._emit("progress", {"pct": 35, "text": f"Найдено {total} статей"})

            if not new_articles:
                return f"Ничего нового не найдено по запросу '{search_query}'. Всего статей: {total}."

            lines = [f"Найдено {new_count} новых статей (всего: {total}):"]
            for i, a in enumerate(new_articles, 1):
                authors = ", ".join(a.authors[:3])
                lines.append(f"  {i}. {a.title} ({authors}, {a.published})")
            return "\n".join(lines)

        @tool
        def summarize_articles() -> str:
            """Summarize all found articles that have not been summarized yet.
            Must be called after search_arxiv.
            No input needed.
            Output: summaries for each article."""
            unsummarized = [
                a for a in toolkit.articles
                if not any(art.arxiv_id == a.arxiv_id for art, _ in toolkit.summaries)
            ]

            if not unsummarized:
                return "Все статьи уже суммаризированы."

            toolkit._emit("progress", {"pct": 45, "text": f"Суммаризация {len(unsummarized)} статей..."})

            results_text = []
            for i, article in enumerate(unsummarized, 1):
                toolkit._emit(
                    "progress",
                    {"pct": 45 + int((i / len(unsummarized)) * 25),
                     "text": f"Суммаризация {i}/{len(unsummarized)}"},
                )
                try:
                    summary = toolkit.summarizer.summarize(article)
                except Exception:
                    summary = ArticleSummary(
                        summary=f"Не удалось создать резюме. Аннотация: {article.abstract[:200]}...",
                        key_findings=["Данные недоступны"],
                        methods=["Данные недоступны"],
                        relevance="Требуется ручной анализ",
                    )

                toolkit.summaries.append((article, summary))
                toolkit._emit("article_found", {"article": article, "summary": summary})

                results_text.append(
                    f"--- {article.title} ---\n"
                    f"Резюме: {summary.summary}\n"
                    f"Ключевые выводы: {'; '.join(summary.key_findings)}\n"
                    f"Методы: {'; '.join(summary.methods)}\n"
                    f"Релевантность: {summary.relevance}"
                )

            return f"Суммаризировано {len(unsummarized)} статей:\n\n" + "\n\n".join(results_text)

        @tool
        def assess_uniqueness() -> str:
            """Assess the uniqueness of the research topic relative to found articles.
            Must be called after summarize_articles.
            No input needed.
            Output: uniqueness score and per-article similarity."""
            if not toolkit.articles:
                return "Нет статей для анализа уникальности."
            if toolkit.analysis is None:
                return "Сначала выполните analyze_query."

            toolkit._emit("progress", {"pct": 75, "text": "Анализ уникальности..."})

            result = toolkit.uniqueness_analyzer.analyze(
                user_query=toolkit.analysis.topic_summary,
                topic_summary=toolkit.analysis.topic_summary,
                keywords=toolkit.analysis.keywords,
                articles=toolkit.articles,
            )
            toolkit.uniqueness_result = result
            toolkit._emit("stats_ready", {"result": result})

            lines = [f"Общая уникальность темы: {result.overall_uniqueness}%\n"]
            lines.append("Сходство с найденными статьями:")
            for s in result.per_article:
                lines.append(f"  - {s.title[:60]}: {s.similarity_pct}%")
            return "\n".join(lines)

        @tool
        def generate_report(user_query: str) -> str:
            """Generate and save a .txt research report with all found and summarized articles.
            Must be called last, after summarize_articles.
            Input: the original user query.
            Output: path to the saved report file."""
            if not toolkit.summaries:
                return "Нет суммаризированных статей для отчёта. Сначала вызовите summarize_articles."
            if toolkit.analysis is None:
                return "Сначала выполните analyze_query."

            toolkit._emit("progress", {"pct": 90, "text": "Генерация отчёта..."})

            report_path = toolkit.report_generator.save_report(
                user_query=user_query,
                analysis=toolkit.analysis,
                articles_with_summaries=toolkit.summaries,
            )
            toolkit.report_path = report_path
            toolkit._emit("progress", {"pct": 100, "text": "Готово!"})

            return f"Отчёт успешно сохранён: {report_path}"

        return [
            analyze_query,
            search_arxiv,
            summarize_articles,
            assess_uniqueness,
            generate_report,
        ]

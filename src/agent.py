"""ReAct-агент для поиска и анализа научных статей.

Агент использует tool-calling: LLM сам решает, какой инструмент вызвать
и в каком порядке. Это даёт гибкость — например, повторный поиск с
другими ключевыми словами, если первый не дал результатов.
"""

from typing import Optional, Callable
from dataclasses import dataclass, field

from langgraph.prebuilt import create_react_agent

from .llm import get_llm_for_agent
from .tools import ResearchToolkit
from .query_analyzer import QueryAnalysisResult
from .arxiv_search import ArticleInfo
from .summarizer import ArticleSummary
from .uniqueness import UniquenessResult


@dataclass
class ResearchResult:
    """Результат исследования."""

    user_query: str
    analysis: Optional[QueryAnalysisResult] = None
    articles_with_summaries: list[tuple[ArticleInfo, ArticleSummary]] = field(
        default_factory=list
    )
    uniqueness: Optional[UniquenessResult] = None
    report_path: Optional[str] = None
    agent_output: str = ""


# Системный промпт для агента
AGENT_SYSTEM_PROMPT = """\
Ты — исследовательский ассистент. Твоя задача — помочь пользователю найти \
и проанализировать научные статьи по его теме.

У тебя есть инструменты:
- analyze_query — анализ запроса и извлечение ключевых слов / поисковых запросов
- search_arxiv — поиск статей в arXiv по ОДНОМУ поисковому запросу
- summarize_articles — суммаризация всех найденных статей
- assess_uniqueness — оценка уникальности темы
- generate_report — генерация и сохранение .txt отчёта

Рекомендуемый порядок работы:
1. Вызови analyze_query, чтобы получить ключевые слова и поисковые запросы.
2. Вызови search_arxiv для КАЖДОГО поискового запроса (обычно 2-3 раза).
   Если найдено мало статей — придумай дополнительные запросы и поищи ещё.
3. Вызови summarize_articles, чтобы создать резюме найденных статей.
4. Вызови assess_uniqueness, чтобы оценить уникальность темы.
5. Вызови generate_report, чтобы сохранить итоговый .txt отчёт.

ВАЖНО:
- Всегда завершай работу вызовом generate_report.
- Отвечай пользователю на русском языке.
- В финальном ответе укажи путь к сохранённому отчёту и краткие итоги.\
"""


class ResearchAgent:
    """
    ReAct-агент для поиска и анализа научных статей.

    Использует langgraph create_react_agent: LLM (Mistral Large) сам
    выбирает, какой инструмент вызвать, читает результат и решает, что делать дальше.
    """

    def __init__(
        self,
        max_articles: int = 6,
        output_dir: str = "output",
        callback: Optional[Callable] = None,
        verbose: bool = True,
    ):
        """
        Инициализация агента.

        Args:
            max_articles: Максимальное количество статей.
            output_dir: Директория для сохранения отчётов.
            callback: callback(event_type, data) для интеграции с GUI.
            verbose: Показывать ли цепочку рассуждений агента в консоли.
        """
        self.verbose = verbose

        # Toolkit хранит состояние и предоставляет инструменты
        self.toolkit = ResearchToolkit(
            output_dir=output_dir,
            max_articles=max_articles,
            callback=callback,
        )
        tools = self.toolkit.get_tools()

        # LLM с поддержкой tool-calling
        llm = get_llm_for_agent()

        # Создаём ReAct-агента через langgraph
        self.agent = create_react_agent(
            model=llm,
            tools=tools,
            prompt=AGENT_SYSTEM_PROMPT,
        )

    def research(self, user_query: str) -> ResearchResult:
        """
        Запускает ReAct-агента для исследования темы.

        Агент сам решает, какие инструменты вызвать и в каком порядке.

        Args:
            user_query: Запрос пользователя (тема статьи).

        Returns:
            ResearchResult с найденными статьями, резюме, уникальностью и путём к отчёту.
        """
        # Сбрасываем состояние toolkit перед новым запуском
        self.toolkit.analysis = None
        self.toolkit.articles = []
        self.toolkit.summaries = []
        self.toolkit.uniqueness_result = None
        self.toolkit.report_path = None
        self.toolkit._seen_ids = set()

        # Запускаем агента
        result = self.agent.invoke(
            {"messages": [{"role": "user", "content": user_query}]}
        )

        # Извлекаем финальный ответ агента
        messages = result.get("messages", [])
        agent_output = ""
        if messages:
            last_msg = messages[-1]
            if hasattr(last_msg, "content"):
                agent_output = last_msg.content
            elif isinstance(last_msg, dict):
                agent_output = last_msg.get("content", "")

        return ResearchResult(
            user_query=user_query,
            analysis=self.toolkit.analysis,
            articles_with_summaries=self.toolkit.summaries,
            uniqueness=self.toolkit.uniqueness_result,
            report_path=self.toolkit.report_path,
            agent_output=agent_output,
        )

"""Модуль суммаризации научных статей."""

from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from .llm import get_llm_for_summarization
from .arxiv_search import ArticleInfo


class ArticleSummary(BaseModel):
    """Резюме статьи."""
    
    summary: str = Field(description="Краткое резюме статьи на русском (3-5 предложений)")
    key_findings: List[str] = Field(description="Ключевые выводы и находки (3-5 пунктов)")
    methods: List[str] = Field(description="Основные методы и подходы (2-3 пункта)")
    relevance: str = Field(description="Почему эта статья может быть полезна для исследования")


class ArticleSummarizer:
    """Суммаризатор научных статей с использованием LLM."""
    
    SYSTEM_PROMPT = """Ты - эксперт по анализу научных статей. Твоя задача - создавать краткие, 
информативные резюме научных публикаций на русском языке.

При анализе статьи:
1. Выдели главную идею и цель исследования
2. Определи ключевые методы и подходы
3. Сформулируй основные выводы
4. Оцени практическую значимость"""

    SUMMARY_PROMPT = """Проанализируй следующую научную статью и создай её резюме:

НАЗВАНИЕ: {title}

АВТОРЫ: {authors}

АННОТАЦИЯ:
{abstract}

{full_text_section}

Создай структурированное резюме в формате JSON:
- summary: краткое резюме на русском (3-5 предложений)
- key_findings: список ключевых выводов (3-5 пунктов)
- methods: основные методы/подходы (2-3 пункта)
- relevance: почему статья может быть полезна

JSON:"""

    def __init__(self):
        """Инициализация суммаризатора."""
        self.llm = get_llm_for_summarization()
        self.parser = JsonOutputParser(pydantic_object=ArticleSummary)
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("human", self.SUMMARY_PROMPT),
        ])
        
        self.chain = self.prompt | self.llm | self.parser
    
    def summarize(self, article: ArticleInfo) -> ArticleSummary:
        """
        Создаёт резюме для одной статьи.
        
        Args:
            article: Информация о статье
            
        Returns:
            ArticleSummary: Структурированное резюме
        """
        # Подготовка секции с полным текстом (если есть)
        full_text_section = ""
        if article.content:
            # Ограничиваем размер текста для LLM
            truncated_content = article.content[:8000]
            full_text_section = f"ПОЛНЫЙ ТЕКСТ (фрагмент):\n{truncated_content}"
        
        result = self.chain.invoke({
            "title": article.title,
            "authors": ", ".join(article.authors),
            "abstract": article.abstract,
            "full_text_section": full_text_section,
        })
        
        if isinstance(result, dict):
            return ArticleSummary(**result)
        return result
    
    def summarize_batch(self, articles: List[ArticleInfo]) -> List[tuple[ArticleInfo, ArticleSummary]]:
        """
        Создаёт резюме для списка статей.
        
        Args:
            articles: Список статей
            
        Returns:
            List[tuple]: Список кортежей (статья, резюме)
        """
        results = []
        
        for i, article in enumerate(articles, 1):
            print(f"Суммаризация статьи {i}/{len(articles)}: {article.title[:50]}...")
            try:
                summary = self.summarize(article)
                results.append((article, summary))
            except Exception as e:
                print(f"Ошибка суммаризации: {e}")
                # Создаём базовое резюме при ошибке
                fallback_summary = ArticleSummary(
                    summary=f"Не удалось создать резюме. Аннотация: {article.abstract[:200]}...",
                    key_findings=["Данные недоступны"],
                    methods=["Данные недоступны"],
                    relevance="Требуется ручной анализ"
                )
                results.append((article, fallback_summary))
        
        return results

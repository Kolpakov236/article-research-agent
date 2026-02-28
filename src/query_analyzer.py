"""Модуль анализа запроса пользователя и извлечения ключевых слов."""

from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from .llm import get_llm_for_analysis


class QueryAnalysisResult(BaseModel):
    """Результат анализа запроса пользователя."""
    
    keywords: List[str] = Field(
        description="Список ключевых слов и терминов на английском языке для поиска"
    )
    search_queries: List[str] = Field(
        description="Список поисковых запросов для arXiv (на английском)"
    )
    topic_summary: str = Field(
        description="Краткое описание темы исследования на русском"
    )


class QueryAnalyzer:
    """Анализатор запросов пользователя для извлечения ключевых слов."""
    
    SYSTEM_PROMPT = """Ты - эксперт по научным исследованиям. Твоя задача - проанализировать запрос пользователя 
о статье, которую он хочет написать, и извлечь ключевые слова и поисковые запросы для поиска 
релевантных научных статей в arXiv.

ВАЖНО: 
- Ключевые слова и поисковые запросы должны быть на АНГЛИЙСКОМ языке (arXiv использует английский)
- Поисковые запросы должны быть конкретными и релевантными для научного поиска
- Включи как общие термины, так и специфические
- Сформируй 2-3 различных поисковых запроса для охвата темы"""

    USER_PROMPT = """Проанализируй следующий запрос пользователя и извлеки информацию для поиска научных статей:

Запрос: {user_query}

Верни результат в формате JSON со следующими полями:
- keywords: список ключевых слов на английском (5-7 слов)
- search_queries: список поисковых запросов для arXiv на английском (2-3 запроса)
- topic_summary: краткое описание темы на русском (1 предложение)

JSON:"""

    def __init__(self):
        """Инициализация анализатора."""
        self.llm = get_llm_for_analysis()
        self.parser = JsonOutputParser(pydantic_object=QueryAnalysisResult)
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("human", self.USER_PROMPT),
        ])
        
        self.chain = self.prompt | self.llm | self.parser
    
    def analyze(self, user_query: str) -> QueryAnalysisResult:
        """
        Анализирует запрос пользователя и извлекает ключевые слова.
        
        Args:
            user_query: Запрос пользователя о теме статьи
            
        Returns:
            QueryAnalysisResult: Результат анализа с ключевыми словами и поисковыми запросами
        """
        result = self.chain.invoke({"user_query": user_query})
        
        # Если результат уже dict, преобразуем в Pydantic модель
        if isinstance(result, dict):
            return QueryAnalysisResult(**result)
        return result
    
    def get_search_queries(self, user_query: str) -> List[str]:
        """
        Получает список поисковых запросов для arXiv.
        
        Args:
            user_query: Запрос пользователя
            
        Returns:
            List[str]: Список поисковых запросов
        """
        analysis = self.analyze(user_query)
        return analysis.search_queries

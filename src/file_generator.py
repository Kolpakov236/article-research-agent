"""Модуль генерации итогового отчёта."""

import os
from datetime import datetime
from typing import List
from pathlib import Path

from .arxiv_search import ArticleInfo
from .summarizer import ArticleSummary
from .query_analyzer import QueryAnalysisResult


class ReportGenerator:
    """Генератор структурированных отчётов."""
    
    SEPARATOR = "=" * 60
    ARTICLE_SEPARATOR = "-" * 60
    
    def __init__(self, output_dir: str = "output"):
        """
        Инициализация генератора.
        
        Args:
            output_dir: Директория для сохранения отчётов
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_report(
        self,
        user_query: str,
        analysis: QueryAnalysisResult,
        articles_with_summaries: List[tuple[ArticleInfo, ArticleSummary]],
        include_full_text: bool = False,
    ) -> str:
        """
        Генерирует полный отчёт.
        
        Args:
            user_query: Исходный запрос пользователя
            analysis: Результат анализа запроса
            articles_with_summaries: Список кортежей (статья, резюме)
            include_full_text: Включать ли полный текст статей
            
        Returns:
            str: Содержимое отчёта
        """
        lines = []
        
        # Заголовок отчёта
        lines.append(self.SEPARATOR)
        lines.append("RESEARCH SUMMARY / ОБЗОР ИССЛЕДОВАНИЙ")
        lines.append(self.SEPARATOR)
        lines.append("")
        lines.append(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        lines.append(f"Запрос: {user_query}")
        lines.append(f"Тема: {analysis.topic_summary}")
        lines.append(f"Найдено статей: {len(articles_with_summaries)}")
        lines.append("")
        
        # Использованные поисковые запросы
        lines.append("Поисковые запросы:")
        for i, query in enumerate(analysis.search_queries, 1):
            lines.append(f"  {i}. {query}")
        lines.append("")
        
        # Ключевые слова
        lines.append(f"Ключевые слова: {', '.join(analysis.keywords)}")
        lines.append("")
        lines.append(self.SEPARATOR)
        lines.append("")
        
        # Статьи
        for i, (article, summary) in enumerate(articles_with_summaries, 1):
            lines.append(f"--- СТАТЬЯ {i} ---")
            lines.append("")
            lines.append(f"Название: {article.title}")
            lines.append(f"Авторы: {', '.join(article.authors)}")
            lines.append(f"Дата публикации: {article.published}")
            lines.append(f"arXiv ID: {article.arxiv_id}")
            lines.append(f"PDF: {article.pdf_url}")
            lines.append(f"Категории: {', '.join(article.categories)}")
            lines.append("")
            
            lines.append("АННОТАЦИЯ:")
            lines.append(article.abstract)
            lines.append("")
            
            lines.append("РЕЗЮМЕ (AI):")
            lines.append(summary.summary)
            lines.append("")
            
            lines.append("КЛЮЧЕВЫЕ ВЫВОДЫ:")
            for finding in summary.key_findings:
                lines.append(f"  • {finding}")
            lines.append("")
            
            lines.append("МЕТОДЫ:")
            for method in summary.methods:
                lines.append(f"  • {method}")
            lines.append("")
            
            lines.append("РЕЛЕВАНТНОСТЬ:")
            lines.append(f"  {summary.relevance}")
            lines.append("")
            
            # Полный текст (опционально)
            if include_full_text and article.content:
                lines.append("ПОЛНЫЙ ТЕКСТ:")
                lines.append(article.content)
                lines.append("")
            
            lines.append(self.ARTICLE_SEPARATOR)
            lines.append("")
        
        # Завершение
        lines.append(self.SEPARATOR)
        lines.append("КОНЕЦ ОТЧЁТА")
        lines.append(self.SEPARATOR)
        
        return "\n".join(lines)
    
    def save_report(
        self,
        user_query: str,
        analysis: QueryAnalysisResult,
        articles_with_summaries: List[tuple[ArticleInfo, ArticleSummary]],
        filename: str = None,
        include_full_text: bool = False,
    ) -> str:
        """
        Генерирует и сохраняет отчёт в файл.
        
        Args:
            user_query: Исходный запрос пользователя
            analysis: Результат анализа запроса
            articles_with_summaries: Список кортежей (статья, резюме)
            filename: Имя файла (по умолчанию генерируется автоматически)
            include_full_text: Включать ли полный текст статей
            
        Returns:
            str: Путь к сохранённому файлу
        """
        # Генерируем имя файла если не указано
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"research_report_{timestamp}.txt"
        
        # Генерируем отчёт
        report_content = self.generate_report(
            user_query=user_query,
            analysis=analysis,
            articles_with_summaries=articles_with_summaries,
            include_full_text=include_full_text,
        )
        
        # Сохраняем файл
        filepath = self.output_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report_content)
        
        return str(filepath)
    
    def generate_bibliography(
        self, 
        articles: List[ArticleInfo],
        format: str = "bibtex"
    ) -> str:
        """
        Генерирует библиографию в формате BibTeX.
        
        Args:
            articles: Список статей
            format: Формат библиографии (пока только bibtex)
            
        Returns:
            str: Библиография в указанном формате
        """
        if format != "bibtex":
            raise ValueError(f"Формат {format} не поддерживается")
        
        entries = []
        for article in articles:
            # Генерируем ключ для BibTeX
            first_author = article.authors[0].split()[-1] if article.authors else "Unknown"
            year = article.published.split("-")[0]
            key = f"{first_author}{year}_{article.arxiv_id.replace('.', '_')}"
            
            entry = f"""@article{{{key},
    title = {{{article.title}}},
    author = {{{' and '.join(article.authors)}}},
    year = {{{year}}},
    eprint = {{{article.arxiv_id}}},
    archivePrefix = {{arXiv}},
    primaryClass = {{{article.categories[0] if article.categories else 'cs.AI'}}},
    url = {{{article.pdf_url}}}
}}"""
            entries.append(entry)
        
        return "\n\n".join(entries)
    
    def save_bibliography(
        self,
        articles: List[ArticleInfo],
        filename: str = None,
    ) -> str:
        """
        Сохраняет библиографию в файл.
        
        Args:
            articles: Список статей
            filename: Имя файла
            
        Returns:
            str: Путь к файлу
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"bibliography_{timestamp}.bib"
        
        bib_content = self.generate_bibliography(articles)
        
        filepath = self.output_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(bib_content)
        
        return str(filepath)

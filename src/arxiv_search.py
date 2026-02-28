"""Модуль поиска и загрузки статей из arXiv."""

from typing import List, Optional
from dataclasses import dataclass, field
import arxiv
from langchain_community.document_loaders import ArxivLoader


@dataclass
class ArticleInfo:
    """Информация о найденной статье."""
    
    title: str
    authors: List[str]
    abstract: str
    published: str
    arxiv_id: str
    pdf_url: str
    categories: List[str] = field(default_factory=list)
    content: str = ""  # Полный текст статьи (если загружен)
    

class ArxivSearcher:
    """Класс для поиска и загрузки статей из arXiv."""
    
    def __init__(self, max_results_per_query: int = 5):
        """
        Инициализация поисковика.
        
        Args:
            max_results_per_query: Максимальное количество результатов на один запрос
        """
        self.max_results_per_query = max_results_per_query
        self.client = arxiv.Client()
    
    def search(self, query: str, max_results: Optional[int] = None) -> List[ArticleInfo]:
        """
        Поиск статей по запросу.
        
        Args:
            query: Поисковый запрос
            max_results: Максимальное количество результатов (по умолчанию max_results_per_query)
            
        Returns:
            List[ArticleInfo]: Список найденных статей
        """
        if max_results is None:
            max_results = self.max_results_per_query
            
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        
        articles = []
        for result in self.client.results(search):
            article = ArticleInfo(
                title=result.title,
                authors=[author.name for author in result.authors],
                abstract=result.summary,
                published=result.published.strftime("%Y-%m-%d"),
                arxiv_id=result.entry_id.split("/")[-1],
                pdf_url=result.pdf_url,
                categories=result.categories,
            )
            articles.append(article)
        
        return articles
    
    def search_multiple(self, queries: List[str]) -> List[ArticleInfo]:
        """
        Поиск по нескольким запросам с удалением дубликатов.
        
        Args:
            queries: Список поисковых запросов
            
        Returns:
            List[ArticleInfo]: Объединённый список уникальных статей
        """
        seen_ids = set()
        all_articles = []
        
        for query in queries:
            articles = self.search(query)
            for article in articles:
                if article.arxiv_id not in seen_ids:
                    seen_ids.add(article.arxiv_id)
                    all_articles.append(article)
        
        return all_articles
    
    def load_full_text(self, arxiv_id: str) -> str:
        """
        Загружает полный текст статьи по её arXiv ID.
        
        Args:
            arxiv_id: ID статьи в arXiv (например, "2301.00001")
            
        Returns:
            str: Полный текст статьи
        """
        try:
            # Используем ArxivLoader из LangChain для загрузки полного текста
            loader = ArxivLoader(query=arxiv_id, load_max_docs=1)
            docs = loader.load()
            
            if docs:
                return docs[0].page_content
            return ""
        except Exception as e:
            print(f"Ошибка загрузки полного текста для {arxiv_id}: {e}")
            return ""
    
    def load_articles_with_content(
        self, 
        queries: List[str], 
        load_full_text: bool = False
    ) -> List[ArticleInfo]:
        """
        Поиск статей и опциональная загрузка полного текста.
        
        Args:
            queries: Список поисковых запросов
            load_full_text: Загружать ли полный текст статей
            
        Returns:
            List[ArticleInfo]: Список статей с контентом
        """
        articles = self.search_multiple(queries)
        
        if load_full_text:
            for article in articles:
                print(f"Загрузка полного текста: {article.title[:50]}...")
                article.content = self.load_full_text(article.arxiv_id)
        
        return articles

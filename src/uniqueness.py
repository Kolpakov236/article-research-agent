"""Модуль анализа уникальности темы относительно найденных статей."""

from typing import List
from dataclasses import dataclass, field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .arxiv_search import ArticleInfo


@dataclass
class ArticleSimilarity:
    """Сходство одной статьи с запросом."""
    title: str
    similarity_pct: float  


@dataclass
class UniquenessResult:
    """Результат анализа уникальности."""
    overall_uniqueness: float  
    per_article: List[ArticleSimilarity] = field(default_factory=list)


class UniquenessAnalyzer:
    """Анализатор уникальности темы на основе TF-IDF + cosine similarity."""

    def analyze(
        self,
        user_query: str,
        topic_summary: str,
        keywords: List[str],
        articles: List[ArticleInfo],
    ) -> UniquenessResult:
        """
        Оценивает уникальность запроса пользователя относительно найденных статей.

        Собирает «документ запроса» из темы, ключевых слов и исходного промпта,
        затем сравнивает его с аннотацией каждой статьи через TF-IDF cosine similarity.

        Args:
            user_query: Исходный промпт пользователя.
            topic_summary: Краткое описание темы (от LLM).
            keywords: Ключевые слова (от LLM).
            articles: Найденные статьи.

        Returns:
            UniquenessResult с общей уникальностью и попарным сходством.
        """
        if not articles:
            return UniquenessResult(overall_uniqueness=100.0)

        query_doc = " ".join([
            user_query,
            topic_summary,
            " ".join(keywords),
        ])

        corpus = [query_doc] + [a.abstract for a in articles]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=5000,
        )
        tfidf_matrix = vectorizer.fit_transform(corpus)

        similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]

        per_article: List[ArticleSimilarity] = []
        for article, sim in zip(articles, similarities):
            pct = round(float(sim) * 100, 1)
            per_article.append(ArticleSimilarity(
                title=article.title,
                similarity_pct=pct,
            ))

        per_article.sort(key=lambda x: x.similarity_pct, reverse=True)

        max_similarity = max(s.similarity_pct for s in per_article)
        overall_uniqueness = round(100.0 - max_similarity, 1)

        return UniquenessResult(
            overall_uniqueness=overall_uniqueness,
            per_article=per_article,
        )

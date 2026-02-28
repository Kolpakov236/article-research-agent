"""Модуль интеграции с Mistral AI через LangChain."""

import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI

# Загружаем переменные окружения
load_dotenv()


def get_llm(
    model: str = "mistral-large-latest",
    temperature: float = 0.3,
    max_tokens: int = 4096,
) -> ChatMistralAI:
    """
    Создаёт и возвращает экземпляр Mistral AI LLM.
    
    Args:
        model: Название модели Mistral (mistral-large-latest, mistral-medium, mistral-small)
        temperature: Температура генерации (0.0 - 1.0)
        max_tokens: Максимальное количество токенов в ответе
        
    Returns:
        ChatMistralAI: Настроенный экземпляр LLM
        
    Raises:
        ValueError: Если MISTRAL_API_KEY не установлен
    """
    api_key = os.getenv("MISTRAL_API_KEY")
    
    if not api_key:
        raise ValueError(
            "MISTRAL_API_KEY не установлен. "
            "Создайте файл .env с вашим API ключом или установите переменную окружения."
        )
    
    llm = ChatMistralAI(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )
    
    return llm


def get_llm_for_summarization() -> ChatMistralAI:
    """LLM настроенный для суммаризации (быстрая модель, низкая температура)."""
    return get_llm(model="mistral-small-latest", temperature=0.1, max_tokens=1024)


def get_llm_for_analysis() -> ChatMistralAI:
    """LLM настроенный для анализа запросов (быстрая модель)."""
    return get_llm(model="mistral-small-latest", temperature=0.2, max_tokens=512)


def get_llm_for_agent() -> ChatMistralAI:
    """LLM для ReAct-агента (большая модель с поддержкой tool-calling)."""
    return get_llm(model="mistral-large-latest", temperature=0.2, max_tokens=4096)

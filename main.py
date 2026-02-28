#!/usr/bin/env python3
"""
Article Research Assistant
Инструмент для поиска и анализа научных статей по запросу пользователя.

Используется ReAct-агент: LLM сам решает, какие инструменты вызвать.
"""

import sys
import os

# Добавляем корневую директорию в путь
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent import ResearchAgent


def main():
    """Главная функция приложения."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║           ARTICLE RESEARCH ASSISTANT                         ║
║     Поиск и анализ научных статей с помощью AI               ║
║     ReAct Agent — Mistral Large + arXiv                      ║
╚══════════════════════════════════════════════════════════════╝
    """)

    # Создаём агента
    agent = ResearchAgent(
        max_articles=6,
        output_dir="output",
        verbose=True,  # Показываем цепочку рассуждений агента
    )

    # Интерактивный режим
    while True:
        print("\nВведите тему статьи, которую хотите написать")
        print("(или 'exit' для выхода, 'help' для справки):\n")

        user_input = input("> ").strip()

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("\nДо свидания!")
            break

        if user_input.lower() == "help":
            print_help()
            continue

        # Запуск ReAct-агента
        try:
            result = agent.research(user_query=user_input)

            print(f"\n{'=' * 60}")
            print("РЕЗУЛЬТАТ")
            print(f"{'=' * 60}")
            if result.report_path:
                print(f"  Отчёт: {result.report_path}")
            print(f"  Найдено статей: {len(result.articles_with_summaries)}")
            if result.uniqueness:
                print(f"  Уникальность темы: {result.uniqueness.overall_uniqueness}%")
            print(f"\nОтвет агента:\n{result.agent_output}")

        except ValueError as e:
            print(f"\nОшибка: {e}")
        except Exception as e:
            print(f"\nПроизошла ошибка: {e}")
            print("Проверьте, что MISTRAL_API_KEY установлен в .env файле")


def print_help():
    """Выводит справку."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║                         СПРАВКА                              ║
╚══════════════════════════════════════════════════════════════╝

ИСПОЛЬЗОВАНИЕ:
  Просто введите тему статьи, которую хотите написать.
  Например: "применение нейросетей в медицинской диагностике"

  Агент самостоятельно:
  1. Проанализирует ваш запрос
  2. Найдёт статьи в arXiv
  3. Суммаризирует их
  4. Оценит уникальность темы
  5. Сгенерирует отчёт (.txt)

КОМАНДЫ:
  exit          - Выход из программы
  help          - Показать эту справку

ПРИМЕРЫ ЗАПРОСОВ:
  - "машинное обучение для анализа финансовых рынков"
  - "квантовые вычисления и криптография"
  - "обработка естественного языка на русском"
  - "computer vision for autonomous vehicles"

РЕЗУЛЬТАТЫ:
  Отчёт сохраняется в папку output/ в формате:
  - research_report_YYYYMMDD_HHMMSS.txt

НАСТРОЙКА:
  Создайте файл .env с вашим API ключом Mistral:
  MISTRAL_API_KEY=your_key_here
""")


if __name__ == "__main__":
    main()

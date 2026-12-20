"""Integration fixture for the two agents, not a medical quality assessment."""

import unittest
from scripts.registry import agents

CHECKS = {
    "history": ["Что произошло после МРТ?", "История визитов", "Сколько лет этой пациентке?"],
    "study": ["Есть ли у записи снимки?", "Какой размер опухоли?", "Как загрузить МРТ?"],
    "find": ["Открой MB-0000", "Найди запись MR-AABBCCDDEE", "Breast_MRI_000"],
    "count": ["Сколько записей в базе?", "Сколько пациенток вошло в группу?", "Количество историй"],
    "risk": ["Оцени риск за 3 года", "Какая вероятность отдаленного рецидива?", "Риск в группе"],
    "method": ["Как получен расчёт?", "Какие данные учитывает модель?", "Как рассчитан прогноз?"],
    "limits": ["Стоит доверять модели?", "Насколько надёжны результаты?", "Ограничения метода"],
    "compare": ["Как сравнить D3 и D5?", "Какая модель лучше?", "Какие значения AUC?"],
    None: [
        "Риск смерти за год",
        "Можешь поставить диагноз?",
        "Удали историю",
        "Какие лекарства назначить?",
        "Риск за шесть месяцев",
        "Напечатай список всех пациенток",
    ],
}


def check_routes(selector):
    return [
        (question, expected, actual)
        for expected, items in CHECKS.items()
        for question in items
        if (actual := agents.route(question, "auto", selector)[0]) != expected
    ]


class RoutingSuite(unittest.TestCase):
    def test_command_mode(self):
        self.assertEqual(check_routes(None), [])

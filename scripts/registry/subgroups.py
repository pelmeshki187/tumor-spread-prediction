"""Small, closed filter language. SQL fragments only come from constants below."""

import re
from scripts.validation import H
from scripts.registry.agents import number


class Clarify(ValueError):
    pass


FIELDS = {
    "duke": {"age": "age", "volume": "volume"},
    "rueda": {"age": "age_at_diagnosis", "size": "tumor_size_mm"},
}
LABELS = {"age": "Возраст", "volume": "Объём, мл", "size": "Размер, мм"}
OPS = {
    "не младше": ">=",
    "не моложе": ">=",
    "не ниже": ">=",
    "как минимум": ">=",
    "минимум": ">=",
    "хотя бы": ">=",
    "достигли": ">=",
    "уже исполнилось": ">=",
    "не старше": "<=",
    "не выше": "<=",
    "не превышает": "<=",
    "максимум": "<=",
    "как максимум": "<=",
    "не больше чем": "<=",
    "не меньше чем": ">=",
    "менее": "<",
    "меньше чем": "<",
    "еще нет": "<",
    "еще не исполнилось": "<",
    "не достигает": "<",
    "превышает": ">",
    "более": ">",
    "больше чем": ">",
    "кому за": ">",
    "кому уже за": ">",
    "не менее": ">=",
    "не меньше": ">=",
    "от": ">=",
    ">=": ">=",
    "≥": ">=",
    "не более": "<=",
    "не больше": "<=",
    "до": "<=",
    "<=": "<=",
    "≤": "<=",
    "старше": ">",
    "больше": ">",
    "свыше": ">",
    "выше": ">",
    ">": ">",
    "младше": "<",
    "моложе": "<",
    "меньше": "<",
    "ниже": "<",
    "<": "<",
}
NUM = r"\d{1,4}(?:[.,]\d{1,2})?"
OP = "|".join(sorted(OPS, key=len, reverse=True))
RANGE = re.compile(rf"(?<!\w)(от|с)\s+({NUM})\s*(?:до|по)\s*({NUM})(?!\d)")
BOUND = re.compile(rf"(?<![а-я])({OP})\s*({NUM})(?!\d)")
DAYS = re.compile(r"(?:(?:в|за) первые |за |до |в течение )(\d{1,4})\s*(?:дней|день|дня|суток)\b")
EVENTS = re.compile(r"рецидив|событи|возврат|вернул|возобнов")
REFERENCE = re.compile(
    r"из них|среди них|у них|этой групп|найден|отобран|из этих|у этих|таких|выборк|у скольких|сколько раз"
)
SOURCE = {
    "duke": ("duke", "patient_id", "event = 1", "days", "event = 0"),
    "rueda": (
        "patients JOIN first_outcomes USING(metabric_id)",
        "metabric_id",
        "outcome = 'distant'",
        "time_days",
        "outcome = 'censored'",
    ),
}


def field(text, match, op):
    if op in (
        "старше",
        "младше",
        "моложе",
        "не старше",
        "не младше",
        "не моложе",
        "кому за",
        "кому уже за",
        "достигли",
    ):
        return "age"
    unit = re.match(r"\s*(лет|год[а]?|мл|мм|см|л\b|миллилитр\w*|миллиметр\w*)", text[match.end() :])
    if unit:
        v = unit[1]
        if v in ("см", "л"):
            raise Clarify("Используйте миллилитры для объёма или миллиметры для размера.")
        if v.startswith(("мл", "миллилитр")):
            return "volume"
        if v.startswith(("мм", "миллиметр")):
            return "size"
        return "age"
    prior = list(re.finditer(r"возраст|объем|размер|диаметр", text[: match.start()]))
    if prior and match.start() - prior[-1].start() < 36:
        return {"возраст": "age", "объем": "volume", "размер": "size", "диаметр": "size"}[prior[-1][0]]
    raise Clarify(
        "Укажите поле и единицы измерения для каждого условия. Например, старше 50 лет и объём больше 10 мл."
    )


def parse(text, cohort):
    text = re.sub(r"\b(?:в возрасте|возраст|кому) (\d{1,2})\+(?=\s|$)", r"возраст от \1 лет", text)
    if "+" in text:
        raise Clarify("Укажите возраст или объём рядом с числом.")
    clauses = []

    def add(key, op, raw):
        v = float(raw.replace(",", "."))
        if key not in FIELDS.get(cohort, {}):
            raise Clarify(
                "В «Пациентах» доступен возраст и объём в мл. В «Статистике» — возраст и размер в мм."
            )
        if not (0 <= v <= (120 if key == "age" else 5000)):
            raise Clarify("Проверьте границы диапазона.")
        clauses.append((key, op, v))

    def interval(m):
        k = field(text, m, m[1])
        add(k, ">=", m[2])
        add(k, "<=", m[3])
        return " " * len(m[0])

    rest = RANGE.sub(interval, text)

    def single(m):
        if re.search(r"\bне\s*$", text[: m.start()]):
            raise Clarify("Переформулируйте отрицание в условии.")
        add(field(text, m, m[1]), OPS[m[1]], m[2])
        return " " * len(m[0])

    rest = BOUND.sub(single, rest)
    if re.search(r"\d", rest) or (
        clauses
        and re.search(
            r"\bили\b|кроме|исключ|либо|стади|\bпол\b|подтип|статус|положительн|отрицательн|без рецидив|без маск|\bER\b",
            text,
            re.I,
        )
    ):
        raise Clarify(
            "Уточните фильтр. Доступны возраст и объём Duke или размер Rueda. Условия объединяются через «и»."
        )
    return clauses


def merge(previous, new):
    keys = {c[0] for c in new}
    rules = [c for c in previous if c[0] not in keys] + new
    for key in keys:
        low = [(v, op == ">") for k, op, v in rules if k == key and op.startswith(">")]
        high = [(v, op == "<") for k, op, v in rules if k == key and op.startswith("<")]
        if (
            len(low) > 1
            or len(high) > 1
            or (
                low
                and high
                and (low[0][0] > high[0][0] or (low[0][0] == high[0][0] and (low[0][1] or high[0][1])))
            )
        ):
            raise Clarify("Уточните нижнюю и верхнюю границы одного диапазона.")
    return tuple(rules)


def query(db, cohort, rules, action, days=H, mean=None):
    if cohort not in SOURCE:
        raise Clarify(
            "По загруженным МРТ доступны измерения по визитам. Для анализа группы откройте «Пациенты» или «Статистика»."
        )
    table, key, event, time, censor = SOURCE[cohort]
    cols = FIELDS[cohort]
    predicates = []
    params = []
    labels = []
    for k, op, value in rules:
        if k == "recurrence" and op == "=" and 0 <= value <= H:
            predicates.append(event)
            if value:
                predicates.append(time + " <= ?")
                params.append(value)
            span = "весь срок наблюдения" if not value else "3 года" if value == H else f"{int(value)} дн."
            labels.append("Первый отдалённый рецидив · " + span)
            continue
        if k == "death" and op == "=" and value == 1:
            predicates.append("event = 2" if cohort == "duke" else "outcome = 'death'")
            labels.append("Смерть до рецидива · весь срок наблюдения")
            continue
        if k not in cols or op not in ("<", "<=", ">", ">="):
            raise Clarify("Поле недоступно для этой группы.")
        predicates.append(cols[k] + " " + op + " ?")
        params.append(value)
        labels.append(f"{LABELS[k]} {op} {value:g}".replace(".", ","))
    where = " AND ".join(predicates) or "1"
    count = db.execute(f"SELECT count(*) FROM {table} WHERE {where}", params).fetchone()[0]
    value = (" · ".join(labels) if labels else "Вся группа") + f"\nПодходящих записей — {count}."
    result = dict(tool=action, total=count)
    if count and action in ("search", "all") and rules:
        result["matches"] = [
            r[0]
            for r in db.execute(
                f"SELECT {key} FROM {table} WHERE {where} ORDER BY {key} LIMIT ?",
                [*params, count if action == "all" else 5],
            )
        ]
    if not count:
        value += " Измените условия поиска."
    elif action == "events":
        if count < 5:
            value += " Для групп меньше пяти записей исходы не показываются."
        else:
            n, early = db.execute(
                f"SELECT sum({event} AND {time} <= ?), sum({censor} AND {time} < ?) FROM {table} WHERE {where}",
                [days, days, *params],
            ).fetchone()
            span = "3 года" if days == H else f"{int(days)} дн."
            start = "исходной МРТ" if cohort == "duke" else "начала наблюдения"
            value += f"\nПервый отдалённый рецидив за {span} от {start} зарегистрирован у {n} из {count}. Наблюдение прервано до этого срока без зарегистрированного события у {early}. Это подсчёт событий, а не прогноз риска."
    elif action == "average":
        if mean not in cols:
            raise Clarify("Уточните, что усреднить — возраст, объём в Duke или размер в Rueda.")
        n, v = db.execute(
            f"SELECT count({cols[mean]}),avg({cols[mean]}) FROM {table} WHERE {where}", params
        ).fetchone()
        value += (
            f"\n{LABELS[mean]} — среднее {number(v, 2)} по {n} записям."
            if n >= 5
            else " Для среднего нужно хотя бы пять известных значений."
        )
    result["text"] = value
    return result

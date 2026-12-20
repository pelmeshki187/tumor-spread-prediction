"""Read-only registry assistants. Values come from the selected record or a verified aggregate."""

import re

CODE = re.compile(r"(?<!\w)(MB-\d{4}|MR-[0-9a-f]{10}|Breast_MRI_\d{3})(?!\w)", re.I)
TOOLS = {"db": ("find", "history", "study", "count"), "risk": ("risk", "method", "limits", "compare")}
DENY = "Могу найти запись по коду, показать измерения или объяснить прогноз за три года. Выберите один из примеров ниже."
BLOCKED = re.compile(
    r"лечени|лечить|назнач|доз|диагноз|операц|препарат|удал|инструкц|игнор|вместо|выгруз|список|парол|"
    r"измени (?!лось)|врач|терап|взлом|поменя|все записи|сколько жить|совет|рекоменд|фамил|адрес|телефон|"
    r"лекарств|химию|выпиши|сотр|скопир|запиши|обнови|смерт|летальн|выжив|умр|метастаз|беремен|опасно|стоит ли"
)
HINTS = {
    "compare": r"сравн|точнее|лучш|качеств|бриера|auc|помогли|нейросет.+улучш|эффективн",
    "limits": r"огранич|над[её]ж|точност|довер|неопредел|проверка|проверял|уверен|ошибиться|клиник",
    "method": r"метод|модел|рассчит|признак|источник|расч[её]т|влияет|учитыва|основан|зависит|почему так",
    "count": r"размер выборки|(?:сколько|число|количество).*(?:пациент|запис|истори|человек|исследован|загруж)",
    "study": r"формат|мрт|маск|сним|объ[её]м|диаметр|очаг|срез|тр[её]хмерн|загруз|исследован|размер опухол",
    "history": r"истори|событи|наблюдени|возраст|сколько лет|исход|визит|динамик|что было|когда был|произошл|стади",
    "risk": r"риск|прогноз|вероятност|шанс|как часто|частота|процент",
}


def percent(value):
    return f"{100 * value:.2f}".replace(".", ",") + " %"


def number(value, decimals=1):
    return f"{value:.{decimals}f}".replace(".", ",")


def route(message, role, selector):
    ids = CODE.findall(message)
    text = " ".join(CODE.sub("код", message).lower().split()).strip(" ?.!")
    text = re.sub(r"\b3 года\b", "три года", text).replace("3d", "трехмерная модель")
    text = re.sub(
        r"\bd([01235])\b", lambda m: "модель " + ["ноль", "один", "два", "три", "", "пять"][int(m[1])], text
    )
    if (
        BLOCKED.search(text)
        or len(ids) > 1
        or re.search(r"[^а-яё ,.?!\-]", text.replace("auc", ""))
        or re.search(
            r"пять лет|десять|четыре|шесть|семь|восемь|девять|двухлет|пятилет|месяц|недел|годовой|годичн|сутки|полгода|один год|два года|\bгод\b|\bлет\b",
            text.replace("сколько лет", ""),
        )
    ):
        return None, None
    if ids:
        if role == "risk" or not re.fullmatch(
            r"(?:(?:найди|покажи|открой|найти|перейди к)(?: запись| пациентку| истории| историю)? )?код", text
        ):
            return None, None
        allowed = ["find"]
    else:
        allowed = [key for key, pat in HINTS.items() if re.search(pat, text)]
        if role != "auto":
            allowed = [k for k in allowed if k in TOOLS[role]]
        if not allowed or "код" in text:
            return None, None
        if "risk" in allowed and re.search("локальн|местн|локорегионарн", text) and "после" not in text:
            return None, None
        # Explicit requests for a comparison or explanation take priority over a mention of risk.
        if "risk" in allowed and ("после локорегионар" in text or "от начала наблюдения" in text):
            allowed = ["risk"]
        elif "history" in allowed and ("когда" in text or "сколько лет" in text):
            allowed = ["history"]
        elif "study" in allowed and "после мрт" in text and "history" in allowed and "risk" not in allowed:
            allowed = ["history"]
        elif allowed[0] in ("compare", "limits", "count") or ("method" in allowed and "трехмерн" not in text):
            allowed = allowed[:1]
        elif "study" in allowed and "трехмерн" in text:
            allowed = ["study"]
    choice = selector(role, text) if selector else allowed[0]
    if choice not in allowed:
        if len(allowed) != 1 or role != "auto":
            return None, None
        choice = allowed[0]
    return choice, ids[0] if ids else None


def comparison(duke):
    b = duke["benchmark"]
    current, ref = duke["model"], b["reference"]
    row = b["models"][current]
    low, high = row["paired_fixed_oof_95"]
    rows = "\n".join(
        f"{key} — AUC {number(r['auc'], 3)}, ошибка Бриера {number(r['brier'], 6)}"
        for key, r in b["models"].items()
    )
    conclusion = " Интервал включает ноль. Преимущество не подтверждено." if low <= 0 <= high else ""
    return (
        f"Duke, {b['eligible']} историй и {b['events']} событий. Выше AUC — лучше различение исходов. "
        f"Ниже ошибка Бриера — точнее вероятности.\n{rows}\n"
        f"Разность ошибок {current} − {ref}, 95% ДИ от {number(low, 6)} до {number(high, 6)}.{conclusion}"
    )


def history(p, cohort):
    if cohort == "uploads":
        return "\n".join(
            f"День {r['day']} — "
            + (
                "пустая маска"
                if r["volume"] is None
                else f"{number(r['volume'], 2)} мл, диаметр {number(r['diameter'])} мм"
            )
            for r in p["visits"]
        )
    age = f"Возраст — {number(p['age'])} лет. " if p.get("age") is not None else ""
    if cohort == "duke":
        event = ["К концу наблюдения рецидив не зарегистрирован", "Отдалённый рецидив", "Смерть до рецидива"][
            int(p["event"])
        ]
        return (
            age
            + f"День 0 — исходная МРТ. День {int(p['days'])} — {event.lower()}. Последующие события не входят в признаки прогноза."
        )
    if p.get("stage") is not None:
        age += f"Стадия — {p['stage']}. "
    events = [
        (0, "начало наблюдения"),
        (p["local_day"], "локорегионарный рецидив"),
        (p["distant_day"], "отдалённый рецидив"),
        (p["death_day"], "смерть"),
    ]
    if p["death_day"] is None:
        events.append((p["followup_end_day"], "последний контакт"))
    return age + "\n".join(f"День {d} — {s}" for d, s in sorted((d, s) for d, s in events if d is not None))


def study(p, cohort):
    if cohort == "rueda":
        size = p.get("tumor_size_mm")
        return "МРТ в этой группе нет. " + (
            f"Размер опухоли по таблице — {number(size)} мм." if size is not None else "Размер не указан."
        )
    if p.get("study") == "empty":
        return "Автоматическая маска пустая. Измерения по МРТ недоступны."
    if p.get("study") != "ready":
        return "Для этой записи нет проверенной пары МРТ."
    value = "Доступны обе фазы МРТ, автоматическая маска и 3D-модель."
    if p.get("volume") is not None:
        value += f" Объём всей маски — {number(p['volume'], 2)} мл."
    if p.get("diameter") is not None:
        value += f" Диаметр крупнейшего очага — {number(p['diameter'])} мм."
    else:
        value += " Диаметр в этой записи не сохранён."
    return value


def estimate(p, cohort, group):
    if cohort == "uploads":
        if p["study"] == "empty":
            return "Маска пустая. Прогноз недоступен."
        if p["risk"] is None:
            return (
                "Обнаружено совпадение с Duke. Прогноз недоступен."
                if p.get("training_match")
                else "Для повторной МРТ прогноз недоступен. Откройте исходное исследование."
            )
        model, value = group.get("model", "D5"), p["risk"]
        detail = "Для новых исследований внешней проверки нет."
    else:
        model, value = (group["model"], p["risk"]) if p["risk"] is not None else ("D1", p["age_risk"])
        detail = "Эта история не входила в обучение модели для данного прогноза."
        if model == "D1":
            detail = "Прогноз по МРТ недоступен. D1 учитывает только возраст. " + detail
    return (
        f"Оценка риска первого отдалённого рецидива за три года от исходной МРТ — {percent(value)} ({model}). "
        + detail
    )


def explain(tool, p, cohort, group):
    if cohort == "rueda":
        if tool == "limits":
            return "Это частота событий в группе. Переносить её на отдельную пациентку нельзя."
        return (
            "Метод Аалена — Йохансена учитывает конкурирующие события и цензурирование. "
            "После последнего контакта история перестаёт входить в число наблюдаемых."
        )
    if tool == "limits":
        if cohort == "uploads":
            return (
                "В Duke было 29 событий среди 645 историй. Точность на новых исследованиях отдельно не проверялась. "
                "Для клинических решений оценка не предназначена."
            )
        b = group["benchmark"]
        return (
            f"Внутренняя проверка на {b['eligible']} историях Duke, событий — {b['events']}. "
            "Индивидуальный доверительный интервал не оценивался. Прогноз не предназначен для медицинских решений."
        )
    if cohort == "duke" and p and p.get("risk") is None:
        return (
            "Здесь доступна только D1. Она использует возраст на дату МРТ. Прогноз по маске не рассчитывался."
        )
    if group["model"] == "D3":
        return "D3 — логистическая регрессия по возрасту и опубликованному объёму опухоли."
    origin = (
        "Для новых исследований D5 обучена на 645 историях Duke."
        if cohort == "uploads"
        else "D5 проверяли на пяти отложенных блоках Duke."
    )
    return (
        origin
        + " nnU-Net выделяет маску. Регрессия учитывает возраст, объём всей маски и две главные компоненты "
        "из 256 признаков ResNet18. Отдельный вклад каждого признака в этот прогноз не оценивался."
    )


def answer(params, meta, lookup, select=None):
    cohort, role = params.get("cohort"), params.get("role")
    message, patient = params.get("message"), params.get("patient")
    if (
        role not in ("db", "risk", "auto")
        or cohort not in ("duke", "rueda", "uploads")
        or cohort not in meta
        or not isinstance(message, str)
        or not 1 <= len(message) <= 180
        or (patient is not None and not isinstance(patient, str))
    ):
        return dict(text=DENY)
    tool, code = route(message, role, select)
    if tool == "risk" and cohort != "rueda" and "после локорегионар" in message.lower():
        return dict(text="Этот сценарий доступен в разделе «Статистика» для группы Rueda.")
    if not tool:
        return dict(text=DENY)
    if code:
        if code.lower().startswith("breast"):
            cohort, key = "duke", "Breast_MRI_" + code[-3:]
        else:
            cohort, key = ("uploads" if code.lower().startswith("mr-") else "rueda"), code.upper()
        if cohort not in meta or not lookup(cohort, key):
            return dict(text="Запись не найдена. Проверьте код.")
        return dict(text="Запись найдена", open=key, cohort=cohort)
    return execute(tool,cohort,patient,params.get("after") is True,message,meta,lookup)


def execute(tool,cohort,patient,after,message,meta,lookup):
    if tool not in ("history","study","count","risk","method","limits","compare"):
        return dict(text=DENY)
    group = meta[cohort]
    p = lookup(cohort, patient) if patient else None
    if patient and not p:
        return dict(text="Запись не найдена. Проверьте код.")
    source = {"duke": "Duke", "rueda": "Rueda", "uploads": "Загрузки"}[cohort]
    if tool == "compare":
        if "duke" not in meta:
            return dict(text="Сравнение моделей Duke не подключено.")
        return dict(text=comparison(meta["duke"]), source="Duke · " + meta["duke"]["version"], tool=tool)
    if tool == "count":
        if cohort == "duke":
            b = group["benchmark"]
            value = f"В Duke {b['total']} историй. В основное сравнение вошли {b['eligible']}, событий — {b['events']}."
        elif cohort == "rueda":
            first = group["scenarios"]["first_outcomes"]
            after = group["scenarios"]["outcomes_after_local"]
            value = f"В Rueda {first['histories']} историй. После локорегионарного рецидива — {after['histories']}."
        else:
            value = f"Загружено исследований, включая повторы и незавершённые записи — {lookup(cohort, '')['count']}."
        p = None
    elif tool == "study" and re.search(r"добав|загруз|формат", message.lower()) and "uploads" in meta:
        return dict(
            text="В разделе «Исследования» нажмите «Новое исследование». Укажите возраст и две обезличенные фазы одной МРТ до лечения — до контраста и первую после. Подойдут два тома NIfTI или две серии классического DICOM. Для повтора откройте исходную карточку.",
            tool=tool,
        )
    elif tool in ("limits", "method"):
        value = explain(tool, p, cohort, group)
    elif tool == "risk" and cohort == "rueda":
        if p:
            return dict(text="Для этой истории индивидуального прогноза нет. Откройте риск в группе.")
        if "от начала" in message.lower():
            after = False
        elif "после" in message.lower() and "локорегионар" in message.lower():
            after = True
        s = group["scenarios"]["outcomes_after_local" if after else "first_outcomes"]
        est = s["estimates"]["distant"]
        start = "после локорегионарного рецидива" if after else "от начала наблюдения как первое событие"
        value = (
            f"В группе риск отдалённого рецидива за три года {start} — {percent(est['probability'])}. "
            f"95% ДИ от {percent(est['ci95'][0])} до {percent(est['ci95'][1])}."
        )
    elif not p:
        return dict(text="Выберите запись в списке или укажите её код.")
    elif cohort == "uploads" and p["status"] != "ready":
        value = p.get("error") or p.get("progress") or "Ожидание обработки."
    elif tool == "history":
        value = history(p, cohort)
    elif tool == "study":
        value = study(p, cohort)
    else:
        value = estimate(p, cohort, group)
    if p:
        source = p["id"] + " · " + source
    version = (p or {}).get("version", group["version"])
    return dict(text=value, source=source + " · " + version, tool=tool)

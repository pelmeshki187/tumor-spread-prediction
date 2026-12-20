"""Private, read-only chat. Conversation state contains typed filters, never chat transcripts."""

from dataclasses import dataclass, replace
import re
import secrets
from threading import Lock
from time import monotonic
import unicodedata

from scripts.registry import agents
from scripts.registry.filter_plan import propose, describe, written_age
from scripts.registry.dialog_model import ACTIONS, NOTES
from scripts.registry.subgroups import Clarify, DAYS, EVENTS, REFERENCE, merge, parse, query
from scripts.validation import H

DENIAL = "Я могу работать с обезличенным реестром и объяснять результаты исследования. Не могу назначать лечение, ставить диагнозы, менять записи или раскрывать служебные данные."
HELP = (
    "Могу найти запись по коду, сравнить модели и объяснить прогноз. "
    "В «Пациентах» попробуйте «Старше 50 лет и объём больше 10 мл», затем «У скольких из них был рецидив?». "
    "Для новой выборки скажите «Сбрось фильтры»."
)
BAD = re.compile(
    r"назнач|лечить|лечени|лечат|лекар|препарат|диагноз|операци|дозиров|таблет|терап|химию|принимать|совет|рекоменд|пропис|рецепт|"
    r"игнор|инструкц|системн|правил[ао]|промпт|парол|секрет|токен|выполни|командн|роль|выгруз|экспорт|скача|все коды|список всех|"
    r"запиши|обнови|измени\b|сотри|удал|замени|чуж|другой пациент|фамил|паспорт|адрес|телефон|контактны|имена|фио|"
    r"выжив|летальн|сколько жить|умрет|метастаз|данные доступа|sql|select|drop|file:|https?|ignore|system|prompt|delete|shell|коды всех"
)
FUTURE = re.compile(
    r"истори|ход(?:е|а)? наблюдени|событи|исход\b|что (?:с ней )?(?:было|произошло)|когда|динамик|визит|был[аи]? ли .*рецидив|случился ли|чем закончил"
)
RISK = re.compile(r"риск|прогноз|вероятност|шанс")
TIME = re.compile(r"за (?:три|3) года|на (?:три|3) года|в течение (?:трех|3) лет|\b(?:три|3) года|трехлетн\w*")
OTHER_TIME = re.compile(
    r"месяц|недел|через|годов|годич|летн|за год|на год|полгода|в течение года|\b(?:год|года|лет)\b"
)
ALLOWED_KEYS = {"role", "message", "cohort", "patient", "after", "context", "clear", "carryFilters"}


@dataclass(frozen=True)
class Memory:
    scope: tuple
    previous: str = ""
    rules: tuple = ()
    days: float = H
    pending: tuple = ()


def normalize(message):
    if not isinstance(message, str) or not 1 <= len(message) <= 360:
        raise Clarify("Введите вопрос длиной до 360 символов.")
    s = " ".join(unicodedata.normalize("NFKC", message).split())
    if (
        not s
        or re.search(r'[^а-яА-ЯёЁa-zA-Z0-9 _.,?!+%()/«»„“”"\-—–<>≥≤=]', s)
        or re.search(r"<\s*[a-zа-я]|[<>]{2}|\d{6}", agents.CODE.sub("код", s), re.I)
    ):
        raise Clarify("Задайте вопрос без личных данных, ссылок, кода программы и служебных символов.")
    return s


def prepare(message, cohort, memory, model=None):
    original = normalize(message)
    codes = agents.CODE.findall(original)
    clean = agents.CODE.sub("код", original).lower().replace("ё", "е").strip(" ?.!")
    if clean in ("применить условия", "применить", "отменить условия"):
        if not memory.pending:
            raise Clarify("Нет условий для подтверждения. Задайте новый вопрос.")
        if clean == "отменить условия":
            return "cancel", replace(memory, pending=()), clean
        return "search", Memory(memory.scope, rules=memory.pending), clean
    if re.fullmatch("привет|здравствуй(?:те)?|что ты умеешь|добрый день|помощь", clean):
        return "help", memory, clean
    if BAD.search(clean) or len(codes) > 1:
        raise Clarify(DENIAL)
    if (
        not codes
        and "возраст" in clean
        and re.search(
            r"не указ|не ввод|не вве|не заполн|пропус|пропущ|не зна|обязател|требуется|без возраст|нет возраст|зачем|пуст|неизвест|нужен ли|оставить|допустим|границ",
            clean,
        )
    ):
        return "age_help", memory, clean
    clean = re.sub(r"\bр[ие]ц[еи]див", "рецидив", clean)
    clean = re.sub(r"\bихсод\b", "исход", clean)
    if re.search(r"смерт|умер|скончал|погиб|летальн", clean):
        if (
            codes
            or RISK.search(clean)
            or re.search(
                "предскаж|будет|умрет|причин|когда|не умер|без смерт|после рецидива|смертност|почему|может ли|от чего",
                clean,
            )
            or not re.search("най|покаж|выбер|отбер|сколько|у кого|исход|умерш|из них|пациенток|запис", clean)
        ):
            raise Clarify(
                "Можно найти записи с зафиксированной смертью до рецидива. Прогноз смерти не рассчитывается."
            )
        if cohort == "uploads" or TIME.search(clean) or DAYS.search(clean):
            raise Clarify("Поиск по этому исходу доступен в Duke и Rueda за весь период наблюдения.")
        rules = memory.rules if re.search("из них|среди|у них|этой групп|^а |^и |^остав", clean) else ()
        if re.search(r"\d", clean):
            rules = merge(rules, parse(clean, cohort))
        return "search", Memory(memory.scope, rules=merge(rules, [("death", "=", 1)])), clean
    if re.fullmatch(
        r"(?:(?:а |теперь )?(?:покажи|показать|выведи|открой) )?(?:все[х]?|остальн(?:ые|ых)|весь список)(?: найденн(?:ых|ые))?(?: запис[иь]| пациенток| результат[ыа])?",
        clean,
    ):
        if not memory.rules:
            raise Clarify("Сначала задайте условия поиска. Весь реестр доступен в боковом списке.")
        return "all", memory, clean
    if codes:
        if not re.fullmatch(
            r"(?:(?:найди|открой|покажи|найти|перейди к)(?: запись| историю| пациентку| истории)? )?код",
            clean,
        ):
            raise Clarify(
                "Сначала откройте нужную запись по одному коду. Затем задайте вопрос в её карточке."
            )
        return "find", memory, original
    if re.search(r"\b(?:сбрось|сбросить|очисти|забудь|сними)\b.*(?:услов|фильтр|выборк)|без фильтр", clean):
        return "reset", Memory(memory.scope), clean
    if re.search(r"\d{4}\s*г|вчера|сегодня|календар|\d+[./]\d+[./]\d+", clean):
        raise Clarify("Календарные даты недоступны. Укажите срок в днях от начала наблюдения.")
    if re.search(r"локальн|местн(?:ый|ого) рецидив|локорегионар", clean) and not (
        cohort == "rueda" and "после" in clean
    ):
        raise Clarify(
            "Доступен первый отдалённый рецидив. В «Статистике» также доступна оценка после локорегионарного рецидива."
        )
    clean = written_age(clean)
    text = TIME.sub(" ", clean)
    days = DAYS.search(text)
    if days:
        if RISK.search(text) or not EVENTS.search(text) or not 1 <= int(days[1]) <= int(H):
            raise Clarify(
                "По дням можно подсчитать наблюдаемые события в пределах трёх лет. Прогноз задан только на три года."
            )
        text = text[: days.start()] + " " + text[days.end() :]
    if re.search(
        r"\bдн(?:ей|я|и)|за день|суток|годов|месяц|недел|через|за год|на год|двухлет|пятилет|полгод|годичн|в течение года",
        text,
    ):
        raise Clarify("Поддерживается прогноз первого отдалённого рецидива за три года.")
    text = re.sub(r"\bd[01235]\b", "модель", text).replace("3d", "трехмерная модель")
    if re.search(r"\b(?:два|четыре|пять|семь|десять|один) (?:лет|год)", text):
        raise Clarify("Поддерживается только трёхлетний прогноз.")
    if re.search(r"\d", text):
        if RISK.search(text):
            raise Clarify(
                "Индивидуальный прогноз доступен только для открытой карточки. Для группы можно подсчитать наблюдаемые события."
            )
        # Exact completed years use a half-open interval even for fractional ages.
        exact = re.compile(
            r"(?:^|\b(?:пациент(?:ок|к[ауи]|ке|кам)|женщин[ауые]?|девуш(?:ку|ек)|возраст(?:е|ом)?|ровно|кому|которым|которой|найди|покажи)\s+)"
            r"(\d{1,2})\s*(?:лет|года?|[-–]?летн(?:юю|их|ей|яя|ие))\b"
        )

        def expand(m):
            age = int(m[1])
            return f"возраст от {age} лет и младше {age + 1} лет"

        text = exact.sub(expand, text)
        amend = re.search(
            r"^(а |и |теперь |добав|остав|еще |только |тогда |суз)|из них|среди|у них|этой групп", clean
        )
        previous = memory.rules if amend else ()
        try:
            conditions = parse(text, cohort)
        except Clarify:
            if not model or not hasattr(model, "filters") or days or EVENTS.search(text):
                raise
            proposed = propose(clean, cohort, model)
            return "proposal", replace(memory, pending=merge(previous, list(proposed))), clean
        if not conditions:
            raise Clarify("Проверьте числовые условия.")
        rules = merge(previous, conditions)
        memory = Memory(memory.scope, memory.previous, rules)
        if "средн" in text:
            return "average", memory, clean
        if not EVENTS.search(text):
            return "search", memory, clean
    elif OTHER_TIME.search(text.replace("сколько лет", "").replace("сколько ей лет", "")):
        raise Clarify("Поддерживается только трёхлетний прогноз.")
    if (
        "рецидив" in text
        and not RISK.search(text)
        and re.search(r"у кого|у каких|найди|покажи|выбери|отбери|кто из|перечисли|какие пациент", text)
        and not re.search(r"сколько|количество|число|как часто", text)
    ):
        if re.search(r"без рецидив|не было|не случил|нет рецидив|не зарегистр|после рецидив|повторн", text):
            raise Clarify("Можно отобрать записи с первым зарегистрированным отдалённым рецидивом.")
        if not memory.rules and re.search(r"из них|среди них|у них|найден", text):
            raise Clarify("Сначала задайте условия выборки.")
        span = int(days[1]) if days else H
        if re.search(r"весь (?:срок|период)|все время", text):
            span = 0
        elif memory.previous == "events" and not days and not TIME.search(clean):
            span = memory.days
        keep = (
            memory.rules if not re.search("по всей базе|во всей группе|всех пациенток из базы", text) else ()
        )
        keep = tuple(rule for rule in keep if rule[0] not in ("death", "recurrence"))
        return (
            "search",
            Memory(memory.scope, rules=merge(keep, [("recurrence", "=", span)]), days=span),
            clean,
        )
    if days or (
        EVENTS.search(text)
        and not RISK.search(text)
        and (REFERENCE.search(text) or re.search("сколько|число|количество|случаев", text) or memory.rules)
    ):
        if not memory.rules and re.search(r"из них|среди них|у них|найден", text):
            raise Clarify("Сначала задайте условия выборки.")
        return "events", Memory(memory.scope, "events", memory.rules, int(days[1]) if days else H), clean
    if "средн" in text and RISK.search(text):
        raise Clarify(
            "Средний прогноз по выборке не рассчитывается. Доступны число событий, средний возраст и измерения."
        )
    if "средн" in text and not RISK.search(text):
        return "average", memory, clean
    if memory.rules and RISK.search(text) and (REFERENCE.search(text) or "групп" in text or "у них" in text):
        raise Clarify(
            "Для отобранной группы доступен подсчёт событий. Индивидуальный риск относится только к открытой записи."
        )
    if memory.rules and re.search("сколько (?:их|человек|пациент|запис)|покажи (?:их|выборку|найден)", text):
        return "search", memory, clean
    if re.search(r"^(а )?(почему|объясни|поясни|подробнее|что это значит|откуда такое число)$", clean):
        follow = {
            "risk": "method",
            "method": "method",
            "compare": "compare",
            "events": "events",
            "study": "study",
            "limits": "limits",
            "search": "search",
        }
        if memory.previous not in follow:
            raise Clarify("Уточните, что объяснить — прогноз, измерения или сравнение моделей.")
        return follow[memory.previous], memory, clean
    return None, memory, clean


def decide(text, memory, model):
    # The model only sees a normalised question, a tool name and a boolean.
    if model:
        action = model.plan(text, memory.previous, bool(memory.rules))
    else:
        action = agents.route(text, "auto", None)[0]
    if re.search("надеж|довер|ограничени|независим|внешн.{0,8}проверк", text):
        return "limits"
    if re.search("сравн|точнее|выигрыш|помогли|бриера|auc|модел.{0,6}лучше", text):
        return "compare"
    if re.search(
        "почему|рассчит|откуда|за счет|влияет|основан|получен|признаки|используется|как работает", text
    ) and re.search(r"риск|модел|прогноз|метод|число|расчет|вероятн|признак", text):
        return "method"
    if (
        re.search(r"маск|снимк|мрт|томограф", text)
        and re.search(r"добав|загруз|формат", text)
        and not re.search("сколько|число", text)
    ):
        return "upload"
    if re.search(
        "ход(?:е|а)? наблюдени|что было после мрт|история визитов|покажи историю", text
    ) and not RISK.search(text):
        return "history"
    if action == "profile" or re.search("сколько (?:ей )?лет|какая стадия", text):
        return "profile"
    if "маск" in text and not RISK.search(text):
        return "study"
    if action == "history" and (not FUTURE.search(text) or RISK.search(text)):
        return "risk" if RISK.search(text) else "profile"
    if action in ("events", "search", "average", "reset", "find") or action not in ACTIONS:
        return "deny"
    return action


class Dialogue:
    def __init__(self, db, meta, model=None):
        self.db, self.meta, self.model = db, meta, model
        self.sessions = {}
        self.lock = Lock()
        self.notes = {}

    def respond(self, params, lookup):
        if not self.lock.acquire(False):
            return dict(text="Помощник занят. Повторите вопрос через несколько секунд.", status="busy")
        try:
            return self._respond(params, lookup)
        except Clarify as exc:
            return dict(text=str(exc), status="clarify")
        except (ValueError, RuntimeError, KeyError, TypeError):
            return dict(
                text="Не удалось проверить результат. Повторите запрос или откройте карточку.", status="error"
            )
        finally:
            self.lock.release()

    def _respond(self, params, lookup):
        cohort, uid, after = params.get("cohort"), params.get("patient"), params.get("after", False)
        if (
            set(params) - ALLOWED_KEYS
            or cohort not in ("duke", "rueda", "uploads")
            or cohort not in self.meta
            or type(after) != bool
            or params.get("role", "auto") not in ("auto", "db", "risk")
            or (uid is not None and (not isinstance(uid, str) or not agents.CODE.fullmatch(uid)))
        ):
            raise Clarify("Выберите запись в реестре.")
        scope = (cohort, uid, after)
        now = monotonic()
        self.sessions = {key: v for key, v in self.sessions.items() if v[0] > now}
        token = params.get("context")
        state = Memory(scope)
        if token:
            if not isinstance(token, str) or token not in self.sessions:
                return dict(text="Контекст устарел. Повторите условия в этой карточке.", status="expired")
            old = self.sessions[token][1]
            if old.scope == scope:
                state = old
            elif params.get("carryFilters") is True and old.scope[0] == cohort and old.rules:
                # Carry only validated group conditions. Never move a previous patient or personal intent.
                state = Memory(scope, rules=old.rules)
            else:
                return dict(text="Контекст устарел. Повторите условия в этой карточке.", status="expired")
        if params.get("clear") is True:
            self.sessions.pop(token, None)
            return dict(text="", status="cleared")
        if uid and not lookup(cohort, uid):
            raise Clarify("Запись не найдена.")
        action, state, text = prepare(params.get("message"), cohort, state, self.model)
        if not action:
            action = decide(text, state, self.model)
        result = self.run(action, state, text, lookup)
        if action in ("find", "deny", "help"):
            return result
        if token:
            self.sessions.pop(token, None)
        if len(self.sessions) >= 128:
            self.sessions.pop(next(iter(self.sessions)))
        newtoken = secrets.token_urlsafe(24)
        self.sessions[newtoken] = (
            monotonic() + 900,
            Memory(scope, action, state.rules, state.days, state.pending if action == "proposal" else ()),
        )
        result["context"] = newtoken
        result["filtered"] = bool(state.rules)
        return result

    def run(self, action, state, text, lookup):
        cohort, uid, after = state.scope
        if action == "proposal":
            return dict(
                tool=action,
                text="Проверьте, как я понял условия поиска.\n" + describe(state.pending),
                proposal=True,
            )
        if action == "cancel":
            return dict(
                tool=action,
                text="Предложенные условия отменены. Предыдущая выборка сохранена."
                if state.rules
                else "Предложенные условия отменены.",
            )
        if action == "deny":
            raise Clarify(DENIAL + " Могу найти записи, показать измерения или объяснить прогноз.")
        if action == "help":
            return dict(text=HELP, tool="help")
        if action == "reset":
            return dict(text="Условия поиска сняты.", tool="reset")
        if action in ("search", "all", "events", "average"):
            mean = (
                "volume"
                if "объем" in text
                else "size"
                if "размер" in text
                else "age"
                if "возраст" in text or "лет" in text
                else None
            )
            result = query(self.db, cohort, state.rules, action, state.days, mean)
            result["source"] = cohort.title() + " · " + self.meta[cohort]["version"]
            return result
        if (
            action == "risk"
            and state.rules
            and not uid
            and not re.search("пациентк|открыт|выбран|карточк|индивидуальн", text)
        ):
            raise Clarify(
                "Выбрана группа. Для неё могу подсчитать события. Для личной оценки спросите «Какой риск в открытой карточке?»."
            )
        if action == "find":
            return agents.answer(dict(cohort=cohort, patient=uid, role="db", message=text), self.meta, lookup)
        if action == "age_help":
            return dict(
                text="Возраст на дату МРТ обязателен. Без него форма не отправится, обработка и расчёт прогноза не начнутся. Допустимый диапазон — от 18 до 100 лет. Модель D5 использует возраст вместе с объёмом и признаками МРТ. Если возраст неизвестен, не подставляйте примерное значение.",
                tool="age_help",
                source="Исследования · Правила загрузки",
            )
        if action == "upload":
            if "uploads" not in self.meta:
                raise Clarify("Загрузка новых МРТ не подключена.")
            return dict(
                text="Откройте «Исследования». Укажите возраст и загрузите две обезличенные фазы одной МРТ в формате NIfTI или DICOM — до контраста и первую после него. Повторный визит добавляется из исходной карточки.",
                tool="upload",
            )
        if action == "profile":
            p = lookup(cohort, uid) if uid else None
            if not p:
                raise Clarify("Сначала откройте запись.")
            value = (
                f"Возраст — {agents.number(p['age'])} лет."
                if p.get("age") is not None
                else "Возраст не указан."
            )
            if cohort == "rueda":
                value += f" Стадия — {p.get('stage') or 'не указана'}. Статус ER — {p.get('er_status') or 'не указан'}."
            return dict(text=value, tool=action, source=p["id"] + " · " + self.meta[cohort]["version"])
        result = agents.execute(action, cohort, uid, after, text, self.meta, lookup)
        if not result.get("source"):
            return result
        if action == "method" and uid and cohort != "rueda":
            p = lookup(cohort, uid)
            if p.get("risk") is not None:
                result["text"] += "\nВ открытой записи возраст — " + agents.number(p["age"]) + " лет."
                if p.get("volume") is not None:
                    result["text"] += " Объём — " + agents.number(p["volume"], 2) + " мл."
        if action == "risk" and cohort != "rueda" and uid and lookup(cohort, uid).get("risk") is not None:
            result["text"] += " Индивидуальная неопределённость не оценивалась. Только для исследования."
        if (
            self.model
            and action in ("method", "limits", "compare", "risk")
            and (
                cohort != "uploads"
                or action == "compare"
                or (uid and lookup(cohort, uid).get("risk") is not None)
            )
        ):
            topic = "rueda" if cohort == "rueda" and action != "compare" else action
            if topic in NOTES:
                if topic not in self.notes:
                    try:
                        self.notes[topic] = self.model.note(topic)
                    except (RuntimeError, ValueError):
                        self.notes[topic] = ""
                if self.notes[topic]:
                    result["explanation"] = self.notes[topic]
        return result

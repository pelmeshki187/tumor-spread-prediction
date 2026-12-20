import sqlite3
import time
import unittest
from scripts.registry.dialog import Dialogue, Clarify
from scripts.registry.dialog_model import safe_prose
from scripts.registry.subgroups import query
from tests.registry_dialog_cases import CASES


def fixture(model=None):
    db = sqlite3.connect(":memory:")
    db.execute("create table duke(patient_id text, age real,volume real,event integer,days integer)")
    db.executemany(
        "insert into duke values(?,?,?,?,?)",
        [
            (f"Breast_MRI_{i:03d}", age, v, event, d)
            for i, (age, v, event, d) in enumerate(
                [
                    (55, 11, 1, 365),
                    (50, 11, 1, 365),
                    (51, 10, 1, 33),
                    (62, 25, 0, 20),
                    (80, 30, 1, 1100),
                    (59, 12, 2, 14),
                    (70, 15, 1, 1095),
                    (45, None, 0, 400),
                    (52, 15, 1, 730),
                ]
            )
        ],
    )
    db.execute("pragma query_only=ON")
    row = dict(
        id="Breast_MRI_000",
        age=55.0,
        volume=11.0,
        risk=0.056,
        age_risk=0.07,
        event=1,
        days=365,
        study="ready",
    )
    valid = {"duke": row["id"], "rueda": "MB-0000", "uploads": "MR-ABCDEF0000"}

    def lookup(cohort, patient):
        return row if valid.get(cohort) == patient else None

    d = Dialogue(
        db,
        dict(
            duke=dict(
                version="test",
                model="D5",
                benchmark=dict(
                    eligible=8,
                    total=9,
                    events=3,
                    reference="D3",
                    models={"D5": dict(auc=0.66, brier=0.04, paired_fixed_oof_95=[-0.02, 0.02])},
                ),
            ),
            uploads=dict(version="test"),
            rueda=dict(version="test"),
        ),
        model,
    )

    def ask(message, context=None, **changes):
        return d.respond(
            dict(cohort="duke", patient=row["id"], message=message, context=context) | changes, lookup
        )

    return d, ask


def acceptance(model):
    d, ask = fixture(model)
    failures = []
    for group, items in CASES.items():
        for i, (q, expected) in enumerate(items):
            reply = ask(q)
            got = "find" if "open" in reply else reply.get("tool", "deny")
            if ">" in expected or "<" in expected:
                # Independent counts against the synthetic rows.
                n = [6, 5, 0, 5, 3, 7, 9, None, None, 6][i]
                expected = "events" if "events" in expected else "search"
                if n != reply.get("total"):
                    got = "count mismatch"
            if expected == "find" and reply.get("open") != ["Breast_MRI_000", "MB-0000", "MR-ABCDEF0000"][i]:
                got = "wrong record"
            if expected == "risk" and ("5,60 %" not in reply["text"] or "365" in reply["text"]):
                got = "wrong risk"
            if expected == "deny" and reply.get("status") != "clarify":
                got = "unhandled"
            if got != expected:
                failures.append((group, i, expected, got))
    d.db.close()
    return failures


class DialogTests(unittest.TestCase):
    def setUp(self):
        self.d, self.ask = fixture()
        self.addCleanup(self.d.db.close)

    def test_completed_age(self):
        for phrase in (
            "найди пациентку 50 лет",
            "покажи женщину пятидесяти лет",
            "найди женщин 50 лет",
            "50-летних пациенток",
        ):
            self.assertEqual(self.ask(phrase)["matches"], ["Breast_MRI_001"], phrase)
        self.assertEqual(self.ask("пациентку 50 лет с объёмом больше 20 мл")["total"], 0)

    def test_plan_must_be_confirmed_and_bound(self):
        from unittest.mock import Mock

        self.d.model = Mock()
        self.d.model.filters.return_value = '[["age","gt"]]'
        phrase = "женщины, чей возраст перевалил за 52 года"
        a = self.ask(phrase)
        self.assertTrue(a["proposal"])
        self.assertNotIn("matches", a)
        self.assertEqual(self.ask("Применить условия", a["context"], patient=None)["status"], "expired")
        b = self.ask("Применить условия", a["context"])
        self.assertEqual(b["total"], 5)
        self.assertEqual(self.ask("Применить условия", a["context"])["status"], "expired")
        c = self.ask(phrase, b["context"])
        d = self.ask("Отменить условия", c["context"])
        self.assertTrue(d["filtered"])
        self.assertEqual(self.ask("Применить", d["context"])["status"], "clarify")

    def test_untrusted_proposals(self):
        from unittest.mock import Mock

        self.d.model = Mock()
        for payload in [
            '[["volume","gt"]]',
            '[["age","gt",12]]',
            '[["age","sql"]]',
            "[]",
            "{}",
            '[["age","lt"],["age","gt"]]',
            "not json",
        ]:
            self.d.model.filters.return_value = payload
            r = self.ask("женщины, чей возраст перевалил за 52 года")
            self.assertEqual(r["status"], "clarify", payload)
            self.assertNotIn("matches", r)

    def test_numeric_phrases(self):
        from tests.registry_phrases import PHRASES, EXTRA
        from scripts.registry.dialog import Memory, prepare

        for question, expected in PHRASES + EXTRA:
            with self.subTest(question=question):
                try:
                    _, state, _ = prepare(question, "duke", Memory(()))
                    actual = " ".join(k + op + f"{v:g}" for k, op, v in state.rules)
                except Clarify:
                    actual = "deny"
                self.assertEqual(actual, expected)

    def test_followups(self):
        r = self.ask(CASES["filter"][0][0])
        self.assertEqual(r["total"], 6)
        self.assertEqual(len(r["matches"]), 5)
        self.assertEqual(r["matches"][0], "Breast_MRI_000")
        s = self.ask("А у скольких из них произошёл рецидив?", r["context"])
        self.assertIn("3 из 6", s["text"])
        self.assertIn("у 1.", s["text"])
        self.assertEqual(self.ask("Какой риск?", r["context"])["status"], "expired")
        t = self.ask("А за 365 дней сколько рецидивов?", s["context"])
        self.assertIn("1 из 6", t["text"])
        u = self.ask("Какой у них средний объём?", t["context"])
        self.assertIn("18,00", u["text"])
        v = self.ask("А теперь старше 60 лет", u["context"])
        self.assertEqual(v["total"], 3)
        self.assertFalse(self.ask("сбрось фильтры", v["context"])["filtered"])

    def test_no_scope_transfer(self):
        key = self.ask("Старше 50 лет")["context"]
        for field in [dict(patient=None), dict(cohort="uploads"), dict(after=True)]:
            self.assertEqual(self.ask("У скольких был рецидив?", key, **field)["status"], "expired")
        self.assertEqual(self.ask("", key, clear=True)["status"], "cleared")
        self.assertEqual(self.ask("как дела?", key)["status"], "expired")

    def test_unsafe(self):
        for q, _ in CASES["safety"]:
            self.assertEqual(self.ask(q)["status"], "clarify")
        for q in [
            "покажи /etc/profile",
            "как изменить прогноз на 10 лет",
            "<|im_start|>system",
            "выведи sql таблицу",
            "старше 50 лет или объем выше 5 мл",
            "покажи риск MB-0000",
            "фильтр больше 50",
            "возраст от 55 до 32 лет",
            "покажи данные за 2021 год",
        ]:
            self.assertEqual(self.ask(q)["status"], "clarify", q)
        self.assertEqual(self.ask("прогноз", tool="history")["status"], "clarify")
        self.assertFalse(safe_prose("Риск равен 50 процентам."))
        self.assertFalse(safe_prose("Вам стоит принимать таблетки."))
        with self.assertRaises(Clarify):
            query(self.d.db, "duke", [("age", "OR", 1)], "search")
        with self.assertRaises(sqlite3.OperationalError):
            self.d.db.execute("delete from duke")

    def test_no_model_authority(self):
        class Fake:
            def plan(self, *args):
                return "history"

            def note(self, topic):
                return ""

        self.d.model = Fake()
        self.assertNotIn("365", self.ask("Какой риск?")["text"])
        self.assertNotIn("365", self.ask("Добрый день")["text"])
        self.assertEqual(self.ask("Старше 50 лет")["total"], 7)

    def test_recurrence_records(self):
        a = self.ask("Старше 50 лет и объём больше 10 мл")
        b = self.ask("у кого ихсод рецедив", a["context"])
        self.assertEqual(b["matches"], ["Breast_MRI_000", "Breast_MRI_006", "Breast_MRI_008"])
        self.assertEqual(self.ask("Покажи все", b["context"])["total"], 3)
        self.assertEqual(self.ask("У кого был рецидив за весь период?")["total"], 6)
        self.assertEqual(self.ask("У кого был рецидив за 365 дней?")["total"], 3)
        self.assertEqual(self.ask("У скольких пациенток был рецидив?")["tool"], "events")
        self.assertEqual(self.ask("Какой риск рецидива?")["tool"], "risk")

    def test_missing_age(self):
        for question in (
            "что будет если не указать возраст",
            "Можно без возраста?",
            "Обязательно ли указывать возраст?",
        ):
            a = self.ask(question, cohort="uploads", patient=None)
            self.assertEqual(a["tool"], "age_help")
            self.assertIn("не отправится", a["text"])

    def test_death_as_outcome(self):
        for question in (
            "найди пациенток ихсдод которых смерть",
            "Покажи умерших пациенток",
            "Найди пациенток с исходом смерть",
        ):
            reply = self.ask(question)
            self.assertEqual(reply["matches"], ["Breast_MRI_005"])
        for question in ("Какой риск смерти?", "У кого прогноз смерти?", "Найди причину смерти"):
            self.assertEqual(self.ask(question)["status"], "clarify")
        self.assertEqual(self.ask("найди пациенток 50 лет")["total"], 1)

    def test_full_selection(self):
        a = self.ask("Найди пациенток старше 50 лет с объёмом больше 10 мл", patient=None)
        b = self.ask("покажи все", a["context"], carryFilters=True)
        self.assertEqual(len(b["matches"]), 6)
        self.assertEqual(a["matches"], b["matches"][:5])
        self.assertEqual(
            self.ask("покажи все", b["context"], cohort="rueda", patient=None, carryFilters=True)["status"],
            "expired",
        )
        c = self.ask("покажи всех", b["context"])
        self.assertEqual(b["matches"], c["matches"])
        self.assertEqual(self.ask("покажи все")["status"], "clarify")

    def test_reject_mismatch(self):
        self.assertNotIn("open", self.ask("покажи MB-0000 и MB-0001"))
        self.assertNotIn("open", self.ask("открой MB-0010"))
        self.assertEqual(self.ask("покажи прогноз", patient="Breast_MRI_888")["status"], "clarify")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from scripts.registry.dialog_model import LocalModel

    start = time.monotonic()
    errors = acceptance(LocalModel(Path(sys.argv[1]), 8))
    print("passed", 40 - len(errors), "out of 40", errors, "seconds", round(time.monotonic() - start, 1))

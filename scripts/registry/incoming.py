"""Private study store, separate from the frozen cohorts. Browser filenames are never used."""

from contextlib import contextmanager, closing
import json
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading

from scripts.project_data import sha256
from scripts.registry.imaging import Imaging

LIMIT = 1024**3
FORMATS = {"nii", "nii.gz", "dicom"}


def validate(meta, remaining):
    if not isinstance(meta, dict) or meta.get("confirmed") is not True:
        raise ValueError("Подтвердите проверку фаз и обезличивание")
    fmt, parts = meta.get("format"), meta.get("sizes")
    if not isinstance(fmt, str) or fmt not in FORMATS or not isinstance(parts, list) or len(parts) != 2:
        raise ValueError("Нужны две фазы одного формата")
    for sizes in parts:
        if not isinstance(sizes, list) or not (
            2 <= len(sizes) <= 1024 if fmt == "dicom" else len(sizes) == 1
        ):
            raise ValueError("Для каждой фазы нужна одна серия DICOM или один том NIfTI")
        if not all(type(n) is int and 0 < n <= (16 * 1024**2 if fmt == "dicom" else LIMIT) for n in sizes):
            raise ValueError("Недопустимый размер файла")
    if sum(map(sum, parts)) != remaining or remaining > LIMIT:
        raise ValueError("Проверьте размер загрузки")
    age, day, parent = meta.get("age"), meta.get("day"), meta.get("parent")
    if type(age) not in (int, float) or not 18 <= age <= 100:
        raise ValueError("Укажите возраст от 18 до 100 лет")
    if (
        type(day) is not int
        or not 0 <= day <= 36500
        or not isinstance(parent, str)
        or bool(day) != bool(parent)
    ):
        raise ValueError("Укажите день повторного исследования")


def receive(stream, length, folder):
    if not 4 < length <= LIMIT:
        raise ValueError("Допустимо до 1 ГиБ")
    size = int.from_bytes(stream.read(4), "big")
    if not 0 < size <= min(32768, length - 4):
        raise ValueError("Неверный формат")
    meta = json.loads(stream.read(size))
    validate(meta, length - 4 - size)
    for channel, sizes in enumerate(meta["sizes"]):
        for i, size in enumerate(sizes):
            with (folder / f"{channel}_{i}").open("xb") as f:
                while size:
                    chunk = stream.read(min(size, 1024**2))
                    if not chunk:
                        raise ValueError("Загрузка прервалась")
                    f.write(chunk)
                    size -= len(chunk)
    return meta


class Studies:
    def __init__(self, directory, model, duke):
        self.home = directory.resolve()
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.model, self.duke = model.resolve(), duke.resolve()
        self.version = sha256(model)
        self.lock = threading.Lock()
        self.upload_lock = threading.Lock()
        self.viewer = Imaging(self.home)
        self.viewer.cases = {}
        with self.db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS studies(
                id TEXT PRIMARY KEY, family TEXT NOT NULL, day INTEGER NOT NULL,
                age REAL NOT NULL, status TEXT NOT NULL, result TEXT, error TEXT,
                UNIQUE(family,day))""")
            db.execute("UPDATE studies SET status='queued' WHERE status='running'")
        self.wake = threading.Event()
        self.wake.set()
        threading.Thread(target=self.worker, daemon=True).start()

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.home / "studies.sqlite3", timeout=15)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    def add(self, stream, length):
        if not self.upload_lock.acquire(False):
            raise ValueError("Уже идёт загрузка. Попробуйте позже")
        uid = "MR-" + secrets.token_hex(5).upper()
        folder = self.home / uid
        created = False
        try:
            if shutil.disk_usage(self.home).free < 10 * LIMIT:
                raise ValueError("Недостаточно места")
            folder.mkdir(mode=0o700)
            created = True
            raw = folder / "raw"
            raw.mkdir()
            meta = receive(stream, length, raw)
            (folder / "format").write_text(meta["format"])
            with self.db() as db:
                family = uid
                if meta["parent"]:
                    row = db.execute(
                        "SELECT family FROM studies WHERE id=? AND status='ready'", (meta["parent"],)
                    ).fetchone()
                    if not row:
                        raise ValueError("Выберите обработанное исходное исследование")
                    family = row[0]
                db.execute(
                    "INSERT INTO studies VALUES (?,?,?,?,'queued',NULL,NULL)",
                    (uid, family, meta["day"], meta["age"]),
                )
        except Exception:
            if created:
                shutil.rmtree(folder)
            raise
        finally:
            self.upload_lock.release()
        self.wake.set()
        return uid

    def worker(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            while True:
                with self.db() as db:
                    row = db.execute(
                        "SELECT * FROM studies WHERE status='queued' ORDER BY rowid LIMIT 1"
                    ).fetchone()
                    if not row:
                        break
                    db.execute("UPDATE studies SET status='running' WHERE id=?", (row["id"],))
                folder = self.home / row["id"]
                try:
                    with (folder / "process.log").open("ab") as log:
                        subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "scripts.registry.process_study",
                                str(folder),
                                str(self.model),
                                self.version,
                                str(self.duke),
                                str(row["age"]),
                                str(row["day"]),
                            ],
                            check=True,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,
                        )
                    result = (folder / "result.json").read_text()
                    json.loads(result)
                    with self.db() as db:
                        db.execute(
                            "UPDATE studies SET status='ready',result=? WHERE id=?", (result, row["id"])
                        )
                except Exception:
                    message = "Обработка не завершена. Проверьте данные и повторите загрузку."
                    if (folder / "error").exists():
                        message = (folder / "error").read_text()
                    with self.db() as db:
                        db.execute(
                            "UPDATE studies SET status='failed',error=?,family=id WHERE id=?",
                            (message, row["id"]),
                        )
                finally:
                    shutil.rmtree(folder / "raw", ignore_errors=True)

    def lookup(self, query="", patient=""):
        with self.db() as db:
            if not patient:
                ids = [
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM studies WHERE instr(lower(id),lower(?))>0 ORDER BY rowid DESC",
                        (query,),
                    )
                ]
                return dict(ids=ids, count=len(ids))
            row = db.execute("SELECT * FROM studies WHERE id=?", (patient,)).fetchone()
            if not row:
                return None
            info = dict(row)
            result = json.loads(info.pop("result") or "{}")
            result.pop("files", None)
            info.update(result)
            if info["status"] == "running":
                stage = self.home / patient / "stage"
                if stage.exists():
                    info["progress"] = stage.read_text()
            info["visits"] = [
                dict(
                    id=r["id"],
                    day=r["day"],
                    volume=json.loads(r["result"])["volume"],
                    diameter=json.loads(r["result"])["diameter"],
                )
                for r in db.execute(
                    "SELECT * FROM studies WHERE family=? AND status='ready' ORDER BY day", (row["family"],)
                )
            ]
            return info

    def get(self, uid, *args):
        with self.lock:
            if uid not in self.viewer.cases:
                with self.db() as db:
                    row = db.execute(
                        "SELECT result FROM studies WHERE id=? AND status='ready'", (uid,)
                    ).fetchone()
                if not row:
                    raise KeyError(uid)
                data = json.loads(row[0])
                manifest = dict(mask_sha256=data["files"]["mask"], volume_mm3=(data["volume"] or 0) * 1000)
                if data["study"] == "empty":
                    manifest["error"] = "empty_prediction"
                self.viewer.cases[uid] = (uid, manifest, dict(sha256=data["files"]))
            self.viewer.root = self.home / uid
            return self.viewer.get(uid, *args)

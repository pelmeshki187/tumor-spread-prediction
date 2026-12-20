"""Loopback registry with optional private MRI processing."""
import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import re
import zipfile
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from scripts.duke.predict import strata
from scripts.validation import H as HORIZON_DAYS, evaluate, folds, weights
from scripts.rueda.risks import AFTER_LOCAL_EVENTS, FIRST_EVENTS, estimate_curves, summarize
from scripts.project_data import DATA, SEED, sha256
from scripts.duke.prepare import load_prepared

from scripts.registry.dialog import Dialogue
from scripts.registry.dialog_model import LocalModel

UI = Path(__file__).with_name("registry_ui")
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}


def scenarios(db):
    result = {}
    for view, labels in (("first_outcomes", FIRST_EVENTS), ("outcomes_after_local", AFTER_LOCAL_EVENTS)):
        frame = pd.read_sql_query(f"SELECT time_days, outcome FROM {view}", db)
        curves = estimate_curves(frame, labels)
        summary = summarize(frame, labels, curves)
        days, rates, bounds = curves
        j = list(labels).index("distant") + 1
        series = np.column_stack((days, rates[j], bounds[j].T))
        summary["curve"] = series[days <= HORIZON_DAYS].tolist()
        result[view] = summary
    return result


def benchmark(oof, outcomes, model):
    # Reproduce the nested comparison on the common set, before age fallback.
    out = outcomes.loc[oof.index]
    y, w = np.zeros(len(out)), np.zeros(len(out))
    for k in range(5):
        test = oof.fold == k
        y[test], w[test] = weights(out[~test], out[test])
    names = ["D0", "D1", "D2", "D3"] + (["D5"] if model == "D5" else [])
    predictions = {key: oof[key].to_numpy() for key in names}
    reference = "D1" if model == "D3" else "D3"
    return dict(models=evaluate(y, w, predictions, reference, SEED), reference=reference,
                total=len(outcomes), eligible=len(out), events=int(y.sum()), early=int((w == 0).sum()))


def duke_table(folder, mode):
    base, outcomes, _, _ = load_prepared(folder / "baseline")
    file = folder / mode / "coverage.csv"
    cover = pd.read_csv(file, index_col="patient_id")
    if not cover.index.is_unique or set(cover.index) != set(base.index):
        raise ValueError("Duke coverage does not match cohort")
    cover = cover.loc[base.index]
    if not np.array_equal(cover.fold, folds(strata(outcomes), SEED)):
        raise ValueError("Duke folds differ")
    model = "D3" if mode == "published_proxy" else "D5"
    flag = model + "_fallback"
    if mode == "published_proxy" and "fallback" in cover:
        # Older published-volume exports had only one fallback policy.
        if flag in cover and not cover[flag].equals(cover["fallback"]):
            raise ValueError("Conflicting D3 fallback flags")
        flag = "fallback"
    if flag not in cover:
        raise ValueError(f"Missing {flag} in Duke coverage")
    absent = cover[flag]
    risk = cover[model + "_or_age"]
    if (absent.dtype != bool or not risk.between(0, 1).all() or not cover.D1.between(0, 1).all()
            or not risk[absent].equals(cover.D1[absent])):
        raise ValueError("Invalid risk or fallback")
    oof = pd.read_csv(file.parent / "oof.csv", index_col="patient_id")
    if not oof.index.is_unique or set(oof.index) != set(base.index[~absent]):
        raise ValueError("Inconsistent OOF coverage")
    if (not oof.fold.equals(cover.loc[oof.index, "fold"])
            or not oof[model].equals(risk.loc[oof.index])):
        raise ValueError("Inconsistent OOF predictions")
    volume = np.expm1(base.log1p_tumor_volume_mm3) / 1000
    if mode == "published_proxy" and not volume.isna().equals(absent):
        raise ValueError("Volume missingness differs")
    rows = pd.DataFrame(dict(age=base.age_mri_years, days=outcomes.time_days,
                             event=outcomes.event_type, fold=cover.fold, age_risk=cover.D1,
                             risk=risk.mask(absent), volume=volume if model == "D3" else None))
    return rows, {"model": model, "version": sha256(file)[:12],
                  "benchmark": benchmark(oof, outcomes, model)}


def build(data, mode, imaging=None):
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.row_factory = sqlite3.Row
    meta = {}
    path = data / "derived/rueda/rueda.sqlite3"
    if path.exists():
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as src:
            src.backup(db)
        meta["rueda"] = {"version": db.execute("SELECT sha256 FROM source").fetchone()[0][:12],
                         "scenarios": scenarios(db)}
    folder = data / "derived/duke"
    if (folder / mode / "coverage.csv").exists() and (folder / mode / "oof.csv").exists() and (
            folder / "baseline/manifest.json").exists():
        rows, meta["duke"] = duke_table(folder, mode)
        rows.to_sql("duke", db, index_label="patient_id", dtype={"volume": "REAL"})
    if imaging is not None:
        if mode != "server_v2" or "duke" not in meta:
            raise ValueError("MRI requires Duke server_v2 data")
        imaging.attach(db, folder)
        meta["duke"]["imaging"] = imaging.info
    preview = data / "derived/registry_preview.zip"
    if preview.exists():
        with zipfile.ZipFile(preview) as z:
            meta["pilot"] = json.loads(z.read("meta.json"))
    if not meta:
        raise ValueError("Не найдены данные ни для Rueda, ни для Duke. Проверьте путь в TUMOR_DATA_ROOT.")
    db.execute("PRAGMA query_only=ON")
    return db, meta


def lookup(db, cohort, query, patient):
    if cohort == "rueda":
        table, key = "patients", "metabric_id"
        detail = """SELECT p.metabric_id AS id, age_at_diagnosis AS age, tumor_size_mm,
                    er_status, stage, p.followup_end_day, local_day, distant_day, death_day
                    FROM patients p JOIN history_days USING(metabric_id) WHERE p.metabric_id=?"""
    else:
        table, key = "duke", "patient_id"
        detail = "SELECT patient_id AS id, * FROM duke WHERE patient_id=?"
    if patient:
        row = db.execute(detail, (patient,)).fetchone()
        return dict(row) if row else None
    where = f"FROM {table} WHERE instr(lower({key}), lower(?)) > 0"
    count = db.execute("SELECT count(*) " + where, (query,)).fetchone()[0]
    ids = db.execute(f"SELECT {key} {where} ORDER BY {key}", (query,))
    return {"count": count, "ids": [r[0] for r in ids]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Never log search terms or IDs.

    def find(self, cohort, patient, query=""):
        if cohort == "uploads":
            return self.server.studies.lookup(query, patient)
        return lookup(self.server.db, cohort, query, patient)

    def upload(self):
        if not self.server.studies or self.headers.get_content_type() != "application/octet-stream":
            return self.send_error(403)
        try:
            self.connection.settimeout(120)
            uid = self.server.studies.add(self.rfile, int(self.headers.get("Content-Length", "0")))
            result = dict(id=uid)
        except sqlite3.IntegrityError:
            result = dict(error="Исследование за этот день уже есть.")
        except (ValueError, TypeError, RecursionError, OSError, sqlite3.Error):
            result = dict(error="Проверьте размер, формат, возраст и день визита. Если идёт другая загрузка, повторите позже.")
        self.respond("application/json", json.dumps(result).encode(), 400 if "error" in result else 201)

    def do_POST(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if (self.headers.get("Origin") != origin or
                self.headers.get("Host") != origin[7:] or self.headers.get("Transfer-Encoding")):
            return self.send_error(403)
        if self.path == "/api/upload":
            return self.upload()
        if (self.path != "/api/assistant" or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 4096:
                return self.send_error(400)
            self.connection.settimeout(10)
            params = json.loads(self.rfile.read(n))
            if not isinstance(params, dict) or any(not isinstance(v, (str, bool, type(None))) for v in params.values()):
                return self.send_error(400)
            result = self.server.dialogue.respond(params, self.find)
            print("registry-dialog-v2", result.get("tool","none"), result.get("status","ok"), flush=True)
        except (ValueError, KeyError, TypeError, RuntimeError, RecursionError, TimeoutError):
            return self.send_error(400)
        self.respond("application/json", json.dumps(result).encode())

    def do_GET(self):
        if (self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            return self.send_error(403)
        url = urlsplit(self.path)
        if url.path in ("/study", "/slice", "/mesh", "/largest") and self.server.imaging:
            args = parse_qs(url.query)
            try:
                uid = args["id"][0]
                viewer = self.server.studies if uid.startswith("MR-") and "uploads" in self.server.meta else self.server.imaging
                mime, body = viewer.get(uid, url.path[1:],
                            int(args.get("phase", ["1"])[0]), int(args.get("z", ["0"])[0]),
                            args.get("mask", ["1"])[0] == "1")
            except (KeyError, ValueError, OSError, RuntimeError):
                return self.send_error(404)
            return self.respond(mime, body)
        if url.path == "/favicon.ico":
            return self.respond("image/x-icon", b"")
        if re.fullmatch(r"/preview/[01]-[0-9]{1,4}-[01][.]png", url.path) and "pilot" in self.server.meta:
            with zipfile.ZipFile(DATA / "derived/registry_preview.zip") as z:
                try:
                    return self.respond("image/png", z.read(url.path.split("/")[-1]))
                except KeyError:
                    return self.send_error(404)
        if url.path in ASSETS:
            name, mime = ASSETS[url.path]
            body = (UI / name).read_bytes()
        else:
            mime = "application/json"
            cohort = url.path.removeprefix("/api/")
            if url.path == "/api/meta":
                value = self.server.meta
            elif cohort in ("duke", "rueda", "uploads") and cohort in self.server.meta:
                args = parse_qs(url.query)
                value = self.find(cohort, args.get("id", [""])[0], args.get("q", [""])[0])
            else:
                return self.send_error(404)
            body = json.dumps(value, allow_nan=False).encode()
        self.respond(mime, body)

    def respond(self, mime, body, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionResetError, BrokenPipeError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mode", choices=["published_proxy", "server_v2"],
                        default="published_proxy")
    parser.add_argument("--imaging", type=Path, help="Frozen Duke MRI run for server_v2")
    parser.add_argument("--llm", type=Path, help="Local Qwen3 GGUF, CPU only")
    parser.add_argument("--llm-threads", type=int, default=4, choices=range(1,17))
    parser.add_argument("--uploads", type=Path)
    parser.add_argument("--final-model", type=Path)
    args = parser.parse_args()
    if args.uploads and (not args.final_model or not args.imaging):
        parser.error("--uploads requires --final-model and --imaging")
    imaging = None
    if args.imaging:
        from scripts.registry.imaging import Imaging
        imaging = Imaging(args.imaging)
    db, meta = build(DATA, args.mode, imaging)
    selector = LocalModel(args.llm, threads=args.llm_threads) if args.llm else None
    meta["assistant"] = "Qwen3" if selector else "Команды"
    if selector:
        meta["assistantModel"] = selector.model_name
        meta["assistantThreads"] = args.llm_threads
    with closing(db), ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.studies = None
        if args.uploads:
            from scripts.registry.incoming import Studies
            server.studies = Studies(args.uploads, args.final_model, args.imaging)
            meta["uploads"] = dict(model="D5", version=server.studies.version[:12])
        server.db, server.meta = db, meta
        server.imaging = imaging
        server.dialogue = Dialogue(db, meta, selector)
        meta["dialogue"] = 2
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

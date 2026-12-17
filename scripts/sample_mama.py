"""Small Synapse sample. Never pass a personal access token on the command line."""
import argparse
import getpass
import hashlib
import json
import os
import re
import tempfile
from urllib.parse import urlparse

import requests

from project_data import DATA, save_json

BASE = "https://repo-prod.prod.sagebase.org/repo/v1"
LIMIT = 2_000_000_000


def children(parent):
    payload = {"parentId": parent, "includeTypes": ["folder", "file"],
               "sortBy": "NAME", "sortDirection": "DESC"}
    response = requests.post(BASE + "/entity/children", json=payload, timeout=30)
    response.raise_for_status()
    return {entry["name"]: entry["id"] for entry in response.json()["page"]}


def selection(n):
    images = children("syn64871114")
    masks = children("syn64871175")
    selected = {}
    for key, folder in images.items():
        if not key.startswith("NACT_") or key+".nii.gz" not in masks:
            continue
        phases = children(folder)
        if all(key+s in phases for s in ("_0000.nii.gz", "_0001.nii.gz")):
            selected[key] = {"pre": phases[key+"_0000.nii.gz"], "post1": phases[key+"_0001.nii.gz"],
                             "mask": masks[key+".nii.gz"]}
        if len(selected) == n:
            return selected
    raise ValueError("Insufficient matched NACT studies")


def credential(window):
    if window:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
        root.title("Synapse · MAMA-MIA — вход")
        root.attributes("-topmost", True)
        root.resizable(False, False)
        panel = ttk.Frame(root, padding=18)
        panel.grid()
        ttk.Label(panel, text="Synapse PAT · View + Download").grid(row=0, column=0, sticky="w")
        entry = ttk.Entry(panel, show="*", width=48)
        entry.grid(row=1, column=0, pady=10)
        status = tk.StringVar(value="Токен не сохраняется. Окно закроется через 10 минут.")
        ttk.Label(panel, textvariable=status).grid(row=2, column=0, columnspan=2, sticky="w")
        token = None

        def paste(event=None):
            try:
                text = root.clipboard_get().strip()
            except tk.TclError:
                status.set("В буфере обмена нет текста.")
                return "break"
            if not text or any(c.isspace() for c in text):
                status.set("Скопируйте только токен, без пояснений.")
                return "break"
            entry.delete(0, tk.END)
            entry.insert(0, text)
            status.set("Вставлено. Нажмите «Загрузить».")
            return "break"

        def submit(event=None):
            nonlocal token
            token = entry.get().strip()
            if not token or any(c.isspace() for c in token):
                status.set("Проверьте ввод.")
                return
            root.destroy()

        ttk.Button(panel, text="Вставить", command=paste).grid(row=1, column=1, padx=8)
        ttk.Button(panel, text="Загрузить", command=submit).grid(row=3, column=1, pady=10)
        ttk.Button(panel, text="Отмена", command=root.destroy).grid(row=3, column=0, sticky="w")
        entry.bind("<<Paste>>", paste)
        entry.bind("<Control-KeyPress>", lambda e: paste() if e.keycode == 86 else None)
        root.bind("<Return>", submit)
        root.bind("<Escape>", lambda e: root.destroy())
        entry.focus_set()
        root.after(600000, root.destroy)
        root.mainloop()
    else:
        token = os.environ.get("SYNAPSE_AUTH_TOKEN") or getpass.getpass("Synapse PAT: ")
    if not token or not token.strip():
        raise SystemExit("No credentials supplied")
    return token.strip()


def fetch(entity, token, target, remaining):
    response = requests.get(f"{BASE}/entity/{entity}/file", params={"redirect": "false"},
                            headers={"Authorization": "Bearer " + token},
                            allow_redirects=False, timeout=45)
    if response.status_code != 200:
        raise SystemExit(f"Synapse HTTP {response.status_code}. Check token, scope and access terms.")
    url = response.text.strip().strip('"')
    if urlparse(url).scheme != "https":
        raise ValueError("Expected HTTPS download")
    total = 0
    checksum = hashlib.sha256()
    temp = None
    try:
        with requests.get(url, stream=True, timeout=90, allow_redirects=False) as source:
            if source.status_code != 200 or int(source.headers.get("Content-Length", 0)) > remaining:
                raise ValueError("Download unavailable or too large")
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as file:
                from pathlib import Path
                temp = Path(file.name)
                for block in source.iter_content(262144):
                    total += len(block)
                    if total > remaining:
                        raise ValueError("Download budget exceeded")
                    file.write(block)
                    checksum.update(block)
        with temp.open("rb") as file:
            if file.read(2) != b"\x1f\x8b":
                raise ValueError("Expected compressed NIfTI")
        temp.replace(target)
        return {"entity": entity, "bytes": total, "sha256": checksum.hexdigest()}
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", action="store_true")
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--cached", action="store_true", help="Reuse a previously matched public catalog")
    parser.add_argument("--count", type=int, default=10, choices=range(1, 11))
    args = parser.parse_args()
    root = DATA / "raw/mama_sample"
    root.mkdir(exist_ok=True, parents=True)
    if args.cached:
        studies = json.loads((root / "catalog.json").read_text())
        if not (len(studies) == args.count and all(
                re.fullmatch(r"NACT_[0-9]+", k) and set(parts) == {"pre", "post1", "mask"}
                and all(re.fullmatch(r"syn[0-9]+", item) for item in parts.values())
                for k, parts in studies.items())):
            raise ValueError("Invalid cached catalog")
    else:
        studies = selection(args.count)
        save_json(root / "catalog.json", studies)
    print(f"Matched {len(studies)} non-Duke NACT studies", flush=True)
    if args.list_only:
        return
    token = None
    log = root / "files.json"
    files = json.loads(log.read_text()) if log.exists() else {}
    used = sum(item["bytes"] for item in files.values())
    for i, (key, parts) in enumerate(studies.items(), 1):
        for name, entity in parts.items():
            dest = root / f"{key}_{name}.nii.gz"
            if dest.exists():
                if files[dest.name]["entity"] != entity or hashlib.sha256(dest.read_bytes()).hexdigest() != files[dest.name]["sha256"]:
                    raise ValueError("Existing sample differs from manifest")
                continue
            if token is None:
                token = credential(args.window)
            item = fetch(entity, token, dest, LIMIT-used)
            used += item["bytes"]
            files[dest.name] = item
            save_json(log, files)
        print(f"Complete {i}/{len(studies)} ({used} bytes)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as exc:
        raise SystemExit("Network error: " + type(exc).__name__) from None

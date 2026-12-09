"""Assemble and verify the native, per-patient RL extractions and their local media."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq

GRPO = Path(__file__).resolve().parents[1]
ICLR = GRPO.parent
ROOT = ICLR.parent
DATA = GRPO / "data"
NAME = "rl_reextracted_20261208"
OUT = DATA / NAME
STAGE = DATA / ("." + NAME + ".building")
TERRA = ROOT / "artifacts/extraction_v2_terra_rl_opd_20261126"
SOL = ROOT / "artifacts/extraction_v2_sol_rl_train_remaining_20261208"
STANDARD = ICLR / "standardized"
REFERENCES = DATA / "diagnostic_references/20261206_rl_train"
ASSET_META = ROOT / "Dataset/RareArena_parquet/osce_inputs"
MEDIA_ROOTS = [ICLR / "Image", ROOT / "Dataset/RareArena_images"]
SPLITS = ("rl_train", "rl_val", "rl_val_extended")
PHASES = {"OSCE_Examination": dict, "2_Initial_Dx": dict, "3_Intervention": dict,
          "4_Tx_Response": dict, "5_Etiology_Dx": list, "6_Definitive_Plan": dict}

sys.path.insert(0, str(ROOT / "code"))
from profile_test_ids import patient_tests
from workup_event_ids import workup_events


def lines(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def put(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_profile(row):
    profile = row["profile"]
    tree = profile["Case_Profile"]
    require(set(tree) == set(PHASES) and all(isinstance(tree[k], t) for k, t in PHASES.items())
            and isinstance(profile["Gold_Answer"], str) and profile["Gold_Answer"].strip(), row["case_id"])
    tests = [t["test_id"] for _, t in patient_tests(tree)]
    events = [e.record["event_id"] for e in workup_events(profile)]
    require(all(i.startswith("patient:" + row["case_id"] + ":T") for i in tests)
            and len(tests) == len(set(tests)) and len(events) == len(set(events)), f"Invalid IDs for {row['case_id']}")
    return len(tests), len(events)


def profiles():
    with (STANDARD / "case_index.csv").open(encoding="utf-8-sig", newline="") as f:
        index = {r["case_id"]: r for r in csv.DictReader(f) if r["dataset_split"] in SPLITS}
    rosters = {s: list(lines(DATA / (s + ".jsonl"))) for s in SPLITS}
    full = {s: set(r["pmcid"] for r in rows) for s, rows in rosters.items()}
    test = set((ICLR / "split/test_pmcids.FROZEN.txt").read_text(encoding="utf-8-sig").split())
    require(all(not (full[s] & test) for s in SPLITS) and
            len(set.union(*full.values())) == sum(map(len, full.values())), "Official splits overlap")
    refs = {r["target_patient"]["case_id"]: r["target_patient"] for r in lines(REFERENCES / "patient_packets.jsonl")}
    train_ids = {k for k, v in index.items() if v["dataset_split"] == "rl_train"}
    require(refs.keys() == train_ids, "Diagnostic reference patient roster differs from RL train")
    source_ids = {s: set() for s in SPLITS}
    stats = {s: Counter() for s in SPLITS}
    by_case, origin, run_for_article = {}, {}, {}
    sol_file = SOL / "rl_train_cases.jsonl"
    sol_report = json.loads((SOL / "delivery_summary.json").read_text(encoding="utf-8"))
    require(digest(sol_file) == sol_report["sha256"]["rl_train_cases.jsonl"], "Sol delivery checksum mismatch")
    terra_valid = {r["pmcid"] for r in lines(TERRA / "validation.jsonl") if r["structure_ok"]}
    for path, run in [(STANDARD / "profiles_per_patient.jsonl", TERRA), (sol_file, SOL)]:
        for number, row in enumerate(lines(path), 1):
            key, pm = row["case_id"], row["pmcid"]
            idx = index.get(key)
            if run == TERRA:
                if not idx or "/new_format/terra_rl_20261126/" not in idx["source_file"]:
                    continue
                require(int(idx["line"]) == number and pm in terra_valid and row["model"] == "gpt-6.1-terra", key)
            else:
                require(idx and idx["dataset_split"] == "rl_train" and idx["source_file"].endswith("/old_format/rl_train.parquet")
                        and row["model"] == "gpt-6.2-sol" and row["benchmark_case_id"] == key, key)
            split = idx["dataset_split"]
            require(key not in by_case and pm == idx["pmcid"] and pm in full[split], key)
            require(run_for_article.setdefault(pm, run) == run, f"Overlapping extractions in {pm}")
            require((row.get("rarearena_case_id") or "") == idx["rarearena_case_id"], f"Patient mapping mismatch: {key}")
            row["dataset_split"] = split
            row["benchmark_case_id"] = key
            source = "extraction" if row.get("rarearena_case_id") else ""
            if split == "rl_train":
                target = refs[key]
                require(target["pmcid"] == pm and (not source or row["rarearena_case_id"] == target["rarearena_case_id"]), key)
                if not source and target.get("rarearena_case_id"):
                    row["rarearena_case_id"] = target["rarearena_case_id"]
                    source = "diagnostic_reference_patient_index"
                    stats[split]["external_ids_from_reference_index"] += 1
            row["extraction_run"] = run.name
            n_tests, n_events = validate_profile(row)
            stats[split].update(test_ids=n_tests, workup_event_ids=n_events, patients=1)
            if row.get("diagnosis_label_review"):
                stats[split]["diagnosis_label_flags"] += 1
            if not row.get("rarearena_case_id"):
                stats[split]["without_external_patient_id"] += 1
            by_case[key], origin[key] = row, source
            source_ids[split].add(pm)
    require(set(k for k, r in by_case.items() if r["dataset_split"] == "rl_train") == train_ids, "Incomplete training coverage")
    require(source_ids["rl_train"] == full["rl_train"], "Training article mismatch")
    return by_case, origin, run_for_article, rosters, full, stats


def write_cases(by_case, origin, rosters, full, stats):
    groups = defaultdict(list)
    for key, row in by_case.items():
        groups[row["pmcid"]].append(key)
    task_rows = list(lines(DATA / "rl_train_nocheck.jsonl"))
    tasks = {r["pmcid"]: r for r in task_rows}
    require(len(tasks) == len(task_rows) and set(tasks) == full["rl_train"], "Current training pool differs from release")
    paths = {"rl_train": "rl_train_cases.jsonl", "rl_val": "validation/rl_val_cases.jsonl",
             "rl_val_extended": "validation/rl_val_extended_cases.jsonl"}
    with (STAGE / "case_index.csv").open("w", encoding="utf-8", newline="") as index, \
            (STAGE / "tasks/train_patients.jsonl").open("w", encoding="utf-8", newline="\n") as patient_tasks:
        out = csv.writer(index)
        out.writerow(["dataset_split", "file", "line", "case_id", "pmcid", "rarearena_case_id", "rarearena_id_source",
                      "model", "extraction_run", "article_task_kind", "diagnosis_label_review"])
        for split in SPLITS:
            articles = list(dict.fromkeys(r["pmcid"] for r in rosters[split]))
            with (STAGE / paths[split]).open("w", encoding="utf-8", newline="\n") as stream:
                n = 0
                for pm in articles:
                    for key in sorted(groups[pm], key=lambda k: (by_case[k].get("patient_index") or 0, k)):
                        row = by_case[key]
                        require(row["dataset_split"] == split, key)
                        n += 1
                        put(stream, row)
                        kind = tasks[pm]["task_kind"] if split == "rl_train" else ""
                        out.writerow([split, paths[split], n, key, pm, row.get("rarearena_case_id"), origin[key],
                                      row["model"], row["extraction_run"], kind, bool(row.get("diagnosis_label_review"))])
                        if split == "rl_train":
                            put(patient_tasks, {"case_id": key, "pmcid": pm, "case_line": n, "article_task": tasks[pm]})
            stats[split]["articles"] = sum(bool(groups[p]) for p in articles)
            stats[split]["roster_articles"] = len(articles)
    for name in ("rl_train.jsonl", "rl_train_nocheck.jsonl"):
        shutil.copyfile(DATA / name, STAGE / "tasks" / name)
    return paths


def source_material(by_case, origins, stage=None):
    stage = STAGE if stage is None else stage
    articles = sorted(origins)
    split_for = {r["pmcid"]: r["dataset_split"] for r in by_case.values()}
    source_cases = pq.read_table(ROOT / "Dataset/RareArena_parquet/case_reports.parquet",
                                 filters=[("pmcid", "in", articles)], columns=["pmcid", "case_records"])
    external_ids = {r["pmcid"]: {x["case_id"] for x in r["case_records"]} for r in source_cases.to_pylist()}
    seen = set()
    supplied_units = defaultdict(set)
    for r in by_case.values():
        pm, rid = r["pmcid"], r.get("rarearena_case_id")
        if rid:
            require(rid in external_ids[pm] and rid not in seen, f"External ID mismatch: {pm} {rid}")
            seen.add(rid)
        supplied_units[pm].update((f["image_id"], u["panel_id"], u["path"].replace("\\", "/"))
                                  for f in r["figure_assets"] for u in f["units"])
        supplied_units[pm].update((t["table_id"], None, t["path"].replace("\\", "/")) for t in r["table_assets"])
    manifests = {run: {x["pmcid"]: x["input_sha256"] for x in json.loads((run / "manifest.json").read_text(encoding="utf-8"))["cases"]}
                 for run in set(origins.values())}
    media, picture_ids, table_ids = {}, set(), set()

    def add(path, pm, role, sha256=None, sha1=None):
        p = PurePosixPath(path.replace("\\", "/"))
        require(p.parts and p.parts[0] == pm and ".." not in p.parts and ":" not in path and not p.is_absolute(),
                f"Unexpected asset path {path}")
        entry = media.setdefault(p.as_posix(), {"pmcid": pm, "roles": set(), "hashes": {}})
        entry["roles"].add(role)
        for kind, value in [("sha256", sha256), ("sha1", sha1)]:
            if value:
                require(entry["hashes"].setdefault(kind, value) == value, f"Conflicting {kind} for {p}")

    def read_input(pm):
        run = origins[pm]
        raw = (run / "inputs" / (pm + ".json")).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == manifests[run][pm], f"Source input changed: {pm}")
        return json.loads(raw)

    with (stage / "sources/articles.jsonl").open("w", encoding="utf-8", newline="\n") as dest, ThreadPoolExecutor(6) as workers:
        for pm, case in zip(articles, workers.map(read_input, articles)):
            require(case["pmcid"] == pm, pm)
            units = set()
            for figure in case["figures"]:
                picture_ids.add(figure["image_id"])
                for unit in figure["units"]:
                    add(unit["path"], pm, "extraction_figure", sha256=unit["sha256"])
                    units.add((figure["image_id"], unit["panel_id"], unit["path"].replace("\\", "/")))
            for tab in case["tables"]:
                table_ids.add(tab["table_id"])
                add(tab["path"], pm, "extraction_table", sha256=tab["sha256"])
                units.add((tab["table_id"], None, tab["path"].replace("\\", "/")))
            require(supplied_units[pm] <= units, f"Patient asset absent from article input: {pm}")
            case.update(dataset_split=split_for[pm], extraction_run=origins[pm].name, input_sha256=manifests[origins[pm]][pm])
            put(dest, case)
    figures = pq.read_table(ASSET_META / "images.parquet", filters=[("image_id", "in", sorted(picture_ids))])
    tables = pq.read_table(ASSET_META / "tables.parquet", filters=[("table_id", "in", sorted(table_ids))])
    require(set(figures.column("image_id").to_pylist()) == picture_ids and
            set(tables.column("table_id").to_pylist()) == table_ids, "Missing source figure or table metadata")
    pq.write_table(figures, stage / "sources/figures.parquet", compression="zstd")
    pq.write_table(tables, stage / "sources/tables.parquet", compression="zstd")
    parents = {}
    for r in figures.select(["image_id", "pmcid", "local_path"]).to_pylist():
        parents[r["image_id"]] = r
        add(r["local_path"], r["pmcid"], "original_figure")
    for r in tables.select(["pmcid", "local_path"]).to_pylist():
        add(r["local_path"], r["pmcid"], "original_table")
    panels = pq.read_table(ICLR / "Image/panel_assets.parquet", filters=[("image_id", "in", sorted(picture_ids))])
    pq.write_table(panels, stage / "sources/panel_assets.parquet", compression="zstd")
    registry = pq.read_table(ROOT / "Dataset/rarearena_runs/panel_registry_v1/panel_registry.parquet",
                             columns=["image_id", "pmcid", "local_path", "src_sha1", "status"],
                             filters=[("image_id", "in", sorted(set(panels.column("image_id").to_pylist())))])
    pq.write_table(registry, stage / "sources/panel_sources.parquet", compression="zstd")
    registry_by_id = {r["image_id"]: r for r in registry.to_pylist()}
    for r in panels.to_pylist():
        fig = parents[r["image_id"]]
        source = registry_by_id[r["image_id"]]
        require(source["pmcid"] == fig["pmcid"] and r["src_sha1"] == source["src_sha1"], r["image_id"])
        add(source["local_path"], fig["pmcid"], "panel_registry_source", sha1=r["src_sha1"])
        add(r["crop_path"], fig["pmcid"], "panel_registry_crop", sha1=r["crop_sha1"])
        if r.get("group_crop_path"):
            add(r["group_crop_path"], fig["pmcid"], "panel_registry_group", sha1=r["group_crop_sha1"])
    differences = sorted(k for k, v in registry_by_id.items()
                         if v["local_path"].replace("\\", "/") != parents[k]["local_path"].replace("\\", "/"))
    return media, split_for, {"figures": len(picture_ids), "table_images": len(table_ids), "registry_rows": panels.num_rows,
                              "catalogue_paths_different_from_registered_source": differences}


def write_image_index(folder):
    source = folder / "sources"
    rows = pq.read_table(source / "panel_sources.parquet", columns=["image_id", "local_path"]).to_pylist()
    registered = {r["image_id"]: r["local_path"].replace("\\", "/") for r in rows}
    temp = source / "image_index.jsonl.tmp"
    with temp.open("w", encoding="utf-8", newline="\n") as out:
        for case in lines(source / "articles.jsonl"):
            images = [{**{k: fig[k] for k in ("image_id", "order", "label", "category", "caption")},
                       "local_path": (registered[fig["image_id"]] if fig["segmented"] else fig["units"][0]["path"])}
                      for fig in case["figures"]]
            put(out, {"pmcid": case["pmcid"], "images": images})
    temp.replace(source / "image_index.jsonl")


def copy_references(by_case):
    want = {(r["case_id"], r["pmcid"]) for r in by_case.values() if r["dataset_split"] == "rl_train"}
    dest = STAGE / "reward_references_20261206"
    for name in ["annotations.jsonl", "validation.jsonl", "patient_packets.jsonl", "reference_sources.jsonl",
                 "training_manifest.csv", "release_verification.json", "key_evidence_rl_train.jsonl"]:
        src = (DATA if name == "key_evidence_rl_train.jsonl" else REFERENCES) / name
        if name in {"annotations.jsonl", "validation.jsonl", "key_evidence_rl_train.jsonl"}:
            pairs = [(r["case_id"], r["pmcid"]) for r in lines(src)]
            require(len(pairs) == len(want) and set(pairs) == want, f"Reward reference roster differs: {name}")
        shutil.copyfile(src, dest / name)
        require(digest(src) == digest(dest / name), f"Reward reference file changed: {name}")


def copy_media(media, split_for, bundle=None, stage=None):
    stage = STAGE if stage is None else stage
    def fetch(path):
        spec = media[path]
        last = None
        for root in MEDIA_ROOTS:
            try:
                data = (root / path).read_bytes()
            except FileNotFoundError:
                continue
            hashes = {"sha256": hashlib.sha256(data).hexdigest()}
            if "sha1" in spec["hashes"]:
                hashes["sha1"] = hashlib.sha1(data).hexdigest()
            if all(hashes[k] == v for k, v in spec["hashes"].items()):
                target = stage / "media" / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                return data, hashes["sha256"]
            last = root
        raise ValueError(f"Media bytes do not match the recorded source: {path} (last file found in {last})")

    ordered = sorted(media)
    total = 0
    with (stage / "sources/media_index.jsonl").open("w", encoding="utf-8", newline="\n") as inventory, ThreadPoolExecutor(6) as pool:
        for start in range(0, len(ordered), 96):
            chunk = ordered[start:start + 96]
            for path, (raw, sha) in zip(chunk, pool.map(fetch, chunk)):
                spec = media[path]
                put(inventory, {"path": path, "pmcid": spec["pmcid"], "dataset_split": split_for[spec["pmcid"]],
                                "roles": sorted(spec["roles"]), "bytes": len(raw), "sha256": sha})
                if bundle is not None:
                    bundle.writestr("media/" + path, raw, compress_type=zipfile.ZIP_STORED)
                total += len(raw)
            if start % 2400 == 0:
                print(f"Verified and packed {min(start + len(chunk), len(ordered)):,} / {len(ordered):,} media files", flush=True)
    return total


def readme(stats, n_media):
    train = stats["rl_train"]
    return f"""# RL 重训练病例数据

`rl_train_cases.jsonl` 每行是一位患者的原生六阶段病例。训练集包含 {train['patients']:,} 位患者，来自 {train['articles']:,} 篇文章。2026 年 12 月 8 日的 Sol 病例替换同一患者由旧格式转换的版本。其余训练病例来自 Terra 原生提取。病例中保留两批提取各自的临床内容。

| 文件 | 用途 |
| --- | --- |
| `rl_train_cases.jsonl` | 完整训练病例，以 `case_id` 为键。病程在 `profile.Case_Profile`，论文诊断在 `profile.Gold_Answer`。 |
| `case_index.csv` | 按患者查找划分、来源、模型和文件行号。行号从 1 开始。 |
| `tasks/train_patients.jsonl` | 每位训练患者一行，关联同一篇文章在当前训练池中的原始任务。原任务中的难度和预期记录数属于文章级。 |
| `tasks/rl_train_nocheck.jsonl`、`tasks/rl_train.jsonl` | 原样保存的文章级任务池。前者用于现有新训练配置，后者也含历史扰动任务。 |
| `validation/` | 两个验证划分中已有原生提取的患者。各验证集的覆盖数见清单。 |
| `media/`、`sources/media_index.jsonl` | 原图、面板裁图和表格图，及每个文件的 SHA-256。把病例内的相对路径拼到 `media/` 即可读取。 |
| `sources/articles.jsonl` | 按 `pmcid` 查原始文章、图注、表注，以及这次提取实际使用的图像单元。原图及面板元数据见同目录的 Parquet 文件。 |
| `sources/image_index.jsonl` | 六阶段病例读取器 `staged_consult.py` 的 `--image-index` 输入。原图根目录和面板裁图根目录均为本包的 `media/`。 |
| `reward_references_20261206/` | 12 月 6 日按患者核验过的诊断证据、原证据清单、校验结果和当时的奖励库。 |
| `manifest.json` | 患者数、文章数、各批来源、核验结果和文件摘要。 |

按患者训练时，用 `case_id` 连接任务和病例。来自同一论文的多位患者共用 `pmcid`。在训练集原始记录中缺失的 RareArena ID，仅在 12 月 6 日患者索引给出一一对应且能在原文登记表复核时补入。`case_index.csv` 记载了来源。没有单独外部 ID 的患者仍有独立的 `case_id`。

三条 Sol 病例含 `diagnosis_label_review`，可据此区分原有训练标签与论文结论。临床事实的 ID 和检查事件的 ID 均保留在各自的病例内。

现有 GRPO 启动器默认加载旧的扁平病例和对应的训练包校验值。本包保留六阶段数据。12 月 6 日奖励库中，Sol 替换的 2,498 个病例的证据绑定依据当时的病例版本，使用新病历计奖前需重新核对绑定。诊断与奖励资料用于评分，患者输入由训练环境从病历生成。

完整 ZIP 内包含相同的病例、索引和 {n_media:,} 个媒体文件，解压后保留相对目录。
"""


def build():
    by_case, mapping, origins, rosters, full, stats = profiles()
    paths = write_cases(by_case, mapping, rosters, full, stats)
    print("Merged patient profiles", {s: stats[s]["patients"] for s in SPLITS}, flush=True)
    media, split_for, counts = source_material(by_case, origins)
    write_image_index(STAGE)
    require(len(media) == len({p.casefold() for p in media}), "Asset names collide when case is ignored")
    copy_references(by_case)
    print("Verified extraction inputs and source indices. Packing media", len(media), flush=True)
    zip_path = STAGE / (NAME + ".zip.partial")
    with zipfile.ZipFile(zip_path, "w", allowZip64=True) as bundle:
        counts["bytes"] = copy_media(media, split_for, bundle)
        counts["files"] = len(media)
        for split in SPLITS:
            group = [r for r in by_case.values() if r["dataset_split"] == split]
            stats[split]["multi_patient_articles"] = sum(v > 1 for v in Counter(r["pmcid"] for r in group).values())
        model_counts = {s: dict(Counter(r["model"] for r in by_case.values() if r["dataset_split"] == s)) for s in SPLITS}
        article_counts = {s: dict(Counter(origins[p].name for p, split in split_for.items() if split == s)) for s in SPLITS}
        flags = sorted(r["case_id"] for r in by_case.values() if r.get("diagnosis_label_review"))
        (STAGE / "README.md").write_text(readme(stats, len(media)), encoding="utf-8", newline="\n")
        file_list = [STAGE / p for p in ["README.md", "case_index.csv", *paths.values()]]
        for directory in ["tasks", "sources", "reward_references_20261206"]:
            file_list.extend(sorted((STAGE / directory).glob("*")))
        files = {p.relative_to(STAGE).as_posix(): {"bytes": p.stat().st_size, "sha256": digest(p)} for p in file_list}
        source_files = [STANDARD / "case_index.csv", STANDARD / "profiles_per_patient.jsonl", SOL / "rl_train_cases.jsonl",
                        TERRA / "validation.jsonl", SOL / "delivery_summary.json", SOL / "manifest.json", TERRA / "manifest.json"]
        manifest = {"version": NAME, "patient_key": "case_id", "article_key": "pmcid", "cases": paths,
                    "split_counts": {s: dict(stats[s]) for s in SPLITS}, "patients_by_extraction_model": model_counts,
                    "articles_by_extraction_run": article_counts, "diagnosis_label_review_case_ids": flags,
                    "article_pools": {s: dict(Counter(t["task_kind"] for t in rosters[s])) for s in SPLITS},
                    "training_article_overlap_with_validation_or_frozen_test": 0, "media": counts,
                    "sources": {p.relative_to(ROOT).as_posix(): digest(p) for p in source_files}, "files": files}
        write_json(STAGE / "manifest.json", manifest)
        for path in [*file_list, STAGE / "manifest.json"]:
            bundle.write(path, path.relative_to(STAGE).as_posix(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=4)
    with zipfile.ZipFile(zip_path) as bundle:
        expected = {"media/" + p for p in media} | set(files) | {"manifest.json"}
        require(len(bundle.namelist()) == len(expected) and set(bundle.namelist()) == expected, "ZIP inventory mismatch")
        require(bundle.testzip() is None, "ZIP CRC verification failed")
    zip_path.replace(STAGE / (NAME + ".zip"))
    print("Verified portable archive and manifest", flush=True)


def main():
    require(STAGE.resolve().parent == OUT.resolve().parent == DATA.resolve() and not OUT.exists(),
            f"Output already exists or is outside {DATA}")
    STAGE.mkdir(exist_ok=True)
    for subdir in ["validation", "sources", "media", "tasks", "reward_references_20261206"]:
        (STAGE / subdir).mkdir(exist_ok=True)
    lock = STAGE / "build.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        build()
    finally:
        lock.unlink(missing_ok=True)
    require(STAGE.resolve().parent == OUT.resolve().parent == DATA.resolve() and not OUT.exists(), "Unexpected destination")
    STAGE.rename(OUT)
    print(OUT, flush=True)


if __name__ == "__main__":
    main()

"""数据集自动识别与读取：JSON / JSONL / TXT / CSV / 目录。"""
import csv
import json
import os

TEXT_KEYS = ("text", "content", "sentence", "input", "prompt", "question", "body", "data")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tiff")


def _pick_text_field(record):
    if not isinstance(record, dict):
        return None
    for key in TEXT_KEYS:
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return key, val
    inp = record.get("input")
    out = record.get("output")
    if isinstance(inp, str) and isinstance(out, str):
        return "input+output", inp + "\n" + out
    for val in record.values():
        if isinstance(val, str) and val.strip():
            return "str", val
    return None


def _read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        for key in ("data", "samples", "records", "examples", "train"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]
    return data


def _read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _read_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        text_col = None
        for key in TEXT_KEYS:
            if key in fieldnames:
                text_col = key
                break
        if text_col is None:
            text_col = fieldnames[0] if fieldnames else None
        for row in reader:
            if text_col is None:
                continue
            val = row.get(text_col)
            if isinstance(val, str) and val.strip():
                rows.append({text_col: val})
    return rows


def _records_to_samples(records):
    samples, used_key = [], None
    for rec in records:
        picked = _pick_text_field(rec)
        if picked is None:
            continue
        key, val = picked
        used_key = used_key or key
        samples.append(val)
    return samples, used_key


def _load_dir(path):
    text_files, image_files = [], []
    for root, _dirs, files in os.walk(path):
        for name in files:
            full = os.path.join(root, name)
            ext = os.path.splitext(name)[1].lower()
            if ext in (".txt", ".text", ".md", ".json", ".jsonl", ".csv"):
                text_files.append(full)
            elif ext in IMAGE_EXT:
                image_files.append(full)
    if image_files and not text_files:
        raise ValueError(
            "检测到图像数据集（%d 张图片），当前内置引擎仅支持文本语料；"
            "请在装有 transformers 的环境中进行视觉模型微调。" % len(image_files)
        )
    if not text_files:
        raise ValueError("目录中没有可识别的数据文件（支持 .txt/.json/.jsonl/.csv）")
    samples, keys = [], set()
    for f in sorted(text_files)[:200]:
        try:
            ext = os.path.splitext(f)[1].lower()
            if ext == ".json":
                part, key = _records_to_samples(_read_json(f))
            elif ext in (".jsonl", ".ndjson"):
                part, key = _records_to_samples(_read_jsonl(f))
            elif ext in (".csv", ".tsv"):
                part, key = _records_to_samples(_read_csv(f))
            else:
                with open(f, "r", encoding="utf-8", errors="replace") as fh:
                    part = [ln.strip() for ln in fh if ln.strip()]
                key = "line"
            if key:
                keys.add(key)
            samples.extend(part)
        except Exception:
            continue
    if not samples:
        raise ValueError("目录内的数据文件均无法解析出文本样本")
    return {
        "kind": "目录(自动合并)",
        "samples": samples,
        "meta": {
            "field": ",".join(sorted(keys)) or "line",
            "count": len(samples),
            "path": path,
        },
    }


def detect_dataset(path):
    """探测数据集，返回 {kind, samples, meta}。异常统一转为可读错误信息。"""
    path = os.path.expanduser(str(path or "").strip())
    if not path:
        raise ValueError("数据集路径不能为空")
    if not os.path.exists(path):
        raise ValueError("数据集路径不存在: %s" % path)

    if os.path.isdir(path):
        return _load_dir(path)

    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        samples, key = _records_to_samples(_read_json(path))
        kind = "JSON"
    elif ext in (".jsonl", ".ndjson"):
        samples, key = _records_to_samples(_read_jsonl(path))
        kind = "JSONL"
    elif ext in (".csv", ".tsv"):
        samples, key = _records_to_samples(_read_csv(path))
        kind = "CSV"
    elif ext in (".txt", ".text", ".md"):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            samples = [ln.strip() for ln in fh if ln.strip()]
        key = "line"
        kind = "TXT"
    elif ext in (".parquet", ".arrow"):
        raise ValueError(
            "暂不支持 %s 文件格式，请先转换为 JSONL / JSON / CSV / TXT" % ext.upper()
        )
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
        samples = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        key = "line"
        kind = "TXT(自动识别)"

    if not samples:
        raise ValueError("数据集解析后为空：%s" % path)
    return {
        "kind": kind,
        "samples": samples,
        "meta": {"field": key, "count": len(samples), "path": path},
    }

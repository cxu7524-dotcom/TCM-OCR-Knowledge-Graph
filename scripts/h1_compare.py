"""汇总实测。兼容原始逐页 JSONL，所有 CER 都与独立参考文本比较。"""
import argparse
import csv
import difflib
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, median, pstdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/h1_perf"
GT = ROOT.parent / "output/LayoutV2_Stage55_20261214/08b_gt_scoring_and_geometry_audit/reference/GT-A.json"


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def rows(name):
    return [json.loads(x) for x in (OUT/(name+".jsonl")).read_text("utf8").splitlines() if x]


def compact(text):
    return "".join((text or "").split())


def distance(ref, pred, local=False):
    """整页 Levenshtein，或参考片段对正文任意连续子串的最小编辑距离。"""
    row = [0]*(len(pred)+1) if local else list(range(len(pred)+1))
    for i, a in enumerate(ref):
        nxt = [i+1]
        for j, b in enumerate(pred):
            nxt.append(min(row[j]+int(a != b), row[j+1]+1, nxt[-1]+1))
        row = nxt
    return min(row) if local else row[-1]


def main_text(row):
    return compact(detail(row)["main_text"])


def detail(row):
    return row["page"]["layout"]["detail"]


def save(name, data):
    if data:
        with (OUT/name).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def read_monitor(filename):
    if not (OUT/filename).exists():
        return []
    with (OUT/filename).open(encoding="utf-8-sig") as file:
        return [(datetime.fromisoformat(s[:19].replace("/", "-")).timestamp(), float(a), float(b))
                for s, a, b, *_ in csv.reader(file) if a.strip() and b.strip()]


def metrics(row, reference, device, ram):
    t = row["t"]
    layout = row["layout"]
    jobs = row["jobs"]
    d = detail(row)
    text = main_text(row)
    regs = d["raw_regions"]
    bodies = [r for r in regs if r["region_type"] != "top_margin"]
    margins = [r for r in regs if r["region_type"] == "top_margin"]
    assert {str(r["index"]) for r in regs if r["recognition_scheduled"]} == set(jobs)
    assert hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() == d["image_sha256"]
    load = sum(job["load"] for job in jobs.values())
    def elapsed(regions):
        return sum(jobs.get(str(r["index"]), {}).get("inference", 0) for r in regions)
    finish = datetime.fromisoformat(row["page"]["created_at"]).timestamp()+t["after"]
    start = row.get("epoch", finish-t["total"])
    gpu = [v for t0,v,_ in device if start <= t0 < start+t["total"]]
    rss = [v for t0,v,_ in ram if start <= t0 < start+t["total"]]
    target = compact(reference.get(d["image_sha256"]))
    return dict(run=row["run"], i=row["i"], file=Path(row["path"]).name, sha=d["image_sha256"],
                pid=row["pid"], cold=int(load>0), total=t["total"], upload=t["upload"],
                read=t["read"], before=t["before"], ocr=t["ocr"], after=t["after"],
                decode=t["decode"], resize=layout.get("resize", 0),
                preprocess=t["decode"]+layout.get("resize", 0)+t["prepare"],
                layout=t["layout_total"], detect=layout["detect"], split=t.get("split", 0),
                deskew=t.get("deskew", 0), stage8=layout["stage8"], columns=t.get("columns", 0),
                calibrate=t["calibrate"], body_gate=t.get("body", 0), margin_gate=t.get("margin", 0),
                prepare=t["prepare"], pad=t["pad"], detector_init=t["detector_load"], load=load,
                body=elapsed(bodies), margin=elapsed(margins), worker=t["worker"],
                assemble=t["assemble"], store=t["save"], calls=len(jobs), margins=len(margins),
                scheduled=sum(int(r["recognition_scheduled"]) for r in margins),
                accepted=sum(int(r["accepted_for_associated_text"]) for r in margins),
                review=sum(int(r["review_required"]) for r in margins),
                accepted_halves=len(row["page"]["blocks"]), barriers=len(d["body_barriers"]),
                columns_count=sum(len(r["column_boxes_deskew"]) for r in bodies),
                tokens=sum(r["tokens"] for r in regs), chars=len(text),
                gt_chars=len(target), errors=distance(target,text) if target else None,
                gpu_peak=max(z["gpu"] for z in jobs.values()),
                reserved=max(z["reserved"] for z in jobs.values()),
                gpu_util=mean(gpu) if gpu else None, rss_peak=max(rss,default=None),
                cpu_seconds=t["cpu"], cpu_core_pct=100*t["cpu"]/t["total"])


def summarize(records):
    times = sorted(r["total"] for r in records)
    out = {k: mean(r[k] for r in records if r[k] is not None) for k in records[0]
           if k not in ("run","i","file","sha","pid","errors") and any(r[k] is not None for r in records)}
    n = sum(r["gt_chars"] for r in records)
    e = sum(r["errors"] or 0 for r in records)
    out.update(n=len(records), median=median(times), std=pstdev(times), p95=times[math.ceil(.95*len(times))-1],
               fastest=times[0], slowest=times[-1], gt_total=n, edit_total=e if n else None,
               cer=e/n if n else None)
    for k in ["margins","scheduled","accepted","review","calls","accepted_halves","barriers"]:
        out[k+"_sum"] = sum(r[k] for r in records)
    for k in ["gpu_peak","reserved","rss_peak"]:
        out[k] = max((r[k] for r in records if r[k] is not None), default=None)
    return out


def run(args):
    ref = {x["sha"]:x["text"] for x in read(GT)["pages"] if x["complete"]}
    visual = read(OUT/"visual_checks.json")
    gpu, ram = read_monitor("device.csv"), read_monitor("ram.csv")
    all_pages, jobs, passages, by_run, totals = [], [], [], {}, {}
    for name in args.runs:
        recs = rows(name)
        by_run[name] = recs
        records = []
        for rec in recs:
            i = rec["i"]
            stats = metrics(rec, ref, gpu, ram)
            records.append(stats)
            for r in detail(rec)["raw_regions"]:
                m = rec["jobs"].get(str(r["index"]), {})
                jobs.append(dict(run=name, i=i, side=r["side"], kind=r["region_type"],
                                 scheduled=r["recognition_scheduled"], state=r["evidence_state"],
                                 reason=r["decision_reason"], pixels=r.get("crop_size"), canvas=r.get("shape"),
                                 grid=m.get("grid"), tokens=r["tokens"], stop=r["stop"],
                                 input_sha=r.get("file_sha"), seconds=m.get("inference",0),
                                 text=r["parsed_text"], accepted=r["accepted_for_associated_text"] or r["accepted_for_main_text"]))
            for item in visual:
                if item["index"] != i:
                    continue
                body = "".join(compact(r["parsed_text"]) for r in detail(rec)["raw_regions"]
                               if r["side"] == item["side"] and r["accepted_for_main_text"])
                passages.append(dict(run=name, **item, edits=distance(compact(item["text"]),body,True)))
        all_pages += records
        for label, subset in [("all",records), ("primary",[r for r in records if r["i"]<13]),
                              ("hot",[r for r in records if r["i"]<13 and not r["cold"]]),
                              ("hd",[r for r in records if r["i"]<10]),
                              ("hd_hot",[r for r in records if r["i"]<10 and not r["cold"]]),
                              ("matched",[r for r in records if r["i"] in (0,1,11,12)]),
                              ("gt",[r for r in records if r["gt_chars"]])]:
            if subset:
                totals[name+"_"+label] = summarize(subset)
    diffs = []
    before = {r["i"]:r for r in by_run[args.runs[0]]}
    for name, series in list(by_run.items())[1:]:
        for row in series:
            if row["i"] not in before:
                continue
            base = before[row["i"]]
            assert detail(row)["image_sha256"] == detail(base)["image_sha256"]
            a,b = main_text(base),main_text(row)
            edits = [a[i:j]+"→"+b[k:l] for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes()
                     if op!="equal"]
            diffs.append(dict(run=name,i=row["i"],a_chars=len(a),b_chars=len(b),distance=distance(a,b),
                              changes=" / ".join(edits), before=a,after=b))
    save("pages.csv", all_pages)
    save("regions.csv", jobs)
    save("passages.csv", passages)
    save("diff.csv", diffs)
    (OUT/"stats.json").write_text(json.dumps(totals,ensure_ascii=False,indent=2),"utf8")
    for k,v in totals.items():
        if k.endswith(("_all","_hd_hot","_matched")):
            print(k, v["n"], *(round(v[key],3) for key in ("total","layout","body","margin","calls")),v["cer"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("runs",nargs="+",help="依次填写基线与对照文件的文件名，不含 .jsonl")
    run(cli.parse_args())

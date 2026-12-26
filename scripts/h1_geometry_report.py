"""由独立测量文件生成工作图尺寸消融、角点校验和可开关的原图叠图。"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
from urllib.parse import quote, unquote

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "output/h1_perf"


def read(name):
    return [json.loads(line) for line in (OUT / (name + ".jsonl")).read_text("utf8").splitlines()]


def quad(box):
    x, y, r, b = box
    return np.array([[x, y], [r, y], [r, b], [x, b]], dtype=float)


def project(points, transform):
    return (np.c_[points, np.ones(len(points))] @ np.asarray(transform).T)[:, :2]


def inverse(region):
    # JPEG 裁切框与原图四角一一对应，独立恢复校斜半叶到原图的仿射变换。
    rect = quad(region["actual_crop_bbox"])
    source = np.array(region["original_quad"])
    matrix = np.eye(3)
    matrix[:2] = np.linalg.lstsq(np.c_[rect, np.ones(4)], source, rcond=None)[0].T
    np.testing.assert_allclose(project(rect, matrix), source, atol=1e-6)
    if "inverse_transform" in region:
        np.testing.assert_allclose(matrix, region["inverse_transform"], atol=1e-6)
    return matrix


def frame_clearance(old, new, inv, forward):
    if not old["frame"]:
        return None
    # 原始未校斜版框为轴平行矩形。其校斜外包框宽高为 |R| 乘以原宽高。
    # 把 A 中版框还原，再独立投影到工作图方案的实际高清裁片。
    l, t, r, b = old["frame"]
    center = project(np.array([[(l+r)/2, (t+b)/2]]), inv)[0]
    radius = np.linalg.solve(np.abs(old["forward_transform"])[:2, :2], [r-l, b-t]) / 2
    corners = quad([*(center-radius), *(center+radius)])
    np.testing.assert_allclose(corners, np.round(corners), atol=1e-5, rtol=0)
    xy = project(corners, forward)
    x, y, right, bottom = new["actual_crop_bbox"]
    return round(float(min(*(xy.min(0)-[x, y]), *([right, bottom]-xy.max(0)))), 4) + 0.


def display(region, inv):
    columns = [project(quad(box), inv) for box in region["column_boxes_deskew"]]
    centers = [q[:, 0].mean() for q in columns]
    return dict(crop=region["original_quad"], columns=[q.tolist() for q in columns],
                rtl=bool(np.all(np.diff(centers) < 0)) if len(centers)>1 else None)


def compare(base, sample):
    raw = base["page"]["layout"]["detail"]
    assert sample["sha"] == raw["image_sha256"]
    old = [r for r in raw["raw_regions"] if r["region_type"] != "top_margin"]
    new = [r for r in sample["regions"] if not r["region_id"].endswith("_top_margin")]
    assert [r["region_id"] for r in old] == [r["region_id"] for r in new]
    items = []
    for a, b, angle in zip(old, new, sample["angle"], strict=True):
        old_inv, inv = inverse(a), inverse(b)
        original = display(a, old_inv)
        current = display(b, inv)
        qa, qb = map(lambda r: np.array(r["original_quad"]), (a, b))
        max_px = float(np.linalg.norm(qa-qb, axis=1).max())
        angle0 = math.degrees(math.atan2(*a["forward_transform"][0][:2][::-1]))
        ca, cb = original["columns"], current["columns"]
        dx = None
        if ca and len(ca) == len(cb):
            dx = round(float(np.abs(np.array(ca)[:, :, 0] - np.array(cb)[:, :, 0]).max()), 3)
        items.append(dict(
            region=b["region_id"], before_columns=len(ca), after_columns=len(cb),
            before_rtl=original["rtl"], after_rtl=current["rtl"],
            jpeg_equal=a.get("file_sha") == b["file_sha"] and b["file_sha"] is not None,
            before_angle=angle0, after_angle=angle, max_corner_px=round(max_px, 3),
            max_column_dx=dx, frame_clearance=frame_clearance(a, b, old_inv, np.linalg.inv(inv)),
            before=original, after=current,
        ))
    return dict(i=base["i"], edge=sample["limit"], size=sample["size"], seconds=sample["time"],
                layout=sample["layout"]["total"], stage8=sample["layout"]["stage8"],
                path=quote(os.path.relpath(sample["path"], OUT).replace(os.sep, "/")), leaves=items)


def table(rows, chosen):
    output = [
        "# 高清版面与模型输入核验", "",
        "按上传次数统计。工作图实验串行执行，OpenCV 限为单线程，进程优先级低于正常值。"
        "全流程还需推理和保存。下面只报模型调用前的 CPU 诊断时间，预加载 DEIM 后从读图计至 JPEG 生成。", "",
        "## 近期高清上传的长边对照", "",
        "| 长边 | 页数 | CPU 路径均值 / s | 版面 / s | Stage 8 / s | "
        "正文输入同 A | 输入同所选长边 | 列数同 A | 版框完整覆盖 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    hd = [r for r in rows if max(r["size"]) > 4000]
    for edge in sorted({r["edge"] for r in hd}):
        group = [r for r in hd if r["edge"] == edge]
        leaves = [leaf for page in group for leaf in page["leaves"]]
        n = len(leaves)
        clear = [v["frame_clearance"] for v in leaves if v["frame_clearance"] is not None]
        output.append(
            f"| {edge} | {len(group)} | {mean(r['seconds'] for r in group):.3f} | "
            f"{mean(r['layout'] for r in group):.3f} | {mean(r['stage8'] for r in group):.3f} | "
            f"{sum(v['jpeg_equal'] for v in leaves)}/{n} | {sum(v['same_selected'] for v in leaves)}/{n} | "
            f"{sum(v['before_columns']==v['after_columns'] for v in leaves)}/{n} | "
            f"{sum(v>=0 for v in clear)}/{len(clear)} |"
        )
    selected = [leaf for page in hd if page["edge"] == chosen for leaf in page["leaves"]]
    comparable = [v for v in selected if v["max_column_dx"] is not None]
    ordered = [v for v in selected if v["after_rtl"] is not None]
    output.extend([
        "", f"## 长边 {chosen} 与 A 组逐半叶对比", "",
        f"高清 {len(selected)} 个半叶中，{sum(v['max_corner_px']>.5 for v in selected)} 个的裁片角点移动超过半像素。"
        f"最大角差 {max((abs(v['after_angle']-v['before_angle']) for v in selected),default=0):.3f}°，"
        f"最大角点位移 {max((v['max_corner_px'] for v in selected),default=0):.3f} px。"
        f"{sum(v['before_columns']!=v['after_columns'] for v in selected)} 个半叶的候选列数变化，"
        f"{len(comparable)} 个可逐列比较，其中 {sum(v['max_column_dx']>.5 for v in comparable)} 个半叶的列横差超过半像素。"
        f"可检查列次序的半叶中 {sum(v['after_rtl'] for v in ordered)}/{len(ordered)} 为从右到左。", "",
        "正文输入按 JPEG 的 SHA-256 逐字节核对，包括整叶兜底。角差取优化后减优化前，角点距取原图对应四角间的最大距离。"
        "版框余量用基线中未旋转版框的四角到新高清裁片边缘的最小距离，负值表示有版框被截断。"
        "同列数时比较相同位置候选列角点的最大横向差。顺序只核对左右半叶和候选列中心的几何次序，不能证明识别文字或分栏准确。", "",
        "[打开可切换的原图叠图](geometry_review.html)可逐页核查。"
        "页面从项目目录读取高清原图，另存到其他设备时可直接使用 [静态并排图](geometry_previews/)。"
        "左图橙线为 A，右图蓝线为所选长边，粗线为实际半叶裁片，细线为列级候选。", "",
        "| 样本 | 区域 | 列数 A→新 | 列右→左 A / 新 | JPEG 同 A | 角差 ° | 角点距 px | 版框余量 px | 列横差 px |",
        "|---|---|---:|:---:|:---:|---:|---:|---:|---:|",
    ])
    yn = {True: "是", False: "否", None: "—"}
    for p in rows:
        if p["edge"] != chosen:
            continue
        for v in p["leaves"]:
            output.append(
                f"| {p['i']} | {v['region']} | {v['before_columns']}→{v['after_columns']} | "
                f"{yn[v['before_rtl']]} / {yn[v['after_rtl']]} | {yn[v['jpeg_equal']]} | "
                f"{v['after_angle']-v['before_angle']:+.3f} | {v['max_corner_px']} | "
                f"{v['frame_clearance']} | {v['max_column_dx']} |".replace("None", "—")
            )
    return "\n".join(output) + "\n"


def plot(pages, edge):
    # 可离线查看的固定缩略对照。原始文件只读，显示精细坐标用下方 HTML。
    folder = OUT / "geometry_previews"
    folder.mkdir(exist_ok=True)
    for p in pages:
        if p["edge"] != edge:
            continue
        path = OUT / unquote(p["path"])
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        w, h = p["size"]
        scale = min(1., 1160/w)
        view = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        output = []
        for name, color in (("before", (10, 76, 230)), ("after", (195, 124, 0))):
            tile = view.copy()
            for leaf in p["leaves"]:
                marks = leaf[name]
                for q in marks["columns"]:
                    cv2.polylines(tile, [np.rint(np.asarray(q)*scale).astype(np.int32)], True,
                                  color, 1, cv2.LINE_AA)
                cv2.polylines(tile, [np.rint(np.asarray(marks["crop"])*scale).astype(np.int32)],
                              True, color, 3, cv2.LINE_AA)
            output.append(tile)
        jpg = cv2.imencode(".jpg", np.hstack(output), [cv2.IMWRITE_JPEG_QUALITY, 94])[1]
        (folder / f"{p['i']:02}.jpg").write_bytes(jpg.tobytes())

    review = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>H1-v2 高清裁片核验</title>
<style>
body{margin:0;font:16px/1.5 system-ui;background:#eeeae1;color:#1c2930}
header{position:sticky;z-index:1;top:0;background:#fff;padding:12px 3vw;border-bottom:1px solid #ddd}
nav{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center}
select,button{padding:4px;font:inherit}
.a{color:#ac380d}.b{color:#006591}#meta{font-size:14px;margin-top:6px}
svg{width:min(100%,1220px);display:block;margin:auto}svg.full{width:var(--w)}
svg polygon{fill:none;vector-effect:non-scaling-stroke;stroke-width:1.2}
.new polygon{stroke:#007fb7}.old polygon{stroke:#f44e11;stroke-dasharray:6 4}
svg polygon.body{stroke-width:3}
</style>
<header><nav><strong>高清裁片核验</strong>
<select id="index" aria-label="样本编号"></select><select id="edge" aria-label="工作图长边"></select>
<label class="a"><input id="a" type="checkbox" checked>A 组虚线</label>
<label class="b"><input id="b" type="checkbox" checked>工作图实线</label>
<label><input id="cols" type="checkbox" checked>候选列</label>
<label><input id="full" type="checkbox">原图大小</label><a id="preview">查看静态并排图</a>
</nav><div id="meta"></div></header>
<svg id="viewer" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="候选列和正文高清裁切框">
<image id="src"/><g class="new" id="after"></g><g class="old" id="before"></g></svg>
<script>
const data=__DATA__, el=id=>document.getElementById(id);
for(const i of new Set(data.map(p=>p.i)))el('index').add(new Option('样本 '+i,i));
function draw(){
  const matches=data.filter(p=>p.i===+el('index').value);
  const p=matches.find(p=>p.edge===+el('edge').value)||matches[0];
  el('edge').replaceChildren(...matches.map(r=>new Option('长边 '+r.edge,r.edge,false,r===p)));
  const [w,h]=p.size,svg=el('viewer'),image=el('src');
  svg.setAttribute('viewBox',[0,0,w,h].join(' '));svg.style.setProperty('--w',w+'px');
  svg.classList.toggle('full',el('full').checked);
  image.setAttribute('width',w);image.setAttribute('height',h);image.setAttribute('href',p.path);
  for(const [id,check] of [['before','a'],['after','b']]){
    const layer=el(id);layer.replaceChildren();if(!el(check).checked)continue;
    for(const leaf of p.leaves){
      const g=leaf[id];
      for(const q of [g.crop,...(el('cols').checked?g.columns:[])]){
        const poly=document.createElementNS(svg.namespaceURI,'polygon');
        poly.setAttribute('points',q.map(xy=>xy.join(',')).join(' '));
        if(q===g.crop)poly.classList.add('body');layer.append(poly);
      }
    }
  }
  el('preview').href='geometry_previews/'+String(p.i).padStart(2,'0')+'.jpg';
  el('preview').textContent='静态并排图（A 与 __EDGE__）';
  const side=s=>s.startsWith('right')?'右叶':s.startsWith('left')?'左叶':'单叶';
  el('meta').textContent=decodeURIComponent(p.path.split('/').pop())+'　'+w+'×'+h+'　'+
    p.leaves.map(v=>side(v.region)+' '+v.before_columns+'→'+v.after_columns+' 列，裁片'+
      (v.jpeg_equal?'相同':'不同')+'，角差 '+(v.after_angle-v.before_angle).toFixed(3)+'°').join('　');
}
document.querySelector('nav').addEventListener('change',draw);draw();el('edge').value='__EDGE__';draw();
</script></html>"""
    (OUT / "geometry_review.html").write_text(
        review.replace("__EDGE__", str(edge)).replace("__DATA__", json.dumps(pages)), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="baseline")
    parser.add_argument("--work", default="work_sizes")
    parser.add_argument("--edge", type=int, default=2048)
    args = parser.parse_args()
    baseline = {r["i"]: r for r in read(args.base)}
    work = sorted(read(args.work), key=lambda r: (r["i"], r["limit"]))
    selected = {r["i"]: r for r in work if r["limit"] == args.edge}
    if not selected or any(r["i"] not in baseline or r["i"] not in selected for r in work):
        raise ValueError("需要每个样本的基线和所选工作图尺寸的实测记录")
    rows = []
    for row in work:
        i = row["i"]
        result = compare(baseline[i], row)
        for leaf, sample, other in zip(result["leaves"], row["regions"], selected[i]["regions"]):
            leaf["same_selected"] = sample["file_sha"] == other["file_sha"] and sample["file_sha"] is not None
        rows.append(result)
    (OUT / "geometry_compare.json").write_text(json.dumps(rows, ensure_ascii=False), "utf8")
    (OUT / "geometry_compare.md").write_text(table(rows, args.edge), "utf8")
    plot(rows, args.edge)
    print(len(rows), "page-size combinations")

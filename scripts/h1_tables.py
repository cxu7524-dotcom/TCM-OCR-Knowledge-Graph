"""从逐页计时和逐区记录生成可复核的 Markdown 明细。"""
import csv
from h1_compare import OUT, ROOT, compact, distance, read, rows, main_text, detail


def load(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def report():
    stats = read(OUT/"stats.json")
    text = []
    put = text.append

    def table(headers, contents):
        put("")
        put("| " + " | ".join(headers.split()) + " |")
        put("|" + "---|"*len(headers.split()))
        for row in contents:
            assert len(row) == len(headers.split()), row
            put("| " + " | ".join("—" if v is None else f"{v:.3f}" if isinstance(v,float) else str(v)
                                  for v in row) + " |")
        put("")

    put("# H1-v2 实测明细")
    put("时间均为秒。A 为原版，E 为最终配置。编号 0 至 9 为最近 10 次高清上传，7、8 两次请求的输入 SHA-256 相同。"
        "10 为《思濟堂方書》第 32 页的普通分辨率上传，11 和 12 为有 GT-A 校勘文本的《思濟堂方書》第 42 页和《温疫方論》第 12 页。"
        "13 为第 42 页单独截取的左半叶，不计入主样本。")
    base = rows("baseline")
    updated = rows("final")
    pairs = [(a,b) for a,b in zip(base,updated) if a["i"]==b["i"]]
    assert len(pairs) == 13
    keys = ["total","median","p95","fastest","slowest","std","preprocess","layout","body","margin_gate",
            "margin","calls","gpu_peak","rss_peak","cpu_core_pct","gpu_util"]
    put("## 冷热启动及分组统计")
    put("P95 采用最近秩，标准差用总体标准差。热启动按该页没有模型加载计时划分。CPU 为主进程 CPU 时间除以墙钟时间，"
        "单核满载为 100%。GPU 利用率取整卡采样均值，包含其他桌面负载。显存为 PyTorch peak allocated，"
        "内存为进程树工作集采样峰值，单位均为 MiB。")
    labels = {"primary":"全部13次","hot":"热12次","hd":"高清10次","hd_hot":"高清热9次"}
    groups = [(label+title,stats[run+"_"+k]) for k,title in labels.items()
              for label,run in [("A","baseline"),("E","final")]]
    table("样本 均值 中位 P95 最快 最慢 标准差 预处理 版面 正文推理 天头检测 天头推理 调用/次 显存峰 内存峰 CPU% GPU%",
          [[label]+[v.get(k) for k in keys] for label,v in groups])
    put("## 各阶段均值")
    put("预处理为解码、缩图和分区准备之和。版面包含内部读图或像素哈希、Stage 8、版框、纠偏和列恢复等。"
        "分区准备包含高清裁切、墨迹判定与 JPEG 生成。子项有嵌套或并行，不能相加。"
        "正文推理包括整叶兜底，推理计时包括处理器、传输、生成和解码。")
    stages = {"upload":"测试文件读入","before":"上传流就绪至开始OCR","ocr":"OCR总计","read":"read_bytes累计",
              "decode":"原图解码","resize":"生成工作图","preprocess":"预处理合计","detector_init":"DEIM加载",
              "layout":"版面总墙钟","detect":"DEIM整页检测","split":"高清版框与左右切分","stage8":"Stage8小字分析",
              "deskew":"半叶纠偏","columns":"物理列恢复","prepare":"裁片与分区准备","calibrate":"正文对比度校准",
              "body_gate":"正文证据检测","margin_gate":"天头证据检测","pad":"补方和JPEG编码",
              "load":"TongGu加载（摊销）","worker":"识别进程往返合计","body":"正文推理","margin":"天头推理",
              "assemble":"结果重组","store":"入库及生成回执","after":"OCR结束至上传返回","total":"端到端"}
    stage_rows = []
    for k,title in stages.items():
        line = [title]
        for subgroup in ["primary","hd_hot"]:
            a,b = [stats[g+"_"+subgroup][k] for g in ("baseline","final")]
            line.extend([f"{a:.5f}",f"{b:.5f}",f"{a-b:+.5f}"])
        stage_rows.append(line)
    table("阶段 全A 全E 全部节省 高清热A 高清热E 高清热节省",stage_rows)
    put("## 逐页端到端及正文变化")
    put("编辑距离仅去除空白，比较两版的采信正文，不代表准确率。单页时间差包含当时机器负载。")
    table("编号 文件 A E 降幅 A调用 E调用 A字数 E字数 版本间编辑距离",[
        [a["i"],a["path"].replace("\\","/").split("/")[-1],a["t"]["total"],b["t"]["total"],
         f'{(1-b["t"]["total"]/a["t"]["total"])*100:.1f}%',len(a["jobs"]),len(b["jobs"]),
         len(main_text(a)),len(main_text(b)),distance(main_text(a),main_text(b))] for a,b in pairs])
    put("## 逐侧天头")
    put("前 10 次共 19 个天头。9 号右侧无可靠版框，走整叶兜底，未虚构独立天头。"
        "A 的待定文字只在原始结果中保留。表格中斜线表示模型换行。")
    def margins(page):
        return {r["side"]:r for r in detail(page)["raw_regions"] if r["region_type"]=="top_margin"}
    margin_rows = []
    for a,b in pairs:
        assert margins(a).keys()==margins(b).keys()
        for side,x in margins(a).items():
            y = margins(b)[side]
            def show(r):
                return (r["parsed_text"] or "—").strip().replace("\n","/").replace("|","｜")
            margin_rows.append([a["i"],side,x["decision_reason"],show(x),y["decision_reason"],
                                int(y["recognition_scheduled"]),show(y),int(y["accepted_for_associated_text"])])
    table("编号 侧 A判据 A原始串 E判据 E调用 E原始串 E采信",margin_rows)
    put("## 正文参考文本和片段")
    measured = load("pages.csv")
    real = [r for r in measured if r["run"] in ("baseline","final") and r["errors"]]
    table("组 编号 参考字数 输出字数 编辑距离 CER",
          [[r["run"],r["i"],r["gt_chars"],r["chars"],r["errors"],
            f'{int(r["errors"])*100/int(r["gt_chars"]):.3f}%'] for r in real])
    official = ROOT/"data/annotation/official/ocr_transcription.jsonl"
    import json
    ref = next(compact(x["text"]) for x in map(json.loads, official.read_text("utf-8-sig").splitlines())
               if x["page_id"]=="思濟堂方書-p0032")
    a,b = pairs[10]
    put(f"10 号公开转录从左半叶“{ref[:6]}”起，原图右半叶从“{main_text(a)[:6]}”起。"
        f"按原标注顺序不作调整，A 与 E 的原始 CER 分别为 {distance(ref,main_text(a))}/{len(ref)}"
        f"（{distance(ref,main_text(a))/len(ref):.2%}）和 {distance(ref,main_text(b))}/{len(ref)}"
        f"（{distance(ref,main_text(b))/len(ref):.2%}）。该标注存在阅读顺序冲突，单列展示，不并入 GT-A。")
    passages = load("passages.csv")
    local = [[p for p in passages if p["run"]==run] for run in ("baseline","final")]
    put("高清片段取自本次直接目读，非独立人工金标。计算该半叶内最相似连续子串的编辑距离，不能用来估计全页 CER。")
    table("编号 侧 列 目读片段 含双行 A差异 E差异",
          [[a["index"],a["side"],a["column"],f'[{a["text"]}]({a["crop"]})',a["double"],a["edits"],b["edits"]]
           for a,b in zip(*local,strict=True)])
    put("## 对照实验")
    runs = [("A","baseline"),("B","B"),("C","C"),("D","D"),("E","final")]
    common = [(label,stats[name+"_matched"]) for label,name in runs if name+"_matched" in stats]
    put("同页子集为 0、1、11、12 号，首张冷启动。B 只改双分辨率路径，C 只改天头门控，"
        "D 合并 B 和 C，E 再开启版框并发和分段重复检查。")
    table("组 张数 均值 中位 P95 最快 最慢 标准差 预处理 版面 正文推理 天头检测 天头推理 调用/次 显存峰 内存峰 CPU% GPU%",
          [[label,v["n"]]+[v.get(k) for k in keys] for label,v in common])
    table("组 天头数 已调用 已跳过 无明确字误送 有字采信 天头待核 正文半叶 正文断点 GT错误 GT字数",[
        [label,v["margins_sum"],v["scheduled_sum"],v["margins_sum"]-v["scheduled_sum"],
         v["scheduled_sum"]-4,v["accepted_sum"],v["review_sum"],v["accepted_halves_sum"],
         v["barriers_sum"],v["edit_total"],v["gt_total"]] for label,v in common if v["n"]==4])
    put("## 补充实验")
    put("按运行名区分，长边对照每组对 0、1 号各执行一次。重复测试使用新的上传请求，单叶单独列出。")
    table("组 编号 冷启动 总耗时 版面 正文推理 调用 采信正文长度",[
        [v["run"],v["i"],v["cold"],float(v["total"]),float(v["layout"]),float(v["body"]),v["calls"],v["chars"]]
        for v in measured if v["run"] in ("A_repeat","E1600","E1920") or
        (v["run"]=="final" and v["i"] in ("0","1","13"))])
    (OUT/"实测明细.md").write_text("\n".join(text)+"\n","utf8")


if __name__=="__main__":
    report()

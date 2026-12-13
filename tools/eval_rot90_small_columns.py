# -*- coding: utf-8 -*-
"""Independent paired RapidOCR rotation experiment; all boxes use page coordinates."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import csv
import json
import re
import statistics
import time
import cv2
import numpy as np
from app.schemas import Block
from ocr.frame import detect_body_frames
from ocr.layout import analyze_layout
from ocr.recognize import get_adapter, resolve_rec_model
from ocr.vertical import imread_unicode

DATA = ROOT / '古籍评测集/双轨小字页'
OUT = ROOT / 'data/reports'
CJK = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f]')
SAMPLES = [
 ('右半叶', 'data/uploads/P20261209194447-f31d43.png', [1470,300,2770,2235], '辰砂 鏡面 白紗囊 桑柴 飛取 研細 紅花子 真蟾酥 蟬蛻 穿山甲 紫草 麻黃 調元湯'.split()),
 ('左半叶', 'data/uploads/P20261209194447-f31d43.png', [65,276,1348,2221], '生姜 一盞 去渣 温服不拘時 四物湯 四君子湯 葛根解毒湯'.split()),
] + [(f'{book}/{page}', f'古籍评测集/双轨小字页/{book}/{page}.png', None, []) for book, page in [('思濟堂方書','page_33'),('思濟堂方書','page_35'),('思濟堂方書','page_39'),('思濟堂方書','page_49'),('温疫方論','page_12')]]

def mapping_check():
    rng = np.random.default_rng(20261210)
    for h, w in [(7, 13), (37, 23), (2, 3)]:
        a = np.arange(h*w).reshape(h,w)
        rot = np.ascontiguousarray(np.rot90(a, 1))
        for _ in range(100):
            yr, xr = int(rng.integers(w)), int(rng.integers(h))
            assert rot[yr,xr] == a[xr,w-1-yr]

def bbox(points, origin, rotated, w):
    p = np.asarray(points, dtype=float).reshape(-1,2)
    if rotated:
        p = np.column_stack((w - 1 - p[:,1], p[:,0]))
    x0,y0 = origin
    return [round(float(p[:,0].min()+x0),2), round(float(p[:,1].min()+y0),2), round(float(p[:,0].max()+x0),2), round(float(p[:,1].max()+y0),2)]

def mask_rect(mask, b, region):
    x0,y0,x1,y1 = region
    a,c,d,e = b
    a=max(0,int(np.floor(a-x0))); c=max(0,int(np.floor(c-y0)))
    d=min(x1-x0,int(np.ceil(d-x0))); e=min(y1-y0,int(np.ceil(e-y0)))
    if d>a and e>c: mask[c:e,a:d] = 1

def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))

def annotations_for_region(annotations, region):
    result=[]
    for ann in annotations:
        for role in ('main','right','left'):
            box=ann.get(role+'_bbox')
            if box and intersection(box,region)>0:
                result.append({'region':ann.get('region'), 'role':role, 'bbox':box, 'text':ann.get(role+'_text',''), 'within_crop_fraction':round(intersection(box,region)/max(1,(box[2]-box[0])*(box[3]-box[1])),4)})
    return result

def evaluate(raw, crop, region, rotated, targets, annotations, label):
    x0,y0,x1,y1=region
    blocks=[]
    for i,(points,txt,conf) in enumerate(raw,1):
        b=bbox(points,(x0,y0),rotated,x1-x0)
        blocks.append(Block(page_id=label,bbox=b,line_id=f'R{i:03d}',text=txt,conf=float(conf)))
    # Estimate normal vertical-box width independently for each result, excluding horizontal/wide outliers.
    widths=[b.bbox[2]-b.bbox[0] for b in blocks if b.bbox[3]-b.bbox[1]>=1.5*(b.bbox[2]-b.bbox[0]) and 2<=b.bbox[2]-b.bbox[0]<150]
    pitch=statistics.median(widths) if widths else None
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    ink=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,31,15)
    h,w=gray.shape
    hor=cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(max(40,w//6),1)))
    ver=cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(40,h//6))))
    ink[(hor>0)|(ver>0)]=0
    covered=np.zeros((h,w),np.uint8)
    for b in blocks: mask_rect(covered,b.bbox,region)
    ink_count=int(np.count_nonzero(ink))
    ann_results=[]
    for ann in annotations:
        ab=ann['bbox']; ax0,ay0,ax1,ay1=map(int,ab)
        am=np.zeros((max(0,ay1-ay0),max(0,ax1-ax0)),np.uint8)
        for b in blocks: mask_rect(am,b.bbox,[ax0,ay0,ax1,ay1])
        ann_results.append({**ann,'coverage':round(float(np.count_nonzero(am)/am.size),4) if am.size else None})
    wide=[{'bbox':b.bbox,'width':round(b.bbox[2]-b.bbox[0],2),'text':b.text,'conf':b.conf} for b in blocks if b.bbox[2]-b.bbox[0]>=150]
    noncjk=[{'bbox':b.bbox,'text':b.text,'conf':b.conf} for b in blocks if b.text.strip() and len(CJK.findall(b.text))/len(re.sub(r'\s','',b.text)) < .25]
    # analyze_layout mutates blocks, so preserve the raw detection data above first.
    ordered,layout=analyze_layout(blocks,page_id=label,is_demo=False)
    text=''.join(b.text for b in ordered)
    hits={k:{'target':v,'hit':bool(v and v in text)} for k,v in targets.items()}
    columns=[]
    for col in layout.cols[:6]:
        members=[b for b in ordered if b.col_id==col['col_id']]
        columns.append({'col_id':col['col_id'],'x_range':col['x_range'],'first_text':''.join(b.text for b in members)[:100]})
    focus=[{'bbox':b.bbox,'text':b.text,'conf':b.conf,'col_id':b.col_id,'reading_order':b.reading_order} for b in ordered if label=='左半叶' and intersection(b.bbox,[1193,276,1311,2221])>0]
    return {'detection':{'box_count':len(raw),'width_ge_200':sum(b.bbox[2]-b.bbox[0]>=200 for b in blocks), 'pitch_estimate':pitch,'pitch_method':'合并前竖长框(h>=1.5w, 2<=w<150)宽度中位数；非物理列距','width_ge_1_65_pitch':sum(b.bbox[2]-b.bbox[0]>=1.65*pitch for b in blocks) if pitch else None,'wide_ge_150':wide,'ink_coverage':round(float(np.count_nonzero((ink>0)&(covered>0))/ink_count),4) if ink_count else None,'ink_pixels':ink_count,'annotation_mean_coverage':round(statistics.mean(a['coverage'] for a in ann_results),4) if ann_results else None,'annotations':ann_results},'recognition':{'cjk_count':sum(len(CJK.findall(b.text)) for b in blocks),'mean_confidence':round(statistics.mean(b.conf for b in blocks),4) if blocks else None,'low_conf_count':sum(b.conf<.5 for b in blocks),'non_cjk_garbled_count':len(noncjk),'non_cjk_garbled':noncjk,'keywords':hits},'layout':{'direction':layout.direction,'columns':len(layout.cols),'first_six_columns':columns,'ordered_blocks':[{'bbox':b.bbox,'text':b.text,'conf':b.conf,'col_id':b.col_id,'reading_order':b.reading_order} for b in ordered],'left_edge_focus':focus}}

def main():
    mapping_check()
    with (DATA/'清单.csv').open(encoding='utf-8-sig',newline='') as f: manifest=list(csv.DictReader(f))
    annotations=json.loads((DATA/'双轨坐标.json').read_text(encoding='utf-8-sig'))
    adapter,notes=get_adapter('rapidocr')
    if adapter.name!='rapidocr' or not adapter.available(): raise RuntimeError('RapidOCR unavailable: '+str(notes))
    report={'method':{'mapping':'(x, y) = (W-1-y_rot, x_rot); 随机点自检通过','coordinates':'原图坐标，bbox 近似半开区间','detection_boxes':'adapter.infer 输出的带文本框；不包含未识别出的纯检测框','ink':'自适应阈值后去除水平、垂直长线，框并集内墨迹比例；只是近似正文','annotations':'每个 main/right/left 标注框与检测框并集交集 / 标注框面积；跨裁剪边界仍以完整标注框为分母','keywords':'阅读顺序文本直接拼接后的严格原字匹配，允许跨块，不做繁简归一；命中不保证正确顺序','garbled':'非空块中 CJK 字符占非空白字符比例低于 25%，仅作疑似乱码','rotation_text_direction':'rot90 直接识别文本，未手动反转；需结合原文关键词与首列文本人工核查','interpreter':sys.executable,'python_version':sys.version,'model':resolve_rec_model(),'adapter_notes':notes},'samples':[]}
    for name,path,explicit,words in SAMPLES:
        img=imread_unicode(str(ROOT/path))
        if img is None: raise FileNotFoundError(path)
        if explicit:
            regions=[('指定正文',explicit)]; targets={str(i+1):word for i,word in enumerate(words)}; anns=[]
        else:
            book=Path(path).parent.name; page=Path(path).name
            rows=[r for r in manifest if r['book']==book and r['page']==page]
            if not rows: raise ValueError('missing manifest '+path)
            targets={k:rows[0][k] for k in ('main','right','left')}
            page_num=int(Path(page).stem.split('_')[-1])
            anns=[a for a in annotations if a.get('book')==book and a.get('page')==page_num]
            frames=detect_body_frames(img)
            regions=[(f['half'],f['bbox']) for f in frames] if frames else [('整页',[0,0,img.shape[1],img.shape[0]])]
        sample={'name':name,'path':path,'image_size':[img.shape[1],img.shape[0]],'regions':[]}
        for region_name,region in regions:
            x0,y0,x1,y1=map(int,region); region=[x0,y0,x1,y1]
            crop=img[y0:y1,x0:x1]
            if not crop.size: raise ValueError('empty crop '+name)
            relevant=annotations_for_region(anns,region)
            results={}
            for method in ('orig','rot90'):
                start=time.monotonic()
                image=crop if method=='orig' else np.ascontiguousarray(np.rot90(crop,1))
                raw=adapter.infer(image)
                results[method]=evaluate(raw,crop,region,method=='rot90',targets,relevant,name)
                results[method]['seconds']=round(time.monotonic()-start,2)
                print(f'{name} {region_name} {method}: {len(raw)} blocks in {results[method]["seconds"]}s',flush=True)
            sample['regions'].append({'name':region_name,'bbox':region,'results':results})
        report['samples'].append(sample)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'rot90_small_columns_eval.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# rot90 多页双行小字配对评测','', '坐标均为原图像素；检测框为带文本的 OCR 输出框，文字方向未作反转。命中为严格原字匹配；覆盖率为近似指标，不能代替人工校核。','','| 样本/区域 | 方法 | 框数 | ≥200 / ≥1.65宽度中位数 | 墨迹覆盖 | 标注覆盖 | 汉字 | 均信 / 低信 | 词命中 | 方向 / 列数 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    fmt=lambda x: '—' if x is None else f'{x:.1%}'
    for sample in report['samples']:
        for reg in sample['regions']:
            for method,r in reg['results'].items():
                d=r['detection']; t=r['recognition']; l=r['layout']; hits=sum(v['hit'] for v in t['keywords'].values())
                lines.append(f'| {sample["name"]} / {reg["name"]} | {method} | {d["box_count"]} | {d["width_ge_200"]} / {d["width_ge_1_65_pitch"]} | {fmt(d["ink_coverage"])} | {fmt(d["annotation_mean_coverage"])} | {t["cjk_count"]} | {t["mean_confidence"]} / {t["low_conf_count"]} | {hits}/{len(t["keywords"])} | {l["direction"]} / {l["columns"]} |')
    lines += ['', '## 各区域详情', '']
    for sample in report['samples']:
        for reg in sample['regions']:
            lines += [f'### {sample["name"]} / {reg["name"]}　{reg["bbox"]}', '']
            for method,r in reg['results'].items():
                d=r['detection']; t=r['recognition']; l=r['layout']
                lines += [f'**{method}**：竖框宽度中位数 {d["pitch_estimate"]}；疑似非汉字乱码 {t["non_cjk_garbled_count"]} 块。', '', '关键词：'+'；'.join(f'{v["target"]}={"✓" if v["hit"] else "✗"}' for v in t['keywords'].values()), '', '宽度≥150：'+('；'.join(f'{b["bbox"]} {b["width"]}px「{b["text"]}」' for b in d['wide_ge_150']) or '无'), '', '前六列（从右到左）：'+'；'.join(f'{c["col_id"]} {c["x_range"]}「{c["first_text"]}」' for c in l['first_six_columns']), '']
                if l['left_edge_focus']: lines += ['左侧半叶右边缘：'+'；'.join(f'{b["bbox"]}「{b["text"]}」' for b in l['left_edge_focus']), '']
                if d['annotations']: lines += ['标注框覆盖：'+'；'.join(f'{a["region"]}/{a["role"]} {a["coverage"]:.1%}' for a in d['annotations']), '']
    lines += ['## 口径与限制','',json.dumps(report['method'],ensure_ascii=False,indent=2),'', '原始阅读顺序、单框文字、逐标注覆盖率和疑似乱码明细见同名 JSON；列序及方向正常与否需对照原页人工核查。']
    (OUT/'rot90_small_columns_eval.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__': main()

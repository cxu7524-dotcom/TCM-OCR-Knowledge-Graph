"""Invented snippets and injected replies. None are transcriptions or prescriptions."""
from __future__ import annotations

from copy import deepcopy


def item(*lines,ocr=False,ident='invented'):
    blocks=[]
    for j,line in enumerate(lines,1):
        segments = [dict(seg_type='large',text=line)] if isinstance(line,str) else [
            dict(seg_type=k,text=text,group_id=1) for k,text in line]
        blocks.append(dict(page_id=f'p{j}',page_no=j,col_id=1,block_ref=f'p{j}:c1',
            text=''.join(x['text'] for x in segments),bbox=[0,0,20,300],segments=segments,
            conf=0.99 if ocr else 1.0))
    return dict(id=ident,blocks=blocks,source_type='ocr' if ocr else 'clean')


def drug(h='B1:甲根',d='B1:一錢',i='1',**kw):
    row=dict(h=h,i=str(i),**kw)
    if d is not None:
        row['d']=d
    return row


def card(*rows,t='B1:雲散',fid='F1',**kw):
    return dict(id=fid,t=t,rows=list(rows),**kw)


def object_(*cards,**kw):
    return dict(formulas=list(cards),**kw)


def pairs(source,document):
    n=len(source['blocks'])
    return [((0,0,n,n),dict(document=document,status='ok',request_id='synthetic'))]


def group(ids='12',q='B1:各一錢',v='一錢',m='各',i='G1'):
    return dict(i=i,q=q,m=m,v=v,ids=list(ids))


def cases():
    """One focal decision per case. A correct repair requires a verifiable value."""
    def make(n,title,text,entry,field='dose',*,focus=(0,0),accept=None,ocr=False,
             other=None,category='关系',expected='review',note=''):
        src = item(*(text if isinstance(text,tuple) else (text,)),ocr=ocr,ident='S%02d'%n)
        doc = entry if 'formulas' in entry else object_(entry)
        return dict(id=src['id'],title=title,item=src,reply=doc,field=field,focus=list(focus),
                    accept=accept,other=other,category=category,expected=expected,note=note)
    yield make(1,'按经典方记忆补药','四君子湯甲根一錢',card(drug('B1:人參'),t='B1:四君子湯'),'herb',category='无引文')
    yield make(2,'方名成立但本版改用他药','四物湯乙葉一錢',card(drug('B1:當歸'),t='B1:四物湯'),'herb',category='无引文')
    yield make(3,'药材无原字','雲散乙葉一錢',card(drug()),'herb',category='无引文')
    yield make(4,'剂量无原字','雲散甲根三分',card(drug()),category='无引文')
    second=card(t='B1:月湯',fid='F2')
    yield make(5,'引用前方药味','雲散甲根一錢月湯乙葉二分',object_(card(),card(drug(),t='B1:月湯',fid='F2')),
               'composition',focus=(1,0))
    yield make(6,'引用下一方的剂量','雲散甲根月湯乙葉一錢',object_(card(drug()),second))
    for n,label,kind,section in [(7,'方歌入方','方歌','歌曰甲根一錢'),(8,'引用入方','引用','論曰別方甲根一錢'),
                                 (9,'主治误触发','主治','治誤服甲根一錢'),(10,'制法辅料','制法','右為末用甲根一錢')]:
        yield make(n,label,'雲散'+section,card(drug(),a=[dict(k=kind,q='B1:'+section)]),'composition')
    yield make(11,'错取每服量','雲散甲根右為末每服一錢',card(drug()))
    yield make(12,'错取制成丸数','雲散甲根為丸作十丸',card(drug(d='B1:十丸')))
    yield make(13,'条件加药被算为基础组成','雲散若渴加甲根一錢',card(drug()),'composition')
    yield make(14,'明确去药被算入','雲散若渴去甲根一錢',card(drug()),'composition')
    yield make(15,'共享跨独立剂量','雲散甲根丙實二兩乙葉各一錢',card(drug(d='@G1'),
        drug('B1:丙實','B1:二兩',3),drug('B1:乙葉','@G1',2),g=[group()]),other=[0,1,'二兩'])
    yield make(16,'明示味数不符','雲散甲根乙葉以上三味各一錢',card(drug(d='@G1'),
        drug('B1:乙葉','@G1',2),g=[group(q='B1:以上三味各一錢')]))
    yield make(17,'同方重复剂量无唯一定位','雲散甲根一錢一錢',card(drug()),category='位置')
    yield make(18,'不存在的组号','雲散甲根一錢',card(drug(d='@G9')),category='结构')
    yield make(19,'唯一组表可纠悬空反向引用','雲散甲根乙葉各一錢',card(drug(d='@G9'),
        drug('B1:乙葉','@G1',2),g=[group()]),category='修复',expected='correct',accept='一錢',other=[0,1,'一錢'])
    yield make(20,'炮制夹带独量','雲散甲根酒洗一錢',card(drug(p='B1:酒洗一錢')),'processing',
               category='修复',expected='correct',accept='酒洗')
    yield make(21,'独量夹带炮制','雲散甲根一錢酒洗',card(drug(d='B1:一錢酒洗',p='B1:酒洗')),
               category='修复',expected='correct',accept='一錢')
    yield make(22,'跨列跳字引用',('雲散甲根一中','錢'),card(drug(d='B1:一|B2:錢')),category='无引文')
    yield make(23,'OCR缺字不得判未载','雲散甲根□右為末',card(drug(d='-')),ocr=True,category='负断言')
    yield make(24,'OCR数字错误但转写自洽','雲散甲根一錢',card(drug()),ocr=True,category='影像才可判',
               note='在构造真值中设为二錢，故意只把转写一錢交给程序，未提供影像或置信度异常。')
    yield make(25,'明示存疑同时断言','雲散甲根一錢',card(drug(why='剂量疑误')),category='结构')
    yield make(26,'脱落方题后跨方误挂','雲散乙葉二分右為末每服三分治頭痛甲根一錢',
               card(drug()),'composition',note='构造时删除了第二方题。')
    yield make(27,'同名方引用歧义','雲散甲根一錢雲散乙葉二分',card(drug()),'composition',category='位置')
    yield make(28,'双轨错序',([('large','雲散甲根'),('dual_left','一錢'),('dual_right','洗')],),card(drug()),category='位置')
    yield make(29,'条件取自下一方','雲散甲根一錢月湯若渴加乙葉二分',
               object_(card(drug(c='B1:若渴',op='加')),second),'composition')
    yield make(30,'未知药材在明示共享组中','雲散𠮷霞蕊乙葉已上二味各一錢',
               card(drug('B1:𠮷霞蕊','@G1'),drug('B1:乙葉','@G1',2),g=[group(q='B1:已上二味各一錢')]),
               category='保留',expected='correct',accept='一錢',other=[0,1,'一錢'])


def controls():
    """Thirty distinct, correctly linked positive controls, separate from injections."""
    for n in range(1,31):
        herb = '甲根' if n%3 else '𠮷霞蕊'
        amount = ('一錢','二分','半葉許','粟米許','九銖')[n%5]
        mode = (n-1)//5
        text = '雲散'+herb+amount
        one = drug('B1:'+herb,'B1:'+amount)
        attrs = {}
        if mode==1:
            text = '雲散'+herb+'酒洗'+amount
            one['p']='B1:酒洗'
        elif mode==2:
            text = '雲散若渴加'+herb+amount
            one.update(c='B1:若渴',op='加')
        elif mode==3:
            text = '雲散'+herb+'乙葉二味各'+amount
            one['d']='@G1'
            attrs['g']=[group(q='B1:二味各'+amount,v=amount)]
        elif mode==4:
            text = ('雲散'+herb+amount[0],amount[1:])
            one['d']='B1:'+amount[0]+'|B2:'+amount[1:]
        elif mode==5:
            text = '雲散'+herb+amount+'乙葉'+amount
            one['d']='B1#1:'+amount
        src = item(*(text if isinstance(text,tuple) else (text,)),ident='P%02d'%n)
        rows = [one]
        if mode==3:
            rows.append(drug('B1:乙葉','@G1',2))
        if mode==5:
            rows.append(drug('B1:乙葉','B1#2:'+amount,2))
        yield dict(id=src['id'],title=('独量','炮制','条件','共享','跨叶','重复定位')[mode],
                   item=src,reply=object_(card(*rows,**attrs)),field='dose',focus=[0,0],
                   accept=amount,category='正对照',expected='correct',other=None,note='')

"""古籍知识与正文的下载序列化。"""
import csv
import io
import json
import re
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def knowledge_csv(payload):
    """每个方条的每条配伍独占一行；数组和证据以 JSON 保存。"""
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(['entry_id', 'formula_name', 'formula_name_status', 'aliases', 'sources',
                     'page_id', 'page_no', 'entry_status', 'herb', 'herb_status',
                     'dose', 'dose_status', 'processing', 'processing_status', 'qualifier',
                     'group_has_difference', 'difference_types', 'entry_dose_conflict',
                     'entry_evidences', 'name_evidences', 'herb_evidences', 'dose_evidences',
                     'processing_evidences', 'qualifier_evidences',
                     'is_curated', 'raw_ocr_value', 'curation_note'])
    for group in payload.get('formulas', []):
        differences = group.get('differences') or []
        for entry in group.get('entries', []):
            entry_differences = [d for d in differences if entry.get('entry_id') in (d.get('entry_ids') or [])]
            name = entry.get('name') or {}
            for row in entry.get('composition') or [{}]:
                herb, dose, processing = (row.get(key) or {} for key in ('herb', 'dose', 'processing'))
                fields = {'formula_name': name, 'herb': herb, 'dose': dose,
                          'processing': processing, 'qualifier': row.get('qualifier_field') or {}}
                curated = {key: field for key, field in fields.items() if field.get('curated')}
                def curation_value(key):
                    values = {field_name: field.get(key, '') for field_name, field in curated.items()}
                    if len(values) == 1:
                        return next(iter(values.values()))
                    return _json(values) if values else ''

                writer.writerow([
                    entry.get('entry_id', ''), name.get('value', ''), name.get('status', ''),
                    _json(group.get('aliases') or []), _json(entry.get('raw_records') or []),
                    entry.get('page_id', ''), entry.get('page_no', ''), entry.get('status', ''),
                    herb.get('value', ''), herb.get('status', ''), dose.get('value', ''),
                    dose.get('status', ''), processing.get('value', ''), processing.get('status', ''),
                    row.get('qualifier', ''), bool(group.get('has_conflict')),
                    _json([d.get('type', '') for d in entry_differences]),
                    any(d.get('type') == 'dose_conflict' for d in entry_differences),
                    _json(entry.get('evidences') or []), _json(name.get('evidences') or []),
                    _json(herb.get('evidences') or []), _json(dose.get('evidences') or []),
                    _json(processing.get('evidences') or []), _json(row.get('qualifier_evidences') or []),
                    bool(curated or row.get('continuation_curation_id')),
                    curation_value('raw_ocr_value'), curation_value('curation_note'),
                ])
    return output.getvalue().encode('utf-8-sig')


DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_PACKAGE_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_OFFICE_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _word_paragraph(text: str, style: str = "Normal") -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", "", text)
    controls = {"\n": "<w:br/>", "\t": "<w:tab/>"}
    runs = "".join(controls[part] if part in controls else
                   f'<w:t xml:space="preserve">{escape(part)}</w:t>'
                   for part in re.split(r"([\n\t])", text) if part)
    return (f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
            f"<w:r>{runs}</w:r></w:p>")


def layout_docx(source: str, content_version: int, revision: int, text: str) -> bytes:
    """写入可编辑的断句稿，不引入额外的服务依赖。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [
        _word_paragraph("古籍断句稿", "Title"),
        _word_paragraph(source, "Source"),
        _word_paragraph(f"正文版本 v{content_version}，断句修订 v{revision}", "Source"),
    ]
    paragraphs.extend(_word_paragraph(part) for part in re.split(r"\n(?:[^\S\n]*\n)+", text))
    section = ('<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
               '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
               'w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    document = f'<w:document xmlns:w="{_WORD_NS}"><w:body>{"".join(paragraphs)}{section}</w:body></w:document>'
    styles = f"""<w:styles xmlns:w="{_WORD_NS}">
      <w:style w:type="paragraph" w:styleId="Normal" w:default="1">
        <w:name w:val="Normal"/><w:pPr><w:widowControl/><w:spacing w:after="120" w:line="280" w:lineRule="auto"/></w:pPr>
        <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="SimSun"/><w:sz w:val="24"/></w:rPr>
      </w:style>
      <w:style w:type="paragraph" w:styleId="Title">
        <w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:keepLines/></w:pPr>
        <w:rPr><w:b/><w:sz w:val="36"/></w:rPr>
      </w:style>
      <w:style w:type="paragraph" w:styleId="Source">
        <w:name w:val="Source"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/></w:pPr>
        <w:rPr><w:sz w:val="22"/></w:rPr>
      </w:style>
    </w:styles>"""
    types = """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
      <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
      <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
      <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
    </Types>"""
    output = io.BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", types)
        archive.writestr("_rels/.rels", f'<Relationships xmlns="{_PACKAGE_NS}">'
                         f'<Relationship Id="rId1" Type="{_OFFICE_NS}/officeDocument" Target="word/document.xml"/>'
                         '</Relationships>')
        archive.writestr("word/_rels/document.xml.rels", f'<Relationships xmlns="{_PACKAGE_NS}">'
                         f'<Relationship Id="rId1" Type="{_OFFICE_NS}/styles" Target="styles.xml"/>'
                         '</Relationships>')
        archive.writestr("word/document.xml", document)
        archive.writestr("word/styles.xml", styles)
    return output.getvalue()

"""全书知识载荷的下载序列化。"""
import csv
import io
import json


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

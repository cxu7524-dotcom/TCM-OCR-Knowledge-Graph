"""Compare three offline VLM evaluation summaries under a common crop budget.

Input JSON: {"max_per_page": 4, "arms": {arm_name: metrics}}.
Each metrics object includes max_per_page, crops, applied, pending_manual_review,
optional manual_edit_precision, added_wrong, and end_to_end/in_ocr objects.
Each scope has herb, dose, herb_dose, indication and composition objects with
precision, recall and f1. Metrics are computed beforehand against the same labels.
"""
import argparse
import json
from pathlib import Path

ARMS = ('baseline_rules', 'rules_plus_suspects', 'rules_plus_suspects_blind')
SCOPES = ('end_to_end', 'in_ocr')
METRICS = ('herb', 'dose', 'herb_dose', 'indication', 'composition')


def compare_vlm_arms(baseline_metrics, candidate_metrics, *, max_indication_f1_drop=0.0, max_added_wrong_increase=0):
    violations = []
    changes = {}
    for scope in SCOPES:
        changes[scope] = {}
        for relation in ('indication', 'composition'):
            delta = candidate_metrics[scope][relation]['f1'] - baseline_metrics[scope][relation]['f1']
            changes[scope][relation + '_f1_change'] = delta
            if relation == 'indication' and delta < -max_indication_f1_drop - 1e-12:
                violations.append(f'{scope}.indication_f1_drop')
    changes['added_wrong_change'] = candidate_metrics['added_wrong'] - baseline_metrics['added_wrong']
    if changes['added_wrong_change'] > max_added_wrong_increase:
        violations.append('added_wrong_increase')
    return {**changes, 'guardrail_passed': not violations, 'guardrail_violations': violations}


def render_ab_report(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2)


def build_report(data):
    budget = data['max_per_page']
    arms = data['arms']
    result = {}
    for name in ARMS:
        metrics = dict(arms[name])
        if metrics['max_per_page'] != budget:
            raise ValueError(f'{name}: max_per_page differs from common budget')
        for key in ('crops', 'applied', 'pending_manual_review', 'added_wrong'):
            metrics[key]  # Require measured counts rather than silently inventing them.
        for scope in SCOPES:
            for metric in METRICS:
                for key in ('precision', 'recall', 'f1'):
                    metrics[scope][metric][key]
        if metrics.get('manual_edit_precision') is None:
            metrics['manual_edit_precision'] = 'pending_manual_verification'
        result[name] = {'metrics': metrics, **compare_vlm_arms(arms[ARMS[0]], metrics)}
    return {'max_per_page': budget, 'arms': result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='JSON file with precomputed evaluation metrics')
    args = parser.parse_args()
    print(render_ab_report(build_report(json.loads(args.input.read_text(encoding='utf-8')))))


if __name__ == '__main__':
    main()

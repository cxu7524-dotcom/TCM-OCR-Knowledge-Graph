"""Purely synthetic tests for an optional title-review queue."""
import unittest
from copy import deepcopy

from extract.deepseek_primary import replay
from extract.deepseek_primary.title_review import title_queue
from tests.primary_fixtures import item, drug, card, object_, pairs


def sample(name='補氣雲散', kind='功效', q='B1:補氣', serial=1):
    source = item(name+'甲根一錢', ident='s'+str(serial))
    source['blocks'][0].update(page_id='p'+str(serial), block_ref='p'+str(serial)+':c1')
    attributes = [dict(k=kind, q=q, atoms=['補氣'])] if kind else []
    reply = object_(card(drug(), t='B1:'+name, a=attributes))
    return source, replay(source, pairs(source, reply))


class TitleReviewTests(unittest.TestCase):
    def test_overlap(self):
        s = sample()
        before = deepcopy(s)
        result = title_queue([s])
        self.assertEqual(result['tickets'][0]['signals'], ['title_attribute_overlap'])
        self.assertIsNone(result['threshold'])
        self.assertEqual(s, before)

    def test_other_attribute(self):
        self.assertFalse(title_queue([sample(kind='别名')])['tickets'])

    def test_wrong_quote(self):
        self.assertFalse(title_queue([sample(q='B1:健身')])['tickets'])

    def test_no_adjacent_overlap(self):
        self.assertFalse(title_queue([sample(q='B1:甲根')])['tickets'])

    def test_length_only_review(self):
        seq = [sample('白雲散', None, serial=i) for i in range(1, 8)]
        seq.append(sample('祥雲繞山飛鳥迎風散', None, serial=8))
        x = title_queue(seq)
        self.assertEqual(x['grounded_positions'], 8)
        self.assertEqual(x['tickets'][0]['signals'], ['volume_length_outlier'])
        self.assertFalse(title_queue(seq[1:])['tickets'])

    def test_body_change_rejected(self):
        s, d = sample()
        d['raw_responses'][0]['document']['formulas'][0]['a'].clear()
        with self.assertRaises(ValueError):
            title_queue([(s, d)])

    def test_mismatched_layout_rejected(self):
        s, d = sample()
        d['layout_hash'] = 'altered'
        with self.assertRaises(ValueError):
            title_queue([(s, d)])

    def test_repeated_entry_rejected(self):
        s = sample()
        with self.assertRaises(ValueError):
            title_queue([s, s])

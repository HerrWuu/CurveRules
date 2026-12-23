"""仅用临时库和合成信号验证标签、分组、分母及只读行为。"""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from RulesPredict import _make_single_step_normal, _make_stick_slip, _make_stripping_drop
from rulesCY import RuleBasedDetector
from test_rules import class_metrics, evaluate_db, load_labels


class TestBacktest(unittest.TestCase):
    def test_exclusive_groups_and_class_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / '临时 数据.db'
            csv = Path(tmp) / 'labels.csv'
            csv.write_text(
                'curve_id,risk_code,label_cate,is_deleted\n'
                '0001,05,Y,0\n0001,05,Y,0\n0002,05,Y,0\n0003,05,Y,0\n'
                '0004,05,Y,0\n0005,05,Y,0\nmissing,05,Y,0\n'
                'deleted,02,Y,1\nunknown,99,N,0\nconflict,01,Y,0\nconflict,03,Y,0\n',
                encoding='utf-8-sig',
            )
            labels = load_labels(csv)
            self.assertNotIn('deleted', labels)
            self.assertIsNone(labels['conflict'])
            self.assertIsNone(labels['unknown'])
            self.assertEqual(labels['0001'], '05')
            normal = _make_single_step_normal()
            with closing(sqlite3.connect(db)) as conn:
                conn.execute('CREATE TABLE curves(curve_id TEXT PRIMARY KEY, status INTEGER, torque_curve TEXT, angle_curve TEXT)')
                rows = [
                    ('0001', 1, _make_stripping_drop()), ('0002', 0, _make_stick_slip()),
                    ('0003', 1, normal), ('0004', 1, [normal[0], None]),
                    ('unknown', 1, normal), ('conflict', 0, normal), ('other', 1, normal),
                    ('device_ng', 0, normal),
                ]
                for cid, status, (t, a) in rows:
                    conn.execute('INSERT INTO curves VALUES (?,?,?,?)',
                                 (cid, status, json.dumps(t), json.dumps(a) if a else None))
                conn.execute("INSERT INTO curves VALUES ('0005', 1, 'bad json', NULL)")
                conn.commit()
            groups, missing = evaluate_db(RuleBasedDetector(detection_mode='focused'), db, labels)
            self.assertEqual(missing, ['missing'])
            self.assertEqual([r['curve_id'] for r in groups['DB_OK']], ['other'])
            self.assertEqual([r['curve_id'] for r in groups['DB_NG']], ['device_ng'])
            self.assertEqual(len(groups['UNKNOWN']), 2)
            metrics = class_metrics(labels, groups['HUMAN_NG'])
            self.assertEqual(metrics['05'], {
                'labeled': 6, 'usable': 3, 'missing': 1, 'invalid': 1, 'review': 1,
                'detected': 2, 'matched': 1, 'missed_ids': ['0003'],
            })
            self.assertEqual(metrics['01']['usable'], 0)

    def test_missing_db_is_not_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'absent.db'
            with self.assertRaises(sqlite3.OperationalError):
                evaluate_db(RuleBasedDetector(), db, {})
            self.assertFalse(db.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)

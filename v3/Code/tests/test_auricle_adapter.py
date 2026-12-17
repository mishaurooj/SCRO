"""Fixture test only: actual AURICLE files are not included in this environment."""
import unittest, tempfile, sys, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from cardinal_v2.data import auricle, auricle_audit

class TestAuricleAdapter(unittest.TestCase):
    def test_patient_grouping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'activity_labels.csv').write_text('Code,Activity\n0,Rest\n1,Exercise\n')
            names=['ECG','PCG','PPG-Finger','PPG-Ear','Activity-Annotations'];fs=1000;length=30000
            for cohort in ['NCC','HFC']:
                for pid in range(1,6):
                    for session in ([1,2] if cohort=='NCC' and pid==1 else [1]):
                        rec=f'{cohort}_{pid}_{session}';p=root/'data'/rec;p.mkdir(parents=True);(p/f'{rec}.hea').touch();(p/f'{rec}.dat').touch()
            def header(path):return SimpleNamespace(fs=fs,sig_len=length,sig_name=names)
            def record(path,channels,sampfrom=0,sampto=length):
                t=np.arange(sampfrom,sampto)/fs
                vals=[np.zeros(len(t)) if c==4 else np.sin(2*np.pi*[1.2,55,1.2,1.2][c]*t)+.05*np.sin(2*np.pi*13*t) for c in channels]
                return SimpleNamespace(p_signal=np.stack(vals,axis=-1))
            with patch.dict(sys.modules,{'wfdb':SimpleNamespace(rdheader=header,rdrecord=record)}):
                auricle_audit(root,root/'headers.json');auricle(root,root/'a.npz',allow_subset=True,windows=1)
            with np.load(root/'a.npz') as d:
                self.assertEqual(d['x'].shape,(10,4,40));self.assertEqual(len(set(d['pid'])),10);self.assertEqual(d['y'].sum(),5)

    def test_missing_activity_and_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'activity_labels.csv').write_text('Code,Activity\n0,Rest\n1,Exercise\n')
            names=['ECG','Digital_Stethoscope','PPG_Finger','PPG_Ear','CNAP_Annotations','Activity_Annotations']
            fs=1000;length=30000; bad={'HFC_108_1','NCC_1_1'}; accessed=[]
            records=[f'{c}_{i}_1' for c in ['NCC','HFC'] for i in range(1,6)]+['NCC_1_2','HFC_108_1']
            for rec in records:
                p=root/'data'/rec;p.mkdir(parents=True);(p/f'{rec}.hea').touch();(p/f'{rec}.dat').touch()
            def header(path):
                return SimpleNamespace(fs=fs,sig_len=length,sig_name=names[:-1] if Path(path).name in bad else names)
            def record(path,channels,sampfrom=0,sampto=length):
                accessed.append(Path(path).name)
                if Path(path).name in bad: raise AssertionError('Unannotated recording must not be read')
                t=np.arange(sampfrom,sampto)/fs
                vals=[np.full(len(t),1e-8) if c==5 else np.sin(2*np.pi*[1.2,55,1.2,1.2,1][c]*t)+.05*np.sin(2*np.pi*13*t) for c in channels]
                return SimpleNamespace(p_signal=np.stack(vals,axis=-1))
            with patch.dict(sys.modules,{'wfdb':SimpleNamespace(rdheader=header,rdrecord=record)}):
                with self.assertRaisesRegex(ValueError,'inventory'):
                    auricle(root,root/'strict.npz',windows=1,allow_exclusions=True)
                auricle(root,root/'a.npz',allow_subset=True,windows=1)
            self.assertFalse(bad.intersection(accessed))
            with np.load(root/'a.npz') as d:
                self.assertEqual(d['x'].shape,(10,4,40));self.assertIn('NCC_1',d['pid']);self.assertNotIn('HFC_108',d['pid'])
            audit=json.loads((root/'a.audit.json').read_text())
            self.assertEqual(audit['records_excluded'],2);self.assertEqual(audit['excluded'],['HFC_108']);self.assertEqual(audit['cohort_counts']['HFC']['included'],5)
            self.assertEqual({r['record'] for r in audit['records'] if r['reason']=='missing_activity_annotations'},bad)

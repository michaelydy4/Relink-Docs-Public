"""Offline integration tests. No network, EEG device or personal data."""
import tempfile,sys,unittest,types
from unittest.mock import patch
from pathlib import Path
import numpy as np
import r01, public

class Source:
    def __init__(self,*args,**kwargs):
        self.j=0;self.i=0
    def name(self):return 'mock'
    def info(self,timeout):return self
    def channel_count(self):return 8
    def nominal_srate(self):return 250
    def desc(self):return self
    def child(self,k):return self
    def child_value(self,k):return public.channels[::-1][self.j]
    def next_sibling(self,k):self.j+=1;return self
    def open_stream(self,timeout):pass
    def flush(self):pass
    def pull_sample(self,timeout):
        self.i+=1
        return list(range(8)),self.i/250

class Tests(unittest.TestCase):
    def test_source(self):
        mod=types.SimpleNamespace(resolve_byprop=lambda *a,**k:[Source()],StreamInlet=Source)
        with patch.dict(sys.modules,pylsl=mod):
            eeg=r01.EEG('mock');eeg.reset()
            a=eeg.get(500)
            self.assertEqual(a.shape,(8,500));self.assertEqual(a[0,0],7)
            eeg.inlet.i+=50
            with self.assertRaises(ValueError):eeg.get(125)
            eeg.inlet.pull_sample=lambda timeout:(None,None)
            with self.assertRaises(ValueError):eeg.get(125)
            with patch.object(Source,'child_value',return_value='C3'):
                with self.assertRaises(ValueError):r01.EEG('mock')
    def test_model(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(r01,'OUT',Path(temp)):
            a=list(r01.fake());cm=r01.evaluate(a,'mock',250,True)
            self.assertEqual(cm.sum(),72)
            m=r01.load()
            self.assertEqual(r01.predict(m,m['mu']+15*m['sd']),3)
            with self.assertRaises(ValueError):r01.feature(np.zeros((8,500)),250)
    def test_edf(self):
        labels=public.channels+['EDF Annotations'];n=len(labels)
        fmt=lambda v,w:str(v).ljust(w).encode()
        b=b' '*184+fmt(256*(n+1),8)+fmt('EDF+C',44)+fmt(12,8)+fmt(1,8)+fmt(n,4)
        for w,field in zip([16,80,8,8,8,8,8,80,8,32],[labels,'','uV',-1,1,-100,100,'',[160]*(n-1)+[32],'']):
            b+=b''.join(fmt(v,w) for v in (field if isinstance(field,list) else [field]*n))
        for j in range(12):
            a=f'+{j}\x14\x14\0'
            if j%4==0:a+=f'+{j}\x154.0\x14T{j//4}\x14\0'
            b+=bytes(320*(n-1))+a.encode().ljust(64,b'\0')
        x,y=public.read_edf(b)
        self.assertEqual(x.shape,(3,8,320));self.assertEqual(y.tolist(),[0,1,2])
    def test_session(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(r01,'OUT',Path(temp)),patch.object(r01,'EEG') as e,patch('builtins.input',return_value=''),patch('time.sleep'),patch('builtins.print'):
            e.return_value.get.side_effect=lambda n:np.random.default_rng().normal(size=(8,n))
            for mode in ['calibrate','check']:
                with patch.object(sys,'argv',['r01.py',mode]):r01.main()
            self.assertEqual(len((r01.OUT/'check.csv').read_text().splitlines()),19)
if __name__=='__main__':unittest.main()

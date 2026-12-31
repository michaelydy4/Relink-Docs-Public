"""Offline and LSL motor imagery baseline. Displays predictions only."""
import argparse, csv, time, sys, os
from pathlib import Path
from collections import deque
import numpy as np
from public import channels, acquire
ROOT=Path(__file__).resolve().parent
NAMES=['IDLE','LEFT','RIGHT','UNKNOWN']
OUT=ROOT/'results'
BANDS=[(8,13),(13,30)]
# Equal priors, standardized log power, pooled shrinkage covariance.
def feature(x,fs):
    if x.shape!=(8,2*fs) or not np.isfinite(x).all() or np.any(np.ptp(x,axis=1)==0):
        raise ValueError('无效或平直信号')
    x=x-x.mean(axis=1,keepdims=True)
    p=abs(np.fft.rfft(x*np.hanning(2*fs)))**2
    f=np.fft.rfftfreq(2*fs,1/fs)
    return np.concatenate([np.log(np.maximum(p[:,(f>=a)&(f<b)].sum(1),1e-35)) for a,b in BANDS])

def train(X,y):
    if any(np.sum(y==k)<2 for k in range(3)):raise ValueError('每类至少需要两个有效样本')
    mu=X.mean(0);sd=np.maximum(X.std(0),1e-7);z=(X-mu)/sd
    means=np.array([z[y==k].mean(0) for k in range(3)])
    residual=z-means[y]
    cov=residual.T@residual/(len(z)-3)+.5*np.eye(z.shape[1])
    w=np.linalg.solve(cov,means.T)
    return dict(mu=mu,sd=sd,w=w,b=-.5*(means*w.T).sum(1))

def predict(m,x):
    z=(x-m['mu'])/m['sd']
    if not np.isfinite(z).all() or np.max(abs(z))>7:return 3
    s=z@m['w']+m['b']
    k=s.argsort()
    # A score margin, NOT a calibrated confidence or safety guarantee.
    return int(k[-1]) if s[k[-1]]-s[k[-2]]>=.7 else 3

def metrics(y,p):
    cm=np.zeros((3,4),int)
    np.add.at(cm,(y,p),1)
    print('真值 → 预测    IDLE    LEFT   RIGHT UNKNOWN')
    for name,row in zip(NAMES,cm):print(f'{name:12s}'+''.join(f'{v:8d}' for v in row))
    recall=cm.diagonal()/cm.sum(axis=1)
    print(f'平衡准确率 {recall.mean():.1%} ｜ 拒判率 {(p==3).mean():.1%} ｜ 静息片段误判为动作 {cm[0,1:3].sum()}/{cm[0].sum()}')
    return cm

def evaluate(blocks,tag,fs,save=False):
    X=np.concatenate([v[0] for v in blocks]);y=np.concatenate([v[1] for v in blocks])
    g=np.concatenate([np.full(len(b[1]),i) for i,b in enumerate(blocks)])
    p=np.empty_like(y)
    for i in range(len(blocks)):
        test=g==i
        m=train(X[~test],y[~test])
        p[test]=[predict(m,z) for z in X[test]]
    print('\n'+tag+' · 每次留整轮测试，UNKNOWN 算错')
    cm=metrics(y,p)
    OUT.mkdir(exist_ok=True)
    with (OUT/(tag+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['block','truth','prediction'])
        writer.writerows((i+1,NAMES[j],NAMES[k]) for i,j,k in zip(g,y,p))
    if save:
        np.savez(OUT/'model.npz',**train(X,y),fs=fs,labels=channels,version=1)
        print('已保存本次个人校准模型 results/model.npz。独立复测请用 check。')
    return cm

def fake(fs=250):
    rng=np.random.default_rng(72);t=np.arange(2*fs)/fs
    for _ in range(3):
        y=rng.permutation(np.repeat(np.arange(3),8));rows=[]
        for k in y:
            a=rng.normal(size=(8,len(t)))
            a[[2,1,3][k]]+=2*np.sin(2*np.pi*10*t)
            rows.append(feature(a,fs))
        yield np.array(rows),y

def demo():
    blocks=list(fake());cm=evaluate(blocks,'DEMO',250)
    assert cm.diagonal().sum()>=60
    m=train(np.vstack([x for x,y in blocks[:2]]),np.hstack([y for x,y in blocks[:2]]))
    print('合成数据加速回放，仅检查软件。每个片段 2 秒。')
    for i,(x,k) in enumerate(zip(*blocks[2])):
        print(f'{2*i+2:02d}s   {NAMES[predict(m,x)]:8}  合成标签 {NAMES[k]}',flush=True)
        time.sleep(.12)
    print('DEMO PASS · 不代表真实 EEG 表现')

def public(subject,download):
    if not 1<=subject<=109:raise ValueError('编号应为 1–109')
    blocks=[]
    for r in [4,8,12]:
        data,y=acquire(subject,r,download)
        blocks.append((np.array([feature(x,160) for x in data]),y))
    evaluate(blocks,'S%03d'%subject,160)
    print('公开数据 R04、R08、R12。仅做离线评估，不写入个人模型。')

class EEG:
    def __init__(self,name):
        import pylsl
        candidates=pylsl.resolve_byprop('type','EEG',timeout=4)
        if not name:
            print('检测到的 EEG 流',[(s.name(),s.channel_count(),s.nominal_srate()) for s in candidates])
            raise ValueError('请用 --stream 指定唯一的已核对数据源名称')
        match=[s for s in candidates if s.name()==name]
        if len(match)!=1:raise ValueError('没有找到唯一同名 EEG 流，检查厂商软件、名称及局域网')
        self.inlet=pylsl.StreamInlet(match[0],max_buflen=5,recover=False)
        meta=self.inlet.info(timeout=5)
        if meta.nominal_srate()!=250:raise ValueError('本接口仅接收 250 Hz。')
        ch=meta.desc().child('channels').child('channel');labels=[]
        for _ in range(meta.channel_count()):
            labels.append(ch.child_value('label').strip().upper());ch=ch.next_sibling('channel')
        print('来源',name,'通道',labels)
        if any(labels.count(c)!=1 for c in channels):
            raise ValueError('缺少唯一命名的 EEG 通道，请核对导出端标签。禁止根据猜测分配通道。')
        self.idx=[labels.index(c) for c in channels]
        self.inlet.open_stream(timeout=5)
    def reset(self):
        if hasattr(self.inlet,'flush'):
            self.inlet.flush()
        else:
            for _ in range(10):
                if not self.inlet.pull_chunk(timeout=0,max_samples=2048)[1]:break
            else: raise ValueError('无法清空过期数据')
        self.last=None
    def get(self,n):
        buf=[];stamps=[]
        while len(buf)<n:
            v,t=self.inlet.pull_sample(timeout=1.5)
            if v is None:raise ValueError('UNKNOWN · 数据流中断')
            if not np.isfinite(t) or (self.last is not None and not 0<t-self.last<.025):
                raise ValueError('UNKNOWN · 时间戳倒序或有缺口')
            self.last=t;stamps.append(t);buf.append(v)
        if abs(stamps[-1]-stamps[0]-(n-1)/250)>.06:raise ValueError('UNKNOWN · 采样时间异常')
        return np.array(buf,float)[:,self.idx].T

def record(e,n):
    seq=np.random.default_rng().permutation(np.repeat(np.arange(3),n))
    rows=[]
    input('手臂放松，保持注视中央。左 / 右只想象相应手反复握放，不实际动。静息时不想象动作。回车开始，Ctrl+C 停止。')
    for i,k in enumerate(seq):
        print(f'\r{i+1:02}/{len(seq)}  ··· 准备          ',end='',flush=True);time.sleep(2)
        print('\r        '+['静息','想象左手','想象右手'][k]+'              ',end='',flush=True)
        time.sleep(1);e.reset()
        rows.append(feature(e.get(500),250))
    print('\n本轮结束')
    return np.array(rows),seq

def load():
    with np.load(OUT/'model.npz',allow_pickle=False) as f:
        if int(f['fs'])!=250 or list(f['labels'])!=channels or int(f['version'])!=1:
            raise ValueError('模型版本或通道不匹配')
        return {k:f[k] for k in ['mu','sd','w','b']}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['demo','public','probe','calibrate','check','live'])
    parser.add_argument('--stream');parser.add_argument('--subject',type=int,default=1)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    if args.mode=='demo':return demo()
    if args.mode=='public':return public(args.subject,args.download)
    if args.mode in ['check','live']:m=load()
    e=EEG(args.stream)
    if args.mode=='probe':
        e.reset();feature(e.get(500),250);print('已收到连续 2 秒，格式初检通过，不能据此判断脑电质量。')
    elif args.mode=='calibrate':
        if (OUT/'model.npz').exists() and input('替换现有个人模型？输入 YES 确认：')!='YES':return
        blocks=[]
        for i in range(3):
            print('校准轮',i+1,'/3');blocks.append(record(e,6))
        evaluate(blocks,'personal',250,save=True)
    elif args.mode=='check':
        x,y=record(e,6);p=np.array([predict(m,v) for v in x]);metrics(y,p)
        with (OUT/'check.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['truth','prediction']);w.writerows((NAMES[a],NAMES[b]) for a,b in zip(y,p))
    else:
        print('仅显示预测，Ctrl+C 停止。2 秒窗口，每 0.5 秒更新。')
        e.reset();x=e.get(500);recent=deque(maxlen=2)
        while True:
            try:k=predict(m,feature(x,250))
            except ValueError:k=3
            recent.append(k)
            label=NAMES[k] if len(recent)==2 and recent[0]==recent[1] else 'UNKNOWN'
            print(time.strftime('%H:%M:%S'),label,flush=True)
            x=np.concatenate([x[:,125:],e.get(125)],axis=1)

if __name__=='__main__':
    os.umask(0o077)
    try:main()
    except KeyboardInterrupt:print('\n已停止')
    except ModuleNotFoundError as ex:sys.exit('缺少依赖 '+str(ex)+'，见 START.html')
    except (OSError,RuntimeError,ValueError,IndexError,TimeoutError) as ex:sys.exit('停止，未输出后续指令。'+str(ex))

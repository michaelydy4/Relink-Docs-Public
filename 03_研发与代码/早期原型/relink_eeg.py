"""Offline EEG signal lab. Python 3.9+. Run python3 relink_eeg.py
Optional: python3 -m pip install brainflow
          python3 relink_eeg.py --brainflow
"""
import argparse, math, random, time, webbrowser
from pathlib import Path
from functools import lru_cache
from cmath import exp
from math import pi, sin

@lru_cache(None)
def basis(fs):
    # One-second Hann windows, 1 Hz resolution
    w = [.5-.5*math.cos(2*pi*i/fs) for i in range(fs)]
    scale = (2/(fs*sum(v*v for v in w)))**.5
    return [[scale*v*exp(-2j*pi*f*i/fs) for i,v in enumerate(w)] for f in range(1,41)]

def spectrum(x, fs):
    # Remove DC and average three overlapping periodograms (Welch).
    p = [0.]*40
    for start in (0, fs//2, fs):
        seg = x[start:start+fs]
        mean = sum(seg)/fs
        seg = [v-mean for v in seg]
        for i,b in enumerate(basis(fs)):
            p[i] += abs(sum(a*c for a,c in zip(seg,b)))**2/3
    return p

def simulate(fs, noise):
    rng = random.Random(42)
    for f in (10,20,10,20):
        yield [8*sin(2*pi*f*i/fs)+rng.gauss(0,noise)+14*sin(2*pi*50*i/fs)
               for i in range(fs*2)]

def board_data():
    from brainflow.board_shim import BoardShim, BoardIds, BrainFlowInputParams
    bid = BoardIds.SYNTHETIC_BOARD.value
    fs = BoardShim.get_sampling_rate(bid)
    board = BoardShim(bid, BrainFlowInputParams())
    board.prepare_session()
    try:
        board.start_stream()
        time.sleep(9)
        data = board.get_board_data()[BoardShim.get_eeg_channels(bid)[0]].tolist()
        board.stop_stream()
    finally:
        board.release_session()
    if len(data)<8*fs:
        raise RuntimeError("模拟板数据不足 8 秒，请重试")
    return fs, [data[i:i+2*fs] for i in range(0,8*fs,2*fs)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--noise',type=float,default=3)
    ap.add_argument('--brainflow',action='store_true')
    ap.add_argument('--no-open',action='store_true')
    args = ap.parse_args()
    fs, blocks = board_data() if args.brainflow else (250, simulate(250,args.noise))
    source = 'BrainFlow 模拟板 · 第一通道' if args.brainflow else f'本地合成 · 噪声标准差 {args.noise:g} · 50 Hz 干扰'
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Relink / EEG Lab</title><style>
body{background:#0b1721;color:#edf5fc;font:16px/1.6 system-ui;margin:5% auto;width:90%;max-width:850px}
small,b{color:#73e6ce}section{background:#132735;padding:18px;border-radius:16px;margin:14px 0}
h1{margin:6px 0}svg{width:100%}p{color:#bbcfda}summary{cursor:pointer}
</style><small>RELINK　 /　 SIGNAL LAB　 01</small><h1>频谱实验台</h1>"""
    html += f'{source} · {fs} Hz 采样<p>每段 2 秒。柱形显示 1–40 Hz 功率谱密度，各段独立缩放。绿色为 8–12 Hz，橙色为 13–30 Hz。所有结果仅描述模拟信号。</p>'
    for j,x in enumerate(blocks):
        p = spectrum(x,fs)
        peak = p.index(max(p))+1
        a,b = sum(p[7:12]),sum(p[12:30])
        total = sum(p) or 1
        label = 'α 频段占优' if a/total>.5 else 'β 频段占优' if b/total>.5 else '不确定'
        target = '' if args.brainflow else f'输入 {10+10*(j%2)} Hz　'
        msg = f'{target}峰值 {peak} Hz　α {a/total:.0%}　β {b/total:.0%}　{label}'
        print(msg)
        html += f'<section><small>0{j+1}　/　{2*j}–{2*j+2} s</small><br><b>{msg}</b><svg viewBox="0 0 800 150">'
        for f,v in enumerate(p,1):
            color = '#73e6ce' if 8<=f<=12 else '#ffbd78' if 13<=f<=30 else '#7897b1'
            h = 116*v/(max(p) or 1)
            html += f'<rect x="{20*f-18}" y="{120-h}" width="16" height="{h}" fill="{color}"><title>{f} Hz · {v:.3g} µV²/Hz</title></rect>'
            if f in (1,5,10,15,20,25,30,35,40):
                html += f'<text x="{20*f-10}" y="144" fill="white" text-anchor="middle">{f}</text>'
        html += '</svg></section>'
    html += '<details open><summary>实验笔记</summary>先预测增大噪声会怎样，再用 --noise 30 重跑。比较峰值和频带占比，看看它们何时给出不同信息。比例分母为 1–40 Hz 总功率。50 Hz 在分析范围之外，未做时域陷波。50% 是演示阈值，没有心理状态含义。</details>'
    path = Path.cwd()/'relink_spectrum.html'
    path.write_text(html,encoding='utf8')
    print(path)
    if not args.no_open:
        webbrowser.open(path.as_uri())

if __name__=='__main__':
    main()

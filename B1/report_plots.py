"""Export report figures from existing B1 results, without training or tuning.
Run from repo root: python -m B1.report_plots --train-root PATH_TO_TRAIN
The optional train root enables a real waveform/Log-STE illustration.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VOWELS = ('a', 'e', 'i', 'o', 'u')
N_FFT = (512, 1024, 2048)
VARIANTS = ('raw', 'l2', 'preemphasis', 'preemphasis_l2')
NAMES = ('Raw FFT', 'FFT + L2', 'FFT + Pre-emphasis', 'FFT + Pre-emphasis + L2')
LABELS = [f'/{v}/' for v in VOWELS]


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run the corresponding B1 experiment first.')
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty CSV: {path}')
    return rows


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', name)


def annotate(ax, bars, fmt='%.2f%%'):
    ax.bar_label(bars, fmt=fmt, padding=3, fontsize=9)


def percent_axis(ax):
    ax.set_ylim(0, 113)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel('Accuracy (%)')
    ax.grid(axis='y', alpha=.22)
    ax.set_axisbelow(True)


def get_predictions(path, n_fft):
    rows = [r for r in read_csv(path) if int(r['n_fft']) == n_fft]
    if len(rows) != 70 or len({r['file'] for r in rows}) != 70:
        raise ValueError(f'Expected 70 distinct TEST files for FFT {n_fft}: {path}')
    if any(r['true_label'] not in VOWELS or r['predicted_label'] not in VOWELS for r in rows):
        raise ValueError(f'Unknown label in {path}')
    if len({r['speaker'] for r in rows}) != 14:
        raise ValueError(f'Expected 14 TEST speakers: {path}')
    if any(sum(r['true_label'] == v for r in rows) != 14 for v in VOWELS):
        raise ValueError(f'Expected 14 recordings per vowel: {path}')
    return rows


def confusion(rows):
    cm = np.zeros((5, 5), dtype=int)
    for r in rows:
        cm[VOWELS.index(r['true_label']), VOWELS.index(r['predicted_label'])] += 1
    return cm


def metrics(cm):
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    p = np.divide(tp, predicted, out=np.zeros(5), where=predicted != 0)
    r = np.divide(tp, support, out=np.zeros(5), where=support != 0)
    f = np.divide(2*p*r, p+r, out=np.zeros(5), where=(p+r) != 0)
    return p, r, f, support


def run(results, out, train_root=None):
    results, out = Path(results), Path(out)
    baseline = results / 'testing'
    improved = results / 'improved_fft' / 'testing'
    cv = results / 'validation'
    # Load source CSVs rather than hard-coding accuracy or inventing fold values.
    def accuracy_table(directory):
        rows = read_csv(directory / 'accuracy_summary.csv')
        if len(rows) != 3 or {int(r['n_fft']) for r in rows} != set(N_FFT):
            raise ValueError(f'Expected three FFT configurations: {directory}')
        table = {int(r['n_fft']): 100*int(r['correct'])/int(r['total']) for r in rows}
        if any(int(r['total']) != 70 for r in rows):
            raise ValueError(f'Expected 70 TEST files: {directory}')
        return table
    bacc, iacc = accuracy_table(baseline), accuracy_table(improved)
    cvs = {(r['variant'], int(r['n_fft'])): float(r['accuracy_pct'])
           for r in read_csv(cv / 'validation_summary.csv')}
    folds = {(r['variant'], int(r['n_fft']), int(r['fold'])): float(r['accuracy_pct'])
             for r in read_csv(cv / 'validation_folds.csv')}
    for v in VARIANTS:
        for n in N_FFT:
            if (v,n) not in cvs or any((v,n,k) not in folds for k in range(1,5)):
                raise ValueError('Missing CV configuration or fold')
    # 512 was selected by TRAIN CV in the existing improved experiment.
    bp = get_predictions(baseline / 'predictions.csv', 512)
    ip = get_predictions(improved / 'predictions.csv', 512)
    if {(r['file'],r['true_label']) for r in bp} != {(r['file'],r['true_label']) for r in ip}:
        raise ValueError('Baseline and improved predictions use different test recordings')
    bcm, icm = confusion(bp), confusion(ip)
    if not np.isclose(100*np.trace(bcm)/bcm.sum(), bacc[512]) or not np.isclose(100*np.trace(icm)/icm.sum(), iacc[512]):
        raise ValueError('Prediction CSV and accuracy summary disagree')
    audit = read_csv(results / 'preprocessing' / 'train_audit.csv')
    if len(audit) != 140 or len({r['speaker'] for r in audit}) != 28:
        raise ValueError('Expected TRAIN audit: 140 files / 28 speakers')
    if any(r['status'] == 'ERROR' for r in audit):
        raise ValueError('TRAIN audit contains errors; inspect before plotting')
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    annotate(ax, ax.bar(x-.18, [bacc[n] for n in N_FFT], .36, label='Baseline'))
    annotate(ax, ax.bar(x+.18, [iacc[n] for n in N_FFT], .36, label='Improved FFT'))
    ax.set(xticks=x, xticklabels=N_FFT, xlabel='N_FFT', title='TEST recognition accuracy by FFT size (70 WAVs)')
    percent_axis(ax); ax.legend(loc='lower center'); save(fig,out,'01_accuracy_comparison.png')

    fig, ax = plt.subplots(figsize=(10,5))
    x = np.arange(4)
    for j,n in enumerate(N_FFT):
        annotate(ax, ax.bar(x+(j-1)*.25,[cvs[v,n] for v in VARIANTS],.25,label=str(n)))
    ax.set(xticks=x, xticklabels=['Raw FFT','L2','Pre-emphasis','Pre-emphasis\n+ L2'], title='TRAIN-only 4-fold cross-validation (140 WAVs)')
    percent_axis(ax); ax.legend(title='N_FFT',loc='lower center',ncol=3); save(fig,out,'02_cv_methods.png')

    fig, ax = plt.subplots(figsize=(8,5))
    for v,name in zip(VARIANTS,NAMES):
        ax.plot(range(1,5),[folds[v,512,k] for k in range(1,5)],marker='o',label=name)
    ax.set(xticks=range(1,5), xlabel='Held-out speaker fold (7 speakers each)',title='Validation accuracy by fold | N_FFT=512')
    percent_axis(ax); ax.legend(loc='lower center',fontsize=9); save(fig,out,'03_cv_folds.png')

    fig, ax = plt.subplots(figsize=(9,5))
    x = np.arange(5)
    b = 100*np.diag(bcm)/bcm.sum(axis=1); i = 100*np.diag(icm)/icm.sum(axis=1)
    annotate(ax,ax.bar(x-.18,b,.36,label='Baseline'))
    annotate(ax,ax.bar(x+.18,i,.36,label='Improved FFT'))
    ax.set(xticks=x,xticklabels=LABELS,xlabel='True vowel',title='Per-vowel TEST recall (14 WAVs per class) | N_FFT=512')
    percent_axis(ax); ax.legend(loc='lower center'); save(fig,out,'04_per_vowel_accuracy.png')

    p,r,f,s = metrics(icm)
    fig,ax = plt.subplots(figsize=(10,5))
    for j,(name,vals) in enumerate(zip(('Precision','Recall','F1-score'),(p,r,f))):
        annotate(ax,ax.bar(x+(j-1)*.25,100*vals,.25,label=name),fmt='%.1f%%')
    ax.set(xticks=x,xticklabels=LABELS,title='Improved FFT: classification metrics | N_FFT=512')
    percent_axis(ax); ax.set_ylabel('Score (%)'); ax.legend(loc='lower center',ncol=3)
    save(fig,out,'05_classification_metrics.png')
    rows=[]
    for name,cm in [('baseline',bcm),('improved',icm)]:
        p,r,f,s=metrics(cm)
        for j,v in enumerate(VOWELS):
            rows.append(dict(model=name,label=v,precision_pct=100*p[j],recall_pct=100*r[j],f1_pct=100*f[j],support=int(s[j])))
        rows.append(dict(model=name,label='macro_avg',precision_pct=100*p.mean(),recall_pct=100*r.mean(),f1_pct=100*f.mean(),support=int(s.sum())))
    write_csv(out/'classification_metrics.csv',rows)

    fig,ax=plt.subplots(figsize=(9,5))
    durations=[]; stable=[]
    for v in VOWELS:
        ar=[r for r in audit if r['vowel']==v]
        if len(ar)!=28: raise ValueError(f'Expected 28 TRAIN WAVs for {v}')
        durations.append([1000*(float(r['speech_end_s'])-float(r['speech_start_s'])) for r in ar])
        stable.append([1000*(float(r['stable_end_s'])-float(r['stable_start_s'])) for r in ar])
    x=np.arange(1,6)
    b1=ax.boxplot(durations,positions=x-.18,widths=.3,patch_artist=True,manage_ticks=False)
    b2=ax.boxplot(stable,positions=x+.18,widths=.3,patch_artist=True,manage_ticks=False)
    colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
    for b,c in [(b1,colors[0]),(b2,colors[1])]:
        for patch in b['boxes']: patch.set_facecolor(c); patch.set_alpha(.65)
    ax.set(xticks=x,xticklabels=LABELS,ylabel='Duration (ms)',xlabel='Vowel',title='TRAIN speech and middle-third durations (140 WAVs)')
    ax.legend([b1['boxes'][0],b2['boxes'][0]],['Speech','Stable middle third']); ax.grid(axis='y',alpha=.22)
    save(fig,out,'06_speech_duration.png')

    # True-class margin = nearest incorrect-class distance minus true-class distance.
    # Positive means true class is closer; negative means a misclassification; zero is a tie.
    fig,ax=plt.subplots(figsize=(9,5))
    margins=[]; margin_rows=[]
    for j,v in enumerate(VOWELS):
        vals=[]
        for r in ip:
            if r['true_label']!=v: continue
            ds={w:float(r[f'distance_{w}']) for w in VOWELS}
            if not np.isfinite(list(ds.values())).all(): raise ValueError('Invalid distance in predictions')
            other=min(ds[w] for w in VOWELS if w!=v)
            m=other-ds[v]; vals.append(m)
            margin_rows.append(dict(file=r['file'],true_label=v,predicted_label=r['predicted_label'],true_distance=ds[v],nearest_wrong_distance=other,margin=m))
            ax.scatter(j, m, c=colors[0] if r['predicted_label']==v else colors[1],alpha=.7,s=30)
        margins.append(vals)
    ax.boxplot(margins,positions=np.arange(5),widths=.45,showfliers=False,manage_ticks=False)
    ax.axhline(0,color='black',linestyle='--',linewidth=1,label='Tie (margin = 0)')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([],[],marker='o',linestyle='',color=colors[0],label='Correct'),Line2D([],[],marker='o',linestyle='',color=colors[1],label='Wrong'),Line2D([],[],color='black',linestyle='--',label='Tie')])
    ax.set(xticks=np.arange(5),xticklabels=LABELS,ylabel='Nearest wrong-class distance - true-class distance',title='Improved FFT: true-class Euclidean margin | N_FFT=512')
    ax.grid(axis='y',alpha=.22); save(fig,out,'07_euclidean_margin.png')
    write_csv(out/'euclidean_margins.csv',margin_rows)

    if train_root is not None:
        from B1.preprocessing import preprocess_vowel
        from common.silence_removal import read_wav_file
        path=Path(train_root)/'01MDA'/'a.wav'
        if not path.is_file(): raise FileNotFoundError(path)
        data=preprocess_vowel(path)
        seg=data['segmentation']; fs,audio=read_wav_file(path)
        start,end=data['speech_bounds']; left,right=data['stable_bounds']
        fig,(ax,ax2)=plt.subplots(2,1,figsize=(10,6.4),sharex=True)
        ax.plot(np.arange(len(audio))/fs,audio,linewidth=.7,label='Input waveform')
        ax.axvspan(start,end,alpha=.16,color=colors[0],label='Speech')
        ax.axvspan(left,right,alpha=.35,color=colors[1],label='Stable middle third')
        ax.set_ylabel('Amplitude'); ax.legend(loc='upper right',fontsize=9)
        ax.set_title(f'{path.parent.name}/{path.name} | Speech {start:.3f}-{end:.3f} s | Stable {left:.3f}-{right:.3f} s')
        ax2.plot(seg.frame_start_samples/fs,seg.log_ste_db,label='Log-STE',linewidth=1.3)
        ax2.axhline(seg.threshold_db,linestyle='--',color=colors[1],label=f'Otsu threshold: {seg.threshold_db:.2f} dB')
        ax2.axvspan(start,end,alpha=.16,color=colors[0]); ax2.axvspan(left,right,alpha=.35,color=colors[1])
        ax2.set(xlabel='Time (s)',ylabel='Log-STE (dB)'); ax2.legend(loc='best',fontsize=9); ax2.grid(alpha=.2)
        save(fig,out,'08_preprocessing_example.png')
    else:
        print('Skipped waveform: pass --train-root to export figure 08.')
    print('Output:',out.resolve())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=ROOT/'B1/results')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'B1/results/report_plots')
    parser.add_argument('--train-root',type=Path,default=None)
    args=parser.parse_args()
    run(args.results_dir,args.output_dir,args.train_root)


if __name__=='__main__':
    main()

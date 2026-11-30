"""Pair completed Bench episodes and render labelled side-by-side MP4s (CPU only).
Example: python compare_bench_videos.py --left RUN_A --right RUN_B --output OUT
Run names are resolved against --root. Re-run the same command to add new episodes.
"""
from __future__ import annotations
import argparse, concurrent.futures, csv, datetime, html, json, pathlib, shutil, subprocess, tempfile

DEFAULT_ROOT='/home/yizhong/project/yh/FLUX/collision_avoidance_bench'

def index_run(root):
    rows={}
    for path in sorted(root.rglob('metric.csv')):
        if any('smoke' in part.lower() for part in path.relative_to(root).parts):continue
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                episode=int(row['episode'])
                if episode in rows:raise ValueError(f'Duplicate episode {episode} under {root}; select a single model subdirectory')
                rows[episode]=(row,path.parent/f'fps_{episode}.mp4')
    return rows

def probe(path):
    raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height:format=duration','-of','json',str(path)],text=True,stderr=subprocess.PIPE)
    info=json.loads(raw);duration=float(info['format']['duration']);assert info['streams'] and duration>0
    return duration

def signature(path):
    s=path.stat();return [str(path.resolve()),s.st_size,s.st_mtime_ns]

def metric_text(label,row):
    def value(key):
        try:return f'{float(row[key]):.2f}'
        except (KeyError,ValueError):return '?'
    return f'{label}\nSuccess: {value("success")}  Collision: {value("collision")}  SPL: {value("spl")}  Time: {value("time_to_goal")}s'

def render(pair,args):
    episode,left,right=pair;target=args.output/f'episode_{episode:03d}.mp4';sidecar=target.with_suffix('.json')
    da,db=probe(left[1]),probe(right[1]);duration=max(da,db)
    identity=dict(left=signature(left[1]),right=signature(right[1]),left_metrics=left[0],right_metrics=right[0],labels=[args.left_label,args.right_label],size=[args.width,args.height],fps=args.fps,version=2)
    if target.exists() and sidecar.exists() and json.loads(sidecar.read_text()).get('identity')==identity:
        return dict(episode=episode,status='cached',file=target.name,left_duration_s=da,right_duration_s=db,left=left[0],right=right[0])
    with tempfile.TemporaryDirectory(prefix='benchcompare_') as tmp:
        tmp=pathlib.Path(tmp)
        for name,label,row in [('a',args.left_label,left[0]),('b',args.right_label,right[0])]:
            (tmp/(name+'.txt')).write_text(metric_text(label,row))
        graphs=[]
        for i,name,d in [(0,'a',da),(1,'b',db)]:
            graphs.append(f'[{i}:v]setpts=PTS-STARTPTS,scale={args.width}:{args.height}:force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:{args.height}:0:(oh-ih)/2,setsar=1,fps={args.fps},tpad=stop_mode=clone:stop_duration={duration},trim=duration={duration},pad=iw:ih+70:0:70:color=0x17202b,drawtext=textfile={tmp/name}.txt:expansion=none:fontcolor=white:fontsize=16:x=12:y=9,drawtext=text=ENDED - final frame:expansion=none:fontcolor=yellow:fontsize=16:x=12:y=h-28:enable=gte(t\\,{d})[{name}]')
        graphs.append('[a][b]hstack=inputs=2[v]')
        temporary=args.output/f'.episode_{episode:03d}.tmp.mp4'
        cmd=['ffmpeg','-nostdin','-y','-v','error','-threads','2','-i',str(left[1]),'-threads','2','-i',str(right[1]),'-filter_complex_threads','1','-filter_complex',';'.join(graphs),'-map','[v]','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)]
        try:subprocess.run(cmd,check=True,capture_output=True,text=True);probe(temporary);temporary.replace(target)
        except subprocess.CalledProcessError as exc:
            temporary.unlink(missing_ok=True);raise RuntimeError(exc.stderr[-2000:]) from exc
        sidecar.write_text(json.dumps(dict(identity=identity),indent=2))
    return dict(episode=episode,status='rendered',file=target.name,left_duration_s=da,right_duration_s=db,left=left[0],right=right[0])

def publish(args,report):
    report['episodes'].sort(key=lambda x:x['episode'])
    tmp=args.output/'summary.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(args.output/'summary.json')
    body=''.join(f'<section><h3>Episode {r["episode"]}</h3><video controls preload="none" src="{r["file"]}"></video><p><a href="{r["file"]}" download>下载 MP4</a></p></section>' for r in report['episodes'])
    title=html.escape(args.left_label+' vs '+args.right_label)
    text=f'''<!doctype html><meta charset="utf-8"><title>{title}</title><style>body{{font:16px system-ui;margin:24px;background:#f4f6f8}}video{{width:100%;max-width:1600px}}section{{margin:30px 0}}pre{{white-space:pre-wrap}}</style><h1>{title}</h1><p>按 episode ID 配对，从各自视频起点同步播放；不是严格仿真时钟对齐。较短一侧结束后冻结最后一帧，并显示 ENDED。无音轨。</p><p>已生成 {len(report['episodes'])} 集；状态：{report['status']}。<a href="summary.json">完整清单／缺失记录</a></p>{body}'''
    tmp=args.output/'index.tmp';tmp.write_text(text);tmp.replace(args.output/'index.html')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default=DEFAULT_ROOT);p.add_argument('--left',required=True);p.add_argument('--right',required=True);p.add_argument('--output');p.add_argument('--left-label');p.add_argument('--right-label');p.add_argument('--episodes',help='Comma-separated IDs');p.add_argument('--limit',type=int);p.add_argument('--workers',type=int,default=2);p.add_argument('--width',type=int,default=960);p.add_argument('--height',type=int,default=540);p.add_argument('--fps',type=int,default=20);args=p.parse_args()
    if min(args.workers,args.width,args.height,args.fps)<1 or args.width%2 or args.height%2:p.error('Positive settings and even dimensions required')
    for tool in ('ffmpeg','ffprobe'):
        if not shutil.which(tool):p.error(f'{tool} is required')
    def resolve(x):
        path=pathlib.Path(x).expanduser();return path.resolve() if path.is_absolute() else (pathlib.Path(args.root)/path).resolve()
    args.left=resolve(args.left);args.right=resolve(args.right);args.left_label=args.left_label or args.left.name;args.right_label=args.right_label or args.right.name
    for path in (args.left,args.right):
        if not path.is_dir():p.error(f'Run not found: {path}')
    args.output=pathlib.Path(args.output).resolve() if args.output else pathlib.Path(args.root)/'comparisons'/('compare_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    args.output.mkdir(parents=True,exist_ok=True)
    left,right=index_run(args.left),index_run(args.right)
    ids=sorted(set(left)&set(right));requested=set(map(int,args.episodes.split(','))) if args.episodes else None
    if requested is not None:ids=[i for i in ids if i in requested]
    if args.limit is not None:ids=ids[:args.limit]
    report=dict(status='running',left=str(args.left),right=str(args.right),only_left=sorted(set(left)-set(right)),only_right=sorted(set(right)-set(left)),unavailable_requested=sorted(requested-set(ids)) if requested is not None else [],episodes=[],errors=[])
    publish(args,report)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(render,(i,left[i],right[i]),args):i for i in ids}
        for future in concurrent.futures.as_completed(futures):
            i=futures[future]
            try:report['episodes'].append(future.result());print('DONE',i,flush=True)
            except Exception as exc:report['errors'].append(dict(episode=i,error=str(exc)));print('SKIP/ERROR',i,str(exc),flush=True)
            publish(args,report)
    report['status']='complete' if ids and not report['errors'] else 'partial_or_empty';publish(args,report);print(args.output/'index.html',flush=True)
if __name__=='__main__':main()

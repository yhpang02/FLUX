"""Sequential pinned evaluation suite with owned-process cleanup."""
import json, os, pathlib, signal, subprocess, sys, time
import requests

spec=json.loads(pathlib.Path(sys.argv[1]).read_text());root=pathlib.Path(spec['output']);server=None

def stop_server():
    global server
    if server is not None and server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try:server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid,signal.SIGKILL);server.wait()
    server=None

def interrupted(*_):raise KeyboardInterrupt()
signal.signal(signal.SIGTERM,interrupted)
signal.signal(signal.SIGINT,interrupted)
state={'status':'running','models':{}}
def save(): (root/'suite_state.json').write_text(json.dumps(state,indent=2))
try:
    for model in spec['models']:
        name=model['name'];out=root/name;state['active']=name;save()
        with (out/'server.log').open('w') as stream:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(spec.get('model_gpu',0)),PYTHONPATH=spec['repo'])
            server=subprocess.Popen(model['command'],cwd=spec['repo'],env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            for _ in range(120):
                if server.poll() is not None:raise RuntimeError(name+' server exited')
                try:
                    r=requests.post(f"http://127.0.0.1:{spec['port']}/navigator_reset",json={'batch_size':1,'stop_threshold':-3.,'intrinsic':[[465.602875,0,320],[0,465.602875,180],[0,0,1]]},timeout=30)
                    r.raise_for_status();break
                except requests.ConnectionError:time.sleep(2)
            else:raise RuntimeError('Server readiness timeout')
            (out/'reset_response.json').write_text(r.text)
            state['models'][name]='running';save()
            with (out/'progress.log').open('w') as log:
                subprocess.run([sys.executable,spec['runner'],'--container',spec['container'],'--port',str(spec['port']),'--output',str(out),'--episodes',str(spec.get('episode_count',100)),'--batch-size',str(spec.get('batch_size',10)),'--evaluator',spec.get('evaluator','eval_socialnav_wheeled.py'),'--sim-gpu',str(spec.get('sim_gpu',1)),'--scene-dir',spec.get('scene_dir','/mnt/data8t/yizhong/datasets/DynBench/isaacsim_scene')],stdout=log,stderr=subprocess.STDOUT,check=True)
        stop_server();state['models'][name]='complete';save()
    state['status']='complete';save()
except BaseException as exc:
    state['status']='failed';state['error']=repr(exc);save();raise
finally:
    stop_server()
    # This container is dedicated to this suite; stopping it also reaps any
    # simulator left behind when docker exec or the batch runner fails.
    subprocess.run(['docker','stop','-t','15',spec['container']],check=False)

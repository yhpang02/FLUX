"""Poll remote prediction JSON and atomically publish local trajectory galleries."""

import argparse
import fcntl
import html
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from plot_pedestrian_predictions import render


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def fetch(host, run, done):
    code = "from pathlib import Path\nimport json\n"
    code += f'root=Path({run!r})/"pedestrian_diagnostics"\ndone=set({done!r})\n'
    code += """records=[]
try:
 before=json.loads((root/'before.json').read_text())
except (FileNotFoundError,json.JSONDecodeError):
 print(json.dumps({'before':None,'records':[]}));raise SystemExit(0)
for path in sorted(root.glob('step_*.json')):
 if path.stem in done:continue
 try:
  data=json.loads(path.read_text())
 except (FileNotFoundError,json.JSONDecodeError):continue
 records.append({'name':path.stem,'data':data})
print(json.dumps({'before':before,'records':records}))
"""
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "python3 -"],
        input=code,
        text=True,
        capture_output=True,
        timeout=45,
        check=True,
    )
    return json.loads(result.stdout)


def publish(output, directory, state, run):
    relative = directory.relative_to(output).as_posix()
    page = (directory / "index.html").read_text()
    page = page.replace('src="sample_', f'src="{relative}/sample_')
    page = page.replace('href="sample_', f'href="{relative}/sample_')
    history_relative = directory.parent.relative_to(output).as_posix() + "/rgb_history/"
    page = page.replace('src="../rgb_history/', f'src="{history_relative}')
    page = page.replace('href="../rgb_history/', f'href="{history_relative}')
    page = page.replace('src="rgb_history/', f'src="{relative}/rgb_history/')
    page = page.replace('href="rgb_history/', f'href="{relative}/rgb_history/')
    stamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    history = " · ".join(
        f'<a href="runs/{html.escape(Path(run).name)}/{name}/index.html">{name}</a>'
        for name in sorted(state["done"])[-12:]
    )
    sampling = (
        "随机验证案例：每个模型快照换一批"
        if state.get("mode") == "random"
        else "固定验证案例"
    )
    banner = f"""<div data-live-pedestrian="true" style="background:#dcefe3;padding:14px;border-radius:8px">
<b>自动更新：当前位置 + 未来增量模型</b> · 更新时间 {stamp}<br>
{sampling}。本地每 30 秒检查；这是最新已完成快照。
<button onclick="window.pedRefresh=!window.pedRefresh;this.textContent=window.pedRefresh?'暂停自动刷新':'恢复自动刷新'">暂停自动刷新</button>
<details><summary>历史快照</summary>{history}</details></div>
<script>window.pedRefresh=true;
setInterval(()=>{{if(window.pedRefresh){{sessionStorage.setItem('ped-scroll',String(window.scrollY));location.reload();}}}},30000);
window.addEventListener('load',()=>window.scrollTo(0,Number(sessionStorage.getItem('ped-scroll')||0)));
</script>"""
    page = page.replace("<h1>", banner + "<h1>", 1)
    atomic_text(output / "index.html", page)
    atomic_text(output / "summary.json", (directory / "summary.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval < 1:
        raise ValueError("interval must be at least one second")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".watcher.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atomic_text(output / "watcher.pid", str(os.getpid()))
    state_path = output / "watcher_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state.get("run") != args.run:
        state = {"run": args.run, "host": args.host, "done": []}
    old_page = output / "index.html"
    backup = output / "previous_snapshot.html"
    if (
        old_page.exists()
        and "data-live-pedestrian" not in old_page.read_text()
        and not backup.exists()
    ):
        shutil.copyfile(old_page, backup)
    while True:
        try:
            payload = fetch(args.host, args.run, state["done"])
            for record in payload["records"]:
                directory = output / "runs" / Path(args.run).name / record["name"]
                directory.mkdir(parents=True, exist_ok=True)
                atomic_text(directory / "before.json", json.dumps(payload["before"]))
                atomic_text(directory / "after.json", json.dumps(record["data"]))
                render(directory / "before.json", directory / "after.json", directory)
                state["done"].append(record["name"])
                state["latest_step"] = record["data"]["step"]
                publish(output, directory, state, args.run)
                print(
                    f"PUBLISHED step={state['latest_step']} {output / 'index.html'}",
                    flush=True,
                )
            state["error"] = None
        except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
            state["error"] = str(error)
            print(f"RETRY {error}", flush=True)
            if args.once:
                raise
        state["last_check"] = datetime.now(timezone.utc).isoformat()
        atomic_text(state_path, json.dumps(state, indent=2))
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()

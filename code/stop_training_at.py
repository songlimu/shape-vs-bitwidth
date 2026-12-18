"""定时停止训练：等到明天 06:55，精确杀训练进程（en_run.py + train.py），释放显卡。

只杀命令行含 en_run.py 或 train.py 的 python，不动自己（stop_training_at.py）
和其他 python 任务。3M LR 标定预计 08:23 完成，但用户 7 点要用电脑，06:55 提前停。
"""
import subprocess
import time
from datetime import datetime, timedelta


def kill_training():
    # 精确杀：只杀命令行含 en_run.py 或 train.py 的 python
    ps = (
        "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
        "Where-Object { $_.CommandLine -match 'en_run.py|train.py' } | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True)


def main():
    target = datetime.now().replace(hour=6, minute=55, second=0, microsecond=0)
    if target <= datetime.now():
        target += timedelta(days=1)
    print(f"将在 {target} 停止训练，释放显卡", flush=True)

    while datetime.now() < target:
        time.sleep(30)

    kill_training()
    print("已停止训练（en_run.py + train.py），显卡已释放", flush=True)


if __name__ == "__main__":
    main()

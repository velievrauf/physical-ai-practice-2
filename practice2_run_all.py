"""Последовательный запуск всех экспериментов Практики 2 с возможностью возобновления.

Каждый эксперимент запускается в отдельном процессе (train, затем eval), чтобы
между запусками освобождалась память GPU. Если файл результатов уже существует,
соответствующая стадия пропускается.

Вывод обучения пишется в logs/<эксперимент>/console_<стадия>.log, а в консоль
Colab выводятся только компактные строки прогресса (итерация и mean_reward),
чтобы не перегружать вывод ячейки тысячами строк.

Пример:
    python practice2_run_all.py --experiments baseline scale box_target_strong qpos_strong no_floor_strong
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

EXPERIMENT_NAMES = [
    "baseline",
    "scale",
    "box_target_strong",
    "qpos_strong",
    "no_floor_strong",
    "smoke",
]

LOGS_DIR = os.environ.get("P2_LOGS_DIR", "logs")
RESULTS_DIR = os.environ.get("P2_RESULTS_DIR", "results")

SLEEP_SEC = 5.0


def _read_new(log_path: str, pos: int) -> tuple[str, int]:
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(pos)
            chunk = f.read()
            return chunk, f.tell()
    except FileNotFoundError:
        return "", pos


def _tail(log_path: str, n_lines: int = 40) -> str:
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-n_lines:])
    except FileNotFoundError:
        return ""


def run_stage(exp_name: str, stage: str, episodes: int = 10) -> None:
    cmd = [
        sys.executable,
        "-u",
        "practice2_experiments.py",
        "--experiment",
        exp_name,
        "--stage",
        stage,
        "--episodes",
        str(episodes),
    ]
    log_dir = os.path.join(LOGS_DIR, exp_name)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"console_{stage}.log")

    print("\n" + "#" * 78, flush=True)
    print(f"# ЗАПУСК: {' '.join(cmd)}", flush=True)
    print(f"# Лог: {log_path}", flush=True)
    print("#" * 78, flush=True)

    started = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        lf.write(f"CMD: {' '.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

        pos = 0
        last_summary = ""
        last_print = 0.0
        while proc.poll() is None:
            time.sleep(SLEEP_SEC)
            chunk, pos = _read_new(log_path, pos)
            if stage == "train" and chunk:
                its = re.findall(r"Learning iteration (\d+)/(\d+)", chunk)
                mrs = re.findall(r"Mean reward:\s+([-+]?\d*\.?\d+)", chunk)
                if its:
                    it_done, it_total = its[-1]
                    mr = mrs[-1] if mrs else "?"
                    summary = f"[{exp_name}/train] итерация {it_done}/{it_total}, mean_reward={mr}"
                    now = time.time()
                    if summary != last_summary and (now - last_print >= SLEEP_SEC):
                        print(summary, flush=True)
                        last_summary = summary
                        last_print = now

        rc = proc.wait()

    elapsed = time.time() - started
    print(
        f"\n[run_all] {exp_name} / {stage}: код возврата {rc}, "
        f"время {elapsed:.1f} с ({elapsed / 60:.1f} мин)",
        flush=True,
    )

    if rc != 0:
        print(f"--- хвост лога {log_path} ---", flush=True)
        print(_tail(log_path, 80), flush=True)
        raise SystemExit(f"Стадия {stage} эксперимента {exp_name} завершилась с ошибкой {rc}")

    if stage == "eval":
        print(_tail(log_path, 25), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск всех экспериментов Практики 2")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["baseline", "scale", "box_target_strong", "qpos_strong", "no_floor_strong"],
        choices=sorted(EXPERIMENT_NAMES),
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--force", action="store_true", help="Перезапускать даже при наличии результатов")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    for exp_name in args.experiments:
        train_json = os.path.join(RESULTS_DIR, f"{exp_name}_train.json")
        eval_json = os.path.join(RESULTS_DIR, f"{exp_name}_eval.json")

        if args.force or not os.path.exists(train_json):
            run_stage(exp_name, "train", args.episodes)
        else:
            print(f"[run_all] {exp_name}: train уже готов, пропускаем", flush=True)

        if args.force or not os.path.exists(eval_json):
            run_stage(exp_name, "eval", args.episodes)
        else:
            print(f"[run_all] {exp_name}: eval уже готов, пропускаем", flush=True)

    print("\n[run_all] Все эксперименты завершены.", flush=True)


if __name__ == "__main__":
    main()

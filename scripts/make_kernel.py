"""Write a Kaggle kernel folder from one of the common scripts plus a run queue, then push it.

Example:
  python scripts/make_kernel.py --script train_cpt --slug urdu-qwen-03-cpt-ablation-a \
      --queue '[{"name": "A1_u100", "urdu_share": 1.0, "tokens": 20000000}]' \
      --kernels eshashabbir2004/urdu-qwen-01-data-prep --gpu --push

Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
"""

import argparse
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER = "eshashabbir2004"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True, choices=["train_cpt", "train_sft", "eval_lm"])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--queue", default="[]", help="JSON list of run configs (train scripts)")
    ap.add_argument("--args", default="{}", help="JSON dict of default args (eval_lm)")
    ap.add_argument("--kernels", nargs="*", default=[], help="kernel outputs to attach as inputs")
    ap.add_argument("--datasets", nargs="*", default=[f"{USER}/urdu-qwen-assets"])
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()

    src = open(os.path.join(ROOT, "notebooks", "common", f"{a.script}.py"), encoding="utf-8").read()
    if a.script == "eval_lm":
        assert "DEFAULT_ARGS = {}" in src
        src = src.replace("DEFAULT_ARGS = {}", "DEFAULT_ARGS = " + repr(json.loads(a.args)), 1)
    else:
        assert "QUEUE = []" in src
        src = src.replace("QUEUE = []", "QUEUE = " + repr(json.loads(a.queue)), 1)  # Python literal, not JSON

    folder = os.path.join(ROOT, "notebooks", a.slug)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"{a.script}.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    meta = {
        "id": f"{USER}/{a.slug}", "title": a.slug, "code_file": f"{a.script}.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true" if a.gpu else "false",
        "enable_tpu": "false", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4" if a.gpu else "",
        "dataset_sources": a.datasets, "competition_sources": [], "kernel_sources": a.kernels, "model_sources": [],
    }
    with open(os.path.join(folder, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("wrote", folder)
    if a.push:
        cmd = ["kaggle", "kernels", "push", "-p", folder]
        if a.gpu:
            cmd += ["--accelerator", "NvidiaTeslaT4"]
        print(subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    main()

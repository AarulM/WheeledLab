#!/usr/bin/env python3
"""
Helper to set load_run="<run_name>" for a specific stage class in rss_cfgs.py.
Usage: python set_load_run.py <STAGE_CLASS> <RUN_NAME>
"""
import sys
import re

CFG_FILE = "source/wheeledlab_rl/wheeledlab_rl/configs/runs/rss_cfgs.py"

if len(sys.argv) != 3:
    print("Usage: python set_load_run.py <STAGE_CLASS> <RUN_NAME>")
    sys.exit(1)

stage_class = sys.argv[1]
run_name = sys.argv[2]

with open(CFG_FILE, "r") as f:
    content = f.read()

# Find the class block and update its load_run line
pattern = r'(class ' + re.escape(stage_class) + r'\(RslRlRunConfig\):.*?load_run=)[^,\n]*'
replacement = r'\g<1>"' + run_name + '"'
new_content, n_subs = re.subn(pattern, replacement, content, count=1, flags=re.DOTALL)

if n_subs == 0:
    print(f"[ERROR] Could not find load_run in {stage_class}")
    sys.exit(1)

with open(CFG_FILE, "w") as f:
    f.write(new_content)

print(f"[set_load_run] {stage_class}.load_run = \"{run_name}\"")


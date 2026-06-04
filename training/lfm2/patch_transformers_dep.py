#!/usr/bin/env python3
import os

path = os.path.expanduser(
    "~/.local/lib/python3.12/site-packages/transformers/dependency_versions_table.py"
)
content = open(path).read()

# Relax the huggingface-hub upper bound so it works with hf_hub>=1.0
old = '"huggingface-hub": "huggingface-hub>=0.34.0,<1.0"'
new = '"huggingface-hub": "huggingface-hub>=0.34.0"'

if old in content:
    content = content.replace(old, new)
    open(path, "w").write(content)
    print("PATCHED: relaxed huggingface-hub constraint in transformers 4.57.6")
else:
    print("Already patched or pattern not found — checking current value:")
    import re
    m = re.search(r'"huggingface-hub": "[^"]*"', content)
    if m:
        print("  Current:", m.group(0))
    else:
        print("  Not found")

"""model_strengths.py FOLDER: criterion and smoothing strengths of the models both programs trained on the same tables.

Equal strengths with different intervals point to the covariance, different ones to another optimum of the search.
"""
import glob
import json
import math
import os
import sys


def find(node, path=""):
    """Every criterion and list of strengths in a model file; a part of it may be JSON inside a string."""
    if isinstance(node, str) and node[:1] in "{[" and len(node) > 2:
        try:
            node = json.loads(node)
        except ValueError:
            return
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "reml_score" and isinstance(value, (int, float)):
                yield path + key, "%.9g" % value
            elif key == "lambdas":
                numbers = value.get("data", []) if isinstance(value, dict) else value
                if isinstance(numbers, list) and all(isinstance(v, (int, float)) for v in numbers):
                    yield path + "log " + key, " ".join("%.3f" % math.log(v) if v > 0 else str(v) for v in numbers)
            else:
                yield from find(value, path + key + ".")
    elif isinstance(node, list) and not (node and isinstance(node[0], (int, float))):
        for i, value in enumerate(node):
            yield from find(value, path + "%d." % i)


for table in ["64-%d" % seed for seed in range(6)] + ["500-0", "500-1"]:
    for path in sorted(glob.glob("%s/%s-*/model.json" % (sys.argv[1], table))):
        print("==", os.path.basename(os.path.dirname(path)))
        seen = set()
        for name, value in find(json.load(open(path))):
            if (name.rsplit(".", 1)[-1], value) not in seen:
                seen.add((name.rsplit(".", 1)[-1], value))
                print("  %-60s %s" % (name[-60:], value))

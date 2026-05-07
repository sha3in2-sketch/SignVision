# list_files.py
import os
def walk(root, maxdepth=3):
    for dirpath, dirs, files in os.walk(root):
        depth = dirpath[len(root):].count(os.sep)
        if depth >= maxdepth:
            # don't descend further
            dirs[:] = []
        indent = "  " * depth
        print(f"{indent}{os.path.basename(dirpath) or dirpath}/")
        for f in files:
            p = os.path.join(dirpath, f)
            print(f"{indent}  - {f}  ({os.path.getsize(p)} bytes)")
if _name_ == "_main_":
    walk(".", maxdepth=4)
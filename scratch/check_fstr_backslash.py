import re, pathlib

for path in list(pathlib.Path("app").rglob("*.py")):
    src = path.read_text(encoding="utf-8", errors="ignore")
    for i, line in enumerate(src.splitlines(), 1):
        fi = line.find('f"')
        if fi == -1:
            continue
        exprs = re.findall(r"{(.*?)}", line[fi:])
        for e in exprs:
            if "\\" in e:
                print(f"{path}:{i}: {line.strip()}  >>> expr: {e}")
print("done")

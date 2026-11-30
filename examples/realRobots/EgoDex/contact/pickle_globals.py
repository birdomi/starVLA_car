# List the globals a pickle (or the pickle inside a torch zip checkpoint) would import, without loading it.
import sys, pickletools, zipfile
def scan(raw):
    out, strings = set(), []
    for op, arg, _ in pickletools.genops(raw):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"): strings.append(arg)
        if op.name in ("GLOBAL", "INST"): out.add(str(arg))
        if op.name == "STACK_GLOBAL": out.add(" ".join(str(s) for s in strings[-2:]))
    return sorted(out)
for path in sys.argv[1:]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("data.pkl")); raw = z.read(name)
    else:
        raw = open(path, "rb").read()
    print(path.split("/")[-1], "->", scan(raw))

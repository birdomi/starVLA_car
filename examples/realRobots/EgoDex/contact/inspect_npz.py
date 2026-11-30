# Look inside a downloaded SMPL-X .npz without unpickling anything: array headers, and for object arrays the globals
# their pickles would import. Then write a copy that holds plain numeric arrays only.
import sys, zipfile, io, pickletools, numpy as np
from numpy.lib import format as npf
src, dst = sys.argv[1], sys.argv[2]
plain, objects = {}, {}
with zipfile.ZipFile(src) as z:
    for name in z.namelist():
        raw = z.read(name); f = io.BytesIO(raw)
        version = npf.read_magic(f)
        shape, fortran, dtype = npf.read_array_header_1_0(f) if version == (1, 0) else npf.read_array_header_2_0(f)
        if dtype.hasobject:
            globals_ = sorted({str(arg) for op, arg, _ in pickletools.genops(raw[f.tell():]) if op.name in ("GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "REDUCE") and arg})
            objects[name] = (shape, globals_)
        else:
            plain[name[:-4]] = np.load(io.BytesIO(raw), allow_pickle=False)
for k, v in plain.items(): print(f"  {k:28s} {v.dtype} {v.shape}")
print("object arrays (not loaded):")
for k, (shape, g) in objects.items(): print(f"  {k:28s} shape {shape} pickle globals {g}")
np.savez(dst, **plain)
print("wrote", dst, "with", len(plain), "plain arrays")

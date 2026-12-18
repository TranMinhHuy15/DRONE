"""Chạy notebook không cần Jupyter: exec từng code cell trong một namespace, ghi stdout/stderr, hình (PNG) và lỗi vào .ipynb kết quả.
python run_nb.py <in.ipynb> <out.ipynb> [--cwd DIR]"""
import base64, contextlib, io, json, os, sys, time, traceback
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, dst = sys.argv[1], sys.argv[2]
if "--cwd" in sys.argv:
    os.chdir(sys.argv[sys.argv.index("--cwd") + 1])
nb = json.load(open(src))
ns = {"__name__": "__main__"}
_figs = []
_orig_show = plt.show
def _show(*a, **k):
    for num in plt.get_fignums():
        buf = io.BytesIO(); plt.figure(num).savefig(buf, format="png", bbox_inches="tight", dpi=80); _figs.append(base64.b64encode(buf.getvalue()).decode())
plt.show = _show
n_exec, errors, t0 = 0, 0, time.time()
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    n_exec += 1; c["execution_count"] = n_exec; c["outputs"] = []; _figs.clear()
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            exec(compile("".join(c["source"]), f"<cell {n_exec}>", "exec"), ns)
    except Exception:
        errors += 1
        tb = traceback.format_exc()
        c["outputs"].append({"output_type": "error", "ename": "Exception", "evalue": tb.strip().splitlines()[-1], "traceback": tb.splitlines()})
        print(f"[cell {n_exec}] LỖI\n{tb}", file=sys.stderr)
    if out.getvalue():
        c["outputs"].insert(0, {"output_type": "stream", "name": "stdout", "text": out.getvalue().splitlines(keepends=True)})
    for f in _figs:
        c["outputs"].append({"output_type": "display_data", "data": {"image/png": f, "text/plain": ["<Figure>"]}, "metadata": {}})
    print(f"cell {n_exec}: {'LỖI' if c['outputs'] and c['outputs'][-1].get('output_type') == 'error' else 'ok'} ({time.time() - t0:.0f}s)", file=sys.stderr)
nb.setdefault("metadata", {})["executed_by"] = dict(runner="run_nb.py (exec, không Jupyter)", python=sys.version.split()[0], code_cells=n_exec, errors=errors,
                                                   seconds=round(time.time() - t0, 1))
json.dump(nb, open(dst, "w"), ensure_ascii=False, indent=1)
print(f"{n_exec} code cell, {errors} lỗi, {time.time() - t0:.0f} s → {dst}")
sys.exit(1 if errors else 0)

"""Merge per-instance {tag}.{host}.{uuid}.jsonl logs -> {tag}.merged.jsonl
(P8_DESIGN SS2.7: per-instance naming + committed dedup/merge utility; the
motivating defect is a P7 file with 51 rows / 49 unique its).

Dedup key: (tag, instance, it), instance = "{host}.{uuid}" from the filename;
host is parsed greedily from the right (uuid = last dot-free component), so a
legacy dotted-FQDN host still merges (the trainer now writes dot-free hosts).
Any {tag}.*.jsonl file matching neither form is WARN-listed on stderr, never
silently dropped. Last-writer rule (pre-registered in
results/p8/prereg/fleet_ops.md): input files in lexicographic filename order,
lines in file order; the LAST occurrence of a key wins. Rows lacking an "it"
field are per-instance headers (env stamps, resume-provenance, final_val),
preserved verbatim with "instance" stamped, ahead of the data. Data rows are
stamped with "instance" and sorted by (it, instance). Rows from DIFFERENT
instances are never merged with each other — they are distinct runs (note: a
--resume-full recovery legitimately yields two instances with overlapping it
rows; analysis selects the terminal instance per tag, see fleet_ops.md §4).
Refuses to touch results/p7/ (frozen).
"""
import argparse, json, os, re, sys


def _in_p7(path):
    parts = os.path.realpath(path).split(os.sep)
    return any(a == "results" and b == "p7" for a, b in zip(parts, parts[1:]))


def merge(dirpath, tag, out=None):
    if _in_p7(dirpath):
        raise SystemExit("refusing: results/p7 is frozen")
    pat = re.compile(re.escape(tag) + r"\.(?P<host>.+)\.(?P<uuid>[^.]+)\.jsonl$")
    names = sorted(os.listdir(dirpath))
    files = [f for f in names if pat.fullmatch(f)]
    near = [f for f in names
            if f.startswith(tag + ".") and f.endswith(".jsonl")
            and not pat.fullmatch(f) and not f.endswith(".merged.jsonl")]
    if near:
        print(f"WARNING: {len(near)} file(s) match {tag}.*.jsonl but not "
              f"{{tag}}.{{host}}.{{uuid}}.jsonl and are EXCLUDED: {near}",
              file=sys.stderr)
    if not files:
        raise SystemExit(f"no {tag}.{{host}}.{{uuid}}.jsonl files in {dirpath}")
    headers, data, dupes = [], {}, 0
    for fn in files:
        m = pat.fullmatch(fn)
        inst = f"{m.group('host')}.{m.group('uuid')}"
        for ln in open(os.path.join(dirpath, fn)):
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            if not isinstance(row, dict) or "it" not in row:
                headers.append({**(row if isinstance(row, dict) else {"raw": row}),
                                "instance": inst})
                continue
            key = (inst, row["it"])
            if key in data:
                dupes += 1
            data[key] = {**row, "instance": inst}
    out = out or os.path.join(dirpath, f"{tag}.merged.jsonl")
    if _in_p7(out):
        raise SystemExit("refusing: results/p7 is frozen")
    rows = [data[k] for k in sorted(data, key=lambda k: (k[1], k[0]))]
    with open(out, "w") as f:
        f.write(json.dumps({"merged": True, "tag": tag, "inputs": files,
                            "rule": "last occurrence in lexicographic file "
                                    "order wins on (tag, instance, it)",
                            "n_rows": len(rows), "n_dupes_dropped": dupes}) + "\n")
        for h in headers:
            f.write(json.dumps(h) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"merged {len(files)} files -> {out}: {len(rows)} rows, "
          f"{dupes} duplicate keys dropped (last writer kept)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    merge(a.dir, a.tag, a.out)


if __name__ == "__main__":
    main()

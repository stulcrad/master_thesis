import glob, json, sys, re
f = glob.glob(sys.argv[1])[0]
shown = 0
for line in open(f):
    r = json.loads(line); t = r["input_text"]; raw = r["raw_output"]
    for s in r["pred_spans"]:
        a, b = s["start"], s["end"]
        mid_end = 0 < b < len(t) and t[b-1].isalnum() and t[b].isalnum()
        mid_start = 0 < a < len(t) and t[a-1].isalnum() and t[a].isalnum()
        if mid_end or mid_start:
            # find the span's text in raw output near the tag
            frag = t[a:b]
            i = raw.find("</LABEL>" + frag)
            ctx = raw[max(0, i-60): i + len(frag) + 60] if i >= 0 else "?"
            print(f"span {frag!r} ({'end' if mid_end else 'start'} mid-word) | input around: {t[max(0,a-15):b+15]!r}\n   raw: {ctx!r}")
            shown += 1
            break
    if shown >= 6: break

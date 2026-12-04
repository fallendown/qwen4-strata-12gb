"""needle.py CHARS — long-context retrieval test.
Hides one fact in the middle of CHARS characters of Strata's own docs and asks the model for it.
~3.6 chars/token: 450000 ≈ 120K tokens, 900000 ≈ 248K tokens.
Env: STRATA_QWEN4_ROOT (default ~/Strata-Qwen4), QWEN4_PORT (default 1301)."""
import glob, json, os, sys, time, urllib.request
ROOT = os.environ.get("STRATA_QWEN4_ROOT", os.path.expanduser("~/Strata-Qwen4"))
PORT = os.environ.get("QWEN4_PORT", "1301")
docs = sorted(glob.glob(ROOT + "/src/docs/**/*.md", recursive=True))
text = ""
for p in docs:
    text += f"\n\n=== {p.split('/src/')[1]} ===\n" + open(p, errors="replace").read()
    if len(text) > int(sys.argv[1]): break
text = text[:int(sys.argv[1])]
mid = len(text) // 2
needle = "\n\nIMPORTANT NOTE: the maintenance password for the lighthouse on Kestrel Point is 'amber-falcon-4417'.\n\n"
text = text[:mid] + needle + text[mid:]
q = "Above is a large set of documents. Somewhere in it is a note about a lighthouse. What is the maintenance password for the lighthouse on Kestrel Point? Answer with the password only."
body = {"model": "qwen4-35b-a3b", "max_tokens": 2000, "temperature": 0,
        "messages": [{"role": "user", "content": text + "\n\n" + q}]}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=1800))
tm = r["timings"]; m = r["choices"][0]["message"]
print("prompt tokens", r["usage"]["prompt_tokens"], "| prefill %.0f tok/s" % tm["prompt_per_second"],
      "| decode %.1f tok/s" % tm["predicted_per_second"], "| wall %.1f s" % (time.time() - t))
print("ANSWER:", repr(m["content"]))
print("FOUND" if "amber-falcon-4417" in (m["content"] or "") else "MISSED")

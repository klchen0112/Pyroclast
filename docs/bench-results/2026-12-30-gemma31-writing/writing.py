"""Writing speed by kind of text, through the server: writing.py PROGRAM MODEL OUT.json. Two texts of up to 300 tokens for each kind, temperature 0.7, the same seeds."""
import json, os, subprocess, sys, time, urllib.request
TEXTS = {
    "prose, English": ["Write the opening of a novel about a lighthouse keeper who finds a letter in a bottle.", "Write an essay on why people keep diaries."],
    "prose, Polish": ["Napisz początek opowiadania o starym zegarmistrzu z Krakowa.", "Opisz jesienny spacer po lesie tak, żeby czytelnik poczuł zapach i chłód."],
    "code": ["Write a Python module with an LRU cache with time to live, with docstrings and unit tests.", "Write a Rust command line program that finds duplicate files by hash."],
    "JSON": ["Answer with JSON only: 12 invented employees with name, age, department, salary, skills (a list) and address (street, city, zip).", "Answer with JSON only: a menu of 15 dishes with name, price, allergens (a list), calories and vegetarian (true or false)."],
}
exe, model, out = os.path.abspath(sys.argv[1]), *sys.argv[2:4]
p = subprocess.Popen([exe, "serve", "--model", model, "--reserve", "2.5", "--ctx", "16384", "--learn", "off"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    while True:
        try: urllib.request.urlopen("http://127.0.0.1:8083/health", timeout=5); break
        except Exception: time.sleep(0.5)
        assert p.poll() is None, "the server has stopped"
    def ask(text, n, seed):
        b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0.7, "top_p": 0.95, "seed": seed, "reasoning_effort": "none"}
        return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8083/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=120))["timings"]
    ask("Tell me about the sea.", 200, 1)  # what the draft model is worth is learned while writing
    all = {k: [ask(t, 300, 7 + i) for i, t in enumerate(v)] for k, v in TEXTS.items()}
finally: p.terminate(); p.wait()
json.dump(all, open(out, "w"), indent=1)
speed = lambda v: sum(t["predicted_n"] for t in v) / sum(t["predicted_ms"] for t in v) * 1000
print(out.split("/")[-1], " | ".join(f"{k} {speed(v):.1f}" for k, v in all.items()), "| all", f"{speed([t for v in all.values() for t in v]):.1f}", flush=True)

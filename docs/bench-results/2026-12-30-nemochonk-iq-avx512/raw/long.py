"""Questions about a long prompt, as an agent asks them: the source code of this project (commit 26b56d0), then a review, the architecture and unit tests, each with two seeds.

    python long.py CHARACTERS [OUTPUT]    a server must run on port 8083; start it in the repository, git gives the files

Speeds are the server's own (`timings`). Prints one line per answer and appends the numbers to OUTPUT. The answers themselves are not kept.
"""
import json, pathlib, subprocess, sys, urllib.request
COMMIT = "26b56d09318ab3937dcf25f951b3503c19a00c16"
git = lambda *a: subprocess.run(["git", *a], capture_output=True, check=True).stdout.decode("utf-8", "replace")
SKIP = ("grids.rs", "unicode", "_test.rs", "/test.rs")  # tables and tests
names = [n for n in git("ls-tree", "-r", "--name-only", COMMIT, "src").splitlines() if n.endswith(".rs") and not any(s in n for s in SKIP)]
names.sort(key=lambda n: (not n.startswith("src/nemochonk/"), n.count("/"), n))  # NemoChonk's first, then the engine, then the other models
QUESTIONS = [("review", "Review the code above. Name the five most serious problems, each with its file and line, and say how you would fix them."),
             ("architecture", "Explain the architecture of this program: its modules, what each is responsible for and how they work together. Name the files."),
             ("tests", "Which module above is the riskiest to change? Write unit tests for it in Rust, with comments.")]

def text(chars):
    out = ""
    for n in names:
        if len(out) >= chars: break
        out += f"File {n}:\n\n{git('show', f'{COMMIT}:{n}')}\n\n"
    return out[:chars]

def ask(prompt, seed):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "top_p": 0.95, "seed": seed, "max_tokens": 1200, "reasoning_effort": "high"}
    r = urllib.request.Request("http://127.0.0.1:8083/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))

if __name__ == "__main__":
    long = text(int(sys.argv[1]))
    for seed in (1, 2):
        for name, q in QUESTIONS:
            a = ask(f"{long}\n\n{q}", seed)
            t, u = a["timings"], a["usage"]
            row = {"question": name, "seed": seed, "prompt_tokens": u["prompt_tokens"], "read": t["prompt_n"], "read_tps": round(t["prompt_n"] / t["prompt_ms"] * 1000), "written": t["predicted_n"], "tps": round((t["predicted_n"] - 1) / t["predicted_ms"] * 1000, 1)}
            print(row, flush=True)
            if len(sys.argv) > 2:
                with open(sys.argv[2], "a", encoding="utf8", newline="\n") as f: f.write(json.dumps(row) + "\n")

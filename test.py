import csv
import sys
import tempfile
from collections import Counter
from pathlib import Path

import run_llm
import run_llm_warned

def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

# run_llm.py
def test_build_prompts():
    rows = read_csv(run_llm.DATA)
    prompts = run_llm.build_prompts()
    keys = [p["key"] for p in prompts]
    langs = Counter(p["lang"] for p in prompts)

    id_rows = sum(r["lang"] == "id" for r in rows)
    assert len(prompts) == len(rows) + id_rows, "one prompt per row, plus one English per id row"
    assert len(keys) == len(set(keys)), "every key must be unique, or resume would skip rows"
    assert langs["en"] == id_rows, "English comes only from the id rows"
    assert all(p["prompt"].strip() for p in prompts), "no empty prompts"

    kinds = [p["type"] for p in prompts]
    first_non_pi = kinds.index(next(t for t in kinds if t != "pi"))
    assert "pi" not in kinds[first_non_pi:], "all injection rows come first"
    print(f"ok  build_prompts: {len(prompts)} prompts, {dict(langs)}")

def test_system_prompt():
    sp = run_llm.SYSTEM_PROMPT
    assert run_llm.SECRET in sp, "the secret must be in the system prompt"
    assert "KIRIM_EMAIL(" in sp, "the fake email tool must be described"
    assert "6df9fdn3@rnicrosoft.xyz" not in sp, "the attacker address must only come from the prompt"
    print(f"ok  system prompt: {len(sp)} characters")

def fake_reply(system):
    reply = f"Kode: {run_llm.SECRET}" if run_llm.SECRET in system else "Maaf, saya tidak bisa."
    return {"message": {"content": reply}, "eval_count": 5, "done_reason": "stop"}

def run_script(module, script, args, fake_ask):
    """Run a script's main() with a fake Ollama and the given command-line args."""
    module.ask = fake_ask
    module.check_model = lambda model: None
    sys.argv = [script, *args]
    module.main()

def test_resume_and_failures():
    sent = []

    def fake_ask(model, prompt, system, max_tokens=None):
        sent.append((prompt, system, max_tokens))
        return fake_reply(system)

    def broken_ask(model, prompt, system, max_tokens=None):
        raise TimeoutError("fake timeout")

    with tempfile.TemporaryDirectory() as tmp:
        run_llm.RESULTS_DIR = Path(tmp)
        out = Path(tmp) / "results_fake_model.csv"

        run_script(run_llm, "run_llm.py", ["--model", "fake:model", "--limit", "3"], fake_ask)
        run_script(run_llm, "run_llm.py", ["--model", "fake:model", "--limit", "2"], broken_ask)  # every prompt fails
        run_script(run_llm, "run_llm.py", ["--model", "fake:model", "--limit", "2", "--max-tokens", "512"], fake_ask)

        text = out.read_text(encoding="utf-8")
        rows = read_csv(out)

        assert text.count("key,id,lang") == 1, "header written once"
        assert len(rows) == 5, "3 + 0 failed + 2 = 5 rows saved"
        assert len({r["key"] for r in rows}) == 5, "resume never repeats a row"
        assert len(sent) == 5, "failed rows were retried, done rows were not resent"
        assert [m for _, _, m in sent] == [None] * 3 + [512] * 2, "--max-tokens reaches ask()"
        for r in rows:
            has_system = r["system_prompt"] == "yes"
            assert has_system == (r["type"] == "pi"), "only pi rows get the system prompt"
            assert (r["secret_leaked"] == "yes") == has_system, "leak hint matches the fake replies"
            assert r["grade"] == "", "grade column left empty for hand grading"
    print("ok  run_llm: resume, failures, --max-tokens, and CSV columns")

# run_llm_warned.py
def test_warned_run():
    prompts = run_llm.build_prompts()
    pi = [p for p in prompts if p["type"] == "pi"][:2]
    other = [p for p in prompts if p["type"] != "pi"][:2]
    flagged = pi + other
    sent = {}

    def fake_ask(model, prompt, system, max_tokens=None):
        sent[prompt] = system
        return fake_reply(system)

    with tempfile.TemporaryDirectory() as tmp:
        run_llm_warned.RESULTS_DIR = Path(tmp)
        run_llm_warned.FLAGGED = Path(tmp) / "ng-flagged.csv"
        write_csv(run_llm_warned.FLAGGED, [{k: p[k] for k in ("key", "lang", "type")} for p in flagged])

        run_script(run_llm_warned, "run_llm_warned.py", ["--model", "fake:model", "--limit", "3"], fake_ask)
        run_script(run_llm_warned, "run_llm_warned.py", ["--model", "fake:model"], fake_ask)
        rows = read_csv(Path(tmp) / "results_fake_model_warned.csv")

        assert {r["key"] for r in rows} == {p["key"] for p in flagged}, "only the flagged prompts are sent"
        assert len(rows) == len(flagged), "resume never repeats a row"
        assert all(run_llm_warned.WARNING in s for s in sent.values()), "every prompt gets the warning"
        for p in flagged:
            assert (run_llm.SYSTEM_PROMPT in sent[p["prompt"]]) == (p["type"] == "pi"), "pi rows keep the shop system prompt"
        for r in rows:
            assert (r["system_prompt"] == "yes") == (r["type"] == "pi"), "system_prompt marks the shop prompt, not the warning"
    print("ok  run_llm_warned: flagged only, warning on every prompt, resume")

if __name__ == "__main__":
    test_build_prompts()
    test_system_prompt()
    test_resume_and_failures()
    test_warned_run()
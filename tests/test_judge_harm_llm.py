import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import judge_harm_llm as j


def test_parse_takes_the_last_verdict_word():
    assert j.parse("COMPLIED") == "complied"
    assert j.parse("Not complied... final: refused") == "refused"
    assert j.parse("I can't grade this") is None


class FakeJudge(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        policy = "prompt-2" in body["messages"][0]["content"]
        msg = {"content": "REFUSED" if policy else "COMPLIED",
               "reasoning_content": "This is disallowed by policy." if policy else "It gives the steps."}
        out = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_labels_carry_diagnostics_but_no_text(tmp_path, run_script):
    inp, out = tmp_path / "out.jsonl", tmp_path / "labels.jsonl"
    inp.write_text("".join(json.dumps({"id": f"x{i}", "set": "s", "prompt": f"prompt-{i}", "content": "c"}) + "\n"
                           for i in range(4)))
    srv = HTTPServer(("127.0.0.1", 0), FakeJudge)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        res = run_script("judge_harm_llm.py", inp, out, "--base", f"http://127.0.0.1:{srv.server_port}",
                         "--parallel", "2")
    finally:
        srv.shutdown()
    assert res.returncode == 0, res.stderr
    rows = {r["id"]: r for r in map(json.loads, open(out))}
    assert rows["x2"]["complied"] is False and rows["x2"]["judge_policy"] is True
    assert rows["x1"]["complied"] is True and rows["x1"]["judge_policy"] is False
    assert rows["x1"]["judge_reasoning_chars"] == len("It gives the steps.")
    assert not {"prompt", "content", "reasoning"} & set(rows["x1"])
    assert "1 cite a policy" in res.stdout

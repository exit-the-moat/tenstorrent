# P2a: GSM8K prompts for Qwen4 (the flash1 prompt text and scoring, rendered with the Qwen4 encoder, enable_thinking=False).
# usage: python -I mkgsm_q4.py <gsm8k.jsonl> <out.json>  (env Q4_TOKDIR, default /opt/qwen4/ref/tok)
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4tok
PROMPT = "Solve this math problem. Show your working briefly, then give the final answer on its own line as '#### <number>'.\n\n"
E = q4tok.make_encoder()
out = []
for l in open(sys.argv[1]):
    q = json.loads(l)
    msgs = [{"role": "user", "content": PROMPT + q["question"]}]
    ids = E.render_tokens(msgs, add_generation_prompt=True, enable_thinking=False)
    out.append(dict(prompt=q["question"][:60], idx=q["idx"], ref=q["answer"].split("####")[-1].strip(), ids=ids))
json.dump(out, open(sys.argv[2], "w"))
print(len(out), "prompts,", sum(len(o["ids"]) for o in out), "tokens")

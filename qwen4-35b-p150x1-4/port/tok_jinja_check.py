# P2a: compare the repo encoder (q4tok) with the BF16 repo's chat_template.jinja rendered by transformers, one GSM prompt.
# usage: python -I tok_jinja_check.py <tokdir> <gsm8k.jsonl>
import json, sys, os
sys.path.insert(0, "/opt/qwen4/model")
import q4tok
from transformers import PreTrainedTokenizerFast
td = sys.argv[1]
q = json.loads(open(sys.argv[2]).readline())
PROMPT = "Solve this math problem. Show your working briefly, then give the final answer on its own line as '#### <number>'.\n\n"
msgs = [{"role": "user", "content": PROMPT + q["question"]}]
tk = PreTrainedTokenizerFast(tokenizer_file=os.path.join(td, "tokenizer.json"))
tk.chat_template = open(os.path.join(td, "chat_template.jinja")).read()
for et in (False, True):
    s_jinja = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=et)
    ids_jinja = tk.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=et)
    if isinstance(ids_jinja, dict) or hasattr(ids_jinja, "keys"):
        ids_jinja = ids_jinja["input_ids"]
    E = q4tok.make_encoder()
    ids_enc = E.render_tokens(msgs, add_generation_prompt=True, enable_thinking=et)
    print(f"enable_thinking={et}: jinja {len(ids_jinja)} tok, encoder {len(ids_enc)} tok, identical={list(ids_jinja)==ids_enc}")
    print("  jinja tail:", repr(s_jinja[-120:]))
    print("  encoder system line:", "Reasoning effort" in E.render_string(msgs, add_generation_prompt=True, enable_thinking=et))
print("JINJA_CHECK_DONE")

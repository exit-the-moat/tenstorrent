# P2a tokenizer check for Qwen4-35B-A3B: tokenizers.json (BF16 repo, tokenizer-compat) + the repo's encoding_qwen4.py.
# usage: python -I tok_check.py <tokdir>      (run with -I: the directory holds downloaded code, never import it implicitly)
import importlib.util, json, sys, os
from tokenizers import Tokenizer
TD = sys.argv[1]
spec = importlib.util.spec_from_file_location("encoding_qwen4", os.path.join(TD, "encoding_qwen4.py"))
enc_mod = importlib.util.module_from_spec(spec); sys.modules["encoding_qwen4"] = enc_mod; spec.loader.exec_module(enc_mod)
tk = Tokenizer.from_file(os.path.join(TD, "tokenizer.json"))

class Tok:
    """tokenize_segment as the repo's Qwen4Tokenizer exposes it; allow_special is honoured by the added-token matcher."""
    def __init__(self, t): self.t = t
    def tokenize_segment(self, text, *, allow_special=False):
        return self.t.encode(text, add_special_tokens=False).ids
    def decode(self, ids, **kw): return self.t.decode(ids if isinstance(ids, list) else [ids], skip_special_tokens=False)

class Enc(enc_mod.Qwen4ChatEncoder):
    def __init__(self, tok):
        self.tok = tok
        self.strict_arguments = False
        self.reorder_tool_results = False

E = Enc(Tok(tk))
out = {}
for s in ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "<think>", "</think>"]:
    out[s] = tk.token_to_id(s)
print("special ids", out)
print("vocab size", tk.get_vocab_size())
q = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
     "How many clips did Natalia sell altogether in April and May?")
msgs = [{"role": "user", "content": q}]
for et in (False, True, None):
    ids = E.render_tokens(msgs, add_generation_prompt=True, enable_thinking=et)
    txt = tk.decode(ids, skip_special_tokens=False)
    print(f"enable_thinking={et}: {len(ids)} tokens; tail {ids[-6:]} text tail {txt[-60:]!r}")
    if et is False:
        print("RENDER_OFF", json.dumps(ids))
        print("RENDER_OFF_TEXT", repr(E.render_string(msgs, add_generation_prompt=True, enable_thinking=False)))
rt = tk.decode(tk.encode(q, add_special_tokens=False).ids)
print("round trip plain GSM text equal:", rt == q)
print("GSM prompt tokens (plain):", len(tk.encode(q, add_special_tokens=False).ids))
print("TOK_CHECK_DONE")

# P2a: Qwen4 chat rendering for the GSM prompts. The repo's encoding_qwen4.py (Qwen4ChatEncoder) on the BF16 repo's
# tokenizer.json (tokenizer-compat). Loaded by path with importlib (the directory holds downloaded code: never on sys.path).
import importlib.util, os, sys
from tokenizers import Tokenizer
TOKDIR = os.environ.get("Q4_TOKDIR") or os.environ.get("FLASH_MODEL", "/models/qwen4")

class _Tok:
    def __init__(self, t): self.t = t
    def tokenize_segment(self, text, *, allow_special=False):
        return self.t.encode(text, add_special_tokens=False).ids
    def decode(self, ids, **kw):
        return self.t.decode(ids if isinstance(ids, list) else [ids], skip_special_tokens=False)

def _enc_module():
    enc_p = os.path.join(TOKDIR, "encoding_qwen4.py")
    if not os.path.isfile(enc_p) and os.environ.get("FLASH_MODEL"):
        enc_p = os.path.join(os.environ["FLASH_MODEL"], "encoding_qwen4.py")
    spec = importlib.util.spec_from_file_location("encoding_qwen4", enc_p)
    mod = importlib.util.module_from_spec(spec); sys.modules["encoding_qwen4"] = mod; spec.loader.exec_module(mod)
    return mod

def make_encoder(tokenizer_json=None):
    mod = _enc_module()
    class Enc(mod.Qwen4ChatEncoder):
        def __init__(self, tok):
            self.tok = tok
            self.strict_arguments = True          # same as the repo's Qwen4ChatEncoder.__init__
            self.reorder_tool_results = True
    if not tokenizer_json:
        for cand in (
            os.path.join(TOKDIR, "tokenizer-compat", "tokenizer.json"),
            os.path.join(TOKDIR, "tokenizer.json"),
        ):
            if os.path.isfile(cand):
                tokenizer_json = cand
                break
        else:
            tokenizer_json = os.path.join(TOKDIR, "tokenizer.json")
    return Enc(_Tok(Tokenizer.from_file(tokenizer_json)))

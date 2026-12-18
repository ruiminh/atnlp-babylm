"""Chat with the BabyLM GPT-2 in the terminal.

The model is only pre-trained (no instruction tuning), so this is chat in form only.
Each turn is one line, and lines are separated by <|endoftext|> exactly as in the
training data. The reply is simply the next line the model predicts.

    python chat.py                              # newest runs/model_epoch*.pt + cache/tokenizer_*.json
    python chat.py --ckpt runs/model_epoch1.pt --temperature 0.7

Type /help inside the chat for commands. The browser version is web_chat.py.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from transformer import GPT2  # noqa: E402  (your model code)

PAD_TOKEN = "<pad>"
EOS_TOKEN = "<|endoftext|>"
DEFAULT_HEADS = 8

# A few lines of everyday talk put before the conversation, so the model sees
# that each line answers the one before it. Turn off with --no-primer.
PRIMER = [
    "Hello!",
    "Hi! How are you today?",
    "I'm fine, thank you. What are you doing?",
    "I'm just reading a book.",
]


# --------------------------------------------------------------------------- settings

@dataclass
class GenConfig:
    temperature: float = 0.8         # 0 = always take the most likely token
    top_k: int = 50                  # 0 = off
    top_p: float = 0.95              # 1 = off
    repetition_penalty: float = 1.15 # 1 = off
    max_new_tokens: int = 60
    primer: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "GenConfig":
        """Builds a config from loose input (JSON, CLI), ignoring unknown keys."""
        cfg = cls()
        for f in fields(cls):
            if f.name in d and d[f.name] is not None:
                setattr(cfg, f.name, _cast(f.type, d[f.name]))
        return cfg.clamped()

    def clamped(self) -> "GenConfig":
        return GenConfig(
            temperature=min(max(float(self.temperature), 0.0), 5.0),
            top_k=max(int(self.top_k), 0),
            top_p=min(max(float(self.top_p), 0.01), 1.0),
            repetition_penalty=min(max(float(self.repetition_penalty), 1.0), 3.0),
            max_new_tokens=min(max(int(self.max_new_tokens), 1), 1024),
            primer=bool(self.primer),
        )


def _cast(type_name, value):
    t = str(type_name)
    if "bool" in t:
        return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "on", "yes")
    if "int" in t:
        return int(float(value))
    return float(value)


# --------------------------------------------------------------------------- loading

def find_default_ckpt() -> str | None:
    """Newest runs/model_epoch*.pt, then runs/last.pt."""
    eps = glob.glob(os.path.join(ROOT, "runs", "model_epoch*.pt"))
    if eps:
        return max(eps, key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    last = os.path.join(ROOT, "runs", "last.pt")
    return last if os.path.exists(last) else None


def find_default_tokenizer() -> str | None:
    for pattern in ("cache/tokenizer_*.json", "cache/*tokenizer*.json", "*tokenizer*.json"):
        hits = sorted(glob.glob(os.path.join(ROOT, pattern)))
        if hits:
            return hits[0]
    return None


def load_checkpoint(path: str):
    """Returns (state_dict, metadata). Accepts a bare state_dict or a dict like
    {"model": state_dict, "optimizer": ...}."""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        obj = torch.load(path, map_location="cpu", weights_only=False)  # your own file
    if isinstance(obj, torch.nn.Module):
        obj = obj.state_dict()
    sd, meta = obj, {}
    if isinstance(obj, dict):
        meta = obj
        for key in ("model", "model_state_dict", "state_dict"):
            if isinstance(obj.get(key), dict):
                sd = obj[key]
                break
    if not isinstance(sd, dict) or not any(torch.is_tensor(v) for v in sd.values()):
        raise SystemExit(f"{path} does not look like a model checkpoint.")
    clean = {}
    for k, v in sd.items():  # drop wrappers from torch.compile / DataParallel
        while k.startswith(("_orig_mod.", "module.")):
            k = k.split(".", 1)[1]
        clean[k] = v
    return clean, meta


def infer_config(sd: dict) -> dict:
    """Reads vocab size, width, depth and context length from tensor shapes."""
    mats = {k: v for k, v in sd.items() if torch.is_tensor(v) and v.dim() == 2 and not k.startswith("layers.")}
    if not mats:
        raise SystemExit("Could not find the embedding matrices in the checkpoint.")
    vocab, emb_dim = mats[max(mats, key=lambda k: mats[k].shape[0])].shape
    pos = [v.shape[0] for v in mats.values() if v.shape[1] == emb_dim and v.shape[0] != vocab]
    layer_ids = {int(m.group(1)) for k in sd if (m := re.match(r"layers\.(\d+)\.", k))}
    return {
        "vocab_size": int(vocab),
        "emb_dim": int(emb_dim),
        "num_layers": max(layer_ids) + 1 if layer_ids else None,
        "max_len": int(max(pos)) if pos else None,
    }


def _meta_int(meta: dict, names) -> int | None:
    """Looks for e.g. num_heads in the checkpoint dict or in a nested config."""
    spots = [meta] + [meta.get(k) for k in ("config", "cfg", "args", "hparams")]
    for spot in spots:
        if spot is not None and not isinstance(spot, dict):
            spot = getattr(spot, "__dict__", None)
        if isinstance(spot, dict):
            for n in names:
                if isinstance(spot.get(n), int):
                    return spot[n]
    return None


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clean_line(text: str) -> str:
    """Training lines never contain line breaks, so a turn is always one line."""
    return " ".join(str(text).split())


# --------------------------------------------------------------------------- the bot

class ChatBot:
    def __init__(self, ckpt=None, tokenizer=None, num_heads=None, device="auto"):
        ckpt = ckpt or find_default_ckpt()
        tokenizer = tokenizer or find_default_tokenizer()
        if not ckpt or not os.path.exists(ckpt):
            raise SystemExit("No checkpoint found. Pass one with --ckpt, e.g. --ckpt runs/model_epoch10.pt")
        if not tokenizer or not os.path.exists(tokenizer):
            raise SystemExit("No tokenizer found. Pass one with --tokenizer, e.g. --tokenizer cache/tokenizer_8000.json")

        self.tok = Tokenizer.from_file(tokenizer)
        self.pad_id = self.tok.token_to_id(PAD_TOKEN)
        self.eos_id = self.tok.token_to_id(EOS_TOKEN)
        if self.eos_id is None:
            raise SystemExit(f"{tokenizer} has no {EOS_TOKEN} token, so it is not the tokenizer used in training.")

        sd, meta = load_checkpoint(ckpt)
        cfg = infer_config(sd)
        for key, names in (("num_layers", ("num_layers", "n_layers", "n_layer")),
                           ("max_len", ("max_len", "block_size", "max_seq_len"))):
            cfg[key] = cfg[key] or _meta_int(meta, names)
        heads = num_heads or _meta_int(meta, ("num_heads", "n_heads", "n_head", "heads")) or DEFAULT_HEADS
        if cfg["num_layers"] is None or cfg["max_len"] is None:
            raise SystemExit(f"Could not read the model size from {ckpt}: {cfg}")
        if cfg["emb_dim"] % heads:
            raise SystemExit(f"emb_dim {cfg['emb_dim']} is not divisible by {heads} heads. Set --heads.")
        if self.tok.get_vocab_size() > cfg["vocab_size"]:
            raise SystemExit(f"The tokenizer has {self.tok.get_vocab_size()} tokens but the model only "
                             f"{cfg['vocab_size']}. They do not belong together.")

        self.device = pick_device(device)
        model = GPT2(cfg["vocab_size"], cfg["emb_dim"], cfg["num_layers"], heads, 0.0, cfg["max_len"])
        try:
            model.load_state_dict(sd)
        except RuntimeError as e:
            raise SystemExit(f"The checkpoint does not fit transformer.GPT2:\n{e}")
        self.model = model.to(self.device).eval()
        self.max_len = cfg["max_len"]
        self.special = {i for i in (self.pad_id, self.eos_id) if i is not None}
        self.info = {
            "checkpoint": os.path.relpath(ckpt, ROOT),
            "tokenizer": os.path.relpath(tokenizer, ROOT),
            "device": str(self.device),
            **cfg,
            "num_heads": heads,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        }

    def describe(self) -> str:
        i = self.info
        return (f"{i['checkpoint']} | {i['num_layers']} layers, d={i['emb_dim']}, {i['num_heads']} heads, "
                f"context {i['max_len']}, vocab {i['vocab_size']} | {i['device']}")

    # ---- prompt

    def _line_ids(self, text: str) -> list[int]:
        return self.tok.encode(clean_line(text)).ids + [self.eos_id]

    def build_prompt(self, turns: list[str], gen: GenConfig) -> tuple[list[int], int]:
        """[EOS] + primer lines + conversation lines, each ending in EOS.
        Drops the oldest turns if the context would overflow. Returns (ids, dropped)."""
        budget = self.max_len - min(gen.max_new_tokens, self.max_len // 2) - 1
        lines = [self._line_ids(t) for t in turns]
        kept, used = [], 0
        for line in reversed(lines):
            if used + len(line) > budget:
                if not kept:  # the newest message alone is too long: keep its end
                    kept.append(line[-budget:])
                break
            kept.append(line)
            used += len(line)
        kept.reverse()
        dropped = len(lines) - len(kept)
        if gen.primer and dropped == 0:
            primer = [i for t in PRIMER for i in self._line_ids(t)]
            if used + len(primer) <= budget:
                kept.insert(0, primer)
        return [self.eos_id] + [i for line in kept for i in line], dropped

    def prompt_text(self, turns: list[str], gen: GenConfig) -> str:
        """What the model actually sees, one line per row."""
        ids, _ = self.build_prompt(turns, gen)
        return self.tok.decode(ids, skip_special_tokens=False).replace(EOS_TOKEN, EOS_TOKEN + "\n")

    # ---- generation

    def _sample(self, logits, context, gen: GenConfig, first: bool) -> int:
        if self.pad_id is not None:
            logits[self.pad_id] = float("-inf")
        if first:  # at least one token per reply
            logits[self.eos_id] = float("-inf")
        if gen.repetition_penalty != 1.0:
            seen = sorted(set(context) - self.special)
            if seen:
                idx = torch.tensor(seen, device=logits.device)
                v = logits[idx]
                logits[idx] = torch.where(v > 0, v / gen.repetition_penalty, v * gen.repetition_penalty)
        if gen.temperature <= 0:
            return int(logits.argmax())
        logits = logits / gen.temperature
        if 0 < gen.top_k < logits.numel():
            kth = torch.topk(logits, gen.top_k).values[-1]
            logits[logits < kth] = float("-inf")
        if gen.top_p < 1.0:
            sorted_logits, order = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            sorted_logits[probs.cumsum(-1) - probs > gen.top_p] = float("-inf")
            logits = torch.full_like(logits, float("-inf")).scatter(0, order, sorted_logits)
        return int(torch.multinomial(F.softmax(logits, dim=-1), 1))

    def stream(self, turns: list[str], gen: GenConfig | None = None, stats: dict | None = None):
        """Yields the reply piece by piece. turns = all lines so far, the user's
        newest message last. If stats is a dict it gets the final reply and counts."""
        gen = (gen or GenConfig()).clamped()
        prompt, dropped = self.build_prompt(turns, gen)
        ids, new, shown, stop = list(prompt), [], "", "length"
        for step in range(gen.max_new_tokens):
            with torch.no_grad():
                window = ids[-self.max_len:]  # positions only go up to max_len
                x = torch.tensor([window], device=self.device)
                logits = self.model(x)[0, -1].float()
                nxt = self._sample(logits, window, gen, first=(step == 0))
            if nxt == self.eos_id:
                stop = "eos"
                break
            ids.append(nxt)
            new.append(nxt)
            text = self.tok.decode(new)
            if text.endswith("\ufffd"):  # half of a multi-byte character
                continue
            text = text.lstrip()
            if "\n" in text:
                text, stop = text.split("\n", 1)[0], "newline"
            if text.startswith(shown) and len(text) > len(shown):
                yield text[len(shown):]
            shown = text
            if stop == "newline":
                break
        if stats is not None:
            stats.update(reply=shown.strip(), prompt_tokens=len(prompt),
                         new_tokens=len(new), dropped_turns=dropped, stop=stop)

    def reply(self, turns: list[str], gen: GenConfig | None = None) -> str:
        stats = {}
        for _ in self.stream(turns, gen, stats):
            pass
        return stats["reply"]


# --------------------------------------------------------------------------- CLI

def add_model_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("model")
    g.add_argument("--ckpt", help="checkpoint (default: newest runs/model_epoch*.pt)")
    g.add_argument("--tokenizer", help="tokenizer json (default: cache/tokenizer_*.json)")
    g.add_argument("--heads", type=int, help=f"attention heads, not stored in the weights (default {DEFAULT_HEADS})")
    g.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    g = p.add_argument_group("sampling")
    d = GenConfig()
    g.add_argument("--temperature", type=float, default=d.temperature)
    g.add_argument("--top-k", type=int, default=d.top_k)
    g.add_argument("--top-p", type=float, default=d.top_p)
    g.add_argument("--rep-penalty", type=float, default=d.repetition_penalty)
    g.add_argument("--max-new-tokens", type=int, default=d.max_new_tokens)
    g.add_argument("--no-primer", action="store_true", help="do not put the example lines first")
    g.add_argument("--seed", type=int, help="fix the random seed")


def from_args(args) -> tuple[ChatBot, GenConfig]:
    if args.seed is not None:
        torch.manual_seed(args.seed)
    bot = ChatBot(args.ckpt, args.tokenizer, args.heads, args.device)
    gen = GenConfig(args.temperature, args.top_k, args.top_p, args.rep_penalty,
                    args.max_new_tokens, not args.no_primer).clamped()
    return bot, gen


HELP = """Commands:
  /reset            start a new conversation
  /retry            generate the last reply again
  /prompt           show exactly what the model sees
  /show             show the sampling settings
  /set NAME VALUE   e.g. /set temperature 0.6, /set top_k 20, /set primer off
  /quit             leave (Ctrl+C while it is writing stops the reply)"""

ALIASES = {"temp": "temperature", "t": "temperature", "k": "top_k", "topk": "top_k", "p": "top_p",
           "topp": "top_p", "rep": "repetition_penalty", "max": "max_new_tokens", "n": "max_new_tokens"}


def speak(bot: ChatBot, turns: list[str], gen: GenConfig) -> str:
    print("Bot: ", end="", flush=True)
    stats, parts = {}, []
    try:
        for piece in bot.stream(turns, gen, stats):
            parts.append(piece)
            print(piece, end="", flush=True)
    except KeyboardInterrupt:
        print(" [stopped]", end="")
    reply = stats.get("reply", "".join(parts).strip())
    print("(empty)" if not reply else "")
    if stats.get("dropped_turns"):
        print(f"  [context full: the {stats['dropped_turns']} oldest lines were left out]")
    return reply


def repl(bot: ChatBot, gen: GenConfig):
    print(bot.describe())
    print("Base model without instruction tuning: replies are just the next line it predicts.")
    print("Type /help for commands.")
    turns: list[str] = []
    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user:
            continue
        if user.startswith("/"):
            cmd, *rest = user[1:].split()
            cmd = cmd.lower()
            if cmd in ("quit", "exit", "q"):
                return
            elif cmd in ("reset", "new", "clear"):
                turns.clear()
                print("New conversation.")
            elif cmd == "retry":
                if turns and len(turns) % 2 == 0:
                    turns.pop()
                    turns.append(speak(bot, turns, gen))
                else:
                    print("Nothing to retry yet.")
            elif cmd == "prompt":
                print(bot.prompt_text(turns, gen) if turns else "(empty conversation)")
            elif cmd == "show":
                print(", ".join(f"{k}={v}" for k, v in asdict(gen).items()))
            elif cmd == "set" and len(rest) == 2:
                name = ALIASES.get(rest[0].lower(), rest[0].lower())
                if name not in asdict(gen):
                    print(f"Unknown setting. Choose from: {', '.join(asdict(gen))}")
                    continue
                try:
                    gen = GenConfig.from_dict({**asdict(gen), name: rest[1]})
                except ValueError:
                    print("That value is not a number.")
                    continue
                print(f"{name} = {getattr(gen, name)}")
            else:
                print(HELP)
            continue
        turns.append(clean_line(user))
        turns.append(speak(bot, turns, gen))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    bot, gen = from_args(p.parse_args())
    repl(bot, gen)


if __name__ == "__main__":
    main()

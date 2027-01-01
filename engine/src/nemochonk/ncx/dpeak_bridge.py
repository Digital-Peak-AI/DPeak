"""Native V3 Layer 1 bridge, matching B-Line v1.5.0-rc1's plain UTF-8 suffix lookup."""

import codecs
import hashlib
import json
from itertools import accumulate
from pathlib import Path

from tokenizers import Tokenizer


class Bridge:
    def __init__(self, tokenizer_path, shuffled=False):
        path = Path(tokenizer_path)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b":
            raise ValueError("Expected the DeepSeek V4.1 Flash 1214 tokenizer")
        manifest = json.loads(path.with_name("engram-L1.json").read_bytes())
        # Pin only lookup metadata. File locations vary across installations.
        fields = [manifest[k] for k in ("token_map", "primes", "multipliers", "pad_id")]
        digest = hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()
        if digest != "90a9cdae5d944149a39806aa4997dd790a92b192b1a8fdc2d870c0488ac1d064":
            raise ValueError("Unexpected DeepSeek Layer 1 lookup metadata")
        self.mapping, primes, self.mult, self.pad = fields
        self.heads = [(i // 8, start, p, p // 2 if shuffled else 0)
                      for i, (start, p) in enumerate(zip(accumulate(primes, initial=0), primes))]

        # B-Line encode_plain bypasses all added tokens, including literal <think>.
        data = json.loads(raw)
        data["added_tokens"] = []
        self.donor = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
        self.reset()

    def reset(self):
        self.window = self.pending = b""

    def feed(self, raw_bytes: bytes) -> tuple[int, ...] | None:
        """Consume one Tekken piece (empty for a control ID). None means zero delta."""
        if not raw_bytes or len(raw_bytes) > 256:
            self.reset()
            return None
        raw = self.pending + raw_bytes
        text, used = codecs.utf_8_decode(raw, "ignore", False)
        self.pending = raw[used:]
        # CPython holds a possible surrogate pair longer than strict RFC 3629.
        if len(self.pending) == 2 and self.pending[0] == 0xED and self.pending[1] >= 0xA0:
            self.pending = b""
        fresh = text.encode()
        self.window = (self.window + fresh)[-256:]
        if len(fresh) != len(raw):  # Partial or malformed piece. Keep valid bytes.
            return None
        # Ignore leading continuation bytes if the cutoff bisected a codepoint.
        ids = self.donor.encode(self.window.decode(errors="ignore"), add_special_tokens=False).ids
        if not ids:
            return None
        tail = [self.mapping[i] for i in reversed(ids[-4:])]
        tail.extend([self.pad] * (4 - len(tail)))
        # The pinned map has no dead IDs and all products fit signed int64.
        a, b, c, d = (t * m for t, m in zip(tail, self.mult))
        grams = (a ^ b, a ^ b ^ c, a ^ b ^ c ^ d)
        return tuple(start + (grams[g] + shift) % p for g, start, p, shift in self.heads)

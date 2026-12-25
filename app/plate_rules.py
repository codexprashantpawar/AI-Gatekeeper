"""Plate grammar validation and error correction, driven entirely by data
(app/data/profile.json -> plate.rules). No country/state values live in code.

A candidate string is accepted only if it can be fitted to a template by
converting a small number of look-alike characters. Per-position OCR
alternatives (when the OCR provides them) make a correction cheaper than a
blind look-alike swap, so evidence beats guesswork."""
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence


@dataclass
class PlateMatch:
    text: str
    cost: float        # total edit cost (0 = read exactly as printed)
    template: str
    score: float       # 1.0 = exact fit, decreases with edit cost


def _seg_bounds(seg: dict):
    if seg["kind"] == "literal":
        n = len(seg["value"])
        return n, n
    return int(seg["min"]), int(seg["max"])


def _splits(segments: Sequence[dict], total: int) -> Iterator[List[int]]:
    def rec(i: int, remaining: int):
        if i == len(segments):
            if remaining == 0:
                yield []
            return
        lo, hi = _seg_bounds(segments[i])
        for n in range(lo, min(hi, remaining) + 1):
            for rest in rec(i + 1, remaining - n):
                yield [n] + rest
    yield from rec(0, total)


class PlateRules:
    def __init__(self, spec: dict):
        self.max_cost = float(spec.get("max_edit_cost", 2.0))
        self.regions = {r.upper() for r in spec.get("regions", [])}
        self.ignore = set(spec.get("ignore_chars", "_-. "))
        self.templates = spec["templates"]
        self._conf: Dict[str, List[str]] = {}
        conf = spec.get("confusions", {})
        for table in ("to_alpha", "to_digit"):
            for ch, targets in conf.get(table, {}).items():
                targets = [targets] if isinstance(targets, str) else targets
                self._conf.setdefault(ch.upper(), []).extend(t.upper() for t in targets)

    # ---- helpers -------------------------------------------------------
    def _clean(self, raw: str, alts):
        chars, kept = [], []
        for i, ch in enumerate(raw.upper()):
            if ch in self.ignore or not (ch.isascii() and ch.isalnum()):
                continue
            chars.append(ch)
            kept.append(alts[i] if alts and i < len(alts) else None)
        return "".join(chars), kept

    def _convert(self, ch: str, pos_alts: Optional[dict], accept: Callable[[str], bool]):
        """Cheapest way to turn `ch` into a character that `accept`s, or None."""
        if accept(ch):
            return 0.0, ch
        best = None
        for c in self._conf.get(ch, ()):
            if accept(c):
                best = (1.0, c)
                break
        if pos_alts:
            for c, p in pos_alts.items():
                c = c.upper()
                if c != ch and accept(c):
                    cost = max(0.1, 1.0 - float(p))
                    if best is None or cost < best[0]:
                        best = (cost, c)
        return best

    def _score_split(self, s, alts, tpl, lens):
        pos, cost, out = 0, float(tpl.get("penalty", 0.0)), []
        for seg, n in zip(tpl["segments"], lens):
            chunk = []
            for k in range(n):
                kind = seg["kind"]
                if kind == "alpha":
                    accept = str.isalpha
                elif kind == "digit":
                    accept = str.isdigit
                else:
                    want = seg["value"][k]
                    accept = lambda c, w=want: c == w
                r = self._convert(s[pos], alts[pos], accept)
                if r is None:
                    return None
                cost += r[0]
                chunk.append(r[1])
                pos += 1
            text = "".join(chunk)
            if seg.get("region") and self.regions and text not in self.regions:
                return None
            out.append(text)
        return cost, "".join(out)

    # ---- public --------------------------------------------------------
    def fit(self, raw: str, alts: Optional[list] = None) -> Optional[PlateMatch]:
        """Best grammar-valid reading of `raw`, or None if it cannot be a plate."""
        if not raw:
            return None
        s, a = self._clean(raw, alts)
        best: Optional[PlateMatch] = None
        for tpl in self.templates:
            for lens in _splits(tpl["segments"], len(s)):
                r = self._score_split(s, a, tpl, lens)
                if r is None or r[0] > min(self.max_cost, tpl.get("max_edit_cost", self.max_cost)):
                    continue
                if best is None or r[0] < best.cost:
                    best = PlateMatch(r[1], r[0], tpl["name"], 0.0)
        if best:
            best.score = max(0.0, 1.0 - best.cost / (self.max_cost + 1.0))
        return best

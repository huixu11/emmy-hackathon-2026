"""PTX text -> a Module: the entry's parameters, its shared arrays, its registers and its
instructions. Only the syntax a kernel module needs: no functions, no global initializers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


class SimError(Exception):
    """The module cannot be run, or it did something a GPU does not define."""


@dataclass(frozen=True)
class Instr:
    op: str                          # the whole opcode: "fma.rn.f32"
    args: tuple[str, ...]            # operands as written: "%f3", "[%rd5+16]", "{%f0, %f1}"
    guard: tuple[str, bool] | None   # (predicate register, negated) of an `@%p` / `@!%p` prefix
    line: int                        # 1-based line in the module text


@dataclass
class Module:
    entry: str = ""
    params: list[str] = field(default_factory=list)
    shared: list[tuple[str, int, int | None]] = field(default_factory=list)  # name, align, bytes (None: extern)
    registers: dict[str, str] = field(default_factory=dict)                  # "%f3" -> "f32"
    instrs: list[Instr] = field(default_factory=list)
    labels: dict[str, int] = field(default_factory=dict)                     # label -> instruction index
    directives: dict[str, str] = field(default_factory=dict)                 # ".maxntid" -> "128, 1, 1"


_SHARED = re.compile(r"(\.extern\s+)?\.shared\s+\.align\s+(\d+)\s+\.\w+\s+([\w$.]+)\[(\d*)\]")
_REG = re.compile(r"\.reg\s+\.(\w+)\s+(.*)")
_RANGE = re.compile(r"(%[\w$.]+)<(\d+)>")
_LABEL = re.compile(r"([\w$.]+):")


def split_operands(text: str) -> tuple[str, ...]:
    """Operands separated by commas, keeping `{a, b}` and `[a+4]` whole."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:i].strip())
            start = i + 1
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return tuple(out)


def parse(text: str) -> Module:
    m = Module()
    in_header = in_body = False
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if not in_body:
            if in_header:  # the parameter list of the entry
                for name in re.findall(r"\.param\s+(?:\.\w+\s+)+?([\w$]+)\s*(?:,|\)|$)", line):
                    m.params.append(name)
                if ")" in line:
                    in_header = False
                continue
            if line.startswith("{"):
                in_body = True
                continue
            shared = _SHARED.match(line)
            if shared:
                m.shared.append((shared.group(3), int(shared.group(2)), int(shared.group(4)) if shared.group(4) else None))
            elif ".entry" in line:
                if m.entry:
                    raise SimError(f"line {number}: a second entry; one kernel per module is supported")
                m.entry = re.search(r"\.entry\s+([\w$]+)", line).group(1)
                in_header = ")" not in line
            elif line.startswith(".func") or line.startswith(".global") or line.startswith(".const"):
                raise SimError(f"line {number}: {line.split()[0]} is not supported")
            elif line.startswith("."):
                key, _, value = line.partition(" ")
                m.directives[key] = value.strip().rstrip(";")
            continue
        if line.startswith("}"):
            break
        for stmt in filter(None, (s.strip() for s in line.split(";"))):
            label = _LABEL.fullmatch(stmt)
            if label:
                m.labels[label.group(1)] = len(m.instrs)
                continue
            reg = _REG.match(stmt)
            if reg:
                for item in split_operands(reg.group(2)):
                    ranged = _RANGE.fullmatch(item)
                    names = [f"{ranged.group(1)}{i}" for i in range(int(ranged.group(2)))] if ranged else [item]
                    m.registers.update(dict.fromkeys(names, reg.group(1)))
                continue
            if stmt.startswith(".pragma") or stmt.startswith(".loc") or stmt.startswith(".file"):
                continue
            guard = None
            if stmt.startswith("@"):
                pred, _, stmt = stmt.partition(" ")
                stmt = stmt.strip()
                guard = (pred.lstrip("@!"), pred.startswith("@!"))
            op, _, rest = stmt.partition("\t") if "\t" in stmt else stmt.partition(" ")
            m.instrs.append(Instr(op.strip(), split_operands(rest), guard, number))
    if not m.entry:
        raise SimError("no .entry in the module")
    return m

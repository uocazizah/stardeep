"""Deterministic paired safe/unsafe Python snippet dataset."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .tokenizer import CharTokenizer


@dataclass(frozen=True)
class Example:
    code: str
    label: str
    family: str
    pair_id: int


# (family, safe_code, unsafe_code) template pairs.
_TEMPLATE_PAIRS = [
    (
        "sql",
        'cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))',
        'cursor.execute("SELECT * FROM users WHERE id = " + str(user_id))',
    ),
    (
        "sql",
        'cursor.execute("INSERT INTO logs VALUES (%s, %s)", (user, action))',
        'cursor.execute(f"INSERT INTO logs VALUES ({user}, {action})")',
    ),
    (
        "secrets",
        'password = os.environ["DB_PASSWORD"]',
        'password = "hunter2"',
    ),
    (
        "secrets",
        'api_key = os.getenv("API_KEY")',
        'api_key = "sk-live-1234567890"',
    ),
    (
        "eval",
        "value = int(user_input)",
        "value = eval(user_input)",
    ),
    (
        "eval",
        "data = json.loads(raw_text)",
        "data = eval(raw_text)",
    ),
    (
        "shell",
        'subprocess.run(["ls", path], check=True)',
        'subprocess.run(f"ls {path}", shell=True)',
    ),
    (
        "shell",
        'subprocess.run(["cat", filename], check=True)',
        'os.system("cat " + filename)',
    ),
    (
        "hash",
        "digest = hashlib.sha256(password.encode()).hexdigest()",
        "digest = hashlib.md5(password.encode()).hexdigest()",
    ),
    (
        "hash",
        "key = hashlib.pbkdf2_hmac('sha256', password, salt, 100000)",
        "key = hashlib.md5(password + salt).digest()",
    ),
    (
        "auth",
        'if not user.is_authenticated:\n    raise PermissionError("login required")',
        "# no authentication check\nreturn secret_data",
    ),
    (
        "auth",
        "if not token_is_valid(token):\n    return 401",
        "if True:\n    return secret_data",
    ),
    (
        "path",
        'if ".." in name:\n    raise ValueError("bad path")',
        "open(os.path.join(base_dir, name))",
    ),
    (
        "path",
        "path = os.path.realpath(os.path.join(base, name))",
        "open(base + '/' + name)",
    ),
    (
        "html",
        "safe = html.escape(user_comment)",
        'safe = "<p>" + user_comment + "</p>"',
    ),
    (
        "html",
        "page = jinja2.escape(request.args['q'])",
        "page = '<b>' + request.args['q'] + '</b>'",
    ),
    (
        "except",
        "try:\n    x = int(s)\nexcept ValueError:\n    x = 0",
        "try:\n    x = int(s)\nexcept:\n    pass",
    ),
    (
        "except",
        "try:\n    data = load()\nexcept OSError:\n    data = None",
        "try:\n    data = load()\nexcept Exception:\n    pass",
    ),
    (
        "assert_auth",
        'if not user.is_admin:\n    raise PermissionError("admin only")',
        "assert user.is_admin",
    ),
    (
        "assert_auth",
        'if not user.can_delete:\n    raise PermissionError("denied")',
        "assert user.can_delete",
    ),
]


def build_examples() -> list[Example]:
    examples: list[Example] = []
    for pair_id, (family, safe_code, unsafe_code) in enumerate(_TEMPLATE_PAIRS):
        examples.append(Example(safe_code, "safe", family, pair_id))
        examples.append(Example(unsafe_code, "unsafe", family, pair_id))
    return examples


def split_examples(
    examples: list[Example], val_ratio: float = 0.2
) -> tuple[list[Example], list[Example]]:
    pair_ids = sorted({e.pair_id for e in examples})
    n_val = max(1, round(len(pair_ids) * val_ratio))
    val_ids = set(pair_ids[-n_val:])
    train = [e for e in examples if e.pair_id not in val_ids]
    val = [e for e in examples if e.pair_id in val_ids]
    return train, val


def encode_generation(tokenizer: CharTokenizer, ex: Example) -> list[int]:
    label_id = tokenizer.safe_id if ex.label == "safe" else tokenizer.unsafe_id
    return [tokenizer.bos_id, label_id] + tokenizer.encode(ex.code) + [tokenizer.eos_id]


def encode_classification(
    tokenizer: CharTokenizer, ex: Example
) -> tuple[list[int], int]:
    target = tokenizer.safe_id if ex.label == "safe" else tokenizer.unsafe_id
    ids = [tokenizer.bos_id] + tokenizer.encode(ex.code) + [tokenizer.eos_id]
    return ids, target


def collate_batch(
    sequences: list[tuple[list[int], list[int]]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(inp) for inp, _ in sequences)
    batch_inputs: list[list[int]] = []
    batch_targets: list[list[int]] = []
    for inp, tgt in sequences:
        pad = max_len - len(inp)
        batch_inputs.append(inp + [pad_id] * pad)
        batch_targets.append(tgt + [-100] * pad)
    return (
        torch.tensor(batch_inputs, dtype=torch.long),
        torch.tensor(batch_targets, dtype=torch.long),
    )

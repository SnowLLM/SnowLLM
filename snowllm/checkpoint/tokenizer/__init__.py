# SPDX-License-Identifier: Apache-2.0
import json
import pathlib
from typing import TYPE_CHECKING

from ...errors import SnowLLMError

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def is_gguf(root: pathlib.Path) -> bool:
    from .. import has_safetensors
    from ..gguf.files import gguf_dir, is_gguf_file, models_in
    if root.is_file():
        return is_gguf_file(root)
    return not has_safetensors(root) and bool(models_in(gguf_dir(root)))


def load_tokenizer(root: pathlib.Path, chat_template: str | None = None
                   ) -> "tuple[PreTrainedTokenizerBase, tuple[int, ...]]":
    if is_gguf(root):
        from ..gguf import GGUF
        from ..gguf.files import find_gguf, model_dir
        from ..gguf.tokenizer import build, stop_token_ids
        container = GGUF(find_gguf(root))
        tok = build(container)
        template = model_dir(root) / (chat_template or "chat_template.jinja")
        if chat_template and not template.is_file():
            raise SnowLLMError(f"selected chat template is missing: {template}")
        if template.is_file():
            tok.chat_template = template.read_text(encoding="utf-8")
        return tok, stop_token_ids(container)

    if chat_template:
        raise SnowLLMError("an external chat template requires a GGUF model")
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    config = root / "config.json"
    if config.is_file() and json.loads(config.read_text()).get("model_type") == "qwen4_moe":
        from tokenizers import Tokenizer
        from .qwen4 import Qwen4Tokenizer
        compat = root / "tokenizer-compat"
        settings = json.loads((compat / "tokenizer_config.json").read_text())
        tok = Qwen4Tokenizer(tokenizer_object=Tokenizer.from_file(str(compat / "tokenizer.json")),
                             chat_template=(compat / "chat_template.jinja").read_text(encoding="utf-8"),
                             **{k: settings[k] for k in ("bos_token", "eos_token", "pad_token",
                                                         "model_max_length")})
    elif (root / "tokenizer.json").exists():
        tok = PreTrainedTokenizerFast.from_pretrained(str(root))
    else:
        tok = AutoTokenizer.from_pretrained(str(root))
    path = root / "generation_config.json"
    cfg = json.loads(path.read_text()) if path.exists() else {}
    eos = cfg.get("eos_token_id", tok.eos_token_id)
    return tok, tuple(eos) if isinstance(eos, list) else (eos,)

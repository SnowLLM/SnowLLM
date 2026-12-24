# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from snowllm.serve.generation import ReasoningSplitter, thinking_open

TEST_TAGS = ('hip_shim', 'unit')


class ReasoningSplitterTests(unittest.TestCase):
    def test_reasoning_starts_at_the_assistant_prompt(self):
        pieces = ["<think>", "</think>", "user", "<|im_end|>", "assistant", "\n", " "]
        tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(pieces[i] for i in ids))
        state = SimpleNamespace(tokenizer=tokenizer, think_open_id=0, think_close_id=1)
        with patch("snowllm.serve.generation.serving", return_value=state):
            # The user ends their message with a literal <think>.
            prompt = [2, 0, 3, 4, 5]
            self.assertFalse(thinking_open(prompt))
            for suffix in ([0], [0, 5], [0, 5, 6]):
                self.assertTrue(thinking_open(prompt + suffix))
            self.assertFalse(thinking_open(prompt + [0, 5, 1, 5]))

    def check_chunks(self, text, expected, **kwargs):
        chunks = [list(text), [text]] + [[text[:i], text[i:]] for i in range(len(text)+1)]
        for parts in chunks:
            split = ReasoningSplitter(**kwargs)
            reasoning, content = "", ""
            for part in parts:
                r, c = split.push(part)
                reasoning += r
                content += c
            r, c = split.finish()
            self.assertEqual((reasoning+r, content+c), expected, parts)

    def test_generated_thinking_tag_and_plain_answers(self):
        self.check_chunks("<think>推理中。</think>\n\n答案。", ("推理中。", "答案。"),
                          in_reasoning=False, detect_open=True)
        self.check_chunks(" \n<think>reason</think>answer", ("reason", "answer"),
                          in_reasoning=False, detect_open=True)
        self.check_chunks("普通答案中保留 <think> 引号", ("", "普通答案中保留 <think> 引号"),
                          in_reasoning=False, detect_open=True)

    def test_prompt_already_opened_thinking(self):
        self.check_chunks("reason</think>\nanswer", ("reason", "answer"), in_reasoning=True)

    def test_gemma4_thought_channel_in_prompt_or_generation(self):
        tags = ("<|channel>thought\n", "<channel|>")
        tokenizer = SimpleNamespace(reasoning_tags=tags, encode=lambda text, **kw: [100, 45518, 107])
        state = SimpleNamespace(tokenizer=tokenizer, think_open_id=None, think_close_id=None)
        with patch("snowllm.serve.generation.serving", return_value=state):
            self.assertTrue(thinking_open([101, 100, 45518, 107]))
            self.assertFalse(thinking_open([100, 45518, 107, 101]))
        self.check_chunks("<|channel>thought\nwork<channel|>Paris", ("work", "Paris"),
                          in_reasoning=False, detect_open=True, tags=tags)

    def test_raw_completions_preserve_tags(self):
        text = "<think>reason</think>answer"
        self.check_chunks(text, ("", text), in_reasoning=False)

    def test_truncation_during_detection_and_reasoning(self):
        for text in ("", " ", "<thi", "\n<"):
            self.check_chunks(text, ("", text), in_reasoning=False, detect_open=True)
        self.check_chunks("<think>unfinished", ("unfinished", ""),
                          in_reasoning=False, detect_open=True)


if __name__ == "__main__":
    unittest.main()

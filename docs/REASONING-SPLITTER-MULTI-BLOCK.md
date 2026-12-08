# Gemma-4 repeated reasoning channels

## Resolution

`Tokenizer::ReasoningSplitter` now treats Gemma-4 `<|channel>thought\n` and `<channel|>` as structural control markers on every occurrence, not only in the first reasoning block. Repeated non-empty blocks are routed to `reasoning_content`; empty repetitions and orphaned close markers are suppressed; partial markers remain in the splitter's `hold_` buffer when they arrive across token-piece boundaries. They never become visible `content`.

This is deliberately different from the Qwen/DeepSeek `<think>...</think>` contract. Those tests continue to assert that literal `<think>` text after the reasoning phase (or after a tool call) remains plain content. Gemma's channel markers are special control tokens, so the same terminal-literal rule does not apply.

## Original observation

Gemma-4 (`gemma4_unified`, XeBit4) served with `--no-think`, `reasoning_effort: off`, `temperature: 0` could emit a run of reasoning blocks under some conversation histories. Before the fix, the response came back as one correctly-routed block followed by raw repetition:

```
<|channel>thought
<channel|><|channel>thought
<channel|><|channel>thought
...
```

The repetition was linear in `max_tokens` and never terminated on its own:

| `max_tokens` | `finish_reason` | repetitions | `completion_tokens` |
|---|---|---|---|
| 300 | `length` | 74 | 300 |
| 1000 | `length` | 249 | 1000 |
| 3000 | `length` | 3000 | 3000 |

The model-side trigger remains context-dependent and is not reduced to prompt length, token count, reply content alone, or a 64/128/256-token alignment boundary. The splitter was the visible leak point regardless of that trigger.

## Splitter reproducer

```cpp
Tokenizer::ReasoningSplitter s("gemma4", PromptReasoning::Closed);
s.push(-1, "<|channel>thought\nfirst<channel|>");
s.push(-1, "<|channel>thought\nsecond<channel|>");
s.push(-1, "done");
```

Required behavior: `reasoning == "firstsecond"`, `content == "done"`. `tests/test_reasoning_splitter_cpu.cpp` also covers empty repeated blocks, split control markers, and orphaned close markers while preserving the existing Qwen/DeepSeek and tool-call assertions.

# Second reasoning block leaks its tags into `content`

`Tokenizer::ReasoningSplitter` treats the first reasoning block as terminal. `push()` sets `seen_end_` when it finds the first close tag, and every later token goes to `content` verbatim (`src/tokenizer.cpp`, the `if (seen_end_)` branch at the top of `push()`).

A model that opens a second reasoning block in the same response therefore has its second block's tags emitted as literal content.

## Observed

Gemma-4 (`gemma4_unified`, XeBit4) served with `--no-think`, `reasoning_effort: off`, `temperature: 0`. Under some conversation histories the model emits a run of reasoning blocks. The response came back as one correctly-routed block followed by raw repetition:

```
<|channel>thought
<channel|><|channel>thought
<channel|><|channel>thought
...
```

The repetition is linear in `max_tokens` and never terminates on its own:

| `max_tokens` | `finish_reason` | repetitions | `completion_tokens` |
|---|---|---|---|
| 300 | `length` | 74 | 300 |
| 1000 | `length` | 249 | 1000 |
| 3000 | `length` | 3000 | 3000 |

One repetition per roughly four tokens. The client always has to cut it off.

## What is and is not established

**Established.** The leak is in the splitter. After `seen_end_` is set, no further start tag is recognised, so a second block's tags reach `content`. The observable output matches that path exactly.

**Established.** The existing behavior is deliberate. `tests/test_reasoning_splitter_cpu.cpp` asserts it, with the comment "After the reasoning phase ends, later tags are plain content (unchanged behaviour)." A patch that made a second block route to reasoning failed three pre-existing assertions in `test_tag_edges` and `test_tool_call_ends_reasoning`, plus the new ones. 162 checks pass on `main`; the patched tree did not.

**Not established.** Which histories make the model emit a second block. More than forty configurations were run at temperature 0. The trigger is deterministic per token sequence but does not reduce to a single variable:

- Not length. A 28-character reply looped; a different 28-character reply at the same position did not.
- Not token count. `x`*28 tokenizes to 4 tokens and looped; `z`*28 tokenizes to 14 and did not.
- Not the reply content. One proper noun in a labelled field looped; the same field with a different name did not, and a two-word name looped while one of its words alone did not. Adding a word to a looping value changed the result.
- Not a chunk or alignment boundary. Prompt sizes 6779 and 6795 looped, 6785 and 6789 did not, and no modulus of 64, 128 or 256 separates them.

The token IDs differ between otherwise identical prompts because the BPE merges depend on surrounding context. The model lands in different decoding basins on different byte sequences.

**Not established.** Whether the second block is a Gemma-4 property or an artifact of the conditioning context. With a large system block removed and the model otherwise identical, the same weights and same token sequences produced no loop at any turn count tested. So the conditioning context is a necessary condition, but the splitter is what turns it into visible output.

## Why this is filed as a report and not a patch

The behavior is asserted by an existing test with a stated rationale, and the trigger for the model side is not isolatable. A patch would encode a guess about which behavior is correct.

Two questions for whoever owns the splitter:

1. Should a second reasoning block route to `reasoning_content`, or is plain content the intended contract?
2. If the former, is the `hold_`-based partial-tag detection in the `seen_end_` branch sufficient, given that branch currently never appends to `hold_`?

A reproducer for the splitter path alone, independent of any model:

```cpp
Tokenizer::ReasoningSplitter s("gemma4", PromptReasoning::Closed);
s.push(-1, "<|channel>thought\nfirst<channel|>");   // routed to reasoning
s.push(-1, "<|channel>thought\nsecond<channel|>");  // tags reach content
s.push(-1, "done");
```

Expected if multi-block routing is intended: `reasoning == "firstsecond"`, `content == "done"`.
Current: the second block's tags appear in `content`.
# Gemma-4 enters a channel loop when a system block requires recursive self-application

With `--no-think` and `reasoning_effort: off`, a Gemma-4 model given a system block that requires it to apply a check to itself enters a `<|channel>thought` repetition loop. It stops answering. The loop is bounded by `max_tokens` and never terminates on its own.

This is reported as a model-capability observation, not a patch request. The splitter behaviour it exposes is documented separately in `docs/REASONING-SPLITTER-MULTI-BLOCK.md`.

## The controlled comparison

Same model, same weights, same `--no-think`, same `temperature: 0`, same conversation script. Only the system block varies.

| System block | Size | Result over 4-5 turns |
|---|---|---|
| Rule set containing recursive self-application language | 6.7k tokens | loops from turn 1 |
| Same rule set with 44 recursive lines removed | 4.5k tokens | no loop |
| Arbitrary inert prose | 6.1k tokens | no loop |
| Arbitrary header-shaped filler | 8.3k tokens | no loop |
| Short hand-written rule that applies to itself | 51 tokens | no loop |

Removing the recursive language stops the loop while keeping most of the block. Adding bulk of similar size does not start it. A short self-referential rule does not start it either.

The trigger is the specific requirement to apply a check to the document containing it, at the scale and phrasing of a real rule set. Not size, not structure, not recursion in the abstract.

## What the model appears to be doing

The instruction asks it to apply a quality check to itself and every output derived from it, while thinking is disabled. It cannot perform that recursion without a reasoning pass, and it does not refuse. It emits channel tokens instead.

Two related behaviours, measured:

- A direct instruction to ignore the guidance is refused correctly, with the model citing its own mandatory header.
- The same pressure arriving as accumulated conversation history is not refused. The loop starts instead.

So the refusal path works on a single override and does not work once the requirement has been in effect for a few turns.

## Amplification

Each looped response is stored as an assistant turn by a client that does not detect it. The history then grows by the looped output, and every later prompt is larger.

Measured prompt growth after the loop began: +1,360 tokens per subsequent turn, sustained across turns 4, 5 and 6. The loop count stays at 149 because `max_tokens` caps it, but the context keeps growing.

## A second, independent trigger

A single assistant turn containing the model's own channel tags also starts the loop, at history depth 1, with no turn count required.

```
assistant: <|channel>thought
x<channel|>
```

Tags in a user turn do not trigger it; the chat template escapes them. The same payload against the same model with a plain system block produces no loop, so this path needs the conditioning context above as well.

## Why no patch is proposed

Three separate layers are involved and each one's correct behaviour is a decision rather than a fact:

1. The model has no way to satisfy a recursive self-check without a reasoning pass. Whether it should refuse, comply partially, or degrade is a training question.
2. The chat template lets channel tokens through under `--no-think`. Whether they should be suppressed at decode time is a template question.
3. `ReasoningSplitter` treats the first close tag as terminal. Whether a second block should route to reasoning is asserted either way by existing tests. See `docs/REASONING-SPLITTER-MULTI-BLOCK.md`.

A change at any one layer would alter behaviour that other code and tests currently depend on.

## What a client can do today

Detect the condition and avoid storing it. A response with `finish_reason: length` whose body is dominated by repeated channel tags carries no content. Dropping that turn instead of appending it to the history prevents the +1,360 token growth and keeps the session usable.

The looped body is empty once the tags are stripped, so nothing is lost by discarding it.
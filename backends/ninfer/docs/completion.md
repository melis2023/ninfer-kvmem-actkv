# Text completion and reranking

Send a raw prompt, count tokens or rank documents.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Raw-prompt completion and the tokenizer

llama.cpp's native `POST /completion` (also `/completions`) and OpenAI's legacy
`POST /v1/completions` continue a raw prompt: no chat template, no reasoning block, no tool
parsing. The text the model generates is returned as it is, `<think>` tags included, and its
special tokens are not. The prompt is a string, an array of token ids, or token ids and strings
mixed (`[248045, "user\nHi"]`); special-token text in a string encodes as that token. llama.cpp's
array of several prompts is refused (`multiple_prompts_not_supported`): one request produces one
completion. A one-element array is that one prompt.

```bash
curl http://127.0.0.1:8080/completion -d '{"prompt": "The capital of France is", "n_predict": 16,
  "temperature": 0, "stop": ["\n"]}'
curl http://127.0.0.1:8080/v1/completions -d '{"prompt": "The capital of France is",
  "max_tokens": 16, "stream": true, "stream_options": {"include_usage": true}}'
```

Both accept `temperature` (below zero samples greedily), `top_k` (zero or below is the widest
candidate set, 64), `top_p`, `min_p`, `presence_penalty`, `frequency_penalty`, `seed` (negative for
a random one), `stop` (a string or up to 32 strings), [`bad_words`](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-words),
[`banned_scripts`](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-scripts), `ignore_eos`,
`stream`, `timings_per_token`,
`response_format`, the vLLM and llama.cpp constraint fields of [Structured
output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output) (`grammar` among them), and llama.cpp's `cache_prompt` (`false` keeps
the request out of the context cache, so it reuses no prefix and leaves no session in a slot).
The output limit is llama.cpp's `n_predict`, then `max_tokens`. Any negative `n_predict` is no limit; so is any negative `max_tokens` on
`/completion`, and `-1` on `/v1/completions`. Omitted, it is the [default output
limit](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#default-output-limit).
llama.cpp sampler controls NInfer does not have are accepted at their neutral values and refused
otherwise, each with `<field>_not_supported`: `repeat_penalty` (1), `typical_p` (1), `tfs_z` (1),
`dynatemp_range` (0), `mirostat` (0), `xtc_probability` (0), `dry_multiplier` (0), `top_n_sigma` (0
or below), `n_probs` (0), `n_indent` (0) and `t_max_predict_ms` (0 or below); a nonzero
`logit_bias` is refused too. `lora` sets the request's
[LoRA adapter scales](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors). `samplers`, `n_keep`, `min_keep`, `id_slot` and the parameters of the
controls above are accepted without effect.

`/completion` adds llama.cpp's `json_schema` (the bare schema; `{}` admits any JSON object; needs
`--structured-output`), `return_tokens`, `return_progress` and `response_fields` (the response
keeps only the named fields; `generation_settings/n_predict` names a nested one and is reported
under that path). Its response is llama.cpp's object: `content`, `tokens` (with `return_tokens`),
`stop`, `stop_type` (`eos`, `word` with `stopping_word`, `limit`, or `none`), `tokens_predicted`
(the stop token included), `tokens_evaluated` (the prompt), `tokens_cached` (prompt tokens the
context cache supplied), `prompt` (as text), `generation_settings` (the settings the request
resolved to), `has_new_line`, `truncated` (always false: NInfer never shifts the context),
`id_slot`, `model` and `timings`. Streamed, each event carries the next `content` with the running
`tokens_predicted`, and the last is the full object with an empty `content`; the generated token
ids, which the chunks do not carry, come in that last object's `tokens`. There is no `[DONE]`.

`/v1/completions` adds OpenAI's `echo` (the prompt text precedes the completion, and opens the
stream) and `stream_options.include_usage`, accepts `n` and `best_of` only at 1, and refuses a
non-empty `suffix` (fill-in-the-middle, `suffix_not_supported`). Its response is a
`text_completion` object with `choices[0].text` and `finish_reason` (`stop` or `length`), `usage`,
and llama.cpp's `timings`; a stream ends with the finish chunk, the usage chunk when asked for, and
`[DONE]`.

`logprobs` (0 to 20) adds OpenAI's legacy `choices[0].logprobs`: each generated token's text,
log probability, that many most likely alternatives with the token itself, and its offset in the
returned text; vLLM's `return_tokens_as_token_ids` names each token `token_id:<id>`. A stream
accepts only `logprobs: 0` and returns no logprobs object. With `echo`, on a server started with
`--prompt-logprobs`, the prompt's tokens come first, scored teacher-forced: the first has `null`
for its log probability and alternatives, and `max_tokens: 0` returns the prompt's records alone.
Such a prompt runs whole in steps of 256 tokens and neither resumes from nor enters the context
cache; every model family scores prompts. Without the option a server refuses `echo` with
`logprobs` (`prompt_logprobs_not_supported`).

The context cache retains a raw request's state at its end, so a prompt that continues an earlier
prompt and its completion (a client resending the conversation with the next turn) resumes from
it. A raw prompt has no message structure to checkpoint inside it, so a prompt of at least 512
tokens also keeps a private checkpoint one token short of its end, from which the same prompt sent
again (a regenerated completion) resumes: measured on an RTX 3090 with a 27B model, a repeated
1,602-token prompt reused 1,601 tokens and its time to first token fell from 615 ms to 26 ms. The
checkpoint costs one more prefill pass, about 20 ms there, which is why shorter prompts go without.

The tokenizer endpoints answer from the host, so they do not wake a sleeping model:

| Method and path | Request | Response |
|---|---|---|
| `POST /tokenize` | `content`; `parse_special` (default true: special-token text encodes as that token); `with_pieces`; `add_special` (accepted; Qwen checkpoints add no BOS) | `{"tokens": [ids]}`, or `[{"id", "piece"}]` with `with_pieces`, a piece that is not whole UTF-8 given as its bytes |
| `POST /detokenize` | `tokens` | `{"content": text}`, special tokens included |
| `POST /apply-template` | a Chat Completions body | `{"prompt": text}`: the prompt the request renders to, the assistant opener included |

## Rerank

`POST /v1/rerank` (also `/rerank`, `/v1/reranking`, `/reranking`) ranks documents by their
relevance to a query, in the shape of Jina's and llama.cpp's rerank API, with the served chat model
as the judge. Each document becomes one prompt in Qwen3-Reranker's formulation -- a system turn
asking whether the document meets the requirements of the instruction and the query, answered only
"yes" or "no", thinking off -- and its `relevance_score` is P(yes) / (P(yes) + P(no)) over the
first answer token's exact log probabilities ("Yes" and "No" counted with them). A general chat
model is not trained as a reranker, so its scores order documents well but are not calibrated
across queries. No startup option is needed.

```bash
curl http://127.0.0.1:8080/v1/rerank -d '{"query": "What is a panda?", "top_n": 2,
  "documents": ["The giant panda is a bear species endemic to China.", "Paris is in France."]}'
```

The request takes `query`, `documents` (strings or `{"text": ...}` objects, at most 1000), `top_n`
(every document by default), `return_documents` (default true) and NInfer's `instruction`, which
says what relevance means (Qwen3-Reranker's default: "Given a web search query, retrieve relevant
passages that answer the query"). The response is a list of `results`, best first, each with its
`index`, `relevance_score` and `document.text`, and `usage.prompt_tokens` over all judgements. A
request with `texts` instead of `documents` follows TEI, as llama.cpp's `/rerank` does: a bare
array of `{"index", "score"}`, with `text` when `return_text` is set. The judgements of a request
run as one branched read ([Typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions)): the system turn and the query run
once, and each document runs as a branch after them. A Qwen3.5-core model split over several
devices runs no branched reads, and on a Qwen3.5-core model a branch holds at most
`--prefill-chunk` tokens; there, or when a document is longer, the judgements run a lane's worth
(`--max-concurrency`) at a time, each window submitted as one group.

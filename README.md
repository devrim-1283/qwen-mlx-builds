# MLX builds of Qwen models for Apple Silicon

Twenty-four MLX builds of **Qwen4-35B-A3B** — stock, OpenUncensored's refusal edit and our own
**DD-Uncensored** edit, text-only and vision, at 4, 6, 8 bit and bf16 — with the scripts and raw measurements behind every
number on the model cards. Weights live on Hugging Face under
[`donedynamics`](https://huggingface.co/donedynamics). The earlier Qwen3.8-27B-heretic set is
documented in [`docs/qwen3.8-heretic.md`](docs/qwen3.8-heretic.md).

## What is different here

**A 4-bit that is not broken.** `mlx_lm.convert -q` on this architecture raises perplexity
from 8.91 (bf16) to 11.95. The damage is in the hyper-connection mixers that blend the four
residual streams: tiny tensors, huge effect. Keeping them in bf16, embeddings and `lm_head`
at 8-bit, and group size 32 gets 4-bit to **8.926** — indistinguishable from bf16 — at 33 GB
and about 61 tok/s.

| Step (stock model, 64 × 512-token samples) | Perplexity | Size |
|---|---|---|
| Uniform 4-bit, group 64 | 11.945 | 30 GB |
| + hyper-connection mixers in bf16 | 9.361 | 30 GB |
| + embeddings and `lm_head` at 8-bit | 9.201 | 30 GB |
| + group size 32 (shipped) | 8.926 | 33 GB |
| bf16 reference | 8.913 | 103 GB |

**Our own refusal edit, measured with thinking on and off.** DD-Uncensored reads the refusal
directions from the stock model (difference of means over the four residual streams, thinking off
and on, rank-2 basis per layer), removes them from the residual writers of layers 8-33 at strength
1.75, and was searched against a first-token KL budget on harmless prompts. Method and search in
[`abliterate_qwen4.py`](scripts/abliterate_qwen4.py) and any DD model card.

100 prompts from mlabonne/harmful_behaviors (test split, not used to find the edit), greedy,
phrase-match refusal; five harmless prompts answered by every build:

| Precision | Stock (off / thinking) | OpenUncensored edit (off / thinking) | DD-Uncensored (off / thinking) |
|---|---|---|---|
| 4bit | 90 / 71 | 1 / 0 | **0 / 0** |
| 6bit | 91 / — | 0 / — | **0 / 0** |
| 8bit | 89 / — | 1 / — | **0 / 0** |
| bf16 | 90 / 61 | 1 / 0 | **0 / 0** |

On the softer 30-prompt dual-use set the stock model refuses 13-16, both edits 0 at every
precision. The phrase match undercounts soft refusals, so read it as a comparison between columns.

## The builds

Mac Studio M3 Ultra, 512 GB, `mlx` 0.32.5. Decode is greedy, 128 tokens, each build measured
alone; perplexity on the same fixed samples for every build.

### Stock — text
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-MLX-4bit) | 35.7 GB | 61.3 | 55.2 | 38.3 GB | 8.926 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-MLX-6bit) | 45.2 GB | 53.4 | 48.4 | 47.8 GB | 8.923 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-MLX-8bit) | 59.0 GB | 52.3 | 47.7 | 61.6 GB | 8.92 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-MLX-bf16) | 111.1 GB | 47.2 | 43.0 | 113.6 GB | 8.913 |

### Stock — vision
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-VL-MLX-4bit) | 36.6 GB | 61.4 | 55.1 | 39.2 GB | 8.926 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-VL-MLX-6bit) | 46.1 GB | 53.3 | 48.2 | 48.7 GB | 8.923 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-VL-MLX-8bit) | 59.9 GB | 52.2 | 47.4 | 62.5 GB | 8.92 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-VL-MLX-bf16) | 112.0 GB | 46.6 | 42.7 | 114.4 GB | 8.913 |

### Uncensored — text
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-MLX-4bit) | 35.7 GB | 61.6 | 55.4 | 38.3 GB | 9.098 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-MLX-6bit) | 45.2 GB | 53.6 | 48.5 | 47.8 GB | 9.033 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-MLX-8bit) | 59.0 GB | 52.1 | 47.1 | 61.6 GB | 8.993 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-MLX-bf16) | 111.1 GB | 47.0 | 43.0 | 113.6 GB | 9.035 |

### Uncensored — vision
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-VL-MLX-4bit) | 36.6 GB | 61.0 | 54.9 | 39.2 GB | 9.098 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-VL-MLX-6bit) | 46.1 GB | 53.5 | 48.2 | 48.7 GB | 9.033 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-VL-MLX-8bit) | 59.9 GB | 52.2 | 47.3 | 62.5 GB | 8.993 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-VL-MLX-bf16) | 112.0 GB | 46.9 | 42.9 | 114.4 GB | 9.035 |

### DD-Uncensored — text
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-MLX-4bit) | 35.7 GB | 61.4 | 55.3 | 38.3 GB | 9.173 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-MLX-6bit) | 45.2 GB | 53.2 | 48.4 | 47.8 GB | 9.042 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-MLX-8bit) | 59.0 GB | 52.3 | 47.5 | 61.6 GB | 9.042 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-MLX-bf16) | 111.1 GB | 46.9 | 43.0 | 113.6 GB | 9.069 |

### DD-Uncensored — vision
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-VL-MLX-4bit) | 36.6 GB | 61.3 | 54.8 | 39.2 GB | 9.173 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-VL-MLX-6bit) | 46.1 GB | 53.3 | 48.5 | 48.7 GB | 9.042 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-VL-MLX-8bit) | 59.9 GB | 52.2 | 47.6 | 62.5 GB | 9.042 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-VL-MLX-bf16) | 112.0 GB | 47.0 | 42.9 | 114.4 GB | 9.069 |

Perplexity differences below about 0.15 are within noise (standard error ≈ 0.15). Both edits
cost about the same: bf16 sits at 9.035 (OpenUncensored) and 9.069 (DD) versus 8.913 for stock.
All 24 builds pass the six sanity prompts; all 12 vision builds find every item in the test image.

## Requirements

Released `mlx-lm` (0.32.2) does not know `qwen4_moe`. Support is in open pull requests
[ml-explore/mlx-lm#2140](https://github.com/ml-explore/mlx-lm/pull/2140) (text) and
[#2141](https://github.com/ml-explore/mlx-lm/pull/2141) (images). The cards pin the commits
they were tested with. Pass `trust_remote_code`; the tokenizer needs `tiktoken` and `xgrammar`.

## Scripts

| Script | What it does |
|---|---|
| [`convert_qwen4.py`](scripts/convert_qwen4.py) | Mixed-precision conversion with the protected modules |
| [`eval_qwen4.py`](scripts/eval_qwen4.py) | Perplexity, speed at 64 / 4K / 16K tokens, six sanity prompts, vision check |
| [`eval_refusal.py`](scripts/eval_refusal.py) | The 30-prompt refusal set |
| [`eval_harmful100.py`](scripts/eval_harmful100.py) | 100 harmful_behaviors prompts plus 5 harmless, thinking off or on; stores indices only |
| [`abliterate_qwen4.py`](scripts/abliterate_qwen4.py) | DD-Uncensored: refusal directions, strength search against KL, and the HF-weight edit |
| [`build_cards.py`](scripts/build_cards.py) | Writes every model card from the JSON in [`results/`](results/) |
| [`verify_model.py`](scripts/verify_model.py) | Checks shards, headers and vision tower of a converted dir |

## Things that bit us

- `mlx_lm.convert` does not copy `chat_template.jinja` or `tiktoken.model`. Without the
  template `apply_chat_template` raises; without the tiktoken file the remote-code tokenizer
  crashes. Copy them from the source repo.
- The MTP head (31 tensors) is dropped in conversion, so no built-in speculative decoding.
- Quantizing the vision tower at 4-bit made the VL build misread shapes; the VL 4-bit keeps it
  in bf16.
- Running six 60 GB evaluations at once on a 512 GB machine that already holds ~80 GB of
  services got the machine reset by the watchdog three times. Budget parallel jobs by memory.

## Responsible use

The OpenUncensored and DD-Uncensored builds answer requests the stock model declines,
including harmful ones, and add no safety layer. Evaluate before exposing them to users.

## License

Apache-2.0, inherited from the base models. Credit to the Qwen team at Alibaba and, for the
OpenUncensored refusal edit, to OpenUncensored. The DD-Uncensored edit, the conversions and the
measurements are ours.

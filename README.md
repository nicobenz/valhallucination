# ᚢᛅᛚᚼᛅᛚᚢᛋᛁᚾᛅᛏᛁᚢᚾ · Valhallucination-8B

> _An Old Norse language model that may confidently cite sagas that never existed. Hallucinations are a feature, not a bug._

Valhallucination is a fun side project: a Gemma 4 model fine-tuned to answer in **Old Norse**, with optional output in **Younger Futhark runes**. It is trained on a single consumer GPU (RTX 5060 Ti 16 GB) using QLoRA and [Unsloth](https://github.com/unslothai/unsloth).

Expect plausible-sounding Old Norse, not scholar-grade grammar.

---

## How it works

The model writes Old Norse in normalized Latin script (with ǫ, œ, ø). A separate deterministic script converts that output to runes. Runes tokenize poorly and there is very little runic text to learn from, so the model never has to handle them itself.

```
Question → Valhallucination-8B → Old Norse (Latin script) → runes.py → ᚢᚴ ᛋᚢ ᚠᚱᛅᛘ...
```

### Training pipeline

1. **Continued pretraining**: raw saga and Edda text. Teaches the language: vocabulary, case endings, saga style.
2. **Supervised fine-tuning**: Q&A pairs (mostly English question → Old Norse answer). Teaches the model to answer instead of reciting sagas.
3. **Direct Prophecy Optimisation (DPO)**: preference pairs that reward correct grammar and staying in character.

---

## Output modes

| Mode                 | What it does                                                             |
| -------------------- | ------------------------------------------------------------------------ |
| **Runes mode**       | Transliterates output into Younger Futhark                               |
| **Lindisfarne mode** | Plain Latin script. For monks.                                           |
| **Drakkar mode**     | The crew shouts _"Róið!"_ and _"Fram, fram!"_ between words while rowing |

Modes stack: drakkar mode plus runes mode gives you a raiding party shouting in runes.

> Younger Futhark has only 16 runes, so transliteration is lossy: several sounds share one rune (e.g. ᚢ covers u, o, ø and v).

---

## The model family (planned)

All variants are LoRA adapters on one shared stage-1 model.

| Model                             | Description                                                                 |
| --------------------------------- | --------------------------------------------------------------------------- |
| `Valhallucination-8B-Basalt`      | The base model: continued pretraining only. Rambles sagas at you.           |
| `Valhallucination-8B-Insult`      | Flyting duels: trade insults with a Viking                                  |
| `Valhallucination-8B-RLHF`        | Reinforcement Learning from Hávamál Feedback: Odin as your advice columnist |
| `Valhallucination-8B-Sagamarizer` | Retells your day as a saga chapter                                          |
| `Valhallucination-8B-Longship`    | Long, epic answers to simple questions                                      |
| `Valhallucination-8B-RAGnarök`    | Retrieves real saga passages before answering                               |

---

## Usage (planned)

```python
from unsloth import FastLanguageModel
from runes import to_runes

model, tokenizer = FastLanguageModel.from_pretrained("your-name/Valhallucination-8B-Insult")
FastLanguageModel.for_inference(model)

messages = [{"role": "user", "content": "Who was Odin?"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
output = model.generate(inputs, max_new_tokens=200)
answer = tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True)

print(answer)            # Lindisfarne mode
print(to_runes(answer))  # Runes mode
```

---

## Repository structure

```
valhallucination/
├── data/
│   ├── raw/          # fetched texts, untouched
│   └── clean/        # stage1.jsonl, stage2.jsonl, dpo.jsonl
├── scripts/          # fetch, clean, chunk, train
├── eval/             # test prompts and baseline outputs
├── checkpoints/      # LoRA adapters
├── runes.py          # Latin → Younger Futhark
└── drakkar.py        # rowing calls
```

---

## Data sources

| Source                                               | Use                                                            |
| ---------------------------------------------------- | -------------------------------------------------------------- |
| [heimskringla.no](https://heimskringla.no)           | Main corpus: Eddic poems, sagas, skaldic verse (MediaWiki API) |
| [Menota](https://www.menota.org)                     | High-quality normalized XML editions (credit required)         |
| [IcePaHC](http://www.linguist.is/icelandic_treebank) | Optional: early Icelandic texts (LGPL; spelling modernized)    |
| Zoëga, _A Concise Dictionary of Old Icelandic_       | Verifying generated Q&A                                        |
| ONP, _Dictionary of Old Norse Prose_                 | Spelling reference                                             |
| Rundata (Samnordisk runtextdatabas)                  | Testing `runes.py` on real inscriptions                        |

The medieval texts are public domain, but modern editions may not be. Every file records its source edition.

---

## Roadmap: first end-to-end pilot run

Goal: run the whole pipeline once on a small dataset (~50–100k words), then scale.

### 0 · Setup

- [ ] Set up Python env and GPU drivers: `nvidia-smi` shows the RTX 5060 Ti with 16 GB (RTX 50 cards need a recent PyTorch build with CUDA 12.8+)
- [ ] Install Unsloth, TRL, PEFT: `import unsloth` works and loads a 4-bit model
- [ ] Create project folders: `data/raw`, `data/clean`, `scripts`, `checkpoints`, `eval`
- [ ] Download Gemma 4 base + instruct: accept the license; pick a size that fits 16 GB with QLoRA

### 1 · Baseline

- [ ] Write 10–15 test prompts: Old Norse openings (_"Einn dag gekk Óðinn út ok..."_) and English questions (_"Who was Odin?"_)
- [ ] Run prompts on untrained Gemma 4 and save to `eval/baseline.jsonl`

### 2 · Data

- [ ] Fetch pilot texts from heimskringla.no: Hávamál, Völuspá, Hrafnkels saga, Gunnlaugs saga ormstungu, Egils saga ch. 1–5
- [ ] Record URL and source edition per text
- [ ] Check spelling standard: everything in normalized Old Norse (ǫ, œ, ø)
- [ ] Clean texts: strip markup, notes, brackets, translations; normalize to Unicode NFC
- [ ] Chunk into `stage1.jsonl`: 1,000–2,000-token chunks with title headers
- [ ] Hold out ~5% as `stage1_eval.jsonl`
- [ ] Count tokens with the Gemma tokenizer; check how ǫ, ð, þ tokenize
- [ ] Read 20 random chunks by hand

### 3 · Stage 1: continued pretraining

- [ ] Configure QLoRA: r=16, train `embed_tokens` + `lm_head`, seq len 1024, packing on, EOS per chunk
- [ ] Smoke test 20 steps: note peak VRAM and tokens/sec
- [ ] Train a few hundred steps: training and eval loss both go down
- [ ] Test plain text continuation against the baseline

### 4 · Stage 2: Q&A fine-tuning

- [ ] Write the Q&A generation prompt, grounded in saga passages (~60% EN→ON, 25% ON→ON, 15% translation)
- [ ] Generate ~200 Q&A pairs with a strong frontier model (check its terms on training other models)
- [ ] Spot-check 10–20 pairs against Zoëga
- [ ] Format into `stage2.jsonl` with the Gemma chat template
- [ ] Train SFT on top of the stage 1 adapter
- [ ] Test: English questions get Old Norse answers and the model stops at a sensible length

### 5 · Direct Prophecy Optimisation

- [ ] Build ~100 preference pairs: correct vs broken grammar, Viking voice vs generic assistant voice
- [ ] Run DPO
- [ ] Compare DPO vs SFT model on the test prompts

### 6 · Output

- [ ] Write `runes.py` (Latin → Younger Futhark) and test on real Rundata inscriptions
- [ ] Write drakkar mode script
- [ ] Build a local Gradio demo with runes / Lindisfarne / drakkar toggles
- [ ] Save adapter (and optionally a GGUF); test loading from a fresh session

### 7 · Review

- [ ] Compare final vs baseline outputs side by side
- [ ] Write lessons learned
- [ ] Plan the scale-up: full heimskringla.no scraper, then Menota

---

## Acknowledgements

Built on [Gemma 4](https://ai.google.dev/gemma) by Google and [Unsloth](https://github.com/unslothai/unsloth). Text sources courtesy of the volunteers behind heimskringla.no and the Menota network.

_Deyr fé, deyja frændr... en orðstírr deyr aldregi._

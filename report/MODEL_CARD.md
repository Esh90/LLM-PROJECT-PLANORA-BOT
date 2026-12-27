---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B
language:
- ur
- en
pipeline_tag: text-generation
tags:
- urdu
- continual-pretraining
- chatml
---

# PlanoraBot: Urdu-Qwen 0.5B

A bilingual Urdu and English assistant built from Qwen2.5-0.5B for the CS 417 Large Language Models semester project
at NUST SEECS.

| Team member | CMS ID |
|---|---|
| Esha Shabbir | 453839 |
| Abeera Amir | 468332 |
| Uswa Khan | 454092 |

## Training

1. **Continual pre-training:** 100M tokens, 75% Urdu from our 1.10 GB curated Urdu corpus (Wikipedia, FineWeb-2,
   CC-100, UFAL, Hum Sub, Wikisource) and 25% English replay from FineWeb-Edu. Full fine-tuning, peak learning rate
   1e-4 with re-warmup and cosine decay, sequence length 1,024, global batch of 32k tokens.
2. **SFT:** 54.7k ChatML conversations (36k Urdu, 18k English) from urdu-instruct, XL-Sum, Aya, alpaca-cleaned and
   Dolly; loss on assistant tokens only, 2 epochs, peak learning rate 2e-5.

Tokenizer: Qwen2.5's original tokenizer (an extended Urdu vocabulary was tested as an ablation and not used).

## Evaluation

| Model | Urdu PPL | English PPL | Replies in Urdu to Urdu | chrF en to ur | chrF ur to en |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 14.86 | 15.88 | 52% | 13.7 | 28.7 |
| **This model** | **4.48** | 25.25 | 97% | **20.1** | 22.0 |

In 150 pairwise comparisons judged by Claude Opus 5.6 with the reply order swapped, this model beats
Qwen2.5-0.5B-Instruct 67% to 29%.

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Esha2006/urdu-qwen2.5-0.5b-instruct")
model = AutoModelForCausalLM.from_pretrained("Esha2006/urdu-qwen2.5-0.5b-instruct")
msgs = [{"role": "system", "content": "You are a helpful bilingual assistant. Answer in the same language as the user: Urdu or English."},
        {"role": "user", "content": "صحت مند زندگی کے لیے تین مشورے دیں۔"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=256, repetition_penalty=1.1)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

## Limitations

At 0.5B parameters the model writes fluent Urdu but often states wrong facts, mistranslates named entities and numbers,
and can add details that aren't in a text it summarises. English quality is below the official instruct model. Don't use
it where factual accuracy matters.

# Semester project plan: bilingual Urdu-English Qwen2.5-0.5B

Team: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417, NUST SEECS.
Deadline: within one week of 25 Dec 2026. Judge credits (Claude) expire 1 Jan 2027: all judging before 31 Dec.

## Compute
Kaggle, 2x Tesla T4 (16 GB, fp16 tensor cores, no fast bf16), 30 GPU-hours per week, 12 h per session.
Kaggle CLI token: C:\Users\BEST BUY COMPUTERS\.kaggle\access_token (user: eshashabbir2004).
Keys for the judge: F:\LLM-Project\.env (ANTHROPIC_API_KEY, GEMINI_API_KEY fallback with gemini-3.5-flash).
Data source on Kaggle: public Drive folder 1waqwYWAJcLJ4_aVgGmRRsYS5OLzR9iRh (train.txt, val.txt, test.txt,
train.bin, val.bin from Assignment 1), checked against SHA-256 in F:\LLM-Assignment1\upload\checksums.txt.

## Design
* Tokenizers: original Qwen2.5 (151,665 tokens) and extended (+8,800 tokens from the 5,000 Urdu words that save
  the most tokens, added as BPE merges). Urdu tokens/word 3.07 -> 1.40 on held-out text. Special tokens move
  after the new tokens; the model-init step copies rows by token string; new rows = mean of Qwen piece rows.
* Sequences: 1,024 tokens, documents packed with <|endoftext|> between them.
* Precision: fp32 master weights, fp16 autocast, GradScaler. Full fine-tuning (embeddings must train for the
  extended vocabulary; LoRA learns less in CPT). Liger fused linear cross-entropy for the 152k-vocab head.
* Metrics: perplexity per Qwen token (required, same tokenizer only) and bits per byte (fair across
  tokenizers); Belebele urd_Arab and eng_Latn accuracy; English held-out bits per byte (forgetting);
  LLM judge on 150 bilingual prompts; language fidelity (reply in the prompt's language); chrF for translation.

## Experiments
| ID | What | Tokenizer | Urdu share | Budget |
|---|---|---|---|---|
| A1-A4 | Q1: Urdu share | original | 100 / 90 / 75 / 50 % | 30M tokens each |
| V1 | tokenizer ablation | extended | 75 % | 30M tokens (same compute as A3) |
| M | main CPT | winner of A3 vs V1 | 75 % | ~150M tokens |
| S0 | Q2: SFT on base | original | - | same SFT data |
| S1 | Q2: SFT on A3 CPT | original | - | same SFT data |
| S2 | final model: SFT on M | winner | - | same SFT data |

## Status
- [x] Tokenizer extension built and verified (tokenizer_ext/extended_5k, compression_curve.json)
- [x] Kaggle GPU + internet verified, keys verified
- [x] GPU throughput benchmark: torch.compile + 8-bit AdamW + grad ckpt, batch 4 x 1024 = 3,600 tok/s per T4 (Liger slower on T4, dropped)
- [ ] Data prep kernel: download corpus from Drive, English replay (FineWeb-Edu), tokenize both tokenizers, pack
- [x] SFT data curation: 54,671 train / 1,115 val conversations (36k Urdu, 18k English), 13.5M tokens
- [x] Eval prompt set (150 prompts, decontaminated) + judge pipeline (Claude Opus 5.6 via Batches, Gemini fallback), tested
- [ ] CPT runs A1-A4, V1, M
- [ ] SFT runs S0-S2
- [ ] Evaluation, judging, analysis
- [ ] Demo (Gradio), HF Hub upload, report (4-6 pages)

## Results log
- A1_u100 (20M tok, orig): Urdu ppl 14.58 -> 4.73 (bpb 1.438 -> 0.834); English ppl 14.62 -> 49.44 (bpb 0.837 -> 1.218). 55.5 min, 6,035 tok/s.
- A2_u90  (20M tok, orig): Urdu ppl 4.82 (bpb 0.844); English ppl 19.85 (bpb 0.933). 51.5 min, 6,512 tok/s.
  => 10% English replay recovers most of the English loss at almost no Urdu cost.
- A3_u75: Urdu ppl 4.97 (bpb 0.860), English ppl 18.04 (bpb 0.903). A4_u50: Urdu 5.30 (0.894), English 16.79 (0.881).
- V1_ext_u75 (same 20M tokens, extended vocab): Urdu bpb 0.994, English bpb 0.956: worse than A3 on both, gap widening.
  Cause: 8,800 mean-initialised whole-word embeddings (tied input/output) start badly calibrated (Urdu ppl 4,271 at
  step 0) and 20M tokens are too few to learn them; shared-embedding updates also cost English.
  DECISION: main CPT (M_main, 100M tokens, 75% Urdu) uses the ORIGINAL tokenizer. Launched.

### Q2 SFT (done 2026-12-25)
Same data (54.7k convs, 3,045 over 1024 tokens dropped), 2 epochs, lr 2e-5, seed 1234, ~76 min each on 2x T4.

| Run | init | val loss ur (start -> end) | val loss en (start -> end) |
|---|---|---|---|
| S0_direct | Qwen2.5-0.5B base | 2.357 -> 0.783 | 1.775 -> 1.462 |
| S1_cpt | A3_u75 (20M CPT tokens) | 1.479 -> 0.662 | 2.014 -> 1.566 |

CPT then SFT wins on Urdu (-0.12 nats/token) and costs English (+0.10), same trade-off as Q1. Judge will decide on generations.
Eval kernel urdu-qwen-12-eval-a pushed (base, instruct, S0, S1 full; A1-A4, V1 ppl+belebele). urdu-qwen-13-eval-b prepared for M_main + S2_final.

### Main CPT M_main (done 2026-12-25, 257 min)
100M tokens, 75% Urdu, original tokenizer. Final: Urdu ppl 4.03 / bpb 0.747 (A3 at 20M: 4.97 / 0.860); English ppl 20.2 / bpb 0.939 (A3: 18.0 / 0.903, base 14.6 / 0.837).
Urdu keeps improving with 5x data; English drift grows despite 25% replay (worst ~22.6 at step 1600, partial recovery after). S2_final pushed from M_main.

### Final eval + judge (done 2026-12-25)
S2_final: Urdu ppl 4.48, English ppl 25.2, Urdu fidelity 97%, chrF en2ur 20.1 / ur2en 22.0. M_main (eval kernel): Urdu ppl 4.15, English 21.8.
Judge (Opus 5.6 batch, 1,650 requests, ~$5): pointwise Urdu/English means: base 1.05/2.79, instruct 1.03/4.47, S0 1.77/3.92, S1 1.97/3.71, S2 1.97/3.56.
Pairwise (order swapped): S2 vs Instruct 67/5/29; S1 vs S0 52/13/35; S2 vs S1 37/21/41.
Reading: CPT+SFT > direct SFT (Q2 yes). 5x more CPT lowers ppl but not judged quality (diminishing returns, English drift).

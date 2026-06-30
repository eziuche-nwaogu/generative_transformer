# Generative AI & Transformers Pipeline
### Text Analysis and Generation — Discovery-to-Action (DTA) Strategy

## Project Overview

This project explores state-of-the-art pre-trained language models using Python and the HuggingFace `transformers` library. It walks through initializing pipeline APIs for **sentiment analysis**, **text generation**, and **summarization**, evaluating model outputs for nuance and limitations, and translating generative AI capabilities into a scalable customer support workflow — all structured around the **Discovery-to-Action (DTA) framework**.

## Dataset / Inputs

**No external dataset download is required.** This project uses HuggingFace's `pipeline()` API, which loads pre-trained model weights directly from the HuggingFace Hub the first time each pipeline is initialized (requires an internet connection on first run; weights are cached locally afterward).

The actual "data" processed in the notebook is small, self-authored sample text, already included inline in `generative_ai_pipeline.ipynb`:

| Task | Input | Source |
|---|---|---|
| Sentiment Audit | 5 test sentences (1 sarcastic) | Hand-written, included in notebook |
| Text Generation | 1 customer-support-style prompt | Hand-written, included in notebook |
| Summarization | 1 ~150-word sample news article | Hand-written, included in notebook |

Feel free to swap in your own sentences, prompt, or a real news article (e.g., from BBC, Reuters, AP) — the pipelines will work identically on any text input.

## Libraries Used

| Library | Purpose |
|---|---|
| `transformers` | HuggingFace library providing the `pipeline()` API and pre-trained models |
| `torch` | PyTorch backend used by the transformer models |

Install with:

```bash
pip install transformers torch
```

## Pipeline Configurations

| Pipeline | Task | Default Model | Architecture |
|---|---|---|---|
| `sentiment-analysis` | Binary sentiment classification | DistilBERT (fine-tuned on SST-2) | Encoder-only (BERT family) |
| `text-generation` | Free-form autoregressive text generation | GPT-2 | Decoder-only (GPT family) |
| `summarization` | Abstractive text summarization | DistilBART (fine-tuned on CNN/DailyMail) | Encoder-decoder (BART family) |

## Discovery-to-Action (DTA) Workflow

### 1. Discovery Phase
- Install and verify `transformers` / `torch` and check environment (Python version, GPU availability)
- Initialize the three pipelines and explore their default model architectures and intended use cases

### 2. Technical Phase (Implementation)
- **The Audit:** Run 5 test sentences (including 1 sarcastic example) through `sentiment-analysis` to evaluate the model's ability to detect literal vs. ironic sentiment
- **The Creator:** Run a domain-specific customer-support prompt through `text-generation`, constrained to `max_length=50`, and evaluate coherence and topical relevance
- **The Executive Summary:** Run a 100–200 word sample article through `summarization`, constrained to a 20–30 word output, and evaluate coherence and key-point retention

### 3. Action Phase
- Explain pre-training vs. fine-tuning in plain, non-jargon language
- Design a business workflow combining all three pipelines to streamline a 1,000-ticket/day customer support queue
- Identify hallucination and bias risks observed in the outputs and discuss responsible AI usage recommendations for enterprise deployment

## Key Findings

- **Sentiment analysis** performs reliably on literal, unambiguous text but is vulnerable to **sarcasm/irony**, since the model scores surface-level lexical cues rather than pragmatic intent — a meaningful risk if used to triage real customer tickets.
- **Text generation** with a base (non-fine-tuned) GPT-2 model can produce fluent, on-tone continuations from a well-designed prompt, but is also prone to **hallucination** — generating specific-sounding but unverified details (dates, policies, promises) with no factual grounding.
- **Summarization** with BART is abstractive (it generates new phrasing rather than copying verbatim), which is powerful but means outputs should be spot-checked against the source text to ensure key points and meaning are preserved accurately.
- **Pre-training vs. fine-tuning:** Pre-training builds broad, general language competence from massive unlabeled text; fine-tuning adapts that general competence to a narrow, specific task using a smaller labeled dataset. This explains why the sentiment model (fine-tuned) is more reliably accurate on its task than the raw GPT-2 generation model (not fine-tuned for support tickets).

## Business Application

A proposed workflow for a high-volume (1,000 tickets/day) customer support queue:

1. **Triage** every incoming ticket through sentiment analysis to flag high-priority, negative-sentiment cases for senior agents
2. **Compress** long ticket threads into short briefs using summarization, so agents grasp context quickly
3. **Draft** first-pass responses for routine inquiries using a domain-fine-tuned generation model
4. **Human review** of all AI-drafted responses before they reach a customer, especially anything involving commitments (refunds, dates, compensation)
5. **Feedback loop** — log agent edits to AI drafts and use them to periodically re-fine-tune the generation model

## Responsible AI Considerations

- Treat generative AI outputs as **drafts and decision-support signals**, not final answers, especially in customer-facing contexts
- Maintain **human-in-the-loop** review at every step where inaccurate information could cause financial, legal, or trust-related harm
- Regularly **audit outputs** for bias (e.g., differential sentiment scoring across dialects or phrasing styles) and hallucination (fabricated facts presented confidently)
- Prefer **fine-tuned, domain-specific models** over raw general-purpose models for any task where factual accuracy is critical

## Repository Contents

```
.
├── generative_ai_pipeline.ipynb   # Full notebook: code + markdown explanations + outputs
└── README.md                      # This file
```

## How to Run

1. Clone this repository
2. Install dependencies: `pip install transformers torch`
3. Open `generative_ai_pipeline.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab
4. Run all cells (first run will download pre-trained model weights from HuggingFace Hub — requires internet access)
5. Optionally replace the sample sentences, prompt, and article in the notebook with your own text

## Known Issue: `transformers` v5 and the Summarization Pipeline

As of **`transformers` v5**, HuggingFace removed the `pipeline("summarization")` shortcut (along with `translation` and `text2text-generation`), in favor of using instruction-tuned chat models with `text-generation` instead. If your environment (e.g., a freshly-provisioned Colab runtime) has `transformers` v5+ pre-installed, calling `pipeline("summarization")` directly will raise:

```
KeyError: "Unknown task summarization, available tasks are [...]"
```

**This notebook handles it automatically** — the pipeline initialization cell detects whether `pipeline("summarization")` is available and, if not, falls back to building the summarizer manually with `AutoModelForSeq2SeqLM` and the same default model (`sshleifer/distilbart-cnn-12-6`) the old pipeline used, wrapped so the rest of the notebook works unchanged.

If you'd rather use the native pipeline shortcut directly, you can instead pin an older transformers version before installing:

```bash
pip install "transformers<5" torch
```

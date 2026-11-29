# Vietnamese Semantic Chunking for RAG

A Vietnamese NLP research project that combines semantic boundary scoring, sentence-linking rules, and adaptive context overlap to prepare documents for retrieval-augmented generation.

The project includes a configurable Streamlit demo, a reusable retrieval pipeline, and a controlled comparison with the Max–Min semantic chunker. On the original-context view of Vietnamese XQuAD, the proposed method reaches **91.85% Evidence Recall@5**, compared with **86.94%** for Max–Min. The comparison also reports the long-document setting, where Max–Min performs better.

**Stack:** Python · Sentence Transformers · PyTorch · NumPy · Streamlit · Ollama

[Quick start](#quick-start) · [Benchmark results](#benchmark-results) · [Run the benchmark](#run-the-benchmark) · [Documentation](#documentation)

## Why this project

Splitting documents at arbitrary positions can separate an answer from its supporting context. For Vietnamese, expressions such as “nếu–thì” and “tuy–nhưng” provide additional clues that adjacent sentences belong together.

This project explores how those clues can complement multilingual sentence embeddings and chunk-length preferences. It evaluates both evidence retrieval and context cost, so improvements can be assessed alongside the amount of text returned to the generator.

## Features

- **Semantic boundary scoring:** combines local changes in cosine similarity, a chunk-length score, and a penalty for matched Vietnamese sentence-linking patterns.
- **Adaptive overlap:** carries zero, one, or two trailing sentences into the next chunk based on similarity across the boundary.
- **Controlled baseline comparison:** adapts Max–Min to the same sentence splitter, encoder, corpus, and cosine retriever.
- **Interactive RAG demo:** compares chunkers, adjusts parameters, inspects retrieved evidence, generates answers through local Ollama, and exports session results as JSON.
- **Reproducible evaluation:** stores per-question rankings, failure diagnoses, configurations, input/source hashes, and paired bootstrap summaries.

## How it works

```mermaid
flowchart LR
    A[Vietnamese documents] --> B[Sentence splitting]
    B --> C{Chunking strategy}
    C --> D[Semantic scoring and adaptive overlap]
    C --> E[Max–Min baseline]
    D --> F[Shared MiniLM encoder]
    E --> F
    F --> G[In-memory cosine index]
    Q[Question] --> F
    G --> H[Top-k evidence retrieval]
    H --> I[Retrieval evaluation]
    H --> J[Optional Ollama generation]
```

The proposed chunker scores eligible boundaries in the long-text branch using:

```text
score = 0.5 × semantic_score + 0.3 × size_score − 0.6 × linking_risk
```

Current defaults use minimum/target/maximum lengths of **120/180/240 whitespace-separated units**, a raw semantic-drop threshold of **0.30** for optional cuts, and overlap thresholds of **0.30/0.55**. These lengths are distinct from model tokens; the final chunk may exceed the maximum after overlap or when no eligible boundary exists.

The semantic/size ratio was selected within a 54-configuration weight grid, part of a 180-configuration development study. The risk penalty was retained among tied values; the study does not establish every default as optimal. See the [method](docs/METHOD.md) and [parameter evidence](THAM_SO_VA_MINH_CHUNG.md).

## Quick start

The project has been run with **Python 3.13.5 on Windows**. Run the following commands from the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open **http://localhost:8501**, paste Vietnamese text, choose a chunking strategy, and build the index. Inspect the resulting chunks before querying them. The first model load downloads `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; subsequent runs can use the local cache. Core chunking and retrieval do not require an API key or a running LLM service.

For answer generation, run Ollama locally with the **`qwen2.5:3b`** model available at **http://localhost:11434**. The app calls it when you click **Trả lời**. It uses temperature `0` and an output limit of `512` tokens. The app does not start Ollama or download the generation model.

On macOS/Linux, create the environment with `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. These commands have not been validated on those platforms.

## Benchmark results

Evaluation uses a local retrieval adaptation of **Vietnamese XQuAD**: 1,190 questions from 240 contexts across 48 source titles. A title-disjoint split assigns 233 questions to development and **957 questions from 38 source titles** to evaluation.

Both methods use the same multilingual MiniLM encoder and corpus-wide cosine retrieval. The two input views contain the same questions and source content; they are alternative document organizations, rather than independent datasets.

| Input view               | Method   | Chunks | Evidence Recall@5 |            MRR@5 |
| ------------------------ | -------- | -----: | ----------------: | ---------------: |
| Original contexts        | Max–Min |    583 |            86.94% |           0.7421 |
| Original contexts        | Proposed |    226 |  **91.85%** | **0.8057** |
| Same-title concatenation | Max–Min |    556 |  **85.27%** | **0.7259** |
| Same-title concatenation | Proposed |    191 |            80.67% |           0.6553 |

The proposed method improves Recall@5 by **4.91 percentage points** on original contexts and trails by **4.60 points** on concatenated documents. Its average top-5 context is approximately **2.17×** and **2.52×** larger, respectively. Results are from the current `0.5/0.3/0.6` configuration.

**Scope of the results:** Evidence Recall@5 measures whether one of the top five chunks contains the complete labeled evidence from the correct document. Evidence labels are derived automatically from source answers. This benchmark evaluates retrieval; generated-answer quality has not been scored. The encoder input limit is 128 model tokens, and many proposed chunks exceed it. Earlier test results had already been inspected before the development study, so these runs require confirmation on a new corpus.

Sources: [verified metrics](evaluation/results/scientific_paper_current/metrics_verified.csv), [run protocol](evaluation/results/scientific_paper_current/protocol.json), [token diagnostics](evaluation/results/scientific_paper_current/tokenizer_summary.csv), and [full experiment guide](docs/EXPERIMENTS.md).

## Run the benchmark

For retrieval-only use, install `requirements.txt` instead of the GUI requirements. The GUI installation above already includes the core dependencies.

Use explicit dataset paths and a new output directory:

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluation/compare_rag.py --documents data/benchmark/xquad_vi/paragraph/test/documents.json --questions data/benchmark/xquad_vi/paragraph/test/questions.json --output-dir evaluation/results/local_paragraph_test
```

Replace `paragraph` with `article` and choose another output directory to evaluate concatenated documents. Running the CLI without dataset arguments uses the small development pilot.

Each run writes `rag_comparison.json` and `rag_comparison.csv`, including aggregate metrics and per-question retrieval details. Add `--ollama` to generate answers through the local service; answer quality is not scored automatically. A complete two-method test run would issue 1,914 generation requests.

See [experiment instructions](docs/EXPERIMENTS.md) for bootstrap summaries, the development sensitivity study, and the archived pilot experiments.

## Upgraded chunking and context-budget smoke run

The legacy command above keeps MiniLM, regex sentence splitting, whitespace length units, and the historical two-method comparison. For an upgraded run, first derive token thresholds and the matched-length baseline from the title-disjoint **dev** split only. Use a fresh config path because calibration refuses to overwrite existing files:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evaluation.calibrate_upgraded_config --encoder intfloat/multilingual-e5-base --device cpu --output evaluation/configs/e5_base_dev_run_01.json
```

Then run all five chunkers on a small dev slice before any full evaluation. Each run uses one encoder for chunking and retrieval, ranks the full corpus, measures 400/800-token context budgets with the fixed MiniLM budget tokenizer, and writes into a new output directory:

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluation/compare_rag.py --chunking-config evaluation/configs/e5_base_dev_run_01.json --methods fixed180 matched paragraph maxmin proposed --smoke-dev --smoke-documents 5 --output-dir evaluation/results/e5_base_smoke_run_01
```

The encoder choices are `legacy`, `e5-small`, `e5-base`, and `bge-m3`. The upgraded config records the model revision, tokenizer, actual model window, CPU/CUDA device, prefixes, and batch size. The `split` overflow policy indexes each in-window slice as a separate chunk. The `pool` policy encodes every slice and combines the vectors by slice token count, keeping the original chunk in retrieval. Set `--overflow-policy error` to reject overlong input or `truncate` to run an explicitly truncated comparison.

The 400/800 context results use the complete retrieval ranking and stop before the first chunk that would exceed the budget. `--budget-policies` can add separately reported `skip_overflow` or `truncate_last_chunk` sensitivity runs. Budget counting uses the full sequence of retrieved text, including repeated overlap, separators and tokenizer special tokens. The query and prompt instructions are outside that budget.

## Reproduce and verify the 512-token benchmark

The review runner defaults to Multilingual E5-small with a 512-token encoder window, underthesea sentence splitting and model-token chunk sizes. It matches the fixed-size baseline on XQuAD dev by comparing the achieved mean token length. It then evaluates six methods on each XQuAD test view and the Vietnamese MLQA sample, plus an R-on/R-off comparison on the [24 linked-clause cases](data/benchmark/linked_clauses.json).

Download `MLQA_V1.zip` from the [official MLQA project](https://github.com/facebookresearch/MLQA/blob/main/README.md). The runner verifies the SHA-256 of the Vietnamese test file before sampling. MLQA text and questions included in the compressed evidence are derived from the Vietnamese test data by Lewis et al., licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The benchmark derives evidence spans from source answer offsets.

```powershell
python -m evaluation.review_benchmark --mlqa-zip path/to/MLQA_V1.zip --output-dir evaluation/results/review_local
python -m evaluation.verify_review_evidence evaluation/results/review_local --output evaluation/results/review_local/verification.json
```

By default the MLQA view skips the first 300 eligible contexts used in the earlier preview and evaluates the next 1,000. To reproduce the additional held-out slice, pass `--views mlqa --mlqa-skip 1300 --mlqa-contexts 300` and use a separate output directory. Use `--budget-policy skip_overflow` for a separate run that considers lower-ranked chunks after an oversized chunk.

The [full benchmark results](evaluation/results/review_512_20261129), [held-out MLQA results](evaluation/results/review_mlqa_heldout_20261129), and [corrected E5-base smoke results](evaluation/results/upgraded_smoke_e5base_budget_fixed_20261129) use separate directories. The review results include CSV summaries, a gzip JSON with the indexed chunks and selections per question, and the exact protocol and hashes. The verifier reconstructs every selected context from its chunk IDs and recounts the text independently of model inference. The archive includes an [earlier smoke run whose saved token counts matched on recount](evaluation/results/upgraded_smoke_e5base_20261129) and [a separate run affected by 128-token truncation](evaluation/results/upgraded_smoke_e5base_20261129_final).

## Use the chunker in Python

Run from the repository root:

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / "src"))
from semantic_chunker import semantic_chunk

text = (
    "Chia tài liệu thành các đoạn giúp hệ thống lập chỉ mục nội dung. "
    "Mỗi đoạn cần giữ đủ ngữ cảnh để biểu diễn thông tin liên quan. "
    "Người dùng có thể truy xuất các đoạn bằng một câu hỏi tiếng Việt."
)
chunks: list[str] = semantic_chunk(text)
for index, chunk in enumerate(chunks, start=1):
    print(f"Chunk {index}: {chunk}")
```

The function returns an ordered `list[str]`. Short inputs may remain a single chunk. The retrieval pipeline accepts an injected chunker, making it possible to compare strategies while sharing the downstream encoder and retriever.

## Validation

The full test suite includes the historical LlamaIndex adapter. Install its optional dependency before running all tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-benchmark.txt
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

Tests cover boundary scoring, overlap behavior, baseline decisions, retrieval matching, configuration isolation, dataset integrity, and the Ollama adapter. Historical pilot expectations and their known differences from the current configuration are documented in the [experiment guide](docs/EXPERIMENTS.md).

## Project structure

```text
src/                         Proposed chunker and reusable RAG components
baselines/                   Max–Min and historical LlamaIndex adapters
gui/                         Per-session chunker configuration
evaluation/                  Benchmark, metrics, and sensitivity study
evaluation/results/          Saved results and provenance
data/benchmark/              Pilot data and Vietnamese XQuAD adaptation
tests/                       Unit tests
scripts/                     Dataset, evidence, and manuscript utilities
docs/                        Method, experiment guide, and archived notes
streamlit_app.py             Interactive application
BAO_CAO.md                   Vietnamese scientific manuscript source
THAM_SO_VA_MINH_CHUNG.md      Detailed parameter evidence
```

## Documentation

- [Method and baseline](docs/METHOD.md) — algorithm, active parameters, and implementation details.
- [Experiments and reproducibility](docs/EXPERIMENTS.md) — datasets, commands, current artifacts, and interpretation.
- [Scientific manuscript in Vietnamese](BAO_CAO.md) · [Word manuscript](docs/report/Bao_Cao.docx).
- [Parameter evidence](THAM_SO_VA_MINH_CHUNG.md) — weight search, thresholds, ablations, and limitations.
- [Dataset documentation](data/benchmark/xquad_vi/README.md) — source, split, schema, and annotation limitations.
- [Historical experiments](docs/archive/README.md) — earlier baselines and results retained for traceability.

## Author and attribution

**Vương Đức Hùng** — sole developer.  
Faculty of Information Technology, University of Transport and Communications.

The Max–Min baseline follows Kiss, Nagy, and Szilágyi, *Max–Min semantic chunking of documents for RAG application* (2025); its implementation reference is documented in the [method guide](docs/METHOD.md). Vietnamese XQuAD source data and the local conversion are distributed under **CC BY-SA 4.0**; see the [dataset attribution](data/benchmark/xquad_vi/README.md) and [license text](data/benchmark/xquad_vi/source/CC-BY-SA4.0.txt).

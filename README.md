# Phân đoạn văn bản tiếng Việt theo ngữ nghĩa kết hợp overlap động cho truy xuất trong RAG

A Vietnamese NLP research project that combines semantic boundary scoring, a chunk-length preference, and dynamic sentence overlap for evidence retrieval in RAG.

The final evaluation reruns the proposed method with **γ = 0** on Vietnamese XQuAD and MLQA. It compares five baselines and five component ablations under two context-budget policies. The Streamlit demo is available for interactive inspection. [Final research summary](FINAL_RESEARCH_SUMMARY.md).

**Stack:** Python · Sentence Transformers · PyTorch · NumPy · Streamlit · Ollama

[Quick start](#quick-start) · [Benchmark results](#benchmark-results) · [Run the benchmark](#run-the-benchmark) · [Documentation](#documentation)

## Why this project

Splitting documents at arbitrary positions can separate an answer from its supporting context. The project tests whether sentence embeddings, length control, and overlap preserve evidence under a fixed retrieval context budget.

## Features

- **Semantic boundary scoring:** combines a local change in cosine similarity with a chunk-length score.
- **Adaptive overlap:** carries zero, one, or two trailing sentences into the next chunk based on similarity across the boundary.
- **Controlled baseline comparison:** adapts Max–Min to the same sentence splitter, encoder, corpus, and cosine retriever.
- **Interactive RAG demo:** compares chunkers, adjusts parameters, inspects retrieved evidence, generates answers through local Ollama, and exports session results as JSON.
- **Reproducible evaluation:** stores per-question top-five rankings and context selections, failure diagnoses, configurations, source hashes, and paired bootstrap summaries.

## How it works

```mermaid
flowchart LR
    A[Vietnamese documents] --> B[Sentence splitting]
    B --> C{Chunking strategy}
    C --> D[Semantic scoring and adaptive overlap]
    C --> E[Max–Min baseline]
    D --> F[Shared configurable encoder]
    E --> F
    F --> G[In-memory cosine index]
    Q[Question] --> F
    G --> H[Top-k evidence retrieval]
    H --> I[Retrieval evaluation]
    H --> J[Optional Ollama generation]
```

The proposed chunker scores eligible boundaries in the long-text branch using:

```text
score = 0.5 × semantic_score + 0.3 × size_score
```

The final benchmark uses minimum/target/maximum core lengths of **129/194/259 E5-small content tokens**, a raw semantic-drop threshold of **0.30** for optional cuts, and overlap thresholds of **0.30/0.55**. The final indexed chunk may exceed the maximum when overlap is added or when the chunker keeps the remainder for lack of an eligible cut.

The semantic/size ratio came from the development study. Risk Penalty remains available through `chunking.risk_weight` for historical experiments. Earlier ablations showed no change in cuts on 24 synthetic documents and seven natural excerpts. The project has yet to establish a retrieval benefit from R. [Method](docs/METHOD.md) · [Historical risk evidence](REVIEW_SUMMARY.md).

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

The final run uses the pinned Multilingual E5-small 512-token setup, underthesea and a shared cosine retriever. Vietnamese XQuAD test contains 957 questions across 38 source articles. The paragraph and article views reorganize the same questions and source text. Vietnamese MLQA adds a 1,000-context sample and a separate 300-context slice. The MLQA slices share 81 source article titles.

At an **800-token** context budget with `skip_overflow`, these are the single-chunk evidence hit rates.

| Corpus | Proposed | Highest-scoring baseline |
|---|---:|---:|
| XQuAD article | 92.69% | Paragraph 96.55% |
| XQuAD paragraph | 96.97% | Fixed-size 180 96.87% |
| MLQA 1,000 contexts | 79.40% | Max–Min capped 79.40% |
| MLQA 300-context slice | 82.35% | Max–Min capped 84.41% |

On XQuAD article, original Max–Min scores **0.00% at 400 tokens under both policies**. Its shortest indexed chunk costs 575 context tokens. At 800 tokens, continuing past oversized chunks raises its hit rate from 9.09% to 11.29%. Proposed trails the paragraph baseline on the article view. In the component ablation, **No Overlap raises budgeted single-chunk recall in all 16 view × budget × policy comparisons** against Proposed. [All methods and both policies](evaluation/results/final_research_20261130/budget_metrics.csv) · [Paired source-article bootstrap](evaluation/results/final_research_20261130/paired_source_bootstrap.csv).

A hit requires one selected chunk to contain the complete labeled evidence from the correct document. The final run also measures evidence coverage across multiple selected chunks. The benchmark measures retrieval with source-derived labels. [Final research summary](FINAL_RESEARCH_SUMMARY.md) · [Protocol](evaluation/results/final_research_20261130/main/protocol.json) · [Historical risk review](REVIEW_SUMMARY.md) · [Earlier MiniLM evidence](evaluation/results/scientific_paper_current/metrics_verified.csv).

## Run the benchmark

The final run uses [the zero-risk configuration](evaluation/configs/final_e5_small_underthesea.json). Follow the commands in the [final reproducibility guide](FINAL_RESEARCH_SUMMARY.md#14-lệnh-tái-lập) to run all four views, both policies, and the component ablations in a new artifact directory.

### Historical entry points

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

The encoder choices are `legacy`, `e5-small`, `e5-base`, and `bge-m3`. The upgraded config records the model revision, tokenizer, actual model window, CPU/CUDA device, prefixes, and batch size. **Encoder overflow** counts inputs whose full token length, including role prefix and special tokens, exceeds the model window. **Actual truncation** counts overlong inputs submitted under the explicit `truncate` policy. The `split` policy indexes in-window slices as separate chunks. With `pool`, the encoder encodes every non-overlapping, lossless tokenizer-offset slice with its role prefix. It averages the slice vectors using `max(1, content token count)` as the weight, excluding prefix and special tokens, then L2-normalizes the result when requested. Retrieval keeps one vector and the original full text and source span per chunk. The context budget still charges for the full text.

The 400/800 context results use the complete retrieval ranking and stop before the first chunk that would exceed the budget. `--budget-policies` can add separately reported `skip_overflow` or `truncate_last_chunk` sensitivity runs. Budget counting uses the full sequence of retrieved text, including repeated overlap, separators and tokenizer special tokens. The query and prompt instructions are outside that budget.

## Reproduce the historical 512-token benchmark

The review runner defaults to Multilingual E5-small with a 512-token encoder window, underthesea sentence splitting and model-token chunk sizes. It matches the fixed-size baseline on XQuAD dev by comparing the achieved mean token length. It then evaluates six methods on each XQuAD test view and the Vietnamese MLQA sample, plus an R-on/R-off comparison on the [24 linked-clause cases](data/benchmark/linked_clauses.json).

Download `MLQA_V1.zip` from the [official MLQA project](https://github.com/facebookresearch/MLQA/blob/main/README.md). The runner verifies the SHA-256 of the Vietnamese test file before sampling. MLQA text and questions included in the compressed evidence are derived from the Vietnamese test data by Lewis et al., licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The benchmark derives evidence spans from source answer offsets.

```powershell
python -m evaluation.review_benchmark --mlqa-zip path/to/MLQA_V1.zip --output-dir evaluation/results/review_local
python -m evaluation.verify_review_evidence evaluation/results/review_local --output evaluation/results/review_local/verification.json
```

By default the MLQA view skips the first 300 eligible contexts used in the earlier preview and evaluates the next 1,000. To reproduce the additional held-out slice, pass `--views mlqa --mlqa-skip 1300 --mlqa-contexts 300 --batch-size 12 --threads 3` and use a separate output directory. Pass `--compare-budget-policies` to evaluate `stop_before_overflow` and `skip_overflow` on the same complete rankings. With `skip_overflow`, the selector continues scanning after a chunk exceeds the remaining budget. [Complete follow-up commands](docs/EXPERIMENTS.md).

The [full benchmark results](evaluation/results/review_512_20261129), [held-out MLQA results](evaluation/results/review_mlqa_heldout_20261129), and [corrected E5-base smoke results](evaluation/results/upgraded_smoke_e5base_budget_fixed_20261129) use separate directories. The review results include CSV summaries, a gzip JSON with the indexed chunks and selections per question, and the exact protocol and hashes. The verifier reconstructs every selected context from its chunk IDs and recounts the text independently of model inference. The archive includes an [earlier smoke run whose saved token counts matched on recount](evaluation/results/upgraded_smoke_e5base_20261129) and [a separate run affected by 128-token truncation](evaluation/results/upgraded_smoke_e5base_20261129_final).

## Use the chunker in Python

Run from the repository root:

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / "src"))
from chunking_config import ChunkingConfig
from semantic_chunker import semantic_chunk

text = (
    "Chia tài liệu thành các đoạn giúp hệ thống lập chỉ mục nội dung. "
    "Mỗi đoạn cần giữ đủ ngữ cảnh để biểu diễn thông tin liên quan. "
    "Người dùng có thể truy xuất các đoạn bằng một câu hỏi tiếng Việt."
)
chunks: list[str] = semantic_chunk(text, config=ChunkingConfig(risk_weight=0.0))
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
data/benchmark/              Pilot data, natural relations, and Vietnamese XQuAD
tests/                       Unit tests
scripts/                     Dataset, evidence, and manuscript utilities
docs/                        Method, experiment guide, and archived notes
streamlit_app.py             Interactive application
REVIEW_SUMMARY.md            Follow-up results and evidence for the Word report
```

## Documentation

- [Method and baseline](docs/METHOD.md) — algorithm, active parameters, and implementation details.
- [Final research summary](FINAL_RESEARCH_SUMMARY.md) — all final tables, reproducibility commands, and Word update notes.
- [Chunk illustration](evaluation/results/final_research_20261130/illustration/chunk_boundaries.svg) and [annotated chunk text](evaluation/results/final_research_20261130/illustration/chunk_example.md).
- [Historical experiment guide](docs/EXPERIMENTS.md) and [earlier Word manuscript](docs/report/Bao_Cao.docx).
- [Natural-relation pilot](data/benchmark/natural_relations/README.md) — source attribution, evidence spans, sentence boundaries, and negative pairs.
- [Dataset documentation](data/benchmark/xquad_vi/README.md) — source, split, schema, and annotation limitations.
- [Historical experiments](docs/archive/README.md) — earlier baselines and results retained for traceability.

## Author and attribution

**Vương Đức Hùng** — sole developer.  
Faculty of Information Technology, University of Transport and Communications.

The Max–Min baseline follows Kiss, Nagy, and Szilágyi, *Max–Min semantic chunking of documents for RAG application* (2025); its implementation reference is documented in the [method guide](docs/METHOD.md). Vietnamese XQuAD source data and the local conversion are distributed under **CC BY-SA 4.0**; see the [dataset attribution](data/benchmark/xquad_vi/README.md) and [license text](data/benchmark/xquad_vi/source/CC-BY-SA4.0.txt).

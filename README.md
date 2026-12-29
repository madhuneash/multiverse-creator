# Multiverse Creator

Ask cited questions about your own books, then turn them into new crossover novels. The LLM, embeddings and storage all run on your machine.

## Setup (Windows PowerShell)

Run these from this folder, one at a time.

1. Create the environment and install the packages:

   ```powershell
   uv venv --python 3.12
   uv pip install -r requirements.txt
   ```

2. Check `.env`. It holds your LLM settings. If you don't have one, create it with `Copy-Item .env.example .env`.

3. Make sure your LLM server is running, then check that the app can find it:

   ```powershell
   .venv\Scripts\python -c "from src.llm import discover_model; print(discover_model())"
   ```

4. Start the app, then open http://localhost:8501:

   ```powershell
   .venv\Scripts\python -m streamlit run app.py
   ```

Any OpenAI-compatible server works: llama.cpp, Ollama, LM Studio or vLLM. The first book you add also downloads the embedding and reranker models from Hugging Face (several GB). After that, only web scraping uses the network.

### Settings that matter

| Setting | Meaning |
|---|---|
| `LOCAL_BASE_URL` | Server address, ending in `/v1` |
| `LOCAL_MODEL_NAME` | `auto` uses whatever the server is running |
| `LOCAL_API_KEY_FILE` | Path to a file holding the server's key, with forward slashes. A key in WSL looks like `//wsl.localhost/Ubuntu-24.04/home/<user>/...` |
| `LLM_THINKING` | `off` is much faster on reasoning models such as Qwen |
| `LLM_PRESENCE_PENALTY` | `0` suits JSON and long prose. Blank keeps the server's value |
| `NUM_CTX` | Must not exceed the server's own context size |

## Workflow

1. **Library**: add PDFs or a URL. Each book is chunked, embedded and read section by section into a Story Bible and knowledge graph. If it stops, press **Resume**.
2. **Q&A**: choose books and ask. Citations that match no retrieved passage are removed.
3. **Studio**: choose the Main Book, guests, length and directive. Review and edit the outline, then generate. Each chapter is saved as soon as it is approved, so you can pause, resume or rewind.

"Book 1" in a directive means the number shown in the Library.

## Things to know

- **Context size.** Ollama's `/v1` endpoint ignores a per-request `num_ctx`. By default the app registers an alias named `mvc-<model>-ctx<N>` that shares the original weights and applies `NUM_CTX`. Set `OLLAMA_APPLY_NUM_CTX=false` to stop this. For other servers, set the context length in the server and match `NUM_CTX` to it.
- **GPU memory.** A larger context needs more VRAM. If generation is slow, lower `NUM_CTX` or use a smaller model.
- **Scanned PDFs** need OCR first.
- **One window.** Qdrant's local mode allows one running copy of the app per data folder.
- **Rights.** Use books you may process, and check the rights before publishing a novel built on someone else's characters.

## Layout

| Path | Purpose |
|---|---|
| `src/llm.py` | Model discovery, structured output, defensive JSON parsing |
| `src/ingestion/` | PDF and web loaders, cleaning, chunking |
| `src/extraction/` | Map-reduce Story Bible and graph |
| `src/storage/` | Qdrant, NetworkX, embeddings, library |
| `src/rag_agent/` | Hybrid retrieval and Q&A graph |
| `src/planning/` | Directive interpreter, arc compressor, architect |
| `src/generation/` | Cyclic chapter engine and checkpoints |
| `src/export/` | Markdown and EPUB |

Run the tests with `.venv\Scripts\python -m pytest`. They use a fake LLM server and need no models.

### Evals

Tests say whether something works; evals say how often. They use two short stories written for this repository, in a
temporary library, never yours:

```powershell
.venv\Scripts\python evals\run.py --part search   # the right chapter found; needs only the embedding model
.venv\Scripts\python evals\run.py                 # also answers and character notes; needs the LLM server, and is slow
```

| Part | What is scored |
|---|---|
| Search | The right chapter comes first, or in the first three |
| Answers | Right facts, right chapter cited, "not covered" said when the books don't say, no invented citation |
| Notes | The main characters are in the Story Bible |

Latest scores, with a 27B model running locally. The sets are small, so one answer can move a score by several points:

| Measure | Score |
|---|---|
| Right chapter found first / in the first three | 81% / 94% |
| Facts right in answers | 94% |
| Right chapter cited, no invented citations | 100% |
| Says so when the books don't cover it | 100% |
| Main characters in the Story Bible | 100% |

The scores are compared with `evals/baseline.json`, and the run fails when one drops. `--save-baseline` keeps new ones.

## Licence

The code in this repository is under the [MIT licence](LICENSE). Its dependencies keep their own licences. Two of them use the AGPL: PyMuPDF, which reads PDFs (AGPL or a commercial licence), and EbookLib, which exports EPUB files. Check their terms before you distribute or host an app that includes them.

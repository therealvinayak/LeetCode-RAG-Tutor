    # LeetCode RAG Tutor — interview notes

    ## The idea in 30 seconds

    > I built a tutor over my own LeetCode notes. It looks for a familiar pattern and adapts it to the new problem. If the first search is weak, the model can ask for a better search. LangGraph runs that loop. Python checks the citations and limits the number of searches.

    **RAG** means retrieval-augmented generation. The app looks up relevant notes and gives them to the model as context. The notes and search index stay on my machine. Groq receives the question and selected excerpts.

    ## Draw this on the whiteboard

    ```mermaid
    flowchart TD
        Q["Question arrives at POST /api/solve"] --> I["START → initialize"]
        N["Local Markdown → SQLite FTS5"] --> I
        I --> M["call_model → Groq"]
        M --> R{"route_reply"}
        R -->|"Search"| S["search"]
        S -->|"Budget left and valid query"| M
        S -->|"Limit hit or invalid query"| P["permission"]
        R -->|"Answer from notes"| A["notes_answer → check citations"]
        R -->|"Insufficient evidence"| P
        R -->|"General mode"| G["general_result"]
        R -->|"Out of scope"| U["unsupported"]
        A --> E["END → return JSON"]
        P --> E
        G --> E
        U --> E
    ```

    Draw **question → search → model → decision** first. The key arrow goes from the **search** branch back to the **model**. Add two exits for **answer** and **ask permission**. In the full graph, a failed citation check can also return a permission result. If the student opts in, the browser sends a new request in general mode.

    ## How it changed

    | Version | What it did |
    | --- | --- |
    | **Original fixed RAG** | `app.py` split Markdown at headings. Hugging Face MiniLM created embeddings. Chroma retrieved four similar chunks. A LangChain chain passed them to Groq and returned an answer. |
    | **First agentic version** | SQLite FTS5 replaced Chroma in the browser tutor. A Python loop read the model’s action. It could run another search, return a cited answer, or ask for permission. |
    | **Current LangGraph version** | The same decisions now live in named nodes and conditional edges. `TutorState` carries the data from step to step. The default graph is compiled once and reused. Each request gets fresh state. |

    **What makes it agentic?** The model can choose to search again based on what it found. Python runs the search and sends the new evidence back. The original terminal loop waited for the next question. This loop can take multiple steps **within one question**. LangGraph makes those steps and limits explicit. [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

    ## Know where to point in the code

    | File | What to say |
    | --- | --- |
    | [`app.py`](app.py) | The original terminal tutor. It tracks file changes with MD5, stores embeddings in Chroma, and uses a fixed LangChain chain. Show [the indexing loop](app.py#L57) and [`rag_chain`](app.py#L145). |
    | [`note_index.py`](note_index.py) | The current local search layer. [`sections()`](note_index.py#L13) splits Markdown by problem or heading. [`sync()`](note_index.py#L40) updates the index. [`search()`](note_index.py#L66) ranks the matches. |
    | [`tutor_agent.py`](tutor_agent.py) | The decision layer. Show [`TutorState`](tutor_agent.py#L81), [`build_workflow()`](tutor_agent.py#L132), and [`solve()`](tutor_agent.py#L250). [`groq()`](tutor_agent.py#L103) handles the model request. |
    | [`tutor_web.py`](tutor_web.py) | The HTTP entry point. [`do_POST()`](tutor_web.py#L49) checks the request, calls `solve()`, and returns JSON. `GET /api/index` syncs notes and reports the counts. |
    | [`tutor_config.py`](tutor_config.py) | The shared model default. Both tutors read it. The terminal tutor can import this setting independently of LangGraph. |

    ### The index in four steps

    1. Walk `notes/` and hash the Markdown files with SHA-256.
    2. Reparse changed files and remove deleted ones. One SQLite transaction keeps the digests and sections in sync.
    3. Turn the question into search terms. For a LeetCode link, use the problem slug.
    4. Rank matches with BM25. Titles carry more weight than the body. Each search returns up to four excerpts. [SQLite FTS5 ranking](https://sqlite.org/fts5.html#the_bm25_function)

    ### The graph in four steps

    1. [**`initialize`**](tutor_agent.py#L133) syncs and searches the notes. In general mode, it skips both.
    2. [**`call_model`**](tutor_agent.py#L143) sends the question and numbered excerpts to Groq. It also sends the remaining search budget and the earlier queries.
    3. [**`route_reply`**](tutor_agent.py#L163) chooses the next node from the model’s action. [`search`](tutor_agent.py#L176) checks the query and budget. It merges fresh hits, keeps up to six excerpts, and loops back.
    4. [**`notes_answer`**](tutor_agent.py#L199) checks that the answer has valid excerpt IDs. It turns them into actual titles and file paths. `solve()` returns the final `result`.

    **What is in state?** The question, general-mode flag, excerpts, earlier searches, attempt count, model reply, and result. Nodes return updates to those fields. The graph state lasts one request. SQLite persists the notes index.

    **What are the limits?** One initial search and up to two follow-up searches. That allows three model calls in the main notes path. A missing DP table can trigger one separate table-only call.

    ## One example to tell

    > The student asks how to combine overlapping museum tours. If the first search is weak, the model can request “merge intervals.” The tutor finds a familiar pattern. Sort by start time, then extend the current range when it overlaps. In a test, it kept `mergedRanges` and `nextRange` from the note. It used `openWindows` for the signature the student asked for.

    ## Likely follow-up questions

    **Why LangGraph?** It gives each step a name. The edges show which routes are allowed. I can test the search loop and stop conditions with a fake model. Python still owns the decisions about which actions to accept.

    **Why SQLite and BM25?** My notes have clear problem names and algorithm terms. SQLite FTS5 gives me a small local index with few setup steps. BM25 uses keyword matches. Embeddings can help when a question uses very different words. The model’s query rewrite helps bridge that gap.

    **What tools do you use today?** Python handles the app. LangGraph runs the workflow. SQLite FTS5 searches the notes. `urllib.request` calls Groq directly. The default model is `openai/gpt-oss-120b`. The original CLI uses LangChain, Chroma, and Hugging Face MiniLM.

    **Why JSON?** The model can return an action and its data in separate fields. Python checks the action, query, and citations. JSON Object Mode helps with syntax. My code still checks the fields it needs. [Groq JSON Object Mode](https://console.groq.com/docs/structured-outputs#json-object-mode)

    **What if a search returns nothing?** The model can try a different technique or problem name within the budget. If the notes still lack useful evidence, the graph returns a permission response. Choosing general knowledge starts a fresh graph run with the question only.

    **Do citations prove the solution is correct?** They show which supplied excerpts the model cited. A citation can still support a wrong interpretation. The tutor explains the invariant and gives a dry run. Running the generated C++ against tests would be a separate check.

    **How does the DP table work?** The model gives Python a list of cell updates. Each update includes the cell, its new value, and the earlier cells it uses. Python checks the cell positions and dependency order. If the table is missing, it can request a table separately and keep the written answer if that fails.

    **What are the guardrails?** The HTTP server binds to loopback and checks host, origin, and request size. Python controls the search action and uses SQL parameters. Generated C++ stays text. The API key stays on the server and is sent to Groq in the authorization header. Prompt injection can still affect the model’s text. [OWASP prompt injection guidance](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)

    **How did you test it?** I injected fake notes and model replies into the graph. The tests cover search, valid and invalid citations, the search cap, general mode, and state isolation. I also started the server and checked it with a synthetic question sent to Groq. Run the suite with `python -m unittest discover -v`.

    **How would you measure an improvement?** Use a labeled set of direct questions, paraphrases, and unseen variants. Check whether a relevant note appears in the first search or a later one. Compare answer correctness, permission prompts, and latency. If vocabulary is the main problem, I would test hybrid keyword and embedding search.

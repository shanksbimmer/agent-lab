# Learning journal

A few lines per session: what I learned, what confused me.

## 2026-11-27: the agent loop
- An agent is a loop: call the model, run the tools it asks for, send the results back, repeat until it answers.
- Free models get rate-limited (429). Fixed with retries and a list of fallback models.

## 2026-11-29: ping_host and tool safety
- The model decides what goes into a tool's inputs, so treat it like input from a stranger (prompt injection).
- `re.fullmatch` blocks bad characters before anything runs (a guard clause).
- A list of arguments instead of `shell=True` means `;` is just text, never a second command.
- Two locks = defence in depth. Narrow tools can be low risk; general tools need a human.

## 2026-11-30: the central brain (RAG)
- RAG = retrieve relevant sections, put them in the context, answer only from them, with citations.
- Filter by role before searching. The role comes from the login (the harness), never from the model.
- Keyword search can't match "mortgage" to "home loan". Embeddings are the fix (next).

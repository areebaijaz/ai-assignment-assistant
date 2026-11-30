# Notebooks

## `ai_assignment_backend.ipynb`: outdated reference only

This is an early learning notebook in which the workflow was first built.
It is **not the current backend** and is kept only for reference.

- The real, maintained code is in `src/assignment_backend.py` (workflow),
  `src/export_assignment.py` (DOCX/PDF export) and `src/app.py` (Streamlit UI).
- The notebook has diverged from that code. It lacks later fixes, such as
  project-root database and output paths, retry of empty model output, and
  recovery of failed feedback runs.
- It is not expected to run from this folder: it imports `export_assignment`
  from its own directory and opens `chatbot.db` relative to the working
  directory.
- Its saved outputs (a graph image, a sample draft and an error) are from an
  earlier run and are left unchanged.

To run the project, use `streamlit run src/app.py` from the project root.

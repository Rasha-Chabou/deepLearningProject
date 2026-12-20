# Informe en LaTeX (máx. 9 páginas)

- `main.tex`: el informe, con la estructura del grupo (1 Intro, 2 Problem statement, 3 Dataset and normalisation, 4 Architectures + metrics, 4.1 Transformer, 4.2 LLM, 4.3 Chronos, 4.4 LSTM opcional, 5 Results, 6 Discussion and future work, 7 Conclusion).
- `refs.bib`: bibliografía. `figures/`: figuras. `main.pdf`: versión compilada (9 págs).

Compilar: subir la carpeta entera a Overleaf (New Project → Upload Project, en .zip), o en local:
`pdflatex main && bibtex main && pdflatex main && pdflatex main`

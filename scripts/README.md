# Pomocné skripty

Diagnostické skripty z vývoje. **K běhu aplikace nejsou potřeba** a nejsou
součástí balíčku `myelom_rag` — spouštějí se z kořene projektu samostatně.

| Skript | K čemu byl |
|---|---|
| `test_api.py` | Ověření, že klíč v `.env` funguje a Gemini API odpovídá |
| `test_reranker.py` | Samostatné ověření rerankeru před zapojením do pipeline |

```bash
uv run python scripts/test_api.py
uv run python scripts/test_reranker.py
```

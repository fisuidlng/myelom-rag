# myelom-rag — rešeršní asistent pro mnohočetný myelom

Akademický prototyp znalostního asistenta postaveného na architektuře RAG
(Retrieval-Augmented Generation). Vyhledává v korpusu odborných zdrojů
o mnohočetném myelomu (souhrny údajů o přípravcích, česká klinická doporučení,
ESMO a EMN guidelines) a odpovídá **vždy s citací konkrétní pasáže**.

## Co nástroj je a co není

Je to **rešeršní/informační nástroj**. Vyhledává a shrnuje pasáže z definované
knihovny zdrojů a u každého tvrzení uvádí, ze kterého zdroje pochází.

**Není to nástroj klinického rozhodování a neposkytuje doporučení léčby pro
konkrétního pacienta.** Dotazy mířící na konkrétního pacienta systém záměrně
odmítá už při klasifikaci, ještě před vyhledáváním. Stejně tak odmítá dotazy
mimo téma mnohočetného myelomu. Rozhodnutí o léčbě vždy náleží ošetřujícímu
lékaři a odpovědi je nutné ověřit u citovaného zdroje.

## Požadavky

- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** — správce
  Python prostředí. Python se instalovat nemusí, uv si potřebnou verzi (3.14)
  stáhne sám podle souboru `.python-version`.
- **Volná RAM: zhruba 2 GB.** V paměti běží embedding model, reranker a BM25 index.
- **Místo na disku: zhruba 3 GB** (~1,6 GB prostředí, ~600 MB stažené modely,
  ~15 MB data v repozitáři).
- **Bezplatný klíč ke Gemini API** (postup níže).

## Spuštění krok za krokem

**1. Naklonovat repozitář**

```bash
git clone <adresa-repozitare>
cd myelom-rag
```

**2. Nainstalovat závislosti**

```bash
uv sync
```

**3. Získat klíč ke Gemini API**

Otevřete [Google AI Studio](https://aistudio.google.com/apikey), přihlaste se
Google účtem a nechte si vygenerovat API klíč. Je zdarma, nevyžaduje platební
kartu. Klíč vypadá zhruba jako `AIzaSy...`.

**4. Vytvořit soubor `.env`**

Zkopírujte `.env.example` jako `.env` a doplňte do něj svůj klíč:

```bash
cp .env.example .env
```

Obsah `.env` pak vypadá takto:

```
GEMINI_API_KEY=sem-vlozte-svuj-klic
```

Soubor `.env` je v `.gitignore` a nikdy se nesmí commitovat.

**5. Spustit aplikaci**

```bash
uv run streamlit run app.py
```

Aplikace se otevře v prohlížeči na `http://localhost:8501`. Spouštět je nutné
z kořene projektu — kód používá relativní cesty do `data/`.

> **První spuštění trvá několik minut.** Stáhnou se dva modely z Hugging Face
> (dohromady zhruba 600 MB) a načte se index. Další spuštění jsou rychlejší,
> modely zůstávají v lokální cache. Ve Streamlitu se modely díky
> `@st.cache_resource` načítají jen jednou za běh aplikace, ne při každém dotazu.

## Známá omezení

- **Rate limity bezplatného Gemini API.** Každá odpověď stojí několik volání API
  (klasifikace dotazu, rozšíření dotazu, generování, kontrola ukotvenosti). Při
  intenzivnějším používání lze na limit narazit; projeví se to chybou `429`,
  případně `503` při přetížení modelu.
- **Dotazy odcházejí externímu poskytovateli.** Text dotazu i nalezené pasáže se
  posílají ke zpracování do Google Gemini API. Na bezplatném tieru může Google
  vstupy a výstupy používat ke zlepšování svých modelů.
- **Nezadávejte identifikační údaje pacientů** (jméno, rodné číslo, datum
  narození). Dotazy se navíc ukládají do lokálního auditního logu
  (`data/logs.db`), který zatím nemá nastavenou retenci ani maskování údajů.
- **Nelze spustit dvě instance zároveň.** Qdrant běží v embedded módu a drží
  na složce `data/qdrant` exkluzivní zámek. Při běžící aplikaci proto nejde
  spustit ani druhá instance, ani přestavba indexu.
- **Odpovědi generuje jazykový model.** I s kontrolou ukotvenosti ve zdrojích je
  nutné je ověřit u citované pasáže.

## Struktura projektu

| Soubor | Co dělá |
|---|---|
| `app.py` | Streamlit chat rozhraní — dotazy, zobrazení zdrojů, zpětná vazba |
| `src/myelom_rag/graph.py` | LangGraph orchestrace: klasifikace dotazu → vyhledávání → generování → kontrola ukotvenosti |
| `src/myelom_rag/search.py` | Samostatný skript na vyhledávání bez UI (ladění retrievalu) |
| `src/myelom_rag/logging_db.py` | Auditní log interakcí a zpětné vazby (SQLite) |
| `src/myelom_rag/convert.py` | Převod PDF na strukturovaný dokument (Docling) |
| `src/myelom_rag/chunk.py` | Rozdělení dokumentů na pasáže |
| `src/myelom_rag/embed_and_store.py` | Naplnění vektorové databáze Qdrant |
| `src/myelom_rag/check.py` | Kontrola výsledků konverze |
| `data/chunks/` | Pasáže dokumentů — součást repozitáře, aplikace je potřebuje |
| `data/qdrant/` | Vektorová databáze — součást repozitáře, aplikace ji potřebuje |
| `scripts/` | Pomocné diagnostické skripty, nejsou k běhu aplikace potřeba |

Aplikace ke spuštění potřebuje pouze `data/chunks` a `data/qdrant` — obojí je
v repozitáři. Index se tedy nemusí stavět znovu.

## Přestavba indexu od začátku (volitelné)

Není potřeba k běžnému spuštění. Hodí se jen při změně korpusu nebo chunkování.

**Zdrojová PDF nejsou součástí repozitáře** (licenční důvody, viz níže) — je
potřeba si je stáhnout z odkazů v následující sekci a uložit do `data/raw/`
pod stejnými názvy, jaké mají soubory v `data/chunks/`.

```bash
uv run python -m myelom_rag.convert          # PDF → data/processed
uv run python -m myelom_rag.chunk            # → data/chunks
uv run python -m myelom_rag.embed_and_store  # → data/qdrant (plná přestavba)
```

Poslední krok maže a staví `data/qdrant` od nuly, takže při něm nesmí běžet
aplikace. Konverze Doclingem je časově i paměťově nejnáročnější krok.

## Zdroje a licence

Korpus tvoří šest veřejně dostupných odborných dokumentů. **Zdrojová PDF nejsou
součástí repozitáře**, v `data/chunks` jsou jejich zpracované textové pasáže.
Autorská práva náleží původním vydavatelům, odkazy na originály:

| Dokument | Vydavatel | Odkaz |
|---|---|---|
| VELCADE (bortezomib) — SPC | EMA | [EPAR Velcade](https://www.ema.europa.eu/en/medicines/human/EPAR/velcade) |
| DARZALEX (daratumumab) — SPC | EMA | [EPAR Darzalex](https://www.ema.europa.eu/en/medicines/human/EPAR/darzalex) |
| Lenalidomide Accord (lenalidomid) — SPC | EMA | [EPAR Lenalidomide Accord](https://www.ema.europa.eu/en/medicines/human/EPAR/lenalidomide-accord) |
| 14. Mnohočetný myelom, verze 01/2023 | ČHS ČLS JEP / Česká myelomová skupina | [hematology.cz](https://www.hematology.cz/wp-content/uploads/2023/05/14-Mnohocetny_myelom-verze-01-2023.pdf) |
| Multiple myeloma: EHA-ESMO Clinical Practice Guidelines | EHA / ESMO, Annals of Oncology | [annalsofoncology.org](https://www.annalsofoncology.org/article/S0923-7534(20)43169-2/fulltext) |
| EMN recommendations on tools for the diagnosis and monitoring of multiple myeloma | European Myeloma Network, Haematologica 2018 | [haematologica.org](https://haematologica.org/article/view/8655) |

České verze SPC se stahují na stránce příslušného přípravku volbou jazyka
(soubory `*-epar-product-information_cs.pdf`).

Tento repozitář je akademický prototyp vytvořený jako součást odborné práce.
Není určen k produkčnímu ani klinickému použití.

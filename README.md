# Boolean Retrieval Lab (IRS System)

Upload documents (PDF / Word / TXT) and explore a small information-retrieval system:

1. **Pre-processing** with NLTK (lowercase, tokenize, stop-words, lemmatize / stem)
2. **Boolean retrieval** with a term-document incidence matrix and an inverted index (AND / OR / NOT, brackets)
3. **Permuterm index** - rotations of any word, plus wildcard search (`lear*`, `*ing`, `l*n`) on the corpus vocabulary
4. **Edit distance** - Levenshtein distance, the step-by-step transformation of one word into another, the DP matrix, and spelling suggestions from the corpus

The permuterm index and edit-distance suggestions use the final pre-processed terms of the whole uploaded corpus
(the same vocabulary as the inverted index), not each document separately.

| File | Role |
|---|---|
| `ir_backend.py` | Backend: all IR logic (no GUI code) |
| `app.py` | GUI: Streamlit front end that calls the backend |
| `function_table.py` | The table of functions / libraries below (also shown in the app) |
| `requirements.txt` | Libraries to install |
| `sample_docs/` | Small AI/ML corpus to try (the app also has a "use sample documents" tickbox) |

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Host it free so you can open it anywhere
GitHub Pages cannot run Python, so use Streamlit Community Cloud (free, deploys straight from GitHub):
1. Create a GitHub repo and upload these files (keep `app.py` and `ir_backend.py` in the repo root).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Pick the repo, branch `main`, main file `app.py`, then **Deploy**.

NLTK data (punkt, stopwords, wordnet) downloads automatically on first start.
The free app sleeps when idle; opening the link wakes it in about a minute.

## Query syntax
`learning AND NOT unsupervised` - `(neural OR language) AND learning` - `NOT vision`
Precedence: NOT, then AND, then OR. Query words are normalized the same way as the documents.

## Functions and libraries used

| Task | Library / module | Function / class | Purpose |
|---|---|---|---|
| Reading input | pypdf | PdfReader(...).pages[i].extract_text() | Extract text from each page of an uploaded PDF |
| Reading input | python-docx | Document(...).paragraphs / .tables | Extract text from paragraphs and tables of a Word file |
| Reading input | io | BytesIO | Treat the uploaded file's bytes as a file object |
| Reading input | ir_backend | extract_text() | Pick the right reader by file extension (.pdf / .docx / .txt) |
| Pre-processing | str | lower() | Case folding so 'Machine' and 'machine' are one term |
| Pre-processing | nltk.tokenize | word_tokenize() | Split text into word tokens (needs 'punkt' data) |
| Pre-processing | nltk.tokenize | RegexpTokenizer | Fallback tokenizer when NLTK data is unavailable |
| Pre-processing | string | punctuation | Identify punctuation tokens to drop |
| Pre-processing | str | isalpha() | Keep alphabetic tokens only (drops numbers / symbols) |
| Pre-processing | nltk.corpus | stopwords.words('english') | List of stop-words (is, the, and ...) to remove |
| Pre-processing | nltk.stem | WordNetLemmatizer.lemmatize() | Reduce a word to its dictionary form (models -> model) |
| Pre-processing | nltk.stem | PorterStemmer.stem() | Chop suffixes to a stem (machine -> machin) |
| Pre-processing | ir_backend | preprocess_steps() / preprocess() | Run the whole pipeline and return normalized tokens |
| Pre-processing | ir_backend | build_corpus() | Read + pre-process all uploaded files into {file: tokens} |
| Boolean retrieval | numpy | zeros(), ones(), &, \| | Build the term-document matrix and apply AND / OR / NOT as bit operations |
| Boolean retrieval | ir_backend | IncidenceMatrix | Term x document 0/1 matrix and query vectors |
| Boolean retrieval | collections | defaultdict(set) | Collect the set of documents for each term |
| Boolean retrieval | ir_backend | InvertedIndex | term -> sorted postings list with document frequency |
| Boolean retrieval | ir_backend | InvertedIndex.intersect() / union() / complement() | Merge postings lists for AND / OR / NOT |
| Boolean retrieval | re | findall() | Split a query into terms, operators and brackets |
| Boolean retrieval | ir_backend | evaluate() | Recursive-descent parser: NOT > AND > OR, with brackets |
| Boolean retrieval | ir_backend | normalize_term() / query_terms() | Normalize query words like document words; list the search words |
| Permuterm index | ir_backend | permuterm_rotations() | All rotations of word + '$' (hello -> hello$, ello$h, ..., $hello) |
| Permuterm index | ir_backend | PermutermIndex | Sorted rotation -> term index over the corpus vocabulary |
| Permuterm index | bisect | bisect_left() | Binary search the sorted rotations for a prefix range |
| Permuterm index | ir_backend | PermutermIndex.wildcard() | Wildcard query: X*Y is rotated to Y$X and prefix-searched |
| Permuterm index | re | compile(), escape() | Filter candidates for patterns with more than one '*' |
| Edit distance | numpy | zeros(), arange() | Dynamic-programming matrix and its first row / column |
| Edit distance | ir_backend | edit_distance_table() / edit_distance() | Levenshtein distance (insert, delete = 1; substitute = 1 or 2) |
| Edit distance | ir_backend | edit_operations() | Backtrace the matrix: the edit steps that turn word 1 into word 2 |
| Edit distance | nltk | edit_distance() | Independent check of the result |
| Edit distance | ir_backend | nearest_terms() | Closest vocabulary terms to a misspelled word |
| GUI | streamlit | file_uploader(), tabs(), text_input(), radio() | Upload corpus, organise the page, take queries and options |
| GUI | streamlit | dataframe(), download_button(), metric() | Show matrices / indexes / results and export CSV |
| GUI | streamlit | cache_data | Avoid re-processing the corpus on every interaction |
| GUI | pandas | DataFrame | Tabular display of matrix, index and DP table |

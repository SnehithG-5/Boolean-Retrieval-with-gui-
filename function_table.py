"""
function_table.py - reference table of every library / function used, and its purpose.
Shown in the app's "Functions & libraries" tab and written into README.md.
Columns: (Task, Library / module, Function / class, Purpose)
"""

ROWS = [
    # ---- reading documents
    ("Reading input", "pypdf", "PdfReader(...).pages[i].extract_text()", "Extract text from each page of an uploaded PDF"),
    ("Reading input", "python-docx", "Document(...).paragraphs / .tables", "Extract text from paragraphs and tables of a Word file"),
    ("Reading input", "io", "BytesIO", "Treat the uploaded file's bytes as a file object"),
    ("Reading input", "ir_backend", "extract_text()", "Pick the right reader by file extension (.pdf / .docx / .txt)"),
    # ---- preprocessing
    ("Pre-processing", "str", "lower()", "Case folding so 'Machine' and 'machine' are one term"),
    ("Pre-processing", "nltk.tokenize", "word_tokenize()", "Split text into word tokens (needs 'punkt' data)"),
    ("Pre-processing", "nltk.tokenize", "RegexpTokenizer", "Fallback tokenizer when NLTK data is unavailable"),
    ("Pre-processing", "string", "punctuation", "Identify punctuation tokens to drop"),
    ("Pre-processing", "str", "isalpha()", "Keep alphabetic tokens only (drops numbers / symbols)"),
    ("Pre-processing", "nltk.corpus", "stopwords.words('english')", "List of stop-words (is, the, and ...) to remove"),
    ("Pre-processing", "nltk.stem", "WordNetLemmatizer.lemmatize()", "Reduce a word to its dictionary form (models -> model)"),
    ("Pre-processing", "nltk.stem", "PorterStemmer.stem()", "Chop suffixes to a stem (machine -> machin)"),
    ("Pre-processing", "ir_backend", "preprocess_steps() / preprocess()", "Run the whole pipeline and return normalized tokens"),
    ("Pre-processing", "ir_backend", "build_corpus()", "Read + pre-process all uploaded files into {file: tokens}"),
    # ---- boolean retrieval
    ("Boolean retrieval", "numpy", "zeros(), ones(), &, |", "Build the term-document matrix and apply AND / OR / NOT as bit operations"),
    ("Boolean retrieval", "ir_backend", "IncidenceMatrix", "Term x document 0/1 matrix and query vectors"),
    ("Boolean retrieval", "collections", "defaultdict(set)", "Collect the set of documents for each term"),
    ("Boolean retrieval", "ir_backend", "InvertedIndex", "term -> sorted postings list with document frequency"),
    ("Boolean retrieval", "ir_backend", "InvertedIndex.intersect() / union() / complement()", "Merge postings lists for AND / OR / NOT"),
    ("Boolean retrieval", "re", "findall()", "Split a query into terms, operators and brackets"),
    ("Boolean retrieval", "ir_backend", "evaluate()", "Recursive-descent parser: NOT > AND > OR, with brackets"),
    ("Boolean retrieval", "ir_backend", "normalize_term() / query_terms()", "Normalize query words like document words; list the search words"),
    # ---- permuterm
    ("Permuterm index", "ir_backend", "permuterm_rotations()", "All rotations of word + '$' (hello -> hello$, ello$h, ..., $hello)"),
    ("Permuterm index", "ir_backend", "PermutermIndex", "Sorted rotation -> term index over the corpus vocabulary"),
    ("Permuterm index", "bisect", "bisect_left()", "Binary search the sorted rotations for a prefix range"),
    ("Permuterm index", "ir_backend", "PermutermIndex.wildcard()", "Wildcard query: X*Y is rotated to Y$X and prefix-searched"),
    ("Permuterm index", "re", "compile(), escape()", "Filter candidates for patterns with more than one '*'"),
    # ---- edit distance
    ("Edit distance", "numpy", "zeros(), arange()", "Dynamic-programming matrix and its first row / column"),
    ("Edit distance", "ir_backend", "edit_distance_table() / edit_distance()", "Levenshtein distance (insert, delete = 1; substitute = 1 or 2)"),
    ("Edit distance", "ir_backend", "edit_operations()", "Backtrace the matrix: the edit steps that turn word 1 into word 2"),
    ("Edit distance", "nltk", "edit_distance()", "Independent check of the result"),
    ("Edit distance", "ir_backend", "nearest_terms()", "Closest vocabulary terms to a misspelled word"),
    # ---- GUI
    ("GUI", "streamlit", "file_uploader(), tabs(), text_input(), radio()", "Upload corpus, organise the page, take queries and options"),
    ("GUI", "streamlit", "dataframe(), download_button(), metric()", "Show matrices / indexes / results and export CSV"),
    ("GUI", "streamlit", "cache_data", "Avoid re-processing the corpus on every interaction"),
    ("GUI", "pandas", "DataFrame", "Tabular display of matrix, index and DP table"),
]

HEADERS = ("Task", "Library / module", "Function / class", "Purpose")


def as_markdown():
    lines = ["| " + " | ".join(HEADERS) + " |", "|" + "---|" * len(HEADERS)]
    for r in ROWS:
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in r) + " |")
    return "\n".join(lines)

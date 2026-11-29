"""
app.py  -  GUI (Streamlit).  All IR logic lives in ir_backend.py.
Run locally:  streamlit run app.py
"""

import nltk
import pandas as pd
import streamlit as st

import function_table
import ir_backend as ir

st.set_page_config(page_title="Boolean Retrieval Lab", page_icon="🔎", layout="wide")


# ---------------------------------------------------------------- helpers
@st.cache_data(show_spinner="Pre-processing documents...")
def load_corpus(file_items, mode):
    """file_items: tuple of (name, content) so Streamlit can cache on the content."""
    return ir.build_corpus(dict(file_items), mode)


def snippet(text, n=220):
    text = " ".join(text.split())
    return text[:n] + ("..." if len(text) > n else "")


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🔎 Boolean Retrieval Lab")
st.sidebar.caption("Upload documents, build the indexes, run Boolean queries.")

uploads = st.sidebar.file_uploader(
    "Upload your corpus (PDF, Word, TXT)", type=[e.lstrip(".") for e in ir.SUPPORTED],
    accept_multiple_files=True,
)
use_sample = st.sidebar.checkbox("Use sample AI/ML documents", value=not uploads,
                                 help="Tick to try the app without uploading anything.")
mode_label = st.sidebar.radio("Normalization", ["Lemmatization", "Stemming"],
                              help="Lemmatization keeps real words (models -> model). "
                                   "Stemming chops suffixes (machine -> machin).")
mode = "lemma" if mode_label == "Lemmatization" else "stem"

if not ir.NLTK_OK:
    st.sidebar.warning("NLTK data could not be downloaded - using built-in fallback "
                       "tokenizer/stop-words and stemming.")

files = {u.name: u.getvalue() for u in uploads} if uploads else {}
if use_sample:
    files.update(ir.SAMPLE_DOCS)

if not files:
    st.title("Boolean Retrieval Lab")
    st.info("👈 Upload two or more documents in the sidebar (or tick *Use sample documents*) to begin.")
    st.stop()

raw, tokens, skipped = load_corpus(tuple(files.items()), mode)
for name, why in skipped:
    st.sidebar.error(f"Skipped {name}: {why}")
if not tokens:
    st.error("None of the documents contained readable text.")
    st.stop()

matrix = ir.IncidenceMatrix(tokens, mode)
index = ir.InvertedIndex(tokens, mode)

st.sidebar.success(f"{len(tokens)} documents · {len(matrix.terms)} unique terms")

# ---------------------------------------------------------------- tabs
st.title("Boolean Retrieval Lab")
t_pre, t_mat, t_inv, t_query, t_perm, t_edit, t_ref = st.tabs(
    ["1 · Pre-processing", "2 · Incidence matrix", "3 · Inverted index", "4 · Query",
     "5 · Permuterm index", "6 · Edit distance", "7 · Functions & libraries"]
)

vocab = matrix.terms                       # final pre-processed terms shared by every tab

# ---- Q1: pre-processing
with t_pre:
    st.subheader("Text pre-processing")
    doc = st.selectbox("Document", list(raw))
    steps = ir.preprocess_steps(raw[doc], mode)
    st.caption("Original text")
    st.text(snippet(raw[doc], 600))
    for title, val in steps.items():
        with st.expander(f"{title}  ({len(val) if isinstance(val, list) else len(val.split())} items)",
                         expanded=title.startswith("5")):
            st.write(val if isinstance(val, list) else snippet(val, 600))

# ---- Q2a: incidence matrix
with t_mat:
    st.subheader("Term-document incidence matrix")
    df = pd.DataFrame(matrix.M, index=matrix.terms, columns=matrix.doc_ids)
    find = st.text_input("Filter terms (optional)", key="mat_filter")
    if find:
        df = df[df.index.str.contains(find.lower().strip())]
    st.dataframe(df, width="stretch", height=420)
    st.download_button("Download matrix (CSV)", df.to_csv().encode(), "incidence_matrix.csv")

# ---- Q2b: inverted index
with t_inv:
    st.subheader("Inverted index (term → postings list)")
    inv = pd.DataFrame(
        [(t, len(p), ", ".join(p)) for t, p in index.postings.items()],
        columns=["term", "doc freq", "postings list"],
    )
    find = st.text_input("Filter terms (optional)", key="inv_filter")
    if find:
        inv = inv[inv["term"].str.contains(find.lower().strip())]
    st.dataframe(inv, width="stretch", height=420, hide_index=True)
    st.download_button("Download index (CSV)", inv.to_csv(index=False).encode(), "inverted_index.csv")

# ---- Query processing
with t_query:
    st.subheader("Boolean query processing")
    st.caption("Operators: **AND**, **OR**, **NOT** (capitals or lowercase) and ( ) brackets. "
               "Precedence: NOT, then AND, then OR.  Terms are normalized the same way as the documents.")
    query = st.text_input("Enter your query", placeholder="e.g.  learning AND NOT unsupervised")

    if query.strip():
        try:
            vec = matrix.query_vector(query)
            hits_matrix = [d for d, b in zip(matrix.doc_ids, vec) if b]
            hits_index = index.query(query)
        except ir.QueryError as e:
            st.error(f"Invalid query: {e}")
        else:
            c1, c2 = st.columns(2)
            c1.metric("Incidence matrix → matches", len(hits_matrix))
            c2.metric("Inverted index → matches", len(hits_index))
            if hits_matrix == hits_index:
                st.success("Both methods return the same documents ✔")
            else:
                st.error("Methods disagree - please report this as a bug.")

            unknown = [t for t in ir.query_terms(query) if ir.normalize_term(t, mode) not in matrix.row]
            if unknown:
                st.warning("Not found in any document: " + ", ".join(f"`{t}`" for t in unknown))

            with st.expander("How the incidence matrix computed it (bit vectors)", expanded=True):
                rows = {t: matrix.vector(t) for t in dict.fromkeys(ir.query_terms(query))}
                rows["RESULT"] = vec
                st.dataframe(pd.DataFrame(rows, index=matrix.doc_ids).T, width="stretch")
            with st.expander("Postings lists used by the inverted index"):
                for t in dict.fromkeys(ir.query_terms(query)):
                    st.write(f"**{ir.normalize_term(t, mode)}** → {index.get(t)}")

            st.markdown("#### Matching documents")
            if not hits_index:
                st.info("No document matches this query.")
            for d in hits_index:
                with st.container(border=True):
                    st.markdown(f"**{d}**")
                    st.caption(snippet(raw[d]))


# ---- Permuterm index
with t_perm:
    st.subheader("Permuterm index")
    st.caption(f"Built over the corpus vocabulary: {len(vocab)} terms → "
               f"{sum(len(t) + 1 for t in vocab)} rotations.")

    st.markdown("##### Permuterm rotations for a given word")
    word = st.text_input("Word", value="hello", key="perm_word").strip().lower()
    if word:
        rots = ir.permuterm_rotations(word)
        st.dataframe(pd.DataFrame({"rotation": rots, "left-rotated by": range(len(rots))}),
                     hide_index=True, width="stretch")

    st.markdown("##### Wildcard search on the corpus")
    st.caption("Use `*` for any characters, e.g. `lear*`, `*ing`, `l*n`, `m*e*n`. "
               "The query is rotated so `*` is at the end (X*Y → Y$X) and looked up as a prefix.")
    pattern = st.text_input("Wildcard pattern", placeholder="e.g.  neur*", key="perm_pattern")
    perm = ir.PermutermIndex(vocab)
    if pattern.strip():
        try:
            matched = perm.wildcard(pattern)
        except ir.QueryError as e:
            st.error(str(e))
        else:
            st.write(f"Rotated lookup key: `{perm.lookup_key(pattern)}*`")
            if not matched:
                st.info("No term in the corpus matches this pattern.")
            else:
                st.dataframe(pd.DataFrame(
                    [(t, len(index.postings[t]), ", ".join(index.postings[t])) for t in matched],
                    columns=["matching term", "doc freq", "documents"]),
                    hide_index=True, width="stretch")
    with st.expander("View the full permuterm index (rotation → term)"):
        st.dataframe(pd.DataFrame({"rotation": perm.keys, "term": perm.terms}),
                     hide_index=True, height=300, width="stretch")

# ---- Edit distance
with t_edit:
    st.subheader("Edit distance (Levenshtein)")
    c1, c2, c3 = st.columns([2, 2, 1])
    w1 = c1.text_input("From word", value="kitten", key="ed_w1").strip().lower()
    w2 = c2.text_input("To word", value="sitting", key="ed_w2").strip().lower()
    sub = c3.radio("Substitute cost", [1, 2], horizontal=True,
                   help="Insert and delete always cost 1. Some textbooks use 2 for substitution.")

    if w1 or w2:
        D = ir.edit_distance_table(w1, w2, sub)
        dist = int(D[-1, -1])

        m1, m2 = st.columns(2)
        m1.metric("Edit distance", dist)
        m2.metric("NLTK check", "agrees ✔" if dist == nltk.edit_distance(
            w1, w2, substitution_cost=sub, transpositions=False) else "DIFFERS ✖")

# ---- Functions & libraries
with t_ref:
    st.subheader("Functions and libraries used")
    task = st.multiselect("Filter by task", sorted({r[0] for r in function_table.ROWS}))
    rows = [r for r in function_table.ROWS if not task or r[0] in task]
    st.dataframe(pd.DataFrame(rows, columns=function_table.HEADERS), hide_index=True,
                 height=520, width="stretch")
    st.download_button("Download table (CSV)",
                       pd.DataFrame(function_table.ROWS, columns=function_table.HEADERS).to_csv(index=False).encode(),
                       "functions_and_libraries.csv")

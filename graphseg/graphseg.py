import gzip
import io
import zipfile
from functools import lru_cache
from math import log
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, Iterator, List, Optional, Sequence, Set, TextIO, Tuple, TypeVar

import networkx as nx
import numpy as np
from networkx.algorithms.clique import find_cliques
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

from .clustering import get_sequential_clusters

if TYPE_CHECKING:
    from spacy.tokens import Doc, Span, Token

T = TypeVar("T")

CONTENT_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV", "NUM", "X", "SYM", "INTJ"})


def isContent(tok: "Token") -> bool:
    return tok.pos_ in CONTENT_POS


def load_lines(stream: TextIO) -> Iterator[str]:
    for line in stream:
        yield line.rstrip("\n")


def open_text_file(path: str, archive_file: Optional[str] = None, encoding: str = "utf-8"):
    """Replaces genutility.file.copen for plain text, .gz, or .zip files."""
    p = Path(path)
    if zipfile.is_zipfile(p):
        zf = zipfile.ZipFile(p, "r")
        member = archive_file or zf.namelist()[0]
        return io.TextIOWrapper(zf.open(member, "r"), encoding=encoding)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding=encoding)
    return open(p, "rt", encoding=encoding)


def load_freqs(path: str, normalize: bool = False) -> Dict[str, float]:
    """Replaces genutility.nlp.load_freqs for tab/whitespace-separated 'token count' files."""
    freqs: Dict[str, float] = {}
    with open_text_file(path) as fr:
        for line in fr:
            parts = line.rstrip("\r\n").split()
            if len(parts) >= 2:
                freqs[parts[0]] = float(parts[1])
    if normalize and freqs:
        total = sum(freqs.values())
        if total > 0:
            for k in freqs:
                freqs[k] /= total
    return freqs


class InformationContent:
    def __init__(self, path: str, norm: float = 1.0) -> None:
        self.norm = norm
        self.frequencies = load_freqs(path, normalize=False)

        self.sum_freq = sum(x / norm for x in self.frequencies.values())
        self.min_freq = min(x / norm for x in self.frequencies.values())
        if self.min_freq == 0:
            self.min_freq = 1

        self.denom = self.norm * self.sum_freq
        self.max_inf_cont = -log(self.min_freq / self.denom)

    @lru_cache(maxsize=65536)
    def getInformationContent(self, word: str) -> float:
        num = self.frequencies.get(word, 0) + self.min_freq
        return -log(num / self.denom)

    @lru_cache(maxsize=65536)
    def getRelativeInformationContent(self, word: str) -> float:
        freq = self.frequencies.get(word)
        if freq is None:
            return 1.0
        inf_cont = -log((freq + self.min_freq) / self.denom)
        return inf_cont / self.max_inf_cont


class WordVectorSpace:
    def __init__(
        self,
        path: str,
        archive_file: str = "glove.6B.200d.txt",
        limit: int = 400000,
        vector_size: int = 200,
    ) -> None:
        words: List[str] = []
        vectors: List[np.ndarray] = []
        key_to_index: Dict[str, int] = {}

        with open_text_file(path, archive_file=archive_file, encoding="utf-8") as fr:
            for line in fr:
                if limit and len(vectors) >= limit:
                    break
                parts = line.rstrip("\r\n").split(" ")
                if len(parts) < vector_size + 1:
                    continue
                word = parts[0]
                if word in key_to_index:
                    continue
                vec = np.asarray(parts[1 : vector_size + 1], dtype=np.float32)
                if vec.shape[0] != vector_size:
                    continue
                key_to_index[word] = len(vectors)
                words.append(word)
                vectors.append(vec)

        raw_matrix = np.vstack(vectors).astype(np.float32) if vectors else np.zeros((0, vector_size), dtype=np.float32)
        norms = np.linalg.norm(raw_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.normed_vectors: np.ndarray = raw_matrix / norms
        self.key_to_index: Dict[str, int] = key_to_index

    def similarity(self, word1: str, word2: str) -> float:
        if word1 == word2:
            return 1.0
        idx1 = self.key_to_index.get(word1)
        idx2 = self.key_to_index.get(word2)
        if idx1 is None or idx2 is None:
            raise KeyError(f"Word not in vocabulary: {word1 if idx1 is None else word2}")
        return float(np.dot(self.normed_vectors[idx1], self.normed_vectors[idx2]))


class GraphBuilder:
    def __init__(self, stopwords: Set[str], localization_size: int = 100) -> None:
        self.stopwords = stopwords
        self.localizationSize = localization_size

    def filter_tokens(self, tokens: Iterable["Token"]) -> Iterator["Token"]:
        for tok in tokens:
            if tok.pos_ in CONTENT_POS and tok.lemma_ not in self.stopwords:
                yield tok

    def _prepare_sentences(
        self, snippets: List["Span"], ic: InformationContent, wvs: WordVectorSpace
    ) -> List[Optional[Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]]]:
        """Pre-extracts lemmas, L2-normalized vectors, OOV masks, and IC values once per sentence."""
        key_to_index = wvs.key_to_index
        normed_vectors = wvs.normed_vectors
        dim = normed_vectors.shape[1]
        zero_vec = np.zeros(dim, dtype=np.float32)

        prepared: List[Optional[Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]]] = []

        for sent in snippets:
            lemmas: List[str] = []
            vecs: List[np.ndarray] = []
            ics: List[float] = []
            oov_mask: List[bool] = []

            for tok in sent:
                if tok.pos_ in CONTENT_POS and tok.lemma_ not in self.stopwords:
                    lemma = tok.lemma_
                    lemmas.append(lemma)
                    ics.append(ic.getRelativeInformationContent(lemma))

                    idx = key_to_index.get(lemma)
                    if idx is not None:
                        vecs.append(normed_vectors[idx])
                        oov_mask.append(False)
                    else:
                        vecs.append(zero_vec)
                        oov_mask.append(True)

            if lemmas:
                prepared.append((
                    lemmas,
                    np.asarray(vecs, dtype=np.float32),
                    np.asarray(ics, dtype=np.float32),
                    np.asarray(oov_mask, dtype=bool),
                ))
            else:
                prepared.append(None)

        return prepared

    def sentence_similarity_matrix(
        self, snippets: List["Span"], ic: InformationContent, wvs: WordVectorSpace
    ) -> csr_matrix:
        n = len(snippets)
        prepared = self._prepare_sentences(snippets, ic, wvs)

        rows: List[int] = []
        cols: List[int] = []
        data: List[float] = []

        for i in range(n - 1):
            item_a = prepared[i]
            if item_a is None:
                continue
            lemmas_a, vecs_a, ic_a, oov_a = item_a
            len_a = len(lemmas_a)
            has_oov_a = bool(oov_a.any())

            upper = min(n, i + self.localizationSize)
            for j in range(i + 1, upper):
                item_b = prepared[j]
                if item_b is None:
                    continue
                lemmas_b, vecs_b, ic_b, oov_b = item_b
                len_b = len(lemmas_b)

                # Vectorized cosine similarity (dot product of normalized vectors)
                sim_tokens = vecs_a @ vecs_b.T
                max_ic = np.maximum(ic_a[:, None], ic_b[None, :])
                dissim = 1.0 - (max_ic * sim_tokens)

                # Preserve exact original behavior for OOV words:
                # 1. Any OOV pair defaults to dissimilarity = 1.0 (since zero_vec gave sim=0 -> dissim=1.0)
                # 2. If two OOV tokens share the exact same lemma, original code returned similarity = 1.0
                if has_oov_a and oov_b.any():
                    for k in np.where(oov_a)[0]:
                        la = lemmas_a[k]
                        for l in np.where(oov_b)[0]:
                            if la == lemmas_b[l]:
                                dissim[k, l] = 1.0 - max_ic[k, l]

                # Rectangular Hungarian algorithm + exact padding cost for unmatched tokens
                row_ind, col_ind = linear_sum_assignment(dissim)
                matching_cost = float(dissim[row_ind, col_ind].sum()) + abs(len_a - len_b)

                maxlen = max(len_a, len_b)
                diff = maxlen - matching_cost
                sent_sim = ((diff / len_a) + (diff / len_b)) * 0.5

                if sent_sim > 0.0:
                    rows.append(i)
                    cols.append(j)
                    data.append(sent_sim)

        return csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32)


class GraphSeg:
    def __init__(
        self,
        path_freqs: str,
        path_wordvecs: str,
        path_stop: str,
        treshold: float = 0.25,
        minseg: int = 1,
    ) -> None:
        if not (0.0 <= treshold <= 1.0):
            raise ValueError("treshold must be between 0 and 1")
        if minseg < 1:
            raise ValueError("minseg must be >= 1")

        self.treshold = treshold
        self.minseg = minseg

        self.ic = InformationContent(path_freqs, 1)
        self.wvs = WordVectorSpace(path_wordvecs)

        with open_text_file(path_stop, "rt") as fr:
            stopwords = set(load_lines(fr))

        self.graphbuilder = GraphBuilder(stopwords)

    @staticmethod
    def concat(snippets: Sequence[T], segmentation: Sequence[Sequence[int]]) -> Iterable[List[T]]:
        for seg in segmentation:
            yield [snippets[ind] for ind in seg]

    def segment(self, doc: "Doc") -> Iterable[List["Span"]]:
        snippets = list(doc.sents)
        if not snippets:
            return []

        similarity_matrix = self.graphbuilder.sentence_similarity_matrix(snippets, self.ic, self.wvs)

        # Filter edges > threshold directly on the sparse matrix before building the graph
        adj_matrix = similarity_matrix > self.treshold
        graph = nx.from_scipy_sparse_array(adj_matrix)
        cliques = list(find_cliques(graph))

        sequential_clusters = get_sequential_clusters(cliques, similarity_matrix, self.minseg)
        return self.concat(snippets, sequential_clusters)
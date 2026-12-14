import re
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


class SimilarityEngine:
    """
    Self-contained lexical recommendation and similarity detection engine
    using TF-IDF + Cosine Similarity and single-word Jaccard Similarity.
    Caches the TF-IDF vectorizer, matrix, and pre-tokenized word sets in memory
    until the stored topic list changes (Section 3.2.2).
    """

    _cache_version: int = 0
    _cached_signature: Optional[Tuple] = None
    _cached_index: Optional[Dict] = None

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)

    @classmethod
    def invalidate_cache(cls) -> None:
        """Invalidate the in-memory TF-IDF index whenever topics are added, edited, or deleted."""
        cls._cache_version += 1
        cls._cached_signature = None
        cls._cached_index = None

    def preprocess(self, text: str) -> str:
        """Lowercase, strip punctuation, and normalize whitespace."""
        if not text:
            return ""
        cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
        return " ".join(cleaned.split())

    def jaccard(self, title_a: str, title_b: str) -> float:
        """Compute single-word set Jaccard similarity: |A ∩ B| / |A ∪ B|."""
        set_a = set(self.preprocess(title_a).split())
        set_b = set(self.preprocess(title_b).split())
        if not set_a and not set_b:
            return 0.0
        union = set_a | set_b
        if not union:
            return 0.0
        return len(set_a & set_b) / len(union)

    def _build_tfidf(self, cleaned_titles: Sequence[str]) -> Tuple[TfidfVectorizer, object]:
        """Build a TF-IDF vectorizer and document matrix from cleaned titles."""
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        matrix = vectorizer.fit_transform(cleaned_titles)
        return vectorizer, matrix

    def _get_or_build_index(self, topics: Sequence[Dict]) -> Optional[Dict]:
        """Return cached TF-IDF matrix and pre-tokenized word sets, or build and cache them."""
        if not topics:
            return None

        first_id = topics[0].get("topic_id")
        last_id = topics[-1].get("topic_id")
        signature = (self._cache_version, len(topics), first_id, last_id)

        if self._cached_signature == signature and self._cached_index is not None:
            return self._cached_index

        valid_topics: List[Dict] = []
        valid_titles: List[str] = []
        word_sets: List[FrozenSet[str]] = []

        for topic in topics:
            c_title = self.preprocess(topic["title"])
            if c_title:
                valid_topics.append(topic)
                valid_titles.append(c_title)
                word_sets.append(frozenset(c_title.split()))

        if not valid_titles:
            return None

        vectorizer, tfidf_matrix = self._build_tfidf(valid_titles)
        index_data = {
            "topics": valid_topics,
            "titles": valid_titles,
            "word_sets": word_sets,
            "vectorizer": vectorizer,
            "tfidf_matrix": tfidf_matrix,
        }

        SimilarityEngine._cached_signature = signature
        SimilarityEngine._cached_index = index_data
        return index_data

    def recommend(
        self,
        keywords: str,
        topics: Sequence[Dict],
        top_n: int = 10,
    ) -> List[Dict]:
        """
        Return a ranked list of stored topics matching the student's keywords
        using content-based filtering (TF-IDF + Cosine Similarity).
        """
        cleaned_query = self.preprocess(keywords)
        if not cleaned_query or not topics:
            return []

        index_data = self._get_or_build_index(topics)
        if index_data is None:
            return []

        query_vec = index_data["vectorizer"].transform([cleaned_query])
        scores = cosine_similarity(query_vec, index_data["tfidf_matrix"]).flatten()

        ranked = []
        for topic, score in zip(index_data["topics"], scores):
            if score > 0.0:
                ranked.append(
                    {
                        "topic_id": topic["topic_id"],
                        "title": topic["title"],
                        "session_year": topic["session_year"],
                        "score": round(float(score), 4),
                    }
                )

        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[:top_n]

    def checkSimilarity(
        self,
        proposed_title: str,
        topics: Sequence[Dict],
        top_n: int = 5,
    ) -> Dict:
        """
        Compare a proposed title against all stored titles using TF-IDF Cosine
        Similarity and single-word Jaccard Similarity, returning the closest
        matches, scores, and a HIGH or LOW verdict against self.threshold.
        """
        cleaned_proposed = self.preprocess(proposed_title)
        if not cleaned_proposed or not topics:
            return {
                "proposed_title": proposed_title,
                "verdict": "LOW",
                "threshold": self.threshold,
                "top_topic_id": None,
                "cosine_score": 0.0,
                "jaccard_score": 0.0,
                "combined_score": 0.0,
                "matches": [],
            }

        index_data = self._get_or_build_index(topics)
        if index_data is None:
            return {
                "proposed_title": proposed_title,
                "verdict": "LOW",
                "threshold": self.threshold,
                "top_topic_id": None,
                "cosine_score": 0.0,
                "jaccard_score": 0.0,
                "combined_score": 0.0,
                "matches": [],
            }

        proposed_vec = index_data["vectorizer"].transform([cleaned_proposed])
        cosine_scores = cosine_similarity(proposed_vec, index_data["tfidf_matrix"]).flatten()
        proposed_words = frozenset(cleaned_proposed.split())
        proposed_len = len(proposed_words)

        results = []
        for topic, target_words, cos_val in zip(
            index_data["topics"], index_data["word_sets"], cosine_scores
        ):
            intersection_len = len(proposed_words & target_words)
            union_len = proposed_len + len(target_words) - intersection_len
            jac_val = (intersection_len / union_len) if union_len > 0 else 0.0
            cos_float = float(cos_val)
            combined_val = (cos_float + jac_val) / 2.0
            results.append(
                {
                    "topic_id": topic["topic_id"],
                    "title": topic["title"],
                    "session_year": topic["session_year"],
                    "cosine_score": round(cos_float, 4),
                    "jaccard_score": round(jac_val, 4),
                    "combined_score": round(combined_val, 4),
                }
            )

        results.sort(key=lambda item: item["combined_score"], reverse=True)
        top_matches = results[:top_n]
        best = top_matches[0] if top_matches else None

        if best:
            verdict = "HIGH" if best["combined_score"] >= self.threshold else "LOW"
            return {
                "proposed_title": proposed_title,
                "verdict": verdict,
                "threshold": self.threshold,
                "top_topic_id": best["topic_id"],
                "cosine_score": best["cosine_score"],
                "jaccard_score": best["jaccard_score"],
                "combined_score": best["combined_score"],
                "matches": top_matches,
            }

        return {
            "proposed_title": proposed_title,
            "verdict": "LOW",
            "threshold": self.threshold,
            "top_topic_id": None,
            "cosine_score": 0.0,
            "jaccard_score": 0.0,
            "combined_score": 0.0,
            "matches": [],
        }
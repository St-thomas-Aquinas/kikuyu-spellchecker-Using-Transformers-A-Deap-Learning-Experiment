"""
Kikuyu Spellchecker - core inference and correction engine.

Expected model directory:
    model/
        kikuyu_model.pt
        tokenizer.json
        kikuyu_frequency_dictionary.csv
        vocabulary.json
        spellchecker_config.json

This module loads an existing trained model. It does not train or modify it.
"""
from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein


# Kikuyu letters with diacritics are preserved. NFC handles composed Unicode.
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)


class KikuyuTransformer(nn.Module):
    """Architecture copied to match the trained checkpoint exactly."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        block_size: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.final_norm = nn.LayerNorm(embedding_dim)
        self.output_layer = nn.Linear(embedding_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, targets=None):
        _, sequence_length = x.shape
        if sequence_length > self.block_size:
            raise ValueError("Input exceeds the model's block_size.")

        positions = torch.arange(sequence_length, device=x.device)
        x = self.token_embedding(x) + self.position_embedding(positions)
        x = self.dropout(x)

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )
        x = self.transformer(x, mask=causal_mask, is_causal=True)
        logits = self.output_layer(self.final_norm(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss


class KikuyuSpellchecker:
    def __init__(self, model_dir: str | Path = "model", device: str | None = None):
        self.model_dir = Path(model_dir)
        self.config = self._load_json("spellchecker_config.json")

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.tokenizer = Tokenizer.from_file(
            str(self.model_dir / "tokenizer.json")
        )
        self.bos_id = int(self.config["bos_id"])
        self.eos_id = int(self.config["eos_id"])

        checkpoint_path = self.model_dir / "kikuyu_model.pt"
        try:
            saved = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )
        except TypeError:  # Compatibility with older PyTorch.
            saved = torch.load(checkpoint_path, map_location=self.device)

        self.model = KikuyuTransformer(
            vocab_size=int(saved["vocab_size"]),
            embedding_dim=int(saved["embedding_dim"]),
            num_heads=int(saved["num_heads"]),
            num_layers=int(saved["num_layers"]),
            block_size=int(saved["block_size"]),
            dropout=float(saved["dropout"]),
        ).to(self.device)

        self.model.load_state_dict(saved["model_state_dict"], strict=True)
        self.model.eval()
        self.block_size = int(saved["block_size"])
        self.vocab_size = int(saved["vocab_size"])

        self.word_counts = self._load_dictionary()
        self.vocabulary = set(self.word_counts)

        # Keep the exported vocabulary as a consistency check, not as a
        # replacement for the frequency dictionary.
        exported_vocab = self._load_json("vocabulary.json")
        if isinstance(exported_vocab, list):
            exported_vocab = {str(w).casefold() for w in exported_vocab}
            if exported_vocab != self.vocabulary:
                raise ValueError(
                    "vocabulary.json and the CSV dictionary do not match. "
                    "Please use files from the same model export."
                )

        self.spelling_index: dict[str, list[str]] = defaultdict(list)
        for word in self.vocabulary:
            self.spelling_index[self.orthographic_key(word)].append(word)
        self.spelling_keys = list(self.spelling_index.keys())

        # Values come from the exported configuration.
        self.min_similarity = float(self.config.get("min_similarity", 75))
        self.max_candidates = int(self.config.get("max_candidates", 10))
        self.min_context_improvement = float(
            self.config.get("min_context_improvement", 1.0)
        )

    def _load_json(self, filename: str) -> Any:
        path = self.model_dir / filename
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _load_dictionary(self) -> dict[str, int]:
        path = self.model_dir / "kikuyu_frequency_dictionary.csv"
        counts: dict[str, int] = {}
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"word", "frequency"}.issubset(reader.fieldnames or []):
                raise ValueError("Dictionary CSV must contain word,frequency columns.")
            for row in reader:
                word = unicodedata.normalize("NFC", row["word"].casefold().strip())
                if word:
                    counts[word] = int(row["frequency"])
        return counts

    @staticmethod
    def normalize_word(word: str) -> str:
        return unicodedata.normalize("NFC", word.casefold())

    @classmethod
    def orthographic_key(cls, word: str) -> str:
        """Retrieval key only: it does not equate the meanings of word forms."""
        word = cls.normalize_word(word)
        return word.replace("ũ", "u").replace("ĩ", "i")

    @staticmethod
    def preserve_case(original: str, replacement: str) -> str:
        if original.isupper():
            return replacement.upper()
        if original.istitle():
            return replacement[:1].upper() + replacement[1:]
        return replacement

    def contextual_sentence_score(self, sentence: str) -> dict[str, float]:
        sentence = unicodedata.normalize("NFC", sentence)
        ids = self.tokenizer.encode(sentence).ids
        sequence = [self.bos_id] + ids + [self.eos_id]
        x = torch.tensor(
            [sequence[:-1]], dtype=torch.long, device=self.device
        )
        y = torch.tensor(
            [sequence[1:]], dtype=torch.long, device=self.device
        )

        if x.size(1) > self.block_size:
            raise ValueError(
                f"Sentence exceeds the model context limit "
                f"({self.block_size} tokens)."
            )

        with torch.inference_mode():
            logits, _ = self.model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                y.reshape(-1),
            )
        loss_value = float(loss.item())
        return {
            "loss": loss_value,
            "perplexity": float(math.exp(min(loss_value, 80))),
        }

    def generate_spelling_candidates(
        self,
        word: str,
        limit: int | None = None,
        min_similarity: float | None = None,
    ) -> list[dict[str, Any]]:
        word = self.normalize_word(word)
        search_key = self.orthographic_key(word)
        limit = int(limit or self.max_candidates)
        min_similarity = (
            self.min_similarity if min_similarity is None else min_similarity
        )

        # A recognized form is not treated as a spelling error.
        if word in self.vocabulary or len(search_key) < 4:
            return []

        matches = process.extract(
            search_key,
            self.spelling_keys,
            scorer=fuzz.ratio,
            limit=max(limit * 8, 40),
        )

        max_distance = 1 if len(search_key) <= 5 else 2
        candidates: dict[str, dict[str, Any]] = {}

        for matched_key, similarity, _ in matches:
            if similarity < min_similarity:
                continue
            if abs(len(search_key) - len(matched_key)) > max_distance:
                continue

            distance = Levenshtein.distance(search_key, matched_key)
            if distance > max_distance:
                continue

            for candidate in self.spelling_index[matched_key]:
                if candidate == word:
                    continue
                candidates[candidate] = {
                    "candidate": candidate,
                    "similarity": float(similarity),
                    "distance": int(distance),
                    "frequency": int(self.word_counts.get(candidate, 0)),
                }

        results = list(candidates.values())
        results.sort(
            key=lambda item: (
                item["distance"],
                -item["similarity"],
                -item["frequency"],
            )
        )
        return results[:limit]

    def rank_candidates_in_context(
        self,
        sentence: str,
        word_match: re.Match,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        original_word = word_match.group()
        start, end = word_match.span()

        try:
            original_loss = self.contextual_sentence_score(sentence)["loss"]
        except ValueError:
            return []

        max_frequency = max((x["frequency"] for x in candidates), default=1) or 1
        ranked = []

        for item in candidates:
            replacement = self.preserve_case(original_word, item["candidate"])
            changed_sentence = sentence[:start] + replacement + sentence[end:]

            try:
                candidate_loss = self.contextual_sentence_score(
                    changed_sentence
                )["loss"]
            except ValueError:
                continue

            improvement = (
                (original_loss - candidate_loss) / max(original_loss, 1e-12)
            ) * 100

            similarity_score = item["similarity"] / 100.0
            frequency_score = (
                math.log1p(item["frequency"]) / math.log1p(max_frequency)
            )
            context_score = max(0.0, min(1.0, improvement / 20.0))
            combined_score = (
                0.50 * similarity_score
                + 0.20 * frequency_score
                + 0.30 * context_score
            )

            ranked.append({
                **item,
                "candidate": replacement,
                "original_loss": round(original_loss, 4),
                "candidate_loss": round(candidate_loss, 4),
                "improvement_percent": round(improvement, 2),
                "combined_score": round(combined_score, 4),
                "corrected_sentence": changed_sentence,
            })

        ranked.sort(
            key=lambda x: (
                -x["combined_score"],
                -x["improvement_percent"],
                -x["frequency"],
            )
        )

        # Do not present a candidate unless the language model improves
        # enough on the complete sentence.
        return [
            item for item in ranked
            if item["improvement_percent"] >= self.min_context_improvement
        ]

    def check_text(self, text: str) -> dict[str, Any]:
        """Analyze text and return suggestions; never silently rewrite input."""
        text = unicodedata.normalize("NFC", text)
        report: dict[str, Any] = {
            "original_text": text,
            "total_words": 0,
            "recognized_words": 0,
            "unrecognized_words": [],
            "suggestions": [],
            "total_suggestions": 0,
            "notes": [
                "An unrecognized word is not automatically an error.",
                "Suggestions are ranked evidence, not guaranteed corrections.",
                "The original text is never changed automatically.",
            ],
        }

        # Sentence splitting retains the sentence text used for LM scoring.
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        sentence_number = 0

        for sentence in sentences:
            if not sentence.strip():
                continue
            sentence_number += 1
            matches = list(WORD_PATTERN.finditer(sentence))
            report["total_words"] += len(matches)

            for match in matches:
                original = match.group()
                normalized = self.normalize_word(original)

                if normalized in self.vocabulary:
                    report["recognized_words"] += 1
                    continue

                report["unrecognized_words"].append({
                    "sentence_number": sentence_number,
                    "word": original,
                    "sentence": sentence,
                })

                candidates = self.generate_spelling_candidates(original)
                ranked = self.rank_candidates_in_context(
                    sentence, match, candidates
                )

                if ranked:
                    best = ranked[0]
                    report["suggestions"].append({
                        "sentence_number": sentence_number,
                        "original": original,
                        "suggestion": best["candidate"],
                        "type": "Possible spelling correction",
                        "similarity": best["similarity"],
                        "frequency": best["frequency"],
                        "context_improvement_percent": best["improvement_percent"],
                        "ranking_score": best["combined_score"],
                        "original_sentence": sentence,
                        "corrected_sentence": best["corrected_sentence"],
                        "alternatives": ranked[1:5],
                    })

        report["total_suggestions"] = len(report["suggestions"])
        return report

    def check_word(self, word: str) -> dict[str, Any]:
        """Convenience method for a single word."""
        return self.check_text(word)

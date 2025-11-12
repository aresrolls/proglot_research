# -*- coding: utf-8 -*-
"""Module providing a cleaned FoodNutritionAPI.

This module removes interactive prints and language autodetection.
It exposes a single public method: ``get_food_nutrition(language, query)``.
Internal helpers have been prefixed with an underscore.
"""

from typing import Optional, Dict, Any, Tuple, List
import logging
import requests
import numpy as np
import threading

logger = logging.getLogger(__name__)

# Optional dependencies: transformers pipeline (for translation) and sentence-transformers for embeddings
try:
    from transformers import pipeline
    import torch
except Exception:  # pragma: no cover - optional runtime dependency
    pipeline = None
    torch = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional runtime dependency
    SentenceTransformer = None


class FoodNutritionAPI:
    # Shared embedding model across instances (optional)
    _shared_embedding_model: Optional[Any] = None
    _shared_embedding_lock = threading.Lock()

    def __init__(self, usda_api_key: str = "wFO4mGYgRNDDdqJ5dCAf1BMVwzF4Uz4Jg0fhCDh6", *, embedding_model: Optional[Any] = None, share_embedding_model: bool = False):
        """Create a FoodNutritionAPI instance.

        Args:
            usda_api_key: USDA API key.
            embedding_model: optional pre-initialized SentenceTransformer instance to use.
            share_embedding_model: when True, initialize and cache a shared model on the class so
                multiple instances reuse the same SentenceTransformer.
        """
        self.usda_api_key = usda_api_key
        self.translator = None
        self._initialize_translator()

        # Embedding model handling (lazy initialization)
        self._embedding_model = embedding_model
        self._embedding_lock = threading.Lock()
        self._use_shared_embedding = bool(share_embedding_model)

    # Translation initialization and helper (kept internal)
    def _initialize_translator(self) -> None:
        """Attempt to initialize a translation pipeline; failure is non-fatal."""
        if pipeline is None:
            logger.debug("transformers pipeline is not available; translation disabled")
            self.translator = None
            return

        try:
            device = torch.device("mps") if torch is not None and torch.backends.mps.is_available() else torch.device("cpu")
            # device = 0 if torch is not None and torch.mps.is_available() else -1
            self.translator = pipeline("translation", model="Helsinki-NLP/opus-mt-ru-en", device=device)
            logger.debug("Translation pipeline initialized")
        except Exception as exc:
            logger.debug("Translation pipeline initialization failed: %s", exc)
            self.translator = None

    def _translate_to_english(self, text: str) -> str:
        """Translate text to English using the initialized pipeline; fall back to input on error."""
        if not self.translator:
            logger.debug("Translator not available; returning original text")
            return text

        try:
            result = self.translator(text)
            translated = result[0].get("translation_text", text)
            logger.debug("Translated '%s' -> '%s'", text, translated)
            return translated
        except Exception as exc:
            logger.debug("Translation failed: %s", exc)
            return text

    # API search helpers (internal)
    def _search_usda_food(self, query: str, page_size: int = 3) -> Optional[Dict[str, Any]]:
        url = "https://api.nal.usda.gov/fdc/v1/foods/search"
        params = {
            "api_key": self.usda_api_key,
            "query": query,
            "pageSize": page_size,
            "dataType": ["Foundation", "SR Legacy", "Branded"],
        }

        try:
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            logger.debug("USDA request failed: %s", exc)
            return None

    def _search_open_food_facts(self, query: str, language: str = "en", page_size: int = 5) -> Optional[Dict[str, Any]]:
        url = "https://world.openfoodfacts.org/cgi/search.pl"
        if language == "ru":
            url = "https://ru.openfoodfacts.org/cgi/search.pl"

        params = {
            "search_terms": query,
            "search_simple": 1,
            "action": "process",
            "json": 1,
            "page_size": page_size,
        }

        try:
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            logger.debug("OpenFoodFacts request failed: %s", exc)
            return None

    # Scoring and selection (internal)
    def _calculate_nutrition_completeness_score(self, product_data: Dict[str, Any]) -> float:
        if not product_data or "nutriments" not in product_data:
            return 0.0

        nutriments = product_data.get("nutriments", {})

        critical_nutrients = ["energy-kcal", "proteins", "fat", "carbohydrates"]
        important_nutrients = ["sugars", "fiber", "sodium", "saturated-fat"]
        additional_nutrients = ["calcium", "iron", "potassium", "vitamin-c", "vitamin-a"]

        score = 0.0
        max_score = 0.0

        for nutrient in critical_nutrients:
            max_score += 3
            if nutriments.get(nutrient) is not None:
                score += 3

        for nutrient in important_nutrients:
            max_score += 2
            if nutriments.get(nutrient) is not None:
                score += 2

        for nutrient in additional_nutrients:
            max_score += 1
            if nutriments.get(nutrient) is not None:
                score += 1

        has_critical = any(nutriments.get(n) is not None for n in critical_nutrients)
        if not has_critical:
            score = max(score * 0.3, 0.0)

        return (score / max_score) * 100.0 if max_score > 0 else 0.0

    def _select_best_product(self, products: list) -> Optional[Dict[str, Any]]:
        """Select best product.

        If sentence-transformers is available and at least two products have completeness > 30,
        selection by cosine similarity to the query (computed elsewhere) will be used by caller.
        This helper returns the highest completeness-scoring product as a fallback.
        """
        if not products:
            return None

        scored = []
        for prod in products:
            sc = self._calculate_nutrition_completeness_score(prod)
            scored.append((sc, prod))

        scored.sort(key=lambda x: x[0], reverse=True)
        best = scored[0][1] if scored else None
        logger.debug("Selected best product with score %.1f", scored[0][0] if scored else 0.0)
        return best

    def _compute_embeddings(self, texts: List[str]) -> Optional[np.ndarray]:
        """Compute embeddings for a list of texts using sentence-transformers if available.

        The model is initialized once per-instance (or shared across instances when
        `share_embedding_model=True` was passed to the constructor). Initialization is
        thread-safe.
        """
        if SentenceTransformer is None:
            logger.debug("SentenceTransformer not available; embeddings disabled")
            return None

        # Ensure embedding model is initialized lazily and thread-safely
        model = None
        if self._use_shared_embedding:
            # initialize shared model on the class if needed
            if FoodNutritionAPI._shared_embedding_model is None:
                with FoodNutritionAPI._shared_embedding_lock:
                    if FoodNutritionAPI._shared_embedding_model is None:
                        try:
                            FoodNutritionAPI._shared_embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
                        except Exception as exc:
                            logger.debug("Failed to initialize shared embedding model: %s", exc)
                            return None
            model = FoodNutritionAPI._shared_embedding_model
        else:
            # per-instance model
            if self._embedding_model is None:
                with self._embedding_lock:
                    if self._embedding_model is None:
                        try:
                            self._embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
                        except Exception as exc:
                            logger.debug("Failed to initialize embedding model: %s", exc)
                            return None
            model = self._embedding_model

        try:
            embs = model.encode(texts, convert_to_numpy=True)
            return embs
        except Exception as exc:
            logger.debug("Embedding computation failed: %s", exc)
            return None

    def _coerce_number(self, value: Any) -> Any:
        """Coerce numeric-like values to int or float. Returns original value when not numeric.

        - If value is int -> return int
        - If value is float -> return int if integer-valued else float
        - If value is a numeric string -> parse to int or float accordingly
        - Otherwise return value unchanged
        """
        if value is None:
            return None

        # ints are fine
        if isinstance(value, int) and not isinstance(value, bool):
            return value

        # floats -> convert to int when whole
        if isinstance(value, float):
            if value.is_integer():
                return int(value)
            return float(value)

        # strings: try to parse as float
        if isinstance(value, str):
            s = value.strip()
            if s == "":
                return value
            try:
                if "." in s or "e" in s or "E" in s:
                    f = float(s)
                    return int(f) if float(f).is_integer() else float(f)
                else:
                    # try int first
                    i = int(s)
                    return i
            except ValueError:
                try:
                    f = float(s)
                    return int(f) if float(f).is_integer() else float(f)
                except ValueError:
                    return value

        return value

    def _get_int_field(self, data: Optional[Dict[str, Any]], key: str, default: int = 0) -> int:
        """Safely retrieve an integer field from a mapping, handling strings/floats.

        Returns default when the value cannot be parsed as a number.
        """
        if not data:
            return default

        raw = data.get(key, default)
        coerced = self._coerce_number(raw)
        if isinstance(coerced, int) and not isinstance(coerced, bool):
            return coerced
        if isinstance(coerced, float):
            return int(coerced)
        try:
            return int(coerced)
        except Exception:
            return default

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        # expects 1D arrays
        if a is None or b is None:
            return -1.0
        a_norm = a / (np.linalg.norm(a) + 1e-12)
        b_norm = b / (np.linalg.norm(b) + 1e-12)
        return float(np.dot(a_norm, b_norm))

    # Parsing helpers (internal)
    def _parse_usda_data(self, usda_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not usda_data or usda_data.get("totalHits", 0) == 0:
            return None

        food = usda_data.get("foods", [])[0]
        nutrients = {}
        for nutrient in food.get("foodNutrients", []):
            nid = nutrient.get("nutrientId")
            nutrients[nid] = {
                "name": nutrient.get("nutrientName", ""),
                "value": self._coerce_number(nutrient.get("value")),
                "unit": nutrient.get("unitName", ""),
            }

        return {
            "source": "USDA",
            "name": food.get("description", "Unknown"),
            "fdc_id": self._coerce_number(food.get("fdcId")),
            "category": food.get("foodCategory", ""),
            "nutrients": nutrients,
        }

    def _parse_open_food_facts_data(self, off_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not off_data or off_data.get("count", 0) == 0:
            return None

        products = off_data.get("products", [])
        logger.debug("OpenFoodFacts: found %d products", len(products))

        best = self._select_best_product(products)
        if not best:
            return None

        nutriments = best.get("nutriments", {})
        nutrients_mapping = {
            "energy-kcal": {"id": 1008, "name": "Energy"},
            "proteins": {"id": 1003, "name": "Protein"},
            "fat": {"id": 1004, "name": "Total lipid (fat)"},
            "carbohydrates": {"id": 1005, "name": "Carbohydrate, by difference"},
            "sugars": {"id": 2000, "name": "Sugars, total including NLEA"},
            "fiber": {"id": 1079, "name": "Fiber, total dietary"},
            "sodium": {"id": 1093, "name": "Sodium, Na"},
            "calcium": {"id": 1087, "name": "Calcium, Ca"},
            "iron": {"id": 1089, "name": "Iron, Fe"},
            "potassium": {"id": 1092, "name": "Potassium, K"},
            "vitamin-c": {"id": 1162, "name": "Vitamin C, total ascorbic acid"},
            "vitamin-a": {"id": 1104, "name": "Vitamin A, IU"},
        }

        nutrients = {}
        for off_key, usda_info in nutrients_mapping.items():
            if off_key in nutriments and nutriments[off_key] is not None:
                nutrients[usda_info["id"]] = {
                    "name": usda_info["name"],
                    "value": self._coerce_number(nutriments[off_key]),
                    "unit": nutriments.get(f"{off_key}_unit", "g"),
                }

        return {
            "source": "Open Food Facts",
            "name": best.get("product_name", "Unknown"),
            "barcode": best.get("code"),
            "brand": best.get("brands", ""),
            "category": best.get("categories", ""),
            "completeness_score": self._coerce_number(self._calculate_nutrition_completeness_score(best)),
            "nutrients": nutrients,
        }

    def _convert_off_product(self, best: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a single OpenFoodFacts product dict into the normalized structure."""
        nutriments = best.get("nutriments", {})
        nutrients_mapping = {
            "energy-kcal": {"id": 1008, "name": "Energy"},
            "proteins": {"id": 1003, "name": "Protein"},
            "fat": {"id": 1004, "name": "Total lipid (fat)"},
            "carbohydrates": {"id": 1005, "name": "Carbohydrate, by difference"},
            "sugars": {"id": 2000, "name": "Sugars, total including NLEA"},
            "fiber": {"id": 1079, "name": "Fiber, total dietary"},
            "sodium": {"id": 1093, "name": "Sodium, Na"},
            "calcium": {"id": 1087, "name": "Calcium, Ca"},
            "iron": {"id": 1089, "name": "Iron, Fe"},
            "potassium": {"id": 1092, "name": "Potassium, K"},
            "vitamin-c": {"id": 1162, "name": "Vitamin C, total ascorbic acid"},
            "vitamin-a": {"id": 1104, "name": "Vitamin A, IU"},
        }

        nutrients = {}
        for off_key, usda_info in nutrients_mapping.items():
            if off_key in nutriments and nutriments[off_key] is not None:
                nutrients[usda_info["id"]] = {
                    "name": usda_info["name"],
                    "value": self._coerce_number(nutriments[off_key]),
                    "unit": nutriments.get(f"{off_key}_unit", "g"),
                }

        return {
            "source": "Open Food Facts",
            "name": best.get("product_name", "Unknown"),
            "barcode": best.get("code"),
            "brand": best.get("brands", ""),
            "category": best.get("categories", ""),
            "completeness_score": self._calculate_nutrition_completeness_score(best),
            "nutrients": nutrients,
        }

    def _select_by_embedding(self, products: List[Dict[str, Any]], query: str, threshold: float = 30.0) -> Optional[Dict[str, Any]]:
        """Select a product by embedding similarity to the query.

        Filters products by completeness > threshold, computes embeddings for the query and
        each product name, and returns the product with highest cosine similarity.
        Returns None if embeddings are not available or no candidates.
        """
        # collect candidates
        candidates = [p for p in products if self._calculate_nutrition_completeness_score(p) > threshold]
        if not candidates:
            logger.debug("No candidates meet completeness > %s", threshold)
            return None

        # build texts: query + candidate names
        names = [p.get("product_name") or p.get("product_name_en") or "" for p in candidates]
        texts = [query] + names
        embs = self._compute_embeddings(texts)
        if embs is None:
            logger.debug("Embeddings not available; cannot select by embedding")
            return None

        q_emb = embs[0]
        prod_embs = embs[1:]

        best_idx = -1
        best_sim = -1.0
        for i, emb in enumerate(prod_embs):
            sim = self._cosine_similarity(q_emb, emb)
            if sim > best_sim:
                best_sim = sim
                best_idx = i

        if best_idx < 0:
            return None

        logger.debug("Best embedding match similarity=%.4f for product '%s'", best_sim, names[best_idx])
        return candidates[best_idx]

    def _format_nutrition_info(self, product_data: Dict[str, Any]) -> str:
        """Return a compact multi-line string describing the product nutrition info."""
        if not product_data:
            return "No nutrition data available"

        lines = []
        score = product_data.get("completeness_score")
        score_str = f" | completeness: {score:.1f}%" if score is not None else ""
        lines.append(f"Source: {product_data.get('source')}{score_str}")
        lines.append(f"Name: {product_data.get('name')}")
        if product_data.get("source") == "Open Food Facts":
            lines.append(f"Brand: {product_data.get('brand', '')}")

        nutrients = product_data.get("nutrients", {})
        if not nutrients:
            lines.append("No nutrient entries")
            return "\n".join(lines)

        # basic nutrients
        for nid, label in ((1008, "Energy"), (1003, "Protein"), (1004, "Fat"), (1005, "Carbs")):
            n = nutrients.get(nid)
            if n:
                lines.append(f"{label}: {n.get('value')} {n.get('unit')}")

        # micro
        for nid in (1093, 1087, 1089, 1092, 1162, 1104):
            n = nutrients.get(nid)
            if n:
                lines.append(f"{n.get('name')}: {n.get('value')} {n.get('unit')}")

        return "\n".join(lines)

    # Public method requested by user
    def get_food_nutrition(self, language: str, query: str) -> Optional[Dict[str, Any]]:
        """Public entry point.

        Args:
            language: two-letter language code for initial search (e.g., 'en', 'ru').
            query: the product query string.

        Returns:
            A dictionary with parsed product data (or None if not found). The caller
            can use ``_format_nutrition_info`` to get a human-readable string.
        """
        logger.debug("Searching for '%s' (language=%s)", query, language)

        # Stage 1: search OpenFoodFacts in the provided language
        off_data = self._search_open_food_facts(query, language=language, page_size=5)
        if off_data and self._get_int_field(off_data, "count", 0) > 0:
            products = off_data.get("products", [])
            # Try embedding-based selection first
            selected = self._select_by_embedding(products, query)
            if selected is not None:
                product = self._convert_off_product(selected)
                if product and product.get("completeness_score", 0) > 30:
                    logger.debug("Found sufficiently complete product in OpenFoodFacts (embedding)")
                    return product

            # Fallback to previous completeness-based selection
            product = self._parse_open_food_facts_data(off_data)
            if product and product.get("completeness_score", 0) > 30:
                logger.debug("Found sufficiently complete product in OpenFoodFacts")
                return product

        # Stage 2: if language is not English, try translated query in OpenFoodFacts (English)
        english_query = query
        if language != "en":
            english_query = self._translate_to_english(query)
            off_data_en = self._search_open_food_facts(english_query, language="en", page_size=5)
            if off_data_en and self._get_int_field(off_data_en, "count", 0) > 0:
                products = off_data_en.get("products", [])
                selected = self._select_by_embedding(products, english_query)
                if selected is not None:
                    product = self._convert_off_product(selected)
                    if product and int(product.get("completeness_score", 0)) > 30:
                        logger.debug("Found sufficiently complete product in OpenFoodFacts (translated, embedding)")
                        return product

                product = self._parse_open_food_facts_data(off_data_en)
                if product and int(product.get("completeness_score", 0)) > 30:
                    logger.debug("Found sufficiently complete product in OpenFoodFacts (translated)")
                    return product

        # Stage 3: search USDA with English query
        usda_data = self._search_usda_food(english_query, page_size=3)
        if usda_data and self._get_int_field(usda_data, "totalHits", 0) > 0:
            product = self._parse_usda_data(usda_data)
            if product:
                logger.debug("Found product in USDA")
                return product

        logger.debug("No product found with sufficient data")
        return None


    
"""Surrogate substitution: replace ``[TAG]`` placeholders with realistic fakes.

Two interchangeable back ends sit behind one engine:

* **Faker** (preferred, locale-aware) - used when the ``faker`` package is installed.
* **Pool** (fallback) - static, language-specific word lists following the same
  rules, so quality degrades gracefully instead of the feature failing.

Behaviour shared by both back ends:

* All 19 anonymizer tags are supported. Model tag names (``LOC_CITY``) and
  placeholder names (``CITY``) are accepted interchangeably.
* The same original entity maps to the same fake everywhere (case-insensitive);
  different originals get different fakes; a fake never equals its original.
  "Max" later in a dialogue reuses the first name chosen for "Max Mustermann".
* Shapes are preserved: a one-word name gets a first name, codes keep their
  letter/digit pattern, weekdays stay weekdays, dates follow the language.
* Consistency uses the anonymizer's *entity map* (originals per tag in document
  order). If the placeholder count no longer matches the map (text was edited),
  consistency is skipped for that tag and a warning is returned.
* Speaker labels (``SPEAKER_00:``) are never touched, so output can go straight
  to text-to-speech.
* Originals are never logged; the engine keeps only salted hashes.
"""
from __future__ import annotations

import hashlib
import logging
import os
import random
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# --- Tag registry -------------------------------------------------------------
#: Model tag name -> placeholder name used in the anonymized text.
TAG_ALIASES = {
    "PERSON_EMAIL": "EMAIL", "PERSON_SOCIAL_RELATION": "NAME_RELATIVE", "ORG": "ORGANISATION",
    "LOC_CITY": "CITY", "LOC_COUNTRY": "COUNTRY", "LOC_STREET": "STREET", "LOC_ZIP": "ZIP",
    "LOC_HOUSENUMBER": "HOUSENUMBER", "LOC_OTHER": "LOCATION", "DATETIME_AGE": "AGE",
    "CODE_PHONE": "PHONE", "CODE_URL": "URL",
}
SUPPORTED_TAGS = frozenset({
    "PERSON", "EMAIL", "NAME_RELATIVE", "ORGANISATION", "CITY", "COUNTRY", "STREET", "ZIP",
    "HOUSENUMBER", "LOCATION", "DATETIME", "AGE", "CODE", "PHONE", "URL", "PROFESSION",
    "PRODUCT", "QUANTITY", "MISC",
})
PLACEHOLDER_RE = re.compile(r"\[([A-Z][A-Z0-9_]*)\]")

#: UI language code -> Faker locale.
LANG_LOCALES = {
    "EN": "en_US", "DE": "de_DE", "FR": "fr_FR", "ES": "es_ES", "IT": "it_IT",
    "PL": "pl_PL", "PT": "pt_BR", "FI": "fi_FI", "TR": "tr_TR", "AR": "ar_AA", "HI": "hi_IN",
}
_LANG_ALIASES = {"SP": "ES"}
DATE_PATTERNS = {"EN": "%m/%d/%Y", "DE": "%d.%m.%Y", "PL": "%d.%m.%Y", "FI": "%d.%m.%Y",
                 "TR": "%d.%m.%Y"}
DEFAULT_DATE_PATTERN = "%d/%m/%Y"
PHONE_PREFIX = {"EN": "+1", "DE": "+49", "FR": "+33", "ES": "+34", "IT": "+39", "PL": "+48",
                "PT": "+55", "FI": "+358", "TR": "+90", "AR": "+966", "HI": "+91"}
MAX_TEXT_CHARS = 5_000_000


def canonical_tag(name: str) -> str:
    """Maps ``"[PERSON]"``, ``"person"`` or ``"LOC_CITY"`` to ``"PERSON"``/``"CITY"``."""
    name = name.strip().strip("[]").upper()
    return TAG_ALIASES.get(name, name)


def normalize_lang(value: Optional[str]) -> str:
    """Normalises ``"de"``, ``"DE"``, ``"de_DE,en_US"``, ``"auto"`` to a language key.

    Unknown values and ``auto`` fall back to ``"EN"``.
    """
    if not value:
        return "EN"
    code = re.split(r"[,\s;]", str(value).strip())[0]
    code = re.split(r"[_-]", code)[0].upper()
    code = _LANG_ALIASES.get(code, code)
    return code if code in LANG_LOCALES else "EN"


# --- Static pools (fallback back end) -----------------------------------------
# Compact on purpose: the fallback only has to be plausible and consistent.
POOLS: Dict[str, Dict[str, List[str]]] = {
    "EN": {
        "first": "John Emma Michael Sophia Daniel Olivia James Emily Benjamin Charlotte Henry Mia".split(),
        "last": "Smith Johnson Brown Miller Wilson Moore Taylor Davis Clark Walker Harris Young".split(),
        "city": "London,Boston,Seattle,Chicago,Dublin,Leeds,Bristol,Manchester,Toronto,Denver,Austin,Portland".split(","),
        "street": "Oak Avenue,Maple Road,Pine Street,Cedar Lane,Elm Street,Park Avenue,River Road,Mill Road,Station Road,Church Lane".split(","),
        "company": ["Acme Corporation", "Northbridge University", "Blue River Consulting",
                    "Pioneer Software Ltd.", "Summit Financial Partners", "Evergreen Construction",
                    "Metro Insurance Services", "Green Valley Hospital", "Digital Innovation Labs",
                    "Western Manufacturing Inc."],
        "job": "teacher engineer nurse lawyer designer accountant electrician chef journalist pharmacist architect mechanic".split(),
        "word": "window river garden table bridge lantern meadow harbour".split(),
        "country": "Canada Ireland Norway Portugal Australia Iceland Belgium Austria".split(),
        "product": "smartphone laptop camera tablet headphones printer".split(),
        "weekday": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
        "relation": "mother father sister brother aunt uncle cousin grandmother grandfather wife husband daughter son".split(),
    },
    "DE": {
        "first": "Max Anna Peter Laura Thomas Julia Lukas Sarah Felix Leonie Jonas Marie".split(),
        "last": "Müller Schmidt Weber Fischer Wagner Becker Hoffmann Koch Bauer Richter Klein Wolf".split(),
        "city": "Hamburg,München,Köln,Frankfurt,Stuttgart,Dresden,Leipzig,Bremen,Hannover,Düsseldorf,Dortmund,Nürnberg".split(","),
        "street": "Gartenweg,Schillerstraße,Goethestraße,Bergstraße,Dorfstraße,Mühlenweg,Kirchstraße,Lindenweg,Parkstraße,Wiesenweg".split(","),
        "company": ["Muster GmbH", "Beispiel AG", "Klinikum Nordstadt", "Norddeutsche Logistik GmbH",
                    "Rhein-Main Consulting", "Innovationslabor Dresden", "Bildungswerk Süd",
                    "Energieversorgung Mitte"],
        "job": "Lehrer Ingenieur Krankenpfleger Anwalt Designer Buchhalter Elektriker Koch Journalist Apotheker Architekt Mechaniker".split(),
        "word": "Fenster Fluss Garten Tisch Brücke Laterne Wiese Hafen".split(),
        "country": "Kanada Irland Norwegen Portugal Australien Island Belgien Österreich".split(),
        "product": "Smartphone Laptop Kamera Tablet Kopfhörer Drucker".split(),
        "weekday": "Montag Dienstag Mittwoch Donnerstag Freitag Samstag Sonntag".split(),
        "relation": "Mutter Vater Schwester Bruder Tante Onkel Cousine Oma Opa Frau Mann Tochter Sohn".split(),
    },
    "FR": {
        "first": "Lucas Léa Hugo Chloé Louis Manon Jules Camille Arthur Inès Paul Sarah".split(),
        "last": "Martin Bernard Dubois Thomas Robert Richard Petit Durand Leroy Moreau Simon Laurent".split(),
        "city": "Lyon,Marseille,Toulouse,Nantes,Bordeaux,Lille,Rennes,Strasbourg,Nice,Dijon".split(","),
        "street": ["rue des Lilas", "rue Victor Hugo", "avenue de la Gare", "rue du Moulin",
                   "rue des Écoles", "boulevard Pasteur"],
        "company": ["Société Dupont SA", "Clinique du Parc", "Groupe Lumière",
                    "Atelier Moderne SARL", "Banque du Nord"],
        "job": "enseignant ingénieur infirmier avocat designer comptable électricien cuisinier journaliste pharmacien".split(),
        "word": "fenêtre rivière jardin table pont lanterne prairie port".split(),
        "country": "Canada Irlande Norvège Portugal Australie Islande Belgique Autriche".split(),
        "product": ["smartphone", "ordinateur portable", "appareil photo", "tablette", "casque", "imprimante"],
        "weekday": "lundi mardi mercredi jeudi vendredi samedi dimanche".split(),
        "relation": ["mère", "père", "sœur", "frère", "tante", "oncle", "cousin", "grand-mère",
                     "grand-père", "femme", "mari", "fille", "fils"],
    },
    "ES": {
        "first": "Pablo Lucía Javier Carmen Sergio Marta Diego Elena Álvaro Paula Andrés Sofía".split(),
        "last": "García Fernández González Rodríguez López Martínez Sánchez Pérez Gómez Ruiz Díaz Moreno".split(),
        "city": "Sevilla,Valencia,Bilbao,Zaragoza,Málaga,Granada,Valladolid,Alicante,Córdoba,Murcia".split(","),
        "street": ["Calle Mayor", "Calle del Sol", "Avenida de la Paz", "Calle Real", "Calle Nueva",
                   "Plaza del Carmen"],
        "company": ["Grupo Solana S.L.", "Clínica del Mar", "Constructora Levante",
                    "Banco del Norte", "Consultora Atlas"],
        "job": "profesor ingeniero enfermero abogado diseñador contable electricista cocinero periodista farmacéutico".split(),
        "word": "ventana río jardín mesa puente linterna prado puerto".split(),
        "country": "Canadá Irlanda Noruega Portugal Australia Islandia Bélgica Austria".split(),
        "product": ["smartphone", "portátil", "cámara", "tableta", "auriculares", "impresora"],
        "weekday": "lunes martes miércoles jueves viernes sábado domingo".split(),
        "relation": "madre padre hermana hermano tía tío primo abuela abuelo esposa esposo hija hijo".split(),
    },
}
_ALL_WEEKDAYS = {d.casefold() for lang in POOLS.values() for d in lang["weekday"]}


# --- Dates, ages, organisations: shape-preserving helpers --------------------
# Dates are not replaced by a random full date any more. Every engine (= one
# document) picks ONE random shift; each date-like part of a DATETIME entity
# is shifted by it and written back in its original form. Intervals stay
# intact ("two weeks later"), weekdays agree with shifted dates, and text that
# carries no date information ("gestern", "an Weihnachten") is left as is.
MONTHS: Dict[str, List[str]] = {
    "EN": "January February March April May June July August September October November December".split(),
    "DE": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(),
    "FR": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
    "ES": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(),
    "IT": "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre".split(),
}
_MONTH_LOOKUP: Dict[str, Tuple[str, int, bool]] = {}      # word -> (lang, index, abbreviated)
for _lang, _names in MONTHS.items():
    for _i, _name in enumerate(_names):
        _MONTH_LOOKUP.setdefault(_name.casefold(), (_lang, _i, False))
        if len(_name) > 4:
            _MONTH_LOOKUP.setdefault(_name[:3].casefold(), (_lang, _i, True))
_MONTH_RE = "|".join(sorted((re.escape(w) for w in _MONTH_LOOKUP), key=len, reverse=True))
_WEEKDAY_LOOKUP: Dict[str, Tuple[str, int]] = {}
for _lang, _pools in POOLS.items():
    for _i, _name in enumerate(_pools["weekday"]):
        _WEEKDAY_LOOKUP.setdefault(_name.casefold(), (_lang, _i))
_WEEKDAY_RE = "|".join(sorted((re.escape(w) for w in _WEEKDAY_LOOKUP), key=len, reverse=True))
_YEAR = r"(?:1[89]\d\d|20\d\d)"


def _cased(template: str, value: str) -> str:
    """Gives ``value`` the capitalisation of ``template`` (upper, lower or title)."""
    if len(template) > 1 and template.isupper():
        return value.upper()
    if template[:1].islower():
        return value.lower()
    return value[:1].upper() + value[1:]


def _ordinal_en(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return "%d%s" % (n, suffix)


def _num_words() -> Dict[str, Dict[int, str]]:
    """Number words 0-99 for the languages whose ages are written out in words."""
    de_units = ("null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn "
                "vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn").split()
    de_tens = "zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split()
    en_units = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                "fourteen fifteen sixteen seventeen eighteen nineteen").split()
    en_tens = "twenty thirty forty fifty sixty seventy eighty ninety".split()
    de, en = {}, {}
    for n in range(100):
        if n < 20:
            de[n], en[n] = de_units[n], en_units[n]
        else:
            t, u = divmod(n, 10)
            de[n] = de_tens[t - 2] if not u else ("ein" if u == 1 else de_units[u]) + "und" + de_tens[t - 2]
            en[n] = en_tens[t - 2] if not u else en_tens[t - 2] + "-" + en_units[u]
    return {"DE": de, "EN": en}


NUM_WORDS = _num_words()
_WORD_TO_NUM: Dict[str, Tuple[str, int]] = {}
for _lang, _words in NUM_WORDS.items():
    for _n, _w in _words.items():
        _WORD_TO_NUM.setdefault(_w, (_lang, _n))
        _WORD_TO_NUM.setdefault(_w.replace("-", " "), (_lang, _n))
_WORD_TO_NUM.setdefault("ein", ("DE", 1))
_NUM_WORD_RE = "|".join(sorted((re.escape(w) for w in _WORD_TO_NUM), key=len, reverse=True))
# Decades: "Mitte vierzig", "in den Fünfzigern", "early forties", "mid-40s"
_DECADES_EN = {20: "twenties", 30: "thirties", 40: "forties", 50: "fifties", 60: "sixties",
               70: "seventies", 80: "eighties", 90: "nineties"}
_DECADE_EN_LOOKUP = {v: k for k, v in _DECADES_EN.items()}

#: Age groups: a surrogate age stays in the group of the original age.
AGE_GROUPS = ((0, 1), (2, 12), (13, 17), (18, 29), (30, 64), (65, 89), (90, 99))


def _age_group(age: int) -> Tuple[int, int]:
    for low, high in AGE_GROUPS:
        if low <= age <= high:
            return low, high
    return AGE_GROUPS[-1]


#: Organisation words kept in the surrogate so a clinic stays a clinic, etc.
ORG_SUFFIXES = ("GmbH & Co. KG", "GmbH", "gGmbH", "AG", "KG", "e.V.", "eG", "Inc.", "Inc", "Ltd.",
                "Ltd", "LLC", "Corp.", "plc", "SA", "S.A.", "SARL", "S.L.", "S.p.A.", "SpA")
ORG_PREFIX_WORDS = ("Universitätsklinikum", "Uniklinikum", "Uniklinik", "Klinikum", "Krankenhaus",
                    "Klinik", "Praxis", "Arztpraxis", "Pflegeheim", "Seniorenheim", "Universität",
                    "Hochschule", "Fachhochschule", "Gymnasium", "Gesamtschule", "Realschule",
                    "Grundschule", "Berufsschule", "Schule", "Kindergarten", "Kita", "Sparkasse",
                    "Volksbank", "Stadtwerke", "Jobcenter", "Landratsamt", "Rathaus", "Amtsgericht",
                    "Clinique", "Clínica", "Hôpital", "Hospital", "Universidad", "Université",
                    "Università", "Ospedale", "University of")
ORG_SUFFIX_WORDS = ("Hospital", "Medical Center", "Clinic", "University", "College", "School",
                    "High School", "Bank", "Insurance")

#: Relatives are replaced within the same gender and number, so articles and
#: verbs still agree ("meine Frau" -> "meine Schwester", "zwei Kinder" -> "zwei Söhne").
RELATION_GROUPS: Dict[str, Dict[str, List[str]]] = {
    "DE": {"f": "Frau Mutter Schwester Tochter Tante Oma Großmutter Cousine Nichte Partnerin Freundin".split(),
           "m": "Mann Vater Bruder Sohn Onkel Opa Großvater Cousin Neffe Partner Freund".split(),
           "pl": "Kinder Eltern Geschwister Söhne Töchter Enkel Enkelkinder Brüder Schwestern".split()},
    "EN": {"f": "wife mother sister daughter aunt grandmother niece girlfriend partner".split(),
           "m": "husband father brother son uncle grandfather nephew boyfriend partner".split(),
           "pl": "children kids parents siblings sons daughters brothers sisters grandchildren".split()},
    "FR": {"f": ["femme", "mère", "sœur", "fille", "tante", "grand-mère", "nièce", "cousine"],
           "m": ["mari", "père", "frère", "fils", "oncle", "grand-père", "neveu", "cousin"],
           "pl": ["enfants", "parents", "frères", "sœurs", "petits-enfants"]},
    "ES": {"f": "esposa madre hermana hija tía abuela sobrina prima".split(),
           "m": "esposo padre hermano hijo tío abuelo sobrino primo".split(),
           "pl": "hijos padres hermanos hermanas abuelos nietos".split()},
}


def _pool(lang: str, kind: str) -> List[str]:
    """Pool for ``lang`` with English fallback for unsupported languages."""
    return (POOLS.get(lang) or POOLS["EN"])[kind]


# --- Back ends ----------------------------------------------------------------
def _faker_class() -> Optional[type]:
    """Returns the ``Faker`` class or None (isolated so tests can override it)."""
    override = globals().get("_FAKER_OVERRIDE")
    if override is not None:
        return override
    try:
        from faker import Faker  # type: ignore
        return Faker
    except Exception:                                   # ImportError or broken install
        return None


def faker_available() -> bool:
    """True if the Faker package can be imported."""
    return _faker_class() is not None


class PoolBackend:
    """Static-list back end (always available)."""

    name = "pool"

    def __init__(self, lang: str, rng: random.Random):
        self.lang = lang
        self.rng = rng

    def _pick(self, kind: str) -> str:
        return self.rng.choice(_pool(self.lang, kind))

    def first_name(self) -> str:
        return self._pick("first")

    def last_name(self) -> str:
        return self._pick("last")

    def company(self) -> str:
        return self._pick("company")

    def city(self) -> str:
        return self._pick("city")

    def country(self) -> str:
        return self._pick("country")

    def street(self) -> str:
        return self._pick("street")

    def job(self) -> str:
        return self._pick("job")

    def word(self) -> str:
        return self._pick("word")

    def postcode(self) -> str:
        pattern = {"PL": "##-###", "PT": "####-###", "HI": "######"}.get(self.lang, "#####")
        return "".join(str(self.rng.randrange(10)) if c == "#" else c for c in pattern)

    def phone(self) -> str:
        digits = "".join(str(self.rng.randrange(10)) for _ in range(9))
        return "%s %s %s %s" % (PHONE_PREFIX.get(self.lang, "+1"), digits[:3], digits[3:6], digits[6:])

    def safe_domain(self) -> str:
        return self.rng.choice(["example.com", "example.org", "example.net"])


class FakerBackend(PoolBackend):
    """Locale-aware back end; any Faker failure falls back to the pool value."""

    name = "faker"

    def __init__(self, lang: str, rng: random.Random, seeded: bool):
        super().__init__(lang, rng)
        factory = _faker_class()
        if factory is None:
            raise RuntimeError("faker is not installed")
        self._fake = factory(LANG_LOCALES.get(lang, "en_US"))
        if seeded:
            self._fake.seed_instance(rng.randrange(2 ** 32))

    def _call(self, method: str, fallback: Callable[[], str]) -> str:
        try:
            value = str(getattr(self._fake, method)()).strip()
            return value if value else fallback()
        except Exception:                               # provider missing for locale, etc.
            return fallback()

    def first_name(self) -> str:
        return self._call("first_name", super().first_name)

    def last_name(self) -> str:
        return self._call("last_name", super().last_name)

    def company(self) -> str:
        return self._call("company", super().company)

    def city(self) -> str:
        return self._call("city", super().city)

    def country(self) -> str:
        return self._call("country", super().country)

    def street(self) -> str:
        return self._call("street_name", super().street)

    def job(self) -> str:
        return self._call("job", super().job)

    def word(self) -> str:
        return self._call("word", super().word)

    def postcode(self) -> str:
        return self._call("postcode", super().postcode)

    def phone(self) -> str:
        return self._call("phone_number", super().phone)

    def safe_domain(self) -> str:
        return self._call("safe_domain_name", super().safe_domain)


# --- Engine -------------------------------------------------------------------
@dataclass
class SurrogateResult:
    """Outcome of :meth:`SurrogateEngine.substitute`.

    Attributes:
        text: Text with placeholders replaced.
        registry: ``{tag: [fake values in order]}``. Contains no originals.
        warnings: Machine-readable notes, e.g. ``entity_count_mismatch:PERSON``.
        backend: ``"faker"`` or ``"pool"``.
        replaced: Number of placeholders replaced.
    """

    text: str
    registry: Dict[str, List[str]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    backend: str = "pool"
    replaced: int = 0

    def as_tuple(self) -> Tuple[str, Dict[str, List[str]]]:
        """Legacy ``(text, registry)`` pair."""
        return self.text, self.registry


def _norm(value: str) -> str:
    """Case-insensitive, whitespace/punctuation-tolerant comparison key."""
    value = unicodedata.normalize("NFKC", " ".join(value.split())).casefold()
    return value.strip(" .,;:!?\"'()[]")


def shape_match(original: str, rng: random.Random) -> str:
    """Random string with the same letter/digit/punctuation shape as ``original``."""
    out = []
    for ch in original:
        if ch.isdigit():
            out.append(str(rng.randrange(10)))
        elif ch.isalpha() and ch.isupper():
            out.append(chr(rng.randrange(65, 91)))
        elif ch.isalpha() and ch.islower() and ch.isascii():
            out.append(chr(rng.randrange(97, 123)))
        else:
            out.append(ch)
    if original[:1].isdigit() and original[:1] != "0" and out and out[0] == "0":
        out[0] = str(rng.randrange(1, 10))
    return "".join(out)


class SurrogateEngine:
    """Stateful substitution engine (share one instance for consistency across files).

    Args:
        lang: Language key or locale (``"DE"``, ``"de_DE"``...); ``auto`` -> EN.
        seed: Seed for reproducible output; ``None`` for non-deterministic.
        backend: ``"auto"`` (Faker if installed, else pool), ``"faker"`` or ``"pool"``.
    """

    def __init__(self, lang: Optional[str] = "EN", seed: Optional[int] = None,
                 backend: str = "auto"):
        if backend not in ("auto", "faker", "pool"):
            raise ValueError("backend must be 'auto', 'faker' or 'pool'")
        self.lang = normalize_lang(lang)
        self.rng = random.Random(seed)
        self.warnings: List[str] = []
        self._lock = threading.Lock()
        self._salt = (seed.to_bytes(8, "big", signed=True) if isinstance(seed, int)
                      else os.urandom(16))
        self._cache: Dict[Tuple[str, str], str] = {}          # (tag, hash(original)) -> fake
        self._used: Dict[str, set] = {}                        # kind -> fakes already issued
        self._first: Dict[str, str] = {}                       # hash(first name) -> fake
        self._last: Dict[str, str] = {}                        # hash(last name) -> fake
        self.backend = self._make_backend(backend, seed is not None)
        self._unchanged_dates = 0
        self._pick_shift()

    def _make_backend(self, requested: str, seeded: bool) -> PoolBackend:
        if requested != "pool":
            try:
                return FakerBackend(self.lang, self.rng, seeded)
            except Exception as exc:
                if requested == "faker":
                    self.warnings.append("faker_unavailable")
                logger.info("Faker back end unavailable (%s); using static pools", type(exc).__name__)
        return PoolBackend(self.lang, self.rng)

    # -- helpers ---------------------------------------------------------------
    def _key(self, text: str) -> str:
        return hashlib.blake2b(_norm(text).encode("utf-8"), key=self._salt[:16],
                               digest_size=12).hexdigest()

    def _unique(self, kind: str, make: Callable[[], str], original: str) -> str:
        """Generates a value that differs from the original and from earlier fakes."""
        used = self._used.setdefault(kind, set())
        orig = _norm(original)
        value = make()
        for _ in range(12):
            if _norm(value) != orig and value not in used:
                break
            value = make()
        if _norm(value) == orig:                       # pool exhausted: force a difference
            value = value + "-" + str(self.rng.randrange(10, 99))
        used.add(value)
        return value

    @staticmethod
    def _match_case(original: str, value: str) -> str:
        return value.upper() if len(original) > 1 and original.isupper() else value

    def _person(self, original: str) -> str:
        """Fake for a person mention, consistent for first/last-name parts."""
        tokens = original.split()
        if not tokens:
            return self._unique("first", self.backend.first_name, original)

        def first(tok: str) -> str:
            k = self._key(tok)
            if k not in self._first:
                self._first[k] = self._last.get(k) or self._unique("first", self.backend.first_name, tok)
            return self._first[k]

        def last(tok: str) -> str:
            k = self._key(tok)
            if k not in self._last:
                self._last[k] = self._first.get(k) or self._unique("last", self.backend.last_name, tok)
            return self._last[k]

        if len(tokens) == 1:
            return self._match_case(original, first(tokens[0]))
        parts = [first(t) for t in tokens[:-1]] + [last(tokens[-1])]
        return self._match_case(original, " ".join(parts))

    # -- dates -------------------------------------------------------------------
    def _pick_shift(self) -> None:
        """One shift per engine: 400-1100 days either way, chosen so that the
        year, the month and the weekday of every shifted date all change."""
        while True:
            days = self.rng.randrange(400, 1100) * self.rng.choice((-1, 1))
            months = int(round(days / 30.4375))
            if days % 7 and months % 12:
                break
        self._shift_days, self._shift_months = days, months
        self._shift_years = int(round(days / 365.25)) or (1 if days > 0 else -1)
        self._shift_hours = self.rng.choice((-3, -2, -1, 1, 2, 3))

    def _shift(self, d: date) -> date:
        return d + timedelta(days=self._shift_days)

    def _month_name(self, template: str, index: int, abbreviated: bool, lang: str) -> str:
        name = MONTHS[lang][index]
        if abbreviated:
            name = name[:3]
        return _cased(template, name)

    def _shift_month(self, month_word: str, year: Optional[int] = None) -> Tuple[str, Optional[int]]:
        lang, idx, abbr = _MONTH_LOOKUP[month_word.rstrip(".").casefold()]
        total = idx + self._shift_months + (year or 0) * 12
        new_year, new_idx = divmod(total, 12) if year is not None else (None, total % 12)
        return self._month_name(month_word, new_idx, abbr, lang), new_year

    def _date(self, original: str) -> str:
        """Shifts every date-like part of a DATETIME entity, keeping its form."""
        if not original.strip():                       # no original known: plain fake date
            base = date(1950, 1, 1) + timedelta(days=self.rng.randrange(0, 365 * 75))
            return base.strftime(DATE_PATTERNS.get(self.lang, DEFAULT_DATE_PATTERN))
        done: List[str] = []

        def keep(value: str) -> str:                   # protects replaced parts from later rules
            done.append(value)
            return "\x00%d\x00" % (len(done) - 1)

        def yy(text: str) -> int:
            n = int(text)
            return n if len(text) == 4 else (2000 + n if n <= 30 else 1900 + n)

        def put_year(new: int, like: str) -> str:
            return str(new) if len(like) == 4 else "%02d" % (new % 100)

        def pad(n: int, like: str) -> str:
            return "%02d" % n if len(like) == 2 else str(n)

        s = original
        # 1) ISO 2020-03-12
        def iso(m):
            try:
                d = self._shift(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
            except ValueError:
                return m.group(0)
            return keep("%04d-%02d-%02d" % (d.year, d.month, d.day))
        s = re.sub(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", iso, s)

        # 2) numeric d.m.y / d/m/y / d-m-y (m/d/y in English when unambiguous or default)
        def numeric(m):
            a, sep, b, sep2, y = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
            if sep != sep2:
                return m.group(0)
            first, second = int(a), int(b)
            month_first = sep == "/" and self.lang == "EN" and second <= 31 and first <= 12
            if first > 12:
                month_first = False
            elif second > 12:
                month_first = True
            day, month = (second, first) if month_first else (first, second)
            try:
                d = self._shift(date(yy(y), month, day))
            except ValueError:
                return m.group(0)
            p1, p2 = (d.month, d.day) if month_first else (d.day, d.month)
            return keep(pad(p1, a) + sep + pad(p2, b) + sep + put_year(d.year, y))
        s = re.sub(r"\b(\d{1,2})([./-])(\d{1,2})([./-])(\d{4}|\d{2})\b", numeric, s)

        # 3) day and month without year: "3.5." / "03.05."
        def day_month(m):
            try:
                d = self._shift(date(2000, int(m.group(2)), int(m.group(1))))
            except ValueError:
                return m.group(0)
            return keep(pad(d.day, m.group(1)) + "." + pad(d.month, m.group(2)) + ".")
        s = re.sub(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(?!\d)", day_month, s)

        # 4) written dates: "12. März 1980", "12 de marzo", "March 12th, 2020", "12th of March"
        month = r"(?P<mon>%s)\.?" % _MONTH_RE

        def written(m):
            g = m.groupdict()
            mon = g["mon"]
            lang, idx, abbr = _MONTH_LOOKUP[mon.casefold()]
            year_txt = g.get("year")
            try:
                d = self._shift(date(int(year_txt) if year_txt else 2000, idx + 1, int(g["day"])))
            except ValueError:
                return m.group(0)
            new_mon = self._month_name(mon, d.month - 1, abbr, lang)
            new_day = _ordinal_en(d.day) if g.get("suf") else (
                "%02d" % d.day if g["day"].startswith("0") else str(d.day))
            pieces = {"mon": new_mon, "day": new_day, "suf": "", "year": str(d.year) if year_txt else None}
            out, base = m.group(0), m.start()
            for key in sorted((k for k, v in pieces.items() if v is not None and m.group(k) is not None),
                              key=lambda k: m.start(k), reverse=True):
                out = out[:m.start(key) - base] + pieces[key] + out[m.end(key) - base:]
            return keep(out)
        day_first = (r"\b(?P<day>\d{1,2})(?P<suf>st|nd|rd|th)?\.?\s+(?:of\s+|de\s+)?" + month +
                     r"(?:,?\s+(?:de\s+)?(?P<year>%s))?\b" % _YEAR)
        month_first = (r"\b" + month + r"\s+(?P<day>\d{1,2})(?P<suf>st|nd|rd|th)?\b" +
                       r"(?:,?\s+(?P<year>%s))?" % _YEAR)
        s = re.sub(day_first, written, s, flags=re.IGNORECASE)
        s = re.sub(month_first, written, s, flags=re.IGNORECASE)

        # 5) month (+ year): "März 1980", "im März", "March"
        def month_year(m):
            word, year = m.group("mon"), m.group("year")
            new_word, new_year = self._shift_month(word, int(year) if year else None)
            tail = m.group(0)[len(word):]
            if year:
                tail = tail[: tail.rfind(year)] + str(new_year)
            return keep(new_word + tail)
        s = re.sub(r"\b" + month + r"(?:\s+(?:de\s+)?(?P<year>%s))?\b" % _YEAR, month_year, s,
                   flags=re.IGNORECASE)

        # 6) years on their own: "1999", "seit 2010", "'99" is left alone
        s = re.sub(r"\b%s\b" % _YEAR, lambda m: keep(str(int(m.group(0)) + self._shift_years)), s)

        # 7) weekdays move by the same shift as dates
        def weekday(m):
            lang, idx = _WEEKDAY_LOOKUP[m.group(0).casefold()]
            name = POOLS[lang]["weekday"][(idx + self._shift_days) % 7]
            return keep(_cased(m.group(0), name))
        s = re.sub(r"\b(?:%s)\b" % _WEEKDAY_RE, weekday, s, flags=re.IGNORECASE)

        # 8) clock times: "3 pm", "10:30 a.m." first, then "14:30", "14 Uhr"
        def clock12(m):
            h = int(m.group(1))
            h24 = (h % 12 + (12 if m.group(3).lower().startswith("p") else 0) + self._shift_hours) % 24
            h12 = h24 % 12 or 12
            ampm = ("pm" if h24 >= 12 else "am")
            if "." in m.group(3):
                ampm = ampm[0] + "." + ampm[1] + "."
            return keep(str(h12) + (m.group(2) or "") + m.group(0)[len(m.group(1)) + len(m.group(2) or ""):
                                                                 -len(m.group(3))] + _cased(m.group(3), ampm))
        s = re.sub(r"\b(1[0-2]|0?[1-9])(:[0-5]\d)?\s*(a\.m\.|p\.m\.|am|pm)(?!\w)", clock12, s,
                   flags=re.IGNORECASE)

        def clock(m):
            h = (int(m.group(1)) + self._shift_hours) % 24
            return keep(pad(h, m.group(1)) + m.group(0)[len(m.group(1)):])
        s = re.sub(r"\b([01]?\d|2[0-3])(?=:[0-5]\d\b|\s*Uhr\b|\s*h\b)", clock, s)

        if not done:                                  # nothing date-like: keep the wording
            self._unchanged_dates += 1
            return original
        return re.sub("\x00(\\d+)\x00", lambda m: done[int(m.group(1))], s)

    # -- ages --------------------------------------------------------------------
    def _new_age(self, age: int) -> int:
        """A different age in the same age group (child stays child, senior stays senior)."""
        low, high = _age_group(age)
        spread = 2 if high <= 17 else 5
        options = [a for a in range(max(low, age - spread), min(high, age + spread) + 1) if a != age]
        if not options:
            options = [a for a in range(low, high + 1) if a != age] or [age + 1]
        return self.rng.choice(options)

    def _age(self, original: str) -> str:
        """Ages keep their group and their form: digits, words or decades."""
        if not original.strip():
            return str(self.rng.randrange(18, 91))
        # decades: "Mitte vierzig", "in den Fünfzigern", "early forties", "mid-40s"
        m = re.search(r"\b(?P<word>zwanzig|dreißig|vierzig|fünfzig|sechzig|siebzig|achtzig|neunzig)"
                      r"(?P<end>er|ern|ers)?\b", original, re.IGNORECASE)
        if m and (m.group("end") or re.search(r"\b(anfang|mitte|ende|über|unter)\b", original, re.I)):
            decade = _WORD_TO_NUM[m.group("word").lower()][1]
            new = self._new_decade(decade)
            word = _cased(m.group("word"), NUM_WORDS["DE"][new])
            return original[:m.start()] + word + (m.group("end") or "") + original[m.end():]
        m = re.search(r"\b(%s)\b" % "|".join(_DECADE_EN_LOOKUP), original, re.IGNORECASE)
        if m:
            new = self._new_decade(_DECADE_EN_LOOKUP[m.group(1).lower()])
            return original[:m.start()] + _cased(m.group(1), _DECADES_EN[new]) + original[m.end():]
        m = re.search(r"\b([2-9]0)(['’]?s)\b", original)
        if m:
            new = self._new_decade(int(m.group(1)))
            return original[:m.start()] + str(new) + m.group(2) + original[m.end():]
        m = re.search(r"\b(?:anfang|mitte|ende|early|mid|late)[\s-]+([2-9]0)\b", original, re.IGNORECASE)
        if m:
            new = self._new_decade(int(m.group(1)))
            return original[:m.start(1)] + str(new) + original[m.end(1):]
        # plain numbers
        m = re.search(r"\d{1,3}", original)
        if m:
            return original[:m.start()] + str(self._new_age(int(m.group(0)))) + original[m.end():]
        m = re.search(r"\b(%s)\b" % _NUM_WORD_RE, original, re.IGNORECASE)
        if m:
            lang, n = _WORD_TO_NUM[m.group(1).lower()]
            new = self._new_age(n)
            word = NUM_WORDS[lang][new]
            if lang == "EN" and " " in m.group(1):
                word = word.replace("-", " ")
            return original[:m.start()] + _cased(m.group(1), word) + original[m.end():]
        return str(self.rng.randrange(18, 91))

    def _new_decade(self, decade: int) -> int:
        low, high = _age_group(decade + 5)
        options = [d for d in range(20, 100, 10) if d != decade and low <= d + 5 <= high]
        # neighbouring decade in the same group; 90+ is one group, so it stays
        options = [d for d in options if abs(d - decade) == 10] or options or [min(decade, 90)]
        return self.rng.choice(options)

    # -- relatives ---------------------------------------------------------------
    def _relation(self, original: str) -> str:
        """Replaces the relation word within its gender/number group, keeping the rest."""
        groups = RELATION_GROUPS.get(self.lang) or RELATION_GROUPS["EN"]
        for m in re.finditer(r"[\w-]+", original):
            token = m.group(0).casefold()
            for group, words in groups.items():
                lowered = [w.casefold() for w in words]
                # exact word, or a German compound ending in it ("Ehefrau", "Schwiegermutter")
                hit = token in lowered or (self.lang == "DE" and any(
                    token.endswith(w) and len(token) > len(w) + 2 for w in lowered))
                if hit:
                    choices = [w for w in words if w.casefold() != token]
                    new = self._unique("relation_" + group, lambda: self.rng.choice(choices), m.group(0))
                    return original[:m.start()] + _cased(m.group(0), new) + original[m.end():]
        words = _pool(self.lang, "relation")
        return self._unique("relation", lambda: self.rng.choice(words), original)

    # -- organisations -----------------------------------------------------------
    def _org(self, original: str) -> str:
        """Keeps what kind of organisation it is: a clinic stays a clinic, a GmbH a GmbH."""
        b = self.backend
        for suffix in ORG_SUFFIXES:
            if re.search(r"(?<!\w)%s(?!\w)" % re.escape(suffix), original):
                return self._unique("org", lambda: "%s %s" % (b.last_name(), suffix), original)
        for word in sorted(ORG_SUFFIX_WORDS, key=len, reverse=True):
            m = re.search(r"(?<!\w)%s$" % re.escape(word), original.strip(), re.IGNORECASE)
            if m:
                return self._unique("org", lambda: "%s %s" % (b.city(), m.group(0)), original)
        for word in sorted(ORG_PREFIX_WORDS, key=len, reverse=True):
            m = re.search(r"(?<!\w)%s(?!\w)" % re.escape(word), original, re.IGNORECASE)
            if m:
                kind = m.group(0)
                return self._unique("org", lambda: "%s %s" % (kind, b.city()), original)
        return self._unique("org", b.company, original)

    def _generate(self, tag: str, original: str) -> str:
        """Creates a fresh fake for one entity (no caching)."""
        b, rng = self.backend, self.rng
        if tag == "PERSON":
            return self._person(original)
        if tag == "EMAIL":
            local = ("%s.%s" % (b.first_name(), b.last_name())).lower()
            local = unicodedata.normalize("NFKD", local).encode("ascii", "ignore").decode()
            return "%s@%s" % (re.sub(r"[^a-z0-9._-]", "", local) or "user", b.safe_domain())
        if tag == "NAME_RELATIVE":
            return self._relation(original) if original.strip() else \
                self._unique("relation", lambda: rng.choice(_pool(self.lang, "relation")), original)
        if tag == "ORGANISATION":
            return self._org(original)
        if tag in ("CITY", "LOCATION"):
            return self._unique("city", b.city, original)
        if tag == "COUNTRY":
            return self._unique("country", b.country, original)
        if tag == "STREET":
            return self._unique("street", b.street, original)
        if tag == "ZIP":
            return self._unique("zip", b.postcode, original)
        if tag == "HOUSENUMBER":
            return str(rng.randrange(1, 200))
        if tag == "DATETIME":
            return self._date(original)
        if tag == "AGE":
            return self._age(original)
        if tag == "PHONE":
            return b.phone()
        if tag == "URL":
            return "https://www.%s" % b.safe_domain()
        if tag == "PROFESSION":
            return self._unique("job", b.job, original)
        if tag == "PRODUCT":
            words = _pool(self.lang, "product")
            return self._unique("product", lambda: rng.choice(words), original)
        if tag in ("CODE", "QUANTITY"):
            return shape_match(original, rng) if original else str(rng.randrange(1, 1000))
        return self._unique("word", b.word, original)  # MISC

    def _value(self, tag: str, original: Optional[str]) -> str:
        """Returns the fake for an entity, reusing earlier choices when known."""
        if original is None or not original.strip():
            return self._generate(tag, original or "")
        key = (tag, self._key(original))
        if key not in self._cache:
            self._cache[key] = self._generate(tag, original)
        return self._cache[key]

    # -- public API ------------------------------------------------------------
    def substitute(self, text: str, entity_map: Optional[Mapping[str, Sequence[str]]] = None
                   ) -> SurrogateResult:
        """Replaces every supported ``[TAG]`` in ``text``.

        Args:
            text: Anonymized text (may contain ``SPEAKER_nn:`` prefixes).
            entity_map: ``{tag: [original strings in document order]}`` as returned
                by the anonymizer; keys may be ``"[PERSON]"``, ``"PERSON"`` or model
                names. Omit for fakes without cross-mention consistency.

        Returns:
            :class:`SurrogateResult`.

        Raises:
            ValueError: Text is excessively large.
        """
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError("text too large")
        with self._lock:
            self._unchanged_dates = 0                  # counted per call
            warnings = list(self.warnings)
            originals = self._originals_by_tag(entity_map, warnings)
            counts: Dict[str, int] = {}
            for match in PLACEHOLDER_RE.finditer(text):
                tag = canonical_tag(match.group(1))
                counts[tag] = counts.get(tag, 0) + 1
            reliable: Dict[str, List[str]] = {}
            for tag, count in counts.items():
                known = originals.get(tag)
                if known is not None and len(known) == count:
                    reliable[tag] = known
                elif known is not None:
                    warnings.append("entity_count_mismatch:%s" % tag)
            overrides = self._joined_dates(text, reliable.get("DATETIME"))
            seen: Dict[str, int] = {}
            registry: Dict[str, List[str]] = {}
            replaced = 0

            def repl(match: "re.Match[str]") -> str:
                nonlocal replaced
                raw = match.group(1)
                tag = canonical_tag(raw)
                if tag not in SUPPORTED_TAGS:
                    return match.group(0)
                n = seen.get(tag, 0)
                seen[tag] = n + 1
                known = reliable.get(tag)
                original = known[n] if known is not None else None
                if tag == "DATETIME" and n in overrides:
                    value = overrides[n]
                else:
                    value = self._value(tag, original) if original is not None else self._generate(tag, "")
                registry.setdefault(raw, []).append(value)
                replaced += 1
                return value

            result = PLACEHOLDER_RE.sub(repl, text)
        if self._unchanged_dates:
            warnings.append("datetime_kept_unchanged:%d" % self._unchanged_dates)
        return SurrogateResult(result, registry, sorted(set(warnings)), self.backend.name, replaced)

    def _joined_dates(self, text: str, originals: Optional[List[str]]) -> Dict[int, str]:
        """Day and month detected as two DATETIME entities ("22" + "Dezember") are
        shifted as one date; returns {DATETIME index: value}."""
        if not originals:
            return {}
        spots = [m for m in PLACEHOLDER_RE.finditer(text) if canonical_tag(m.group(1)) == "DATETIME"]
        out: Dict[int, str] = {}
        for i in range(min(len(spots), len(originals)) - 1):
            gap = text[spots[i].end():spots[i + 1].start()]
            day, rest = originals[i].strip(), originals[i + 1].strip()
            if (i in out or not re.fullmatch(r"\.?\s*", gap) or not re.fullmatch(r"\d{1,2}\.?", day)
                    or not re.match(r"(?:%s)\.?(?:\s|$)" % _MONTH_RE, rest, re.IGNORECASE)):
                continue
            joined = self._date("%s. %s" % (day.rstrip("."), rest))
            m = re.match(r"(\d{1,2})\.\s+(.*)$", joined)
            if m and joined != "%s. %s" % (day.rstrip("."), rest):
                out[i] = m.group(1) + ("." if day.endswith(".") else "")
                out[i + 1] = m.group(2)
        return out

    @staticmethod
    def _originals_by_tag(entity_map: Optional[Mapping[str, Sequence[str]]],
                          warnings: List[str]) -> Dict[str, List[str]]:
        """Normalises entity-map keys; ambiguous duplicates disable consistency."""
        out: Dict[str, List[str]] = {}
        if not entity_map:
            return out
        clashes = set()
        for key, values in entity_map.items():
            tag = canonical_tag(str(key))
            if not isinstance(values, (list, tuple)):
                continue
            if tag in out:
                clashes.add(tag)
            out[tag] = [str(v) for v in values]
        for tag in clashes:
            out.pop(tag, None)
            warnings.append("entity_map_ambiguous:%s" % tag)
        return out


# --- Convenience wrappers -----------------------------------------------------
def restore_originals(placeholder_text: str, entity_map: Optional[Mapping[str, Sequence[str]]]) -> Optional[str]:
    """Puts the original values back into ``[TAG]`` placeholders (document order per tag).

    Returns None when the map does not match the placeholders (e.g. text was edited).
    """
    originals = SurrogateEngine._originals_by_tag(entity_map, [])
    counts: Dict[str, int] = {}
    for m in PLACEHOLDER_RE.finditer(placeholder_text):
        tag = canonical_tag(m.group(1))
        counts[tag] = counts.get(tag, 0) + 1
    if any(len(originals.get(tag, ())) != n for tag, n in counts.items() if tag in SUPPORTED_TAGS):
        return None
    seen: Dict[str, int] = {}

    def repl(m: "re.Match[str]") -> str:
        tag = canonical_tag(m.group(1))
        if tag not in SUPPORTED_TAGS:
            return m.group(0)
        i = seen.get(tag, 0)
        seen[tag] = i + 1
        return originals[tag][i]
    return PLACEHOLDER_RE.sub(repl, placeholder_text)


def leaked_originals(output: str, surrogate_text: str,
                     entity_map: Optional[Mapping[str, Sequence[str]]]) -> List[str]:
    """Original values that were replaced in ``surrogate_text`` but reappear in ``output``.

    Values that the surrogate text itself still contains (kept on purpose, e.g.
    "gestern") and very short values are ignored. Returns tags only, never values.
    """
    leaks = []
    for tag, values in SurrogateEngine._originals_by_tag(entity_map, []).items():
        for value in values:
            v = " ".join(value.split())
            if len(v) < 3 and not (v.isdigit() and len(v) >= 3):
                continue
            pattern = r"(?<!\w)%s(?!\w)" % re.escape(v)
            if re.search(pattern, surrogate_text, re.IGNORECASE):
                continue
            if re.search(pattern, output, re.IGNORECASE):
                leaks.append(tag)
    return sorted(set(leaks))


def apply_surrogates(text: str, entity_map: Optional[Mapping[str, Sequence[str]]] = None,
                     lang: Optional[str] = "EN", seed: Optional[int] = None,
                     backend: str = "auto",
                     engine: Optional[SurrogateEngine] = None) -> SurrogateResult:
    """One-call substitution. Pass ``engine`` to keep consistency across calls."""
    return (engine or SurrogateEngine(lang, seed, backend)).substitute(text, entity_map)


def lang_from_locales(locales: Optional[str]) -> str:
    """Derives a language key from a Faker locale list like ``"de_DE,en_US"``."""
    return normalize_lang(locales)

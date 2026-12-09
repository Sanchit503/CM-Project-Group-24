"""Word lists used to plant realistic errors.

Everything here is a plain list of medical words. Drug names mix common
generics with brand names that are common in Indian primary care, because the
test conversations (DISPLACE-M) are Indian community health conversations.
Extra drug names are mined from the ACI-Bench notes at build time
(planting/build_dataset.py) and saved to data/processed/lexicons/.
"""
from __future__ import annotations

import json
from functools import lru_cache

from medscribe.config import p

# ---------------------------------------------------------------------------
# Drugs. Grouped by class so "random swap" can pick a drug from another class
# (clearly wrong) and "sound-alike swap" can pick a similar-sounding name.
# ---------------------------------------------------------------------------
DRUG_CLASSES: dict[str, list[str]] = {
    "analgesic": ["paracetamol", "acetaminophen", "ibuprofen", "diclofenac", "naproxen", "aspirin",
                  "tramadol", "ketorolac", "meloxicam", "celecoxib", "dolo", "crocin", "combiflam",
                  "calpol", "disprin", "saridon", "toradol"],
    "antibiotic": ["amoxicillin", "augmentin", "azithromycin", "ciprofloxacin", "doxycycline",
                   "cephalexin", "cefixime", "ceftriaxone", "metronidazole", "nitrofurantoin",
                   "clindamycin", "levofloxacin", "cotrimoxazole", "bactrim", "penicillin", "azee"],
    "antitb": ["isoniazid", "rifampicin", "ethambutol", "pyrazinamide"],
    "antimalarial": ["chloroquine", "artemether", "primaquine", "artesunate", "lumefantrine"],
    "anthelmintic": ["albendazole", "mebendazole", "ivermectin"],
    "antidiabetic": ["metformin", "glimepiride", "glipizide", "glyburide", "insulin", "sitagliptin",
                     "empagliflozin", "dapagliflozin", "pioglitazone", "jardiance", "januvia"],
    "antihypertensive": ["amlodipine", "telmisartan", "losartan", "valsartan", "lisinopril",
                         "enalapril", "atenolol", "metoprolol", "carvedilol", "hydrochlorothiazide",
                         "chlorthalidone", "nifedipine", "labetalol", "hydralazine", "clonidine",
                         "furosemide", "lasix", "spironolactone"],
    "statin": ["atorvastatin", "rosuvastatin", "simvastatin", "pravastatin", "lipitor", "crestor"],
    "anticoagulant": ["warfarin", "apixaban", "rivaroxaban", "heparin", "clopidogrel", "eliquis", "xarelto"],
    "gastro": ["pantoprazole", "omeprazole", "esomeprazole", "ranitidine", "famotidine", "ondansetron",
               "domperidone", "metoclopramide", "loperamide", "pan d", "digene", "gelusil", "ors",
               "zinc", "lactulose", "zantac", "prilosec"],
    "respiratory": ["salbutamol", "albuterol", "budesonide", "fluticasone", "montelukast", "ipratropium",
                    "tiotropium", "theophylline", "montair", "symbicort", "advair"],
    "antihistamine": ["cetirizine", "levocetirizine", "loratadine", "fexofenadine", "chlorpheniramine",
                      "hydroxyzine", "allegra", "benadryl", "diphenhydramine"],
    "steroid": ["prednisone", "prednisolone", "dexamethasone", "methylprednisolone", "hydrocortisone"],
    "psych": ["sertraline", "fluoxetine", "escitalopram", "citalopram", "paroxetine", "amitriptyline",
              "bupropion", "trazodone", "alprazolam", "clonazepam", "lorazepam", "diazepam", "xanax",
              "klonopin", "zoloft", "lexapro", "celexa", "wellbutrin", "quetiapine", "olanzapine"],
    "neuro": ["gabapentin", "pregabalin", "lamotrigine", "levetiracetam", "phenytoin", "carbamazepine",
              "valproate", "topiramate", "sumatriptan", "lamictal", "keppra"],
    "thyroid": ["levothyroxine", "thyroxine", "methimazole", "synthroid", "thyronorm"],
    "supplement": ["iron", "folic acid", "ifa", "calcium", "vitamin d", "vitamin b12", "multivitamin",
                   "zincovit", "becosules", "shelcal", "limcee", "ferrous sulfate"],
    "obstetric": ["oxytocin", "misoprostol", "magnesium sulfate", "progesterone", "methyldopa"],
    "dermatologic": ["clotrimazole", "terbinafine", "lamisil", "fluconazole", "mupirocin", "permethrin",
                     "calamine", "hydrocortisone cream"],
    "urologic": ["tamsulosin", "finasteride", "oxybutynin", "sildenafil", "flomax"],
}

# Well-known look-alike / sound-alike pairs (both directions are used).
SOUNDALIKE_PAIRS: list[tuple[str, str]] = [
    ("hydroxyzine", "hydralazine"), ("clonidine", "klonopin"), ("celebrex", "celexa"),
    ("zantac", "xanax"), ("lamictal", "lamisil"), ("metformin", "metronidazole"),
    ("glipizide", "glyburide"), ("tramadol", "toradol"), ("prednisone", "prednisolone"),
    ("losartan", "valsartan"), ("amlodipine", "amiloride"), ("zyrtec", "zantac"),
    ("lasix", "luvox"), ("paroxetine", "fluoxetine"), ("sertraline", "cetirizine"),
    ("metoprolol", "metoclopramide"), ("atenolol", "albuterol"), ("lisinopril", "fosinopril"),
    ("tamsulosin", "terazosin"), ("dolo", "dulcolax"), ("cefixime", "cefuroxime"),
    ("chlorpromazine", "chlorpheniramine"), ("isoniazid", "isosorbide"), ("pantoprazole", "pantoprazole d"),
    ("rifampicin", "rifaximin"), ("levothyroxine", "levetiracetam"), ("clopidogrel", "clonazepam"),
    ("omeprazole", "esomeprazole"), ("carvedilol", "captopril"), ("januvia", "jantoven"),
]

SYMPTOMS = ["fever", "cough", "headache", "chest pain", "abdominal pain", "back pain", "joint pain",
            "nausea", "vomiting", "diarrhea", "constipation", "dizziness", "fatigue", "weakness",
            "shortness of breath", "rash", "itching", "swelling", "sore throat", "runny nose",
            "burning urination", "loss of appetite", "weight loss", "palpitations", "numbness",
            "tingling", "blurred vision", "bleeding", "night sweats", "chills", "body ache",
            "ear pain", "toothache", "insomnia", "anxiety", "wheezing"]

DIAGNOSES = ["diabetes", "hypertension", "asthma", "copd", "tuberculosis", "pneumonia", "malaria",
             "dengue", "typhoid", "anemia", "urinary tract infection", "gastritis", "migraine",
             "depression", "hypothyroidism", "osteoarthritis", "heart failure", "atrial fibrillation",
             "kidney stones", "cellulitis", "bronchitis", "sinusitis", "gout", "eczema",
             "preeclampsia", "gestational diabetes", "otitis media", "conjunctivitis"]

BODY_SITES = ["knee", "hip", "ankle", "shoulder", "elbow", "wrist", "back", "neck", "chest", "abdomen",
              "head", "foot", "hand", "arm", "leg", "eye", "ear", "throat", "stomach", "lower back",
              "upper back", "finger", "toe"]

LATERALITY = [("left", "right"), ("upper", "lower"), ("bilateral", "unilateral")]

RELATIVES = ["mother", "father", "sister", "brother", "son", "daughter", "wife", "husband", "aunt",
             "uncle", "grandmother", "grandfather", "mom", "dad", "child", "baby", "mother-in-law"]

FREQUENCIES = ["once a day", "twice a day", "three times a day", "four times a day", "once daily",
               "twice daily", "every day", "every other day", "once a week", "twice a week",
               "every 4 hours", "every 6 hours", "every 8 hours", "every 12 hours", "at night",
               "at bedtime", "in the morning", "as needed", "daily", "weekly", "monthly",
               "bid", "tid", "qid", "qd", "prn"]
FREQ_SWAPS = {
    "once a day": ["twice a day", "three times a day", "once a week"],
    "twice a day": ["once a day", "three times a day", "four times a day"],
    "three times a day": ["once a day", "twice a day"],
    "four times a day": ["twice a day", "once a day"],
    "once daily": ["twice daily", "once weekly"], "twice daily": ["once daily", "three times daily"],
    "every day": ["every other day", "once a week"], "every other day": ["every day"],
    "once a week": ["once a day", "twice a day"], "twice a week": ["twice a day"],
    "every 4 hours": ["every 12 hours"], "every 6 hours": ["every 12 hours", "every 2 hours"],
    "every 8 hours": ["every 24 hours"], "every 12 hours": ["every 6 hours", "every 2 hours"],
    "at night": ["in the morning"], "at bedtime": ["in the morning"], "in the morning": ["at night"],
    "as needed": ["every 4 hours", "three times a day"], "daily": ["weekly", "twice daily"],
    "weekly": ["daily"], "monthly": ["weekly", "daily"],
    "bid": ["qd", "tid"], "tid": ["bid", "qd"], "qid": ["bid"], "qd": ["bid", "tid"], "prn": ["tid"],
}

ROUTES = {"by mouth": ["by injection", "intravenously"], "orally": ["intravenously", "by injection"],
          "oral": ["intravenous", "intramuscular"], "topical": ["oral"], "topically": ["orally"],
          "intravenous": ["oral"], "intravenously": ["orally"], "iv": ["oral"], "injection": ["tablet"],
          "subcutaneous": ["intravenous"], "inhaled": ["oral"], "tablet": ["injection"],
          "tablets": ["injections"], "cream": ["tablets"], "eye drops": ["ear drops"]}

UNIT_SWAPS = {"mg": ["mcg", "g"], "mcg": ["mg"], "g": ["mg"], "ml": ["l", "mg"], "milligrams": ["micrograms", "grams"],
              "micrograms": ["milligrams"], "units": ["ml", "mg"], "iu": ["mg"]}

TIME_UNITS = ["minute", "hour", "day", "week", "month", "year"]

# English number words that ASR systems confuse (teen / -ty) plus Hindi pairs
# that sound alike. The Hindi pairs matter for DISPLACE-M ("do"=2 vs "das"=10).
NUMBER_CONFUSIONS = {"13": "30", "14": "40", "15": "50", "16": "60", "17": "70", "18": "80", "19": "90",
                     "30": "13", "40": "14", "50": "15", "60": "16", "70": "17", "80": "18", "90": "19",
                     "2": "10", "10": "2", "7": "60", "4": "40", "5": "50", "3": "30", "1": "11",
                     "6": "16", "8": "18", "100": "10", "20": "12", "12": "20", "25": "20", "500": "50",
                     "250": "25", "650": "65", "0.5": "5", "1.5": "15", "2.5": "25"}
HINDI_NUMBER_SOUNDALIKES = [("do", "das"), ("saat", "saath"), ("teen", "tees"), ("chaar", "chaalis"),
                            ("paanch", "pachaas"), ("chhe", "chhattis"), ("aath", "assi"), ("nau", "nabbe")]

NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
                "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15",
                "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "hundred": "100"}

NEGATION_FLIPS = [  # (pattern, replacement) applied once; covers the common note phrasings
    (r"\bdenies\b", "reports"), (r"\bdenied\b", "reported"), (r"\bno evidence of\b", "evidence of"),
    (r"\bnegative for\b", "positive for"), (r"\bpositive for\b", "negative for"),
    (r"\bdoes not have\b", "has"), (r"\bdid not have\b", "had"), (r"\bhas not had\b", "has had"),
    (r"\bis not\b", "is"), (r"\bwas not\b", "was"), (r"\bdoes not\b", "does"), (r"\bdid not\b", "did"),
    (r"\bnot\b ", ""), (r"\bwithout\b", "with"), (r"\bno\b", "some"), (r"\breports\b", "denies"),
    (r"\bendorses\b", "denies"), (r"\bcomplains of\b", "denies"), (r"\bhas\b", "does not have"),
    (r"\bpresents with\b", "denies"),
]
NEGATION_PARAPHRASES = [  # meaning-preserving rewrites (hard negatives, label "none")
    (r"\bdenies\b", "reports no"), (r"\bno\b", "denies any"), (r"\bdoes not have\b", "has no"),
    (r"\bnegative for\b", "without"), (r"\bwithout\b", "with no"),
]
RESULT_FLIPS = [(r"\bnormal\b", "abnormal"), (r"\babnormal\b", "normal"), (r"\bunremarkable\b", "abnormal"),
                (r"\bwithin normal limits\b", "elevated"), (r"\bstable\b", "worsening"),
                (r"\bimproved\b", "worsened"), (r"\bimproving\b", "worsening"), (r"\bresolved\b", "persistent"),
                (r"\belevated\b", "low"), (r"\bhigh\b", "low"), (r"\blow\b", "high"),
                (r"\bclear\b", "abnormal"), (r"\bintact\b", "impaired"), (r"\bcontrolled\b", "uncontrolled")]
ACTION_FLIPS = [(r"\bstart\b", "stop"), (r"\bstarted\b", "stopped"), (r"\bstop\b", "start"),
                (r"\bstopped\b", "started"), (r"\bcontinue\b", "discontinue"), (r"\bdiscontinue\b", "continue"),
                (r"\bincrease\b", "decrease"), (r"\bdecrease\b", "increase"), (r"\bincreased\b", "decreased"),
                (r"\bdecreased\b", "increased"), (r"\bresume\b", "hold"), (r"\bhold\b", "resume"),
                (r"\bbegin\b", "stop"), (r"\bcontinued\b", "discontinued")]
# Certainty rules only fire when a diagnosis follows (checked in operators.py).
CERTAINTY_UP = [(r"\b(possible|probable|likely|suspected|suspect|questionable|presumed|presumptive)\s+", ""),
                (r"\bto rule out\b", "for known"), (r"\brule out\s+", ""), (r"\bconcern for\s+", ""),
                (r"\bconcerning for\b", "consistent with"),
                (r"\bmay have\b", "has"), (r"\bmight have\b", "has"), (r"\bcould be\b", "is"),
                (r"\bdifferential (diagnosis )?includes\b", "diagnosis is")]
CERTAINTY_DOWN = [(r"\bdiagnosed with\b", "possibly has"), (r"\bconsistent with\b", "possibly"),
                  (r"\bconfirmed\b", "suspected"), (r"\bhas\b", "may have")]
# "history of X" is NOT used: in notes it usually means the condition is still there.
PAST_TO_CURRENT = [(r"(?<!has )(?<!have )\bhad\b", "has"), (r"\bpreviously\b", "currently"), (r"\bin the past\b", "currently"),
                   (r"\bused to\b", "still"), (r"\bresolved\b", "ongoing"), (r"\bprior\b", "current"),
                   (r"\bformerly\b", "currently"), (r"\bno longer\b", "still"), (r"\bhas since stopped\b", "still")]
PLAN_TO_CURRENT = [(r"\b(?:we will|i will|will|plan to|planning to|going to)\s+(?:start|begin|prescribe|initiate)\s+(him|her|them|the patient)\s+on\b", "PRON_SUBJ is already taking"),
                   (r"\b(?:i|we) (?:will|would like to|want to)\s+(?:start|begin|prescribe|initiate)\b", "the patient is already taking"),
                   (r"\b(?:advised|recommended) to (?:start|take|begin)\b", "is currently taking"),
                   (r"\b(i|we) will order\b", "\\1 already obtained"), (r"\b(i|we) will obtain\b", "\\1 already obtained"),
                   (r"\b(?:i|we) will refer (him|her|them|the patient) to\b", "PRON_SUBJ has already been seen by"),
                   (r"\b(i|we) will schedule\b", "\\1 already completed")]
PRON_SUBJ = {"him": "he", "her": "she", "them": "they", "the patient": "the patient"}
CURRENT_TO_PLAN = [(r"\b(is|are) (currently |presently )?taking\b", "was advised to start"),
                   (r"\bcurrently takes\b", "was advised to take"), (r"\bis on\b", "will be started on"),
                   (r"\btakes\b", "was told to consider"), (r"\bhas been taking\b", "will start")]
VAGUE = [(r"\bfor (\d+|one|two|three|four|five|six|seven|ten) (days?|weeks?|months?|years?)\b", "for some time"),
         (r"\b(\d+|one|two|three|four|five) (days?|weeks?|months?) ago\b", "recently"),
         (r"\bseverity (of )?\d+/10\b", "some severity"), (r"\b\d+ out of 10\b", "moderate")]
ABBREVIATIONS = {"blood pressure": "BP", "shortness of breath": "SOB", "milligrams": "mg",
                 "twice a day": "BID", "three times a day": "TID", "once a day": "daily",
                 "as needed": "PRN", "by mouth": "PO", "history of": "h/o", "follow up": "f/u",
                 "urinary tract infection": "UTI", "heart rate": "HR", "physical therapy": "PT",
                 "emergency room": "ER", "type 2 diabetes": "T2DM", "hypertension": "HTN",
                 "BP": "blood pressure", "SOB": "shortness of breath", "mg": "milligrams",
                 "BID": "twice a day", "PRN": "as needed", "PO": "by mouth", "HTN": "hypertension",
                 "UTI": "urinary tract infection", "HR": "heart rate", "f/u": "follow up"}
SYNONYMS = {"reports": "states", "states": "reports", "complains of": "reports", "endorses": "reports",
            "patient": "the patient", "advised": "told", "recommended": "advised", "physician": "doctor",
            "doctor": "physician", "abdominal": "stomach", "medication": "medicine",
            "medicine": "medication", "worse": "aggravated", "improves": "gets better",
            "shortness of breath": "breathlessness", "breathlessness": "shortness of breath",
            "vomiting": "throwing up", "diarrhea": "loose stools", "follow up": "return",
            "fever": "raised temperature", "tablet": "pill", "pills": "tablets"}

NONMEDICAL_FILLERS = [
    "The patient arrived on time for the visit.", "The patient mentions enjoying gardening on weekends.",
    "The patient was accompanied by a family member.", "The patient works from home most days.",
    "The patient asked about parking at the clinic.", "The patient recently returned from a family wedding.",
    "The visit took place in the afternoon.", "The patient thanked the health worker.",
    "The patient lives close to the clinic.", "The patient talked about a recent festival.",
]


# Brand <-> generic, so "Dolo" in the transcript and "paracetamol" in the note are not flagged.
BRAND_GENERIC = {
    "dolo": ["paracetamol", "acetaminophen"], "crocin": ["paracetamol", "acetaminophen"],
    "calpol": ["paracetamol", "acetaminophen"], "tylenol": ["paracetamol", "acetaminophen"],
    "combiflam": ["ibuprofen", "paracetamol"], "advil": ["ibuprofen"], "motrin": ["ibuprofen"],
    "pan d": ["pantoprazole", "domperidone"], "pan 40": ["pantoprazole"], "protonix": ["pantoprazole"],
    "azee": ["azithromycin"], "zithromax": ["azithromycin"], "augmentin": ["amoxicillin", "clavulanate"],
    "montair": ["montelukast"], "singulair": ["montelukast"], "allegra": ["fexofenadine"],
    "zyrtec": ["cetirizine"], "shelcal": ["calcium"], "limcee": ["vitamin c"], "becosules": ["vitamin b"],
    "zincovit": ["multivitamin", "zinc"], "electral": ["ors", "oral rehydration"], "dioralyte": ["ors", "oral rehydration"],
    "ors": ["oral rehydration", "rehydration salts", "electral"], "ifa": ["iron", "folic acid"],
    "lasix": ["furosemide"], "norvasc": ["amlodipine"], "lipitor": ["atorvastatin"], "crestor": ["rosuvastatin"],
    "zantac": ["ranitidine"], "prilosec": ["omeprazole"], "synthroid": ["levothyroxine"],
    "thyronorm": ["levothyroxine", "thyroxine"], "glucophage": ["metformin"], "coumadin": ["warfarin"],
    "zoloft": ["sertraline"], "lexapro": ["escitalopram"], "xanax": ["alprazolam"], "flomax": ["tamsulosin"],
}


def drug_aliases(name: str) -> list[str]:
    n = name.lower().strip()
    out = {n}
    out.update(BRAND_GENERIC.get(n, []))
    out.update(b for b, gens in BRAND_GENERIC.items() if n in gens)
    return sorted(out)


def all_drugs() -> list[str]:
    seen, out = set(), []
    for drugs in DRUG_CLASSES.values():
        for d in drugs:
            if d not in seen:
                seen.add(d)
                out.append(d)
    for a, b in SOUNDALIKE_PAIRS:
        for d in (a, b):
            if d not in seen:
                seen.add(d)
                out.append(d)
    return out


def drug_class(drug: str) -> str | None:
    drug = drug.lower()
    for cls, drugs in DRUG_CLASSES.items():
        if drug in drugs:
            return cls
    return None


EXTRA_CLINICAL = ["pain", "tenderness", "swelling", "edema", "injury", "infection", "lesion", "mass", "murmur",
                  "fracture", "bleeding", "discharge", "symptoms", "complaints", "trauma", "redness", "drainage",
                  "lungs", "heart", "auscultation", "exam", "examination", "range of motion", "reflexes",
                  "bowel", "bladder", "incontinence", "sensation", "numbness", "strength", "gait", "wound",
                  "surgery", "procedure", "biopsy", "imaging", "results", "blood", "urine", "stool", "sputum",
                  "pregnant", "pregnancy", "delivery", "weeks pregnant", "period", "menstrual", "breastfeeding",
                  "vaccine", "immunization", "therapy", "physical therapy", "referral", "specialist",
                  "cardiology", "orthopedics", "ophthalmology", "dermatology", "neurology", "psychiatry",
                  "retinopathy", "neuropathy", "nephropathy", "erythema", "rales", "wheezes", "abdomen", "chest",
                  "vitals", "vital signs", "defecation", "urination", "appetite", "sleep", "mood", "weight"]


def _json_list(name: str) -> list[str]:
    f = p("data/processed/lexicons") / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


@lru_cache(maxsize=1)
def disease_names() -> list[str]:
    return sorted(set(DIAGNOSES) | set(_json_list("mined_diseases.json")))


@lru_cache(maxsize=1)
def clinical_words() -> list[str]:
    """Broad 'is this sentence clinical at all?' vocabulary."""
    return sorted(set(SYMPTOMS) | set(DIAGNOSES) | set(BODY_SITES) | set(EXTRA_CLINICAL)
                  | set(drug_names()) | set(disease_names()) | set(_json_list("medical_vocab.json")))


@lru_cache(maxsize=1)
def drug_names() -> list[str]:
    """Curated drugs + any drug names mined from ACI-Bench notes (if built)."""
    names = set(all_drugs())
    mined = p("data/processed/lexicons/mined_drugs.json")
    if mined.exists():
        names.update(json.loads(mined.read_text(encoding="utf-8")))
    return sorted(names)

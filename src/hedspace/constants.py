"""Project constants, Workbench defaults, and OMOP/SNOMED phenotype definitions."""

from __future__ import annotations

DEFAULT_GCP_PROJECT = "wb-spotless-pecan-6923"
DEFAULT_CDR_DATASET = "wb-silky-artichoke-2408.C2025Q4R6"
DEFAULT_WORKSPACE_BUCKET = "gs://heds-patient-data-wb-spotless-pecan-6923"
DEFAULT_GCS_ARTIFACTS_PREFIX = f"{DEFAULT_WORKSPACE_BUCKET}/artifacts"

# All of Us minimum cell-size threshold for public / Git-tracked dissemination
AOU_MIN_CELL_SIZE = 20

# Strict hEDS standard OMOP inclusion (SNOMED CT 30652003)
HEDS_STANDARD_CONCEPT_IDS: tuple[int, ...] = (4148925,)

# Generic/unspecified EDS parent concept (SNOMED CT 398114001) — intentionally
# omitted from primary inclusion AND omitted from exclusions because 4148925 is a descendant.
GENERIC_EDS_CONCEPT_IDS: tuple[int, ...] = (79145,)

# 14 standard SNOMED monogenic connective-tissue concepts excluded from both cases and controls
MONOGENIC_CTD_EXCLUSION_CONCEPTS: dict[int, str] = {
    37395762: "Ehlers-Danlos syndrome classic type",
    4062070: "Vascular Ehlers-Danlos syndrome",
    37116658: "Ehlers-Danlos and osteogenesis imperfecta syndrome",
    4205583: "Arthrochalasia Ehlers-Danlos syndrome",
    36674514: "Classical-like Ehlers-Danlos syndrome type 1",
    36714021: "Brittle cornea syndrome",
    37164984: "Dermatosparaxis Ehlers-Danlos syndrome",
    258540: "Marfan's syndrome",
    40486979: "Loeys-Dietz syndrome",
    78257: "Osteogenesis imperfecta",
    4302891: "Stickler syndrome",
    605240: "Stickler syndrome type 1",
    4090976: "Pseudoxanthoma elasticum",
    4242416: "Cutis laxa",
}

# Cutis laxa (4242416) rolls up acquired senile/eyelid forms in OMOP; audited/filtered in Phase 1 SQL
CUTIS_LAXA_PARENT_CONCEPT_ID = 4242416

# ICD-10-CM source code prefixes audited for non-hEDS monogenic EDS (Classical Q79.61, Vascular Q79.63)
MONOGENIC_EDS_ICD10_PREFIXES: tuple[str, ...] = ("Q79.61", "Q79.63")

# Non-monogenic hypermobility / HSD concepts explicitly allowed in the audit (not excluded)
HSD_STANDARD_CONCEPT_IDS: tuple[int, ...] = (
    4324953,  # Familial articular hypermobility syndrome
    76790,    # Hypermobility syndrome
    4347405,  # Generalized benign joint hypermobility
    4345678,  # Localized benign joint hypermobility
)
HSD_NAME_REGEX = r"(hypermobility spectrum|benign.*hypermobil|generalized.*joint hypermobil|familial articular hypermobil)"

# Option 1: High-specificity structural & connective-tissue mimic exclusions (controls only)
OPTION1_CONTROL_EXCLUSION_RULES: dict[str, dict[str, object]] = {
    "opt1_unspec_ctd": {
        "icd10_prefixes": ("M35.8", "M35.9", "Q79.8", "Q79.9"),
        "name_regex": r"(unspecified.*connective tissue|systemic involvement of connective tissue|hereditary.*connective tissue)",
    },
    "opt1_joint_instability": {
        "icd10_prefixes": ("M24.4", "M25.3"),
        "name_regex": r"(recurrent dislocation|recurrent subluxation|habitual dislocation|chronic instability of|joint instability)",
    },
    "opt1_mvp": {
        "icd10_prefixes": ("I34.1",),
        "name_regex": r"mitral valve prolapse",
    },
}

# Option 2: Multi-domain hEDS comorbidity cluster domains (controls excluded if >= opt2_min_domains)
OPTION2_COMORBIDITY_DOMAINS: dict[str, dict[str, object]] = {
    "opt2_msk_pain": {
        "icd10_prefixes": ("M79.7", "M26.6", "M24.4", "M25.3"),
        "name_regex": r"(fibromyalgia|temporomandibular joint|chronic widespread pain|recurrent dislocation|joint instability)",
    },
    "opt2_autonomic": {
        "icd10_prefixes": ("G90.A", "G90.8", "G90.9", "I95.1"),
        "name_regex": r"(postural orthostatic tachycardia|orthostatic hypotension|dysautonomia|orthostatic intolerance)",
    },
    "opt2_mast_allergic": {
        "icd10_prefixes": ("D89.4", "L50.1", "L50.8", "L50.9"),
        "name_regex": r"(mast cell activation|idiopathic urticaria|chronic.*urticaria|mastocytosis)",
    },
    "opt2_gi_pelvic": {
        "icd10_prefixes": ("K31.84", "N81"),
        "name_regex": r"(gastroparesis|pelvic organ prolapse|uterovaginal prolapse|rectocele|cystocele|enterocele|intestinal pseudo-obstruction)",
    },
}

# Column names prohibited in Git-tracked summary tables
PROHIBITED_ID_COLUMNS: frozenset[str] = frozenset(
    {"person_id", "sample_id", "research_id", "participant_id", "s"}
)

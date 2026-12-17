"""Desikan-Killiany (DK) atlas labels, region names, and composite ROIs shared by the pipeline and plotting scripts."""

# DK cortical labels in CSV column order. 1004 and 2004 (corpus callosum) are dropped to leave 68 ROIs
DK_CORTICAL_LABELS = sorted({*range(1001, 1036), *range(2001, 2036)} - {1004, 2004})

# Subcortical (aseg) labels in CSV column order
DK_SUBCORTICAL_LABELS = [10, 11, 12, 13, 17, 18, 26, 49, 50, 51, 52, 53, 54, 58]

# DK cortical label offset to region name (LH = 1000 + offset, RH = 2000 + offset)
# fmt: off
DK_LABEL_NAMES = {
    1: "bankssts",                 2: "caudalanteriorcingulate", 3: "caudalmiddlefrontal",
    4: "corpuscallosum",           5: "cuneus",                  6: "entorhinal",
    7: "fusiform",                 8: "inferiorparietal",        9: "inferiortemporal",
    10: "isthmuscingulate",        11: "lateraloccipital",       12: "lateralorbitofrontal",
    13: "lingual",                 14: "medialorbitofrontal",    15: "middletemporal",
    16: "parahippocampal",         17: "paracentral",            18: "parsopercularis",
    19: "parsorbitalis",           20: "parstriangularis",       21: "pericalcarine",
    22: "postcentral",             23: "posteriorcingulate",     24: "precentral",
    25: "precuneus",               26: "rostralanteriorcingulate", 27: "rostralmiddlefrontal",
    28: "superiorfrontal",         29: "superiorparietal",       30: "superiortemporal",
    31: "supramarginal",           32: "frontalpole",            33: "temporalpole",
    34: "transversetemporal",      35: "insula",
}
# fmt: on

# Meta temporal ROI: (left, right) DK / aparc+aseg labels merged into one region
# fmt: off
META_REGIONS = {
    "entorhinal":        (1006, 2006),
    "amygdala":          (18,   54),
    "parahippocampal":   (1016, 2016),
    "inferior_temporal": (1009, 2009),
    "middle_temporal":   (1015, 2015),
    "fusiform":          (1007, 2007),
}
# fmt: on

# PFC ROI from Wang et al. (2025) doi:10.1037/pag0000895
# fmt: off
PFC_REGIONS = {
    "caudal_anterior_cingulate":  (1002, 2002),
    "rostral_anterior_cingulate": (1026, 2026),
    "caudal_middle_frontal":      (1003, 2003),
    "rostral_middle_frontal":     (1027, 2027),
    "lateral_orbitofrontal":      (1012, 2012),
    "medial_orbitofrontal":       (1014, 2014),
    "pars_opercularis":           (1018, 2018),
    "pars_orbitalis":             (1019, 2019),
    "pars_triangularis":          (1020, 2020),
    "superior_frontal":           (1028, 2028),
    "frontal_pole":               (1032, 2032),
}
# fmt: on


def dk_roi_names() -> list[str]:
    """DK cortical ROI names in CSV column order (e.g., L_bankssts).

    Returns:
        One name per label in DK_CORTICAL_LABELS. Left hemisphere names start with L_ and right ones with R_.
    """
    return [f"{'L' if label < 2000 else 'R'}_{DK_LABEL_NAMES[label % 1000]}" for label in DK_CORTICAL_LABELS]

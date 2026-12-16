"""Desikan-Killiany (DK) atlas labels and region names shared by the extraction and plotting scripts."""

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


def dk_roi_names() -> list[str]:
    """DK cortical ROI names in CSV column order (e.g., L_bankssts).

    Returns:
        One name per label in DK_CORTICAL_LABELS. Left hemisphere names start with L_ and right ones with R_.
    """
    return [f"{'L' if label < 2000 else 'R'}_{DK_LABEL_NAMES[label % 1000]}" for label in DK_CORTICAL_LABELS]

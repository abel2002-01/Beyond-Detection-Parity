# AfriconAI — Abstract Submission Package
**Paper:** Beyond Detection Parity: Localization Parity in Pedestrian Detection
**For:** AfriconAI abstract submission + course classroom submission

---

## Title
Beyond Detection Parity: Localization Parity in Pedestrian Detection

## Authors (in submission order)
1. Abel Adissu — `abel.adissu-ug@aau.edu.et`  *(lead / first author)*
2. Anwar Gashaw — `anwar.gashaw-ug@aau.edu.et`
3. Dawit Kindeia — `dawit.kindeia-ug@aau.edu.et`
4. Elefelious Getachew — `elefelious.getachew@aau.edu.et`  *(co-supervisor)*
5. **Beakal Gizachew — `beakal.gizachew@aau.edu.et` — ✱ CORRESPONDING AUTHOR** *(senior supervisor, last)*

**Affiliation (all):** College of Technology and Built Environment, Addis Ababa University, Addis Ababa, Ethiopia

> Author order follows the standard computer-science/AI convention: the lead student is
> first author, and the senior supervisor (corresponding author, Dr Beakal) is last.
> The degree program (M.Sc. in AI) is intentionally omitted from the affiliation, per
> academic norms (affiliation = department/school + institution, not the program).

## Abstract (1 paragraph · 6 sentences · 195 words)
Pedestrian detection is a safety-critical component of autonomous driving and intelligent surveillance, where equitable performance across demographic groups is a prerequisite for trustworthy deployment. Fairness in this setting has been evaluated almost entirely through detection recall, that is, whether a person is found at all, leaving the precision of the predicted bounding box unexamined. Because existing audits collapse localization into a binary hit-or-miss threshold, systematic disparities in how tightly detectors localize different groups stay invisible and unaddressed. We introduce Localization Parity, a fairness criterion requiring equal expected Intersection over Union across demographic groups conditional on detection, and we run the first confounder-controlled audit across four driving datasets, three detector families, and two demographic axes, alongside a demographic-weighted bounding-box regression intervention. Female and child pedestrians receive significantly looser boxes in all twelve dataset-detector cells (mean gaps of 1.40 and 3.27 percentage points, surviving scale stratification in 35 of 36 and 24 of 30 cells), while the intervention closes the training-set gap by 46.8 percent but fails to generalize to validation. Localization Parity exposes a previously unmeasured, safety-relevant axis of algorithmic unfairness, and the resulting fairness-generalization gap defines a concrete open problem for building equitable perception systems.

## Keywords
Localization Parity; Algorithmic Fairness; Pedestrian Detection; Bounding Box Regression; Demographic Bias; Object Detection

---

## Compliance check (against the 2026 guidelines)
- ✅ Single self-contained paragraph
- ✅ 6 sentences (Context → Problem → Gap → Solution → Results → Impact)
- ✅ 195 words (within 150–250)
- ✅ No citations, footnotes, or equations
- ✅ Concrete metrics in the results sentence (−1.40 / −3.27 pp; 35/36; 24/30; 46.8%)
- ✅ Corresponding author: Beakal Gizachew

Springer PDF: `latex-template shared/africonai_abstract.pdf`

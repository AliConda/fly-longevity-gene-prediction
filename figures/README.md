# figures: figures for the paper

Journal rules followed: separate files named Fig1, Fig2...; TIFF (RGB, 8 bit, LZW) and vector PDF (only the PDFs and 600 dpi PNG previews are kept here; the TIFFs are in the submission package); line art at 1200 dpi,
combination art (Fig. 6, which has depth images) at 600 dpi; 174 mm wide (double column); lettering 7-10 pt sans serif;
no titles inside figures; colour-blind-safe colours (Okabe-Ito) plus hatching/direct labels. Legends are in the manuscript.

| File | Content | Size |
|---|---|---|
| Fig1.pdf | Illustrated study overview, panels a-f (evidence, 7 feature groups, fair test, models vs paper count, 3D shape test, shortlist); replaced the old box-and-arrow version on 2 Dec 2026 | 8220 x 5858 px, 1200 dpi |
| Fig2.pdf | Public data sources: 9 panels (FlyBase, GenAge/SynergyAge, published screens, UniProt, ESM-2, STRING, expression atlases, Alliance, AlphaFold) feeding one row per gene; cited in Methods. Was image_x until 3 Dec 2026 | 8220 x 7086 px, 1200 dpi |
| Fig3.pdf | Drop-one / only-one feature group (leak signal) | 8220 x 2929 px, 1200 dpi |
| Fig4.pdf | Average precision of all models vs paper count and chance | 8220 x 3779 px, 1200 dpi |
| Fig5.pdf | Average precision within the 5 study-intensity (fame) bands | 8220 x 3307 px, 1200 dpi |
| Fig6.pdf | Nov3D depth maps: Sod1 maps, 3-branch ResNet, enzyme check, lifespan result | 4110 x 2834 px, 600 dpi |
| Fig*_preview_600dpi.png | 600 dpi copies placed inside the Word manuscript | - |

Fig. 1 is made by `code/05_paper_build/03b_make_fig1.py`; Fig. 2 by `10_make_image_x_data_sources.py`; Figs. 3-6 by `03_make_figures.py`.
Numbered by first mention in the text; renumbered on 3 Dec 2026 when the data sources figure became Fig. 2 (old Figs. 2-5 are now 3-6).

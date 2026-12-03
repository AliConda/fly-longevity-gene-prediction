"""Step 8. Copy the seven tables (with captions) from the manuscript into tables/Tables_1-7.docx, for editing on their own.
Run after step 6:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/08_tables_word.py"
"""
import copy
from docx import Document
from common import PUB
src = Document(PUB / "manuscript" / "Manuscript_GeroScience.docx")
out = Document(); out._body.clear_content()
body = src.element.body; keep = False; n = 0
for el in body.iterchildren():
    tag = el.tag.split("}")[1]
    if tag == "p" and "".join(el.itertext()).startswith("Table "): keep = True
    if tag == "p" and "".join(el.itertext()).startswith("Fig. 1"): keep = False
    if keep and tag in ("p", "tbl"):
        out.element.body.append(copy.deepcopy(el)); n += tag == "tbl"
out.save(PUB / "tables" / "Tables_1-7.docx"); print("tables copied:", n)

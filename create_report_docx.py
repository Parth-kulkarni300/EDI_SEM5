import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_cell_shading(cell, color_hex):
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)

def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>\n'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
        f'  <w:left w:val="none"/>\n'
        f'  <w:right w:val="none"/>\n'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>\n'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>\n'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)

doc = docx.Document()

# Set standard 1-inch margins
for section in doc.sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.5)
    section.footer_distance = Inches(0.5)
    
    # Header
    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run("EDI Project Report: NeuroLens AI — Explainable Parkinson's Disease Detection")
    hrun.font.name = "Times New Roman"
    hrun.font.size = Pt(8.5)
    hrun.font.italic = True
    hrun.font.color.rgb = RGBColor(120, 120, 120)

# Set base style font
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)
font.color.rgb = RGBColor(30, 30, 30)

print("Building NeuroLens AI Word Report...")

# ----------------- PAGE 1: TITLE PAGE -----------------
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(36)
p.paragraph_format.space_after = Pt(4)
r = p.add_run("Bansilal Ramnath Agarwal Charitable Trust's\n")
r.font.size = Pt(12)
r.font.bold = False

r2 = p.add_run("Vishwakarma Institute of Technology, Pune\n")
r2.font.size = Pt(14)
r2.font.bold = True

r3 = p.add_run("(An Autonomous Institute Affiliated to Savitribai Phule Pune University)\n")
r3.font.size = Pt(10.5)
r3.font.italic = True

r4 = p.add_run("Department of Computer Engineering\n")
r4.font.size = Pt(12)
r4.font.bold = True

p_sep = doc.add_paragraph()
p_sep.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_sep.paragraph_format.space_before = Pt(24)
p_sep.paragraph_format.space_after = Pt(12)
r_edi = p_sep.add_run("EDI Project Report\n")
r_edi.font.size = Pt(14)
r_edi.font.bold = True

r_title = p_sep.add_run("NeuroLens AI: Explainable Parkinson's Disease Detection from 3D Brain MRI Using 2.5D ResNet18 and Grad-CAM Saliency\n")
r_title.font.size = Pt(15)
r_title.font.bold = True
r_title.font.color.rgb = RGBColor(15, 23, 42)

r_sem = p_sep.add_run("\nAcademic Year 2026-27 | Semester 5 | TY-CS\n")
r_sem.font.size = Pt(11)
r_sem.font.italic = True

p_sub = doc.add_paragraph()
p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_sub.paragraph_format.space_before = Pt(18)
p_sub.paragraph_format.space_after = Pt(8)
r_sub = p_sub.add_run("Submitted by")
r_sub.font.size = Pt(11.5)
r_sub.font.bold = True

# Student Table
table_students = doc.add_table(rows=5, cols=3)
table_students.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ["Roll No.", "G.R. No.", "Name of Student"]
data_students = [
    ["1", "12410566", "Parth Kulkarni"],
    ["2", "12413616", "Team Member 2"],
    ["3", "12410411", "Team Member 3"],
    ["4", "12410453", "Team Member 4"]
]

for c_idx, h in enumerate(headers):
    cell = table_students.cell(0, c_idx)
    cell.text = h
    cell.paragraphs[0].runs[0].font.bold = True
    cell.paragraphs[0].runs[0].font.size = Pt(10)
    set_cell_shading(cell, "E2E8F0")
    set_cell_margins(cell, top=80, bottom=80, left=120, right=120)

for r_idx, row in enumerate(data_students):
    for c_idx, val in enumerate(row):
        cell = table_students.cell(r_idx + 1, c_idx)
        cell.text = val
        cell.paragraphs[0].runs[0].font.size = Pt(10)
        set_cell_margins(cell, top=60, bottom=60, left=120, right=120)
set_table_borders(table_students)

doc.add_paragraph().paragraph_format.space_after = Pt(12)

# Guide Table
table_guide = doc.add_table(rows=5, cols=2)
table_guide.alignment = WD_TABLE_ALIGNMENT.CENTER
guide_info = [
    ["Guide", "Prof. [Guide Name]"],
    ["Department", "Department of Computer Engineering"],
    ["Institute", "Vishwakarma Institute of Technology, Pune"],
    ["Subject", "Engineering Design and Innovation (EDI)"],
    ["Project Area", "Deep Learning, Medical Image Processing, Explainable AI (XAI)"]
]

for r_idx, row in enumerate(guide_info):
    cell_lbl = table_guide.cell(r_idx, 0)
    cell_val = table_guide.cell(r_idx, 1)
    cell_lbl.text = row[0]
    cell_lbl.paragraphs[0].runs[0].font.bold = True
    cell_lbl.paragraphs[0].runs[0].font.size = Pt(10)
    cell_val.text = row[1]
    cell_val.paragraphs[0].runs[0].font.size = Pt(10)
    set_cell_shading(cell_lbl, "F1F5F9")
    set_cell_margins(cell_lbl, top=60, bottom=60, left=120, right=120)
    set_cell_margins(cell_val, top=60, bottom=60, left=120, right=120)
set_table_borders(table_guide)

p_sign = doc.add_paragraph()
p_sign.paragraph_format.space_before = Pt(40)
p_sign.paragraph_format.space_after = Pt(12)
r_sign = p_sign.add_run("Guide Signature: _________________________________")
r_sign.font.bold = True
r_sign.font.size = Pt(11)

# PAGE BREAK TO CONTENTS
doc.add_page_break()

# ----------------- PAGE 2: TABLE OF CONTENTS -----------------
p_toc = doc.add_paragraph()
p_toc.paragraph_format.space_before = Pt(12)
p_toc.paragraph_format.space_after = Pt(14)
r_toc = p_toc.add_run("Contents")
r_toc.font.size = Pt(16)
r_toc.font.bold = True

contents_list = [
    "1. Introduction",
    "2. Problem Statement and Objectives",
    "3. Literature Review",
    "4. System Architecture",
    "5. Methodology",
    "6. Environment",
    "7. Sustainability",
    "8. Safety",
    "9. Ethics",
    "10. Cost",
    "11. SDG Goal",
    "12. Results and Discussion",
    "13. Conclusion",
    "14. References",
    "15. SDG Mapping",
    "16. CO-PO-PSO Mapping"
]

for item in contents_list:
    p_item = doc.add_paragraph()
    p_item.paragraph_format.space_before = Pt(3)
    p_item.paragraph_format.space_after = Pt(3)
    r_item = p_item.add_run(item)
    r_item.font.size = Pt(11)

doc.add_page_break()

# Read the generated markdown and parse into Word paragraphs & tables
with open(r"d:\SEM5_EDI\EDI_Project_Report_NeuroLens_AI.md", "r", encoding="utf-8") as f:
    lines = f.readlines()

# Skip title & contents since already created
start_idx = 0
for idx, l in enumerate(lines):
    if l.strip() == "## 1. Introduction":
        start_idx = idx
        break

in_table = False
table_lines = []

def flush_table(tbl_lines):
    if not tbl_lines:
        return
    rows_data = []
    for line in tbl_lines:
        if line.strip().startswith("|") and not ("---" in line):
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            rows_data.append(cols)
    if not rows_data:
        return
    
    n_rows = len(rows_data)
    n_cols = max(len(r) for r in rows_data)
    t = doc.add_table(rows=n_rows, cols=n_cols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r_idx, row in enumerate(rows_data):
        for c_idx in range(n_cols):
            val = row[c_idx] if c_idx < len(row) else ""
            cell = t.cell(r_idx, c_idx)
            cell.text = val.replace("**", "").replace("*", "")
            p_c = cell.paragraphs[0]
            p_c.paragraph_format.space_before = Pt(2)
            p_c.paragraph_format.space_after = Pt(2)
            if len(p_c.runs) > 0:
                p_c.runs[0].font.size = Pt(8.5 if n_cols > 8 else 9.5)
                if r_idx == 0:
                    p_c.runs[0].font.bold = True
                    set_cell_shading(cell, "E2E8F0")
            set_cell_margins(cell, top=40, bottom=40, left=60, right=60)
    set_table_borders(t)
    p_space = doc.add_paragraph()
    p_space.paragraph_format.space_before = Pt(4)
    p_space.paragraph_format.space_after = Pt(6)

for line in lines[start_idx:]:
    l = line.rstrip()
    
    # Check if table row
    if l.strip().startswith("|"):
        in_table = True
        table_lines.append(l)
        continue
    else:
        if in_table:
            flush_table(table_lines)
            in_table = False
            table_lines = []

    if l.startswith("## "):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(l[3:].strip())
        r.font.size = Pt(13.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(15, 23, 42)
    elif l.startswith("### "):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(l[4:].strip())
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = RGBColor(30, 41, 59)
    elif l.startswith("```"):
        continue
    elif l.strip().startswith("* ") or l.strip().startswith("- "):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        text = l.strip()[2:]
        # Simple bold formatting
        parts = text.split("**")
        for i, pt in enumerate(parts):
            run = p.add_run(pt)
            run.font.size = Pt(10.5)
            if i % 2 == 1:
                run.font.bold = True
    elif l.strip() == "":
        continue
    else:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        text = l
        parts = text.split("**")
        for i, pt in enumerate(parts):
            subparts = pt.split("*")
            for j, spt in enumerate(subparts):
                run = p.add_run(spt)
                run.font.size = Pt(10.5)
                if i % 2 == 1:
                    run.font.bold = True
                elif j % 2 == 1:
                    run.font.italic = True

if in_table:
    flush_table(table_lines)

output_docx = r"d:\SEM5_EDI\EDI_Project_Report_NeuroLens_AI.docx"
doc.save(output_docx)
print(f"Successfully generated DOCX report at: {output_docx}")

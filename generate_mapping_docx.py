import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

def set_cell_margins(cell, top=80, bottom=80, left=100, right=100):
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
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>\n'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>\n'
        f'  <w:left w:val="none"/>\n'
        f'  <w:right w:val="none"/>\n'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>\n'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>\n'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)

doc = docx.Document()

# Page Margins
for section in doc.sections:
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    section.header_distance = Inches(0.4)
    section.footer_distance = Inches(0.4)
    
    # Running Header
    hp = section.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run("VIT Pune — Dept. of Computer Engineering | NeuroLens AI: Quality, SDG & CO-PO-PSO Framework")
    hrun.font.name = "Times New Roman"
    hrun.font.size = Pt(8.5)
    hrun.font.italic = True
    hrun.font.color.rgb = RGBColor(100, 116, 139)

# Base Style
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(10.5)
style.font.color.rgb = RGBColor(15, 23, 42)

def add_h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = RGBColor(15, 23, 42)
    return p

def add_h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = RGBColor(30, 41, 59)
    return p

def add_para(text, italic=False, bold=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    r.font.italic = italic
    r.font.bold = bold
    r.font.size = Pt(10.5)
    return p

# ----------------- TITLE / HEADER -----------------
p_inst = doc.add_paragraph()
p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_inst.paragraph_format.space_before = Pt(12)
p_inst.paragraph_format.space_after = Pt(2)
r1 = p_inst.add_run("Bansilal Ramnath Agarwal Charitable Trust's\n")
r1.font.size = Pt(11)
r2 = p_inst.add_run("Vishwakarma Institute of Technology, Pune\n")
r2.font.size = Pt(13)
r2.font.bold = True
r3 = p_inst.add_run("(An Autonomous Institute Affiliated to Savitribai Phule Pune University)\n")
r3.font.size = Pt(9.5)
r3.font.italic = True
r4 = p_inst.add_run("Department of Computer Engineering\n")
r4.font.size = Pt(11)
r4.font.bold = True

p_doc = doc.add_paragraph()
p_doc.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_doc.paragraph_format.space_before = Pt(14)
p_doc.paragraph_format.space_after = Pt(8)
rd1 = p_doc.add_run("PROJECT QUALITY EVALUATION REPORT\n")
rd1.font.size = Pt(13)
rd1.font.bold = True
rd1.font.color.rgb = RGBColor(14, 116, 144)
rd2 = p_doc.add_run("Six-Factor Quality Dimensions, SDG Evidence, and CO-PO-PSO Mapping\n")
rd2.font.size = Pt(11)
rd2.font.bold = True
rd3 = p_doc.add_run("Project Title: NeuroLens AI — Explainable Parkinson's Disease Detection from 3D Brain MRI\n")
rd3.font.size = Pt(11)
rd3.font.italic = True
rd4 = p_doc.add_run("Academic Year 2026-27 | Semester 5 | TY-CS | Course: Engineering Design & Innovation (EDI)")
rd4.font.size = Pt(9.5)

# ----------------- SECTION 1: QUALITY FRAMEWORK OVERVIEW -----------------
add_h1("1. Project Quality Evaluation Framework Overview")
add_para(
    "As articulated by Dr. Ranjeetsingh Suryawanshi (Major Project Coordinator, Department of Computer Engineering, "
    "Vishwakarma Institute of Technology), project engineering rigor demands moving beyond unsubstantiated assertions: "
    "'Claim without evidence = Statement. Claim with evidence = Engineering.'",
    italic=True
)
add_para(
    "NeuroLens AI is systematically evaluated across the Six Project Quality Dimensions: Environment (E), "
    "Sustainability (S), Safety (SF), Security (SC), Ethics (ET), and Cost ($). This standalone document presents "
    "the detailed evidence matrix, quantitative performance evaluations, and curricular mappings mandated for "
    "accreditation and evaluation."
)

# ----------------- SECTION 2: SDG MAPPING -----------------
add_h1("2. United Nations Sustainable Development Goals (SDG) Mapping")
add_para(
    "In accordance with departmental directives, students must not indiscriminately claim all 17 SDGs. "
    "Goals where the project has no direct or meaningful nexus—specifically SDG 2 (Zero Hunger), SDG 6 (Clean Water & Sanitation), "
    "SDG 14 (Life Below Water), and SDG 15 (Life on Land)—are strictly designated as 'Not Directly Applicable'. "
    "All other goals are scored on an objective 1 to 5 scale across the six quality dimensions."
)

add_h2("2.1 Detailed SDG Evidence Matrix across All 17 Goals")

sdg_evidence_data = [
    ["SDG", "Environment", "Sustainability", "Safety", "Security", "Ethics", "Cost"],
    ["SDG 1: No Poverty", "Low compute edge footprint", "Open-source stack avoids vendor lock-in", "Triage optimizes hospital healthcare spend", "Local offline processing", "Non-discriminatory clinical screening", "Zero licensing fee democratizes access"],
    ["SDG 2: Zero Hunger", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable"],
    ["SDG 3: Good Health & Well-being", "Non-invasive imaging replaces radio-tracers", "Long-term tracking of midbrain atrophy", "Triage flags subtle PD; high recall (71.4%)", "Anonymized PPMI patient records", "Transparent Grad-CAM prevents black-box harms", "Low-cost preliminary screening"],
    ["SDG 4: Quality Education", "Efficient code architecture", "Reusable medical XAI pipeline", "Safe student research experimentation", "Local git repository protection", "Open-source reproducible research", "Free educational ML reference tool"],
    ["SDG 5: Gender Equality", "Indirect only", "Balanced sex distribution (PPMI cohort)", "Non-discriminatory diagnostic models", "Anonymized demographic data", "Equal diagnostic fairness", "Free clinical access for all demographics"],
    ["SDG 6: Clean Water & Sanitation", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable"],
    ["SDG 7: Affordable & Clean Energy", "Low-power GPU (<45W consumption)", "Lightweight 2.5D architecture (11.2M params)", "Safe local laptop execution", "Local compute, zero cloud leaks", "Responsible electrical resource use", "Zero cloud server/GPU hosting fees"],
    ["SDG 8: Decent Work & Economic Growth", "Eliminates manual slice extraction fatigue", "Automated clinical decision-support triage", "Mandatory clinician oversight & disclaimers", "Secure hospital-ready local workflow", "Responsible clinical AI automation", "Huge productivity and clinician time savings"],
    ["SDG 9: Industry, Innovation & Infrastructure", "Low-emission local computation", "Modular 5-stage neuroimaging pipeline", "Validated midbrain Grad-CAM saliency", "Secure REST endpoints (/api/predict)", "Full technical transparency & documentation", "Modern open-source software stack"],
    ["SDG 10: Reduced Inequalities", "Indirect only", "Portable across community clinics", "Uniform screening criteria across populations", "Equal patient privacy protection", "Democratizes neurological diagnostic tools", "Eliminates costly proprietary licenses"],
    ["SDG 11: Sustainable Cities & Communities", "Indirect only", "Deployable on local clinic hardware", "Verified decision thresholds (tau* = 0.35)", "Secure local storage lifecycle", "Transparent clinical decision aid", "Accessible healthcare infrastructure"],
    ["SDG 12: Responsible Consumption & Production", "Paperless digital neuroimaging workflow", "Efficient parameter reuse via ImageNet weights", "Audited midbrain attribution alignment", "Zero retention of patient raw scans", "No Protected Health Information (PHI) stored", "Eliminates expensive physical film/printing"],
    ["SDG 13: Climate Action", "Negligible carbon footprint (local inference)", "Edge inference avoids mega data centers", "Stable fail-safe execution", "Encrypted local disk operations", "Environmental computing responsibility", "Zero cloud compute costs"],
    ["SDG 14: Life Below Water", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable"],
    ["SDG 15: Life on Land", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable", "Not directly applicable"],
    ["SDG 16: Peace, Justice & Strong Institutions", "Minimal direct impact", "Traceable, auditable prediction evidence", "Explains false positives to clinicians", "Local processing; zero data exfiltration", "Prevents black-box algorithmic bias", "Verifiable, tamper-free diagnostic trail"],
    ["SDG 17: Partnerships for the Goals", "Minimal direct impact", "PPMI global research consortium data", "Peer-reviewed medical AI standards", "Secure multi-center data protocols", "Collaborative open science ethics", "Shared academic open-source assets"]
]

t_sdg_ev = doc.add_table(rows=len(sdg_evidence_data), cols=7)
t_sdg_ev.alignment = WD_TABLE_ALIGNMENT.CENTER
for r_idx, row in enumerate(sdg_evidence_data):
    for c_idx, val in enumerate(row):
        cell = t_sdg_ev.cell(r_idx, c_idx)
        cell.text = val
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.runs[0]
        r.font.size = Pt(7.5 if c_idx > 0 else 8.5)
        if r_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "CBD5E1")
        elif "Not directly applicable" in val:
            r.font.italic = True
            set_cell_shading(cell, "F8FAFC")
        set_cell_margins(cell, top=30, bottom=30, left=40, right=40)
set_table_borders(t_sdg_ev)

add_h2("2.2 Six-Factor SDG Performance Matrix (Rating: 1 = Very Low to 5 = Very High)")
add_para("The Overall Score represents the mathematical average across the six dimensions:")

sdg_perf_data = [
    ["SDG Target", "Env", "Sus", "Safety", "Security", "Ethics", "Cost", "Overall Score"],
    ["SDG 1: No Poverty", "3", "3", "3", "3", "4", "4", "3.3"],
    ["SDG 2: Zero Hunger", "1", "1", "1", "1", "1", "1", "1.0 (N/A)"],
    ["SDG 3: Good Health & Well-being", "4", "5", "5", "5", "5", "5", "4.8 *"],
    ["SDG 4: Quality Education", "3", "5", "4", "4", "5", "5", "4.3"],
    ["SDG 5: Gender Equality", "2", "3", "3", "4", "5", "3", "3.3"],
    ["SDG 6: Clean Water & Sanitation", "1", "1", "1", "1", "1", "1", "1.0 (N/A)"],
    ["SDG 7: Affordable & Clean Energy", "4", "5", "3", "4", "3", "4", "3.8"],
    ["SDG 8: Decent Work & Economic Growth", "4", "5", "4", "4", "5", "5", "4.5 *"],
    ["SDG 9: Industry, Innovation & Infrastructure", "4", "5", "5", "5", "5", "5", "4.8 *"],
    ["SDG 10: Reduced Inequalities", "3", "4", "4", "4", "5", "4", "4.0"],
    ["SDG 11: Sustainable Cities & Communities", "3", "4", "4", "4", "4", "4", "3.8"],
    ["SDG 12: Responsible Consumption & Production", "5", "5", "4", "4", "5", "5", "4.7 *"],
    ["SDG 13: Climate Action", "4", "4", "3", "4", "4", "4", "3.8"],
    ["SDG 14: Life Below Water", "1", "1", "1", "1", "1", "1", "1.0 (N/A)"],
    ["SDG 15: Life on Land", "1", "1", "1", "1", "1", "1", "1.0 (N/A)"],
    ["SDG 16: Peace, Justice & Strong Institutions", "2", "5", "5", "5", "5", "4", "4.3"],
    ["SDG 17: Partnerships for the Goals", "3", "5", "4", "5", "5", "4", "4.3 *"]
]

t_sdg_perf = doc.add_table(rows=len(sdg_perf_data), cols=8)
t_sdg_perf.alignment = WD_TABLE_ALIGNMENT.CENTER
for r_idx, row in enumerate(sdg_perf_data):
    for c_idx, val in enumerate(row):
        cell = t_sdg_perf.cell(r_idx, c_idx)
        cell.text = val
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.runs[0]
        r.font.size = Pt(8.5)
        if r_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "CBD5E1")
        elif "*" in val:
            r.font.bold = True
            set_cell_shading(cell, "E0F2FE")
        set_cell_margins(cell, top=35, bottom=35, left=50, right=50)
set_table_borders(t_sdg_perf)

add_h2("2.3 Primary Claimed SDGs Summary")
add_para(
    "NeuroLens AI primarily defends contributions to SDG 3 (Good Health, 4.8) and SDG 9 (Innovation, 4.8), "
    "substantiated by SDG 12 (Responsible Consumption, 4.7), SDG 8 (Decent Work, 4.5), and SDG 17 (Partnerships, 4.3). "
    "All claims are directly substantiated by reproducible local code execution and empirical patient testing."
)

# ----------------- SECTION 3: COURSE OUTCOMES -----------------
doc.add_page_break()
add_h1("3. Course Outcome (CO) Mapping and Implementation")
add_para("Based on the Department's Six Major Project Course Outcomes (CO1 to CO6):")

co_data = [
    ["CO", "Course Outcome Statement", "Implementation in NeuroLens AI", "Justification / Evidence"],
    ["CO1", "Identify the real-life problem from societal need point of view", "Identified clinical misdiagnosis in early Parkinson's and the opacity of medical AI black boxes.", "Problem statement, clinical literature survey (PPMI, UPDRS), societal need for early screening."],
    ["CO2", "Prepare requirement engineering and feasibility analysis documents", "Analyzed technical requirements: 3D NIfTI preprocessing, 2.5D slice formulation, GPU constraints, and Grad-CAM autograd feasibility.", "SRS document, hardware/software feasibility, mathematical formulation of data leakage avoidance."],
    ["CO3", "Form teams and share responsibilities according to individual skill strengths", "Divided roles: Data Acquisition & Preprocessing, Model Architecture & Training, and Explainability & Web Deployment.", "Responsibility matrix, Git commit logs, modular component ownership in src/."],
    ["CO4", "Create design documents to build software solutions", "Designed 5-stage preprocessing architecture, 2.5D triplet stacking pipeline, Grad-CAM hook sequence, and FastAPI REST endpoints.", "System architecture diagram, DFD, component flowcharts, REST API specifications."],
    ["CO5", "Develop software solutions based on standard engineering specifications", "Implemented preprocess_mri.py, dataset.py, model.py, train.py, and interactive web dashboard (app.py).", "Modular clean Python code, PyTorch models, Git repository, RESTful API endpoints."],
    ["CO6", "Perform verification and validation up to the mark", "Verified patient-stratified test metrics (Accuracy, Recall, Specificity, ROC-AUC) and validated Grad-CAM heatmaps against midbrain anatomy.", "Confusion matrix, test evaluation metrics CSV, ROC curves, Attribution Alignment Scores."]
]

t_co = doc.add_table(rows=len(co_data), cols=4)
t_co.alignment = WD_TABLE_ALIGNMENT.CENTER
for r_idx, row in enumerate(co_data):
    for c_idx, val in enumerate(row):
        cell = t_co.cell(r_idx, c_idx)
        cell.text = val
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.runs[0]
        r.font.size = Pt(8.5)
        if r_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "CBD5E1")
        elif c_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "F1F5F9")
        set_cell_margins(cell, top=40, bottom=40, left=60, right=60)
set_table_borders(t_co)

# ----------------- SECTION 4: PROGRAMME OUTCOMES -----------------
add_h1("4. Programme Outcome (PO) Mapping")
add_para("Mapped across all twelve standard engineering Programme Outcomes (PO1 to PO12):")

po_data = [
    ["PO", "Outcome Title", "Implementation in NeuroLens AI", "Justification / Evidence"],
    ["PO1", "Engineering Knowledge", "Applied mathematical calculus, 3D affine spatial transforms, and convolutional feature representations.", "SimpleITK isotropic resampling, Otsu thresholding, PyTorch autograd gradient math for Grad-CAM."],
    ["PO2", "Problem Analysis", "Analyzed medical slice-leakage pitfalls, class imbalance challenges, and volumetric 3D computational bottlenecks.", "Dataset audit, patient-level stratified splitting algorithm, analysis of baseline 44.8% accuracy vs 71.4% recall."],
    ["PO3", "Design/Development of Solutions", "Engineered an end-to-end 2.5D ResNet18 pipeline and interactive clinical dashboard.", "Preprocessing pipeline, custom classification head, slice-slider UI with real-time saliency overlay."],
    ["PO4", "Conduct Investigations", "Conducted empirical experiments on decision thresholds, data augmentations, and learning rate schedules.", "Threshold optimization curve (tau* = 0.35), multi-triplet volume voting ablation, ROC-AUC analysis."],
    ["PO5", "Modern Tool Usage", "Leveraged state-of-the-art medical imaging and deep learning frameworks.", "PyTorch 2.2.2, SimpleITK, CUDA 12.1, Nibabel, FastAPI, Uvicorn, Scikit-learn."],
    ["PO6", "The Engineer and Society", "Built an assistive clinical triage tool to help healthcare workers detect early Parkinson's safely.", "Clinical decision-support interface, mandatory AI diagnostic disclaimers, high-sensitivity triage prioritization."],
    ["PO7", "Environment & Sustainability", "Selected lightweight 2.5D ResNet18 running on commodity laptop GPUs (<45W).", "Resource footprint analysis (5.8 GB RAM, 24.6 MB model size), zero reliance on energy-heavy cloud servers."],
    ["PO8", "Ethics", "Enforced patient data anonymization and prevented misleading black-box clinical outputs.", "Full compliance with PPMI research data agreements; Grad-CAM transparency prevents ungrounded predictions."],
    ["PO9", "Individual & Team Work", "Coordinated collaborative development across data, deep learning, and web deployment modules.", "Git repository commits, clear code ownership across src/ modules, weekly sprint reviews."],
    ["PO10", "Communication", "Authored comprehensive technical documentation, academic reports, and visual charts.", "Full 16-section EDI project report, interactive web UI, publication-grade Matplotlib evaluation curves."],
    ["PO11", "Project Management & Finance", "Delivered an end-to-end functional prototype with zero external budget on schedule.", "Cost estimation table (Rs. 0 actual expenditure vs Rs. 3.12L commercial equivalent), planned milestones."],
    ["PO12", "Life-long Learning", "Researched cutting-edge medical XAI literature and adapted methods to neuroimaging.", "Literature review covering Grad-CAM++, 2.5D medical architectures, and transfer learning advancements."]
]

t_po = doc.add_table(rows=len(po_data), cols=4)
t_po.alignment = WD_TABLE_ALIGNMENT.CENTER
for r_idx, row in enumerate(po_data):
    for c_idx, val in enumerate(row):
        cell = t_po.cell(r_idx, c_idx)
        cell.text = val
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.runs[0]
        r.font.size = Pt(8.5)
        if r_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "CBD5E1")
        elif c_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "F1F5F9")
        set_cell_margins(cell, top=40, bottom=40, left=60, right=60)
set_table_borders(t_po)

# ----------------- SECTION 5: PROGRAMME SPECIFIC OUTCOMES -----------------
doc.add_page_break()
add_h1("5. Programme Specific Outcome (PSO) Mapping")
add_para("Mapped strictly against the official VIT Computer Engineering PSO statements (Slide 26):")

pso_data = [
    ["PSO", "Official VIT Statement", "Implementation in NeuroLens AI", "Justification / Evidence"],
    ["PSO1", "Computing algorithms and programming", "Applied digital image processing algorithms, transfer learning CNNs, and autograd hook programming.", "SimpleITK connected-component analysis, ResNet18 forward/backward pass, tensor slice stacking (z-2, z, z+2)."],
    ["PSO2", "Computing platforms and experimentation", "Evaluated system performance across CPU vs. NVIDIA RTX 3050 CUDA GPU platforms.", "GPU memory allocation (<4 GB VRAM), inference latency benchmark (<400 ms/volume), batch experimentation."],
    ["PSO3", "Software/system design", "Architected a modular, scalable software architecture separating data preprocessing, model inference, and REST APIs.", "Clean separation of src/preprocess_mri.py, src/model.py, and app.py; responsive dark-theme web dashboard."],
    ["PSO4", "R&D and engineering evidence", "Conduct R&D-oriented experimentation and prepare engineering evidence.", "Grad-CAM layer4 saliency heatmaps, midbrain Attribution Alignment Scores, empirical test metrics, confusion matrix."]
]

t_pso = doc.add_table(rows=len(pso_data), cols=4)
t_pso.alignment = WD_TABLE_ALIGNMENT.CENTER
for r_idx, row in enumerate(pso_data):
    for c_idx, val in enumerate(row):
        cell = t_pso.cell(r_idx, c_idx)
        cell.text = val
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.runs[0]
        r.font.size = Pt(8.5)
        if r_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "CBD5E1")
        elif c_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "F1F5F9")
        set_cell_margins(cell, top=40, bottom=40, left=60, right=60)
set_table_borders(t_pso)

# ----------------- SECTION 6: CONSOLIDATED MATRIX & STRONG LINKS -----------------
add_h1("6. Master CO-PO-PSO Matrix and Strong Links")
add_para(
    "Mapping Strength Scale: 3 = Strong, 2 = Moderate, 1 = Low, – = No mapping. "
    "Formatted in accordance with Slide 28 of the Department Quality Presentation:"
)

matrix_data = [
    ["CO \\ PO & PSO", "PO1", "PO2", "PO3", "PO4", "PO5", "PO6", "PO7", "PO8", "PO9", "PO10", "PO11", "PO12", "PSO1", "PSO2", "PSO3", "PSO4"],
    ["CO1 (Problem Identification)", "2", "3", "2", "–", "–", "3", "2", "–", "1", "2", "–", "1", "2", "–", "1", "2"],
    ["CO2 (Requirements & Feasibility)", "2", "3", "3", "–", "3", "2", "–", "1", "–", "2", "3", "2", "2", "1", "3", "2"],
    ["CO3 (Team Formation & Responsibility)", "–", "–", "–", "–", "–", "–", "–", "–", "3", "3", "3", "2", "–", "–", "–", "–"],
    ["CO4 (System & Software Design)", "3", "3", "3", "2", "3", "1", "2", "1", "1", "2", "2", "2", "3", "2", "3", "2"],
    ["CO5 (Software Development)", "3", "2", "3", "2", "3", "1", "2", "2", "2", "2", "2", "3", "3", "3", "3", "3"],
    ["CO6 (Verification & Validation)", "2", "3", "2", "3", "3", "2", "2", "2", "1", "3", "2", "3", "3", "3", "2", "3"]
]

t_mat = doc.add_table(rows=len(matrix_data), cols=17)
t_mat.alignment = WD_TABLE_ALIGNMENT.CENTER
for r_idx, row in enumerate(matrix_data):
    for c_idx, val in enumerate(row):
        cell = t_mat.cell(r_idx, c_idx)
        cell.text = val
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.runs[0]
        r.font.size = Pt(7.5)
        if r_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "CBD5E1")
        elif val == "3":
            r.font.bold = True
            set_cell_shading(cell, "BAE6FD")
        elif c_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "F1F5F9")
        set_cell_margins(cell, top=25, bottom=25, left=30, right=30)
set_table_borders(t_mat)

add_h2("6.1 Department-Verified Strong Links Summary")

strong_links_data = [
    ["Course Outcome", "Strong Mapping Links (Value = 3)", "Engineering Justification Summary"],
    ["CO1 (Problem Identification)", "PO2, PO6", "Directly tackles societal Parkinson's disease diagnosis challenges through rigorous clinical literature analysis."],
    ["CO2 (Requirements & Feasibility)", "PO2, PO3, PO5, PO11", "Technical feasibility of 2.5D MRI processing, zero-leakage patient splitting, and zero-cost budget planning."],
    ["CO3 (Team Formation & Responsibility)", "PO9, PO10, PO11", "Git-based collaborative task division across data, ML, and web modules within academic milestones."],
    ["CO4 (System & Software Design)", "PO1, PO2, PO3, PO5 ; PSO1, PSO3", "Full mathematical and architectural specification of 5-stage preprocessing, ResNet18 head, and REST APIs."],
    ["CO5 (Software Development)", "PO1, PO3, PO5, PO12 ; PSO1, PSO2, PSO3, PSO4", "Hands-on implementation of PyTorch 2.5D pipeline, SimpleITK volume readers, and CUDA GPU execution."],
    ["CO6 (Verification & Validation)", "PO2, PO4, PO5, PO10, PO12 ; PSO1, PSO2, PSO4", "Validation via multi-metric confusion matrices, ROC analysis, and biological Grad-CAM attribution scoring."]
]

t_str = doc.add_table(rows=len(strong_links_data), cols=3)
t_str.alignment = WD_TABLE_ALIGNMENT.CENTER
for r_idx, row in enumerate(strong_links_data):
    for c_idx, val in enumerate(row):
        cell = t_str.cell(r_idx, c_idx)
        cell.text = val
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.runs[0]
        r.font.size = Pt(8.5)
        if r_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "CBD5E1")
        elif c_idx == 0:
            r.font.bold = True
            set_cell_shading(cell, "F1F5F9")
        set_cell_margins(cell, top=40, bottom=40, left=60, right=60)
set_table_borders(t_str)

output_path = r"d:\SEM5_EDI\NeuroLens_AI_SDG_PO_PSO_Mapping.docx"
doc.save(output_path)
print(f"Successfully generated standalone DOCX mapping file at: {output_path}")

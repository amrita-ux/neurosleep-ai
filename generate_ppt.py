import collections 
import collections.abc
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor

# Initialize Presentation
prs = Presentation()
prs.slide_width = Inches(13.33)  # Widescreen 16:9
prs.slide_height = Inches(7.5)

# Styling Constants
NAVY = RGBColor(12, 74, 110)      # #0c4a6e - Primary
TEAL = RGBColor(20, 184, 166)     # #14b8a6 - Accent
DARK_GRAY = RGBColor(51, 65, 85)  # #334155 - Body Text
LIGHT_GRAY = RGBColor(248, 250, 252) # #f8fafc - Backgrounds

def apply_text_styling(run, font_name="Arial", size_pt=14, bold=False, italic=False, color_rgb=DARK_GRAY):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color_rgb

def add_header(slide, title_text):
    # Header background band
    left = top = Inches(0)
    width = Inches(13.33)
    height = Inches(1.1)
    shape = slide.shapes.add_shape(
        1, left, top, width, height # 1 represents rectangle
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = NAVY
    shape.line.fill.background()
    
    # Title Text
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.15), Inches(12.33), Inches(0.8))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.alignment = PP_ALIGN.LEFT
    run = p.runs[0]
    apply_text_styling(run, font_name="Arial", size_pt=28, bold=True, color_rgb=RGBColor(255, 255, 255))

# ----------------- SLIDE 1: TITLE SLIDE -----------------
slide_layout = prs.slide_layouts[6] # Blank layout
slide = prs.slides.add_slide(slide_layout)

# Background Band
bg = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.33), Inches(7.5))
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()

# Title text box
txBox = slide.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(11.33), Inches(3.5))
tf = txBox.text_frame
tf.word_wrap = True

p1 = tf.paragraphs[0]
p1.text = "NEUROSLEEP AI"
p1.space_after = Pt(10)
run1 = p1.runs[0]
apply_text_styling(run1, font_name="Arial", size_pt=54, bold=True, color_rgb=TEAL)

p2 = tf.add_paragraph()
p2.text = "A Tri-Modal Sleep Staging Framework Combining EEG, ECG, and EOG"
p2.space_after = Pt(30)
run2 = p2.runs[0]
apply_text_styling(run2, font_name="Arial", size_pt=24, bold=False, color_rgb=RGBColor(255, 255, 255))

p3 = tf.add_paragraph()
p3.text = "Internship Project & Research Presentation"
run3 = p3.runs[0]
apply_text_styling(run3, font_name="Arial", size_pt=16, italic=True, color_rgb=RGBColor(200, 200, 200))


# ----------------- SLIDE 2: CLINICAL CHALLENGE -----------------
slide = prs.slides.add_slide(slide_layout)
add_header(slide, "The Clinical Challenge in Sleep Medicine")

txBox = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.33), Inches(5.0))
tf = txBox.text_frame
tf.word_wrap = True

bullets = [
    ("Manual Scoring Bottleneck", "Polysomnography (PSG) visual scoring takes sleep experts 2-3 hours per patient. It is highly labor-intensive, costly, and subject to observer bias."),
    ("Deep Learning Limitations", "Modern deep learning models achieve high accuracy but act as 'black boxes' lacking clinical interpretability. Their high CPU/GPU footprint makes them unsuitable for battery-operated wearables."),
    ("Multimodal Opportunity", "Brain activity (EEG) is robust for wakefulness, while autonomic dynamics (ECG/HRV) reflect deep sleep states. Combining them optimizes staging, but REM sleep remains a challenge.")
]

for title, desc in bullets:
    p = tf.add_paragraph()
    p.space_after = Pt(20)
    
    run_title = p.add_run()
    run_title.text = f"•  {title}: "
    apply_text_styling(run_title, size_pt=18, bold=True, color_rgb=NAVY)
    
    run_desc = p.add_run()
    run_desc.text = desc
    apply_text_styling(run_desc, size_pt=16, color_rgb=DARK_GRAY)


# ----------------- SLIDE 3: TRI-MODAL FRAMEWORK -----------------
slide = prs.slides.add_slide(slide_layout)
add_header(slide, "Proposed Solution: Tri-Modal Sleep Staging")

txBox = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.33), Inches(5.0))
tf = txBox.text_frame
tf.word_wrap = True

p_intro = tf.paragraphs[0]
p_intro.text = "Integrating three physiological modalities to align directly with clinical markers:"
p_intro.space_after = Pt(24)
apply_text_styling(p_intro.runs[0], size_pt=18, italic=True)

mods = [
    ("EEG (Cortical Waves)", "Monitors brainwave frequencies. Crucial for Delta waves (Deep N3 sleep) and Alpha waves (Wakefulness)."),
    ("ECG (Cardiac HRV)", "Captures heart rate variability regulated by the autonomic nervous system. Excellent indicator of N3 and autonomic shifts."),
    ("EOG (Ocular Dynamics)", "Tracks eye movements (LOC and ROC). Our key novelty utilizes out-of-phase correlation to isolate REM sleep.")
]

for title, desc in mods:
    p = tf.add_paragraph()
    p.space_after = Pt(16)
    
    run_title = p.add_run()
    run_title.text = f"✔  {title} — "
    apply_text_styling(run_title, size_pt=18, bold=True, color_rgb=TEAL)
    
    run_desc = p.add_run()
    run_desc.text = desc
    apply_text_styling(run_desc, size_pt=16, color_rgb=DARK_GRAY)


# ----------------- SLIDE 4: SIGNAL PREPROCESSING -----------------
slide = prs.slides.add_slide(slide_layout)
add_header(slide, "Signal Preprocessing & Cleaning Pipeline")

txBox = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.33), Inches(5.0))
tf = txBox.text_frame
tf.word_wrap = True

steps = [
    ("EEG Filtering", "Butterworth bandpass filter between 0.5 and 40 Hz to remove high-frequency muscle artifacts and baseline wander."),
    ("EOG Filtering", "LOC-A2 and ROC-A1 channels filtered between 0.5 and 15 Hz to isolate ocular shifts."),
    ("ECG Peak Detection", "R-peaks detected using NeuroKit2. RR intervals calculated and cleaned of outliers (extrasystoles or noise) using a 21-point moving median window."),
    ("Expert Consensus Alignment", "Only epochs where two clinical scorers are in 100% agreement are selected, establishing a gold-standard ground truth.")
]

for title, desc in steps:
    p = tf.add_paragraph()
    p.space_after = Pt(16)
    
    run_title = p.add_run()
    run_title.text = f"➤  {title}: "
    apply_text_styling(run_title, size_pt=16, bold=True, color_rgb=NAVY)
    
    run_desc = p.add_run()
    run_desc.text = desc
    apply_text_styling(run_desc, size_pt=15, color_rgb=DARK_GRAY)


# ----------------- SLIDE 5: FEATURE ENGINEERING -----------------
slide = prs.slides.add_slide(slide_layout)
add_header(slide, "50-Feature Engineering Suite")

txBox = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.33), Inches(5.0))
tf = txBox.text_frame
tf.word_wrap = True

feats = [
    ("EEG (24 Features)", "Multiscale Entropy (MSE) area in Delta (0.5-4 Hz) and Alpha (8-13 Hz) bands across 6 channels. Envelope power of Delta/Alpha-peaking Intrinsic Mode Functions (IMFs) from Empirical Mode Decomposition (EMD)."),
    ("ECG (16 Features)", "Time-Domain HRV (HR, SDNN, RMSSD, Poincaré SD1/SD2). Frequency-Domain power (ULF, VLF, LF, HF power via cubic spline interpolation). Multiscale Entropy (MSE) of RR intervals (scales 1-20)."),
    ("EOG (10 Features - NOVELTY)", "Signal variance and Mean Absolute Amplitude (LOC/ROC). Spectral power in slow (0.5-2 Hz) and fast (2-10 Hz) bands. Out-of-phase LOC/ROC correlation coefficient. Sample Entropy.")
]

for title, desc in feats:
    p = tf.add_paragraph()
    p.space_after = Pt(20)
    
    run_title = p.add_run()
    run_title.text = f"{title}\n"
    apply_text_styling(run_title, size_pt=18, bold=True, color_rgb=NAVY)
    
    run_desc = p.add_run()
    run_desc.text = desc
    apply_text_styling(run_desc, size_pt=15, color_rgb=DARK_GRAY)


# ----------------- SLIDE 6: FEATURE SELECTION & PCA -----------------
slide = prs.slides.add_slide(slide_layout)
add_header(slide, "Feature Selection (mRMR) & PCA Compression")

txBox = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.33), Inches(5.0))
tf = txBox.text_frame
tf.word_wrap = True

p1 = tf.paragraphs[0]
p1.text = "■  mRMR (minimum Redundancy Maximum Relevance) Selection:"
p1.space_after = Pt(6)
apply_text_styling(p1.runs[0], size_pt=18, bold=True, color_rgb=NAVY)

p2 = tf.add_paragraph()
p2.text = "Filters the 50 features down to the top 25, maximizing correlation with the sleep stage labels while eliminating redundant co-linear features (like overlapping EEG channels)."
p2.space_after = Pt(20)
apply_text_styling(p2.runs[0], size_pt=15, color_rgb=DARK_GRAY)

p3 = tf.add_paragraph()
p3.text = "■  Principal Component Analysis (PCA) Compression:"
p3.space_after = Pt(6)
apply_text_styling(p3.runs[0], size_pt=18, bold=True, color_rgb=NAVY)

p4 = tf.add_paragraph()
p4.text = "Applies orthogonal projections on the top 25 features to compress the dimension to 22 principal components while retaining 99% of the variance (original information). This speeds up training and avoids model overfitting."
p4.space_after = Pt(20)
apply_text_styling(p4.runs[0], size_pt=15, color_rgb=DARK_GRAY)


# ----------------- SLIDE 7: RESULTS TABLE -----------------
slide = prs.slides.add_slide(slide_layout)
add_header(slide, "Classification Performance (ISRUC-S3)")

# Add table
rows = 5
cols = 4
left = Inches(1.5)
top = Inches(2.2)
width = Inches(10.33)
height = Inches(3.5)

table_shape = slide.shapes.add_table(rows, cols, left, top, width, height)
table = table_shape.table

# Set Column Widths
table.columns[0].width = Inches(3.0)
table.columns[1].width = Inches(2.4)
table.columns[2].width = Inches(2.4)
table.columns[3].width = Inches(2.53)

headers = ["Classifier", "Paper Accuracy", "Our Accuracy (Random CV)", "Difference"]
data = [
    ["Support Vector Machine (SVM)", "84.30%", "80.87%", "-3.43%"],
    ["Random Forest (RF)", "83.10%", "79.96%", "-3.14%"],
    ["k-Nearest Neighbors (k-NN)", "80.30%", "78.49%", "-1.81%"],
    ["Linear Discriminant Analysis", "76.10%", "69.55%", "-6.55%"]
]

# Write headers
for col_idx, text in enumerate(headers):
    cell = table.cell(0, col_idx)
    cell.fill.solid()
    cell.fill.fore_color.rgb = NAVY
    p = cell.text_frame.paragraphs[0]
    p.text = text
    p.alignment = PP_ALIGN.CENTER
    apply_text_styling(p.runs[0], size_pt=14, bold=True, color_rgb=RGBColor(255,255,255))

# Write data
for row_idx, row_data in enumerate(data):
    for col_idx, val in enumerate(row_data):
        cell = table.cell(row_idx + 1, col_idx)
        cell.fill.solid()
        if (row_idx + 1) % 2 == 0:
            cell.fill.fore_color.rgb = RGBColor(240, 245, 250)
        else:
            cell.fill.fore_color.rgb = RGBColor(255, 255, 255)
        p = cell.text_frame.paragraphs[0]
        p.text = val
        p.alignment = PP_ALIGN.CENTER if col_idx > 0 else PP_ALIGN.LEFT
        apply_text_styling(p.runs[0], size_pt=13, bold=(col_idx==0), color_rgb=DARK_GRAY)


# ----------------- SLIDE 8: KEY NOVELTY -----------------
slide = prs.slides.add_slide(slide_layout)
add_header(slide, "Key Novelty: EOG for REM Sleep Isolation")

txBox = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.33), Inches(5.0))
tf = txBox.text_frame
tf.word_wrap = True

pts = [
    ("EOG Out-of-Phase Correlation (`eog_corr`)", "Left and Right eye EOG channels track opposing directions (out-of-phase) during rapid saccades. Calculating their correlation coefficient ($r$) yields a strongly negative value during REM sleep."),
    ("Ranked 2nd in Importance", "In the mRMR feature selection, the `eog_corr` feature was selected as the 2nd most important feature overall out of 50, surpassing almost all EEG frequency band powers."),
    ("Generalization Capacity", "Adding EOG features resolved confusion between Wakefulness and REM (which share similar high-frequency EEG patterns), directly improving REM stage F1-classification score to 67% in subject-independent tests.")
]

for title, desc in pts:
    p = tf.add_paragraph()
    p.space_after = Pt(20)
    
    run_title = p.add_run()
    run_title.text = f"★  {title}: "
    apply_text_styling(run_title, size_pt=18, bold=True, color_rgb=TEAL)
    
    run_desc = p.add_run()
    run_desc.text = f"\n{desc}"
    apply_text_styling(run_desc, size_pt=15, color_rgb=DARK_GRAY)


# ----------------- SLIDE 9: WEB PLATFORM -----------------
slide = prs.slides.add_slide(slide_layout)
add_header(slide, "NeuroSleep AI: Clinical Software Interface")

txBox = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.33), Inches(5.0))
tf = txBox.text_frame
tf.word_wrap = True

features = [
    ("FastAPI Backend Server", "Loads the trained Standardizer, PCA, and SVM. Exposes APIs to stream raw waveforms and run classifier models in real-time."),
    ("Clinical Frontend UI", "Features modern dark/light mode toggle, patient database tables, and research workspace to view diagnostic audits."),
    ("Real-Time Signal Viewer", "Streams real patient brain and heart waves (Subject 1 EDF) live onto canvas waveform monitors."),
    ("Interactive Diagnostics", "Supports drag-and-drop of CSV features or raw files, dynamically drawing predicted sleep hypnograms and confidence gauges.")
]

for title, desc in features:
    p = tf.add_paragraph()
    p.space_after = Pt(14)
    
    run_title = p.add_run()
    run_title.text = f"▪  {title}: "
    apply_text_styling(run_title, size_pt=16, bold=True, color_rgb=NAVY)
    
    run_desc = p.add_run()
    run_desc.text = desc
    apply_text_styling(run_desc, size_pt=15, color_rgb=DARK_GRAY)


# ----------------- SLIDE 10: CONCLUSION -----------------
slide = prs.slides.add_slide(slide_layout)
add_header(slide, "Conclusion & Future Directions")

txBox = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.33), Inches(5.0))
tf = txBox.text_frame
tf.word_wrap = True

concs = [
    ("Rigorous Benchmarking", "Verified the SVM classifier within 3.5% of the paper's target under random 10-fold CV (80.87% accuracy). Introduced subject-independent LOSO validation (73.93% accuracy) to prove real-world clinical safety."),
    ("Interpretability", "Avoided black-box models. All 50 features correspond to distinct physiological properties (Delta/Alpha EEG power, HRV, EOG saccades) that physicians can trace."),
    ("Wearable Device Ready", "The lightweight, low-compute pipeline can be compiled on microcontrollers for consumer sleep rings, headbands, or smart beds for continuous home sleep monitoring.")
]

for title, desc in concs:
    p = tf.add_paragraph()
    p.space_after = Pt(18)
    
    run_title = p.add_run()
    run_title.text = f"✔  {title}: "
    apply_text_styling(run_title, size_pt=18, bold=True, color_rgb=TEAL)
    
    run_desc = p.add_run()
    run_desc.text = f"\n{desc}"
    apply_text_styling(run_desc, size_pt=15, color_rgb=DARK_GRAY)


# Save Presentation
ppt_path = r"C:\EEG\sleep_staging_presentation.pptx"
prs.save(ppt_path)
print(f"PowerPoint Presentation saved successfully to: {ppt_path}")

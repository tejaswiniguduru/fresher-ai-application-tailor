from io import BytesIO
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from google.genai.errors import APIError
from pydantic import BaseModel
from pypdf import PdfReader
from tailor_engine import LocationNotSupportedError, TailoredResumeContent, tailor_application

app = FastAPI(title="Fresher AI Application Tailor")

TEMPLATE_PATH = Path(__file__).parent / "templates" / "index.html"

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


class TailorRequest(BaseModel):
    base_resume: str
    job_description: str
    target_company: str = "Target Company"


def _extract_pdf_text(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def _extract_docx_text(data: bytes) -> str:
    doc = Document(BytesIO(data))
    lines: list[str] = []
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt:
            lines.append(txt)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _add_bottom_border(paragraph, color_hex: str = "CBD5E1") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), color_hex)
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def _build_resume_docx(resume: TailoredResumeContent) -> BytesIO:
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.6)
        section.bottom_margin = Inches(0.6)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Candidate Name
    name_p = doc.add_paragraph()
    name_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    name_p.paragraph_format.space_before = Pt(0)
    name_p.paragraph_format.space_after = Pt(2)
    name_run = name_p.add_run(resume.full_name.strip())
    name_run.bold = True
    name_run.font.name = "Calibri"
    name_run.font.size = Pt(18)
    name_run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    # Contact Line
    contact_p = doc.add_paragraph()
    contact_p.paragraph_format.space_before = Pt(0)
    contact_p.paragraph_format.space_after = Pt(8)
    contact_run = contact_p.add_run(resume.contact_line.strip())
    contact_run.font.name = "Calibri"
    contact_run.font.size = Pt(9.5)
    contact_run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    def add_section_header(title: str) -> None:
        h_p = doc.add_paragraph()
        h_p.paragraph_format.space_before = Pt(9)
        h_p.paragraph_format.space_after = Pt(4)
        h_p.paragraph_format.keep_with_next = True
        h_run = h_p.add_run(title.upper())
        h_run.bold = True
        h_run.font.name = "Calibri"
        h_run.font.size = Pt(10.5)
        h_run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        _add_bottom_border(h_p)

    def add_bullets(items: list[str]) -> None:
        for item in items:
            cleaned = (item or "").strip()
            if not cleaned:
                continue
            b_p = doc.add_paragraph(style="List Bullet")
            b_p.paragraph_format.space_before = Pt(0)
            b_p.paragraph_format.space_after = Pt(2.5)
            b_p.paragraph_format.line_spacing = 1.15
            b_run = b_p.add_run(cleaned)
            b_run.font.name = "Calibri"
            b_run.font.size = Pt(10)
            b_run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Summary
    if resume.professional_summary.strip():
        add_section_header("Summary")
        sum_p = doc.add_paragraph()
        sum_p.paragraph_format.space_before = Pt(0)
        sum_p.paragraph_format.space_after = Pt(4)
        sum_p.paragraph_format.line_spacing = 1.15
        sum_run = sum_p.add_run(resume.professional_summary.strip())
        sum_run.font.name = "Calibri"
        sum_run.font.size = Pt(10)
        sum_run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    if resume.technical_skills:
        add_section_header("Technical Skills")
        add_bullets(resume.technical_skills)

    if resume.experience_or_training:
        add_section_header("Experience & Training")
        add_bullets(resume.experience_or_training)

    if resume.projects:
        add_section_header("Projects")
        add_bullets(resume.projects)

    if resume.education:
        add_section_header("Education")
        add_bullets(resume.education)

    if resume.certifications:
        add_section_header("Certifications & Achievements")
        add_bullets(resume.certifications)

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf


@app.get("/", response_class=HTMLResponse)
def home():
    return TEMPLATE_PATH.read_text(encoding="utf-8")


@app.post("/api/extract-resume")
async def api_extract_resume(file: UploadFile = File(...)):
    filename = (file.filename or "").lower()
    if not (filename.endswith(".pdf") or filename.endswith(".docx")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a .pdf or .docx resume.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File exceeds the 5 MB size limit.")

    try:
        if filename.endswith(".pdf"):
            extracted = _extract_pdf_text(raw_bytes)
        else:
            extracted = _extract_docx_text(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not read file: {exc}")

    if not extracted.strip():
        raise HTTPException(
            status_code=422,
            detail="No selectable text found in the file (scanned image PDFs need OCR). Paste text instead.",
        )

    return {"text": extracted, "filename": file.filename}


@app.post("/api/tailor")
def api_tailor(req: TailorRequest):
    try:
        result = tailor_application(
            base_resume=req.base_resume,
            job_description=req.job_description,
            target_company=req.target_company,
        )
        return result.model_dump()
    except LocationNotSupportedError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Gemini API location error: {exc}",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except APIError as exc:
        code = getattr(exc, "code", None)
        status_code = code if code in (400, 404, 429, 500, 503) else 500
        raise HTTPException(status_code=status_code, detail=str(exc))
    except Exception as exc:
        msg = str(exc)
        status_code = 503 if "503" in msg or "UNAVAILABLE" in msg else 500
        raise HTTPException(status_code=status_code, detail=msg)


@app.post("/api/export-docx")
def api_export_docx(resume: TailoredResumeContent):
    try:
        docx_stream = _build_resume_docx(resume)
        safe_name = "_".join(resume.full_name.strip().split()) or "Tailored"
        safe_name = "".join(ch for ch in safe_name if ch.isalnum() or ch in ("_", "-"))
        filename = f"{safe_name}_Resume.docx"
        return StreamingResponse(
            docx_stream,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not generate DOCX: {exc}")
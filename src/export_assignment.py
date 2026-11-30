from datetime import date
from pathlib import Path
import os
import re
from xml.sax.saxutils import escape

from docx import Document
from docx.shared import Inches, Pt

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
)


# Project root (folder above src/), independent of where the app is launched.
# ASSIGNMENT_OUTPUT_DIR can override it (used by the tests for isolation).
PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(os.getenv("ASSIGNMENT_OUTPUT_DIR", PROJECT_DIR / "output"))

# Locale par depend na kare, is liye fixed English month names
MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def format_deadline(deadline):
    """'2026-12-01' ko '1 December 2026' banao. Ghalat format ho to text waisa hi rakho."""

    if not deadline or not str(deadline).strip():
        return None

    text = str(deadline).strip()

    try:
        d = date.fromisoformat(text)
    except ValueError:
        return text

    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def add_deadline_line(draft, deadline):
    """Title (# heading) ke neeche, warna sab se upar, deadline line add karo."""

    formatted = format_deadline(deadline)

    if formatted is None:
        return draft

    deadline_line = f"Submission deadline: {formatted}"
    lines = draft.splitlines()

    for i, line in enumerate(lines):
        if line.strip():
            if re.match(r"^#\s+", line.strip()):
                return "\n".join(lines[: i + 1] + ["", deadline_line, ""] + lines[i + 1 :])
            break

    return "\n".join([deadline_line, ""] + lines)


def add_word_runs(paragraph, text):
    """Markdown bold, italic aur inline code ko Word formatting mein badlo."""

    parts = re.split(r"(\*\*.*?\*\*|\*.*?\*|`.*?`)", text)

    for part in parts:
        if not part:
            continue

        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True

        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            run.italic = True

        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Courier New"

        else:
            paragraph.add_run(part)


def export_to_docx(draft, file_path, deadline=None):
    """Markdown draft ko Word document mein convert karo."""

    draft = add_deadline_line(draft, deadline)

    document = Document()

    section = document.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    document.styles["Normal"].font.name = "Arial"
    document.styles["Normal"].font.size = Pt(11)

    for line in draft.splitlines():
        line = line.strip()

        if not line:
            continue

        # Headings: #, ##, ###
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)

        if heading:
            level = min(len(heading.group(1)), 3)
            document.add_heading(heading.group(2), level=level)
            continue

        # Bullet points
        if re.match(r"^[-*]\s+", line):
            content = re.sub(r"^[-*]\s+", "", line)
            paragraph = document.add_paragraph(style="List Bullet")
            add_word_runs(paragraph, content)
            continue

        # Numbered list
        if re.match(r"^\d+[.)]\s+", line):
            content = re.sub(r"^\d+[.)]\s+", "", line)
            paragraph = document.add_paragraph(style="List Number")
            add_word_runs(paragraph, content)
            continue

        # Normal paragraph
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(6)
        add_word_runs(paragraph, line)

    document.save(str(file_path))


def markdown_to_pdf_text(text):
    """Basic Markdown formatting ko PDF markup mein badlo."""

    text = escape(text)

    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`(.+?)`", r'<font name="Courier">\1</font>', text)

    return text


def export_to_pdf(draft, file_path, deadline=None):
    """Markdown draft ko formatted PDF mein convert karo."""

    draft = add_deadline_line(draft, deadline)

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="AssignmentTitle",
            parent=styles["Title"],
            fontSize=18,
            leading=23,
            alignment=TA_CENTER,
            spaceAfter=18,
        )
    )

    styles.add(
        ParagraphStyle(
            name="AssignmentHeading",
            parent=styles["Heading1"],
            fontSize=15,
            leading=19,
            spaceBefore=12,
            spaceAfter=8,
            keepWithNext=True,
        )
    )

    styles.add(
        ParagraphStyle(
            name="AssignmentSubheading",
            parent=styles["Heading2"],
            fontSize=12,
            leading=16,
            spaceBefore=9,
            spaceAfter=5,
            keepWithNext=True,
        )
    )

    styles.add(
        ParagraphStyle(
            name="AssignmentBody",
            parent=styles["BodyText"],
            fontSize=10.5,
            leading=15,
            spaceAfter=7,
        )
    )

    story = []

    for line in draft.strip().splitlines():
        line = line.strip()

        if not line:
            story.append(Spacer(1, 5))
            continue

        heading = re.match(r"^(#{1,6})\s+(.+)$", line)

        if heading:
            level = len(heading.group(1))
            content = markdown_to_pdf_text(heading.group(2))

            if level == 1:
                style = styles["AssignmentTitle"]
            elif level == 2:
                style = styles["AssignmentHeading"]
            else:
                style = styles["AssignmentSubheading"]

            story.append(Paragraph(content, style))
            continue

        if re.match(r"^[-*]\s+", line):
            content = re.sub(r"^[-*]\s+", "", line)
            story.append(
                Paragraph(
                    "&#8226; " + markdown_to_pdf_text(content),
                    styles["AssignmentBody"],
                )
            )
            continue

        numbered = re.match(r"^(\d+)[.)]\s+(.+)$", line)

        if numbered:
            number = numbered.group(1)
            content = markdown_to_pdf_text(numbered.group(2))
            story.append(
                Paragraph(
                    f"{number}. {content}",
                    styles["AssignmentBody"],
                )
            )
            continue

        story.append(
            Paragraph(
                markdown_to_pdf_text(line),
                styles["AssignmentBody"],
            )
        )

    pdf = SimpleDocTemplate(
        str(file_path),
        pagesize=A4,
        leftMargin=55,
        rightMargin=55,
        topMargin=55,
        bottomMargin=55,
        title="Final Assignment",
    )

    pdf.build(story)


def create_unique_filename(topic):
    """Unique filename generate karo"""
    # Topic ko safe filename mein convert karo
    safe_name = re.sub(r'[<>:"/\\|?*]', "", topic)
    safe_name = re.sub(r"\s+", "_", safe_name.strip())
    safe_name = safe_name.strip("._")[:80]

    if not safe_name:
        safe_name = "assignment"

    base_path = OUTPUT_DIR / safe_name

    counter = 1

    while (
        base_path.with_suffix(".docx").exists()
        or base_path.with_suffix(".pdf").exists()
    ):
        base_path = OUTPUT_DIR / f"{safe_name}_{counter}"
        counter += 1

    return base_path


def export_assignment(draft, topic, deadline=None):
    """Approved assignment ko DOCX aur PDF mein save karo."""

    if not isinstance(draft, str) or not draft.strip():
        raise ValueError("Assignment draft empty hai. Export nahi ho sakta.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base_path = create_unique_filename(topic)

    docx_path = base_path.with_suffix(".docx")
    pdf_path = base_path.with_suffix(".pdf")

    # DOCX export
    try:
        export_to_docx(draft, docx_path, deadline=deadline)
        print("DOCX export successful!")

    except Exception as e:
        raise RuntimeError(f"DOCX export failed: {e}")

    # PDF export
    try:
        export_to_pdf(draft, pdf_path, deadline=deadline)
        print("PDF export successful!")

    except Exception as e:
        print(f"PDF export failed: {e}")
        pdf_path = None

    # Step 3: Verify DOCX
    if not docx_path.exists() or docx_path.stat().st_size == 0:
        raise RuntimeError("DOCX file missing ya empty hai.")

    print("DOCX verification successful!")

    # Step 4: Verify PDF (if generated)
    if pdf_path is not None:
        if not pdf_path.exists() or pdf_path.stat().st_size == 0:
            print("PDF verification failed!")
            pdf_path = None
        else:
            print("PDF verification successful!")

    print("\nAssignment export successful!")
    print("Word file:", docx_path.resolve())

    if pdf_path is not None:
        print("PDF file:", pdf_path.resolve())
    else:
        print("PDF file: Not generated")

    return docx_path, pdf_path

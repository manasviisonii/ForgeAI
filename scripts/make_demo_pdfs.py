"""Render the PDF demo documents from committed text sources (ReportLab).
Usage: python scripts/make_demo_pdfs.py"""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent

HYBRID = """Hybrid Work and Remote Working Policy
## Eligibility
Employees who have completed 6 months of service are eligible for hybrid work. Employees on probation must work from the office 5 days per week.
## Office Attendance
Hybrid employees must attend the office at least 3 days per week. Tuesday and Thursday are core collaboration days when all teams must be on site.
## Requesting Remote Work
Work-from-home arrangements require written approval from the line manager. Working from outside the home country is limited to 20 working days per calendar year and requires approval from HR at least 30 calendar days in advance. Annual leave approval does not imply approval to work remotely abroad.
## Equipment and Allowance
Hybrid employees receive a monthly home-office allowance of $40. A one-time equipment budget of $300 may be claimed within the first month of an approved hybrid arrangement. Company laptops must use full-disk encryption, and a VPN is required for all access to internal systems from outside the office.
## Working Hours and Overtime
Core working hours are 10:00 to 16:00 local time. Overtime must be pre-approved by the line manager. Approved overtime is compensated with time off in lieu at 1.5 hours for every hour worked.
## Data Security
Confidential company documents must not be stored on personal devices. Security incidents must be reported to the IT service desk within 4 hours of discovery."""

SUPPLIER = Path(ROOT / "scripts/supplier_terms_source.txt").read_text()


def render(text: str, out: Path):
    styles = getSampleStyleSheet()
    story = []
    lines = [l for l in text.split("\n")]
    first = True
    # blank-line separated paragraphs; headings are short single lines
    blocks = [b.strip() for b in text.replace("\n## ", "\n\n").split("\n\n") if b.strip()]
    for i, b in enumerate(blocks):
        b = b.replace("&", "&amp;").replace("<", "&lt;")
        if "\n" not in b and len(b.split()) <= 9 and not b.endswith("."):
            story.append(Paragraph(b, styles["Title"] if i == 0 else styles["Heading2"]))
        else:
            for ln in b.split("\n"):
                story.append(Paragraph(ln, styles["BodyText"]))
                story.append(Spacer(1, 6))
    out.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(out), pagesize=A4, title=out.stem).build(story)
    print("wrote", out)


def split_sections(text: str):
    # supplier source uses plain headings separated by blank lines; ensure heading/paragraph separation
    return text


if __name__ == "__main__":
    render(HYBRID, ROOT / "demos/hr_policy/docs/hybrid_work_policy.pdf")
    # supplier terms: headings are single lines followed by a paragraph line
    out_lines = []
    for ln in SUPPLIER.split("\n"):
        out_lines.append(ln)
        if ln and len(ln.split()) <= 9 and not ln.endswith("."):
            out_lines.append("")
    render("\n".join(out_lines).replace("\n\n\n", "\n\n"), ROOT / "demos/maritime_procurement/docs/supplier_terms_agreement.pdf")

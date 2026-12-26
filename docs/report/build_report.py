"""Build the D2 report PDF: report.html + the architecture SVG -> PDF through headless Edge/Chrome.

Run:  python docs/report/build_report.py [out.pdf]      (default: submission/MP2_V5_2025paml613_report.pdf)
The diagram is embedded as SVG (vector, zoomable). Rebuild the diagram first if it changed:
      python docs/diagram/build_drawio_architecture.py docs/diagram/FormBuddy_architecture
"""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "report" / "report.html"
SVG = ROOT / "docs" / "diagram" / "FormBuddy_architecture.svg"
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "submission" / "MP2_V5_2025paml613_report.pdf"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", "google-chrome", "chromium"]


def main():
    """Fill the SVG into the template, write build/report_full.html, print it to PDF."""
    html = SRC.read_text(encoding="utf-8").replace("{{ARCH_SVG}}", SVG.read_text(encoding="utf-8"))
    tmp = ROOT / "docs" / "report" / "build"
    tmp.mkdir(exist_ok=True)
    full = tmp / "report_full.html"
    full.write_text(html, encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    for b in BROWSERS:
        if pathlib.Path(b).exists() or "\\" not in b:
            try:
                subprocess.run([b, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmp / 'profile'}",
                                f"--print-to-pdf={OUT}", full.as_uri()], check=True, timeout=120)
                break
            except (FileNotFoundError, subprocess.CalledProcessError):
                continue
    for _ in range(120):  # Edge's launcher returns before the PDF is written
        if OUT.exists() and OUT.stat().st_size > 0:
            time.sleep(1)
            break
        time.sleep(0.5)
    data = OUT.read_bytes()
    print(OUT, f"{len(data) // 1024} KB, pages:", data.count(b"/Type /Page") - data.count(b"/Type /Pages"))


if __name__ == "__main__":
    main()

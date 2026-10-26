"""Native AI export through the user's installed Windows Adobe Illustrator."""
from pathlib import Path
import base64
import json
import os
import subprocess
import sys
import tempfile
from string import Template
import xml.etree.ElementTree as ET


def require_illustrator():
    """Check registration without launching Illustrator during normal exports."""
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, r"Illustrator.Application\CLSID"):
                return
        except OSError:
            pass
    raise OSError("Native AI export requires Adobe Illustrator installed on Windows. "
                  "Save SVG instead, or install Illustrator and try again.")


def _conversion_script(source, destination):
    root = ET.parse(source).getroot()
    text_count = len(root.findall(".//{http://www.w3.org/2000/svg}text"))
    _, _, width, height = map(float, root.attrib["viewBox"].split())
    return Template("""(function () {
    var previous = app.documents.length ? app.activeDocument : null;
    var interaction = app.userInteractionLevel;
    var doc = null;
    function textContents(document) {
        var values = [];
        for (var i = 0; i < document.textFrames.length; i++)
            values.push(document.textFrames[i].contents);
        values.sort();
        return values.join('\\u0000');
    }
    function checkSize(document) {
        if (Math.abs(document.width - $WIDTH) > 0.1 || Math.abs(document.height - $HEIGHT) > 0.1)
            throw new Error('Illustrator changed the exported page dimensions.');
    }
    try {
        app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
        doc = app.open(new File($SOURCE), DocumentColorSpace.RGB);
        checkSize(doc);
        if (doc.textFrames.length < $TEXT_COUNT)
            throw new Error('Illustrator did not retain all SVG labels as editable text.');
        var count = doc.textFrames.length;
        var contents = textContents(doc);
        var options = new IllustratorSaveOptions();
        options.pdfCompatible = true;
        options.compressed = true;
        options.embedLinkedFiles = true;
        doc.saveAs(new File($DESTINATION), options);
        doc.close(SaveOptions.DONOTSAVECHANGES);
        doc = null;
        doc = app.open(new File($DESTINATION));
        checkSize(doc);
        if (doc.textFrames.length != count || textContents(doc) != contents)
            throw new Error('The saved AI file did not preserve editable text.');
        return 'SIPPYLAB_AI_OK';
    } finally {
        try {
            if (doc) doc.close(SaveOptions.DONOTSAVECHANGES);
        } finally {
            app.userInteractionLevel = interaction;
            if (previous) previous.activate();
        }
    }
})()""").substitute(WIDTH=repr(width), HEIGHT=repr(height), TEXT_COUNT=str(text_count),
                   SOURCE=json.dumps(str(Path(source).resolve())),
                   DESTINATION=json.dumps(str(Path(destination).resolve())))


def _run_script(script_path):
    # Keep file paths out of shell source. Windows PowerShell supplies COM without
    # adding pywin32 to the analysis environment or importing it on other systems.
    command = """$ErrorActionPreference = 'Stop'
$OutputEncoding = [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
try {
    try { $illustratorApp = [Runtime.InteropServices.Marshal]::GetActiveObject('Illustrator.Application') }
    catch { $illustratorApp = New-Object -ComObject Illustrator.Application }
    $answer = $illustratorApp.DoJavaScriptFile($env:SIPPYLAB_AI_SCRIPT)
    Write-Output $answer
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
"""
    encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
    executable = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        result = subprocess.run(
            [str(executable), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            env=dict(os.environ, SIPPYLAB_AI_SCRIPT=str(script_path)),
            capture_output=True, encoding="utf-8", errors="replace", timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as error:
        raise OSError("Illustrator did not finish AI export within two minutes. "
                      "Check Illustrator for a dialog and retry; the destination was not replaced.") from error
    if result.returncode or "SIPPYLAB_AI_OK" not in result.stdout:
        detail = (result.stderr or result.stdout).strip()
        raise OSError("Illustrator could not save the AI figure. Open Illustrator, finish any "
                      "dialogs and retry. " + detail[:1500])


def save_ai_figure(fig, destination, dpi=None):
    """Stage, save and reopen a genuine AI file before replacing the destination."""
    from .infusion_figure_layout import save_exact_figure
    require_illustrator()
    destination = Path(destination)
    # Staging beside the destination keeps the final replacement on one volume.
    with tempfile.TemporaryDirectory(prefix=".infusion_ai_", dir=destination.parent,
                                     ignore_cleanup_errors=True) as temporary:
        folder = Path(temporary)
        source, output = folder / "figure.svg", folder / "figure.ai"
        save_exact_figure(fig, source, dpi)
        script = folder / "save.jsx"
        script.write_text(_conversion_script(source, output), encoding="utf-8")
        _run_script(script)
        if not output.is_file():
            raise OSError("Illustrator did not create an AI file; the destination was not replaced.")
        with output.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise OSError("Illustrator did not produce the requested PDF-compatible AI file.")
        os.replace(output, destination)

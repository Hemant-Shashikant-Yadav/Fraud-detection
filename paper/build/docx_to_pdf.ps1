# Convert a .docx to PDF with Microsoft Word (fields updated first).
# Usage: powershell -ExecutionPolicy Bypass -File paper\build\docx_to_pdf.ps1 <in.docx> <out.pdf>
param([string]$InPath, [string]$OutPath)
$in = [string](Resolve-Path $InPath).Path
$out = [System.IO.Path]::GetFullPath($OutPath)
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
    $d = $w.Documents.Open($in, $false, $true)
    $d.Fields.Update() | Out-Null
    $d.Repaginate()
    $pages = $d.ComputeStatistics(2)
    $d.ExportAsFixedFormat($out, 17)
    $d.Close(0)
    Write-Output "pages=$pages pdf=$out"
} finally {
    $w.Quit()
}

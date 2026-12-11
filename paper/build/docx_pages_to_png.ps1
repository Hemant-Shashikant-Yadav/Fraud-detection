# Render every page of a .docx to PNG with Microsoft Word (page EMF -> PNG via System.Drawing).
# Usage: powershell -ExecutionPolicy Bypass -File paper\build\docx_pages_to_png.ps1 <in.docx> <out_dir> [dpi]
param([string]$InPath, [string]$OutDir, [int]$Dpi = 110)
Add-Type -AssemblyName System.Drawing
$in = [string](Resolve-Path $InPath).Path
New-Item -ItemType Directory -Force $OutDir | Out-Null
$outFull = [string](Resolve-Path $OutDir).Path
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
    $d = $w.Documents.Open($in, $false, $true)
    $d.Repaginate()
    $win = $d.ActiveWindow
    $win.View.Type = 3   # print layout
    $pane = $win.Panes.Item(1)
    $n = $pane.Pages.Count
    for ($i = 1; $i -le $n; $i++) {
        $bits = $pane.Pages.Item($i).EnhMetaFileBits
        $ms = New-Object System.IO.MemoryStream(, [byte[]]$bits)
        $mf = New-Object System.Drawing.Imaging.Metafile($ms)
        $wpx = [int](8.27 * $Dpi); $hpx = [int](11.69 * $Dpi)
        $bmp = New-Object System.Drawing.Bitmap($wpx, $hpx)
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.Clear([System.Drawing.Color]::White)
        $g.SmoothingMode = 'HighQuality'; $g.TextRenderingHint = 'AntiAliasGridFit'
        $g.DrawImage($mf, 0, 0, $wpx, $hpx)
        $bmp.Save((Join-Path $outFull ("page{0:D2}.png" -f $i)), [System.Drawing.Imaging.ImageFormat]::Png)
        $g.Dispose(); $bmp.Dispose(); $mf.Dispose(); $ms.Dispose()
    }
    $d.Close(0)
    Write-Output "pages=$n dir=$outFull"
} finally {
    $w.Quit()
}

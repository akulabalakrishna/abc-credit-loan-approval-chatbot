$ErrorActionPreference = 'Stop'
$reportRoot = Split-Path -Parent $PSScriptRoot
$wordApp = New-Object -ComObject Word.Application
$wordApp.Visible = $false
$wordApp.DisplayAlerts = 0
try {
    $reportDoc = $wordApp.Documents.Open((Join-Path $reportRoot 'reports/report_final.docx'), $false, $true)
    $reportDoc.ExportAsFixedFormat((Join-Path $reportRoot 'reports/word_qa/report.pdf'), 17)
    $reportDoc.Close(0)
} finally { $wordApp.Quit() }

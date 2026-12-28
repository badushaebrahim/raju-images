param(
    [int]$Limit = 2
)
& "$PSScriptRoot\.venv\Scripts\python.exe" -m app.cli --limit $Limit

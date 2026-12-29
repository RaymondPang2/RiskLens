# Run DAX queries against the model open in Power BI Desktop (called by validate_dashboard.py --dax).
# Input: JSON list of {name, dax}. Output: JSON object of name -> {columns, rows}.
param([Parameter(Mandatory)][string]$QueryFile, [Parameter(Mandatory)][string]$OutFile, [string]$AdomdPath)
$ErrorActionPreference = 'Stop'

$process = @(Get-Process PBIDesktop -ErrorAction SilentlyContinue)
if ($process.Count -eq 0) { throw 'Power BI Desktop is not running. Open dashboards/powerbi/RiskLens.pbip first.' }
if (-not $AdomdPath) {
    $AdomdPath = Join-Path (Split-Path $process[0].Path) 'Microsoft.PowerBI.AdomdClient.dll'
}
# not Add-Type: it lists every type in the file and fails on optional dependencies
[void][Reflection.Assembly]::LoadFrom($AdomdPath)

# Desktop runs a private Analysis Services engine on a random local port
$engines = @(Get-CimInstance Win32_Process -Filter "Name='msmdsrv.exe'" |
    Where-Object { $process.Id -contains $_.ParentProcessId })
$connection = $null
foreach ($engine in $engines) {
    $ports = Get-NetTCPConnection -OwningProcess $engine.ProcessId -State Listen | Select-Object -Expand LocalPort -Unique
    foreach ($port in $ports) {
        $c = New-Object Microsoft.AnalysisServices.AdomdClient.AdomdConnection "Data Source=localhost:$port"
        try {
            $c.Open()
            $cmd = $c.CreateCommand(); $cmd.CommandText = "EVALUATE ROW ( ""x"", [Mature-Cohort Loans] )"
            $r = $cmd.ExecuteReader(); $r.Close(); $connection = $c; break
        } catch { $c.Dispose() }
    }
    if ($connection) { break }
}
if (-not $connection) { throw 'No open Power BI model contains the RiskLens measures. Is the data refreshed?' }

$result = [ordered]@{}
foreach ($q in (Get-Content $QueryFile -Raw -Encoding UTF8 | ConvertFrom-Json)) {
    $cmd = $connection.CreateCommand(); $cmd.CommandText = $q.dax
    $reader = $cmd.ExecuteReader()
    $columns = @(0..($reader.FieldCount - 1) | ForEach-Object { $reader.GetName($_) })
    $rows = New-Object System.Collections.ArrayList
    while ($reader.Read()) {
        $row = @(0..($reader.FieldCount - 1) | ForEach-Object {
            $v = $reader.GetValue($_); if ($v -is [DBNull]) { $null } else { $v } })
        [void]$rows.Add($row)
    }
    $reader.Close()
    $result[$q.name] = @{ columns = $columns; rows = $rows }
}
$connection.Close()
[IO.File]::WriteAllText($OutFile, ($result | ConvertTo-Json -Depth 6 -Compress))

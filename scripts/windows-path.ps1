param([Parameter(Mandatory=$true)][string]$Directory, [switch]$Remove)
$ErrorActionPreference = 'Stop'
$key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
try {
    # Preserve expandable variables and avoid NSIS's fixed-size string buffer.
    $original = [string]$key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    $parts = @($original.Split(';') | Where-Object { $_ -and $_.TrimEnd('\') -ine $Directory.TrimEnd('\') })
    if (-not $Remove) { $parts += $Directory }
    $key.SetValue('Path', ($parts -join ';'), [Microsoft.Win32.RegistryValueKind]::ExpandString)
} finally {
    $key.Close()
}

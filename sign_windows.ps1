param(
    [Parameter(Mandatory)]
    [ValidateSet('Camera', 'Installer')]
    [string] $Target
)

$ErrorActionPreference = 'Stop'
$thumbprint = $env:AEGIS_SIGNING_THUMBPRINT -replace '\s', ''
if ($thumbprint -notmatch '^[0-9a-fA-F]{40}$') {
    throw 'Set AEGIS_SIGNING_THUMBPRINT to the code-signing certificate thumbprint.'
}
$cert = Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert |
    Where-Object { $_.Thumbprint -eq $thumbprint -and $_.HasPrivateKey }
if (!$cert -or !$cert.Verify()) {
    throw 'A trusted, valid code-signing certificate with an accessible private key is required.'
}

$tool = Get-ChildItem -Path "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" |
    Sort-Object { [version]$_.Directory.Parent.Name } -Descending |
    Select-Object -First 1
if (!$tool) { throw 'Install the Windows SDK signing tools.' }

$relativePath = if ($Target -eq 'Camera') {
    'dist\AEGIS Camera\AEGIS Camera.exe'
} else {
    'release\Aegis-Camera-Setup.exe'
}
$file = Join-Path $PSScriptRoot $relativePath
& $tool.FullName sign /sha1 $thumbprint /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 $file
if ($LASTEXITCODE -ne 0) { throw "Signing failed for $Target." }
& $tool.FullName verify /pa /tw $file
if ($LASTEXITCODE -ne 0) { throw "Signature or timestamp verification failed for $Target." }

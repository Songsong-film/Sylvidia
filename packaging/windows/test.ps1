# Installs, updates and removes the plug-in on this machine (as administrator):
#   test.ps1 <Setup.exe> <bundle> <ofxhost.exe>
param($Setup, $Bundle, $HostExe)
$ErrorActionPreference = 'Stop'
$target = "$env:CommonProgramFiles\OFX\Plugins\Sylvidia.ofx.bundle"
$so = "$target\Contents\Win64\Sylvidia.ofx"
$un = "$env:ProgramFiles\Sylvidia\uninstall.exe"
$key = 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Sylvidia'
function Need($ok, $what) { if ($ok) { "ok   $what" } else { "FAIL $what"; exit 1 } }
function Run($exe, $arg) { (Start-Process $exe -ArgumentList $arg -Wait -PassThru).ExitCode }
function Same($a, $b) {
    $h = { param($d) Get-ChildItem $d -Recurse -File | ForEach-Object { $_.FullName.Substring((Resolve-Path $d).Path.Length) + ' ' + (Get-FileHash $_.FullName).Hash } | Sort-Object }
    -not (Compare-Object (& $h $a) (& $h $b))
}
Need ((Run $Setup '/S') -eq 0) 'setup runs'
Need (Same $Bundle $target) 'the installed files are the built ones'
& $HostExe $so --external --frame 1 --out "$env:TEMP\a.ppm" 2>&1 | Out-Null
Need ($LASTEXITCODE -eq 0) 'the installed plug-in renders'
Need ((Get-ItemProperty $key).DisplayName -like 'Sylvidia*') 'it is listed under installed apps'
Set-Content "$target\left-over" x
Need ((Run $Setup '/S') -eq 0 -and (Same $Bundle $target)) 'an update replaces the old version'
$lock = [IO.File]::Open($so, 'Open', 'Read', 'Read')
Need ((Run $Setup '/S') -eq 3 -and (Same $Bundle $target)) 'a plug-in in use is left alone'
$lock.Close()
Need ((Run $un "/S _?=$env:ProgramFiles\Sylvidia") -eq 0) 'uninstaller runs'
Need (-not (Test-Path $target) -and -not (Test-Path $key)) 'uninstalling removes the plug-in'

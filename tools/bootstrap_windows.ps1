# Windows bootstrap for lora-scripts-anima.
# Keep this source ASCII-only so Windows PowerShell 5.1 can parse it without a BOM.
# Bilingual UTF-8 strings are loaded explicitly from bootstrap_messages.json.

Set-StrictMode -Version 2.0
$ErrorActionPreference = "Stop"
if (-not $env:ANIMA_STARTUP_STARTED_AT -and -not $env:ANIMA_STARTUP_CMD_TIME) {
    $env:ANIMA_STARTUP_STARTED_AT = ([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0).ToString([Globalization.CultureInfo]::InvariantCulture)
}

$script:Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[Console]::InputEncoding = $script:Utf8NoBom
[Console]::OutputEncoding = $script:Utf8NoBom
$OutputEncoding = $script:Utf8NoBom
$script:StartupProgressActive = $false
$script:StartupProgressFrame = 0
$script:StartupProgressStopwatch = $null
$script:LastNativeExitCode = 0

$script:ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$script:DefaultRoot = [IO.Path]::GetFullPath((Join-Path $script:ScriptDir ".."))
$script:RepositoryRoot = $script:DefaultRoot
$script:RepositoryUrl = "https://github.com/amenorira/lora-scripts-anima.git"
$script:RepositoryBranch = "main"
$script:Action = "run"
$script:Quiet = $false
$script:SetupGit = $false
$script:SkipGitSetup = $false
$script:AssumeYes = $false
$script:AutoRestart = $false
$script:GpuBackend = "auto"
$script:SkipRuntimeSync = $false
$script:InvalidBackendValue = $null
if ($env:ANIMA_GPU_BACKEND) {
    $envBackend = $env:ANIMA_GPU_BACKEND.Trim().ToLowerInvariant()
    if ($envBackend -in @("auto", "cuda", "rocm")) {
        $script:GpuBackend = $envBackend
    } else {
        $script:InvalidBackendValue = $env:ANIMA_GPU_BACKEND
    }
}
if ($env:ANIMA_SKIP_RUNTIME_SYNC) {
    if ($env:ANIMA_SKIP_RUNTIME_SYNC.Trim().ToLowerInvariant() -in @("1", "true", "yes", "on")) {
        $script:SkipRuntimeSync = $true
    }
}
$script:ForwardArgs = @()
$script:BootstrapExitCode = 0
$script:InitialSetupHeaderShown = $false
$script:PipMirrorPrepared = $false
$script:PipCacheFile = $null
$script:ProtectedUserRoots = @(
    ".venv",
    "bootstrap-backups",
    "cache",
    "config",
    "git",
    "huggingface",
    "logs",
    "models",
    "output",
    "py310",
    "python",
    "venv",
    "wd14_tagger_model"
)

for ($i = 0; $i -lt $args.Count; $i++) {
    $arg = [string]$args[$i]
    if ($arg -eq "--quiet" -or $arg -eq "-q") {
        $script:Quiet = $true
        continue
    }
    if ($arg -eq "--setup-git") {
        $script:SetupGit = $true
        continue
    }
    if ($arg -eq "--skip-git-setup") {
        $script:SkipGitSetup = $true
        continue
    }
    if ($arg -eq "--bootstrap-assume-yes") {
        $script:AssumeYes = $true
        continue
    }
    if ($arg -eq "--bootstrap-auto-restart") {
        $script:AutoRestart = $true
        continue
    }
    if ($arg -eq "--skip-runtime-sync") {
        $script:SkipRuntimeSync = $true
        continue
    }
    if ($arg -eq "--skip-prepare-onnxruntime") {
        $env:ANIMA_SKIP_PREPARE_ONNXRUNTIME = "1"
        $script:ForwardArgs += $arg
        continue
    }
    if ($arg -eq "--backend") {
        if (($i + 1) -ge $args.Count) {
            $script:InvalidBackendValue = ""
            continue
        }
        $i++
        $backendVal = ([string]$args[$i]).Trim().ToLowerInvariant()
        if ($backendVal -in @("auto", "cuda", "rocm")) {
            $script:GpuBackend = $backendVal
            $script:InvalidBackendValue = $null
        } else {
            $script:InvalidBackendValue = [string]$args[$i]
        }
        continue
    }
    if ($arg -like "--backend=*") {
        $rawBackend = $arg.Substring("--backend=".Length)
        $backendVal = $rawBackend.Trim().ToLowerInvariant()
        if ($backendVal -in @("auto", "cuda", "rocm")) {
            $script:GpuBackend = $backendVal
            $script:InvalidBackendValue = $null
        } else {
            $script:InvalidBackendValue = $rawBackend
        }
        continue
    }
    if ($arg -like "--bootstrap-action=*") {
        $script:Action = $arg.Substring("--bootstrap-action=".Length)
        continue
    }
    if ($arg -like "--bootstrap-root=*") {
        $script:RepositoryRoot = [IO.Path]::GetFullPath($arg.Substring("--bootstrap-root=".Length))
        continue
    }
    if ($arg -like "--bootstrap-repository-url=*") {
        $script:RepositoryUrl = $arg.Substring("--bootstrap-repository-url=".Length)
        continue
    }
    if ($arg -like "--bootstrap-branch=*") {
        $script:RepositoryBranch = $arg.Substring("--bootstrap-branch=".Length)
        continue
    }
    $script:ForwardArgs += $arg
}

$script:Messages = @{}
$messagesPath = Join-Path $script:ScriptDir "bootstrap_messages.json"
try {
    $messageObject = Get-Content -LiteralPath $messagesPath -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($property in $messageObject.PSObject.Properties) {
        $script:Messages[$property.Name] = [string]$property.Value
    }
} catch {
    $script:Messages["fatal_error"] = "Startup failed: {0}"
    $script:Messages["process_failed"] = "{0} failed with exit code {1}."
}

function Get-Text {
    param(
        [Parameter(Mandatory = $true)][string]$Key,
        [object[]]$FormatArgs = @()
    )
    $template = $script:Messages[$Key]
    if ([string]::IsNullOrEmpty([string]$template)) {
        $template = $Key
    }
    if ($FormatArgs.Count -gt 0) {
        return ($template -f $FormatArgs)
    }
    return [string]$template
}

function Format-ConsoleText {
    param([string]$Text, [ConsoleColor]$Color = [ConsoleColor]::Gray)
    if ([Console]::IsOutputRedirected -or $env:NO_COLOR) { return $Text }
    if ($Color -eq [ConsoleColor]::DarkCyan) { return "$([char]27)[2;36m$Text$([char]27)[0m" }
    # Match backend.log.COLORS; keep early startup independent of Python.
    $colors = @{ Gray = "224;230;237"; DarkGray = "170;180;192"; Cyan = "77;224;206";
                 Blue = "98;173;255"; Green = "114;219;131"; Yellow = "255;209;102"; Red = "255;120;120" }
    return "$([char]27)[38;2;$($colors[$Color.ToString()])m$Text$([char]27)[0m"
}

function Write-Text {
    param(
        [Parameter(Mandatory = $true)][string]$Key,
        [object[]]$FormatArgs = @(),
        [ConsoleColor]$Color = [ConsoleColor]::Gray
    )
    Complete-InlineProgress
    Write-Host (Format-ConsoleText (Get-Text $Key $FormatArgs) $Color)
}

function Show-InitialSetupHeader {
    if ($script:InitialSetupHeaderShown) { return }
    $script:InitialSetupHeaderShown = $true
    $script:StartupProgressActive = $false
    if ($null -ne $script:StartupProgressStopwatch) {
        $script:StartupProgressStopwatch.Stop()
        $script:StartupProgressStopwatch = $null
    }
    Write-Text "bootstrap_start" -Color Cyan
    Write-Text "project_dir" @($script:RepositoryRoot) -Color DarkGray
}

function Format-ByteSize {
    param([double]$Bytes)
    if ($Bytes -ge 1GB) { return ("{0:0.00} GiB" -f ($Bytes / 1GB)) }
    if ($Bytes -ge 1MB) { return ("{0:0.00} MiB" -f ($Bytes / 1MB)) }
    if ($Bytes -ge 1KB) { return ("{0:0.0} KiB" -f ($Bytes / 1KB)) }
    return ("{0:0} B" -f $Bytes)
}

function Format-Duration {
    param([TimeSpan]$Duration)
    if ($Duration.TotalHours -ge 1) { return $Duration.ToString("hh\:mm\:ss") }
    return $Duration.ToString("mm\:ss")
}

function Write-InlineProgress {
    param([string]$Text)
    if ([Console]::IsOutputRedirected) { return }
    [Console]::Write("`r$([char]27)[2K" + $Text)
}

function Complete-InlineProgress {
    if (-not [Console]::IsOutputRedirected) {
        [Console]::Write("`r$([char]27)[2K")
    }
}

function Update-StartupProgress {
    if (-not $script:StartupProgressActive -or [Console]::IsOutputRedirected) { return }

    # Match Rich's default "dots" spinner before Python is available.
    $frames = @([char]0x280B, [char]0x2819, [char]0x2839, [char]0x2838, [char]0x283C,
                [char]0x2834, [char]0x2826, [char]0x2827, [char]0x2807, [char]0x280F)
    $spinner = $frames[$script:StartupProgressFrame % $frames.Count]
    $elapsed = $script:StartupProgressStopwatch.Elapsed.TotalSeconds.ToString("0.0", [Globalization.CultureInfo]::InvariantCulture) + "s"
    Write-InlineProgress ((Format-ConsoleText $script:StartupProgressTimestamp DarkCyan) + "  " +
        (Format-ConsoleText $spinner Cyan) + " " + (Format-ConsoleText ((Get-Text "startup_preparing") + "  " + $elapsed)))
    $script:StartupProgressFrame++
}

function Start-StartupProgress {
    Write-Text "startup_title" -Color Cyan
    $script:StartupProgressTimestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    if ([Console]::IsOutputRedirected) {
        Write-Host ("{0}  > {1}" -f $script:StartupProgressTimestamp, (Get-Text "startup_preparing"))
        return
    }
    $script:StartupProgressActive = $true
    $script:StartupProgressFrame = 0
    $script:StartupProgressStopwatch = [Diagnostics.Stopwatch]::StartNew()
    Update-StartupProgress
}

function Stop-StartupProgress {
    if (-not $script:StartupProgressActive) { return }
    $script:StartupProgressActive = $false
    if ($null -ne $script:StartupProgressStopwatch) {
        $script:StartupProgressStopwatch.Stop()
        Write-InlineProgress ((Format-ConsoleText $script:StartupProgressTimestamp DarkCyan) + "  " +
            (Format-ConsoleText ">" Cyan) + " " + (Format-ConsoleText (Get-Text "startup_preparing")))
        if (-not [Console]::IsOutputRedirected) { [Console]::WriteLine() }
        $script:StartupProgressStopwatch = $null
    }
}

function ConvertTo-CommandLineArgument {
    param([AllowEmptyString()][string]$Argument)
    if ($Argument.Length -eq 0) { return '""' }
    if ($Argument -notmatch '[\s"]') { return $Argument }

    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append('"')
    $backslashes = 0
    foreach ($character in $Argument.ToCharArray()) {
        if ($character -eq '\') {
            $backslashes++
            continue
        }
        if ($character -eq '"') {
            [void]$builder.Append(('\' * ($backslashes * 2 + 1)))
            [void]$builder.Append('"')
            $backslashes = 0
            continue
        }
        if ($backslashes -gt 0) {
            [void]$builder.Append(('\' * $backslashes))
            $backslashes = 0
        }
        [void]$builder.Append($character)
    }
    if ($backslashes -gt 0) {
        [void]$builder.Append(('\' * ($backslashes * 2)))
    }
    [void]$builder.Append('"')
    return $builder.ToString()
}

function Join-CommandLineArguments {
    param([string[]]$Arguments)
    return (($Arguments | ForEach-Object { ConvertTo-CommandLineArgument ([string]$_) }) -join " ")
}

function Invoke-ProcessWithSpinner {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @(),
        [Parameter(Mandatory = $true)][string]$Label,
        [string]$WorkingDirectory = $script:RepositoryRoot
    )

    Write-Host (Format-ConsoleText $Label Cyan)
    $start = [Diagnostics.Stopwatch]::StartNew()
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = $FilePath
    $info.Arguments = Join-CommandLineArguments $Arguments
    $info.WorkingDirectory = $WorkingDirectory
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $process = New-Object Diagnostics.Process
    $process.StartInfo = $info
    if (-not $process.Start()) { throw "Unable to start $FilePath" }

    $frames = @('|', '/', '-', '\')
    $frame = 0
    if ([Console]::IsOutputRedirected) {
        $process.WaitForExit()
    } else {
        while (-not $process.WaitForExit(150)) {
            Write-InlineProgress ("{0} {1}  {2}" -f $frames[$frame % $frames.Count], $Label, (Format-Duration $start.Elapsed))
            $frame++
        }
    }
    Complete-InlineProgress
    $start.Stop()
    if ($process.ExitCode -ne 0) {
        throw (Get-Text "process_failed" @($Label, $process.ExitCode))
    }
    Write-Text "process_done" @($Label, (Format-Duration $start.Elapsed)) -Color Green
}

function Invoke-NativeLive {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @(),
        [string]$WorkingDirectory = $script:RepositoryRoot,
        [string]$Description = $FilePath
    )
    Push-Location $WorkingDirectory
    try {
        & $FilePath @Arguments | Out-Host
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($code -ne 0) {
        throw (Get-Text "process_failed" @($Description, $code))
    }
}

function Invoke-NativeCapture {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @(),
        [string]$WorkingDirectory = $script:RepositoryRoot,
        [switch]$AllowFailure
    )
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = $FilePath
    $info.Arguments = Join-CommandLineArguments $Arguments
    $info.WorkingDirectory = $WorkingDirectory
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = $script:Utf8NoBom
    $info.StandardErrorEncoding = $script:Utf8NoBom
    $process = New-Object Diagnostics.Process
    $process.StartInfo = $info
    if (-not $process.Start()) { throw "Unable to start $FilePath" }
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()
    if ($script:StartupProgressActive -and -not [Console]::IsOutputRedirected) {
        while (-not $process.WaitForExit(80)) {
            Update-StartupProgress
        }
    } else {
        $process.WaitForExit()
    }
    $stdout = $stdoutTask.GetAwaiter().GetResult()
    $stderr = $stderrTask.GetAwaiter().GetResult()
    $code = $process.ExitCode
    $script:LastNativeExitCode = $code
    $process.Dispose()
    if ($code -ne 0 -and -not $AllowFailure) {
        $detail = $stderr.Trim()
        if ([string]::IsNullOrWhiteSpace($detail)) { $detail = Get-Text "process_failed" @($FilePath, $code) }
        throw $detail
    }
    if ([string]::IsNullOrEmpty($stdout)) { return @() }
    return @($stdout -split "`r?`n" | Where-Object { $_ -ne "" })
}

function Download-FileWithProgress {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string]$DisplayName
    )

    Write-Text "download_start" @($DisplayName) -Color Cyan
    $parent = Split-Path -Parent $Destination
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    if (Test-Path -LiteralPath $Destination) {
        Remove-Item -LiteralPath $Destination -Force
    }

    Add-Type -AssemblyName System.Net.Http
    $handler = New-Object System.Net.Http.HttpClientHandler
    $handler.AllowAutoRedirect = $true
    $client = New-Object System.Net.Http.HttpClient($handler)
    $client.Timeout = [TimeSpan]::FromMinutes(30)
    $client.DefaultRequestHeaders.UserAgent.ParseAdd("lora-scripts-anima-bootstrap/1.0")
    $response = $null
    $networkStream = $null
    $fileStream = $null
    $stopwatch = [Diagnostics.Stopwatch]::StartNew()
    try {
        $response = $client.GetAsync($Url, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
        [void]$response.EnsureSuccessStatusCode()
        $total = $response.Content.Headers.ContentLength
        $networkStream = $response.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
        $fileStream = New-Object IO.FileStream($Destination, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        $buffer = New-Object byte[] (1024 * 1024)
        [long]$downloaded = 0
        [long]$sampleBytes = 0
        $sampleTime = [Diagnostics.Stopwatch]::StartNew()
        [double]$speed = 0
        $frames = @('|', '/', '-', '\')
        $frame = 0

        while (($read = $networkStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $fileStream.Write($buffer, 0, $read)
            $downloaded += $read
            $sampleBytes += $read
            if ($sampleTime.ElapsedMilliseconds -ge 250) {
                $speed = $sampleBytes / [Math]::Max($sampleTime.Elapsed.TotalSeconds, 0.001)
                $sampleBytes = 0
                $sampleTime.Restart()
                if ($total -and $total -gt 0) {
                    $percent = 100.0 * $downloaded / $total
                    $remaining = [Math]::Max(0, $total - $downloaded)
                    $eta = if ($speed -gt 0) { Format-Duration ([TimeSpan]::FromSeconds($remaining / $speed)) } else { "--:--" }
                    $line = ("{0,6:0.0}%  {1} / {2}  {3}/s  ETA {4}" -f $percent, (Format-ByteSize $downloaded), (Format-ByteSize $total), (Format-ByteSize $speed), $eta)
                } else {
                    $line = ("{0}  {1}  {2}/s  {3}" -f $frames[$frame % $frames.Count], (Format-ByteSize $downloaded), (Format-ByteSize $speed), (Format-Duration $stopwatch.Elapsed))
                    $frame++
                }
                Write-InlineProgress ("{0}: {1}" -f $DisplayName, $line)
            }
        }
        $fileStream.Flush()
        Complete-InlineProgress
        Write-Text "download_complete" @($DisplayName, (Format-ByteSize $downloaded)) -Color Green
    } catch {
        Complete-InlineProgress
        if ($fileStream) { $fileStream.Dispose(); $fileStream = $null }
        if (Test-Path -LiteralPath $Destination) { Remove-Item -LiteralPath $Destination -Force }
        throw (Get-Text "download_failed" @($DisplayName, $_.Exception.Message))
    } finally {
        if ($fileStream) { $fileStream.Dispose() }
        if ($networkStream) { $networkStream.Dispose() }
        if ($response) { $response.Dispose() }
        $client.Dispose()
        $handler.Dispose()
        $stopwatch.Stop()
    }
}

function Assert-FileHash {
    param([string]$Path, [string]$ExpectedHash, [string]$DisplayName)
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
    if ($actual -ne $ExpectedHash.ToUpperInvariant()) {
        throw (Get-Text "checksum_failed" @($DisplayName))
    }
}

function Assert-AuthenticodeSignature {
    param([string]$Path, [string]$DisplayName, [string]$SignerPattern = "*")
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    $subject = if ($signature.SignerCertificate) { $signature.SignerCertificate.Subject } else { "" }
    if ($signature.Status -ne [System.Management.Automation.SignatureStatus]::Valid -or $subject -notlike $SignerPattern) {
        throw (Get-Text "signature_failed" @($DisplayName))
    }
}

function Find-GitExecutable {
    $command = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($command -and (Test-Path -LiteralPath $command.Source)) { return $command.Source }

    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Git\cmd\git.exe"),
        (Join-Path $env:ProgramFiles "Git\cmd\git.exe")
    )
    if (${env:ProgramFiles(x86)}) {
        $candidates += (Join-Path ${env:ProgramFiles(x86)} "Git\cmd\git.exe")
    }
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            $gitDir = Split-Path -Parent $candidate
            if (($env:PATH -split ';') -notcontains $gitDir) { $env:PATH = "$gitDir;$env:PATH" }
            return $candidate
        }
    }
    return $null
}

function Install-GitForWindows {
    $git = Find-GitExecutable
    if ($git) { return $git }

    $installerOptions = '/CURRENTUSER /VERYSILENT /NORESTART /NOCANCEL /SP- /CLOSEAPPLICATIONS /COMPONENTS=icons,ext\reg\shellhere,assoc,assoc_sh /o:PathOption=Cmd'
    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Text "git_install_winget" -Color Cyan
        $wingetSucceeded = $false
        try {
            Invoke-NativeLive $winget.Source @(
                "install", "--id", "Git.Git", "-e", "--source", "winget",
                "--accept-source-agreements", "--accept-package-agreements", "--disable-interactivity",
                "--override", $installerOptions
            ) $script:RepositoryRoot "winget Git.Git"
            $wingetSucceeded = $true
        } catch {
            $wingetSucceeded = $false
        }
        if ($wingetSucceeded) {
            $git = Find-GitExecutable
            if ($git) {
                Write-Text "git_installed" -Color Green
                return $git
            }
        }
        Write-Text "git_install_winget_failed" -Color Yellow
    }

    $version = "2.55.0.3"
    $url = "https://github.com/git-for-windows/git/releases/download/v2.55.0.windows.3/Git-2.55.0.3-64-bit.exe"
    $sha256 = "af12577d0fdff74243a5988197aa49b957d5044edc17004f6ddf0768996f1dca"
    $downloadDir = Join-Path $env:TEMP "lora-scripts-anima-bootstrap"
    $installer = Join-Path $downloadDir "Git-$version-64-bit.exe"
    $displayName = "Git for Windows $version"
    Write-Text "git_install_fallback" -Color Cyan
    Download-FileWithProgress $url $installer $displayName
    try {
        Assert-FileHash $installer $sha256 $displayName
        Assert-AuthenticodeSignature $installer $displayName "*"
        $installArgs = @(
            "/CURRENTUSER", "/VERYSILENT", "/NORESTART", "/NOCANCEL", "/SP-", "/CLOSEAPPLICATIONS",
            "/COMPONENTS=icons,ext\reg\shellhere,assoc,assoc_sh", "/o:PathOption=Cmd"
        )
        Invoke-ProcessWithSpinner $installer $installArgs (Get-Text "git_installing")
    } finally {
        if (Test-Path -LiteralPath $installer) { Remove-Item -LiteralPath $installer -Force }
    }
    $git = Find-GitExecutable
    if (-not $git) { throw "git.exe was not found after installation" }
    Write-Text "git_installed" -Color Green
    return $git
}

function Confirm-RecommendedAction {
    param([string]$PromptKey)
    if ($script:SkipGitSetup) { return $false }
    if ($script:SetupGit -or $script:AssumeYes) { return $true }
    if ($script:Quiet) { return $false }
    Write-Text $PromptKey -Color Cyan
    Write-Text "choice_install"
    Write-Text "choice_skip"
    $choice = Read-Host (Get-Text "choice_input")
    return ([string]::IsNullOrWhiteSpace($choice) -or $choice -eq "1")
}

function Confirm-RequiredInstall {
    param([string]$PromptKey)
    if ($script:Quiet -or $script:AssumeYes) { return $true }
    Write-Text $PromptKey -Color Cyan
    Write-Text "choice_install"
    Write-Text "choice_skip"
    $choice = Read-Host (Get-Text "choice_input")
    return ([string]::IsNullOrWhiteSpace($choice) -or $choice -eq "1")
}

function Test-RepositoryValid {
    param([string]$Root, [string]$GitExecutable)
    if (-not (Test-Path -LiteralPath (Join-Path $Root ".git"))) { return $false }
    if (-not $GitExecutable) { return $null }
    $top = @(Invoke-NativeCapture -FilePath $GitExecutable -Arguments @("-C", $Root, "rev-parse", "--show-toplevel") -WorkingDirectory $Root -AllowFailure)
    if ($top.Count -eq 0) { return $false }
    try {
        return ([IO.Path]::GetFullPath($top[0]).TrimEnd('\') -eq [IO.Path]::GetFullPath($Root).TrimEnd('\'))
    } catch {
        return $false
    }
}

function Normalize-RepositoryLocation {
    param([string]$Location)
    if ([string]::IsNullOrWhiteSpace($Location)) { return "" }
    $value = $Location.Trim()
    if ($value -match '(?i)^git@([^:/\s]+):(.+)$') {
        $hostPart = $Matches[1].ToLowerInvariant()
        $pathPart = $Matches[2].Replace('\', '/').Trim('/')
        if ($pathPart.EndsWith(".git", [StringComparison]::OrdinalIgnoreCase)) {
            $pathPart = $pathPart.Substring(0, $pathPart.Length - 4).TrimEnd('/')
        }
        return "$hostPart/$($pathPart.ToLowerInvariant())"
    }
    if ($value -match '(?i)^(?:https?|ssh)://(?:[^@/\s]+@)?([^/\s]+)/(.+)$') {
        $hostPart = $Matches[1].ToLowerInvariant()
        $pathPart = $Matches[2].Replace('\', '/').Trim('/')
        if ($pathPart.EndsWith(".git", [StringComparison]::OrdinalIgnoreCase)) {
            $pathPart = $pathPart.Substring(0, $pathPart.Length - 4).TrimEnd('/')
        }
        return "$hostPart/$($pathPart.ToLowerInvariant())"
    }
    if ($value -match '(?i)^file://(.*)$') {
        $filePath = $Matches[1]
        if ($filePath -match '^/([A-Za-z]:/.*)$') { $filePath = $Matches[1] }
        $value = $filePath
    }
    try {
        $value = [IO.Path]::GetFullPath($value)
    } catch {}
    $normalized = $value.Replace('\', '/').TrimEnd('/')
    if ($normalized.EndsWith(".git", [StringComparison]::OrdinalIgnoreCase)) {
        $normalized = $normalized.Substring(0, $normalized.Length - 4).TrimEnd('/')
    }
    return $normalized.ToLowerInvariant()
}

function Test-RepositoryOriginMatches {
    param([string]$Root, [string]$GitExecutable, [string]$ExpectedRemote)
    $origin = @(Invoke-NativeCapture -FilePath $GitExecutable -Arguments @("-C", $Root, "remote", "get-url", "origin") -WorkingDirectory $Root -AllowFailure)
    if ($origin.Count -eq 0) { return $false }
    return ((Normalize-RepositoryLocation $origin[0]) -eq (Normalize-RepositoryLocation $ExpectedRemote))
}

function Test-ProtectedUserPath {
    param([string]$RelativePath)
    if ([string]::IsNullOrWhiteSpace($RelativePath)) { return $false }
    $normalized = $RelativePath.Replace('\', '/').TrimStart('/')
    while ($normalized.StartsWith("./", [StringComparison]::Ordinal)) {
        $normalized = $normalized.Substring(2)
    }
    if ([string]::IsNullOrWhiteSpace($normalized)) { return $false }
    $rootName = @($normalized -split '/', 2)[0]
    return ($script:ProtectedUserRoots -contains $rootName)
}

function Get-SourceAlignmentPathspec {
    $pathspec = @(".")
    foreach ($rootName in $script:ProtectedUserRoots) {
        $pathspec += ":(top,exclude,icase,literal)$rootName"
        $pathspec += ":(top,exclude,icase)$rootName/**"
    }
    return $pathspec
}

function Get-SafeWorkspacePath {
    param([string]$Root, [string]$RelativePath)
    if ([IO.Path]::IsPathRooted($RelativePath)) { throw "Absolute repository path is not allowed: $RelativePath" }
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\') + '\'
    $relativeNative = $RelativePath.Replace('/', '\')
    $full = [IO.Path]::GetFullPath((Join-Path $Root $relativeNative))
    if (-not $full.StartsWith($rootFull, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Repository path escapes the project root: $RelativePath"
    }
    return $full
}

function Assert-NoReparseTraversal {
    param([string]$Root, [string]$FullPath)
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $targetFull = [IO.Path]::GetFullPath($FullPath)
    if (-not $targetFull.StartsWith($rootFull + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path is outside the project root: $targetFull"
    }
    $relative = $targetFull.Substring($rootFull.Length + 1)
    $current = $rootFull
    foreach ($part in $relative.Split('\')) {
        if ([string]::IsNullOrEmpty($part)) { continue }
        $current = Join-Path $current $part
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Repository repair refuses to traverse a reparse point: $current"
            }
        }
    }
}

function New-BootstrapBackup {
    param(
        [string]$Root,
        [string[]]$ChangedPaths,
        [string[]]$ObsoletePaths,
        [string]$RemoteCommit,
        [string]$RemoteUrl,
        [string]$Branch,
        [string]$Prefix = "source-before-git-repair"
    )
    $all = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach ($path in @($ChangedPaths) + @($ObsoletePaths)) {
        if (-not [string]::IsNullOrWhiteSpace($path)) { [void]$all.Add($path) }
    }
    if ($all.Count -eq 0) { return $null }

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $backupDir = Join-Path $Root "bootstrap-backups"
    if (Test-Path -LiteralPath $backupDir) {
        Assert-NoReparseTraversal $Root $backupDir
    }
    New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $zipPath = Join-Path $backupDir ("{0}-{1}.zip" -f $Prefix, $stamp)
    $counter = 1
    while (Test-Path -LiteralPath $zipPath) {
        $zipPath = Join-Path $backupDir ("{0}-{1}-{2}.zip" -f $Prefix, $stamp, $counter)
        $counter++
    }

    $stream = New-Object IO.FileStream($zipPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    $archive = New-Object IO.Compression.ZipArchive($stream, [IO.Compression.ZipArchiveMode]::Create, $false)
    try {
        foreach ($relative in $all) {
            $full = Get-SafeWorkspacePath $Root $relative
            Assert-NoReparseTraversal $Root $full
            if (Test-Path -LiteralPath $full -PathType Leaf) {
                $entryName = $relative.Replace('\', '/')
                [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $full, $entryName, [IO.Compression.CompressionLevel]::Optimal)
            }
        }
        $manifest = [ordered]@{
            created_utc = [DateTime]::UtcNow.ToString("o")
            repository_url = $RemoteUrl
            branch = $Branch
            remote_commit = $RemoteCommit
            changed_or_missing = @($ChangedPaths)
            obsolete_historical_files = @($ObsoletePaths)
        } | ConvertTo-Json -Depth 5
        $entry = $archive.CreateEntry("bootstrap-manifest.json", [IO.Compression.CompressionLevel]::Optimal)
        $writer = New-Object IO.StreamWriter($entry.Open(), $script:Utf8NoBom)
        try { $writer.Write($manifest) } finally { $writer.Dispose() }
    } finally {
        $archive.Dispose()
        $stream.Dispose()
    }
    return $zipPath
}

function Remove-EmptyParentDirectories {
    param([string]$Root, [string]$FilePath)
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $current = Split-Path -Parent $FilePath
    while ($current -and $current.StartsWith($rootFull + '\', [StringComparison]::OrdinalIgnoreCase)) {
        if (@(Get-ChildItem -LiteralPath $current -Force).Count -gt 0) { break }
        Remove-Item -LiteralPath $current -Force
        $current = Split-Path -Parent $current
    }
}

function Repair-GitRepository {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$GitExecutable,
        [Parameter(Mandatory = $true)][string]$RemoteUrl,
        [Parameter(Mandatory = $true)][string]$Branch
    )

    $rootFull = [IO.Path]::GetFullPath($Root)
    $gitMarker = Join-Path $rootFull ".git"
    $incompleteMarker = Join-Path $rootFull ".anima_tmp\git-repair-incomplete.json"
    if (Test-Path -LiteralPath $gitMarker) {
        if (Test-Path -LiteralPath $incompleteMarker) {
            throw (Get-Text "git_repair_incomplete" @($incompleteMarker))
        }
        if (Test-RepositoryValid $rootFull $GitExecutable) {
            Write-Text "git_existing" -Color Green
            if (-not (Test-RepositoryOriginMatches $rootFull $GitExecutable $RemoteUrl)) {
                Write-Text "git_origin_unknown" -Color Yellow
            }
            return [pscustomobject]@{ Success = $true; Repaired = $false; Backup = $null; StartBlocked = $false }
        }
        Write-Text "git_corrupt" -Color Yellow
        return [pscustomobject]@{ Success = $false; Repaired = $false; Backup = $null; StartBlocked = $false }
    }
    foreach ($sentinel in @("start.bat", "backend\gui.py")) {
        if (-not (Test-Path -LiteralPath (Join-Path $rootFull $sentinel))) {
            throw "Project sentinel is missing: $sentinel"
        }
    }

    Write-Text "git_repair_start" -Color Cyan
    $tempParent = Join-Path $rootFull ".anima_tmp"
    if (Test-Path -LiteralPath $tempParent) {
        Assert-NoReparseTraversal $rootFull $tempParent
    }
    New-Item -ItemType Directory -Path $tempParent -Force | Out-Null
    $tempGit = Join-Path $tempParent ("git-bootstrap-{0}" -f [Guid]::NewGuid().ToString("N"))
    $tempFull = [IO.Path]::GetFullPath($tempGit)
    $safeParent = [IO.Path]::GetFullPath($tempParent).TrimEnd('\') + '\'
    if (-not $tempFull.StartsWith($safeParent, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Unsafe temporary Git directory"
    }
    $common = @("--git-dir=$tempGit", "--work-tree=$rootFull")
    $backup = $null
    $sourceSyncStarted = $false
    try {
        try {
            Invoke-NativeLive $GitExecutable ($common + @("init", "-b", $Branch)) $rootFull "git init"
        } catch {
            Invoke-NativeLive $GitExecutable ($common + @("init")) $rootFull "git init"
            Invoke-NativeLive $GitExecutable ($common + @("symbolic-ref", "HEAD", "refs/heads/$Branch")) $rootFull "git symbolic-ref"
        }
        Invoke-NativeLive $GitExecutable ($common + @("config", "core.autocrlf", "false")) $rootFull "git config"
        Invoke-NativeLive $GitExecutable ($common + @("config", "core.quotepath", "false")) $rootFull "git config"
        Invoke-NativeLive $GitExecutable ($common + @("remote", "add", "origin", $RemoteUrl)) $rootFull "git remote add"
        Invoke-NativeLive $GitExecutable ($common + @("config", "remote.origin.fetch", "+refs/heads/${Branch}:refs/remotes/origin/${Branch}")) $rootFull "git config"
        Invoke-NativeLive $GitExecutable ($common + @("config", "remote.origin.tagOpt", "--no-tags")) $rootFull "git config"
        Write-Text "git_fetch" @($Branch) -Color Cyan
        Invoke-NativeLive $GitExecutable ($common + @("fetch", "--progress", "--no-tags", "origin")) $rootFull "git fetch"

        $remoteRef = "refs/remotes/origin/$Branch"
        $remoteCommit = (@(Invoke-NativeCapture $GitExecutable ($common + @("rev-parse", $remoteRef)) $rootFull))[0]
        Invoke-NativeLive $GitExecutable ($common + @("update-ref", "refs/heads/$Branch", $remoteRef)) $rootFull "git update-ref"
        Invoke-NativeLive $GitExecutable ($common + @("symbolic-ref", "HEAD", "refs/heads/$Branch")) $rootFull "git symbolic-ref"
        $null = Invoke-NativeCapture $GitExecutable ($common + @("reset", "--mixed", $remoteRef)) $rootFull

        $changed = @(Invoke-NativeCapture $GitExecutable ($common + @("-c", "core.quotepath=false", "diff", "--name-only", "--diff-filter=ACMRTUXB", $remoteRef, "--")) $rootFull)
        $untracked = @(Invoke-NativeCapture $GitExecutable ($common + @("-c", "core.quotepath=false", "ls-files", "--others", "--exclude-standard")) $rootFull)
        $tracked = @(Invoke-NativeCapture $GitExecutable ($common + @("-c", "core.quotepath=false", "ls-files")) $rootFull)
        $obsolete = @()
        foreach ($relative in $untracked) {
            if ([string]::IsNullOrWhiteSpace($relative)) { continue }
            if (Test-ProtectedUserPath $relative) { continue }
            $history = @(Invoke-NativeCapture -FilePath $GitExecutable -Arguments ($common + @("log", "-1", "--format=%H", "--all", "--", $relative)) -WorkingDirectory $rootFull -AllowFailure)
            if ($history.Count -gt 0 -and -not [string]::IsNullOrWhiteSpace($history[0])) {
                $obsolete += $relative
            }
        }

        $backup = New-BootstrapBackup $rootFull $changed $obsolete $remoteCommit $RemoteUrl $Branch
        if ($backup) {
            Write-Text "git_backup" @($backup) -Color Green
        } else {
            Write-Text "git_no_backup" -Color Green
        }

        foreach ($relative in @($tracked) + @($obsolete)) {
            if ([string]::IsNullOrWhiteSpace($relative)) { continue }
            if (Test-ProtectedUserPath $relative) { continue }
            $full = Get-SafeWorkspacePath $rootFull $relative
            Assert-NoReparseTraversal $rootFull $full
        }

        Write-Text "git_align" @($Branch) -Color Cyan
        $alignmentPathspec = @(Get-SourceAlignmentPathspec)
        # Persist before touching source files, so a later launch cannot use
        # a partially synchronized ZIP even when Git setup is skipped.
        $repairState = [ordered]@{ backup = $backup; remote_commit = $remoteCommit; branch = $Branch } | ConvertTo-Json
        Assert-NoReparseTraversal $rootFull $incompleteMarker
        [IO.File]::WriteAllText($incompleteMarker, $repairState, $script:Utf8NoBom)
        $sourceSyncStarted = $true
        Invoke-NativeLive $GitExecutable ($common + @("checkout", "--force", $remoteRef, "--") + $alignmentPathspec) $rootFull "git checkout source files"
        foreach ($relative in $obsolete) {
            $full = Get-SafeWorkspacePath $rootFull $relative
            if (Test-Path -LiteralPath $full -PathType Leaf) {
                Remove-Item -LiteralPath $full -Force
                Remove-EmptyParentDirectories $rootFull $full
            }
        }
        Invoke-NativeLive $GitExecutable ($common + @("branch", "--set-upstream-to=origin/$Branch", $Branch)) $rootFull "git branch --set-upstream-to"
        Invoke-NativeLive $GitExecutable ($common + @("config", "pull.ff", "only")) $rootFull "git config pull.ff"
        Invoke-NativeLive $GitExecutable ($common + @("config", "fetch.prune", "true")) $rootFull "git config fetch.prune"

        $verify = @(Invoke-NativeCapture $GitExecutable ($common + @("rev-parse", "--abbrev-ref", "@{upstream}")) $rootFull)
        if ($verify.Count -eq 0 -or $verify[0] -ne "origin/$Branch") {
            throw "Repository upstream verification failed"
        }
        if (Test-Path -LiteralPath $gitMarker) { throw ".git appeared while repository repair was running" }
        Move-Item -LiteralPath $tempGit -Destination $gitMarker
        $tempGit = $null
        Remove-Item -LiteralPath $incompleteMarker -Force
        Write-Text "git_repair_done" -Color Green
        return [pscustomobject]@{ Success = $true; Repaired = $true; Backup = $backup; StartBlocked = $false }
    } catch {
        Write-Text "git_repair_failed" @($_.Exception.Message) -Color Yellow
        return [pscustomobject]@{ Success = $false; Repaired = $false; Backup = $backup; StartBlocked = ($sourceSyncStarted -or (Test-Path -LiteralPath $incompleteMarker)) }
    } finally {
        if ($tempGit -and (Test-Path -LiteralPath $tempGit)) {
            $cleanup = [IO.Path]::GetFullPath($tempGit)
            if ($cleanup.StartsWith($safeParent, [StringComparison]::OrdinalIgnoreCase)) {
                Remove-Item -LiteralPath $cleanup -Recurse -Force
            }
        }
    }
}

function Invoke-OptionalGitBootstrap {
    $root = $script:RepositoryRoot
    $marker = Join-Path $root ".git"
    $incompleteMarker = Join-Path $root ".anima_tmp\git-repair-incomplete.json"
    $incomplete = Test-Path -LiteralPath $incompleteMarker
    if ($incomplete -and (Test-Path -LiteralPath $marker)) {
        throw (Get-Text "git_repair_incomplete" @($incompleteMarker))
    }
    $git = Find-GitExecutable
    if (Test-Path -LiteralPath $marker) {
        if ($git) {
            if (Test-RepositoryValid $root $git) {
                return $false
            }
            Write-Text "git_corrupt" -Color Yellow
            return $false
        }
        Write-Text "git_repo_missing_tool" -Color Yellow
        if (-not (Confirm-RecommendedAction "git_install_prompt")) {
            Write-Text "git_skipped" -Color Yellow
            return $false
        }
        try {
            $git = Install-GitForWindows
            Write-Text "git_found" @($git) -Color Green
            if (-not (Test-RepositoryValid $root $git)) {
                Write-Text "git_corrupt" -Color Yellow
            }
        } catch {
            Write-Text "git_install_failed" @($_.Exception.Message) -Color Yellow
        }
        return $false
    }

    Write-Text "git_zip_detected" -Color Yellow
    if (-not (Confirm-RecommendedAction "git_setup_prompt")) {
        if ($incomplete) { throw (Get-Text "git_repair_incomplete" @($incompleteMarker)) }
        Write-Text "git_skipped" -Color Yellow
        return $false
    }
    try {
        if (-not $git) { $git = Install-GitForWindows }
    } catch {
        if ($incomplete) { throw (Get-Text "git_repair_incomplete" @($incompleteMarker)) }
        Write-Text "git_install_failed" @($_.Exception.Message) -Color Yellow
        return $false
    }
    Write-Text "git_found" @($git) -Color Green
    $result = Repair-GitRepository $root $git $script:RepositoryUrl $script:RepositoryBranch
    if ($result.StartBlocked) { throw (Get-Text "git_repair_incomplete" @($incompleteMarker)) }
    return [bool]$result.Repaired
}

function Merge-GitUpdate {
    param([string]$Root, [string]$GitExecutable, [string]$RemoteRef, [string[]]$LegacyPaths)
    $common = @("-C", $Root)
    $merge = $common + @("merge", "--ff-only", "--no-edit", $RemoteRef)
    if ($LegacyPaths.Count -eq 0) {
        Invoke-NativeLive $GitExecutable $merge $Root "git fast-forward update"
        return
    }

    # Only migrate the three former tracked settings when the target removes
    # them. Reuse the ZIP backup; normal updates never copy user directories.
    foreach ($relative in $LegacyPaths) {
        $full = Get-SafeWorkspacePath $Root $relative
        if ((Test-Path -LiteralPath $full) -and -not (Test-Path -LiteralPath $full -PathType Leaf)) { throw "User setting is a directory: $relative" }
    }
    $existing = @($LegacyPaths | Where-Object { Test-Path -LiteralPath (Get-SafeWorkspacePath $Root $_) -PathType Leaf })
    $branch = $RemoteRef.Substring("refs/remotes/origin/".Length)
    $backup = New-BootstrapBackup $Root $LegacyPaths @() $RemoteRef $script:RepositoryUrl $branch "user-settings-before-update"
    Write-Text "git_backup" @($backup) -Color Green
    $marker = Join-Path $Root ".anima_tmp\git-update-incomplete.json"
    Assert-NoReparseTraversal $Root $marker
    New-Item -ItemType Directory -Path (Split-Path -Parent $marker) -Force | Out-Null
    [IO.File]::WriteAllText($marker, (@{ backup = $backup; files = $existing } | ConvertTo-Json), $script:Utf8NoBom)
    try {
        Invoke-NativeLive $GitExecutable ($common + @("checkout", "--force", "HEAD", "--") + $LegacyPaths) $Root "git checkout legacy settings"
        Invoke-NativeLive $GitExecutable $merge $Root "git fast-forward update"
    } finally {
        $archive = $null
        $restoreFailed = $false
        try {
            $archive = [IO.Compression.ZipFile]::OpenRead($backup)
            foreach ($relative in $LegacyPaths) {
                try {
                    $full = Get-SafeWorkspacePath $Root $relative
                    Assert-NoReparseTraversal $Root $full
                    if ($existing -contains $relative) {
                        New-Item -ItemType Directory -Path (Split-Path -Parent $full) -Force | Out-Null
                        [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry($relative), $full, $true)
                    } elseif (Test-Path -LiteralPath $full -PathType Leaf) {
                        Remove-Item -LiteralPath $full -Force
                    }
                } catch { $restoreFailed = $true }
            }
        } catch { $restoreFailed = $true } finally { if ($archive) { $archive.Dispose() } }
        if ($restoreFailed) { throw (Get-Text "git_update_restore_failed" @($marker)) }
        Remove-Item -LiteralPath $marker -Force
    }
}

function Update-GitRepository {
    param([string]$Root, [string]$GitExecutable, [string]$RemoteUrl)
    $repairMarker = Join-Path $Root ".anima_tmp\git-repair-incomplete.json"
    $updateMarker = Join-Path $Root ".anima_tmp\git-update-incomplete.json"
    if (Test-Path -LiteralPath $repairMarker) { throw (Get-Text "git_repair_incomplete" @($repairMarker)) }
    if (Test-Path -LiteralPath $updateMarker) { throw (Get-Text "git_update_restore_failed" @($updateMarker)) }
    if (-not (Test-RepositoryValid $Root $GitExecutable)) { throw (Get-Text "git_update_not_repo") }
    if (-not (Test-RepositoryOriginMatches $Root $GitExecutable $RemoteUrl)) { throw (Get-Text "git_origin_unknown") }
    $common = @("-c", "core.quotepath=false", "-C", $Root)
    $branch = (@(Invoke-NativeCapture $GitExecutable ($common + @("symbolic-ref", "--quiet", "--short", "HEAD")) $Root))[0]
    $upstream = (@(Invoke-NativeCapture $GitExecutable ($common + @("rev-parse", "--abbrev-ref", "@{upstream}")) $Root))[0]
    if ($upstream -ne "origin/$branch") { throw (Get-Text "git_update_branch") }
    $staged = @(Invoke-NativeCapture $GitExecutable ($common + @("diff", "--cached", "--name-only")) $Root)
    $changed = @(Invoke-NativeCapture $GitExecutable ($common + @("diff", "--name-only", "HEAD", "--")) $Root | Where-Object { -not (Test-ProtectedUserPath $_) })
    if ($staged.Count -gt 0 -or $changed.Count -gt 0) {
        Write-Host ((@($staged) + @($changed) | Select-Object -Unique) -join "`n")
        throw (Get-Text "git_update_local_changes")
    }

    $startKey = if ($script:AutoRestart) { "git_update_restart_start" } else { "git_update_start" }
    Write-Text $startKey @($branch) -Color Cyan
    $remoteRef = "refs/remotes/origin/$branch"
    Invoke-NativeLive $GitExecutable ($common + @("fetch", "--progress", "--no-tags", "origin", "+refs/heads/${branch}:$remoteRef")) $Root "git fetch"
    $legacy = @(Invoke-NativeCapture $GitExecutable ($common + @("ls-files", "--", "config/sample_prompts.txt", "huggingface/accelerate/default_config.yaml", "huggingface/hub/version.txt")) $Root)
    if ($legacy.Count -gt 0) {
        $remaining = @(Invoke-NativeCapture $GitExecutable ($common + @("ls-tree", "--name-only", $remoteRef, "--") + $legacy) $Root)
        $legacy = @($legacy | Where-Object { $remaining -notcontains $_ })
    }
    Merge-GitUpdate $Root $GitExecutable $remoteRef $legacy
    $doneKey = if ($script:AutoRestart) { "git_update_restart_done" } else { "git_update_done" }
    Write-Text $doneKey -Color Green
}

function Test-CompatiblePython {
    param([string]$PythonExecutable)
    if (-not $PythonExecutable -or -not (Test-Path -LiteralPath $PythonExecutable)) { return $false }
    $probe = @(Invoke-NativeCapture -FilePath $PythonExecutable -Arguments @(
        "-c",
        "import sys; print('compatible') if sys.version_info[:2] == (3,12) and sys.maxsize > 2**32 else sys.exit(1)"
    ) -WorkingDirectory $script:RepositoryRoot -AllowFailure)
    return ($probe.Count -gt 0 -and $probe[0] -eq "compatible")
}

function Find-CompatiblePython {
    $venvPython = Join-Path $script:RepositoryRoot "venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $venvPython) {
        if (-not (Test-CompatiblePython $venvPython)) {
            throw (Get-Text "python_venv_invalid")
        }
        return [pscustomobject]@{ Path = $venvPython; Source = "existing venv" }
    }

    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        foreach ($version in @("3.12")) {
            $candidateJson = @(Invoke-NativeCapture -FilePath $launcher.Source -Arguments @("-$version", "-c", "import json,sys; print(json.dumps(sys.executable, ensure_ascii=True))") -WorkingDirectory $script:RepositoryRoot -AllowFailure)
            if ($candidateJson.Count -gt 0) {
                try { $candidate = [string]($candidateJson[0] | ConvertFrom-Json) } catch { $candidate = $null }
                if ($candidate -and (Test-CompatiblePython $candidate)) {
                    return [pscustomobject]@{ Path = $candidate; Source = "Python Launcher" }
                }
            }
        }
    }

    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Python\pythoncore-3.12-64\python.exe"),
        (Join-Path $env:ProgramFiles "Python312\python.exe")
    )
    foreach ($candidate in $candidates) {
        if (Test-CompatiblePython $candidate) {
            return [pscustomobject]@{ Path = $candidate; Source = "installed Python" }
        }
    }

    foreach ($name in @("python3.12.exe", "python3.exe", "python.exe")) {
        $commands = @(Get-Command $name -All -ErrorAction SilentlyContinue)
        foreach ($command in $commands) {
            $candidate = $command.Source
            if ($candidate -like "*\WindowsApps\*") { continue }
            if (Test-CompatiblePython $candidate) {
                return [pscustomobject]@{ Path = $candidate; Source = "PATH" }
            }
        }
    }
    return $null
}

function Install-Python312 {
    $urls = @(
        "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe",
        "https://registry.npmmirror.com/-/binary/python/3.12.10/python-3.12.10-amd64.exe",
        "https://repo.huaweicloud.com/python/3.12.10/python-3.12.10-amd64.exe"
    )
    $cacheRoot = if ($env:ANIMA_CACHE_DIR) { $env:ANIMA_CACHE_DIR } else { Join-Path $script:RepositoryRoot "cache" }
    $downloadDir = Join-Path $cacheRoot "pip_tmp"
    $installer = Join-Path $downloadDir "python-3.12.10-amd64.exe"
    $installDir = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312"
    $displayName = Get-Text "python_download"
    $downloaded = $false
    $lastError = $null
    for ($idx = 0; $idx -lt $urls.Count; $idx++) {
        $url = $urls[$idx]
        if ($idx -gt 0) {
            $prevHost = ([Uri]$urls[$idx - 1]).Host
            $nextHost = ([Uri]$url).Host
            Write-Text "python_download_fallback" @($prevHost, $nextHost) -Color Yellow
        }
        try {
            Download-FileWithProgress $url $installer $displayName
            Assert-AuthenticodeSignature $installer $displayName "*Python Software Foundation*"
            $downloaded = $true
            break
        } catch {
            $lastError = $_
            if (Test-Path -LiteralPath $installer) { Remove-Item -LiteralPath $installer -Force -ErrorAction SilentlyContinue }
        }
    }
    if (-not $downloaded) {
        if ($lastError) { throw $lastError }
        throw (Get-Text "download_failed" @($displayName, "all mirrors failed"))
    }
    try {
        $installArgs = @(
            "/quiet", "InstallAllUsers=0", "AssociateFiles=0", "Shortcuts=0", "PrependPath=0",
            "Include_launcher=0", "Include_test=0", "Include_doc=0", "Include_tcltk=0", "TargetDir=$installDir"
        )
        Invoke-ProcessWithSpinner $installer $installArgs (Get-Text "python_installing")
    } finally {
        if (Test-Path -LiteralPath $installer) { Remove-Item -LiteralPath $installer -Force }
    }
    $python = Join-Path $installDir "python.exe"
    if (-not (Test-CompatiblePython $python)) { throw "python.exe was not found after installation" }
    Write-Text "python_installed" -Color Green
    return $python
}

function Test-InteractiveInstall {
    return (-not $script:Quiet -and -not $script:AssumeYes -and -not [Console]::IsInputRedirected)
}

function Ensure-PipSessionCache {
    if (-not $script:PipCacheFile) {
        $cacheRoot = if ($env:ANIMA_CACHE_DIR) { $env:ANIMA_CACHE_DIR } else { Join-Path $script:RepositoryRoot "cache" }
        $script:PipCacheFile = Join-Path $cacheRoot ("pip_session-" + $PID + ".json")
    }
    $env:ANIMA_PIP_CACHE_FILE = $script:PipCacheFile
    $env:PYTHONUTF8 = "1"
    $env:PYTHONIOENCODING = "utf-8"
}

function Clear-PipSessionCache {
    if ($script:PipCacheFile -and (Test-Path -LiteralPath $script:PipCacheFile)) {
        Remove-Item -LiteralPath $script:PipCacheFile -Force -ErrorAction SilentlyContinue
    }
    $env:ANIMA_PIP_CACHE_FILE = $null
    $env:ANIMA_PIP_KEEP_SESSION_TMP = $null
}

function Invoke-NativeInteractive {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @(),
        [string]$WorkingDirectory = $script:RepositoryRoot,
        [string]$Description = $FilePath
    )
    Push-Location $WorkingDirectory
    try {
        & $FilePath @Arguments
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($code -ne 0) {
        throw (Get-Text "process_failed" @($Description, $code))
    }
}

function Ensure-PipMirrorPrepared {
    param([string]$PythonExecutable)
    Ensure-PipSessionCache
    if ($script:PipMirrorPrepared) { return }
    $script:PipMirrorPrepared = $true
    $prepareArgs = @("-B", "-m", "tools.pip_runner", "prepare")
    if (Test-InteractiveInstall) { $prepareArgs += "--interactive" }
    Invoke-NativeInteractive $PythonExecutable $prepareArgs $script:RepositoryRoot "PyPI mirror probe"
}

function Invoke-PipInstall {
    param(
        [string]$PythonExecutable,
        [string[]]$PipArguments,
        [string]$WorkingDirectory = $script:RepositoryRoot,
        [switch]$NoUv
    )
    Ensure-PipSessionCache
    $runnerArgs = @("-B", "-m", "tools.pip_runner", "install")
    if (Test-InteractiveInstall) { $runnerArgs += "--interactive" }
    if ($NoUv) { $runnerArgs += "--no-uv" }
    $runnerArgs += "--"
    $runnerArgs += $PipArguments
    Invoke-NativeInteractive $PythonExecutable $runnerArgs $WorkingDirectory "pip"
}

function Install-ProjectEnvironment {
    param([string]$BootstrapPython)
    $venvPython = Join-Path $script:RepositoryRoot "venv\Scripts\python.exe"
    $installWatch = [Diagnostics.Stopwatch]::StartNew()
    $env:ANIMA_PIP_KEEP_SESSION_TMP = "1"
    $env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
    $env:PIP_PREFER_BINARY = "1"
    try {
        Write-Host ""
        Write-Text "install_step_venv" -Color Cyan
        if (-not (Test-Path -LiteralPath $venvPython)) {
            Invoke-ProcessWithSpinner $BootstrapPython @("-m", "venv", (Join-Path $script:RepositoryRoot "venv")) (Get-Text "venv_creating")
            if (-not (Test-Path -LiteralPath $venvPython)) { throw "venv python.exe was not created" }
            Ensure-PipMirrorPrepared $venvPython
            Invoke-PipInstall $venvPython @("install", "--upgrade", "pip") -NoUv
        }
        Ensure-PipMirrorPrepared $venvPython

        $bootstrapArgs = @("-X", "utf8", "-m", "tools.ensure_runtime", "--bootstrap", "--backend", $script:GpuBackend)
        if (Test-InteractiveInstall) { $bootstrapArgs += "--interactive" }
        Invoke-NativeInteractive $venvPython $bootstrapArgs $script:RepositoryRoot (Get-Text "runtime_sync_label")

        Write-Host ""
        Write-Text "install_step_project" -Color Cyan
        Invoke-PipInstall $venvPython @("install", "-r", "requirements.txt") $script:RepositoryRoot

        $env:ANIMA_PIP_KEEP_SESSION_TMP = $null
        & $venvPython -B -m tools.pip_runner cleanup --include-rocm
        $installWatch.Stop()
        Write-Text "install_done_timed" @((Format-Duration $installWatch.Elapsed)) -Color Green
        # Reset app startup timer after initial installation so Startup reflects service launch time.
        $env:ANIMA_STARTUP_CMD_TIME = $null
        $env:ANIMA_STARTUP_STARTED_AT = ([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0).ToString([Globalization.CultureInfo]::InvariantCulture)
    } finally {
        $env:ANIMA_PIP_KEEP_SESSION_TMP = $null
    }
}

function Invoke-MainBootstrap {
    Set-Location $script:RepositoryRoot
    $updateMarker = Join-Path $script:RepositoryRoot ".anima_tmp\git-update-incomplete.json"
    if (Test-Path -LiteralPath $updateMarker) { throw (Get-Text "git_update_restore_failed" @($updateMarker)) }
    Start-StartupProgress

    $repaired = Invoke-OptionalGitBootstrap
    if ($repaired) {
        Write-Text "git_restart" -Color Cyan
        $script:BootstrapExitCode = 23
        return
    }

    $python = Find-CompatiblePython
    if (-not $python) {
        Show-InitialSetupHeader
        Write-Text "python_missing" -Color Yellow
        if (-not (Confirm-RequiredInstall "python_install_prompt")) {
            throw (Get-Text "python_required")
        }
        $installed = Install-Python312
        $python = [pscustomobject]@{ Path = $installed; Source = "automatic per-user install" }
    }

    $venvPython = Join-Path $script:RepositoryRoot "venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $venvPython)) {
        Show-InitialSetupHeader
        Write-Text "python_using" @($python.Source, $python.Path) -Color DarkGray
        Write-Host ""
        & $python.Path -X utf8 -m tools.runtime_profiles probe --backend $script:GpuBackend --format text
        Write-Host ""
        if (-not (Confirm-RequiredInstall "venv_install_prompt")) {
            Write-Text "cancelled" -Color Yellow
            $script:BootstrapExitCode = 0
            return
        }
        Install-ProjectEnvironment $python.Path
    }
    Set-Location $script:RepositoryRoot
    Ensure-PipSessionCache
    $runtimeArgs = @("-X", "utf8", "-m", "tools.ensure_runtime", "--backend", $script:GpuBackend)
    if ($script:SkipRuntimeSync) {
        $env:ANIMA_SKIP_RUNTIME_SYNC = "1"
        $runtimeArgs += "--skip-runtime-sync"
    }
    if (Test-InteractiveInstall) {
        $runtimeArgs += "--interactive"
    }
    Stop-StartupProgress
    & $venvPython @runtimeArgs
    $runtimeExitCode = $LASTEXITCODE
    if ($runtimeExitCode -eq 2) {
        Write-Text "venv_hardware_mismatch" -Color Red
        $script:BootstrapExitCode = 2
        return
    }
    if ($runtimeExitCode -ne 0) {
        throw (Get-Text "process_failed" @((Get-Text "runtime_sync_label"), $runtimeExitCode))
    }

    $env:HF_HOME = Join-Path $script:RepositoryRoot "huggingface"
    $env:PYTHONUTF8 = "1"
    $startupHooks = Join-Path $script:RepositoryRoot "tools\python_startup"
    $pythonPathEntries = @($env:PYTHONPATH -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($pythonPathEntries -notcontains $startupHooks) {
        $env:PYTHONPATH = (@($startupHooks) + $pythonPathEntries) -join ';'
    }
    Set-Location $script:RepositoryRoot
    $env:ANIMA_FAST_LAUNCH = $null
    $env:ANIMA_MANAGED_LAUNCHER = "1"
    $env:ANIMA_LAUNCHER_KIND = "start.bat"
    & $venvPython -m backend.gui @script:ForwardArgs
    if ($null -eq $LASTEXITCODE) {
        $script:BootstrapExitCode = 0
    } else {
        $script:BootstrapExitCode = $LASTEXITCODE
    }
}

try {
    if ($script:Action -eq "repair-git") {
        $git = Find-GitExecutable
        if (-not $git) { throw "git.exe is required for the repair-git action" }
        $result = Repair-GitRepository $script:RepositoryRoot $git $script:RepositoryUrl $script:RepositoryBranch
        Write-Text "internal_action_done" -Color DarkGray
        if ($result.Success) { exit 0 } else { exit 1 }
    }
    if ($script:Action -eq "update") {
        Set-Location $script:RepositoryRoot
        $git = Find-GitExecutable
        if (-not $git) { $git = Install-GitForWindows }
        if (-not (Test-Path -LiteralPath (Join-Path $script:RepositoryRoot ".git"))) {
            $result = Repair-GitRepository $script:RepositoryRoot $git $script:RepositoryUrl $script:RepositoryBranch
            if (-not $result.Success) { exit 1 }
            Write-Text "git_update_done" -Color Green
        } else {
            Update-GitRepository $script:RepositoryRoot $git $script:RepositoryUrl
        }
        exit 0
    }
    if ($script:Action -ne "run") { throw "Unknown bootstrap action: $($script:Action)" }
    if ($null -ne $script:InvalidBackendValue) {
        throw (Get-Text "invalid_backend_arg" @($script:InvalidBackendValue))
    }
    Invoke-MainBootstrap
    Stop-StartupProgress
    exit $script:BootstrapExitCode
} catch {
    Stop-StartupProgress
    if ($script:Action -eq "update") {
        try {
            $cacheRoot = if ($env:ANIMA_CACHE_DIR) { $env:ANIMA_CACHE_DIR } else { Join-Path $script:RepositoryRoot "cache" }
            $errDir = Join-Path $cacheRoot "updater"
            New-Item -ItemType Directory -Path $errDir -Force | Out-Null
            $errPayload = @{
                message = [string]$_.Exception.Message
                timestamp = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
                launcher = "start.bat"
            } | ConvertTo-Json
            [IO.File]::WriteAllText((Join-Path $errDir "last-update-error.json"), $errPayload, $script:Utf8NoBom)
        } catch {}
        Write-Text "git_update_failed" @($_.Exception.Message) -Color Red
        if ($script:AutoRestart) {
            Write-Text "git_update_restart_aborted" -Color Yellow
        }
    } else {
        Write-Text "fatal_error" @($_.Exception.Message) -Color Red
    }
    exit 1
} finally {
    Clear-PipSessionCache
}

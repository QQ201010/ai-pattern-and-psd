# jpg-to-psd 安装脚本（Windows / PowerShell）
# 用法：powershell -ExecutionPolicy Bypass -File install.ps1
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

function Find-Python {
    foreach ($c in @("python", "py", "python3")) {
        $cmd = Get-Command $c -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    # 豆包沙箱自带的 Python
    $sandbox = Join-Path $env:LOCALAPPDATA "Doubao\User Data\sandbox_runtime"
    if (Test-Path $sandbox) {
        $exe = Get-ChildItem -Path $sandbox -Filter python.exe -Recurse -ErrorAction SilentlyContinue |
               Select-Object -First 1
        if ($exe) { return $exe.FullName }
    }
    throw "没找到 Python，请先安装 Python 3.9+ 并勾选 Add to PATH。"
}

$py = Find-Python
Write-Host "==> Python: $py"
& $py -V

Write-Host "==> 安装依赖（清华源）..."
& $py -m pip install -r (Join-Path $here "requirements.txt") -i https://pypi.tuna.tsinghua.edu.cn/simple

$dst = Join-Path $env:LOCALAPPDATA "Doubao\User Data\Default\.doubao\agent_mode\workspace\.user_skills\jpg-to-psd"
if (Test-Path $dst) { Remove-Item $dst -Recurse -Force }
New-Item -ItemType Directory -Path $dst -Force | Out-Null
Copy-Item (Join-Path $here "SKILL.md") $dst -Force
Copy-Item (Join-Path $here "requirements.txt") $dst -Force
Copy-Item (Join-Path $here "install.ps1") $dst -Force
Copy-Item (Join-Path $here "install.sh") $dst -Force
Copy-Item (Join-Path $here "scripts") $dst -Recurse -Force
Copy-Item (Join-Path $here "samples") $dst -Recurse -Force

Write-Host "==> 已安装到 $dst"
Write-Host "==> 试跑：& '$py' '$dst\scripts\jpg2psd.py' '$dst\samples\示例_海报.jpg' -o $env:TEMP\demo.psd"

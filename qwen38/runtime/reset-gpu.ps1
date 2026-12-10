# Try to release leaked commit WITHOUT rebooting: reset the display driver
# with the Win+Ctrl+Shift+B shortcut (same recovery path as a TDR).
# The llama-server is stopped first: killing a live CUDA context during a
# driver reset is exactly what creates the stuck process objects.

Add-Type @"
using System;
using System.Runtime.InteropServices;
public class Kbd {
    [DllImport("user32.dll")] public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);
    public const byte LWIN = 0x5B, CTRL = 0x11, SHIFT = 0x10, B = 0x42;
    public const uint UP = 2;
    public static void Reset() {
        keybd_event(LWIN,  0, 0,  UIntPtr.Zero);
        keybd_event(CTRL,  0, 0,  UIntPtr.Zero);
        keybd_event(SHIFT, 0, 0,  UIntPtr.Zero);
        keybd_event(B,     0, 0,  UIntPtr.Zero);
        keybd_event(B,     0, UP, UIntPtr.Zero);
        keybd_event(SHIFT, 0, UP, UIntPtr.Zero);
        keybd_event(CTRL,  0, UP, UIntPtr.Zero);
        keybd_event(LWIN,  0, UP, UIntPtr.Zero);
    }
}
"@

function Commit { [math]::Round((Get-Counter '\Memory\Committed Bytes').CounterSamples.CookedValue/1GB, 2) }
function Limit  { [math]::Round((Get-Counter '\Memory\Commit Limit').CounterSamples.CookedValue/1GB, 2) }
function Zombies { @(Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.HandleCount -eq 0 -and $_.Threads.Count -eq 0 }) }
function Live    { @(Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.HandleCount -gt 0 }) }

"=== 1) stop the server cleanly ==="
Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.HandleCount -gt 0 } | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 6
"live={0}  zombies={1}" -f (Live).Count, (Zombies).Count
"commit before reset : {0} / {1} GB  (headroom {2:N2})" -f (Commit), (Limit), ((Limit)-(Commit))
""

"=== 2) trigger Win+Ctrl+Shift+B ==="
[Kbd]::Reset()
"sent. waiting 20s for the driver to come back ..."
Start-Sleep -Seconds 20

"=== 3) after ==="
"live={0}  zombies={1}" -f (Live).Count, (Zombies).Count
$c = Commit; $l = Limit
"commit after reset  : {0} / {1} GB  (headroom {2:N2})" -f $c, $l, ($l - $c)
""
"=== zombie detail ==="
Get-Process llama-server -ErrorAction SilentlyContinue |
    Select-Object Id, @{n='CommitGB';e={[math]::Round($_.PrivateMemorySize64/1GB,2)}},
                  @{n='Threads';e={$_.Threads.Count}}, @{n='Handles';e={$_.HandleCount}} | Format-Table -AutoSize
"空闲物理内存: {0:N1} GB" -f ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)
"GPU: " + (nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)

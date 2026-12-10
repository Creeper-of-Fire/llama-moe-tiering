// Qwen3.8-Flash-Next local server launcher: a small WinForms panel that wraps the
// three start-local.ps1 commands (start / -Status / -Stop) into one window.
//
// Why a C# exe and not a PowerShell GUI:
//   PowerShell + WinForms would work, but the launcher has to survive the server's
//   21 s model load without freezing the UI, and it has to report live memory numbers
//   (commit / free RAM / VRAM) while the server is up. Plain .NET gives both without
//   pulling in a runspace on a background thread.
//
// DPI handling:
//   app.manifest makes the process per-monitor DPI aware, so Windows renders the fonts
//   at the real scale instead of stretching a bitmap. WinForms' own AutoScale modes then
//   resize the form unpredictably (Font mode shrinks it, Dpi mode grows it past the
//   screen), so the scale factor is taken from DeviceDpi here and every fixed size is
//   converted with P(). The layout itself is docked, never positioned by absolute pixel.
//
// Everything here is plain .NET, so it is safe on any thread. The only external call
// is powershell.exe running the already validated start-local.ps1.
using System;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

public class LauncherForm : Form
{
    // ---- paths ----------------------------------------------------------------
    // The launcher lives next to start-local.ps1, so the script is found relative to
    // the exe. The absolute path is only a fallback for a copy that was moved.
    const string FallbackDir = @"C:\src\qwen38";
    const string Port = "8080";
    const int    VramTotalMiB = 32607;

    // The serving modes. An empty ModelPath means "the production build", i.e.
    // start-local.ps1 uses its own default. The high-precision build is the
    // orcarouter uncensored IQ4_XS (3 shards, 90.8 GiB): its routed experts are
    // 4.375 bpw against the production build's 2.842, so the expert weights are
    // 66 GB in pinned host memory against 42.9 GB. That leaves only ~5 GB of
    // head-room, and the decode is still PCIe bound (FINDINGS.md AD4/AF):
    // ~27 ms/token against ~21.9.
    class Mode
    {
        public string Label;       // combo box entry
        public string Tag;         // short name for the status banner
        public string ModelPath;   // "" = production default
        public int    Ctx;
        public string Note;        // what this mode costs
    }

    static readonly Mode[] Modes = new Mode[]
    {
        new Mode {
            Label = "IQ3_XXS · 256k（生产）", Tag = "IQ3_XXS", ModelPath = "", Ctx = 262144,
            Note = "decode ~21.9 ms/tok · 空闲 ~28 GB · 权重 76 GB"
        },
        new Mode {
            Label = "IQ4_XS · 256k（高精度）", Tag = "IQ4_XS",
            ModelPath = @"F:\models\qwen38-fn-uncensored-orca\IQ4_XS\Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf",
            Ctx = 262144,
            Note = "专家 4.375 bpw · decode ~16.4 ms/tok · 空闲 ~5 GB · 权重 90.8 GB"
        },
    };

    string dir;
    string script;
    string pidFile;
    string keyFile;
    string logDir;
    string stateFile;

    float sf = 1F;     // UI scale factor, 1.0 at 96 DPI
    int   px = 1;      // rounded scale factor

    // ---- UI -------------------------------------------------------------------
    Panel statusBox;
    Label statusLabel;
    Label statusSub;
    TextBox tbUrl;
    TextBox tbKey;
    TextBox tbModel;
    TextBox tbPid;
    TextBox tbVram;
    TextBox tbCommit;
    TextBox tbRam;
    Button btnStart;
    Button btnStop;
    ComboBox cmbMode;
    Button btnRefresh;
    Button btnCopyKey;
    Button btnShowKey;
    RichTextBox logBox;
    StatusStrip strip;
    ToolStripStatusLabel stripMsg;
    System.Windows.Forms.Timer timer;
    bool busy;              // a start/stop command is in flight
    bool keyVisible;

    public static void Main(string[] args)
    {
        if (args != null && args.Length > 0 && args[0] == "--print-modes") { PrintModes(); return; }
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new LauncherForm());
    }

    // Headless helper: write the resolved command line of every mode to
    // logs\launcher-modes.txt so the wiring can be checked without the UI.
    static void PrintModes()
    {
        string d = AppDomain.CurrentDomain.BaseDirectory;
        if (!File.Exists(Path.Combine(d, "start-local.ps1")))
        {
            if (File.Exists(Path.Combine(FallbackDir, "start-local.ps1"))) { d = FallbackDir; }
        }
        StringBuilder sb = new StringBuilder();
        foreach (Mode m in Modes)
        {
            string a = string.IsNullOrEmpty(m.ModelPath)
                ? "-Mode " + m.Tag
                : "-Model \"" + m.ModelPath + "\" -Ctx " + m.Ctx + " -Mode " + m.Tag;
            sb.AppendLine(m.Tag + " | " + m.Label);
            sb.AppendLine("  script : " + Path.Combine(d, "start-local.ps1"));
            sb.AppendLine("  args   : " + a);
            sb.AppendLine("  note   : " + m.Note);
        }
        string outDir = Path.Combine(d, "logs");
        try { Directory.CreateDirectory(outDir); } catch { }
        string outPath = Path.Combine(outDir, "launcher-modes.txt");
        try { File.WriteAllText(outPath, sb.ToString(), Encoding.UTF8); } catch { }
        try { Console.WriteLine(sb.ToString()); } catch { }
    }

    public LauncherForm()
    {
        dir = AppDomain.CurrentDomain.BaseDirectory;
        if (!File.Exists(Path.Combine(dir, "start-local.ps1")))
        {
            if (File.Exists(Path.Combine(FallbackDir, "start-local.ps1"))) { dir = FallbackDir; }
        }
        script   = Path.Combine(dir, "start-local.ps1");
        pidFile  = Path.Combine(dir, "server.pid");
        keyFile  = Path.Combine(dir, Path.Combine("logs", "api-key.txt"));
        logDir   = Path.Combine(dir, "logs");
        stateFile = Path.Combine(logDir, "current-run.txt");

        Text = "Qwen3.8-Flash-Next · 本地 Server";
        StartPosition = FormStartPosition.Manual;
        AutoScaleMode = AutoScaleMode.None;
        Icon = SystemIcons.Application;
        Font = new Font("Microsoft YaHei UI", 9F);

        // Force the handle so the window exists, then read the real monitor DPI.
        // Form.DeviceDpi is not usable here: inside the constructor it still reports
        // the virtualised 96 while the shell already renders the fonts at 1.5x, so the
        // controls ended up smaller than their text.
        IntPtr h = this.Handle;
        uint dpi = GetDpiForWindow(h);
        if (dpi == 0) { dpi = 96; }
        sf = dpi / 96F;
        px = Math.Max(1, (int)Math.Round(sf));
        ClientSize = new Size(560 * px, 470 * px);
        MinimumSize = new Size(500 * px, 430 * px);

        BuildUi();

        // Centre inside the work area, but only after the window is shown and the first
        // layout pass has finished. Doing it in the constructor, or directly in Shown,
        // used the not-yet-laid-out height and left the button row below the bottom
        // edge of the screen.
        this.Shown += delegate
        {
            BeginInvoke((MethodInvoker)delegate { CentreOnScreen(); });
        };

        // The shell rescales the window once the real per-monitor DPI is known.
        // That happens after the first paint, so the window drifts to the bottom
        // right and the button row ends up off screen; re-centre it once the
        // rescale has settled.
        System.Windows.Forms.Timer settle = new System.Windows.Forms.Timer();
        settle.Interval = 600;
        settle.Tick += delegate { settle.Stop(); CentreOnScreen(); };
        settle.Start();

        timer = new System.Windows.Forms.Timer();
        timer.Interval = 2000;
        // Keep refreshing while a command runs: the banner then shows the real state
        // ("starting / not ready") instead of freezing on whatever it was before.
        timer.Tick += delegate { RefreshStatus(); };
        timer.Start();

        RefreshStatus();

        // On open, show the build that is actually running. After that the combo is
        // the user's: it decides what the next start will load.
        Mode live = RunningMode();
        if (live != null)
        {
            for (int i = 0; i < Modes.Length; i++)
            {
                if (Modes[i].Tag == live.Tag) { cmbMode.SelectedIndex = i; break; }
            }
        }
    }

    // Convert a design-time pixel size (96 DPI) to the real screen scale.
    int P(int v) { return (int)Math.Round(v * sf); }

    // Keep the whole window inside the work area of the screen it was opened on.
    void CentreOnScreen()
    {
        try
        {
            Rectangle wa = Screen.FromControl(this).WorkingArea;
            int borderW = Width - ClientSize.Width;
            int borderH = Height - ClientSize.Height;
            int w = ClientSize.Width + borderW;
            int h = ClientSize.Height + borderH;
            if (w > wa.Width - 20 || h > wa.Height - 20)
            {
                ClientSize = new Size(Math.Max(200, ClientSize.Width - (w - (wa.Width - 20))),
                                      Math.Max(200, ClientSize.Height - (h - (wa.Height - 20))));
                w = Width;
                h = Height;
            }
            int x = wa.Left + (wa.Width - w) / 2;
            int y = wa.Top + (wa.Height - h) / 2;
            // never let the window hang over an edge: the button row has to stay
            // clickable, and a per-monitor DPI rescale can push it out
            x = Math.Max(wa.Left, Math.Min(x, wa.Right - w));
            y = Math.Max(wa.Top, Math.Min(y, wa.Bottom - h));
            Location = new Point(x, y);
        }
        catch { }
    }

    // ---------------------------------------------------------------- layout ---
    // A single root TableLayoutPanel drives the layout. Dock ordering between sibling
    // panels turned out to be unreliable (a Dock=Top banner painted over the Fill
    // grid and hid two rows); a table with explicit row styles is deterministic.
    void BuildUi()
    {
        Panel main = new Panel();
        main.Dock = DockStyle.Fill;
        main.Padding = new Padding(P(12));
        Controls.Add(main);

        TableLayoutPanel root = new TableLayoutPanel();
        root.Dock = DockStyle.Fill;
        root.Margin = new Padding(0);
        root.ColumnCount = 1;
        root.RowCount = 4;
        root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, P(64)));    // banner
        root.RowStyles.Add(new RowStyle(SizeType.Percent, 100));       // info grid
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, P(120)));   // log
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, P(40)));    // buttons
        main.Controls.Add(root);

        // status banner
        statusBox = new Panel();
        statusBox.Dock = DockStyle.Fill;
        statusBox.Margin = new Padding(0);
        statusBox.BackColor = Color.FromArgb(60, 63, 70);
        statusBox.Paint += delegate(object s, PaintEventArgs e)
        {
            using (Pen pen = new Pen(Color.FromArgb(255, 255, 255, 40)))
            {
                e.Graphics.DrawLine(pen, 0, statusBox.Height - 1, statusBox.Width, statusBox.Height - 1);
            }
        };
        root.Controls.Add(statusBox, 0, 0);

        statusLabel = new Label();
        statusLabel.Text = "未知";
        statusLabel.Font = new Font("Microsoft YaHei UI", 15F, FontStyle.Bold);
        statusLabel.ForeColor = Color.White;
        statusLabel.AutoSize = false;
        statusLabel.TextAlign = ContentAlignment.MiddleLeft;
        statusLabel.Bounds = new Rectangle(P(16), P(8), P(260), P(30));
        statusLabel.Anchor = AnchorStyles.Left | AnchorStyles.Top;
        statusBox.Controls.Add(statusLabel);

        statusSub = new Label();
        statusSub.Text = "";
        statusSub.ForeColor = Color.FromArgb(200, 200, 200);
        statusSub.AutoSize = false;
        statusSub.TextAlign = ContentAlignment.MiddleLeft;
        // The subtitle carries the full mode note, so it needs the whole banner
        // width; at 520 design px it was clipped mid-text ("... 权重 76" with the
        // " GB" cut off). Right anchoring lets it shrink with the panel instead.
        statusSub.Bounds = new Rectangle(P(18), P(36), P(690), P(22));
        statusSub.Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Top;
        statusBox.Controls.Add(statusSub);

        // info grid: label | value | (buttons for the API key row only)
        TableLayoutPanel grid = new TableLayoutPanel();
        grid.Dock = DockStyle.Fill;
        grid.Margin = new Padding(0);
        grid.ColumnCount = 3;
        grid.RowCount = 8;
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, P(120)));
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, P(130)));
        for (int i = 0; i < 8; i++) { grid.RowStyles.Add(new RowStyle(SizeType.Percent, 100F / 8F)); }
        root.Controls.Add(grid, 0, 1);

        tbUrl    = AddField(grid, 0, "服务地址", "http://127.0.0.1:" + Port);
        tbKey    = AddField(grid, 1, "API Key", "");
        tbModel  = AddField(grid, 2, "模型 ID", "qwen38-flash-next");
        tbPid    = AddField(grid, 3, "进程 PID", "-");
        tbVram   = AddField(grid, 4, "显存 / 总量", "-");
        tbCommit = AddField(grid, 5, "Commit / 上限", "-");
        tbRam    = AddField(grid, 6, "空闲内存", "-");

        // mode row: the combo decides which weights start-local.ps1 loads.
        Label lMode = new Label();
        lMode.Text = "启动模式";
        lMode.Dock = DockStyle.Fill;
        lMode.TextAlign = ContentAlignment.MiddleLeft;
        lMode.ForeColor = Color.FromArgb(110, 110, 110);
        grid.Controls.Add(lMode, 0, 7);

        cmbMode = new ComboBox();
        cmbMode.DropDownStyle = ComboBoxStyle.DropDownList;
        cmbMode.Dock = DockStyle.Fill;
        cmbMode.Margin = new Padding(0, P(4), 0, P(4));
        foreach (Mode m in Modes) { cmbMode.Items.Add(m.Label); }
        cmbMode.SelectedIndex = 0;
        cmbMode.SelectedIndexChanged += delegate { ShowModeNote(); };
        grid.Controls.Add(cmbMode, 1, 7);

        // key row: copy + reveal buttons live in the third column
        FlowLayoutPanel keyBtns = new FlowLayoutPanel();
        keyBtns.FlowDirection = FlowDirection.LeftToRight;
        keyBtns.WrapContents = false;
        keyBtns.Margin = new Padding(0);
        keyBtns.Padding = new Padding(0);
        keyBtns.Dock = DockStyle.Fill;
        btnCopyKey = new Button();
        btnCopyKey.Text = "复制";
        btnCopyKey.Size = new Size(P(58), P(23));
        btnCopyKey.Margin = new Padding(P(4), P(3), P(4), 0);
        btnCopyKey.Click += delegate { CopyToClipboard(tbKey.Text, "API Key 已复制到剪贴板"); };
        btnShowKey = new Button();
        btnShowKey.Text = "显示";
        btnShowKey.Size = new Size(P(58), P(23));
        btnShowKey.Margin = new Padding(0, P(3), 0, 0);
        btnShowKey.Click += delegate
        {
            keyVisible = !keyVisible;
            tbKey.UseSystemPasswordChar = !keyVisible;
            btnShowKey.Text = keyVisible ? "隐藏" : "显示";
        };
        keyBtns.Controls.Add(btnCopyKey);
        keyBtns.Controls.Add(btnShowKey);
        grid.Controls.Add(keyBtns, 2, 1);

        // buttons
        FlowLayoutPanel bar = new FlowLayoutPanel();
        bar.Dock = DockStyle.Fill;
        bar.Margin = new Padding(0);
        bar.FlowDirection = FlowDirection.LeftToRight;
        bar.WrapContents = false;
        root.Controls.Add(bar, 0, 3);

        btnStart = MakeButton(bar, "启动 Server", 108);
        btnStart.Click += delegate { RunCommand(StartArgs(), "启动中，请稍候…（高精度档加载约 90 秒）"); };
        btnStop = MakeButton(bar, "停止 Server", 108);
        btnStop.Click += delegate { RunCommand("-Stop", "正在停止…"); };
        btnRefresh = MakeButton(bar, "刷新状态", 96);
        btnRefresh.Click += delegate { RefreshStatus(); };
        Button btnLogs = MakeButton(bar, "打开日志目录", 110);
        btnLogs.Click += delegate
        {
            try { if (Directory.Exists(logDir)) { Process.Start("explorer.exe", "\"" + logDir + "\""); } }
            catch (Exception ex) { SetStrip("打开日志目录失败: " + ex.Message); }
        };

        // log view
        logBox = new RichTextBox();
        logBox.Dock = DockStyle.Fill;
        logBox.Margin = new Padding(0);
        logBox.ReadOnly = true;
        logBox.BackColor = Color.FromArgb(24, 26, 30);
        logBox.ForeColor = Color.FromArgb(210, 215, 220);
        logBox.BorderStyle = BorderStyle.FixedSingle;
        logBox.Font = new Font("Consolas", 8.5F);
        logBox.DetectUrls = false;
        logBox.WordWrap = false;
        root.Controls.Add(logBox, 0, 2);

        strip = new StatusStrip();
        stripMsg = new ToolStripStatusLabel("就绪");
        strip.Items.Add(stripMsg);
        Controls.Add(strip);
    }

    Button MakeButton(Control parent, string text, int w)
    {
        Button b = new Button();
        b.Text = text;
        b.Size = new Size(P(w), P(30));
        b.Margin = new Padding(0, 0, P(8), 0);
        parent.Controls.Add(b);
        return b;
    }

    TextBox AddField(TableLayoutPanel grid, int row, string label, string value)
    {
        Label l = new Label();
        l.Text = label;
        l.Dock = DockStyle.Fill;
        l.TextAlign = ContentAlignment.MiddleLeft;
        l.ForeColor = Color.FromArgb(110, 110, 110);
        grid.Controls.Add(l, 0, row);

        TextBox t = new TextBox();
        t.Text = value;
        t.Dock = DockStyle.Fill;
        t.Margin = new Padding(0, P(4), 0, P(4));
        t.ReadOnly = true;
        if (row == 1) { t.UseSystemPasswordChar = true; }
        grid.Controls.Add(t, 1, row);
        return t;
    }

    // ---------------------------------------------------------------- status ---
    void RefreshStatus()
    {
        bool running = IsServerRunning();
        int pid = ReadPid();
        bool healthy = running && HealthOk();

        // The banner shows the mode that is actually running, not the one that is
        // selected: the server can have been started from the command line.
        Mode live = RunningMode();
        if (running && healthy)
        {
            Mode m = live != null ? live : SelectedMode();
            statusLabel.Text = "运行中";
            statusBox.BackColor = Color.FromArgb(22, 101, 52);
            statusSub.Text = "PID " + pid + " · 上下文 " + m.Ctx + " · " + m.Tag +
                             (m.Note.Length > 0 ? " · " + m.Note : "");
        }
        else if (running)
        {
            statusLabel.Text = "启动中 / 未就绪";
            statusBox.BackColor = Color.FromArgb(133, 96, 12);
            statusSub.Text = "PID " + pid + " · 等待 /health 返回 200";
        }
        else
        {
            Mode m = SelectedMode();
            statusLabel.Text = "已停止";
            statusBox.BackColor = Color.FromArgb(60, 63, 70);
            statusSub.Text = "点击「启动 Server」拉起本地推理服务" +
                             (m.Note.Length > 0 ? "　·　" + m.Note : "");
        }

        string commitText, ramText;
        MemText(out commitText, out ramText);

        tbPid.Text = running ? pid.ToString() : "-";
        tbKey.Text = ReadKey();
        tbVram.Text = VramText();
        tbCommit.Text = commitText;
        tbRam.Text = ramText;
        stripMsg.Text = "最近刷新 " + DateTime.Now.ToString("HH:mm:ss");
    }

    // The mode that is currently loaded, taken from the state file the script
    // writes on every start. Empty when the file is missing or unreadable.
    Mode RunningMode()
    {
        try
        {
            string t = File.ReadAllText(stateFile);
            foreach (string line in t.Split('\n'))
            {
                string s = line.Trim();
                if (!s.StartsWith("mode=", StringComparison.OrdinalIgnoreCase)) { continue; }
                string tag = s.Substring(5).Trim();
                foreach (Mode m in Modes) { if (m.Tag == tag) { return m; } }
            }
        }
        catch { }
        return null;
    }

    Mode SelectedMode()
    {
        int i = (cmbMode != null) ? cmbMode.SelectedIndex : 0;
        if (i < 0 || i >= Modes.Length) { return Modes[0]; }
        return Modes[i];
    }

    // The argument string handed to start-local.ps1 for the selected mode.
    string StartArgs()
    {
        Mode m = SelectedMode();
        if (m == null) { return ""; }
        if (string.IsNullOrEmpty(m.ModelPath)) { return "-Mode " + m.Tag; }
        return "-Model \"" + m.ModelPath + "\" -Ctx " + m.Ctx + " -Mode " + m.Tag;
    }

    // The banner is refreshed every 2 s anyway; the note of the selected mode
    // shows up in the "stopped" state.
    void ShowModeNote() { RefreshStatus(); }

    int ReadPid()
    {
        try
        {
            string t = (File.ReadAllText(pidFile)).Trim();
            int p;
            if (int.TryParse(t, out p)) { return p; }
        }
        catch { }
        return -1;
    }

    string ReadKey()
    {
        try
        {
            string t = (File.ReadAllText(keyFile)).Trim();
            if (t.Length > 0) { return t; }
        }
        catch { }
        return "(尚未生成)";
    }

    bool IsServerRunning()
    {
        int p = ReadPid();
        if (p > 0)
        {
            try
            {
                Process proc = Process.GetProcessById(p);
                return !proc.HasExited && proc.ProcessName.IndexOf("llama", StringComparison.OrdinalIgnoreCase) >= 0;
            }
            catch { }
        }
        try
        {
            Process[] all = Process.GetProcessesByName("llama-server");
            return all.Length > 0;
        }
        catch { }
        return false;
    }

    bool HealthOk()
    {
        try
        {
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:" + Port + "/health");
            req.Method = "GET";
            req.Timeout = 2000;
            req.ReadWriteTimeout = 2000;
            using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
            {
                return resp.StatusCode == HttpStatusCode.OK;
            }
        }
        catch { return false; }
    }

    string VramText()
    {
        int v = VramMiB();
        if (v < 0) { return "未知"; }
        return v.ToString(CultureInfo.InvariantCulture) + " / " + VramTotalMiB + " MiB";
    }

    int VramMiB()
    {
        try
        {
            Process p = new Process();
            p.StartInfo.FileName = "nvidia-smi";
            p.StartInfo.Arguments = "--query-gpu=memory.used --format=csv,noheader,nounits";
            p.StartInfo.UseShellExecute = false;
            p.StartInfo.RedirectStandardOutput = true;
            p.StartInfo.CreateNoWindow = true;
            p.Start();
            string s = p.StandardOutput.ReadToEnd();
            p.WaitForExit(3000);
            string first = s.Split('\n')[0].Trim();
            int v;
            if (int.TryParse(first, out v)) { return v; }
        }
        catch { }
        return -1;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct PERF_INFO
    {
        public uint cb;
        public UIntPtr CommitTotal;
        public UIntPtr CommitLimit;
        public UIntPtr CommitPeak;
        public UIntPtr PhysicalTotal;
        public UIntPtr PhysicalAvailable;
        public UIntPtr SystemCacheTotal;
        public UIntPtr KernelTotal;
        public UIntPtr KernelPaged;
        public UIntPtr KernelNonpaged;
        public UIntPtr PageSize;
        public uint PageCount;
        public uint ResidualPageCount;
        public uint FreePageCount;
        public uint TotalPageCount;
    }

    [DllImport("psapi.dll", SetLastError = true)]
    static extern bool GetPerformanceInfo(ref PERF_INFO lpPerformanceInformation, uint cb);

    // Real per-monitor DPI of the window. Available since Windows 10 1607; returns 0
    // on older systems, in which case the caller falls back to 96.
    [DllImport("user32.dll")]
    static extern uint GetDpiForWindow(IntPtr hwnd);

    // Commit and free RAM come from the same GetPerformanceInfo call, which reports
    // pages; every counter has to be scaled by PageSize. The numbers match Task Manager.
    void MemText(out string commitText, out string ramText)
    {
        commitText = "未知";
        ramText = "未知";
        try
        {
            PERF_INFO pi = new PERF_INFO();
            pi.cb = (uint)Marshal.SizeOf(typeof(PERF_INFO));
            if (!GetPerformanceInfo(ref pi, pi.cb)) { return; }
            double ps = (double)pi.PageSize.ToUInt64();
            const double GB = 1024.0 * 1024.0 * 1024.0;
            double commit = (double)pi.CommitTotal.ToUInt64() * ps / GB;
            double limit  = (double)pi.CommitLimit.ToUInt64() * ps / GB;
            double ramFree = (double)pi.PhysicalAvailable.ToUInt64() * ps / GB;
            commitText = commit.ToString("F1", CultureInfo.InvariantCulture) + " / " +
                         limit.ToString("F1", CultureInfo.InvariantCulture) + " GB";
            ramText = ramFree.ToString("F1", CultureInfo.InvariantCulture) + " GB";
        }
        catch { }
    }

    // --------------------------------------------------------------- actions ---
    void CopyToClipboard(string text, string msg)
    {
        try
        {
            if (string.IsNullOrEmpty(text)) { SetStrip("没有可复制的内容"); return; }
            Clipboard.SetText(text);
            SetStrip(msg);
        }
        catch (Exception ex) { SetStrip("复制失败: " + ex.Message); }
    }

    void SetStrip(string msg)
    {
        try { stripMsg.Text = msg; } catch { }
    }

    // Runs start-local.ps1 with the given switch in the background and streams its
    // output into the log box. The script waits for the model to load (~21 s), so the
    // UI must stay responsive while it runs.
    void RunCommand(string arg, string banner)
    {
        if (busy) { SetStrip("上一个操作还没结束"); return; }
        if (!File.Exists(script))
        {
            SetStrip("找不到 start-local.ps1：" + script);
            return;
        }

        busy = true;
        btnStart.Enabled = false;
        btnStop.Enabled = false;
        btnRefresh.Enabled = false;
        SetStrip(banner);
        AppendLog("=== " + DateTime.Now.ToString("HH:mm:ss") + "  " +
                  (arg == null ? "start-local.ps1" : "start-local.ps1 " + arg) + " ===");

        Thread th = new Thread(delegate()
        {
            string outp;
            string errp;
            int code = RunScript(arg, out outp, out errp);
            BeginInvoke((MethodInvoker)delegate
            {
                AppendLog(outp);
                if (errp.Length > 0) { AppendLog("[stderr]\n" + errp); }
                busy = false;
                btnStart.Enabled = true;
                btnStop.Enabled = true;
                btnRefresh.Enabled = true;
                SetStrip(code == 0 ? "操作完成（退出码 0）" : "操作结束，退出码 " + code);
                RefreshStatus();
            });
        });
        th.IsBackground = true;
        th.Start();
    }

    int RunScript(string arg, out string stdout, out string stderr)
    {
        stdout = "";
        stderr = "";
        StringBuilder outSb = new StringBuilder();
        StringBuilder errSb = new StringBuilder();
        try
        {
            Process p = new Process();
            p.StartInfo.FileName = "powershell.exe";
            p.StartInfo.Arguments = "-NoProfile -ExecutionPolicy Bypass -File \"" + script + "\"" +
                                    (arg == null ? "" : " " + arg);
            p.StartInfo.WorkingDirectory = dir;
            p.StartInfo.UseShellExecute = false;
            p.StartInfo.RedirectStandardOutput = true;
            p.StartInfo.RedirectStandardError = true;
            p.StartInfo.CreateNoWindow = true;
            p.StartInfo.StandardOutputEncoding = Encoding.UTF8;
            p.StartInfo.StandardErrorEncoding = Encoding.UTF8;

            // Read the pipes asynchronously. The launched server inherits a copy of the
            // script's standard handles and keeps them open for its whole life, so a
            // blocking ReadToEnd() would never return and the panel would sit in
            // "starting" forever even though the server was already serving.
            p.OutputDataReceived += delegate(object s, DataReceivedEventArgs e)
            {
                if (e.Data != null) { lock (outSb) { outSb.AppendLine(e.Data); } }
            };
            p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
            {
                if (e.Data != null) { lock (errSb) { errSb.AppendLine(e.Data); } }
            };

            p.Start();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();

            // The script waits for the model to load (21 s for IQ3_XXS, ~90 s for
            // the high-precision build), so give it room; the stop path is quick.
            bool isStop = arg != null && arg.IndexOf("-Stop", StringComparison.OrdinalIgnoreCase) >= 0;
            int timeout = isStop ? 60000 : 300000;
            bool exited = p.WaitForExit(timeout);
            // let the readers drain whatever is still buffered
            System.Threading.Thread.Sleep(300);

            lock (outSb) { stdout = outSb.ToString(); }
            lock (errSb) { stderr = errSb.ToString(); }
            if (!exited)
            {
                try { p.Kill(); } catch { }
                stderr += "[launcher] 脚本超时 " + (timeout / 1000) + " 秒，已终止。";
                return -1;
            }
            return p.ExitCode;
        }
        catch (Exception ex)
        {
            stderr = ex.Message;
            return -1;
        }
    }

    void AppendLog(string text)
    {
        if (string.IsNullOrEmpty(text)) { return; }
        try
        {
            if (logBox.TextLength > 20000)
            {
                logBox.Select(0, logBox.TextLength / 2);
                logBox.SelectedText = "";
            }
            logBox.AppendText(text.TrimEnd() + Environment.NewLine);
            logBox.SelectionStart = logBox.TextLength;
            logBox.ScrollToCaret();
        }
        catch { }
    }
}

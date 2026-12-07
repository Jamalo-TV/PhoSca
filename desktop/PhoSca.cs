using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

internal sealed class DesktopSession : ApplicationContext
{
    internal readonly string UiDirectory = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "ui");
    private readonly string dataDirectory;
    private LocalBackend backend;
    private Task<CoreWebView2Environment> environment;
    internal Task<LocalBackend> BackendReady { get; private set; }
    private int windows;

    internal DesktopSession(string dataDirectory) { this.dataDirectory = dataDirectory; }

    internal Task<CoreWebView2Environment> Start()
    {
        if (environment == null) environment = Initialize();
        return environment;
    }

    private async Task<CoreWebView2Environment> Initialize()
    {
        if (!File.Exists(Path.Combine(UiDirectory, "enterprise.html")))
            throw new IOException("Die installierte Oberfläche fehlt.");
        Directory.CreateDirectory(dataDirectory);
        var webview = CoreWebView2Environment.CreateAsync(null, Path.Combine(dataDirectory, "webview"),
            new CoreWebView2EnvironmentOptions("--disable-background-networking --no-proxy-server") { Language = "de" });
        BackendReady = StartBackend();
        return await webview;
    }

    private async Task<LocalBackend> StartBackend()
    {
        var root = AppDomain.CurrentDomain.BaseDirectory;
        if (!File.Exists(Path.Combine(root, "desktop", "run_backend.py")))
            root = Path.GetFullPath(Path.Combine(root, "..", "..", ".."));
        backend = new LocalBackend(root, dataDirectory);
        await backend.Ready;
        return backend;
    }

    internal void OpenWindow()
    {
        var window = new PhoSca(this);
        windows++;
        window.FormClosed += (s, e) => { if (--windows == 0) ExitThread(); };
        window.Show();
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing && backend != null) backend.Dispose();
        base.Dispose(disposing);
    }
}

internal sealed class PhoSca : Form
{
    private static readonly Uri Origin = new Uri("https://phosca.invalid");
    private static readonly Icon AppIcon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
    private const string Entry = "/enterprise.html";
    private const int CaptionColor = 35;
    private const int CaptionTextColor = 36;
    private static readonly Color StartupPaper = Color.FromArgb(247, 246, 241);
    private readonly DesktopSession session;
    private readonly WebView2 view = new WebView2 { Dock = DockStyle.Fill, DefaultBackgroundColor = StartupPaper };
    private readonly Label startupError = new Label {
        Visible = false, Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleCenter,
        Font = new Font("Segoe UI", 12f), ForeColor = Color.FromArgb(25, 46, 38)
    };

    [STAThread]
    private static void Main()
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        var customData = Environment.GetEnvironmentVariable("PHOSCA_DESKTOP_DATA");
        var defaultData = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "PhoSca", "production");
        var data = Path.GetFullPath(customData ?? defaultData).TrimEnd(Path.DirectorySeparatorChar);
        var mutex = @"Local\PhoSca.Desktop";
        if (!string.Equals(data, defaultData, StringComparison.OrdinalIgnoreCase))
            using (var hash = SHA256.Create())
                mutex += "." + BitConverter.ToString(hash.ComputeHash(Encoding.UTF8.GetBytes(data.ToUpperInvariant())));
        using (var instance = new Mutex(false, mutex))
        {
            if (!instance.WaitOne(0))
            {
                MessageBox.Show("PhoSca ist bereits geöffnet. Wähle dort „Neues Fenster“.", "PhoSca Enterprise");
                return;
            }
            using (var session = new DesktopSession(data))
            {
                session.OpenWindow();
                Application.Run(session);
            }
        }
    }

    internal PhoSca(DesktopSession session)
    {
        this.session = session;
        BackColor = StartupPaper;
        Text = "PhoSca Enterprise";
        Icon = AppIcon;
        ClientSize = new Size(1340, 900);
        MinimumSize = new Size(650, 560);
        StartPosition = Application.OpenForms.Count == 0 ? FormStartPosition.CenterScreen : FormStartPosition.WindowsDefaultLocation;
        Controls.Add(view);
        Controls.Add(startupError);
        Shown += Start;
    }

    [DllImport("dwmapi.dll", ExactSpelling = true)]
    private static extern int DwmSetWindowAttribute(IntPtr window, int attribute, ref int color, int size);

    protected override void OnHandleCreated(EventArgs args)
    {
        base.OnHandleCreated(args);
        if (SystemInformation.HighContrast) return;
        var background = ColorTranslator.ToWin32(Color.FromArgb(9, 44, 31));
        var text = ColorTranslator.ToWin32(Color.FromArgb(255, 254, 246));
        DwmSetWindowAttribute(Handle, CaptionColor, ref background, sizeof(int));
        DwmSetWindowAttribute(Handle, CaptionTextColor, ref text, sizeof(int));
    }

    private async void Start(object sender, EventArgs args)
    {
        try
        {
            var environment = await session.Start();
            if (IsDisposed) return;
            await view.EnsureCoreWebView2Async(environment);
            if (IsDisposed) return;
            var browser = view.CoreWebView2;
            await browser.AddScriptToExecuteOnDocumentCreatedAsync("window.phoscaDesktop = true;");
            if (IsDisposed) return;
            browser.Settings.AreDevToolsEnabled = false;
            browser.Settings.AreDefaultContextMenusEnabled = false;
            browser.Settings.AreBrowserAcceleratorKeysEnabled = false;
            browser.Settings.IsStatusBarEnabled = false;
            browser.NavigationStarting += (s, e) =>
            {
                Uri uri;
                e.Cancel = !TryLocal(e.Uri, out uri) || uri.AbsolutePath != Entry;
            };
            browser.NewWindowRequested += (s, e) => e.Handled = true;
            browser.AddWebResourceRequestedFilter("*", CoreWebView2WebResourceContext.All,
                CoreWebView2WebResourceRequestSourceKinds.All);
            browser.WebResourceRequested += (s, e) => ServeResource(environment, e);
            browser.WebMessageReceived += OnWebMessage;
            browser.NavigationCompleted += (s, e) =>
            {
                if (e.IsSuccess) view.Focus();
                else ShowStartupError("PhoSca konnte die lokale Ansicht nicht laden.");
            };
            browser.Navigate(new Uri(Origin, Entry).AbsoluteUri);
            await session.BackendReady;
        }
        catch (Exception error)
        {
            ShowStartupError("PhoSca konnte nicht gestartet werden.\n" + error.Message);
        }
    }

    private void ShowStartupError(string message)
    {
        if (IsDisposed) return;
        view.Visible = false;
        startupError.Text = message;
        startupError.Visible = true;
    }

    private static bool TryLocal(string value, out Uri uri)
    {
        return Uri.TryCreate(value, UriKind.Absolute, out uri)
            && uri.Scheme == Origin.Scheme && uri.Host == Origin.Host && uri.Port == Origin.Port;
    }

    private async void ServeResource(CoreWebView2Environment environment, CoreWebView2WebResourceRequestedEventArgs args)
    {
        var request = args.Request;
        Uri uri;
        if (!TryLocal(request.Uri, out uri))
        {
            if (!request.Uri.StartsWith("data:") && !request.Uri.StartsWith("blob:"))
                args.Response = environment.CreateWebResourceResponse(null, 403, "Forbidden", "");
            return;
        }
        if (!uri.AbsolutePath.StartsWith("/api/v1/", StringComparison.Ordinal))
        {
            args.Response = LoadAsset(environment, uri.AbsolutePath);
            return;
        }

        var deferral = args.GetDeferral();
        try
        {
            var headers = new Dictionary<string, string>();
            foreach (var name in new[] { "Content-Type", "Range", "If-Range" })
                if (request.Headers.Contains(name)) headers[name] = request.Headers.GetHeader(name);
            using (var body = new MemoryStream())
            {
                if (request.Content != null) request.Content.CopyTo(body);
                var backend = await session.BackendReady;
                if (IsDisposed) return;
                var response = await backend.Request(request.Method, uri.PathAndQuery, headers, body.ToArray());
                if (IsDisposed) response.Body.Dispose();
                else args.Response = environment.CreateWebResourceResponse(response.Body, response.status,
                        ((HttpStatusCode)response.status).ToString(), response.headers);
            }
        }
        catch (Exception)
        {
            if (!IsDisposed)
                args.Response = environment.CreateWebResourceResponse(
                    new MemoryStream(Encoding.UTF8.GetBytes("{\"detail\":\"Der lokale Scanprozess ist nicht erreichbar.\"}")),
                    503, "Service Unavailable", "Content-Type: application/json");
        }
        finally
        {
            try { deferral.Complete(); }
            catch (COMException) { if (!IsDisposed) throw; }
        }
    }

    private CoreWebView2WebResourceResponse LoadAsset(CoreWebView2Environment environment, string path)
    {
        var name = Path.GetFileName(path);
        var asset = path == "/assets/" + name;
        if (path != Entry && path != "/dm-serif-text.ttf" && !asset)
            return environment.CreateWebResourceResponse(null, 404, "Not Found", "");
        string type;
        switch (Path.GetExtension(name))
        {
            case ".html": type = "text/html; charset=utf-8"; break;
            case ".js": type = "text/javascript; charset=utf-8"; break;
            case ".css": type = "text/css; charset=utf-8"; break;
            case ".png": type = "image/png"; break;
            case ".ttf": type = "font/ttf"; break;
            case ".woff2": type = "font/woff2"; break;
            default: return environment.CreateWebResourceResponse(null, 404, "Not Found", "");
        }
        var file = asset ? Path.Combine(session.UiDirectory, "assets", name) : Path.Combine(session.UiDirectory, name);
        try
        {
            return environment.CreateWebResourceResponse(new MemoryStream(File.ReadAllBytes(file)), 200, "OK",
                "Content-Type: " + type + "\r\nCache-Control: no-store");
        }
        catch (IOException) { return environment.CreateWebResourceResponse(null, 404, "Not Found", ""); }
    }

    private void OnWebMessage(object sender, CoreWebView2WebMessageReceivedEventArgs message)
    {
        Uri uri;
        if (!TryLocal(message.Source, out uri) || uri.AbsolutePath != Entry) return;
        switch (message.TryGetWebMessageAsString())
        {
            case "new-window":
                session.OpenWindow();
                break;
            case "select-folder":
                BeginInvoke((Action)ChooseFolder);
                break;
        }
    }

    private void ChooseFolder()
    {
        if (IsDisposed) return;
        var chosen = "";
        try { chosen = FolderDialog.Choose(Handle); }
        catch (COMException)
        {
            MessageBox.Show(this, "Die Ordnerauswahl konnte nicht geöffnet werden. Du kannst den Pfad direkt eingeben.",
                "PhoSca Enterprise", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
        if (!IsDisposed) view.CoreWebView2.PostWebMessageAsString(chosen);
    }
}

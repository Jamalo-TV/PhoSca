using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;

internal sealed class LocalBackend : IDisposable
{
    internal sealed class Reply
    {
        public int id { get; set; }
        public int status { get; set; }
        public string headers { get; set; }
        public int length { get; set; }
        public Stream Body { get; set; }
    }

    private readonly ConcurrentDictionary<int, TaskCompletionSource<Reply>> pending =
        new ConcurrentDictionary<int, TaskCompletionSource<Reply>>();
    private readonly object writeLock = new object();
    private readonly Process process;
    private readonly string log;
    private int nextId;

    internal Task Ready { get; private set; }

    internal LocalBackend(string root, string data)
    {
        var python = Environment.GetEnvironmentVariable("PHOSCA_PYTHON");
        var bundledPython = Path.Combine(root, "python", "python.exe");
        var venv = Path.Combine(root, ".venv", "Scripts", "python.exe");
        if (string.IsNullOrEmpty(python))
            python = File.Exists(bundledPython) ? bundledPython : File.Exists(venv) ? venv : "python.exe";
        var options = python == bundledPython ? "-I -X utf8 -u " : "-u ";
        log = Path.Combine(data, "phosca.log");
        var info = new ProcessStartInfo(python, options + "\"" + Path.Combine(root, "desktop", "run_backend.py")
            + "\" --data \"" + Path.GetFullPath(data).TrimEnd(Path.DirectorySeparatorChar) + "\"") {
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardErrorEncoding = Encoding.UTF8
        };
        info.EnvironmentVariables["PYTHONUTF8"] = "1";
        File.WriteAllText(log, "");
        process = new Process { StartInfo = info };
        process.ErrorDataReceived += (s, e) =>
        {
            if (e.Data != null)
                try { File.AppendAllText(log, e.Data + Environment.NewLine); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
        };
        process.Start();
        process.BeginErrorReadLine();
        var ready = new TaskCompletionSource<Reply>(TaskCreationOptions.RunContinuationsAsynchronously);
        pending[0] = ready;
        Ready = WaitForReady(ready.Task);
        Task.Run((Action)ReadReplies);
    }

    private async Task WaitForReady(Task<Reply> ready)
    {
        if (await Task.WhenAny(ready, Task.Delay(TimeSpan.FromSeconds(60))) != ready)
            throw new IOException("Der lokale Scanprozess antwortet nicht. Details stehen in " + log);
        await ready;
    }

    private void ReadReplies()
    {
        try
        {
            var json = new JavaScriptSerializer();
            using (var reader = new BinaryReader(process.StandardOutput.BaseStream))
            {
                while (true)
                {
                    var headerLength = reader.ReadInt32();
                    if (headerLength < 1 || headerLength > 65536) throw new IOException("Ungültige Antwort.");
                    var response = json.Deserialize<Reply>(Encoding.UTF8.GetString(reader.ReadBytes(headerLength)));
                    var body = reader.ReadBytes(response.length);
                    if (body.Length != response.length) throw new EndOfStreamException();
                    TaskCompletionSource<Reply> request;
                    if (pending.TryRemove(response.id, out request))
                    {
                        response.Body = new MemoryStream(body, false);
                        request.TrySetResult(response);
                    }
                }
            }
        }
        catch (Exception)
        {
            var error = new IOException("Der lokale Scanprozess wurde beendet. Details stehen in " + log);
            lock (writeLock)
            {
                foreach (var item in pending)
                {
                    TaskCompletionSource<Reply> request;
                    if (pending.TryRemove(item.Key, out request)) request.TrySetException(error);
                }
            }
        }
    }

    internal Task<Reply> Request(string method, string path, Dictionary<string, string> headers, byte[] body)
    {
        var id = Interlocked.Increment(ref nextId);
        var completion = new TaskCompletionSource<Reply>(TaskCreationOptions.RunContinuationsAsynchronously);
        var json = new JavaScriptSerializer { MaxJsonLength = int.MaxValue };
        var message = json.Serialize(new { id, method, path, headers, body = Convert.ToBase64String(body) });
        lock (writeLock)
        {
            pending[id] = completion;
            try { process.StandardInput.WriteLine(message); }
            catch
            {
                pending.TryRemove(id, out completion);
                throw;
            }
        }
        return completion.Task;
    }

    public void Dispose()
    {
        lock (writeLock)
        {
            try { process.StandardInput.Close(); }
            catch (IOException) { }
        }
        if (!process.WaitForExit(7000))
        {
            try { process.Kill(); }
            catch (InvalidOperationException) { }
            process.WaitForExit();
        }
        process.Dispose();
    }
}
